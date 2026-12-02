"""Stage 4 - query understanding: spell correction, data-driven synonym expansion, autocomplete (+ optional T5)."""
from __future__ import annotations
import bisect, heapq, string
from collections import Counter
import joblib
import pandas as pd
from .evaluation import per_query_metrics, summarize
from .features import bm25_only
from .utils import MODELS, load_df, log_metrics, save_df, tokenize

# Groups of phrases that mean the same thing. Expansion only adds a phrase when the catalog uses it >3x more often than the user's own term (avoids diluting good queries).
SYNONYM_GROUPS = [
    ["sofa", "couch", "settee"], ["rug", "carpet"], ["tv stand", "tv console", "media console", "entertainment center"],
    ["nightstand", "bedside table", "night stand"], ["dresser", "chest of drawers"], ["bookcase", "bookshelf"],
    ["curtain", "drapes", "drapery"], ["bar stool", "barstool", "counter stool"], ["coffee table", "cocktail table"],
    ["desk", "work table"], ["bed frame", "bedframe"], ["armchair", "accent chair"], ["ottoman", "pouf"],
    ["wardrobe", "armoire"], ["cabinet", "cupboard"], ["lamp", "light"], ["loveseat", "love seat"],
]
LETTERS = string.ascii_lowercase


def _edits1(w):
    sp = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    out = {a + b[1:] for a, b in sp if b} | {a + b[1] + b[0] + b[2:] for a, b in sp if len(b) > 1}
    out |= {a + c + b[1:] for a, b in sp if b for c in LETTERS} | {a + c + b for a, b in sp for c in LETTERS}
    return out


class Rewriter:
    def __init__(self, vocab_counts: dict):
        self.v = vocab_counts

    def _count(self, phrase):
        return min((self.v.get(t, 0) for t in phrase.split()), default=0)

    def correct(self, q: str) -> str:
        out = []
        for t in tokenize(q):
            if len(t) >= 4 and t.isalpha() and self.v.get(t, 0) < 2:
                cands = [(self.v.get(c, 0), c) for c in _edits1(t) if self.v.get(c, 0) >= 5 * max(1, self.v.get(t, 0))]
                if cands:
                    t = max(cands)[1]
            out.append(t)
        return " ".join(out)

    def expand(self, q: str) -> str:
        padded, extras = f" {q} ", []
        for grp in SYNONYM_GROUPS:
            for p in grp:
                if f" {p} " in padded:
                    best = max((c for c in grp if c != p), key=self._count)
                    if self._count(best) > 3 * self._count(p) and f" {best} " not in padded:  # only when the user's term is much rarer
                        extras.append(best)
                    break
        return (q + " " + " ".join(extras)).strip()

    def rewrite(self, q: str) -> dict:
        c = self.correct(q)
        return {"corrected": c, "expanded": self.expand(c)}


class Suggester:
    """Prefix autocomplete over past queries + product-title n-grams, ranked by frequency."""

    def __init__(self, counts: Counter):
        self.counts = counts
        self.keys = sorted(counts)

    @classmethod
    def build(cls, queries, titles, max_titles=200_000):
        c = Counter()
        for q in queries:
            c[" ".join(tokenize(q))] += 3
        for t in list(titles)[:max_titles]:
            tk = tokenize(t)
            for n in (2, 3):
                for i in range(len(tk) - n + 1):
                    c[" ".join(tk[i:i + n])] += 1
        c.pop("", None)
        return cls(c)

    def suggest(self, prefix: str, k=6):
        p = " ".join(tokenize(prefix)) + (" " if prefix.endswith(" ") else "")
        if not p:
            return []
        i, hits = bisect.bisect_left(self.keys, p), []
        while i < len(self.keys) and self.keys[i].startswith(p):
            hits.append(self.keys[i]); i += 1
        return heapq.nlargest(k, hits, key=self.counts.get)


class T5Rewriter:
    """Optional zero-shot LLM-style rewriter (flan-t5-small). Enabled with --t5."""

    def __init__(self, name="google/flan-t5-small"):
        from transformers import pipeline
        self.pipe = pipeline("text2text-generation", model=name)

    def rewrite_many(self, qs, bs=32):
        prompts = [f"Fix spelling and rewrite this home furniture search query: {q}" for q in qs]
        return [o["generated_text"].strip() for o in self.pipe(prompts, max_new_tokens=24, batch_size=bs)]


def run(args):
    queries, judgments = load_df("queries"), load_df("judgments")
    res = joblib.load(MODELS / "resources.joblib")
    rw = Rewriter(res.vocab_counts)
    out = [rw.rewrite(q) for q in queries["query"]]
    queries["query_sc"] = [o["corrected"] for o in out]; queries["query_rw"] = [o["expanded"] for o in out]
    save_df(queries, "queries")
    joblib.dump(rw, MODELS / "rewriter.joblib")
    joblib.dump(Suggester.build(queries["query"], res.products.title), MODELS / "suggester.joblib")

    test_q = queries[queries.split == "test"]
    pairs = judgments[judgments.query_id.isin(set(test_q.query_id))].copy()
    cols = [("raw", "query"), ("spell_corrected", "query_sc"), ("spell+synonyms", "query_rw")]
    if getattr(args, "t5", False):
        try:
            sub = test_q.head(300).copy(); sub["query_t5"] = T5Rewriter().rewrite_many(sub["query"].tolist())
            test_q = sub; pairs = pairs[pairs.query_id.isin(set(sub.query_id))].copy(); cols.append(("t5_zero_shot", "query_t5"))
        except Exception as e:
            print("[rewrite] T5 skipped:", e)
    m = {}
    for name, col in cols:
        pairs["s"] = bm25_only(pairs, test_q, res, col)
        m[name] = summarize(per_query_metrics(pairs.rename(columns={"s": "score"}), "score"))
    m["queries_changed_pct"] = float((queries["query"].str.lower() != queries["query_rw"]).mean() * 100)
    print("[rewrite] BM25 NDCG@10 raw=%.4f spell=%.4f spell+syn=%.4f | %.1f%% of queries rewritten" % (
        m["raw"]["ndcg@10"], m["spell_corrected"]["ndcg@10"], m["spell+synonyms"]["ndcg@10"], m["queries_changed_pct"]))
    log_metrics("rewrite_bm25", m)
