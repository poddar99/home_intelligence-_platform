"""Stage 10 - agentic search assistant: understand -> plan -> retrieve+rerank -> explain.

Runs offline with rules; set ANTHROPIC_API_KEY to let an LLM plan sub-queries and write the summary.
Optional LangGraph wiring: build_langgraph(agent)."""
from __future__ import annotations
import re
from typing import TypedDict
import joblib
import numpy as np
import pandas as pd
from .features import build_pair_features
from .llm import ask_llm, ask_llm_json
from .rewrite import SYNONYM_GROUPS
from .utils import MODELS, tokenize

COLORS = ["black", "white", "grey", "gray", "beige", "navy", "green", "brown", "blue", "walnut", "oak", "red", "pink"]
STYLES = ["modern", "farmhouse", "mid-century", "industrial", "rustic", "minimalist", "traditional", "scandinavian", "boho"]
SMALL = ["small", "compact", "tiny", "apartment", "studio", "narrow", "space-saving", "small-space"]
ROOMS = {"living room": ["living room", "lounge"], "bedroom": ["bedroom", "nursery"], "office": ["office", "workspace", "study"],
         "dining room": ["dining", "kitchen"], "patio": ["patio", "outdoor", "garden", "balcony"], "bathroom": ["bathroom"], "hallway": ["hallway", "entryway"]}
ROOM_PRODUCTS = {"living room": ["sofa", "coffee table", "tv stand", "rug", "floor lamp"], "bedroom": ["bed", "nightstand", "dresser", "curtain"],
                 "office": ["desk", "office chair", "bookcase"], "dining room": ["dining table", "dining chair", "bar stool"],
                 "patio": ["patio set", "lounge chair"], "bathroom": ["bathroom vanity", "shower curtain"], "hallway": ["wall mirror", "storage bench"]}
PRODUCT_WORDS = {w for ps in ROOM_PRODUCTS.values() for p in ps for w in p.split()} | {"couch", "table", "chair", "lamp", "mattress", "stool"}
STOP = {"under", "below", "over", "above", "less", "than", "within", "max", "maximum", "upto", "up", "to", "for", "with",
        "and", "the", "a", "an", "of", "in", "on", "best", "cheap", "good", "buy", "rs", "inr", "usd", "idea", "ideas"}
PRICE_RE = re.compile(r"(?:under|below|less than|within|max(?:imum)?|up ?to)\s*(?:rs\.?|inr|\$|₹)?\s*\d[\d,]*")


def _stem(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") else t


class AgentState(TypedDict, total=False):
    query: str; price_max: float; k: int; colors: list; styles: list; small_space: bool; rooms: list; vague: bool
    pred_category: list; subqueries: list; results: object; summary: str; trace: list; no_match_msg: str


class System:
    """Loads everything produced by the pipeline."""
    def __init__(self):
        self.res = joblib.load(MODELS / "resources.joblib"); self.ranker = joblib.load(MODELS / "ranker.joblib")
        self.rewriter = joblib.load(MODELS / "rewriter.joblib"); self.suggester = joblib.load(MODELS / "suggester.joblib")
        self.clf = joblib.load(MODELS / "query_classifier.joblib") if (MODELS / "query_classifier.joblib").exists() else None


class Agent:
    def __init__(self, system: System):
        self.s = system

    # -- nodes ------------------------------------------------------------------------
    def understand(self, st: AgentState) -> AgentState:
        q = st["query"].lower(); toks = set(tokenize(q))
        m = re.search(r"(?:under|below|less than|within|max(?:imum)?|up ?to)\s*(?:rs\.?|inr|\$|₹)?\s*(\d[\d,]*)", q)
        if m: st["price_max"] = float(m.group(1).replace(",", ""))
        st["colors"] = [c for c in COLORS if c in toks]; st["styles"] = [s for s in STYLES if s in q]
        st["small_space"] = any(w in q for w in SMALL)
        st["rooms"] = [r for r, kws in ROOMS.items() if any(k in q for k in kws)]
        st["vague"] = not (toks & PRODUCT_WORDS) and bool(st["rooms"] or re.search(r"ideas|decor|setup|furnish|essentials|inspiration", q))
        if self.s.clf is not None:
            p = self.s.clf.predict_proba([self.s.rewriter.rewrite(st["query"])["expanded"]])[0]
            st["pred_category"] = [str(self.s.clf.classes_[i]) for i in np.argsort(-p)[:3]]
        st["trace"].append(f"understand: vague={st['vague']} rooms={st['rooms']} colors={st['colors']} styles={st['styles']} "
                           f"small_space={st['small_space']} price_max={st.get('price_max')} predicted_category={st.get('pred_category')}")
        return st

    def plan(self, st: AgentState) -> AgentState:
        if not st["vague"]:
            st["subqueries"] = [st["query"]]
        else:
            sub = None
            llm = ask_llm_json(f"A shopper typed this vague home-goods query: '{st['query']}'. Propose 3-5 concrete product search queries "
                               "(2-5 words each) a furniture retailer could run. Return a JSON list of strings.")
            if isinstance(llm, list) and llm:
                sub = [str(x) for x in llm][:5]
            if sub is None:
                prods = [p for r in (st["rooms"] or ["living room"]) for p in ROOM_PRODUCTS[r]][:5]
                mod = " ".join(["compact"] * st["small_space"] + st["styles"][:1] + st["colors"][:1])
                sub = [f"{mod} {p}".strip() for p in prods]
            st["subqueries"] = sub
        st["trace"].append(f"plan: {len(st['subqueries'])} sub-queries -> {st['subqueries']}")
        return st

    def retrieve_rerank(self, st: AgentState) -> AgentState:
        res, rw = self.s.res, self.s.rewriter
        per = max(3, st["k"] // len(st["subqueries"])) if st["vague"] else st["k"]
        qrows, pairs, unknown = [], [], []
        for sq in st["subqueries"]:
            clean = PRICE_RE.sub(" ", sq.lower()).strip()            # drop "under 20000" from the search text
            r = rw.rewrite(clean)
            content = [t for t in tokenize(r["corrected"]) if t not in STOP and not t.isdigit()]
            known = [t for t in content if res.vocab_counts.get(t, 0) > 0]
            if not content or len(known) < max(1, int(np.ceil(0.5 * len(content)))):
                unknown += [t for t in content if t not in known]    # catalog doesn't contain these words
                continue
            i = len(qrows)
            qrows.append(dict(query_id=i, query=sq, query_sc=r["corrected"], query_rw=r["expanded"]))
            for row in res.retrieve(r["expanded"], 100):
                pairs.append((i, res.products.product_id.iloc[row]))
        if not pairs:
            st["results"] = pd.DataFrame()
            st["no_match_msg"] = "No matching products found. The catalog has nothing for: " + ", ".join(dict.fromkeys(unknown) or ["your query"]) + "."
            st["trace"].append(f"retrieve+rerank: skipped, terms not in catalog: {unknown}")
            return st
        queries, pairs = pd.DataFrame(qrows), pd.DataFrame(pairs, columns=["query_id", "product_id"])
        feats = build_pair_features(pairs, queries, res); pairs["score"] = self.s.ranker.predict(feats)
        pairs["subquery"] = pairs.query_id.map(queries.set_index("query_id")["query"]); pairs["q_rw"] = pairs.query_id.map(queries.set_index("query_id")["query_rw"])
        pairs["q_sc"] = pairs.query_id.map(queries.set_index("query_id")["query_sc"]); pairs["q_sc"] = pairs.query_id.map(queries.set_index("query_id")["query_sc"])
        out = pairs.merge(res.products, on="product_id")

        def covered(r):
            """Strict check: the product must literally contain (nearly) all query words. Short queries need ALL of them."""
            req = [_stem(t) for t in tokenize(r.q_sc) if t not in STOP and not t.isdigit()]
            if not req:
                return False
            title = {_stem(t) for t in tokenize(f"{r.title} {r.category}")}
            text = title | {_stem(t) for t in tokenize(str(r.description))}
            extras = {_stem(t) for t in tokenize(r.q_rw)} - set(req)          # synonym words added by the rewriter
            syn = {_stem(w) for g in SYNONYM_GROUPS for p in g if f" {p} " in f" {r.q_sc} " for w in p.split()}
            ok = lambda t, pool: t in pool or (t in syn and bool(extras & pool))
            n = len(req)
            in_title = sum(ok(t, title) for t in req)
            in_text = sum(ok(t, text) for t in req)
            return in_title >= (n if n <= 2 else n - 1) and in_text >= (n if n <= 3 else n - 1)
        n_before = len(out)
        out = out[out.apply(covered, axis=1)] if len(out) else out
        if st.get("price_max"):
            out = out[out.price.isna() | (out.price <= st["price_max"])]
        if out.empty:
            st["results"] = pd.DataFrame()
            st["no_match_msg"] = f"No matching products found for '{st['query']}'. The catalog has no products containing these words."
            st["trace"].append(f"retrieve+rerank: {n_before} candidates retrieved, 0 contained the query words -> no results")
            return st
        out = out.sort_values("score", ascending=False).groupby("subquery", sort=False).head(per)
        st["results"] = out.sort_values("score", ascending=False).head(st["k"]).reset_index(drop=True)
        st["trace"].append(f"retrieve+rerank: hybrid BM25+dense (RRF), {self.s.ranker.kind} re-rank, kept {len(st['results'])}")
        return st

    def explain(self, st: AgentState) -> AgentState:
        df = st["results"]
        if df is None or len(df) == 0:
            st["summary"] = st.get("no_match_msg", "No matching products found."); return st
        why = []
        for _, r in df.iterrows():
            hit = [t for t in dict.fromkeys(tokenize(r.q_rw)) if t in set(tokenize(r.title))]
            bits = [f"matches {', '.join(hit[:4])}" if hit else "semantic match"]
            if pd.notna(r.rating): bits.append(f"rated {r.rating:.1f}")
            if pd.notna(r.price): bits.append(f"${r.price:,.0f}")
            bits.append(f"for '{r.subquery}'"); why.append("; ".join(bits))
        df["why"] = why
        lst = "\n".join(f"- {t}" for t in df.title.head(8))
        txt = ask_llm(f"Shopper asked: '{st['query']}'. Top results:\n{lst}\nWrite a friendly 2-sentence summary explaining why these fit.", max_tokens=200)
        st["summary"] = txt or (f"Showing {len(df)} products for '{st['query']}' (searched: {', '.join(st['subqueries'])})")
        st["trace"].append("explain: " + ("LLM summary" if txt else "template explanations"))
        return st

    def run(self, query: str, k: int = 10, price_max: float | None = None) -> AgentState:
        st: AgentState = dict(query=query, k=k, trace=[])
        if price_max: st["price_max"] = price_max
        for node in (self.understand, self.plan, self.retrieve_rerank, self.explain):
            st = node(st)
        return st


def build_langgraph(agent: Agent):
    """Same pipeline expressed as a LangGraph state machine (pip install langgraph)."""
    from langgraph.graph import END, StateGraph
    g = StateGraph(AgentState)
    for name in ("understand", "plan", "retrieve_rerank", "explain"):
        g.add_node(name, getattr(agent, name))
    g.set_entry_point("understand")
    g.add_edge("understand", "plan"); g.add_edge("plan", "retrieve_rerank"); g.add_edge("retrieve_rerank", "explain"); g.add_edge("explain", END)
    return g.compile()


def run(args):
    ag = Agent(System())
    for q in ["small-space living room ideas under 800", "couch grey velvet"]:
        st = ag.run(q, k=6)
        print(f"\n[agent] '{q}'\n  " + "\n  ".join(st["trace"]))
        cols = [c for c in ["title", "price", "rating", "why"] if c in st["results"]]
        print(st["results"][cols].head(6).to_string(index=False) if len(st["results"]) else "  (no results)")


if __name__ == "__main__":
    import sys
    ag = Agent(System()); q = " ".join(sys.argv[1:]) or "small-space living room ideas"
    st = ag.run(q); print("\n".join(st["trace"])); print(st["summary"]); print(st["results"][["title", "price", "rating", "why"]].to_string())