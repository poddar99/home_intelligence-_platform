"""Ranking metrics, paired bootstrap and a simulated offline A/B test (position-based click model)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm
from .utils import SEED, load_df, log_metrics, PROC, MODELS


def _dcg(g, k):
    g = np.asarray(g[:k], float)
    return float(((2 ** g - 1) / np.log2(np.arange(2, len(g) + 2))).sum())


def per_query_metrics(df, score_col="score", k=10, rel_thr=2) -> pd.DataFrame:
    df = df.sort_values(["query_id", score_col], ascending=[True, False], kind="mergesort")
    rows = []
    for qid, s in df.groupby("query_id", sort=False)["grade"]:
        g = s.to_numpy(); ideal = _dcg(np.sort(g)[::-1], k)
        rel = g >= rel_thr; n = rel.sum()
        mrr = 1 / (np.argmax(rel) + 1) if n else 0.0
        ap = (np.cumsum(rel)[rel] / (np.arange(1, len(g) + 1)[rel])).sum() / n if n else 0.0
        rows.append((qid, _dcg(g, k) / ideal if ideal > 0 else np.nan, mrr, ap, rel[:k].sum() / n if n else np.nan))
    return pd.DataFrame(rows, columns=["query_id", "ndcg", "mrr", "map", "recall"])


def summarize(pq, k=10) -> dict:
    return {f"ndcg@{k}": float(np.nanmean(pq.ndcg)), "mrr": float(pq.mrr.mean()), "map": float(pq["map"].mean()),
            f"recall@{k}": float(np.nanmean(pq.recall)), "n_queries": int(len(pq))}


def paired_bootstrap(a, b, n=2000, seed=SEED):
    """Relative lift of b over a with 95% CI (resampling queries)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(a), (n, len(a)))
    lifts = (b[idx].mean(1) - a[idx].mean(1)) / a[idx].mean(1) * 100
    return float((b.mean() - a.mean()) / a.mean() * 100), float(np.percentile(lifts, 2.5)), float(np.percentile(lifts, 97.5))


# ---- simulated A/B test ------------------------------------------------------------------
ATTRACT = {0: 0.02, 1: 0.08, 2: 0.30, 3: 0.55}   # P(click | examined, grade)
CONVERT = {0: 0.01, 1: 0.03, 2: 0.10, 3: 0.20}   # P(purchase | click, grade)


def _session_probs(df, score_col, k=10):
    df = df.sort_values(["query_id", score_col], ascending=[True, False], kind="mergesort")
    exam = 1 / np.log2(np.arange(2, k + 2))
    pc, pb = [], []
    for _, s in df.groupby("query_id", sort=False)["grade"]:
        g = s.to_numpy()[:k]; e = exam[:len(g)]
        c = e * np.array([ATTRACT[int(x)] for x in g]); b = c * np.array([CONVERT[int(x)] for x in g])
        pc.append(1 - np.prod(1 - c)); pb.append(1 - np.prod(1 - b))
    return np.array(pc), np.array(pb)


def _ztest(x1, n1, x2, n2):
    p1, p2, p = x1 / n1, x2 / n2, (x1 + x2) / (n1 + n2)
    z = (p2 - p1) / np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2) + 1e-12)
    return float(2 * (1 - norm.cdf(abs(z))))


def ab_test(df, control, treatment, sessions_per_query=300, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    out = {"assumption": "simulated position-based click model, NOT real traffic"}
    pcs = {n: _session_probs(df, c) for n, c in (("control", control), ("treatment", treatment))}
    nq = len(pcs["control"][0]); N = nq * sessions_per_query
    sims = {n: (rng.binomial(sessions_per_query, pc), rng.binomial(sessions_per_query, pb)) for n, (pc, pb) in pcs.items()}
    for j, metric in enumerate(["ctr", "conversion"]):
        c, t = sims["control"][j], sims["treatment"][j]
        idx = rng.integers(0, nq, (1000, nq))
        lifts = (t[idx].sum(1) - c[idx].sum(1)) / c[idx].sum(1) * 100
        out[metric] = {"control": float(c.sum() / N), "treatment": float(t.sum() / N),
                       "relative_lift_pct": float((t.sum() - c.sum()) / c.sum() * 100),
                       "ci95_pct": [float(np.percentile(lifts, 2.5)), float(np.percentile(lifts, 97.5))],
                       "p_value": _ztest(c.sum(), N, t.sum(), N)}
    return out


def run_abtest(args):
    df = pd.read_pickle(MODELS / "test_scores.pkl")
    res = ab_test(df, "bm25_text", "ltr")
    print("[abtest]", {k: (round(v["relative_lift_pct"], 2), round(v["p_value"], 4)) for k, v in res.items() if isinstance(v, dict)})
    log_metrics("ab_simulation", res)
