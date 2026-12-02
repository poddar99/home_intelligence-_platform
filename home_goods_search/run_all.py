"""ONE COMMAND to run the whole pipeline:   python run_all.py --source demo
Stages: data -> eda -> index -> rewrite -> classify -> rank -> recs -> forecast -> personas -> abtest -> agent -> report"""
from __future__ import annotations
import argparse, time, traceback
from src import (agent, data_prep, eda, evaluation, features, forecast, personas, query_models, ranker, recommender, rewrite)
from src.utils import RES, load_metrics, ROOT

STAGES = {"data": data_prep.run, "eda": eda.run, "index": features.run, "rewrite": rewrite.run, "classify": query_models.run,
          "rank": ranker.run, "recs": recommender.run, "forecast": forecast.run, "personas": personas.run,
          "abtest": evaluation.run_abtest, "agent": agent.run}


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def write_report():
    m, L = load_metrics(), ["# Results report (auto-generated)\n"]
    if "data" in m: L.append("**Data:** " + ", ".join(f"{k}={v}" for k, v in m["data"].items()) + "\n")
    if "ranking" in m:
        r = m["ranking"]; L += ["## Ranking (test queries)", "| Model | NDCG@10 | MRR | MAP | Recall@10 |", "|---|---|---|---|---|"]
        for k in ("bm25_baseline", "dense_baseline", "bm25_rewritten", "ltr"):
            L.append(f"| {k} | {fmt(r[k]['ndcg@10'])} | {fmt(r[k]['mrr'])} | {fmt(r[k]['map'])} | {fmt(r[k]['recall@10'])} |")
        l = r["ndcg10_lift_vs_bm25_pct"]; L.append(f"\nLTR NDCG@10 lift vs BM25: **{l['lift']:.1f}%** (95% CI {l['ci95'][0]:.1f} to {l['ci95'][1]:.1f}). Ranker: {r['model']}.\n")
        L.append(f"Relevance classifier: {r['pair_classifier']}\n")
    if "rewrite_bm25" in m:
        L += ["## Query rewriting (BM25 NDCG@10)", "| Query variant | NDCG@10 |", "|---|---|"] + [f"| {k} | {fmt(v['ndcg@10'])} |" for k, v in m["rewrite_bm25"].items() if isinstance(v, dict)]
    if "query_classification" in m and "raw_query" in m["query_classification"]:
        c = m["query_classification"]; L += ["\n## Query classification", f"raw: {c['raw_query']}", f"rewritten: {c['rewritten_query']}", f"majority baseline acc: {fmt(c['majority_baseline_acc'])}"]
    if "recommendation" in m:
        L += ["\n## Recommendations (leave-last-out)", "| Model | Hit@10 | NDCG@10 |", "|---|---|---|"] + [f"| {k} | {fmt(v['hit_rate@10'])} | {fmt(v['ndcg@10'])} |" for k, v in m["recommendation"].items()]
    if "forecast" in m and "LightGBM" in m["forecast"]:
        L += ["\n## Forecasting (12-week horizon)", "| Model | MAPE % | RMSE |", "|---|---|---|"] + [f"| {k} | {v['MAPE_pct']:.1f} | {v['RMSE']:.1f} |" for k, v in m["forecast"].items() if isinstance(v, dict)]
    if "ab_simulation" in m:
        a = m["ab_simulation"]; L += ["\n## Simulated offline A/B (BM25 vs LTR) - simulation, not real traffic"]
        for k in ("ctr", "conversion"):
            L.append(f"- {k}: {a[k]['control']:.4f} -> {a[k]['treatment']:.4f}, lift {a[k]['relative_lift_pct']:.1f}% (95% CI {a[k]['ci95_pct'][0]:.1f} to {a[k]['ci95_pct'][1]:.1f}), p={a[k]['p_value']:.2g}")
    (RES / "report.md").write_text("\n".join(L)); print(f"\n[report] written to {RES / 'report.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["demo", "wands", "esci"], default="demo")
    ap.add_argument("--wands_dir", default=str(ROOT / "data/raw/WANDS")); ap.add_argument("--esci_dir", default=str(ROOT / "data/raw/esci-data"))
    ap.add_argument("--reviews", help="Amazon Reviews 2023 reviews .jsonl(.gz), e.g. Home_and_Kitchen.jsonl.gz"); ap.add_argument("--meta", help="matching meta_*.jsonl(.gz)")
    ap.add_argument("--max_queries", type=int, default=20000, help="ESCI: sample this many queries (0 = all)"); ap.add_argument("--max_reviews", type=int, default=1_000_000)
    ap.add_argument("--embedder", choices=["lsa", "sbert"], default="lsa"); ap.add_argument("--emb_dim", type=int, default=128); ap.add_argument("--sbert_model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--demo_products", type=int, default=6000); ap.add_argument("--demo_queries", type=int, default=800); ap.add_argument("--demo_users", type=int, default=6000)
    ap.add_argument("--tt_epochs", type=int, default=10, help="two-tower epochs"); ap.add_argument("--t5", action="store_true", help="evaluate zero-shot T5 query rewriter")
    ap.add_argument("--bert", action="store_true", help="also fine-tune DistilBERT query classifier")
    ap.add_argument("--only", nargs="*", help="run only these stages"); ap.add_argument("--skip", nargs="*", default=[], help="skip these stages")
    a = ap.parse_args()
    todo = [s for s in (a.only or STAGES) if s not in a.skip]
    failed = []
    for s in todo:
        print(f"\n{'=' * 8} stage: {s} {'=' * 8}"); t = time.time()
        try:
            STAGES[s](a)
        except Exception:
            traceback.print_exc(); failed.append(s); print(f"[!] stage '{s}' failed - continuing")
        print(f"[{s}] {time.time() - t:.1f}s")
    write_report()
    print("\nFAILED STAGES:", failed or "none")


if __name__ == "__main__":
    main()
