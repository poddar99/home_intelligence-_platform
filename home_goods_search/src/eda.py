"""Stage 2 - SQL + pandas EDA (DuckDB if installed, else sqlite). Writes CSVs/plots to results/eda."""
from __future__ import annotations
import numpy as np
from .utils import RES, load_df, log_metrics, run_sql

SQL = {
 "label_distribution": "SELECT grade, COUNT(*) AS n, ROUND(100.0*COUNT(*)/SUM(COUNT(*)) OVER (),2) AS pct FROM judgments GROUP BY grade ORDER BY grade",
 "grade_by_query_length": """SELECT CASE WHEN ql<=1 THEN '1 word' WHEN ql=2 THEN '2 words' WHEN ql=3 THEN '3 words' ELSE '4+ words' END AS bucket,
        COUNT(DISTINCT q.query_id) AS n_queries, ROUND(AVG(j.grade),3) AS avg_grade
        FROM (SELECT query_id, LENGTH(query)-LENGTH(REPLACE(query,' ',''))+1 AS ql FROM queries) q
        JOIN judgments j ON j.query_id=q.query_id GROUP BY 1 ORDER BY MIN(ql)""",
 "grade_by_product_category": """SELECT p.category, COUNT(*) AS n_labels, ROUND(AVG(j.grade),3) AS avg_grade,
        ROUND(100.0*AVG(CASE WHEN j.grade>=2 THEN 1.0 ELSE 0.0 END),1) AS pct_relevant
        FROM judgments j JOIN products p ON p.product_id=j.product_id GROUP BY p.category ORDER BY n_labels DESC LIMIT 15""",
}


def run(args):
    out = RES / "eda"; out.mkdir(exist_ok=True)
    products, queries, judgments = load_df("products"), load_df("queries"), load_df("judgments")
    inter = load_df("interactions")
    tables = dict(products=products.assign(product_id=products.product_id.astype(str)), queries=queries[["query_id", "query"]],
                  judgments=judgments.assign(product_id=judgments.product_id.astype(str)))
    summary = {}
    for name, sql in SQL.items():
        df = run_sql(sql, **tables); df.to_csv(out / f"{name}.csv", index=False); print(f"\n[eda] {name}\n{df.to_string(index=False)}")
    ql = queries["query"].str.split().str.len()
    pool = judgments.groupby("query_id").size()
    ucount, icount = inter.groupby("user_id").size(), inter.groupby("item_id").size().sort_values(ascending=False)
    top10 = icount.head(max(1, int(len(icount) * 0.1))).sum() / icount.sum()
    summary = dict(avg_query_len_words=float(ql.mean()), pct_queries_1_2_words=float((ql <= 2).mean() * 100), median_judged_pool=float(pool.median()),
                   price_median=float(products.price.median()) if products.price.notna().any() else None,
                   interactions_per_user_median=float(ucount.median()), top10pct_items_share_of_interactions=float(top10 * 100))
    print("\n[eda]", summary); log_metrics("eda", summary)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
        ql.value_counts().sort_index().head(10).plot.bar(ax=ax[0], title="Query length (words)")
        judgments.grade.value_counts().sort_index().plot.bar(ax=ax[1], title="Relevance grade distribution")
        ax[2].loglog(np.arange(1, len(icount) + 1), icount.values); ax[2].set_title("Item popularity (long tail)")
        plt.tight_layout(); plt.savefig(out / "eda_overview.png", dpi=120); plt.close()
    except Exception as e:
        print("[eda] plots skipped:", e)
