"""Stage 9 - LLM-based customer understanding: cluster shoppers on behaviour, then name each persona + intent with an LLM."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from .llm import ask_llm_json
from .utils import RES, SEED, load_df, log_metrics, save_df

SYSTEM = "You are a customer-insights analyst at a home-goods e-commerce company."


def user_features(inter, items, n_cats=15):
    d = inter.merge(items[["item_id", "category", "price"]], on="item_id")
    top = d.category.value_counts().head(n_cats).index
    share = pd.crosstab(d.user_id, d.category.where(d.category.isin(top), "other"), normalize="index").add_prefix("cat_")
    g = d.groupby("user_id")
    f = pd.DataFrame({"n_events": g.size(), "avg_rating": g.rating.mean(), "avg_price": g.price.mean(),
                      "span_days": (g.ts.max() - g.ts.min()).dt.days, "n_categories": g.category.nunique()})
    return f.join(share).fillna(0)


def rule_label(s):
    cats = [c for c, _ in s["top_categories"][:2]]
    price = "premium" if s["avg_price"] and s["avg_price"] > 400 else "value-conscious"
    return {"persona_name": f"{price.title()} {' & '.join(cats).title()} Shopper",
            "intent": f"Mostly browsing/buying {' and '.join(cats)}; avg rating given {s['avg_rating']:.1f}.",
            "marketing_idea": f"Bundle {cats[0]} with complementary items and highlight {price} picks."}


def run(args):
    inter, items = load_df("interactions"), load_df("items")
    F = user_features(inter, items)
    Z = StandardScaler().fit_transform(np.log1p(F.clip(lower=0)))
    sample = np.random.default_rng(SEED).choice(len(Z), min(4000, len(Z)), replace=False)
    best_k, best_s = 3, -1
    for k in range(3, 9):
        lab = KMeans(k, n_init=5, random_state=SEED).fit_predict(Z)
        s = silhouette_score(Z[sample], lab[sample])
        if s > best_s: best_k, best_s = k, s
    km = KMeans(best_k, n_init=10, random_state=SEED).fit(Z); F["cluster"] = km.labels_
    d = inter.merge(items[["item_id", "title", "category"]], on="item_id").merge(F[["cluster"]], left_on="user_id", right_index=True)
    summ = []
    for c in range(best_k):
        sub, U = d[d.cluster == c], F[F.cluster == c]
        cat_cols = [x for x in U.columns if x.startswith("cat_") and x != "cat_other"]
        top = U[cat_cols].mean().sort_values(ascending=False).head(3)
        summ.append(dict(cluster=c, n_users=int(len(U)), top_categories=[(k.replace("cat_", ""), round(float(v), 2)) for k, v in top.items()],
                         avg_rating=float(U.avg_rating.mean()), avg_price=float(U.avg_price.mean()), avg_events=float(U.n_events.mean()),
                         span_days=float(U.span_days.mean()), sample_titles=sub.title.value_counts().head(4).index.tolist()))
    llm = ask_llm_json("Here are behavioural clusters of shoppers. For each cluster return an object with keys cluster (int), persona_name, "
                       "intent (one sentence on what they're likely shopping for, e.g. 'renovating a nursery'), marketing_idea. "
                       "Return a JSON list.\n" + json.dumps(summ), SYSTEM)
    by = {int(x["cluster"]): x for x in llm} if isinstance(llm, list) else {}
    for s in summ:
        s.update(by.get(s["cluster"]) or rule_label(s)); s["labelled_by"] = "llm" if s["cluster"] in by else "rules"
    (RES / "personas.json").write_text(json.dumps(summ, indent=2, default=str))
    save_df(F.reset_index().rename(columns={"index": "user_id"})[["user_id", "cluster"]], "user_clusters")
    print("[personas]", [(s["cluster"], s["n_users"], s["persona_name"], s["labelled_by"]) for s in summ])
    log_metrics("personas", {"k": best_k, "silhouette": float(best_s), "labelled_by": summ[0]["labelled_by"]})
