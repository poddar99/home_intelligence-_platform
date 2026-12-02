"""Stage 6 - Learning-to-Rank (LightGBM LambdaRank) + 4-class relevance classifier, evaluated vs BM25 / dense baselines."""
from __future__ import annotations
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from .evaluation import paired_bootstrap, per_query_metrics, summarize
from .features import build_pair_features
from .utils import MODELS, SEED, RES, load_df, log_metrics

try:
    import lightgbm as lgb
except Exception:  # sklearn fallback keeps the pipeline runnable
    lgb = None


class Ranker:
    def __init__(self, model, features, kind):
        self.model, self.features, self.kind = model, list(features), kind

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.features])


def train_ranker(tr, va, feats):
    tr, va = tr.sort_values("query_id", kind="mergesort"), va.sort_values("query_id", kind="mergesort")
    if lgb is not None:
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
        gs = lambda d: d.groupby("query_id", sort=False).size().to_numpy()
        m.fit(tr[feats], tr.grade, group=gs(tr), eval_set=[(va[feats], va.grade)], eval_group=[gs(va)], eval_at=[10],
              callbacks=[lgb.early_stopping(30, verbose=False)])
        return Ranker(m, feats, "lightgbm_lambdarank")
    print("[rank] lightgbm not installed -> using sklearn HistGradientBoosting (pointwise). `pip install lightgbm` for LambdaRank.")
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=SEED).fit(tr[feats], tr.grade)
    return Ranker(m, feats, "sklearn_hgb_pointwise")


def run(args):
    products, queries, judgments = load_df("products"), load_df("queries"), load_df("judgments")
    res = joblib.load(MODELS / "resources.joblib")
    judgments = judgments[judgments.product_id.astype(str).isin(res.pid2row)].copy()
    judgments["product_id"] = judgments.product_id.astype(str)
    X = build_pair_features(judgments[["query_id", "product_id"]], queries, res)
    D = pd.concat([judgments.reset_index(drop=True), X], axis=1)
    D["split"] = D.query_id.map(queries.set_index("query_id").split)
    feats = list(X.columns)
    tr, va, te = (D[D.split == s].copy() for s in ("train", "valid", "test"))
    print(f"[rank] pairs train/valid/test = {len(tr)}/{len(va)}/{len(te)}, {len(feats)} features")

    rk = train_ranker(tr, va, feats)
    te["ltr"] = rk.predict(te)
    report, pq = {"model": rk.kind}, {}
    for name, col in [("bm25_baseline", "bm25_text"), ("dense_baseline", "emb_cos"), ("bm25_rewritten", "bm25_text_rw"), ("ltr", "ltr")]:
        pq[name] = per_query_metrics(te.assign(score=te[col]), "score")
        report[name] = summarize(pq[name])
    lift, lo, hi = paired_bootstrap(pq["bm25_baseline"].ndcg, pq["ltr"].ndcg)
    report["ndcg10_lift_vs_bm25_pct"] = {"lift": lift, "ci95": [lo, hi]}
    print("[rank] NDCG@10  BM25=%.4f  dense=%.4f  BM25+rewrite=%.4f  LTR=%.4f  (lift %.1f%% [%.1f, %.1f])" % (
        report["bm25_baseline"]["ndcg@10"], report["dense_baseline"]["ndcg@10"], report["bm25_rewritten"]["ndcg@10"],
        report["ltr"]["ndcg@10"], lift, lo, hi))

    # ---- 4-class relevance classifier on pairs (E/S/C/I style)
    if lgb is not None:
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.08, random_state=SEED, verbose=-1)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=150, random_state=SEED)
    clf.fit(tr[feats], tr.grade); pred = clf.predict(te[feats])
    maj = tr.grade.mode()[0]
    report["pair_classifier"] = {"accuracy": float(accuracy_score(te.grade, pred)), "macro_f1": float(f1_score(te.grade, pred, average="macro")),
                                 "majority_baseline_accuracy": float((te.grade == maj).mean())}
    print("[rank] relevance classifier:", {k: round(v, 3) for k, v in report["pair_classifier"].items()})

    imp = getattr(rk.model, "feature_importances_", None)
    if imp is not None:
        fi = pd.Series(imp, index=feats).sort_values(ascending=False)
        fi.to_csv(RES / "feature_importance.csv"); report["top_features"] = fi.head(5).index.tolist()
    joblib.dump(rk, MODELS / "ranker.joblib")
    te[["query_id", "product_id", "grade", "bm25_text", "emb_cos", "bm25_text_rw", "ltr"]].to_pickle(MODELS / "test_scores.pkl")
    log_metrics("ranking", report)
