"""Stage 5 - query intent (category) classification: TF-IDF + LogisticRegression, raw vs rewritten input. Optional DistilBERT."""
from __future__ import annotations
import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from .utils import MODELS, load_df, log_metrics


def make_pipe():
    feats = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                          ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True))])
    return Pipeline([("tfidf", feats), ("lr", LogisticRegression(C=8, max_iter=400))])


def run(args):
    q = load_df("queries")
    if q.query_category.nunique() < 2:
        print("[classify] no query categories for this dataset (ESCI has none) -> skipped"); log_metrics("query_classification", {"skipped": True}); return
    tr, te = q[q.split.isin(["train", "valid"])], q[q.split == "test"]
    rep = {"n_classes": int(q.query_category.nunique()), "n_train": len(tr), "n_test": len(te)}
    rep["majority_baseline_acc"] = float(accuracy_score(te.query_category, DummyClassifier(strategy="most_frequent").fit(tr["query"], tr.query_category).predict(te["query"])))
    best = None
    for name, col in [("raw_query", "query"), ("rewritten_query", "query_rw")]:
        p = make_pipe().fit(tr[col], tr.query_category); pred = p.predict(te[col])
        proba = p.predict_proba(te[col]); top3 = np.mean([y in p.classes_[np.argsort(-pr)[:3]] for y, pr in zip(te.query_category, proba)])
        rep[name] = {"accuracy": float(accuracy_score(te.query_category, pred)), "macro_f1": float(f1_score(te.query_category, pred, average="macro")), "top3_acc": float(top3)}
        if name == "rewritten_query":
            best = p
    joblib.dump(best, MODELS / "query_classifier.joblib")  # trained on rewritten queries (what the agent feeds it)
    print("[classify]", {k: (round(v["accuracy"], 3) if isinstance(v, dict) else v) for k, v in rep.items()})
    if getattr(args, "bert", False):
        from .bert_classifier import train_bert
        rep["distilbert"] = train_bert(tr, te)
    log_metrics("query_classification", rep)
