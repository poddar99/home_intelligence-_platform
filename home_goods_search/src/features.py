"""Stage 3 - search index (BM25 x2 + embeddings) and (query, product) pair features for the ranker."""
from __future__ import annotations
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from .embeddings import Embedder, SBERT_DEFAULT
from .utils import MODELS, load_df, log_metrics, tokenize, topk


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, docs):
        self.cv = CountVectorizer(token_pattern=r"[a-z0-9]+", lowercase=True, dtype=np.float32)
        X = self.cv.fit_transform(docs).tocsr()
        N = X.shape[0]
        df = np.asarray((X > 0).sum(0)).ravel()
        idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(X.sum(1)).ravel(); avg = max(float(dl.mean()), 1e-9)
        rows = np.repeat(np.arange(N), np.diff(X.indptr))
        tf = X.data
        W = X.copy()
        W.data = (tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl[rows] / avg)) * idf[X.indices]).astype(np.float32)
        self.W, self.B, self.df = W, (X > 0).astype(np.float32).tocsr(), df
        return self

    def transform_q(self, queries):
        Q = self.cv.transform([str(q) for q in queries]).tocsr()
        Q.data[:] = 1
        return Q

    def _rowsum(self, M, Q, qi, di, chunk=300_000):
        out = np.empty(len(qi), np.float32)
        for s in range(0, len(qi), chunk):
            out[s:s + chunk] = np.asarray(Q[qi[s:s + chunk]].multiply(M[di[s:s + chunk]]).sum(1)).ravel()
        return out

    def pair_scores(self, Q, qi, di):
        return self._rowsum(self.W, Q, qi, di)

    def overlap(self, Q, qi, di):
        qlen = np.maximum(np.asarray(Q.sum(1)).ravel(), 1)
        return self._rowsum(self.B, Q, qi, di) / qlen[qi]

    def scores_all(self, query):
        q = self.transform_q([query])
        return (self.W @ q.T).toarray().ravel()


class SearchResources:
    """Catalog + indexes. Scores arbitrary (query, product) pairs and retrieves from the full catalog."""

    def __init__(self, products: pd.DataFrame, embedder="lsa", dim=128, sbert_model=SBERT_DEFAULT):
        self.products = products.reset_index(drop=True).copy()
        p = self.products
        self.pid2row = {pid: i for i, pid in enumerate(p.product_id.astype(str))}
        cat = p.category.where(p.category != "unknown", "")
        title, desc = p.title.fillna("").astype(str), p.description.fillna("").astype(str).str.slice(0, 1000)
        texts = (title + " " + cat.fillna("") + " " + p.brand.fillna("").astype(str) + " " + desc).tolist()
        self.bm25_title, self.bm25_text = BM25().fit(title.tolist()), BM25().fit(texts)
        self.embedder = Embedder(embedder, dim, sbert_model).fit(texts)
        self.P = self.embedder.encode(texts)
        self.vocab_counts = dict(zip(self.bm25_title.cv.get_feature_names_out(), self.bm25_title.df.tolist()))
        self.title_l = title.str.lower().tolist(); self.brand_l = p.brand.fillna("").astype(str).str.lower().tolist()
        self.title_len = title.str.split().str.len().to_numpy(np.float32); self.desc_len = desc.str.split().str.len().fillna(0).to_numpy(np.float32)
        self.price = pd.to_numeric(p.price, errors="coerce").to_numpy(np.float32)
        self.rating = pd.to_numeric(p.rating, errors="coerce").to_numpy(np.float32)
        self.reviews = pd.to_numeric(p.review_count, errors="coerce").to_numpy(np.float32)

    def retrieve(self, query: str, k: int = 100, min_dense_sim: float = 0.25):
                 """Hybrid retrieval (BM25 + dense) fused with RRF. Returns [] when nothing genuinely matches."""
                 lists = []
                 s_b = self.bm25_text.scores_all(query)
                 if s_b.max() > 0:                                   # at least one query word exists in the catalog
                     lists.append(topk(s_b, k))
                 s_e = self.P @ self.embedder.encode([query])[0]
                 top_e = topk(s_e, k)
                 top_e = top_e[s_e[top_e] >= min_dense_sim]          # drop weak semantic matches
                 if len(top_e):
                    lists.append(top_e)
                 if not lists:
                      return np.array([], dtype=int)
                 fused = {}
                 for L in lists:
                    for r, i in enumerate(L):
                        fused[int(i)] = fused.get(int(i), 0) + 1 / (60 + r)
                 return np.array(sorted(fused, key=fused.get, reverse=True)[:k], dtype=int)


def _pair_cos(E, P, qi, pi, chunk=300_000):
    out = np.empty(len(qi), np.float32)
    for s in range(0, len(qi), chunk):
        out[s:s + chunk] = np.einsum("ij,ij->i", E[qi[s:s + chunk]], P[pi[s:s + chunk]])
    return out


def build_pair_features(pairs: pd.DataFrame, queries: pd.DataFrame, res: SearchResources) -> pd.DataFrame:
    """pairs: (query_id, product_id). queries: (query_id, query[, query_rw]). Returns a float feature frame."""
    qpos = pd.Series(np.arange(len(queries)), index=queries.query_id.values)
    qi = qpos.reindex(pairs.query_id.values).to_numpy().astype(int)
    pi = pairs.product_id.astype(str).map(res.pid2row).to_numpy().astype(int)
    raw = queries["query"].fillna("").astype(str).tolist()
    rw = queries["query_rw"].fillna("").astype(str).tolist() if "query_rw" in queries else raw
    same = rw is raw
    F = {}
    Qt, Qx = res.bm25_title.transform_q(raw), res.bm25_text.transform_q(raw)
    Qtr, Qxr = (Qt, Qx) if same else (res.bm25_title.transform_q(rw), res.bm25_text.transform_q(rw))
    F["bm25_title"] = res.bm25_title.pair_scores(Qt, qi, pi); F["bm25_text"] = res.bm25_text.pair_scores(Qx, qi, pi)
    F["bm25_title_rw"] = res.bm25_title.pair_scores(Qtr, qi, pi); F["bm25_text_rw"] = res.bm25_text.pair_scores(Qxr, qi, pi)
    F["title_overlap"] = res.bm25_title.overlap(Qt, qi, pi); F["title_overlap_rw"] = res.bm25_title.overlap(Qtr, qi, pi)
    F["text_overlap_rw"] = res.bm25_text.overlap(Qxr, qi, pi)
    E = res.embedder.encode(raw); Er = E if same else res.embedder.encode(rw)
    F["emb_cos"] = _pair_cos(E, res.P, qi, pi); F["emb_cos_rw"] = _pair_cos(Er, res.P, qi, pi)
    F["q_len"] = np.array([len(tokenize(x)) for x in raw], np.float32)[qi]
    F["title_len"], F["desc_len"] = res.title_len[pi], res.desc_len[pi]
    F["price_log"] = np.log1p(res.price[pi]); F["rating"] = res.rating[pi]; F["reviews_log"] = np.log1p(res.reviews[pi])
    ql = [x.lower() for x in raw]
    F["exact_phrase"] = np.fromiter((ql[a] in res.title_l[b] for a, b in zip(qi, pi)), np.float32, len(qi))
    F["brand_in_query"] = np.fromiter((bool(res.brand_l[b]) and res.brand_l[b] in ql[a] for a, b in zip(qi, pi)), np.float32, len(qi))
    df = pd.DataFrame(F)
    for col in ("bm25_text_rw", "emb_cos_rw"):  # within-query normalisation (strong LTR signal)
        g = df[col].groupby(qi)
        df[col + "_rel"] = df[col] - g.transform("mean")
        df[col + "_pct"] = g.rank(pct=True)
    df["bm25_text_rw_max_ratio"] = df["bm25_text_rw"] / (df["bm25_text_rw"].groupby(qi).transform("max") + 1e-9)
    return df.astype(np.float32)


def bm25_only(pairs, queries, res, text_col) -> np.ndarray:
    qpos = pd.Series(np.arange(len(queries)), index=queries.query_id.values)
    qi = qpos.reindex(pairs.query_id.values).to_numpy().astype(int)
    pi = pairs.product_id.astype(str).map(res.pid2row).to_numpy().astype(int)
    return res.bm25_text.pair_scores(res.bm25_text.transform_q(queries[text_col].fillna("").tolist()), qi, pi)


def run(args):
    products, judgments = load_df("products"), load_df("judgments")
    products = products[products.product_id.astype(str).isin(set(judgments.product_id.astype(str)))] if args.source == "esci" else products
    res = SearchResources(products, args.embedder, args.emb_dim, args.sbert_model)
    joblib.dump(res, MODELS / "resources.joblib")
    stats = dict(products_indexed=len(res.products), vocab=len(res.vocab_counts), embedder=args.embedder, emb_dim=int(res.P.shape[1]))
    print("[index]", stats)
    log_metrics("index", stats)
