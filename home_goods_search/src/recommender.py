"""Stage 7 - recommendations: popularity vs item-item CF vs two-tower neural model (PyTorch). Leave-last-out evaluation."""
from __future__ import annotations
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from .utils import MODELS, SEED, load_df, log_metrics


def build_matrix(inter, max_items=30000, min_user=3):
    inter = inter.sort_values("ts")
    top = inter.item_id.value_counts().head(max_items).index
    inter = inter[inter.item_id.isin(top)]
    inter = inter[inter.groupby("user_id").item_id.transform("size") >= min_user]
    users, items = inter.user_id.unique(), inter.item_id.unique()
    u2i, i2i = {u: i for i, u in enumerate(users)}, {x: i for i, x in enumerate(items)}
    inter = inter.assign(u=inter.user_id.map(u2i), i=inter.item_id.map(i2i))
    last = inter.groupby("u").tail(1)                       # leave-last-out
    train = inter.drop(last.index)
    X = sparse.csr_matrix((np.ones(len(train), np.float32), (train.u, train.i)), shape=(len(users), len(items)))
    X.data[:] = 1
    return users, items, X, last.u.to_numpy(), last.i.to_numpy(), train


class ItemCF:
    def __init__(self, topk=50):
        self.topk = topk

    def fit(self, X):
        Xn = normalize(X, axis=0)
        S = (Xn.T @ Xn).tocsr(); S.setdiag(0); S.eliminate_zeros()
        rows, cols, vals = [], [], []
        for r in range(S.shape[0]):
            a, b = S.indptr[r], S.indptr[r + 1]
            if b == a: continue
            d, c = S.data[a:b], S.indices[a:b]
            if len(d) > self.topk:
                keep = np.argpartition(-d, self.topk)[:self.topk]; d, c = d[keep], c[keep]
            rows += [r] * len(d); cols += c.tolist(); vals += d.tolist()
        self.S = sparse.csr_matrix((vals, (rows, cols)), shape=S.shape, dtype=np.float32)
        return self

    def scores(self, Xhist):
        return (Xhist @ self.S).toarray()


def evaluate(score_fn, X, tu, ti, k=10, chunk=1000, max_users=5000):
    rng = np.random.default_rng(SEED)
    sel = rng.permutation(len(tu))[:max_users]; tu, ti = tu[sel], ti[sel]
    hr = nd = mrr = 0.0
    for s in range(0, len(tu), chunk):
        u, t = tu[s:s + chunk], ti[s:s + chunk]
        S = score_fn(u).astype(np.float32)
        coo = X[u].tocoo(); S[coo.row, coo.col] = -1e9           # never recommend seen items
        tv = S[np.arange(len(u)), t]
        rank = (S > tv[:, None]).sum(1) + 1
        hit = rank <= k
        hr += hit.sum(); nd += (hit / np.log2(rank + 1)).sum(); mrr += (hit / rank).sum()
    n = len(tu)
    return {f"hit_rate@{k}": float(hr / n), f"ndcg@{k}": float(nd / n), f"mrr@{k}": float(mrr / n), "n_users": int(n)}


def train_two_tower(train, n_users, n_items, dim=64, epochs=10, bs=1024, lr=2e-3, temp=0.07):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(SEED)
    class Tower(nn.Module):
        def __init__(self, n):
            super().__init__(); self.e = nn.Embedding(n, dim); self.m = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        def forward(self, x):
            h = self.e(x); return F.normalize(h + self.m(h), dim=-1)
    ut, it = Tower(n_users), Tower(n_items)
    opt = torch.optim.Adam(list(ut.parameters()) + list(it.parameters()), lr=lr)
    u_all, i_all = torch.tensor(train.u.to_numpy()), torch.tensor(train.i.to_numpy())
    for ep in range(epochs):
        perm = torch.randperm(len(u_all)); tot = 0
        for s in range(0, len(perm), bs):
            ix = perm[s:s + bs]
            logits = ut(u_all[ix]) @ it(i_all[ix]).T / temp                       # in-batch negatives
            loss = F.cross_entropy(logits, torch.arange(len(ix))); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        if ep % 3 == 2 or ep == epochs - 1:
            print(f"[recs] two-tower epoch {ep + 1}/{epochs} loss={tot / max(1, len(perm) // bs):.4f}")
    with torch.no_grad():
        return ut(torch.arange(n_users)).numpy(), it(torch.arange(n_items)).numpy()


def run(args):
    inter, items = load_df("interactions"), load_df("items")
    users, item_ids, X, tu, ti, train = build_matrix(inter)
    print(f"[recs] users={len(users)} items={len(item_ids)} train_interactions={X.nnz}")
    pop = np.asarray(X.sum(0)).ravel()
    rep = {"popularity": evaluate(lambda u: np.tile(pop, (len(u), 1)), X, tu, ti)}
    cf = ItemCF().fit(X)
    rep["item_item_cf"] = evaluate(lambda u: cf.scores(X[u]), X, tu, ti)
    art = dict(user_ids=users, item_ids=item_ids, X=X, S=cf.S, items=items[items.item_id.isin(set(item_ids))].set_index("item_id"))
    try:
        U, I = train_two_tower(train, len(users), len(item_ids), epochs=args.tt_epochs)
        rep["two_tower"] = evaluate(lambda u: U[u] @ I.T, X, tu, ti)
        art.update(user_vecs=U, item_vecs=I)
    except ImportError:
        print("[recs] torch not installed -> two-tower skipped (pip install torch)")
    print("[recs]", {k: (round(v["hit_rate@10"], 4), round(v["ndcg@10"], 4)) for k, v in rep.items()}, "(hit@10, ndcg@10)")
    joblib.dump(art, MODELS / "recsys.joblib"); log_metrics("recommendation", rep)


def similar_items(art, item_id, k=8):
    j = int(np.where(art["item_ids"] == item_id)[0][0]); row = art["S"][j]
    o = np.argsort(-row.data)[:k]
    return [(art["item_ids"][row.indices[x]], float(row.data[x])) for x in o]


def recommend_user(art, user_id, k=8):
    u = int(np.where(art["user_ids"] == user_id)[0][0]); s = (art["X"][u] @ art["S"]).toarray().ravel()
    s[art["X"][u].indices] = -1e9
    return [(art["item_ids"][i], float(s[i])) for i in np.argsort(-s)[:k]]
