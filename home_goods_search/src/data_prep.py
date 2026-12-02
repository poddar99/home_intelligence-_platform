"""Stage 1 - build the unified tables from demo / WANDS / ESCI (+ optional Amazon Reviews 2023).

Output tables (data/processed):
  products(product_id,title,description,category,brand,price,rating,review_count)
  queries(query_id,query,query_category,split)
  judgments(query_id,product_id,grade)           grade: 3=exact 2=partial/substitute 1=complement 0=irrelevant
  interactions(user_id,item_id,rating,ts)  items(item_id,title,category,price)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .utils import SEED, save_df, log_metrics

# ----------------------------------------------------------------------------- synthetic demo
CATALOG = {  # category: (product nouns, median price, room)
    "sofa": (["sofa", "sectional sofa", "loveseat"], 700, "living room"),
    "coffee table": (["coffee table", "cocktail table"], 200, "living room"),
    "tv stand": (["tv stand", "media console"], 250, "living room"),
    "rug": (["area rug", "runner rug"], 150, "living room"),
    "floor lamp": (["floor lamp", "arc lamp"], 90, "living room"),
    "bed": (["platform bed", "bed frame", "upholstered bed"], 500, "bedroom"),
    "nightstand": (["nightstand", "bedside table"], 120, "bedroom"),
    "dresser": (["dresser", "chest of drawers"], 350, "bedroom"),
    "mattress": (["memory foam mattress", "hybrid mattress"], 600, "bedroom"),
    "curtain": (["curtain panel", "blackout curtain"], 40, "bedroom"),
    "desk": (["office desk", "writing desk", "computer desk"], 250, "office"),
    "office chair": (["office chair", "ergonomic chair"], 200, "office"),
    "bookcase": (["bookcase", "bookshelf"], 180, "office"),
    "dining table": (["dining table", "kitchen table"], 450, "dining room"),
    "dining chair": (["dining chair", "parsons chair"], 90, "dining room"),
    "bar stool": (["bar stool", "counter stool"], 110, "dining room"),
    "patio set": (["patio set", "outdoor sofa set"], 800, "patio"),
    "lounge chair": (["outdoor lounge chair", "chaise lounge"], 220, "patio"),
    "wall mirror": (["wall mirror", "floor mirror"], 130, "hallway"),
    "storage bench": (["storage bench", "entryway bench"], 140, "hallway"),
    "bathroom vanity": (["bathroom vanity", "vanity cabinet"], 500, "bathroom"),
    "shower curtain": (["shower curtain", "bath curtain"], 25, "bathroom"),
}
SYN_Q = {"sofa": ["couch"], "tv stand": ["tv console", "entertainment center"], "rug": ["carpet"],
         "nightstand": ["bedside table"], "dresser": ["chest of drawers"], "bookcase": ["bookshelf"],
         "curtain": ["drapes"], "bar stool": ["barstool"], "desk": ["work table"], "bed": ["bedframe"]}
COLORS = ["black", "white", "grey", "beige", "navy", "green", "brown", "blue", "walnut", "oak"]
MATERIALS = ["velvet", "leather", "linen", "wood", "metal", "glass", "rattan", "fabric"]
STYLES = ["modern", "farmhouse", "mid-century", "industrial", "rustic", "minimalist", "traditional"]
BRANDS = ["Nordhaven", "Oakleaf", "Casaluna", "Brightwood", "Urbanique", "Maplestone", "Hearthly", "Lumora"]


def _typo(q: str, rng) -> str:
    toks = q.split()
    cand = [i for i, t in enumerate(toks) if len(t) >= 5 and t.isalpha()]
    if not cand:
        return q
    i = int(rng.choice(cand)); t = toks[i]; j = int(rng.integers(1, len(t) - 1))
    op = int(rng.integers(4))
    if op == 0:
        t = t[:j] + t[j + 1] + t[j] + t[j + 2:]          # swap
    elif op == 1:
        t = t[:j] + t[j + 1:]                              # drop
    elif op == 2:
        t = t[:j] + t[j] + t[j:]                           # duplicate
    else:
        t = t[:j] + "aeiou"[int(rng.integers(5))] + t[j + 1:]  # replace
    toks[i] = t
    return " ".join(toks)


def make_demo(n_products=4000, n_queries=500, n_users=3000, seed=SEED):
    rng = np.random.default_rng(seed)
    cats = list(CATALOG)
    cat_w = rng.dirichlet(np.ones(len(cats)) * 3)
    prod, attrs = [], []
    for i in range(n_products):
        cat = cats[rng.choice(len(cats), p=cat_w)]
        nouns, pmed, room = CATALOG[cat]
        noun = str(rng.choice(nouns)); color, mat, style = (str(rng.choice(x)) for x in (COLORS, MATERIALS, STYLES))
        brand = str(rng.choice(BRANDS)); size = str(rng.choice(["small", "compact", "large", "", "", ""]))
        title = " ".join(x for x in [brand, size, style, color, mat, noun] if x)
        desc = (f"This {style} {noun} in {color} {mat} is designed for the {room}. "
                f"Easy assembly, durable construction and a {size or 'standard'} footprint.")
        prod.append(dict(product_id=f"P{i:05d}", title=title, description=desc, category=cat, brand=brand,
                         price=round(float(pmed * rng.lognormal(0, 0.5)), 2),
                         rating=round(float(np.clip(rng.normal(4.2, 0.5), 1, 5)), 2),
                         review_count=int(rng.lognormal(4, 1.2))))
        attrs.append(dict(color=color, material=mat, style=style, size=size, room=room))
    products = pd.DataFrame(prod)
    by_cat = {c: np.where(products.category == c)[0] for c in cats}
    by_room = {}
    for i, a in enumerate(attrs):
        by_room.setdefault(a["room"], []).append(i)

    # ---- queries + graded judgments
    qrows, jrows = [], []
    for qid in range(n_queries):
        cat = cats[rng.choice(len(cats), p=cat_w)]
        pat = str(rng.choice(["c", "col", "sty", "mat", "colmat", "room", "size", "stycol"]))
        want = {}
        if "col" in pat: want["color"] = str(rng.choice(COLORS))
        if "mat" in pat: want["material"] = str(rng.choice(MATERIALS))
        if "sty" in pat: want["style"] = str(rng.choice(STYLES))
        if pat == "size": want["size"] = str(rng.choice(["small", "large"]))
        term = cat
        if cat in SYN_Q and rng.random() < 0.35:
            term = str(rng.choice(SYN_Q[cat]))
        q = " ".join(x for x in [want.get("size"), want.get("style"), want.get("color"), want.get("material"), term] if x)
        room = CATALOG[cat][2]
        if pat == "room":
            q += f" for {room}"
        if rng.random() < 0.15:
            q = _typo(q, rng)
        same = by_cat[cat]
        match = np.array([i for i in same if all(attrs[i][k] == v for k, v in want.items())], dtype=int)
        other = np.array([i for i in same if i not in set(match)], dtype=int)
        pool = list(rng.permutation(match)[:10]) + list(rng.permutation(other)[: 25 - min(10, len(match))])
        comp = [i for i in by_room[room] if products.category[i] != cat]
        pool += list(rng.permutation(comp)[:5]) + list(rng.integers(0, n_products, 15))
        seen = set()
        for i in pool:
            i = int(i)
            if i in seen: continue
            seen.add(i)
            if products.category[i] == cat:
                full = all(attrs[i][k] == v for k, v in want.items())
                if want:
                    g = 3 if full else (2 if any(attrs[i][k] == v for k, v in want.items()) else 1)
                else:
                    g = 3 if products.rating[i] >= 4.0 else 2
            elif attrs[i]["room"] == room:
                g = 1
            else:
                g = 0
            if rng.random() < 0.05:
                g = int(np.clip(g + rng.choice([-1, 1]), 0, 3))
            jrows.append((qid, products.product_id[i], g))
        qrows.append((qid, q, cat))
    queries = pd.DataFrame(qrows, columns=["query_id", "query", "query_category"])
    judgments = pd.DataFrame(jrows, columns=["query_id", "product_id", "grade"])

    # ---- interactions (users with favourite categories, seasonality)
    peak = {c: rng.integers(0, 365) for c in cats}
    days = pd.date_range("2023-01-01", "2024-12-30")
    doy = days.dayofyear.to_numpy()
    pop = rng.lognormal(0, 1, n_products)
    inter = []
    for u in range(n_users):
        favs = rng.choice(len(cats), 2, replace=False, p=cat_w)
        for _ in range(5 + rng.poisson(14)):
            if rng.random() < 0.75:
                c = cats[int(rng.choice(favs))]
                idx = by_cat[c]; p = pop[idx] / pop[idx].sum()
                item = int(rng.choice(idx, p=p)); fav = 1
            else:
                item = int(rng.integers(n_products)); c = products.category[item]; fav = 0
            w = 1 + 0.6 * np.sin(2 * np.pi * (doy - peak[c]) / 365); w = w / w.sum()
            inter.append((f"U{u:05d}", products.product_id[item],
                          int(np.clip(rng.normal(4.3 if fav else 3.4, 0.9), 1, 5).round()), days[int(rng.choice(len(days), p=w))]))
    interactions = pd.DataFrame(inter, columns=["user_id", "item_id", "rating", "ts"])
    items = products[["product_id", "title", "category", "price"]].rename(columns={"product_id": "item_id"})
    return products, queries, judgments, interactions, items


# ----------------------------------------------------------------------------- real datasets
def load_wands(wdir: str):
    d = Path(wdir)
    d = d / "dataset" if (d / "dataset").exists() else d
    pr = pd.read_csv(d / "product.csv", sep="\t"); q = pd.read_csv(d / "query.csv", sep="\t"); lb = pd.read_csv(d / "label.csv", sep="\t")
    desc = pr.get("product_description", pd.Series("", index=pr.index)).fillna("") + " " + pr.get("product_features", pd.Series("", index=pr.index)).fillna("")
    products = pd.DataFrame(dict(product_id=pr.product_id.astype(str), title=pr.product_name.fillna(""), description=desc.str.slice(0, 2000),
                                 category=pr.get("product_class", pd.Series("unknown", index=pr.index)).fillna("unknown"), brand="",
                                 price=np.nan, rating=pr.get("average_rating"), review_count=pr.get("review_count")))
    gmap = lambda s: 3 if "exact" in s.lower() else (2 if "partial" in s.lower() else 0)
    judgments = pd.DataFrame(dict(query_id=lb.query_id, product_id=lb.product_id.astype(str), grade=lb.label.map(gmap)))
    queries = q[["query_id", "query"]].copy()
    if "query_class" in q:
        queries["query_category"] = q.query_class.fillna("unknown")
    else:
        top = (judgments[judgments.grade == 3].merge(products[["product_id", "category"]], on="product_id")
               .groupby("query_id").category.agg(lambda s: s.value_counts().index[0]))
        queries["query_category"] = queries.query_id.map(top).fillna("unknown")
    return products, queries, judgments


def load_esci(edir: str, max_queries: int, seed=SEED):
    d = Path(edir) / "shopping_queries_dataset"
    d = d if d.exists() else Path(edir)
    ex = pd.read_parquet(d / "shopping_queries_dataset_examples.parquet")
    pr = pd.read_parquet(d / "shopping_queries_dataset_products.parquet")
    ex = ex[(ex.product_locale == "us") & (ex.large_version == 1)]
    qids = ex.query_id.drop_duplicates()
    if max_queries and len(qids) > max_queries:
        qids = qids.sample(max_queries, random_state=seed)
    ex = ex[ex.query_id.isin(set(qids))]
    df = ex.merge(pr, on=["product_locale", "product_id"], how="left")
    gmap = {"E": 3, "S": 2, "C": 1, "I": 0}
    judgments = pd.DataFrame(dict(query_id=df.query_id, product_id=df.product_id.astype(str), grade=df.esci_label.map(gmap))).drop_duplicates(["query_id", "product_id"])
    p = df.drop_duplicates("product_id")
    desc = p.product_bullet_point.fillna("") + " " + p.product_description.fillna("")
    products = pd.DataFrame(dict(product_id=p.product_id.astype(str), title=p.product_title.fillna(""), description=desc.str.slice(0, 1500),
                                 category="unknown", brand=p.product_brand.fillna(""), price=np.nan, rating=np.nan, review_count=np.nan))
    queries = ex.drop_duplicates("query_id")[["query_id", "query"]].copy()
    queries["query_category"] = "unknown"
    return products, queries, judgments


def load_amazon_reviews(reviews_path, meta_path, max_reviews=1_000_000):
    rv = pd.read_json(reviews_path, lines=True, nrows=max_reviews)[["user_id", "parent_asin", "rating", "timestamp"]]
    rv = rv.rename(columns={"parent_asin": "item_id"}); rv["ts"] = pd.to_datetime(rv.timestamp, unit="ms")
    for _ in range(2):  # 5-core filter
        rv = rv[rv.groupby("user_id").item_id.transform("size") >= 5]
        rv = rv[rv.groupby("item_id").user_id.transform("size") >= 5]
    keep, chunks = set(rv.item_id), []
    for ch in pd.read_json(meta_path, lines=True, chunksize=200_000):
        chunks.append(ch[ch.parent_asin.isin(keep)][["parent_asin", "title", "main_category", "price"]])
    meta = pd.concat(chunks).rename(columns={"parent_asin": "item_id", "main_category": "category"})
    meta["price"] = pd.to_numeric(meta.price, errors="coerce"); meta["category"] = meta.category.fillna("unknown")
    return rv[["user_id", "item_id", "rating", "ts"]].reset_index(drop=True), meta.drop_duplicates("item_id").reset_index(drop=True)


def run(args):
    rng = np.random.default_rng(SEED)
    synthetic_inter = False
    if args.source == "demo":
        products, queries, judgments, inter, items = make_demo(args.demo_products, args.demo_queries, args.demo_users)
        synthetic_inter = True
    else:
        products, queries, judgments = load_wands(args.wands_dir) if args.source == "wands" else load_esci(args.esci_dir, args.max_queries)
        if args.reviews and args.meta:
            inter, items = load_amazon_reviews(args.reviews, args.meta, args.max_reviews)
        else:
            print("[WARN] --reviews/--meta not given: recommender, forecasting and persona stages will run on SYNTHETIC interactions.")
            _, _, _, inter, items = make_demo(2000, 50, 3000)
            synthetic_inter = True
    queries = queries.reset_index(drop=True)
    queries["split"] = rng.choice(["train", "valid", "test"], size=len(queries), p=[0.7, 0.15, 0.15])
    judgments = judgments[judgments.query_id.isin(set(queries.query_id)) & judgments.product_id.isin(set(products.product_id))]
    for n, d in dict(products=products, queries=queries, judgments=judgments, interactions=inter, items=items).items():
        save_df(d, n)
    stats = dict(source=args.source, products=len(products), queries=len(queries), judgments=len(judgments),
                 interactions=len(inter), users=inter.user_id.nunique(), synthetic_interactions=synthetic_inter)
    print("[data]", stats)
    log_metrics("data", stats)
