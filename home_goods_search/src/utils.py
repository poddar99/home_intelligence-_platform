"""Shared helpers: paths, IO, metric logging, SQL runner."""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RAW, PROC = ROOT / "data", ROOT / "data" / "raw", ROOT / "data" / "processed"
RES, MODELS = ROOT / "results", ROOT / "models"
for _p in (RAW, PROC, RES, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(s) -> list[str]:
    return TOKEN_RE.findall(str(s).lower())


def save_df(df: pd.DataFrame, name: str):
    pq, pk = PROC / f"{name}.parquet", PROC / f"{name}.pkl"
    for p in (pq, pk):
        if p.exists():
            p.unlink()
    try:
        df.to_parquet(pq, index=False)
    except Exception:  # pyarrow missing -> fall back to pickle
        df.to_pickle(pk)


def load_df(name: str) -> pd.DataFrame:
    for p, fn in ((PROC / f"{name}.parquet", pd.read_parquet), (PROC / f"{name}.pkl", pd.read_pickle)):
        if p.exists():
            return fn(p)
    raise FileNotFoundError(f"{name} not found in {PROC}. Run the earlier pipeline stages first (python run_all.py).")


def _j(o):
    return o.item() if hasattr(o, "item") else str(o)


def _flatten(d, prefix=""):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from _flatten(v, key + "_")
        elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            yield key, float(v)


def log_metrics(stage: str, metrics: dict):
    """Always writes results/metrics.json; also logs to MLflow when it is installed."""
    f = RES / "metrics.json"
    data = json.loads(f.read_text()) if f.exists() else {}
    data[stage] = metrics
    f.write_text(json.dumps(data, indent=2, default=_j))
    try:
        import mlflow
        mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
        mlflow.set_experiment("home-goods-search")
        with mlflow.start_run(run_name=stage):
            for k, v in _flatten(metrics):
                if np.isfinite(v):
                    mlflow.log_metric(re.sub(r"[^\w\-. /]", "_", k), v)
    except Exception:
        pass


def load_metrics() -> dict:
    f = RES / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}


def run_sql(sql: str, **tables) -> pd.DataFrame:
    """Run SQL over DataFrames. Uses DuckDB if installed, otherwise the built-in sqlite3."""
    try:
        import duckdb
        con = duckdb.connect()
        for k, v in tables.items():
            con.register(k, v)
        return con.execute(sql).df()
    except ImportError:
        import sqlite3
        con = sqlite3.connect(":memory:")
        for k, v in tables.items():
            v.to_sql(k, con, index=False)
        return pd.read_sql_query(sql, con)


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]
