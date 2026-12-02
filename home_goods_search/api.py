"""FastAPI service.   Run:  uvicorn api:app --reload      Docs at http://127.0.0.1:8000/docs"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
from fastapi import FastAPI, HTTPException
from src.agent import Agent, System
from src.recommender import similar_items
from src.utils import MODELS

app = FastAPI(title="Home-Goods Search API")
system = System(); agent = Agent(system)
recsys = joblib.load(MODELS / "recsys.joblib") if (MODELS / "recsys.joblib").exists() else None


@app.get("/search")
def search(q: str, k: int = 10, price_max: float | None = None):
    out = agent.run(q, k=k, price_max=price_max)
    cols = [c for c in ["product_id", "title", "category", "price", "rating", "score", "why"] if c in out["results"]]
    return {"summary": out["summary"], "trace": out["trace"], "results": out["results"][cols].to_dict("records")}


@app.get("/suggest")
def suggest(prefix: str, k: int = 6):
    return {"suggestions": system.suggester.suggest(prefix, k)}


@app.get("/rewrite")
def rewrite(q: str):
    return system.rewriter.rewrite(q)


@app.get("/similar")
def similar(item_id: str, k: int = 8):
    if recsys is None: raise HTTPException(503, "recommender not built")
    try: return {"similar": similar_items(recsys, item_id, k)}
    except IndexError: raise HTTPException(404, "unknown item_id")
