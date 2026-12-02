# Home-Goods Search Intelligence Platform

End-to-end applied-ML project aligned to the Wayfair ML Intern JD: query understanding, rewriting, ranking,
recommendations, forecasting, LLM customer understanding and an agentic search assistant.

## 1. Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-optional.txt               # optional extras
```

## 2. Run it  (the ONE file to run is `run_all.py`)
```bash
python run_all.py --source demo          # 1-2 minutes, no downloads, verifies everything works
```
Outputs: `results/report.md` (all metrics in tables), `results/metrics.json`, `results/eda/*.png`, `results/personas.json`, trained models in `models/`.

Then the UI:
```bash
streamlit run app.py                     # search + recommendations + personas + metrics
uvicorn api:app --reload                 # REST API, docs at http://127.0.0.1:8000/docs
python -m src.agent "small-space living room ideas under 800"   # agent from the terminal
```

## 3. Run on the REAL datasets (needed for the resume numbers)
```bash
cd data/raw
git clone https://github.com/wayfair/WANDS.git
git lfs install && git clone https://github.com/amazon-science/esci-data.git
cd ../..

python run_all.py --source wands                                   # Wayfair WANDS (small, has categories)
python run_all.py --source esci --max_queries 20000                # Amazon ESCI (large; use 0 for all queries)
python run_all.py --source esci --max_queries 20000 --embedder sbert \
   --reviews data/raw/Home_and_Kitchen.jsonl.gz --meta data/raw/meta_Home_and_Kitchen.jsonl.gz
```
Amazon Reviews 2023 files (per category `.jsonl.gz`) come from https://amazon-reviews-2023.github.io -
download `Home_and_Kitchen` review + meta files. Without `--reviews/--meta`, the recommender, forecasting and
persona stages run on **synthetic** interactions (a warning is printed and `synthetic_interactions=True` is logged).

Useful flags: `--embedder sbert` (Sentence-BERT instead of LSA), `--bert` (DistilBERT classifier), `--t5` (T5 rewriter eval),
`--tt_epochs N`, `--only rank agent` / `--skip eda` (run selected stages), `--max_reviews`.

## 4. What each file does
| File | Stage | JD skill |
|---|---|---|
| `src/data_prep.py` | load WANDS / ESCI / Amazon Reviews / synthetic demo into unified tables | large datasets |
| `src/eda.py` | SQL (DuckDB/sqlite) + pandas EDA, plots | SQL, statistics |
| `src/features.py` | BM25 x2, embeddings, hybrid retrieval, 22 pair features | feature engineering |
| `src/rewrite.py` | spell correction, synonym expansion, autocomplete, optional T5 | NLP |
| `src/query_models.py`, `bert_classifier.py` | query category classification (TF-IDF+LR, optional DistilBERT) | classification, deep learning |
| `src/ranker.py` | LightGBM LambdaRank vs BM25/dense baselines + relevance classifier | ranking |
| `src/recommender.py` | popularity vs item-CF vs two-tower (PyTorch) | recommendations |
| `src/forecast.py` | weekly category demand: LightGBM vs seasonal-naive vs moving average (+Prophet if installed) | forecasting, regression |
| `src/personas.py` | KMeans shopper clusters named by an LLM (rule-based fallback) | LLM customer understanding |
| `src/agent.py` | understand -> plan -> hybrid retrieve -> LTR rerank -> explain (LangGraph optional) | agentic workflows |
| `src/evaluation.py` | NDCG/MRR/MAP/Recall, paired bootstrap, simulated A/B test | technical + business metrics |
| `run_all.py`, `app.py`, `api.py` | orchestrator, Streamlit UI, FastAPI | deployment |

## 5. Be honest in your resume / interview
- Numbers from `--source demo` are on **synthetic data** (built to look like the real task). Never put them on a resume.
  Run `--source wands` / `--source esci`, then quote the numbers from `results/report.md`.
- The A/B section is a **simulation** (position-based click model with assumed click/purchase rates), not real traffic. Say "simulated offline A/B".
- WANDS has no timestamps/interactions and ESCI has no categories, so recs/forecast need the Amazon Reviews files for real results.
- Interview prep: be ready to explain BM25, LambdaRank/NDCG, why within-query normalised features help, leave-last-out evaluation, in-batch negatives, and the limits of offline evaluation.
- LLM features use `ANTHROPIC_API_KEY` (model via env `LLM_MODEL`, default `claude-haiku-5-5`); everything works without a key.
