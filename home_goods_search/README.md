# Home-Goods Search Intelligence

An end-to-end search and discovery platform for home goods. It turns natural-language shopper queries into relevant products, personalized recommendations, demand forecasts, and clear explanations.

## What It Can Do

- **Understand intent** - Corrects and expands queries, predicts categories, and extracts shopping intent.
- **Find the right products** - Combines BM25, embeddings, and hybrid retrieval.
- **Rank for relevance** - Uses pairwise features and LightGBM LambdaRank to improve search results.
- **Personalize discovery** - Supports popularity, item-based collaborative filtering, and two-tower recommendations.
- **Explain recommendations** - Highlights why a product fits the shopper's query and preferences.
- **Forecast demand** - Compares LightGBM against seasonal and moving-average baselines.
- **Explore customer personas** - Groups shoppers by behavior and generates interpretable persona summaries.
- **Answer through an agent** - Coordinates search, ranking, explanation, and follow-up questions.

## Quick Start

### 1. Create the environment

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional models and integrations can be installed with:

```bash
pip install -r requirements-optional.txt
```

### 2. Run the demo

```bash
python run_all.py --source demo
```

The demo builds a small synthetic catalog and interaction set, trains the pipeline, and generates reports in about one to two minutes.

Key outputs include:

| Output | Description |
|---|---|
| `results/report.md` | Model metrics and generated analysis |
| `results/metrics.json` | Machine-readable evaluation results |
| `results/eda/*.png` | Exploratory data analysis charts |
| `results/personas.json` | Discovered shopper personas |
| `models/` | Saved indexes and trained models |

## Explore the Platform

**Interactive dashboard**

```bash
streamlit run app.py
```

**REST API**

```bash
uvicorn api:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

**Search agent**

```bash
python -m src.agent "small-space living room ideas under $800"
```

## Search Flow

```text
Shopper query
     |
     v
Rewrite + classify
     |
     v
BM25 + embedding retrieval
     |
     v
Feature engineering
     |
     v
LightGBM LambdaRank
     |
     v
Ranked, explainable products
```

The same orchestration layer connects search with recommendations, forecasting, personas, reporting, and agent-based interactions.

## Real Datasets

The demo is useful for validating the end-to-end workflow. WANDS and ESCI provide real search relevance datasets for fuller evaluations.

### WANDS

```bash
git clone https://github.com/wayfair/WANDS.git data/raw/WANDS
python run_all.py --source wands
```

### ESCI

```bash
git clone https://github.com/amazon-science/esci-data.git data/raw/esci-data
python run_all.py --source esci --max_queries 20000
```

Use `--max_queries 0` to process all ESCI queries.

### Amazon Reviews

For reviews-based recommendations and demand forecasting, download the matching Home and Kitchen review and metadata files from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), then run:

```bash
python run_all.py --source esci --max_queries 20000 \
  --reviews data/raw/Home_and_Kitchen.jsonl.gz \
  --meta data/raw/meta_Home_and_Kitchen.jsonl.gz
```

Without review and metadata files, the recommender, forecast, and persona stages fall back to generated interactions.

## Pipeline Components

| Area | Modules | Highlights |
|---|---|---|
| Data preparation | `src/data_prep.py` | Unified loading for demo, WANDS, ESCI, and Amazon Reviews |
| Exploratory analysis | `src/eda.py` | SQL-based analysis, statistics, and visual reports |
| Search index | `src/features.py` | BM25, embeddings, hybrid retrieval, and ranking features |
| Query rewriting | `src/rewrite.py` | Spelling correction, synonym expansion, and autocomplete |
| Query understanding | `src/query_models.py`, `src/bert_classifier.py` | TF-IDF, logistic regression, and optional DistilBERT |
| Ranking | `src/ranker.py` | LambdaRank with BM25 and dense baselines |
| Recommendations | `src/recommender.py` | Popularity, item-CF, and a PyTorch two-tower model |
| Forecasting | `src/forecast.py` | LightGBM, seasonal-naive, and moving-average baselines |
| Personas | `src/personas.py` | KMeans shopper groups with rule-based or LLM-generated names |
| Agent | `src/agent.py` | Intent understanding, planning, retrieval, reranking, and explanations |
| Evaluation | `src/evaluation.py` | NDCG, MRR, MAP, recall, bootstrap analysis, and offline A/B simulation |
| Interfaces | `run_all.py`, `app.py`, `api.py` | Pipeline orchestrator, dashboard, and REST API |

## Useful Commands

```bash
# Choose a different embedding model
python run_all.py --source demo --embedder sbert

# Enable DistilBERT query classification
python run_all.py --source demo --bert

# Evaluate a T5-based rewriter
python run_all.py --source demo --t5

# Run only selected stages
python run_all.py --source demo --only rank agent

# Skip a stage
python run_all.py --source demo --skip eda

# Limit processed reviews
python run_all.py --source esci --reviews data/raw/Home_and_Kitchen.jsonl.gz --max_reviews 500000
```

## Optional LLM Features

Set an Anthropic API key to enable LLM-enhanced rewriting, persona naming, and explanations:

```bash
ANTHROPIC_API_KEY=your-key
LLM_MODEL=claude-haiku-5-5
```

The project includes fallbacks, so the core pipeline remains usable without an API key.

## Repository Layout

```text
.
├── app.py                 # Streamlit interface
├── api.py                 # FastAPI service
├── run_all.py             # Pipeline orchestrator
├── src/
│   ├── data_prep.py       # Dataset loading
│   ├── eda.py             # Exploration and reporting
│   ├── features.py        # Retrieval and ranking features
│   ├── rewrite.py         # Query rewriting
│   ├── query_models.py    # Query classification
│   ├── ranker.py          # Learning-to-rank
│   ├── recommender.py     # Personalized recommendations
│   ├── forecast.py        # Demand forecasting
│   ├── personas.py        # Shopper segmentation
│   ├── agent.py           # Agentic search flow
│   └── evaluation.py      # Metrics and offline experiments
├── data/                  # Raw and processed datasets
├── models/                # Saved models and indexes
└── results/               # Reports, charts, and metrics
```
