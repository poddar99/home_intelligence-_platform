"""Polished Streamlit UI for Home-Goods Search Intelligence.
Run from the project root: streamlit run app.py
"""
import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import pandas as pd
import streamlit as st

from src.agent import Agent, System
from src.recommender import recommend_user, similar_items
from src.utils import MODELS, RES, load_metrics

st.set_page_config(
    page_title="HomeGoods AI | Search Intelligence",
    page_icon="⌂",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- Visual system ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {
  --bg:#0b1020; --panel:#111a2e; --panel2:#151f35; --line:#26334d;
  --muted:#94a3b8; --text:#eef4ff; --accent:#8b9cff; --cyan:#54d6d0;
}
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 10% 0%, #1b2850 0%, #0b1020 42%, #080d19 100%); color:var(--text); }
.block-container { max-width:1420px; padding-top:2.1rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:var(--text) !important; letter-spacing:-.035em; }
.hero { padding:26px 30px; border:1px solid #2b3a5a; border-radius:22px;
  background:linear-gradient(115deg,rgba(33,48,88,.96),rgba(17,27,48,.92) 58%,rgba(20,48,62,.9));
  box-shadow:0 18px 55px rgba(0,0,0,.22); margin-bottom:22px; }
.eyebrow { color:#9eafff; font-size:12px; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
.hero-title { font-family:'Manrope',sans-serif; font-size:34px; font-weight:800; color:#f5f7ff; margin:7px 0 5px; }
.hero-sub { color:#b7c4dc; font-size:14px; }
.pill { display:inline-block; padding:6px 11px; border-radius:999px; border:1px solid #40527a;
  color:#cbd7ff; background:#1b2948; font-size:11px; margin:4px 5px 0 0; }
.metric-card { background:linear-gradient(145deg,#17233b,#111a2d); border:1px solid #2a3854;
  border-radius:16px; padding:17px 18px; min-height:105px; }
.metric-label { color:#9aabc6; font-size:12px; font-weight:600; }
.metric-value { color:#f4f7ff; font-family:'Manrope',sans-serif; font-size:27px; font-weight:800; margin-top:7px; }
.metric-note { color:#6fd8cf; font-size:11px; margin-top:2px; }
.section-head { color:#f0f4ff; font-family:'Manrope',sans-serif; font-size:19px; font-weight:750; margin:8px 0 12px; }
.result-card { background:linear-gradient(145deg,#17243b,#111a2d); border:1px solid #2a3957;
  border-radius:15px; padding:15px 17px; margin:9px 0; }
.result-title { color:#f3f6ff; font-size:15px; font-weight:700; }
.result-meta { color:#a4b4cf; font-size:12px; margin-top:5px; }
.result-why { color:#c4d0e5; font-size:13px; margin-top:8px; }
.persona-card { background:#121d32; border:1px solid #2a3957; border-radius:16px; padding:18px; height:100%; }
div[data-testid="stTabs"] button { color:#9eacc4; font-weight:600; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:#cbd4ff; border-bottom-color:#8b9cff; }
div[data-testid="stTextInput"] input, div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  background:#111b2f !important; color:#f2f5ff !important; border:1px solid #344462 !important; border-radius:11px !important;
}
div[data-testid="stTextInput"] label, div[data-testid="stSelectbox"] label { color:#c4cee0 !important; font-weight:600; }
.stButton > button { background:linear-gradient(100deg,#7588ff,#6476e8); color:white; border:0;
  border-radius:11px; padding:.55rem 1.1rem; font-weight:700; }
.stButton > button:hover { background:linear-gradient(100deg,#8a9aff,#7487ff); color:white; border:0; }
div[data-testid="stDataFrame"] { border:1px solid #2a3957; border-radius:12px; overflow:hidden; }
hr { border-color:#26334d; }
small, .stCaption { color:#9aabc6 !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_system():
    return System()

@st.cache_resource
def get_recsys():
    p = MODELS / "recsys.joblib"
    return joblib.load(p) if p.exists() else None

# Header
st.markdown("""
<div class="hero">
  <div class="eyebrow">AI-powered commerce discovery</div>
  <div class="hero-title">HomeGoods <span style="color:#9eafff">Search Intelligence</span></div>
  <div class="hero-sub">Understand shopper intent · Retrieve relevant products · Rank with learning-to-rank</div>
  <div style="margin-top:13px">
    <span class="pill">HYBRID SEARCH</span><span class="pill">LIGHTGBM RANKING</span>
    <span class="pill">PERSONALIZED DISCOVERY</span><span class="pill">AGENTIC AI</span>
  </div>
</div>
""", unsafe_allow_html=True)

try:
    system = get_system()
except FileNotFoundError:
    st.error("Trained models were not found. From the project root, run `python run_all.py --source wands` first.")
    st.stop()

agent = Agent(system)
t_search, t_recs, t_personas, t_metrics = st.tabs(
    ["✦  Agentic Search", "♡  Recommendations", "◈  Shopper Personas", "▥  Model Metrics"]
)

with t_search:
    st.markdown('<div class="section-head">Find the right product, faster</div>', unsafe_allow_html=True)
    left, right = st.columns([5, 1])
    with left:
        q = st.text_input("Describe what you're looking for", "small-space living room ideas under 800",
                          placeholder="e.g. grey velvet sofa for a small apartment")
    with right:
        st.write("")
        st.write("")
        search_clicked = st.button("Search products", use_container_width=True)
    if q:
        suggestions = system.suggester.suggest(q, 6)
        if suggestions:
            st.caption("Search suggestions  ·  " + "  /  ".join(suggestions))
        # Search on initial load and whenever the query changes / button is pressed.
        out = agent.run(q, k=10)
        if out.get("summary"):
            st.info(out["summary"])
        results = out.get("results", pd.DataFrame())
        if results is not None and len(results):
            st.markdown(f'<div class="section-head">Top matches <span style="color:#8fa0bd;font-size:13px">({len(results)} products)</span></div>', unsafe_allow_html=True)
            for rank, (_, row) in enumerate(results.iterrows(), start=1):
                title = str(row.get("title", "Product"))
                category = str(row.get("category", ""))
                price = row.get("price", None)
                rating = row.get("rating", None)
                score = row.get("score", None)
                why = str(row.get("why", ""))
                price_text = f"${float(price):,.2f}" if pd.notna(price) else "Price unavailable"
                rating_text = f"★ {float(rating):.1f}" if pd.notna(rating) else "Rating unavailable"
                score_text = f"Relevance {float(score):.3f}" if pd.notna(score) else ""
                st.markdown(f"""
                <div class="result-card">
                  <div style="display:flex;justify-content:space-between;gap:16px;align-items:flex-start">
                    <div><span style="color:#91a3ff;font-size:11px;font-weight:700">#{rank}</span>
                    <span class="result-title"> {title}</span>
                    <div class="result-meta">{category} &nbsp;·&nbsp; {rating_text} &nbsp;·&nbsp; {score_text}</div></div>
                    <div style="color:#70ded3;font-size:17px;font-weight:800;white-space:nowrap">{price_text}</div>
                  </div>
                  <div class="result-why">{why}</div>
                </div>""", unsafe_allow_html=True)
        else:
            st.warning("No products matched this query. Try a broader search.")
        with st.expander("View agent reasoning trace"):
            for line in out.get("trace", []):
                st.code(line)

with t_recs:
    rs = get_recsys()
    if rs is None:
        st.info("Run the data and recommendation pipeline to build the recommender.")
    else:
        st.markdown('<div class="section-head">Personalized product discovery</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("**Recommendations for a shopper**")
            uid = st.selectbox("Select shopper", list(rs["user_ids"][:200]))
            recs = recommend_user(rs, uid)
            rec_df = pd.DataFrame(
                [(rs["items"].title.get(i, i), round(s, 3)) for i, s in recs],
                columns=["Recommended product", "Personalization score"]
            )
            st.dataframe(rec_df, use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Similar products**")
            titles = {rs["items"].title.get(i, i): i for i in rs["item_ids"][:300]}
            pick = st.selectbox("Choose a product", list(titles))
            sim_df = pd.DataFrame(
                [(rs["items"].title.get(i, i), round(s, 3)) for i, s in similar_items(rs, titles[pick])],
                columns=["Related product", "Similarity"]
            )
            st.dataframe(sim_df, use_container_width=True, hide_index=True)
        st.caption("Recommendation quality depends on the interaction data used to train the recommender.")

with t_personas:
    f = RES / "personas.json"
    st.markdown('<div class="section-head">Understand shopper segments</div>', unsafe_allow_html=True)
    if f.exists():
        personas = json.loads(f.read_text(encoding="utf-8"))
        cols = st.columns(2, gap="large")
        for idx, p in enumerate(personas):
            with cols[idx % 2]:
                st.markdown(f"""
                <div class="persona-card">
                  <div style="color:#92a4ff;font-size:11px;font-weight:700;letter-spacing:.1em">SHOPPER SEGMENT {idx+1}</div>
                  <div style="font-family:Manrope;font-size:17px;font-weight:800;color:#f2f5ff;margin:8px 0">{p['persona_name']}</div>
                  <div style="color:#75ddd3;font-size:13px;font-weight:700">{p['n_users']:,} shoppers</div>
                  <div style="color:#c2cde0;font-size:13px;margin-top:10px">{p.get('intent','')}</div>
                  <div style="color:#9eafff;font-size:12px;margin-top:12px">Marketing insight</div>
                  <div style="color:#c2cde0;font-size:13px">{p.get('marketing_idea','')}</div>
                </div>""", unsafe_allow_html=True)
                st.write("")
    else:
        st.info("Persona results are not available yet. Run the pipeline first.")

with t_metrics:
    st.markdown('<div class="section-head">Search and model performance</div>', unsafe_allow_html=True)
    rep = RES / "report.md"
    if rep.exists():
        st.markdown(rep.read_text(encoding="utf-8"))
    else:
        st.info("Run the pipeline to generate the evaluation report.")
    eda_dir = RES / "eda"
    images = list(eda_dir.glob("*.png")) if eda_dir.exists() else []
    if images:
        st.markdown('<div class="section-head">Exploratory data analysis</div>', unsafe_allow_html=True)
        for img in images:
            st.image(str(img), use_container_width=True)

st.markdown("<hr><div style='text-align:center;color:#71819d;font-size:11px'>HOMEGOODS AI  ·  SEARCH INTELLIGENCE PLATFORM</div>", unsafe_allow_html=True)
