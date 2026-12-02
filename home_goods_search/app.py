"""Streamlit demo UI.   Run:  streamlit run app.py   (after `python run_all.py`)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib, pandas as pd, streamlit as st
from src.agent import Agent, System
from src.recommender import recommend_user, similar_items
from src.utils import MODELS, RES, load_metrics

st.set_page_config(page_title="Home-Goods Search Intelligence", layout="wide")
st.title("Home-Goods Search Intelligence Platform")


@st.cache_resource
def get_system():
    return System()


@st.cache_resource
def get_recsys():
    p = MODELS / "recsys.joblib"
    return joblib.load(p) if p.exists() else None


try:
    system = get_system()
except FileNotFoundError:
    st.error("Models not found. Run `python run_all.py --source demo` first."); st.stop()
agent = Agent(system)
t_search, t_recs, t_personas, t_metrics = st.tabs(["Agentic search", "Recommendations", "Shopper personas", "Metrics"])

with t_search:
    q = st.text_input("Search (try: 'small-space living room ideas under 800', 'couch grey velvet', 'gery velvt sofa')", "small-space living room ideas")
    if q:
        sug = system.suggester.suggest(q, 6)
        if sug: st.caption("Suggestions: " + " · ".join(sug))
        out = agent.run(q, k=10)
        st.write(out["summary"])
        if len(out["results"]):
            st.dataframe(out["results"][["title", "category", "price", "rating", "score", "why"]], use_container_width=True)
        with st.expander("Agent trace"):
            for line in out["trace"]: st.code(line)

with t_recs:
    rs = get_recsys()
    if rs is None: st.info("Run the pipeline to build the recommender.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            uid = st.selectbox("User", list(rs["user_ids"][:200]))
            recs = recommend_user(rs, uid)
            st.write("Recommended for this user")
            st.dataframe(pd.DataFrame([(rs["items"].title.get(i, i), round(s, 3)) for i, s in recs], columns=["item", "score"]))
        with c2:
            titles = {rs["items"].title.get(i, i): i for i in rs["item_ids"][:300]}
            pick = st.selectbox("Item", list(titles))
            st.write("Customers also viewed / bought")
            st.dataframe(pd.DataFrame([(rs["items"].title.get(i, i), round(s, 3)) for i, s in similar_items(rs, titles[pick])], columns=["item", "similarity"]))

with t_personas:
    f = RES / "personas.json"
    if f.exists():
        import json
        for p in json.loads(f.read_text()):
            st.subheader(f"{p['persona_name']}  ({p['n_users']} users, labelled by {p['labelled_by']})")
            st.write(p["intent"]); st.caption("Marketing idea: " + p["marketing_idea"])

with t_metrics:
    rep = RES / "report.md"
    st.markdown(rep.read_text() if rep.exists() else "Run the pipeline first.")
    for img in (RES / "eda").glob("*.png"): st.image(str(img))
