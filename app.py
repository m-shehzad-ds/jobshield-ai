"""JobShield Professional Edition: local research Streamlit front end."""
from pathlib import Path
import base64
import json

import streamlit as st

ROOT = Path(__file__).resolve().parent
STYLES = ROOT / "assets" / "style.css"
ICON = ROOT / "assets" / "jobshield.svg"
PAGES = ("Home", "Job Screening", "Bulk Analysis", "Analytics Dashboard", "Model Insights",
         "Prediction History", "About Project")
KEY = "jobshield_page"
ROUTE_IDS = ("home","screening","bulk","analytics","insights","history","about")

if KEY not in st.session_state:
    view = st.query_params.get("view", "home")
    st.session_state[KEY] = PAGES[ROUTE_IDS.index(view)] if view in ROUTE_IDS else "Home"

st.set_page_config(page_title="JobShield | Job ad screening", page_icon=str(ICON), layout="wide",
                   initial_sidebar_state="auto")
st.html(STYLES.read_text(encoding="utf-8"))

def go(page: str) -> None:
    st.session_state[KEY] = page

def home() -> None:
    st.html("""
<article class="js-hero" aria-labelledby="jobshield-home-title">
  <div class="js-kicker">Machine learning research prototype</div>
  <h1 id="jobshield-home-title">Screen job ads before you apply</h1>
  <p>JobShield flags text patterns associated with fraudulent listings, shows what contributed to the result, and offers verification steps. It cannot check who posted the ad.</p>
</article>""")
    a,b,_ = st.columns([1,1,2], gap="small")
    a.button("Start screening", type="primary", width="stretch", on_click=go, args=("Job Screening",))
    b.button("Explore analytics", width="stretch", on_click=go, args=("Analytics Dashboard",))
    st.subheader("What the held-out test shows")
    try:
        metrics = json.loads((ROOT / "artifacts" / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.error("Saved evaluation files are incomplete. Restore the original artifacts folder.")
    else:
        perf = [
            (f'{int(metrics["test"]):,}', 'Held-out advertisements', 'Records not used to fit the model.'),
            (f'{float(metrics["precision"]):.2%}', 'Fraud precision', 'Of ads flagged by the model, this share was labeled fraudulent.'),
            (f'{float(metrics["recall"]):.2%}', 'Fraud recall', 'Of labeled fraudulent ads, this share was flagged.'),
            (f'{float(metrics["f1"]):.2%}', 'Fraud F1', 'Balances fraud precision with fraud recall.')
        ]
        st.html('<div class="js-cards">'+''.join(
            f'<article class="js-card"><strong class="js-stat">{v}</strong><b>{label}</b><p>{d}</p></article>'
            for v,label,d in perf)+'</div>')
        missed = int(metrics["matrix"][1][0])
        st.caption(f"The model missed {missed} fraudulent ads in this test. A result with no fraud flag is not a clearance to apply.")
    st.subheader("How JobShield works")
    st.html("""
<div class="js-cards">
  <article class="js-card"><strong>01 · Enter</strong><p>Paste a public advertisement, fill in its fields, use a fictional example, or upload a CSV.</p></article>
  <article class="js-card"><strong>02 · Screen</strong><p>JobShield turns the text into TF-IDF features. The original Linear SVM decides whether to flag it.</p></article>
  <article class="js-card"><strong>03 · Verify</strong><p>Review model terms and separate warning rules, then verify the employer through its official channels.</p></article>
</div>""")
    st.caption("Collaborative research project · AI-assisted implementation and documentation")

logo = base64.b64encode(ICON.read_bytes()).decode("ascii")
with st.sidebar:
    st.html(f'<div class="js-brand"><img src="data:image/svg+xml;base64,{logo}" alt="" width="40" height="40"><div>JobShield<small>Professional Edition</small></div></div>')
    page = st.radio("Project navigation", PAGES, key=KEY)
    st.divider()
    st.caption("Use public ad text only. Remove names, phone numbers, and other personal details before entering text.")

if page == "Home":
    home()
elif page in ("Job Screening","Bulk Analysis","Prediction History"):
    import screening_pages as pages
    {"Job Screening": pages.render_screening, "Bulk Analysis": pages.render_bulk,
     "Prediction History": pages.render_history}[page]()
else:
    import analytics_pages as pages
    if page == "Analytics Dashboard":
        from safe_model import load_verified_model

        @st.cache_resource
        def analytics_baseline(path):
            return load_verified_model(path)

        try:
            m = analytics_baseline(ROOT / "model" / "model.joblib")
        except (OSError, ValueError, RuntimeError):
            m = None
        pages.render_analytics(model=m)
    elif page == "Model Insights":
        pages.render_insights()
    else:
        pages.render_about()

st.html(f'<footer class="js-footer" data-jobshield-ready="{PAGES.index(page)}">JobShield · Research screening prototype. Results are not employer verification, fraud probabilities, or legal advice.</footer>')
