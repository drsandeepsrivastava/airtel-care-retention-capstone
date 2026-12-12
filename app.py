"""Part E4: the care console, plus a read-only tour of every Part's committed outputs. Offline: no key, no network.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store, rank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
EXAMPLES = ["What is the early closure fee on a two year contract?",
            "What credit do I get for an outage?",
            "When is my bill generated and when is it due?"]

# Colours use transparency so the page reads well in both the light and the dark theme.
STYLE = """
<style>
.block-container {padding-top: 2rem; max-width: 1000px;}
h1 {color: #E40000 !important; font-weight: 800; letter-spacing: -0.5px; margin-bottom: 0;}
.subtitle {opacity: 0.75; font-size: 1.02rem; margin: 0.2rem 0 1rem 0;}
.chips {display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 1rem;}
.chip {background: rgba(228, 0, 0, 0.10); color: #E40000; border: 1px solid rgba(228, 0, 0, 0.30);
       border-radius: 999px; padding: 0.2rem 0.75rem; font-size: 0.82rem; font-weight: 600;}
.section {font-size: 0.78rem; font-weight: 700; opacity: 0.6; text-transform: uppercase;
          letter-spacing: 0.06em; margin: 1rem 0 0.4rem 0;}
.note {opacity: 0.75; font-size: 0.92rem;}
div.stButton > button {border-radius: 10px;}
div.stButton > button[kind="primary"] {background: #E40000; border-color: #E40000; color: #fff; font-weight: 700;}
div.stButton > button[kind="primary"]:hover {background: #b80000; border-color: #b80000;}
div[data-testid="stMetric"] {background: rgba(128, 128, 128, 0.08); border: 1px solid rgba(128, 128, 128, 0.18);
                             border-radius: 12px; padding: 0.7rem 0.9rem;}
.topbar {display: flex; align-items: center; justify-content: space-between; gap: 1rem; flex-wrap: wrap;
         background: linear-gradient(100deg, #E40000 0%, #b30000 100%); color: #fff; border-radius: 16px;
         padding: 0.9rem 1.3rem; margin-bottom: 1.2rem; box-shadow: 0 6px 20px rgba(228, 0, 0, 0.25);}
.brand {display: flex; align-items: center; gap: 0.8rem;}
.logo {width: 42px; height: 42px; border-radius: 12px; background: rgba(255, 255, 255, 0.18);
       display: flex; align-items: center; justify-content: center; font-size: 1.4rem;}
.brand-name {font-size: 1.15rem; font-weight: 800; line-height: 1.1;}
.brand-sub {font-size: 0.8rem; opacity: 0.85;}
.badges {display: flex; gap: 0.4rem; flex-wrap: wrap;}
.badge {background: rgba(255, 255, 255, 0.16); border: 1px solid rgba(255, 255, 255, 0.35); color: #fff;
        border-radius: 999px; padding: 0.15rem 0.65rem; font-size: 0.76rem; font-weight: 600;}
.footer {margin-top: 3rem; padding: 1.4rem 0 0.6rem 0; border-top: 1px solid rgba(128, 128, 128, 0.25);
         display: flex; justify-content: space-between; gap: 1.5rem; flex-wrap: wrap; font-size: 0.85rem;}
.footer .col {opacity: 0.8; max-width: 300px;}
.footer b {color: #E40000; opacity: 1;}
.footer-bottom {text-align: center; font-size: 0.78rem; opacity: 0.55; padding: 0.6rem 0 1rem 0;}
</style>
"""

HEADER = """
<div class="topbar">
  <div class="brand">
    <div class="logo">📶</div>
    <div><div class="brand-name">Airtel Care &amp; Retention Desk</div>
         <div class="brand-sub">Customer care console · churn-aware priority queue</div></div>
  </div>
  <div class="badges"><span class="badge">● Offline</span><span class="badge">No API key</span>
       <span class="badge">Parts A–E</span></div>
</div>
"""

FOOTER = """
<div class="footer">
  <div class="col"><b>Airtel Care &amp; Retention Desk</b><br>
       IIT Roorkee E&amp;ICT × Masai capstone. Data pipeline, SQL, statistics, churn model and care assistant.</div>
  <div class="col"><b>Built with</b><br>Python · pandas · SQLite · DuckDB · SciPy · scikit-learn · Streamlit</div>
  <div class="col"><b>Please note</b><br>The data is synthetic and the language and embedding models are offline
       stand-ins. Answers come only from the 16 help-centre articles.</div>
</div>
<div class="footer-bottom">Capstone project by Sandeep Srivastava · runs locally, nothing is sent over the network</div>
"""


@st.cache_resource
def load_assistant():
    """Read the selected retrieval configuration and build its chunk store once per process."""
    choice = json.loads((OUT / "rag_choice.json").read_text())
    return choice, build_store(choice["strategy"])


@st.cache_data
def csv(name):
    return pd.read_csv(OUT / name)


@st.cache_data
def js(name):
    return json.loads((OUT / name).read_text())


def use_example(text):
    st.session_state.question = text


def note(text):
    st.markdown('<p class="note">%s</p>' % text, unsafe_allow_html=True)


def metrics(pairs):
    for col, (label, value) in zip(st.columns(len(pairs)), pairs):
        col.metric(label, value)


# ------------------------------------------------------------------ page
st.set_page_config(page_title="Airtel Care Desk", page_icon=":telephone_receiver:", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)
config, store = load_assistant()
if "history" not in st.session_state:
    st.session_state.history = []

st.markdown(HEADER, unsafe_allow_html=True)
st.title("Airtel Care Desk")
st.markdown('<p class="subtitle">Care and retention desk: clean data, SQL, statistics, a churn model and a '
            'grounded assistant. Everything runs offline.</p>', unsafe_allow_html=True)

tab_ask, tab_a, tab_b, tab_c, tab_d, tab_e = st.tabs(
    ["💬 Ask the desk", "A · Ingest & clean", "B · SQL", "C · Statistics", "D · Churn model", "E · Assistant & queue"])

# ------------------------------------------------------------------ Ask
with tab_ask:
    st.markdown('<div class="chips"><span class="chip">%s chunks</span><span class="chip">top k = %d</span>'
                '<span class="chip">threshold %.2f</span><span class="chip">guard + six-rule prompt</span></div>'
                % (config["strategy"].capitalize(), config["k"], config["threshold"]), unsafe_allow_html=True)
    with st.container(border=True):
        question = st.text_input("Ask the care desk", key="question",
                                 placeholder="e.g. Can I change my plan in the middle of the month?")
        asked = st.button("Ask", key="ask", type="primary", use_container_width=True)
        st.markdown('<div class="section">Try an example</div>', unsafe_allow_html=True)
        for i, (col, text) in enumerate(zip(st.columns(len(EXAMPLES)), EXAMPLES)):
            col.button(text, key="example_%d" % i, on_click=use_example, args=(text,), use_container_width=True)

    if asked:
        decision = guard(question)
        if decision != "allow":
            outcome = "Blocked: " + decision
            st.warning(outcome, icon=":material/block:")
        else:
            outcome = answer(store, question, config["k"], config["threshold"])
            if outcome in (FALLBACK, REFUSAL):
                st.error(outcome, icon=":material/help:")
            else:
                st.success(outcome, icon=":material/check_circle:")
                order, sims = rank(store, question)
                with st.expander("Where this answer came from"):
                    for i in order[:config["k"]]:
                        article_id, text = store["chunks"][i]
                        st.markdown("**%s** · similarity %.2f  \n%s" % (article_id, sims[i], text))
        st.session_state.history.append({"question": question, "outcome": outcome})

# ------------------------------------------------------------------ Part A
with tab_a:
    ing, log = js("ingest_report.json"), js("clean_log.json")
    st.subheader("Ingest from the paginated ticket API")
    metrics([("Rows fetched", f"{ing['raw_rows_fetched']:,}"), ("Unique tickets", f"{ing['unique_tickets']:,}"),
             ("API calls", ing["api_calls"]), ("429 rate limits", ing["rate_limited_429"]),
             ("Timeouts", ing["timeouts"])])
    note("Retries honour Retry-After, back off on timeouts, and never retry a 401 (bad token got %d)."
         % ing["auth_failure_status"])
    st.subheader("Clean")
    metrics([("Subscribers out", f"{log['subscribers_out']:,}"), ("Tickets out", f"{log['tickets_out']:,}"),
             ("Usage rows out", f"{log['usage_rows_out']:,}"),
             ("Rows rejected", log["rejected_subscribers"] + log["rejected_tickets"] + log["rejected_usage_rows"])])
    note("Cleaning is deterministic: two runs give the same SHA-256 <code>%s…</code>" % log["sha256_run1"][:16])
    c1, c2 = st.columns(2)
    c1.markdown('<div class="section">Raw data audit</div>', unsafe_allow_html=True)
    c1.dataframe(csv("audit_report.csv"), hide_index=True, use_container_width=True)
    c2.markdown('<div class="section">Imputation of monthly charges (MAE, INR)</div>', unsafe_allow_html=True)
    c2.bar_chart(csv("imputation_experiment.csv"), x="strategy", y="mae_inr", color="#E40000")

# ------------------------------------------------------------------ Part B
with tab_b:
    st.subheader("SQLite database")
    counts = csv("db_counts.csv")
    metrics([(t.replace("_", " ").title(), f"{n:,}") for t, n in zip(counts["table"], counts["rows"])])
    rec = csv("sql_pandas_reconciliation.csv")
    note("SQL answers re-computed in pandas and DuckDB: <b>%d of %d match</b>." % (rec["match"].sum(), len(rec)))
    c1, c2 = st.columns(2)
    c1.markdown('<div class="section">Constraint tests</div>', unsafe_allow_html=True)
    c1.dataframe(csv("constraint_tests.csv"), hide_index=True, use_container_width=True)
    c2.markdown('<div class="section">Engine timings, seconds</div>', unsafe_allow_html=True)
    c2.dataframe(csv("engine_comparison.csv"), hide_index=True, use_container_width=True)
    st.markdown('<div class="section">q02 · plan summary</div>', unsafe_allow_html=True)
    st.dataframe(csv("sql_q02_plan_summary.csv"), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ Part C
with tab_c:
    d = dict(zip(csv("descriptives.csv")["metric"], csv("descriptives.csv")["value"]))
    st.subheader("Ticket resolution time")
    metrics([("Tickets", f"{int(d['n']):,}"), ("Mean", "%.1f h" % d["mean"]), ("Median", "%.1f h" % d["median"]),
             ("Std dev", "%.1f h" % d["std_sample"]), ("Skew", "%.2f" % d["skew"])])
    c1, c2 = st.columns(2)
    c1.markdown('<div class="section">Mean resolution by city (95% CI in table)</div>', unsafe_allow_html=True)
    ci = csv("confidence_intervals.csv")
    c1.bar_chart(ci, x="city", y="mean", color="#E40000")
    c2.markdown('<div class="section">Confidence intervals</div>', unsafe_allow_html=True)
    c2.dataframe(ci.round(2), hide_index=True, use_container_width=True)
    st.markdown('<div class="section">Hypothesis tests (α = 0.05)</div>', unsafe_allow_html=True)
    st.dataframe(csv("hypothesis_tests.csv"), hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.markdown('<div class="section">Outlier rules</div>', unsafe_allow_html=True)
    c1.dataframe(csv("outliers.csv"), hide_index=True, use_container_width=True)
    c2.markdown('<div class="section">Type I error and power</div>', unsafe_allow_html=True)
    c2.dataframe(csv("error_rates.csv"), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ Part D
with tab_d:
    split, chosen, summ = js("split_and_baseline.json"), js("chosen_threshold.json"), js("churn_scores_summary.json")
    st.subheader("Logistic regression churn model")
    metrics([("Out-of-fold AUC", "%.3f" % summ["oof_roc_auc"]), ("Threshold", "%.2f" % chosen["threshold"]),
             ("Net value (test)", "INR {:,}".format(chosen["net_value_inr"])),
             ("Lazy accuracy", "%.4f" % split["lazy_accuracy"])])
    note("Two leaks removed before training: <code>retention_offer_declined</code> and "
         "<code>cancellation_reason</code> (single-feature AUC 0.92 and 1.00).")
    c1, c2 = st.columns(2)
    c1.markdown('<div class="section">Net value by threshold (INR)</div>', unsafe_allow_html=True)
    c1.line_chart(csv("threshold_table.csv"), x="threshold", y="net_value_inr", color="#E40000")
    c2.markdown('<div class="section">Risk bands (all 2,388 subscribers)</div>', unsafe_allow_html=True)
    bands = pd.DataFrame({"band": list(summ["rows_per_band"]), "subscribers": list(summ["rows_per_band"].values()),
                          "churn_rate": list(summ["churn_rate_per_band"].values())})
    c2.dataframe(bands, hide_index=True, use_container_width=True)
    st.markdown('<div class="section">16 models, 5-fold CV (sorted by AUC)</div>', unsafe_allow_html=True)
    st.dataframe(csv("model_comparison.csv").sort_values("cv_auc_mean", ascending=False),
                 hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.markdown('<div class="section">Imbalance strategies</div>', unsafe_allow_html=True)
    c1.dataframe(csv("imbalance_comparison.csv"), hide_index=True, use_container_width=True)
    c2.markdown('<div class="section">Coefficients (standardised)</div>', unsafe_allow_html=True)
    c2.bar_chart(csv("lr_coefficients.csv"), x="feature", y="coefficient", color="#E40000", horizontal=True)

# ------------------------------------------------------------------ Part E
with tab_e:
    qual, queue = js("extraction_quality.json"), js("queue_evaluation.json")
    guards_ok = csv("guard_results.csv")["pass"].sum()
    st.subheader("Assistant quality")
    metrics([("Tickets accepted", "%d / 300" % qual["accepted"]), ("Hit@1 (article)", "%.2f" % config["hit_at_1_article"]),
             ("Guard tests passed", "%d / 14" % guards_ok), ("Queue lift", "%.2f×" % queue["risk_aware_lift"])])
    c1, c2 = st.columns(2)
    c1.markdown('<div class="section">Extraction: retries with feedback</div>', unsafe_allow_html=True)
    c1.dataframe(csv("extraction_tradeoff.csv"), hide_index=True, use_container_width=True)
    c2.markdown('<div class="section">Prompt ablation</div>', unsafe_allow_html=True)
    c2.dataframe(csv("prompt_ablation.csv"), hide_index=True, use_container_width=True)
    st.markdown('<div class="section">Retrieval grid (24 configurations)</div>', unsafe_allow_html=True)
    st.dataframe(csv("retrieval_eval.csv"), hide_index=True, use_container_width=True, height=300)
    st.subheader("Whom to call first")
    metrics([("Base churn rate", "%.1f%%" % (100 * queue["base_churn_rate"])),
             ("Urgency-only queue", "%.1f%%" % (100 * queue["urgency_only_churn_rate"])),
             ("Risk-aware queue", "%.1f%%" % (100 * queue["risk_aware_churn_rate"]))])
    st.dataframe(csv("priority_queue.csv"), hide_index=True, use_container_width=True)

st.markdown(FOOTER, unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("History")
    st.caption("%d question(s) this session" % len(st.session_state.history))
    if not st.session_state.history:
        st.sidebar.markdown("_No questions yet. Ask one in the first tab._")
for item in reversed(st.session_state.history):
    dot = "🟡" if item["outcome"].startswith("Blocked") else "🔴" if item["outcome"] in (FALLBACK, REFUSAL) else "🟢"
    st.sidebar.markdown("%s **%s**  \n%s" % (dot, item["question"], item["outcome"]))
    st.sidebar.divider()
