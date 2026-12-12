"""Part E4: the care console. Offline: no key, no network.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store, rank

ROOT = Path(__file__).resolve().parent
EXAMPLES = ["What is the early closure fee on a two year contract?",
            "How long does a SIM replacement take?",
            "When is my bill generated and when is it due?"]

STYLE = """
<style>
.block-container {padding-top: 2rem; max-width: 820px;}
h1 {color: #E40000; font-weight: 800; letter-spacing: -0.5px; margin-bottom: 0;}
.subtitle {color: #5f6368; font-size: 1.02rem; margin: 0.2rem 0 1.2rem 0;}
.chips {display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 1.4rem;}
.chip {background: #fff1f1; color: #b00000; border: 1px solid #ffd2d2; border-radius: 999px;
       padding: 0.2rem 0.75rem; font-size: 0.82rem; font-weight: 600;}
.section {font-size: 0.8rem; font-weight: 700; color: #80868b; text-transform: uppercase;
          letter-spacing: 0.06em; margin: 1.2rem 0 0.4rem 0;}
div.stButton > button {border-radius: 10px;}
div.stButton > button[kind="primary"] {background: #E40000; border-color: #E40000; font-weight: 700;}
div.stButton > button[kind="primary"]:hover {background: #b80000; border-color: #b80000;}
.hist-q {font-weight: 600; color: #202124;}
</style>
"""


@st.cache_resource
def load_assistant():
    """Read the selected retrieval configuration and build its chunk store once per process."""
    choice = json.loads((ROOT / "outputs" / "rag_choice.json").read_text())
    return choice, build_store(choice["strategy"])


def use_example(text):
    st.session_state.question = text


st.set_page_config(page_title="Airtel Care Desk", page_icon=":telephone_receiver:", layout="centered")
st.markdown(STYLE, unsafe_allow_html=True)
config, store = load_assistant()

if "history" not in st.session_state:
    st.session_state.history = []

st.title("Airtel Care Desk")
st.markdown('<p class="subtitle">Ask about plans, bills, SIM, roaming or closure. '
            'Answers come only from the help-centre articles.</p>', unsafe_allow_html=True)
st.markdown('<div class="chips"><span class="chip">%s chunks</span><span class="chip">top k = %d</span>'
            '<span class="chip">threshold %.2f</span><span class="chip">offline</span></div>'
            % (config["strategy"].capitalize(), config["k"], config["threshold"]), unsafe_allow_html=True)

with st.container(border=True):
    question = st.text_input("Ask the care desk", key="question",
                             placeholder="e.g. Can I switch to a cheaper plan mid-month?")
    asked = st.button("Ask", key="ask", type="primary", use_container_width=True)

    st.markdown('<div class="section">Try an example</div>', unsafe_allow_html=True)
    cols = st.columns(len(EXAMPLES))
    for i, (col, text) in enumerate(zip(cols, EXAMPLES)):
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

with st.sidebar:
    st.header("History")
    st.caption("%d question(s) this session" % len(st.session_state.history))
    if not st.session_state.history:
        st.sidebar.markdown("_No questions yet._")
for item in reversed(st.session_state.history):
    icon = "🟡" if item["outcome"].startswith("Blocked") else "🔴" if item["outcome"] in (FALLBACK, REFUSAL) else "🟢"
    st.sidebar.markdown('%s <span class="hist-q">%s</span>  \n%s' % (icon, item["question"], item["outcome"]),
                        unsafe_allow_html=True)
    st.sidebar.divider()
