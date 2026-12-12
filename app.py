"""Part E4: the care console. Offline: no key, no network.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_assistant():
    """Read the selected retrieval configuration and build its chunk store once per process."""
    choice = json.loads((ROOT / "outputs" / "rag_choice.json").read_text())
    return choice, build_store(choice["strategy"])


st.set_page_config(page_title="Airtel Care Desk", page_icon=":telephone_receiver:")
st.title("Airtel Care Desk")
config, store = load_assistant()
st.caption("Answers come only from the help-centre articles (%s chunks, k = %d, threshold %.2f)."
           % (config["strategy"], config["k"], config["threshold"]))

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)
    else:
        outcome = answer(store, question, config["k"], config["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.header("History")
for item in reversed(st.session_state.history):
    st.sidebar.markdown("**Q:** %s  \n**A:** %s" % (item["question"], item["outcome"]))
    st.sidebar.divider()
