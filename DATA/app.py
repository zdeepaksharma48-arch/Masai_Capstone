import html
import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_chunk_store


@st.cache_resource
def get_chunk_store():
    return build_chunk_store()


st.title("Care Desk")
question = st.text_input("Ask the care desk", key="question")

if "history" not in st.session_state:
    st.session_state.history = []

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)
    else:
        with open("outputs/rag_choice.json", encoding="utf-8") as choice_file:
            choice = json.load(choice_file)
        answer = answer_question(
            question,
            get_chunk_store(),
            choice["strategy"],
            choice["k"],
            choice["threshold"],
        )
        if answer in (FALLBACK, REFUSAL):
            outcome = answer
            st.error(answer)
        else:
            outcome = answer
            st.success(answer)
    st.session_state.history.append({
        "question": question,
        "outcome": outcome,
    })

st.sidebar.markdown("## Question history")
for item in st.session_state.history:
    safe_question = html.escape(item["question"])
    safe_outcome = html.escape(item["outcome"])
    st.sidebar.markdown(
        "- **%s** — %s" % (safe_question, safe_outcome)
    )
st.sidebar.divider()
