"""
Screening Suite
------------------------------
Single entry point for both screening tools — the user picks one from a
sidebar selector:
  - Resume Screening: rank resumes against a matched job description
    (see app_batch_screen.py)
  - TS ↔ Proposal Matching: rank vendor proposals against a matched
    technical specification (see app_ts_proposal_match.py)

Each tool lives in its own file and stays independently runnable via
`streamlit run app_batch_screen.py` / `streamlit run app_ts_proposal_match.py`
— this file just imports each one's `render()` function and calls
whichever the user selects, so there's no duplicated logic here.

Install: whatever both of those files require (see their own docstrings)
Run:     streamlit run app_screening_suite.py
"""

import streamlit as st

import app_batch_screen
import app_ts_proposal_match
from screening_utils import inject_custom_css

st.set_page_config(page_title="Screening Suite", page_icon="🧭", layout="wide")
inject_custom_css()

st.title("🧭 Screening Suite")

TOOLS = {
    "📄 Resume Screening": app_batch_screen.render,
    "📋 TS ↔ Proposal Matching": app_ts_proposal_match.render,
}

choice = st.sidebar.radio("Choose a tool", list(TOOLS))
st.sidebar.markdown("---")
st.sidebar.caption(
    "Resume Screening reads resume/JD PDFs directly. "
    "TS ↔ Proposal Matching strips names, phone numbers, and emails from "
    "the PDFs before anything is sent to Gemini."
)

TOOLS[choice]()
