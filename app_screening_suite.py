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
"""

import os
import streamlit as st

import app_batch_screen
import app_ts_proposal_match
from screening_utils import inject_custom_css, DEFAULT_MODEL

st.set_page_config(
    page_title="Screening Suite | Executive AI Intelligence",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()

# Executive Sidebar Brand & Navigation
st.sidebar.markdown(
    """
    <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 1.5rem; padding-bottom: 0.8rem; border-bottom: 1px solid rgba(255, 255, 255, 0.08);">
        <div style="width: 44px; height: 44px; border-radius: 12px; background: linear-gradient(135deg, #6366F1, #8B5CF6); display: flex; align-items: center; justify-content: center; font-size: 1.5rem; box-shadow: 0 0 18px rgba(99, 102, 241, 0.45);">🧭</div>
        <div>
            <div style="font-weight: 800; font-size: 1.2rem; color: #FFFFFF; letter-spacing: -0.02em;">Screening Suite</div>
            <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600;">Executive Decision Intelligence</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

TOOLS = {
    "📄 Resume Screening": app_batch_screen.render,
    "📋 TS ↔ Proposal Matching": app_ts_proposal_match.render,
}

choice = st.sidebar.radio("Active Workspace", list(TOOLS), index=0)

active_model = os.environ.get("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL
model_short = active_model.split("/")[-1] if "/" in active_model else active_model

if choice == "📄 Resume Screening":
    st.sidebar.markdown(
        """
        <div style="background: rgba(19, 27, 46, 0.75); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1rem; margin-top: 1.25rem; font-size: 0.82rem; line-height: 1.45;">
            <div style="font-weight: 700; color: #A5B4FC; margin-bottom: 0.35rem; display: flex; align-items: center; gap: 6px;">
                <span>⚡</span> Talent Fit Analytics
            </div>
            <span style="color: #94A3B8;">Ranks candidate PDFs against matched Job Descriptions. Computes company tenure metrics, extracts verified proficiencies, and highlights caveats for interviewers.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.sidebar.markdown(
        """
        <div style="background: rgba(19, 27, 46, 0.75); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1rem; margin-top: 1.25rem; font-size: 0.82rem; line-height: 1.45;">
            <div style="font-weight: 700; color: #22D3EE; margin-bottom: 0.35rem; display: flex; align-items: center; gap: 6px;">
                <span>🛡️</span> Privacy & Procurement
            </div>
            <span style="color: #94A3B8;">Strips phones, emails, and recognised personal names in-memory prior to AI evaluation. Benchmarks vendor proposals by quoted cost, timeline, and technical spec coverage.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.sidebar.markdown(
    f"""
    <div style="margin-top: 2rem; padding: 0.85rem 1rem; background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 10px; font-size: 0.75rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
            <span style="color: #64748B; font-weight: 600;">ENGINE</span>
            <span style="display: inline-flex; align-items: center; gap: 4px; color: #34D399; font-weight: 600;"><span class="live-dot" style="width: 5px; height: 5px;"></span> ACTIVE</span>
        </div>
        <div style="color: #CBD5E1; font-weight: 600; font-family: monospace; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="{active_model}">{model_short}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

TOOLS[choice]()
