"""
TS ↔ Proposal Compliance Matching
------------------------------
Given a folder of technical specification (TS) documents and a folder of
vendor proposals, plus a spec name typed in by the user, this:
  1. Finds the TS file matching the requested spec
  2. Runs every proposal in the proposal folder against that TS
  3. Returns a single table ranking the proposals against EACH OTHER
     (not against a fixed pass/fail bar) by quoted price, delivery
     timeline, requirement coverage, key strengths, gaps, and caveats —
     downloadable as CSV

This reads the raw source PDFs directly and strips person names, phone
numbers, and email addresses in memory (reusing the regex/NER logic
from redact.py) before any text is sent to the Gemini API. Company
names and monetary figures are left intact, since they matter for the
compliance comparison. Nothing touches disk as a sanitized copy — only
the redacted-in-memory text leaves this process.

No vector database here, for the same reason as app_batch_screen.py: at
a handful of proposals per spec, sending everything straight to Gemini
is simpler and cheap enough. If the proposal folder grows into the
hundreds, add a cheap local pre-filter before this.

Folder paths and filename keywords are not hardcoded here — they're set
from the "Folder settings" expander in the UI and persisted to
config.json (shared with app_batch_screen.py) via
screening_utils.save_config, so pointing this at different TS/proposal
folders doesn't require editing this file.

Install:  pip install streamlit PyPDF2 python-docx spacy google-generativeai pandas
           python -m spacy download en_core_web_sm
Run:      streamlit run app_ts_proposal_match.py

Before running, set your API key as an environment variable instead of
hardcoding it in this file:
    Windows (PowerShell):  $env:GEMINI_API_KEY = "your-key-here"
    macOS/Linux:            export GEMINI_API_KEY="your-key-here"
"""

import os
import re
from pathlib import Path

import streamlit as st
import pandas as pd
import google.generativeai as genai

from redact import read_pdf, redact_lines
from screening_utils import (
    parse_number, extract_bullets, load_config, save_config,
    ensure_api_key, inject_custom_css,
)


GEMINI_API_KEY = ensure_api_key()
genai.configure(api_key=GEMINI_API_KEY)

# Single source of truth for the model name — update here only, if Google
# retires this one too.
GEMINI_MODEL = "gemini-3.6-flash"


# ---------------------------------------------------------------
# NER model — loaded once per session, not once per file
# ---------------------------------------------------------------
@st.cache_resource
def get_nlp():
    import spacy
    return spacy.load("en_core_web_sm")


# ---------------------------------------------------------------
# Folder loading — runs once per session, not once per proposal/query
# ---------------------------------------------------------------
@st.cache_data
def load_sanitized_pdfs_from_folder(folder_path, keywords):
    """Returns {filename: full_text} for every PDF in the folder whose
    filename contains at least one of `keywords` (case-insensitive), with
    person names, phone numbers, and email addresses stripped. Company
    names and monetary figures are left as-is."""
    nlp = get_nlp()
    texts = {}
    for fname in sorted(os.listdir(folder_path)):
        lower = fname.lower()
        if not lower.endswith(".pdf"):
            continue
        if not any(kw in lower for kw in keywords):
            continue
        path = os.path.join(folder_path, fname)
        lines = read_pdf(Path(path))
        redacted_lines, _ = redact_lines(
            lines, nlp, labels={"PERSON"}, allowlist=set(),
            do_money=False, do_emails=True, do_phones=True,
        )
        texts[fname] = "\n".join(redacted_lines)
    return texts


# ---------------------------------------------------------------
# Step 1: match the requested spec to a TS file
# ---------------------------------------------------------------
def find_matching_ts(spec: str, ts_texts: dict) -> str:
    """Returns the filename of the TS that best matches the spec name."""
    # cheap path: exact/partial filename match first, no API call needed
    for fname in ts_texts:
        if spec.lower() in fname.lower():
            return fname

    # fallback: ask Gemini to pick from a list of filenames + short snippets
    listing = "\n".join(
        f"- {fname}: {text[:200].strip()}..." for fname, text in ts_texts.items()
    )
    prompt = f"""Given this spec name: "{spec}"

And this list of technical spec files (filename: first 200 characters):
{listing}

Reply with ONLY the exact filename that best matches the spec. No other text."""

    model = genai.GenerativeModel(GEMINI_MODEL)
    response = model.generate_content(prompt)
    guess = response.text.strip()
    return guess if guess in ts_texts else None


# ---------------------------------------------------------------
# Step 2: assess one proposal against the matched TS
# ---------------------------------------------------------------
def assess_compliance(ts_text: str, proposal_text: str) -> str:
    prompt = f"""You are helping a procurement engineer compare a vendor
proposal against a technical specification, based ONLY on the spec and
proposal text below. Do not assume anything not stated in either
document. This proposal will be ranked against other proposals for the
same spec, so focus on concrete, comparable specifics rather than an
overall pass/fail judgment.

Structure your response with these exact sections:

PRICE: The total quoted price, as exactly one line in the format
"<amount> <currency code>" where <amount> is the full number with no
commas, units, or abbreviations (e.g. "8500000 INR", not "85 lakh INR").
If no price is quoted, write "unknown".

DELIVERY TIMELINE: The quoted delivery/completion time, converted to
weeks, as exactly one line in the format "<number> weeks" (e.g. "12
weeks"). If no timeline is quoted, write "unknown".

KEY STRENGTHS: 3-5 short bullets naming the proposal's strongest, most
relevant points for THIS spec — concrete and specific, not generic.
These should be things that clearly stand out in its favor, drawn only
from what's in the proposal.

MATCHED REQUIREMENTS: Bullet list of specific spec requirements the
proposal clearly satisfies.

GAPS: Bullet list of spec requirements the proposal does not clearly
show. Distinguish "not mentioned at all" from "mentioned but unclear if
it meets the bar."

CAVEATS: Anything a reviewer should double-check before deciding —
ambiguous scope, exclusions buried in fine print, requirements
technically present but weaker than what's asked for, or assumptions the
vendor states that the spec doesn't allow for.

--- TECHNICAL SPECIFICATION ---
{ts_text}

--- VENDOR PROPOSAL ---
{proposal_text}
"""
    model = genai.GenerativeModel(
        GEMINI_MODEL, generation_config={"max_output_tokens": 8192}
    )
    try:
        response = model.generate_content(prompt)
    except Exception as exc:
        return f"[API ERROR] {exc}"
    try:
        return response.text
    except Exception:
        finish_reason = response.candidates[0].finish_reason if response.candidates else "unknown"
        return f"[NO TEXT RETURNED] finish_reason={finish_reason}"


# Order doesn't matter for extraction, but must list every header the
# prompt asks for — used to find where one section ends and the next
# begins even when the model drops the trailing colon on a header.
SECTION_LABELS = (
    "PRICE", "DELIVERY TIMELINE", "KEY STRENGTHS",
    "MATCHED REQUIREMENTS", "GAPS", "CAVEATS",
)


def extract_price(analysis_text: str):
    """Pulls the PRICE line into (amount, currency). Returns (None, None)
    if the section is missing or unknown."""
    lines = extract_bullets(analysis_text, "PRICE", SECTION_LABELS)
    if not lines:
        return None, None

    line = lines[0]
    amount = parse_number(line)
    if amount is None:
        return None, None
    parts = line.split(None, 1)
    currency_match = re.search(r"[A-Za-z₹$€£]+", parts[1]) if len(parts) > 1 else None
    currency = currency_match.group() if currency_match else None
    return amount, currency


def extract_timeline_weeks(analysis_text: str):
    """Pulls the DELIVERY TIMELINE line into a float number of weeks."""
    lines = extract_bullets(analysis_text, "DELIVERY TIMELINE", SECTION_LABELS)
    return parse_number(lines[0]) if lines else None


def extract_key_strengths(analysis_text: str):
    """Pulls the KEY STRENGTHS section into a list of short strings."""
    return extract_bullets(analysis_text, "KEY STRENGTHS", SECTION_LABELS)


def extract_requirements(analysis_text: str):
    """Returns (matched_bullets, gap_bullets, coverage_pct). coverage_pct
    is None if there's nothing to compute a ratio from."""
    matched = extract_bullets(analysis_text, "MATCHED REQUIREMENTS", SECTION_LABELS)
    gaps = extract_bullets(analysis_text, "GAPS", SECTION_LABELS)
    total = len(matched) + len(gaps)
    coverage_pct = round(100 * len(matched) / total, 1) if total else None
    return matched, gaps, coverage_pct


def extract_caveats(analysis_text: str):
    return extract_bullets(analysis_text, "CAVEATS", SECTION_LABELS)


# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
def _parse_keywords(text: str):
    return tuple(kw.strip().lower() for kw in text.split(",") if kw.strip())


def render():
    st.header("TS ↔ Proposal Compliance Matching")
    st.warning(
        "Decision-support only, not an auto-selector. This ranks proposals "
        "relative to each other, not against a fixed pass/fail bar — verify "
        "anything flagged here before awarding or rejecting a proposal on this "
        "basis alone.",
        icon="⚠️",
    )

    config = load_config()
    with st.expander("Folder settings", expanded=not config["ts_folder"]):
        st.caption(
            "TS and proposal PDFs can live in the same folder — filename "
            "keywords (comma-separated) tell the two apart."
        )
        ts_folder = st.text_input(
            "TS spec folder", value=config["ts_folder"], key="ts_folder_input"
        )
        ts_keywords_text = st.text_input(
            "TS filename keywords",
            value=", ".join(config["ts_keywords"]),
            key="ts_keywords_input",
        )
        proposal_folder = st.text_input(
            "Proposal folder", value=config["proposal_folder"], key="ts_proposal_folder_input"
        )
        proposal_keywords_text = st.text_input(
            "Proposal filename keywords",
            value=", ".join(config["proposal_keywords"]),
            key="ts_proposal_keywords_input",
        )
        if st.button("Save folder settings", key="ts_save_config_button"):
            save_config(
                {
                    "ts_folder": ts_folder,
                    "proposal_folder": proposal_folder,
                    "ts_keywords": list(_parse_keywords(ts_keywords_text)),
                    "proposal_keywords": list(_parse_keywords(proposal_keywords_text)),
                }
            )
            st.success("Saved — these settings will be pre-filled next time.")

    ts_keywords = _parse_keywords(ts_keywords_text)
    proposal_keywords = _parse_keywords(proposal_keywords_text)

    spec = st.text_input(
        "Spec to match against", placeholder="e.g. 3D Multidisciplinary TS", key="ts_spec_input"
    )

    if st.button("Run comparison", type="primary", key="ts_run_button"):
        if not ts_folder.strip() or not proposal_folder.strip():
            st.error("Fill in both folder paths above first.")
        elif not spec.strip():
            st.error("Enter a spec name first.")
        else:
            ts_texts = load_sanitized_pdfs_from_folder(ts_folder, ts_keywords)
            proposal_texts = load_sanitized_pdfs_from_folder(proposal_folder, proposal_keywords)

            if not ts_texts:
                st.error(f"No .pdf files matching {ts_keywords} found in the TS folder.")
            elif not proposal_texts:
                st.error(f"No .pdf files matching {proposal_keywords} found in the proposal folder.")
            else:
                matched_ts_file = find_matching_ts(spec, ts_texts)
                if not matched_ts_file:
                    st.error(f"Couldn't find a TS matching '{spec}'. Check the TS folder filenames.")
                else:
                    ts_text = ts_texts[matched_ts_file]

                    results = []
                    progress = st.progress(0, text="Comparing proposals...")
                    for i, (fname, proposal_text) in enumerate(proposal_texts.items()):
                        analysis = assess_compliance(ts_text, proposal_text)
                        price, currency = extract_price(analysis)
                        timeline_weeks = extract_timeline_weeks(analysis)
                        key_strengths = extract_key_strengths(analysis)
                        matched, gaps, coverage_pct = extract_requirements(analysis)
                        caveats = extract_caveats(analysis)

                        # If nothing at all could be parsed out of the response,
                        # surface that directly instead of a silent row of
                        # dashes — usually means the model's reply got cut off,
                        # was blocked, or didn't follow the requested format.
                        nothing_parsed = (
                            price is None and timeline_weeks is None
                            and not key_strengths and not matched and not gaps and not caveats
                        )
                        notes = f"Could not parse response: {analysis[:300]}" if nothing_parsed else ""

                        results.append(
                            {
                                "file": fname,
                                "price": price,
                                "currency": currency,
                                "timeline_weeks": timeline_weeks,
                                "key_strengths": key_strengths,
                                "matched": matched,
                                "gaps": gaps,
                                "coverage_pct": coverage_pct,
                                "caveats": caveats,
                                "notes": notes,
                            }
                        )
                        progress.progress((i + 1) / len(proposal_texts), text=f"Compared {fname}")
                    progress.empty()

                    # Rank proposals against each other: higher requirement
                    # coverage first, then lower price as the tiebreaker.
                    results.sort(
                        key=lambda r: (
                            -(r["coverage_pct"] or 0),
                            r["price"] if r["price"] is not None else float("inf"),
                        )
                    )
                    for rank, r in enumerate(results, start=1):
                        r["rank"] = rank

                    # Stored in session_state, not a local variable —
                    # clicking the download button below reruns the whole
                    # script, and by then st.button("Run comparison") has
                    # gone back to False, so anything not persisted here
                    # would vanish immediately.
                    st.session_state["ts_results"] = results
                    st.session_state["ts_matched_file"] = matched_ts_file

    if "ts_results" in st.session_state:
        results = st.session_state["ts_results"]
        matched_ts_file = st.session_state["ts_matched_file"]

        st.success(f"Matched TS: **{matched_ts_file}**")
        st.markdown("---")
        st.subheader(f"Results ({len(results)} proposals)")

        table_df = pd.DataFrame(
            [
                {
                    "Rank": r["rank"],
                    "Proposal": r["file"],
                    "Price": (
                        f"{r['price']:,.0f} {r['currency'] or ''}".strip()
                        if r["price"] is not None
                        else "—"
                    ),
                    "Delivery (Weeks)": (
                        f"{r['timeline_weeks']:g}" if r["timeline_weeks"] is not None else "—"
                    ),
                    "Requirement Coverage": (
                        f"{r['coverage_pct']}%" if r["coverage_pct"] is not None else "—"
                    ),
                    "Key Strengths": (
                        "; ".join(r["key_strengths"]) if r["key_strengths"] else "—"
                    ),
                    "Matched Requirements": (
                        "; ".join(r["matched"]) if r["matched"] else "—"
                    ),
                    "Gaps": "; ".join(r["gaps"]) if r["gaps"] else "—",
                    "Caveats": "; ".join(r["caveats"]) if r["caveats"] else "—",
                    "Notes": r["notes"] or "—",
                }
                for r in results
            ]
        )
        st.dataframe(table_df, width="stretch", hide_index=True)

        # Transposed for the CSV export only — one row per metric, one
        # column per proposal — so long text fields (Gaps, Caveats, etc.)
        # each get their own row instead of stretching a single row wide.
        transposed_df = table_df.set_index("Proposal").T.reset_index().rename(columns={"index": "Metric"})

        # The "sep=,\n" directive line forces Excel to split on commas
        # when the file is opened directly (double-click), regardless of
        # the Windows regional list-separator setting — without it, some
        # locales dump the whole row into column A even though the CSV
        # itself is valid.
        csv_bytes = ("sep=,\n" + transposed_df.to_csv(index=False)).encode("utf-8-sig")
        st.download_button(
            "Download comparison as CSV",
            data=csv_bytes,
            file_name=f"{matched_ts_file.rsplit('.', 1)[0]}_comparison.csv",
            mime="text/csv",
            key="ts_download_button",
        )


if __name__ == "__main__":
    st.set_page_config(page_title="TS ↔ Proposal Matching", page_icon="📋", layout="wide")
    inject_custom_css()
    render()
