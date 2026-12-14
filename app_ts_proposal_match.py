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

This reads the raw source PDFs directly and strips phone numbers, email
addresses and person names in memory (see redact.py) before any text is
sent to OpenRouter. spaCy often reads products and standards ("Tekla",
"Eurocode") as people, so in specs names are only removed from sign-off
and contact lines, and a proposal keeps what the spec's other lines
mention. Company names and monetary figures are left intact, since they
matter for the compliance comparison. Nothing touches disk as a sanitized
copy — only the redacted-in-memory text leaves this process.

No vector database here, for the same reason as app_batch_screen.py: at
a handful of proposals per spec, sending everything straight to the LLM
is simpler and cheap enough. If the proposal folder grows into the
hundreds, add a cheap local pre-filter before this.

Folder paths and filename keywords are not hardcoded here — they're set
from the "Folder settings" expander in the UI and persisted to
config.json (shared with app_batch_screen.py) via
screening_utils.save_config, so pointing this at different TS/proposal
folders doesn't require editing this file.

Install:  pip install streamlit PyPDF2 python-docx spacy requests python-dotenv pandas
           python -m spacy download en_core_web_sm
Run:      streamlit run app_ts_proposal_match.py

Before running, set your OpenRouter API key as an environment variable
instead of hardcoding it in this file:
    Windows (PowerShell):  $env:OPENROUTER_API_KEY = "your-key-here"
    macOS/Linux:            export OPENROUTER_API_KEY="your-key-here"
The model is set by DEFAULT_MODEL in screening_utils.py (override with
the OPENROUTER_MODEL env var).
"""

import os
import re
import html
from pathlib import Path

import streamlit as st
import pandas as pd

from redact import read_pdf, redact_proposal, redact_spec
from screening_utils import (
    parse_number, extract_bullets, load_config, save_config,
    ensure_api_key, inject_custom_css, generate_text, render_file_tiles,
    render_hero_banner, render_kpi_row, list_pdf_names, file_version,
    drop_thousands_commas,
)


ensure_api_key()


# ---------------------------------------------------------------
# NER model — loaded once per session, not once per file
# ---------------------------------------------------------------
@st.cache_resource
def get_nlp():
    import spacy
    return spacy.load("en_core_web_sm")


# ---------------------------------------------------------------
# Folder loading — each file is read once, and again only if it changes
# ---------------------------------------------------------------
@st.cache_data
def read_spec(path, version):
    return "\n".join(redact_spec(read_pdf(Path(path)), get_nlp()))


@st.cache_data
def read_proposal(path, version, spec_text):
    return "\n".join(redact_proposal(read_pdf(Path(path)), get_nlp(), spec_text))


def load_pdfs_matching(folder_path, keywords, read):
    """Returns {filename: read(path, version)} for every PDF in the folder
    whose filename contains at least one of `keywords` (case-insensitive)."""
    texts = {}
    for fname in list_pdf_names(folder_path, keywords):
        path = os.path.join(folder_path, fname)
        texts[fname] = read(path, file_version(path))
    return texts


def load_specs_from_folder(folder_path, keywords):
    """Specs with personal details removed (see redact.redact_spec)."""
    return load_pdfs_matching(folder_path, keywords, read_spec)


def load_proposals_from_folder(folder_path, keywords, spec_text):
    """Proposals with personal details removed, keeping the products and
    standards that `spec_text` names (see redact.redact_proposal)."""
    return load_pdfs_matching(
        folder_path, keywords,
        lambda path, version: read_proposal(path, version, spec_text),
    )


# ---------------------------------------------------------------
# Step 1: match the requested spec to a TS file
# ---------------------------------------------------------------
def find_matching_ts(spec: str, ts_texts: dict) -> str:
    """Returns the filename of the TS that best matches the spec name."""
    # cheap path: exact/partial filename match first, no API call needed
    for fname in ts_texts:
        if spec.lower() in fname.lower():
            return fname

    # fallback: ask the LLM to pick from a list of filenames + short snippets
    listing = "\n".join(
        f"- {fname}: {text[:200].strip()}..." for fname, text in ts_texts.items()
    )
    prompt = f"""Given this spec name: "{spec}"

And this list of technical spec files (filename: first 200 characters):
{listing}

Reply with ONLY the exact filename that best matches the spec. No other text."""

    guess = generate_text(prompt)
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

DELIVERY TIMELINE: The quoted delivery/completion time, as exactly one
line in the format "<number> <unit>", using the unit the proposal itself
uses (days, weeks, months or years) and NOT converting it (e.g. "6
months", "12 weeks", "90 days"). If the proposal quotes no timeline of
its own and only defers to the specification's schedule (e.g. "as per
Clause 8 of the Technical Specification"), write exactly "as per TS".
If it does quote its own timeline, give that even when it also
references the specification. If there is neither, write "unknown".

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
    try:
        return generate_text(prompt, max_tokens=2000)
    except Exception as exc:
        return f"[API ERROR] {exc}"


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


# Weeks per unit. The model reports the time in the proposal's own unit
# and we convert here: asked to convert itself, it turned "6 months" into
# 6, 24 and 26 weeks on different runs.
_WEEKS_PER_UNIT = {"day": 1 / 7, "week": 1, "month": 52 / 12, "year": 52}
_TIMELINE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(day|week|month|year)s?\b", re.I)


def extract_timeline(analysis_text: str):
    """Pulls the DELIVERY TIMELINE line into (weeks, as_per_ts). `weeks`
    is a float, or None if unknown (or the number has no unit, which
    could be anything). `as_per_ts` is True when the proposal gives no
    timeline of its own and defers to the spec's schedule — the reply
    then has no number with a unit, and without this check "as per TS
    Clause 8" could be misread as a duration."""
    lines = extract_bullets(analysis_text, "DELIVERY TIMELINE", SECTION_LABELS)
    if not lines:
        return None, False
    line = drop_thousands_commas(lines[0])
    match = _TIMELINE_RE.search(line)
    if match:
        weeks = float(match.group(1)) * _WEEKS_PER_UNIT[match.group(2).lower()]
        return round(weeks, 1), False
    return None, bool(re.search(r"\bas per\b", line, re.I))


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
# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
def _parse_keywords(text: str):
    return tuple(kw.strip().lower() for kw in text.split(",") if kw.strip())


def render():
    render_hero_banner(
        title="TS ↔ Proposal Compliance Intelligence",
        subtitle="Automated compliance comparison, pricing & schedule benchmarking against technical specs",
        badge="Procurement AI",
        icon="📋",
    )

    st.warning(
        "Decision-support only, not an auto-selector. This ranks proposals "
        "relative to each other, not against a fixed pass/fail bar — verify "
        "anything flagged here before awarding or rejecting a proposal on this "
        "basis alone.",
        icon="⚠️",
    )

    config = load_config()
    ts_keywords = tuple(config["ts_keywords"])
    proposal_keywords = tuple(config["proposal_keywords"])

    ts_count = len(list_pdf_names(config["ts_folder"], ts_keywords)) if config.get("ts_folder") else 0
    prop_count = len(list_pdf_names(config["proposal_folder"], proposal_keywords)) if config.get("proposal_folder") else 0

    settings_label = "📁 Folder settings"
    if ts_count > 0 or prop_count > 0:
        settings_label += f" — {ts_count} Specs, {prop_count} Proposals detected"

    with st.expander(settings_label, expanded=not config["ts_folder"]):
        st.caption(
            "TS and proposal PDFs can live in the same folder — filename "
            "keywords (comma-separated) tell the two apart."
        )
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            ts_folder = st.text_input(
                "TS spec folder", value=config["ts_folder"], key="ts_folder_input"
            )
            ts_keywords_text = st.text_input(
                "TS filename keywords",
                value=", ".join(config["ts_keywords"]),
                key="ts_keywords_input",
            )
            if ts_folder.strip():
                cur_ts_kws = _parse_keywords(ts_keywords_text)
                detected_specs = list_pdf_names(ts_folder.strip(), cur_ts_kws)
                st.caption(f"✓ {len(detected_specs)} technical specifications detected" if detected_specs else "⚠️ No matching spec PDFs found")

        with col_t2:
            proposal_folder = st.text_input(
                "Proposal folder", value=config["proposal_folder"], key="ts_proposal_folder_input"
            )
            proposal_keywords_text = st.text_input(
                "Proposal filename keywords",
                value=", ".join(config["proposal_keywords"]),
                key="ts_proposal_keywords_input",
            )
            if proposal_folder.strip():
                cur_prop_kws = _parse_keywords(proposal_keywords_text)
                detected_props = list_pdf_names(proposal_folder.strip(), cur_prop_kws)
                st.caption(f"✓ {len(detected_props)} vendor proposals detected" if detected_props else "⚠️ No matching proposal PDFs found")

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

    render_file_tiles(
        ts_folder,
        "Available technical specifications",
        "No PDF technical specs matching those filename keywords found in that folder.",
        keywords=ts_keywords,
    )

    detected_ts_files = list_pdf_names(ts_folder.strip(), ts_keywords) if ts_folder.strip() else []

    col_pick, col_custom = st.columns([1, 1])
    with col_pick:
        quick_spec_opts = ["-- Quick-Select from detected TS specs --"] + [Path(f).stem for f in detected_ts_files] if detected_ts_files else []
        selected_ts_stem = st.selectbox(
            "Target Technical Specification",
            options=quick_spec_opts if quick_spec_opts else ["No TS specs detected yet"],
            key="ts_quick_select",
            help="Select one of the detected TS files to auto-fill, or enter a custom keyword."
        ) if detected_ts_files else None

    with col_custom:
        default_spec = selected_ts_stem if (selected_ts_stem and selected_ts_stem != "-- Quick-Select from detected TS specs --") else ""
        spec = st.text_input(
            "Spec name / search keyword",
            value=default_spec,
            placeholder="e.g. 3D Multidisciplinary TS",
            key="ts_spec_input",
            help="Matches against TS filenames or file contents."
        )

    if st.button("⚡ Run Proposal Compliance Comparison", type="primary", key="ts_run_button"):
        if not ts_folder.strip() or not proposal_folder.strip():
            st.error("Fill in both folder paths above first.")
        elif not spec.strip():
            st.error("Select or enter a spec name first.")
        else:
            ts_texts = load_specs_from_folder(ts_folder, ts_keywords)

            if not ts_texts:
                st.error(f"No .pdf files matching {ts_keywords} found in the TS folder.")
            elif not list_pdf_names(proposal_folder, proposal_keywords):
                st.error(f"No .pdf files matching {proposal_keywords} found in the proposal folder.")
            else:
                matched_ts_file = find_matching_ts(spec, ts_texts)
                if not matched_ts_file:
                    st.error(f"Couldn't find a TS matching '{spec}'. Check the TS folder filenames.")
                else:
                    ts_text = ts_texts[matched_ts_file]
                    proposal_texts = load_proposals_from_folder(
                        proposal_folder, proposal_keywords, ts_text
                    )

                    results = []
                    total_proposals = len(proposal_texts)
                    progress = st.progress(0, text="Comparing proposals...")
                    for i, (fname, proposal_text) in enumerate(proposal_texts.items()):
                        analysis = assess_compliance(ts_text, proposal_text)
                        price, currency = extract_price(analysis)
                        timeline_weeks, timeline_as_per_ts = extract_timeline(analysis)
                        key_strengths = extract_key_strengths(analysis)
                        matched, gaps, coverage_pct = extract_requirements(analysis)
                        caveats = extract_caveats(analysis)

                        nothing_parsed = (
                            price is None and timeline_weeks is None and not timeline_as_per_ts
                            and not key_strengths and not matched and not gaps and not caveats
                        )
                        notes = f"Could not parse response: {analysis[:300]}" if nothing_parsed else ""

                        results.append(
                            {
                                "file": fname,
                                "price": price,
                                "currency": currency,
                                "timeline_weeks": timeline_weeks,
                                "timeline_as_per_ts": timeline_as_per_ts,
                                "key_strengths": key_strengths,
                                "matched": matched,
                                "gaps": gaps,
                                "coverage_pct": coverage_pct,
                                "caveats": caveats,
                                "notes": notes,
                            }
                        )
                        progress.progress((i + 1) / total_proposals, text=f"Compared {i + 1}/{total_proposals}: {fname}")
                    progress.empty()

                    results.sort(
                        key=lambda r: (
                            -(r["coverage_pct"] or 0),
                            r["price"] if r["price"] is not None else float("inf"),
                        )
                    )
                    for rank, r in enumerate(results, start=1):
                        r["rank"] = rank

                    st.session_state["ts_results"] = results
                    st.session_state["ts_matched_file"] = matched_ts_file

    if "ts_results" in st.session_state:
        results = st.session_state["ts_results"]
        matched_ts_file = st.session_state["ts_matched_file"]

        st.markdown(
            f"""
            <div style="background: rgba(99, 102, 241, 0.12); border: 1px solid rgba(99, 102, 241, 0.3); border-radius: 12px; padding: 1rem 1.4rem; margin: 1.5rem 0 0.5rem 0; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.6rem;">
                <div style="display: flex; align-items: center; gap: 12px;">
                    <div style="width: 38px; height: 38px; border-radius: 9px; background: rgba(99, 102, 241, 0.25); display: flex; align-items: center; justify-content: center; font-size: 1.25rem;">🎯</div>
                    <div>
                        <div style="color: #94A3B8; font-size: 0.74rem; text-transform: uppercase; font-weight: 700; letter-spacing: 0.06em;">Target Benchmark Technical Spec</div>
                        <div style="color: #FFFFFF; font-weight: 700; font-size: 1.1rem;">{html.escape(matched_ts_file)}</div>
                    </div>
                </div>
                <div style="background: rgba(6, 182, 212, 0.15); color: #22D3EE; border: 1px solid rgba(6, 182, 212, 0.35); border-radius: 20px; padding: 4px 14px; font-size: 0.78rem; font-weight: 600;">
                    ✓ Evaluation Complete ({len(results)} proposals)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        total_props = len(results)
        coverages = [r["coverage_pct"] for r in results if r.get("coverage_pct") is not None]
        avg_coverage = f"{sum(coverages)/len(coverages):.1f}%" if coverages else "—"

        top_coverage_r = max(results, key=lambda r: (r.get("coverage_pct") or 0)) if results else None
        top_cov_str = f"{top_coverage_r['coverage_pct']}%" if top_coverage_r and top_coverage_r.get('coverage_pct') else "—"
        top_cov_sub = Path(top_coverage_r['file']).stem[:22] if top_coverage_r else ""

        prices = [r for r in results if r.get("price") is not None]
        if prices:
            min_price_r = min(prices, key=lambda r: r["price"])
            lowest_cost_str = f"{min_price_r['price']:,.0f} {min_price_r.get('currency') or ''}".strip()
            lowest_cost_sub = Path(min_price_r['file']).stem[:22]
        else:
            lowest_cost_str = "—"
            lowest_cost_sub = "no price quotes"

        timelines = [r for r in results if r.get("timeline_weeks") is not None]
        if timelines:
            fastest_r = min(timelines, key=lambda r: r["timeline_weeks"])
            fastest_time_str = f"{fastest_r['timeline_weeks']:g} wks"
            fastest_time_sub = Path(fastest_r['file']).stem[:22]
        else:
            fastest_time_str = "As per TS" if any(r.get("timeline_as_per_ts") for r in results) else "—"
            fastest_time_sub = "contract schedule"

        render_kpi_row([
            {
                "label": "Proposals Evaluated",
                "value": str(total_props),
                "subtext": "in-memory sanitized & compared",
                "icon": "📑",
                "accent": "linear-gradient(90deg, #6366F1, #8B5CF6)",
            },
            {
                "label": "Top Spec Coverage",
                "value": top_cov_str,
                "subtext": f"leader: {top_cov_sub}",
                "icon": "🎯",
                "accent": "linear-gradient(90deg, #10B981, #059669)",
            },
            {
                "label": "Lowest Quoted Price",
                "value": lowest_cost_str,
                "subtext": f"vendor: {lowest_cost_sub}",
                "icon": "💰",
                "accent": "linear-gradient(90deg, #06B6D4, #0284C7)",
            },
            {
                "label": "Fastest Timeline",
                "value": fastest_time_str,
                "subtext": f"delivery: {fastest_time_sub}",
                "icon": "⚡",
                "accent": "linear-gradient(90deg, #F59E0B, #D97706)",
            },
            {
                "label": "Avg Pool Coverage",
                "value": avg_coverage,
                "subtext": "across all submitted offers",
                "icon": "📊",
                "accent": "linear-gradient(90deg, #8B5CF6, #6366F1)",
            },
        ])

        tab_matrix, tab_prop_dossier = st.tabs(["📊 Compliance Matrix", "📑 Proposal Dossiers (Deep Dive)"])

        with tab_matrix:
            search_prop = st.text_input(
                "Filter proposals by vendor or strength keyword",
                placeholder="e.g. Tekla or Siemens or Offer",
                key="ts_search_query",
            )

            filtered_props = results
            if search_prop.strip():
                sp = search_prop.strip().lower()
                filtered_props = [
                    r for r in filtered_props
                    if sp in r["file"].lower() or any(sp in s.lower() for s in r.get("key_strengths", []))
                ]

            matrix_df = pd.DataFrame(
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
                            f"{r['timeline_weeks']:g}"
                            if r["timeline_weeks"] is not None
                            else "As per TS" if r.get("timeline_as_per_ts") else "—"
                        ),
                        "Requirement Coverage": r["coverage_pct"],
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
                    for r in filtered_props
                ]
            )

            st.dataframe(
                matrix_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", format="#%d", width="small"),
                    "Proposal": st.column_config.TextColumn("Vendor Proposal", width="medium"),
                    "Price": st.column_config.TextColumn("Quoted Price", width="small"),
                    "Delivery (Weeks)": st.column_config.TextColumn("Delivery (Wks)", width="small"),
                    "Requirement Coverage": st.column_config.ProgressColumn(
                        "Requirement Coverage",
                        min_value=0,
                        max_value=100,
                        format="%d%%",
                        width="medium",
                    ),
                    "Key Strengths": st.column_config.TextColumn("Key Strengths & Differentiators", width="large"),
                    "Matched Requirements": st.column_config.TextColumn("Matched Specs", width="large"),
                    "Gaps": st.column_config.TextColumn("Compliance Gaps", width="large"),
                    "Caveats": st.column_config.TextColumn("Caveats & Fine Print", width="large"),
                    "Notes": st.column_config.TextColumn("System Notes", width="medium"),
                },
            )

        with tab_prop_dossier:
            for r in filtered_props:
                cov_val = r.get("coverage_pct")
                if cov_val is not None:
                    badge_cls = "badge-strong" if cov_val >= 80 else ("badge-partial" if cov_val >= 50 else "badge-unfit")
                    cov_badge = f'<span class="{badge_cls}">🎯 {cov_val:g}% Spec Coverage</span>'
                else:
                    cov_badge = '<span class="badge-cyan">🎯 Coverage Unknown</span>'

                price_str = f"{r['price']:,.0f} {r['currency'] or ''}".strip() if r.get('price') is not None else "Price not stated"
                deliv_str = f"{r['timeline_weeks']:g} weeks" if r.get('timeline_weeks') is not None else ("As per TS" if r.get('timeline_as_per_ts') else "Timeline not stated")

                strengths_html = "".join(f'<span class="skill-tag">{html.escape(s)}</span>' for s in r.get("key_strengths", [])) or '<span style="color:#64748B;">None extracted</span>'

                matched_items = "".join(
                    f'<div class="dossier-item"><span style="color:#10B981; font-weight:700;">✓</span> <span>{html.escape(m)}</span></div>'
                    for m in r.get("matched", [])
                ) or '<div class="dossier-item" style="color:#64748B;">No explicit matches verified</div>'

                gap_items = "".join(
                    f'<div class="dossier-item"><span style="color:#F87171; font-weight:700;">✗</span> <span>{html.escape(g)}</span></div>'
                    for g in r.get("gaps", [])
                ) or '<div class="dossier-item" style="color:#10B981;">No explicit critical gaps detected</div>'

                caveat_html = ""
                if r.get("caveats"):
                    caveat_text = " • ".join(html.escape(c) for c in r["caveats"])
                    caveat_html = f'<div class="caveat-banner">⚠️ <b>Procurement Caveats & Commercial Terms:</b> {caveat_text}</div>'

                card_html = f"""
                <div class="dossier-card">
                    <div class="dossier-header-row">
                        <div class="dossier-title-group">
                            <span class="rank-pill">#{r['rank']}</span>
                            <span class="dossier-name">{html.escape(r['file'])}</span>
                            {cov_badge}
                        </div>
                        <div style="display: flex; gap: 6px; flex-wrap: wrap;">
                            <span class="metric-chip">💰 Price: <b>{html.escape(price_str)}</b></span>
                            <span class="metric-chip">⏱️ Delivery: <b>{html.escape(deliv_str)}</b></span>
                        </div>
                    </div>
                    <div>
                        <div class="dossier-section-title">⚡ Key Strengths & Technical Differentiators</div>
                        <div>{strengths_html}</div>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; margin-top: 0.75rem;">
                        <div>
                            <div class="dossier-section-title">✓ Matched TS Requirements</div>
                            {matched_items}
                        </div>
                        <div>
                            <div class="dossier-section-title">✗ Gaps & Missing Capabilities</div>
                            {gap_items}
                        </div>
                    </div>
                    {caveat_html}
                </div>
                """
                st.markdown(card_html, unsafe_allow_html=True)

        full_table_df = pd.DataFrame(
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
                        f"{r['timeline_weeks']:g}"
                        if r["timeline_weeks"] is not None
                        else "As per TS" if r.get("timeline_as_per_ts") else "—"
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

        transposed_df = full_table_df.set_index("Proposal").T.reset_index().rename(columns={"index": "Metric"})
        csv_bytes = ("sep=,\n" + transposed_df.to_csv(index=False)).encode("utf-8-sig")

        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            "📥 Download Executive Comparison as CSV",
            data=csv_bytes,
            file_name=f"{matched_ts_file.rsplit('.', 1)[0]}_comparison.csv",
            mime="text/csv",
            key="ts_download_button",
        )


if __name__ == "__main__":
    st.set_page_config(page_title="TS ↔ Proposal Matching", page_icon="📋", layout="wide")
    inject_custom_css()
    render()
