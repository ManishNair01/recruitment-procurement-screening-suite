"""
Resume Screening
------------------------------
Given a folder of job descriptions and a folder of resumes, plus a role
name typed in by the user, this:
  1. Finds the JD file matching the requested role
  2. Runs every resume in the resume folder against that JD
  3. Returns a single table ranking candidates by verdict (Strong fit /
     Partial fit / Not a fit), current-company tenure, average tenure per
     company, core skills/positives, matched requirements, gaps, and
     caveats — downloadable as CSV

No vector database here — see the note in the app for why. If your
resume folder later grows into the hundreds and per-run cost becomes a
concern, a cheap embedding-based pre-filter (rank by similarity, only
send the top N to the LLM) is the natural next step. Not needed yet.

Folder paths are not hardcoded here — they're set from the "Folder
settings" expander in the UI and persisted to config.json (shared with
app_ts_proposal_match.py) via screening_utils.save_config, so pointing
this at a different JD/resume folder doesn't require editing this file.

Before a resume is sent to the model, the candidate's name, email
addresses, phone numbers and profile links are removed (see
redact.redact_resume). The Notes column says when no name was found.

Install:  pip install -r requirements.txt
Run:      streamlit run app_batch_screen.py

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
import statistics

import streamlit as st
import pandas as pd
import PyPDF2

from redact import read_pdf, redact_resume
from screening_utils import (
    parse_number, extract_section, extract_bullets, load_config, save_config,
    ensure_api_key, inject_custom_css, generate_text, render_file_tiles,
    render_hero_banner, render_kpi_row, list_pdf_names, file_version,
    BULLET_CHARS,
)


ensure_api_key()

SECTION_LABELS = (
    "VERDICT", "CURRENT COMPANY", "COMPANY EXPERIENCE", "CORE SKILLS",
    "MATCHED REQUIREMENTS", "GAPS", "CAVEATS",
)


# ---------------------------------------------------------------
# Folder loading — each file is read once, and again only if it changes
# ---------------------------------------------------------------
@st.cache_data
def read_pdf_text(path, version):
    reader = PyPDF2.PdfReader(path)
    return "\n".join(p.extract_text() or "" for p in reader.pages)


@st.cache_data
def read_resume(path, version):
    """(text to send to the model, whether the candidate's name was found)"""
    return redact_resume(read_pdf(Path(path)), Path(path).stem)


def load_pdfs_from_folder(folder_path, read=read_pdf_text):
    """Returns {filename: read(path, version)} for every PDF in the folder."""
    loaded = {}
    for fname in sorted(os.listdir(folder_path)):
        if fname.lower().endswith(".pdf"):
            path = os.path.join(folder_path, fname)
            loaded[fname] = read(path, file_version(path))
    return loaded


def load_resumes_from_folder(folder_path):
    """Like load_pdfs_from_folder, but with personal details removed."""
    return load_pdfs_from_folder(folder_path, read_resume)


# ---------------------------------------------------------------
# Step 1: match the requested role to a JD file
# ---------------------------------------------------------------
def find_matching_jd(role: str, jd_texts: dict) -> str:
    """Returns the filename of the JD that best matches the role name."""
    # cheap path: exact/partial filename match first, no API call needed
    for fname in jd_texts:
        if role.lower() in fname.lower():
            return fname

    # fallback: ask the LLM to pick from a list of filenames + short snippets
    listing = "\n".join(
        f"- {fname}: {text[:200].strip()}..." for fname, text in jd_texts.items()
    )
    prompt = f"""Given this role name: "{role}"

And this list of job description files (filename: first 200 characters):
{listing}

Reply with ONLY the exact filename that best matches the role. No other text."""

    guess = generate_text(prompt)
    return guess if guess in jd_texts else None


# ---------------------------------------------------------------
# Step 2: assess one resume against the matched JD
# ---------------------------------------------------------------
def assess_fit(jd_text: str, resume_text: str) -> str:
    prompt = f"""You are helping a recruiter assess whether a candidate is a
good fit for a role, based ONLY on the job description and resume text
below. Do not assume anything not stated in either document.

Structure your response with these exact sections:

VERDICT: One of "Strong fit", "Partial fit", or "Not a fit", plus one
sentence justifying it.

CURRENT COMPANY: The employer the candidate is presently at (the most
recent entry, e.g. "present"/"current"/no end date, or otherwise the
most recent by date). Format as exactly one line:
"<Company Name>: <X.X> years" where X.X is your best estimate, to one
decimal place, of how long they've been there so far. If tenure truly
cannot be determined, write "<Company Name>: unknown". If the resume
shows no current employer (e.g. candidate is between jobs), write
"None: unknown".

COMPANY EXPERIENCE: One bullet per employer listed on the resume, in the
exact format "- <Company Name>: <X.X> years" where X.X is your best
estimate of time spent there in years (use the resume's dates; if only a
year range is given, estimate to one decimal place). If a duration truly
cannot be determined, write "- <Company Name>: unknown".

CORE SKILLS: 3-5 short bullets naming the candidate's strongest, most
relevant skills or positives for THIS role — concrete and specific
(e.g. "- 6 yrs structural steel detailing (Tekla)"), not generic
("- team player"). These should be things that clearly stand out in
their favor, drawn only from what's in the resume.

MATCHED REQUIREMENTS: Bullet list of specific things in the JD that the
resume clearly satisfies.

GAPS: Bullet list of JD requirements the resume does not clearly show.
Distinguish "not mentioned at all" from "mentioned but unclear if it
meets the bar."

CAVEATS: Anything a recruiter should double-check before deciding —
ambiguous seniority, employment gaps, skills listed without evidence of
depth, seniority mismatch, or requirements technically present but
weaker than what's asked for.

--- JOB DESCRIPTION ---
{jd_text}

--- CANDIDATE RESUME ---
{resume_text}
"""
    try:
        return generate_text(prompt, max_tokens=8192)
    except Exception as exc:
        return f"[API ERROR] {exc}"


def extract_verdict(analysis_text: str) -> str:
    """The verdict the section opens with. The sentence after it can name
    another one ("Partial fit, not a strong fit"), so searching the whole
    section would pick the wrong verdict. Anything else is "Unknown", for
    a person to check."""
    section = extract_section(analysis_text, "VERDICT", SECTION_LABELS)
    opening = re.sub(r"^[^A-Za-z]+", "", section).lower()
    for verdict in ("Strong fit", "Partial fit", "Not a fit"):
        if opening.startswith(verdict.lower()):
            return verdict
    return "Unknown"


def extract_current_company(analysis_text: str):
    """Pulls the CURRENT COMPANY line into (company, years). Returns
    (None, None) if the section is missing or the candidate has no
    current employer."""
    section = extract_section(analysis_text, "CURRENT COMPANY", SECTION_LABELS)
    if not section:
        return None, None

    line = section.splitlines()[0].strip(BULLET_CHARS)
    if not line or ":" not in line:
        return None, None

    company, _, value = line.partition(":")
    company = company.strip()
    if company.lower() == "none":
        return None, None
    return company, parse_number(value)


def extract_core_skills(analysis_text: str):
    """Pulls the CORE SKILLS section into a list of short strings."""
    return extract_bullets(analysis_text, "CORE SKILLS", SECTION_LABELS)


def extract_company_experience(analysis_text: str):
    """Pulls the COMPANY EXPERIENCE section into a list of (company, years).
    Entries marked 'unknown' are kept with years=None so they don't skew
    the average, but the company still shows up in the list."""
    entries = []
    for line in extract_bullets(analysis_text, "COMPANY EXPERIENCE", SECTION_LABELS):
        if ":" not in line:
            continue
        company, _, value = line.partition(":")
        entries.append((company.strip(), parse_number(value)))
    return entries


def summarize_experience(entries):
    """Returns (num_companies, avg_years_per_company, total_years)."""
    known = [yrs for _, yrs in entries if yrs is not None]
    num_companies = len(entries)
    avg_years = round(statistics.mean(known), 1) if known else None
    total_years = round(sum(known), 1) if known else None
    return num_companies, avg_years, total_years


def extract_matched_gaps_caveats(analysis_text: str):
    matched = extract_bullets(analysis_text, "MATCHED REQUIREMENTS", SECTION_LABELS)
    gaps = extract_bullets(analysis_text, "GAPS", SECTION_LABELS)
    caveats = extract_bullets(analysis_text, "CAVEATS", SECTION_LABELS)
    return matched, gaps, caveats


VERDICT_ORDER = {"Strong fit": 0, "Partial fit": 1, "Not a fit": 2, "Unknown": 3}

NAME_NOT_FOUND = (
    "Name not found, so it was not removed before sending. "
    "Naming the file after the candidate helps."
)


# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
def render():
    render_hero_banner(
        title="Resume Screening Intelligence",
        subtitle="Automated batch ranking, tenure analytics & candidate fit assessment against benchmark JDs",
        badge="Talent AI",
        icon="📄",
    )

    st.warning(
        "Decision-support only, not an auto-filter. Verify anything flagged here "
        "before advancing or rejecting a candidate on this basis alone.",
        icon="⚠️",
    )

    config = load_config()
    jd_count = len(list_pdf_names(config["jd_folder"])) if config.get("jd_folder") else 0
    resume_count = len(list_pdf_names(config["resume_folder"])) if config.get("resume_folder") else 0
    
    settings_label = "📁 Folder settings"
    if jd_count > 0 or resume_count > 0:
        settings_label += f" — {jd_count} JDs, {resume_count} Resumes detected"

    with st.expander(settings_label, expanded=not config["jd_folder"]):
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            jd_folder = st.text_input(
                "Job descriptions folder", value=config["jd_folder"], key="resume_jd_folder_input"
            )
            if jd_folder.strip():
                detected_jds = list_pdf_names(jd_folder.strip())
                st.caption(f"✓ {len(detected_jds)} PDF job descriptions available" if detected_jds else "⚠️ No PDF files found")
        with col_f2:
            resume_folder = st.text_input(
                "Resumes folder", value=config["resume_folder"], key="resume_resume_folder_input"
            )
            if resume_folder.strip():
                detected_resumes = list_pdf_names(resume_folder.strip())
                st.caption(f"✓ {len(detected_resumes)} candidate resumes available" if detected_resumes else "⚠️ No PDF files found")

        if st.button("Save folder settings", key="resume_save_config_button"):
            save_config({"jd_folder": jd_folder, "resume_folder": resume_folder})
            st.success("Saved — these folders will be pre-filled next time.")

    render_file_tiles(
        jd_folder, "Available job descriptions", "No PDF job descriptions found in that folder."
    )

    detected_jds = list_pdf_names(jd_folder.strip()) if jd_folder.strip() else []
    
    c_pick, c_text = st.columns([1, 1])
    with c_pick:
        quick_opts = ["-- Quick-Select from detected JDs --"] + [Path(f).stem for f in detected_jds] if detected_jds else []
        selected_jd_stem = st.selectbox(
            "Target Job Description",
            options=quick_opts if quick_opts else ["No JDs detected yet"],
            key="resume_quick_select",
            help="Select one of the detected JDs to auto-fill the role, or type custom query."
        ) if detected_jds else None

    with c_text:
        default_role = selected_jd_stem if (selected_jd_stem and selected_jd_stem != "-- Quick-Select from detected JDs --") else ""
        role = st.text_input(
            "Role name / search keyword",
            value=default_role,
            placeholder="e.g. Senior Structural Engineer",
            key="resume_role_input",
            help="Matches against JD filenames or file contents."
        )

    if st.button("⚡ Run Candidate Screening", type="primary", key="resume_run_button"):
        if not jd_folder.strip() or not resume_folder.strip():
            st.error("Fill in both folder paths above first.")
        elif not role.strip():
            st.error("Select or enter a role name first.")
        else:
            jd_texts = load_pdfs_from_folder(jd_folder)
            resumes = load_resumes_from_folder(resume_folder)

            matched_jd_file = find_matching_jd(role, jd_texts)
            if not matched_jd_file:
                st.error(f"Couldn't find a JD matching '{role}'. Check the JD folder filenames.")
            else:
                jd_text = jd_texts[matched_jd_file]

                results = []
                total_to_screen = len(resumes)
                progress = st.progress(0, text="Screening candidates...")
                for i, (fname, (resume_text, name_found)) in enumerate(resumes.items()):
                    analysis = assess_fit(jd_text, resume_text)
                    verdict = extract_verdict(analysis)
                    company_entries = extract_company_experience(analysis)
                    num_companies, avg_years, total_years = summarize_experience(company_entries)
                    current_company, current_years = extract_current_company(analysis)
                    core_skills = extract_core_skills(analysis)
                    matched, gaps, caveats = extract_matched_gaps_caveats(analysis)

                    nothing_parsed = (
                        verdict == "Unknown" and current_company is None
                        and not company_entries and not core_skills
                        and not matched and not gaps and not caveats
                    )
                    notes = f"Could not parse response: {analysis[:300]}" if nothing_parsed else ""
                    if not name_found:
                        notes = f"{NAME_NOT_FOUND} {notes}".strip()

                    results.append(
                        {
                            "file": fname,
                            "verdict": verdict,
                            "companies": company_entries,
                            "num_companies": num_companies,
                            "avg_years": avg_years,
                            "total_years": total_years,
                            "current_company": current_company,
                            "current_years": current_years,
                            "core_skills": core_skills,
                            "matched": matched,
                            "gaps": gaps,
                            "caveats": caveats,
                            "notes": notes,
                        }
                    )
                    progress.progress((i + 1) / total_to_screen, text=f"Screened {i + 1}/{total_to_screen}: {fname}")
                progress.empty()

                results.sort(
                    key=lambda r: (
                        VERDICT_ORDER.get(r["verdict"], 3),
                        -(r["total_years"] or 0),
                    )
                )
                for rank, r in enumerate(results, start=1):
                    r["rank"] = rank

                st.session_state["resume_results"] = results
                st.session_state["resume_matched_jd"] = matched_jd_file

    if "resume_results" in st.session_state:
        results = st.session_state["resume_results"]
        matched_jd_file = st.session_state["resume_matched_jd"]

        st.markdown(
            f"""
            <div style="background: rgba(99, 102, 241, 0.12); border: 1px solid rgba(99, 102, 241, 0.3); border-radius: 12px; padding: 1rem 1.4rem; margin: 1.5rem 0 0.5rem 0; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.6rem;">
                <div style="display: flex; align-items: center; gap: 12px;">
                    <div style="width: 38px; height: 38px; border-radius: 9px; background: rgba(99, 102, 241, 0.25); display: flex; align-items: center; justify-content: center; font-size: 1.25rem;">🎯</div>
                    <div>
                        <div style="color: #94A3B8; font-size: 0.74rem; text-transform: uppercase; font-weight: 700; letter-spacing: 0.06em;">Target Benchmark Job Description</div>
                        <div style="color: #FFFFFF; font-weight: 700; font-size: 1.1rem;">{html.escape(matched_jd_file)}</div>
                    </div>
                </div>
                <div style="background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 20px; padding: 4px 14px; font-size: 0.78rem; font-weight: 600;">
                    ✓ Screening Complete ({len(results)} evaluated)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        total_candidates = len(results)
        strong_fits = sum(1 for r in results if r["verdict"] == "Strong fit")
        partial_fits = sum(1 for r in results if r["verdict"] == "Partial fit")
        not_fits = sum(1 for r in results if r["verdict"] == "Not a fit")
        avg_exp_vals = [r["total_years"] for r in results if r.get("total_years") is not None]
        overall_avg_exp = f"{statistics.mean(avg_exp_vals):.1f} yrs" if avg_exp_vals else "—"

        render_kpi_row([
            {
                "label": "Candidates Evaluated",
                "value": str(total_candidates),
                "subtext": "resumes parsed & screened",
                "icon": "👥",
                "accent": "linear-gradient(90deg, #6366F1, #8B5CF6)",
            },
            {
                "label": "Strong Fits",
                "value": f"{strong_fits} ({round(100 * strong_fits / total_candidates)}%)" if total_candidates else "0",
                "subtext": "top recommended tier",
                "icon": "🌟",
                "accent": "linear-gradient(90deg, #10B981, #059669)",
            },
            {
                "label": "Partial Fits",
                "value": str(partial_fits),
                "subtext": "potential with minor gaps",
                "icon": "⚖️",
                "accent": "linear-gradient(90deg, #F59E0B, #D97706)",
            },
            {
                "label": "Not a Fit",
                "value": str(not_fits),
                "subtext": "unmatched qualifications",
                "icon": "⛔",
                "accent": "linear-gradient(90deg, #EF4444, #DC2626)",
            },
            {
                "label": "Avg Experience",
                "value": overall_avg_exp,
                "subtext": "candidate pool average",
                "icon": "⏳",
                "accent": "linear-gradient(90deg, #06B6D4, #0284C7)",
            },
        ])

        tab_table, tab_dossier = st.tabs(["📊 Executive Leaderboard", "🗂️ Candidate Dossiers (Deep Dive)"])

        with tab_table:
            f_col1, f_col2 = st.columns([1, 1])
            with f_col1:
                verdict_filter = st.selectbox(
                    "Filter by Verdict",
                    options=["All Candidates", "Strong fit only", "Partial fit only", "Not a fit only"],
                    key="resume_verdict_filter",
                )
            with f_col2:
                search_query = st.text_input(
                    "Search candidate name or skill",
                    placeholder="e.g. Tekla or Sinha",
                    key="resume_search_query",
                )

            filtered_results = results
            if verdict_filter == "Strong fit only":
                filtered_results = [r for r in filtered_results if r["verdict"] == "Strong fit"]
            elif verdict_filter == "Partial fit only":
                filtered_results = [r for r in filtered_results if r["verdict"] == "Partial fit"]
            elif verdict_filter == "Not a fit only":
                filtered_results = [r for r in filtered_results if r["verdict"] == "Not a fit"]

            if search_query.strip():
                q = search_query.strip().lower()
                filtered_results = [
                    r for r in filtered_results
                    if q in r["file"].lower() or any(q in s.lower() for s in r.get("core_skills", []))
                ]

            table_df = pd.DataFrame(
                [
                    {
                        "Rank": r["rank"],
                        "Candidate": r["file"],
                        "Verdict": r["verdict"],
                        "Current Employer": r["current_company"] or "—",
                        "Current Tenure (Yrs)": (
                            f"{r['current_years']:g}" if r["current_years"] is not None else "—"
                        ),
                        "Companies": r["num_companies"],
                        "Avg Yrs/Co": (
                            f"{r['avg_years']:g}" if r["avg_years"] is not None else "—"
                        ),
                        "Total Exp (Yrs)": (
                            f"{r['total_years']:g}" if r["total_years"] is not None else "—"
                        ),
                        "Core Skills": (
                            "; ".join(r["core_skills"]) if r["core_skills"] else "—"
                        ),
                        "Matched Requirements": (
                            "; ".join(r["matched"]) if r["matched"] else "—"
                        ),
                        "Gaps": "; ".join(r["gaps"]) if r["gaps"] else "—",
                        "Caveats": "; ".join(r["caveats"]) if r["caveats"] else "—",
                        "Notes": r["notes"] or "—",
                    }
                    for r in filtered_results
                ]
            )

            st.dataframe(
                table_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", format="#%d", width="small"),
                    "Candidate": st.column_config.TextColumn("Candidate Resume", width="medium"),
                    "Verdict": st.column_config.TextColumn("Verdict", width="small"),
                    "Current Employer": st.column_config.TextColumn("Current Employer", width="medium"),
                    "Current Tenure (Yrs)": st.column_config.TextColumn("Current Tenure", width="small"),
                    "Companies": st.column_config.NumberColumn("Companies", width="small"),
                    "Avg Yrs/Co": st.column_config.TextColumn("Avg Tenure", width="small"),
                    "Total Exp (Yrs)": st.column_config.TextColumn("Total Exp", width="small"),
                    "Core Skills": st.column_config.TextColumn("Core Proficiencies", width="large"),
                    "Matched Requirements": st.column_config.TextColumn("Matched Specs", width="large"),
                    "Gaps": st.column_config.TextColumn("Gaps", width="large"),
                    "Caveats": st.column_config.TextColumn("Caveats & Probes", width="large"),
                    "Notes": st.column_config.TextColumn("System Notes", width="medium"),
                },
            )

        with tab_dossier:
            verdict_badge_map = {
                "Strong fit": '<span class="badge-strong">🌟 Strong Fit</span>',
                "Partial fit": '<span class="badge-partial">⚖️ Partial Fit</span>',
                "Not a fit": '<span class="badge-unfit">⛔ Not a Fit</span>',
                "Unknown": '<span class="badge-cyan">❓ Unknown</span>',
            }

            for r in filtered_results:
                v_badge = verdict_badge_map.get(r["verdict"], f'<span class="badge-cyan">{html.escape(r["verdict"])}</span>')
                curr_info = f"{html.escape(r['current_company'] or 'None')} ({r['current_years']:g} yrs)" if r.get('current_years') is not None else html.escape(r.get('current_company') or '—')
                avg_info = f"{r['avg_years']:g} yrs" if r.get('avg_years') is not None else "—"
                tot_info = f"{r['total_years']:g} yrs" if r.get('total_years') is not None else "—"

                skills_html = "".join(f'<span class="skill-tag">{html.escape(s)}</span>' for s in r.get("core_skills", [])) or '<span style="color:#64748B;">None extracted</span>'

                matched_items = "".join(
                    f'<div class="dossier-item"><span style="color:#10B981; font-weight:700;">✓</span> <span>{html.escape(m)}</span></div>'
                    for m in r.get("matched", [])
                ) or '<div class="dossier-item" style="color:#64748B;">None clearly verified</div>'

                gap_items = "".join(
                    f'<div class="dossier-item"><span style="color:#F87171; font-weight:700;">✗</span> <span>{html.escape(g)}</span></div>'
                    for g in r.get("gaps", [])
                ) or '<div class="dossier-item" style="color:#10B981;">No explicit critical gaps detected</div>'

                caveat_html = ""
                if r.get("caveats"):
                    caveat_text = " • ".join(html.escape(c) for c in r["caveats"])
                    caveat_html = f'<div class="caveat-banner">⚠️ <b>Recruiter Caveats & Probes:</b> {caveat_text}</div>'

                card_html = f"""
                <div class="dossier-card">
                    <div class="dossier-header-row">
                        <div class="dossier-title-group">
                            <span class="rank-pill">#{r['rank']}</span>
                            <span class="dossier-name">{html.escape(r['file'])}</span>
                            {v_badge}
                        </div>
                        <div style="display: flex; gap: 6px; flex-wrap: wrap;">
                            <span class="metric-chip">🏢 Current: <b>{curr_info}</b></span>
                            <span class="metric-chip">⏱️ Avg/Co: <b>{avg_info}</b></span>
                            <span class="metric-chip">💼 Total Exp: <b>{tot_info}</b></span>
                        </div>
                    </div>
                    <div>
                        <div class="dossier-section-title">⚡ Core Proficiencies & Positives</div>
                        <div>{skills_html}</div>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; margin-top: 0.75rem;">
                        <div>
                            <div class="dossier-section-title">✓ Matched JD Requirements</div>
                            {matched_items}
                        </div>
                        <div>
                            <div class="dossier-section-title">✗ Gaps & Missing Evidence</div>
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
                    "Candidate": r["file"],
                    "Verdict": r["verdict"],
                    "Current Company": r["current_company"] or "—",
                    "Exp. in Current Co. (Yrs)": (
                        f"{r['current_years']:g}" if r["current_years"] is not None else "—"
                    ),
                    "Companies": r["num_companies"],
                    "Avg Yrs/Company": (
                        f"{r['avg_years']:g}" if r["avg_years"] is not None else "—"
                    ),
                    "Total Yrs Experience": (
                        f"{r['total_years']:g}" if r["total_years"] is not None else "—"
                    ),
                    "Core Skills/Positives": (
                        "; ".join(r["core_skills"]) if r["core_skills"] else "—"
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

        transposed_df = full_table_df.set_index("Candidate").T.reset_index().rename(columns={"index": "Metric"})
        csv_bytes = ("sep=,\n" + transposed_df.to_csv(index=False)).encode("utf-8-sig")

        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            "📥 Download Executive Comparison as CSV",
            data=csv_bytes,
            file_name=f"{matched_jd_file.rsplit('.', 1)[0]}_screening.csv",
            mime="text/csv",
            key="resume_download_button",
        )


if __name__ == "__main__":
    st.set_page_config(page_title="Resume Screening", page_icon="📄", layout="wide")
    inject_custom_css()
    render()
