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
send the top N to Gemini) is the natural next step. Not needed yet.

Folder paths are not hardcoded here — they're set from the "Folder
settings" expander in the UI and persisted to config.json (shared with
app_ts_proposal_match.py) via screening_utils.save_config, so pointing
this at a different JD/resume folder doesn't require editing this file.

Install:  pip install streamlit PyPDF2 google-generativeai pandas
Run:      streamlit run app_batch_screen.py

Before running, set your API key as an environment variable instead of
hardcoding it in this file:
    Windows (PowerShell):  $env:GEMINI_API_KEY = "your-key-here"
    macOS/Linux:            export GEMINI_API_KEY="your-key-here"
"""

import os
import statistics

import streamlit as st
import pandas as pd
import PyPDF2
import google.generativeai as genai

from screening_utils import (
    parse_number, extract_section, extract_bullets, load_config, save_config,
    ensure_api_key, inject_custom_css,
)


GEMINI_API_KEY = ensure_api_key()
genai.configure(api_key=GEMINI_API_KEY)

# Single source of truth for the model name — update here only, if Google
# retires this one too (has happened twice already in this project).
GEMINI_MODEL = "gemini-3.6-flash"

SECTION_LABELS = (
    "VERDICT", "CURRENT COMPANY", "COMPANY EXPERIENCE", "CORE SKILLS",
    "MATCHED REQUIREMENTS", "GAPS", "CAVEATS",
)


# ---------------------------------------------------------------
# Folder loading — runs once per session, not once per resume/query
# ---------------------------------------------------------------
@st.cache_data
def load_pdfs_from_folder(folder_path):
    """Returns {filename: full_text} for every PDF in the folder."""
    texts = {}
    for fname in sorted(os.listdir(folder_path)):
        if fname.lower().endswith(".pdf"):
            path = os.path.join(folder_path, fname)
            reader = PyPDF2.PdfReader(path)
            texts[fname] = "\n".join(p.extract_text() or "" for p in reader.pages)
    return texts


# ---------------------------------------------------------------
# Step 1: match the requested role to a JD file
# ---------------------------------------------------------------
def find_matching_jd(role: str, jd_texts: dict) -> str:
    """Returns the filename of the JD that best matches the role name."""
    # cheap path: exact/partial filename match first, no API call needed
    for fname in jd_texts:
        if role.lower() in fname.lower():
            return fname

    # fallback: ask Gemini to pick from a list of filenames + short snippets
    listing = "\n".join(
        f"- {fname}: {text[:200].strip()}..." for fname, text in jd_texts.items()
    )
    prompt = f"""Given this role name: "{role}"

And this list of job description files (filename: first 200 characters):
{listing}

Reply with ONLY the exact filename that best matches the role. No other text."""

    model = genai.GenerativeModel(GEMINI_MODEL)
    response = model.generate_content(prompt)
    guess = response.text.strip()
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


def extract_verdict(analysis_text: str) -> str:
    section = extract_section(analysis_text, "VERDICT", SECTION_LABELS)
    for verdict in ("Strong fit", "Partial fit", "Not a fit"):
        if verdict.lower() in section.lower():
            return verdict
    return "Unknown"


def extract_current_company(analysis_text: str):
    """Pulls the CURRENT COMPANY line into (company, years). Returns
    (None, None) if the section is missing or the candidate has no
    current employer."""
    section = extract_section(analysis_text, "CURRENT COMPANY", SECTION_LABELS)
    if not section:
        return None, None

    line = section.splitlines()[0].strip("-• \t")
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


# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
def render():
    st.header("Resume Screening")
    st.warning(
        "Decision-support only, not an auto-filter. Verify anything flagged here "
        "before advancing or rejecting a candidate on this basis alone.",
        icon="⚠️",
    )

    config = load_config()
    with st.expander("Folder settings", expanded=not config["jd_folder"]):
        jd_folder = st.text_input(
            "Job descriptions folder", value=config["jd_folder"], key="resume_jd_folder_input"
        )
        resume_folder = st.text_input(
            "Resumes folder", value=config["resume_folder"], key="resume_resume_folder_input"
        )
        if st.button("Save folder settings", key="resume_save_config_button"):
            save_config({"jd_folder": jd_folder, "resume_folder": resume_folder})
            st.success("Saved — these folders will be pre-filled next time.")

    role = st.text_input(
        "Role to screen for", placeholder="e.g. Senior Backend Engineer", key="resume_role_input"
    )

    if st.button("Run screening", type="primary", key="resume_run_button"):
        if not jd_folder.strip() or not resume_folder.strip():
            st.error("Fill in both folder paths above first.")
        elif not role.strip():
            st.error("Enter a role name first.")
        else:
            jd_texts = load_pdfs_from_folder(jd_folder)
            resume_texts = load_pdfs_from_folder(resume_folder)

            matched_jd_file = find_matching_jd(role, jd_texts)
            if not matched_jd_file:
                st.error(f"Couldn't find a JD matching '{role}'. Check the JD folder filenames.")
            else:
                jd_text = jd_texts[matched_jd_file]

                results = []
                progress = st.progress(0, text="Screening candidates...")
                for i, (fname, resume_text) in enumerate(resume_texts.items()):
                    analysis = assess_fit(jd_text, resume_text)
                    verdict = extract_verdict(analysis)
                    company_entries = extract_company_experience(analysis)
                    num_companies, avg_years, total_years = summarize_experience(company_entries)
                    current_company, current_years = extract_current_company(analysis)
                    core_skills = extract_core_skills(analysis)
                    matched, gaps, caveats = extract_matched_gaps_caveats(analysis)

                    # If nothing at all could be parsed out of the response,
                    # surface that directly instead of a silent blank row —
                    # usually means the model's reply got cut off, was
                    # blocked, or didn't follow the requested format.
                    nothing_parsed = (
                        verdict == "Unknown" and current_company is None
                        and not company_entries and not core_skills
                        and not matched and not gaps and not caveats
                    )
                    notes = f"Could not parse response: {analysis[:300]}" if nothing_parsed else ""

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
                    progress.progress((i + 1) / len(resume_texts), text=f"Screened {fname}")
                progress.empty()

                # Rank: verdict first, then longer total relevant tenure as tiebreaker
                results.sort(
                    key=lambda r: (
                        VERDICT_ORDER.get(r["verdict"], 3),
                        -(r["total_years"] or 0),
                    )
                )
                for rank, r in enumerate(results, start=1):
                    r["rank"] = rank

                # Stored in session_state, not a local variable — clicking
                # the download button below reruns the whole script, and by
                # then st.button("Run screening") has gone back to False, so
                # anything not persisted here would vanish immediately.
                st.session_state["resume_results"] = results
                st.session_state["resume_matched_jd"] = matched_jd_file

    if "resume_results" in st.session_state:
        results = st.session_state["resume_results"]
        matched_jd_file = st.session_state["resume_matched_jd"]

        st.success(f"Matched JD: **{matched_jd_file}**")
        st.markdown("---")
        st.subheader(f"Results ({len(results)} candidates)")

        table_df = pd.DataFrame(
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
        st.dataframe(table_df, width="stretch", hide_index=True)

        # Transposed for the CSV export only — one row per metric, one
        # column per candidate — so long text fields (Gaps, Caveats, etc.)
        # each get their own row instead of stretching a single row wide.
        transposed_df = table_df.set_index("Candidate").T.reset_index().rename(columns={"index": "Metric"})

        # The "sep=,\n" directive line forces Excel to split on commas when
        # the file is opened directly (double-click), regardless of the
        # Windows regional list-separator setting.
        csv_bytes = ("sep=,\n" + transposed_df.to_csv(index=False)).encode("utf-8-sig")
        st.download_button(
            "Download comparison as CSV",
            data=csv_bytes,
            file_name=f"{matched_jd_file.rsplit('.', 1)[0]}_screening.csv",
            mime="text/csv",
            key="resume_download_button",
        )


if __name__ == "__main__":
    st.set_page_config(page_title="Resume Screening", page_icon="📄", layout="wide")
    inject_custom_css()
    render()
