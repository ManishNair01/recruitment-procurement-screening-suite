"""
Shared helpers for the screening tools (resume screening, TS <-> proposal
matching) — both structure their Gemini prompts the same way (a fixed set
of "LABEL:" sections) and need the same tolerant parsing to pull
structured fields back out of the response text. Also holds the
config.json load/save helpers each tool's sidebar uses for its folder
settings, so paths live in one file instead of hardcoded in each script.
"""

import json
import os
import re
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv, set_key


# When frozen by PyInstaller, __file__ resolves inside the temporary
# extraction directory (_MEIPASS for --onefile), which is wiped and
# re-created every run — config.json/.env would never persist there.
# sys.executable is the actual .exe on disk, so config lives next to
# that instead. Running from source, this is just this file's folder.
if getattr(sys, "frozen", False):
    _BASE_DIR = Path(sys.executable).resolve().parent
else:
    _BASE_DIR = Path(__file__).resolve().parent

CONFIG_PATH = _BASE_DIR / "config.json"
ENV_PATH = _BASE_DIR / ".env"


def load_env() -> None:
    """Loads GEMINI_API_KEY (and anything else) from .env next to this
    file into the process environment, if present. Safe to call even
    when .env doesn't exist — an already-set shell/user env var still
    works either way, since load_dotenv() doesn't override existing
    environment variables by default."""
    load_dotenv(ENV_PATH)


def ensure_api_key() -> str:
    """Returns a usable GEMINI_API_KEY. If none is set (env var or .env),
    renders a one-time setup form in the page asking for it, saves it to
    .env next to the app, and stops the script — so someone running a
    packaged build doesn't need to know what a .env file is, let alone
    hand-edit one. Call this once per entry point instead of reading the
    env var directly."""
    load_env()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key and api_key.lower() != "your-key-here":
        return api_key

    st.title("🧭 Screening Suite — First-time setup")
    st.info(
        "Enter your Gemini API key to continue. It's saved locally to a "
        "`.env` file next to this app and only ever sent to Google's API "
        "when you run a screening — never anywhere else."
    )
    key_input = st.text_input(
        "Gemini API key", type="password", key="setup_api_key_input"
    )
    if st.button("Save and continue", type="primary", key="setup_api_key_button"):
        if not key_input.strip():
            st.error("Enter a key first.")
        else:
            ENV_PATH.touch(exist_ok=True)
            set_key(str(ENV_PATH), "GEMINI_API_KEY", key_input.strip())
            st.rerun()
    st.stop()


DEFAULT_CONFIG = {
    "jd_folder": "",
    "resume_folder": "",
    "ts_folder": "",
    "proposal_folder": "",
    "ts_keywords": ["ts", "spec"],
    "proposal_keywords": ["proposal", "offer", "quote"],
}


def load_config() -> dict:
    """Reads config.json next to this file. Missing keys (e.g. an older
    config from before a new setting was added) fall back to defaults."""
    saved = {}
    if CONFIG_PATH.exists():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            saved = {}
    return {**DEFAULT_CONFIG, **saved}


def save_config(updates: dict) -> None:
    """Merges `updates` into the existing config and writes it back."""
    config = load_config()
    config.update(updates)
    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")


def parse_number(value: str):
    """Pulls a float out of a 'X unit(s)' / 'unknown' style string."""
    value = value.strip().lower()
    if value == "unknown" or not value:
        return None
    num_match = re.search(r"\d+(?:\.\d+)?", value)
    if not num_match:
        return None
    try:
        return float(num_match.group())
    except ValueError:
        return None


def extract_section(analysis_text: str, label: str, section_labels) -> str:
    """Returns the raw text of one section out of a response structured as
    a series of "LABEL" or "LABEL:" headers. Tolerates the model dropping
    the trailing colon on a header (observed in practice on longer
    responses, where the model drifts from the requested format) and
    stops at the next known header regardless of whether that one has a
    colon either."""
    other_labels = "|".join(re.escape(l) for l in section_labels if l != label)
    pattern = (
        rf"{re.escape(label)}:?[ \t]*\n?(.*?)"
        rf"(?:\n(?:{other_labels})\b|\Z)"
    )
    match = re.search(pattern, analysis_text, re.DOTALL)
    return match.group(1).strip() if match else ""


def extract_bullets(analysis_text: str, label: str, section_labels):
    """Returns one section's lines as a list of bullet strings, with
    leading bullet markers/whitespace stripped and blank lines dropped."""
    section = extract_section(analysis_text, label, section_labels)
    return [line.strip("-• \t") for line in section.splitlines() if line.strip("-• \t")]


# The color theme itself (accent color, background, font) lives in
# .streamlit/config.toml — this is the polish Streamlit's theme system
# can't reach: spacing, alert/button/dataframe shape, and trimming the
# default chrome. Call once per page load, not per widget — it's cheap,
# but there's no reason to inject the same <style> block twice.
_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Trim the default top padding so the page doesn't feel like it starts
   halfway down the screen */
.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Hide the "Made with Streamlit" footer — keep the menu (Rerun/Settings) */
footer { visibility: hidden; }

h1, h2, h3 {
    font-weight: 600;
    letter-spacing: -0.01em;
}

h2 {
    border-bottom: 1px solid #ECECF4;
    padding-bottom: 0.5rem;
}

/* Alert boxes (warning/success/error) — soften into rounded cards */
div[data-testid="stAlert"] {
    border-radius: 10px;
    border: 1px solid rgba(0, 0, 0, 0.06);
}

/* Buttons — rounded, subtle lift on hover */
.stButton > button, .stDownloadButton > button {
    border-radius: 8px;
    font-weight: 500;
    transition: transform 0.05s ease-in, box-shadow 0.15s ease-in;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    box-shadow: 0 2px 8px rgba(108, 92, 231, 0.25);
}

/* Text inputs — rounded to match buttons */
.stTextInput > div > div > input {
    border-radius: 8px;
}

/* Dataframe — rounded container with a soft border instead of a hard edge */
div[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #ECECF4;
}

/* Expander — rounded, slightly separated from surrounding content */
div[data-testid="stExpander"] {
    border-radius: 10px;
    border: 1px solid #ECECF4;
}

/* Sidebar — a touch more breathing room */
section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}
</style>
"""


def inject_custom_css() -> None:
    """Applies the shared visual polish (fonts, rounded corners, spacing)
    on top of the .streamlit/config.toml color theme. Call once per page
    load from each entry point (not from inside render()), so it isn't
    injected twice when a tool also runs standalone."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
