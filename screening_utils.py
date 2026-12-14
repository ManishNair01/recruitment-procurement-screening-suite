"""
Shared helpers for the screening tools (resume screening, TS <-> proposal
matching) — both structure their LLM prompts the same way (a fixed set
of "LABEL:" sections) and need the same tolerant parsing to pull
structured fields back out of the response text. Also holds the
OpenRouter call used by both tools, and the config.json load/save helpers
each tool's sidebar uses for its folder settings, so paths live in one
file instead of hardcoded in each script.
"""

import html
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv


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
    """Loads OPENROUTER_API_KEY (and anything else) from .env into the
    process environment, if present. Safe to call even when no .env
    exists. load_dotenv() never overrides a variable that's already set,
    so a real shell/user env var takes precedence over the .env next to
    the app/exe."""
    load_dotenv(ENV_PATH)


def ensure_api_key() -> str:
    """Returns a usable OPENROUTER_API_KEY (env var or .env). If none is
    set, shows an error saying where to put one and stops the script,
    rather than letting every screening row fail with an API error. Call
    this once per entry point before generate_text(), which reads the key
    from the environment this populates."""
    load_env()
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if api_key and api_key.lower() != "your-key-here":
        return api_key

    st.error(
        "No OpenRouter API key found. Set `OPENROUTER_API_KEY` as an "
        f"environment variable, or add it to `{ENV_PATH}` "
        "(see `.env.example`), then reload this page."
    )
    st.stop()


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Single source of truth for the model — an OpenRouter slug
# ("<provider>/<model>"). Update here if it gets retired, or override
# without touching code by setting OPENROUTER_MODEL (env var or .env).
# Keep this an open-weights model with a permissive licence (this one is
# MIT, weights on Hugging Face). It's also served by ~30 providers, so
# OpenRouter can fail over when one is rate-limited.
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"

# Seconds. Long resume/proposal prompts with an 8k-token cap can
# legitimately take a while; this just keeps a dead connection from
# hanging the whole screening run forever.
REQUEST_TIMEOUT = 120

# Used when a caller doesn't pass max_tokens. Without a cap OpenRouter
# reserves the model's full completion limit (131k+ here) against the
# key's credit, and a credit-limited key gets HTTP 402 before generating
# anything. Callers that expect long output pass their own (8192).
DEFAULT_MAX_TOKENS = 1024


# OpenRouter spreads one model over many providers, and they don't all
# behave: a reply can be cut off, die mid-stream (finish_reason "error"),
# or arrive with the model's raw thinking mixed into the answer. The
# parsers would turn any of those into blank or garbled table cells with
# no warning, so such replies are retried (a retry usually lands on a
# different provider) and, if still bad, raised as errors instead.
MAX_ATTEMPTS = 3
RETRY_DELAY = 2  # seconds
_THINKING_LEAK = ("end▁of▁thinking", "</think>", "<think>")


class OpenRouterError(RuntimeError):
    """An OpenRouter call failed or came back with no usable text."""


class _RetryableError(OpenRouterError):
    """A failure worth another attempt (transient, or a bad reply)."""


def generate_text(prompt: str, max_tokens=None) -> str:
    """Sends `prompt` as a single user message to OpenRouter and returns
    the reply text. Raises OpenRouterError on any failure (missing key,
    network error, HTTP/API error, an empty, truncated or garbled reply)
    — callers decide whether to surface that or swallow it into the
    results table. Transient failures and bad replies are retried up to
    MAX_ATTEMPTS times first."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set (call ensure_api_key() first).")

    payload = {
        "model": os.environ.get("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL,
        "messages": [
            # The prompts ask for tenure "so far" but never give a date,
            # and a model with no clock guesses the year.
            {"role": "system", "content": f"Today's date is {date.today().isoformat()}."},
            {"role": "user", "content": prompt},
        ],
        # The default model is a reasoning model whose hidden thinking
        # tokens count against max_tokens, so a long resume can use the
        # whole budget and come back empty (finish_reason=length). These
        # are extraction/ranking prompts with a fixed output format and
        # don't need it; models that can't toggle it ignore the field.
        "reasoning": {"enabled": False},
        "max_tokens": max_tokens or DEFAULT_MAX_TOKENS,
    }

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return _request_once(payload, api_key)
        except _RetryableError as exc:
            if attempt == MAX_ATTEMPTS:
                raise OpenRouterError(f"{exc} (gave up after {MAX_ATTEMPTS} attempts)") from exc
            time.sleep(RETRY_DELAY)


def _request_once(payload: dict, api_key: str) -> str:
    """One API call. Returns the reply text, or raises _RetryableError for
    transient failures and unusable replies, OpenRouterError for the rest
    (bad key, out of credit, ...), which another attempt won't fix."""
    try:
        response = requests.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise _RetryableError(f"request failed: {exc}") from exc

    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        data = {}

    # OpenRouter can also return HTTP 200 with an "error" body when the
    # upstream provider fails mid-request, so check both.
    if response.status_code != 200 or "error" in data:
        error = data.get("error")
        detail = error.get("message") if isinstance(error, dict) else response.text[:300]
        message = f"HTTP {response.status_code}: {detail}"
        # If OpenRouter reports that key cannot afford requested max_tokens, auto-clamp and retry
        if response.status_code == 402:
            num_match = re.search(r"can only afford (\d+)", detail)
            if num_match:
                afford = int(num_match.group(1))
                if afford >= 500 and payload.get("max_tokens", 0) > afford:
                    payload["max_tokens"] = afford - 100
                    raise _RetryableError(f"Clamped max_tokens to {payload['max_tokens']} (afforded: {afford})")
        transient = response.status_code in (408, 429) or response.status_code >= 500
        # A 200 carrying an "error" body is an upstream provider failure.
        if transient or response.status_code == 200:
            raise _RetryableError(message)
        raise OpenRouterError(message)

    choices = data.get("choices") or []
    choice = choices[0] if choices else {}
    finish = choice.get("finish_reason", "unknown")
    text = ((choice.get("message") or {}).get("content") or "").strip()
    if not text:
        raise _RetryableError(f"no text returned (finish_reason={finish})")
    if finish in ("length", "error"):
        raise _RetryableError(f"reply was cut off (finish_reason={finish})")
    if any(marker in text for marker in _THINKING_LEAK):
        raise _RetryableError("reply contained the model's raw reasoning instead of the answer")
    return text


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


# Matches the commas in 8,500,000 and in the Indian 85,00,000. A comma before
# a single digit is left alone, since that isn't a thousands separator.
_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{2,3}(?!\d))")


def drop_thousands_commas(text: str) -> str:
    return _THOUSANDS_COMMA.sub("", text)


def parse_number(value: str):
    """Pulls a float out of a 'X unit(s)' / 'unknown' style string."""
    value = drop_thousands_commas(value).strip().lower()
    if value == "unknown" or not value:
        return None
    num_match = re.search(r"\d+(?:\.\d+)?", value)
    if not num_match:
        return None
    try:
        return float(num_match.group())
    except ValueError:
        return None


# The prompts ask for plain text, but models sometimes reply in Markdown.
# Bold markers or heading hashes around a header would hide it, so one
# section would run into the next.
_MARKDOWN = re.compile(r"\*\*|^[ \t]*#{1,6}[ \t]+", re.MULTILINE)
BULLET_CHARS = "-•* \t"


def extract_section(analysis_text: str, label: str, section_labels) -> str:
    """Returns the text of one section out of a response structured as
    a series of "LABEL" or "LABEL:" headers, with Markdown bold and
    headings removed. Tolerates the model dropping the trailing colon on a
    header (observed in practice on longer responses, where the model
    drifts from the requested format) and stops at the next known header
    regardless of whether that one has a colon either."""
    other_labels = "|".join(re.escape(l) for l in section_labels if l != label)
    pattern = (
        rf"{re.escape(label)}:?[ \t]*\n?(.*?)"
        rf"(?:\n(?:{other_labels})\b|\Z)"
    )
    match = re.search(pattern, _MARKDOWN.sub("", analysis_text), re.DOTALL)
    return match.group(1).strip() if match else ""


# "None", "N/A", "No gaps identified" and the like say that a section is empty.
# The end or punctuation has to follow, so "None of the drawings" is kept.
_NOTHING = re.compile(
    r"(?:none|nil|n/a|no (?:significant |major )?(?:gaps|caveats))"
    r"(?: (?:identified|found|noted))?"
    r"(?:$|\s*[.,;:(]|\s+[-–—])",
    re.IGNORECASE,
)
_EXCEPTION = re.compile(r"\b(?:but|however|except|although)\b", re.IGNORECASE)


def _is_item(line: str) -> bool:
    if not line:
        return False
    return not _NOTHING.match(line) or bool(_EXCEPTION.search(line))


def extract_bullets(analysis_text: str, label: str, section_labels):
    """Returns one section's lines as a list of bullet strings, with
    leading bullet markers/whitespace stripped, and blank lines and "None"
    placeholders dropped."""
    section = extract_section(analysis_text, label, section_labels)
    lines = (line.strip(BULLET_CHARS) for line in section.splitlines())
    return [line for line in lines if _is_item(line)]


# The color theme itself (accent color, background, font) lives in
# .streamlit/config.toml — this is the polish Streamlit's theme system
# can't reach: spacing, alert/button/dataframe shape, glassmorphism,
# executive KPI cards, dossier badges, and trimming default chrome.
_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, .stText {
    font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F8FAFC;
}

/* Page container with top ambient glow */
.stApp {
    background-color: #0B0F19;
    background-image: 
        radial-gradient(ellipse 70% 40% at 50% -10%, rgba(99, 102, 241, 0.12), transparent),
        radial-gradient(ellipse 40% 30% at 90% 10%, rgba(139, 92, 246, 0.08), transparent);
    background-attachment: fixed;
}

.block-container {
    padding-top: 1.75rem;
    padding-bottom: 3.5rem;
    max-width: 1240px;
}

/* Hide default streamlit footer, keep header controls */
footer { visibility: hidden; }

/* Refined Typography */
h1, h2, h3, h4 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #FFFFFF;
}

h1 {
    font-size: 2.1rem;
    line-height: 1.2;
}

h2 {
    font-size: 1.45rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    padding-bottom: 0.6rem;
    margin-top: 1.25rem;
    margin-bottom: 1rem;
}

h3 {
    font-size: 1.15rem;
    color: #E2E8F0;
}

p, span, label {
    color: #CBD5E1;
}

/* Executive Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(26, 34, 52, 0.75) 0%, rgba(15, 23, 42, 0.9) 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(14px);
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}
.hero-title-group {
    display: flex;
    align-items: center;
    gap: 1rem;
}
.hero-icon-box {
    width: 52px;
    height: 52px;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.25) 0%, rgba(139, 92, 246, 0.2) 100%);
    border: 1px solid rgba(99, 102, 241, 0.4);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.75rem;
    box-shadow: 0 0 20px rgba(99, 102, 241, 0.25);
}
.hero-title {
    margin: 0;
    font-size: 1.65rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.02em;
}
.hero-subtitle {
    margin: 0.2rem 0 0 0;
    font-size: 0.88rem;
    color: #94A3B8;
}
.hero-badge {
    background: rgba(99, 102, 241, 0.15);
    color: #A5B4FC;
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 20px;
    padding: 0.35rem 0.85rem;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}
.live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: #10B981;
    box-shadow: 0 0 8px #10B981;
    display: inline-block;
}

/* Executive KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 1rem;
    margin: 1.25rem 0 1.75rem 0;
}
.kpi-card {
    background: linear-gradient(145deg, rgba(26, 34, 55, 0.75) 0%, rgba(15, 23, 42, 0.9) 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(12px);
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(99, 102, 241, 0.4);
    box-shadow: 0 12px 28px -6px rgba(0, 0, 0, 0.45), 0 0 20px rgba(99, 102, 241, 0.15);
}
.kpi-accent-bar {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
}
.kpi-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.5rem;
}
.kpi-label {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
}
.kpi-icon-wrap {
    font-size: 1.15rem;
    width: 32px;
    height: 32px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.07);
}
.kpi-value {
    font-size: 1.95rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.1;
    letter-spacing: -0.025em;
}
.kpi-subtext {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.35rem;
    display: flex;
    align-items: center;
    gap: 0.3rem;
}

/* Status Badges */
.badge-strong {
    background: rgba(16, 185, 129, 0.15);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.35);
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 5px;
}
.badge-partial {
    background: rgba(245, 158, 11, 0.15);
    color: #FBBF24;
    border: 1px solid rgba(245, 158, 11, 0.35);
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 5px;
}
.badge-unfit {
    background: rgba(239, 68, 68, 0.15);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.35);
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 5px;
}
.badge-cyan {
    background: rgba(6, 182, 212, 0.15);
    color: #22D3EE;
    border: 1px solid rgba(6, 182, 212, 0.35);
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 5px;
}

/* Candidate & Proposal Dossier Cards */
.dossier-card {
    background: linear-gradient(145deg, rgba(22, 30, 48, 0.8) 0%, rgba(15, 23, 42, 0.95) 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 1.35rem 1.45rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.28);
    backdrop-filter: blur(10px);
    transition: all 0.2s ease;
}
.dossier-card:hover {
    border-color: rgba(99, 102, 241, 0.35);
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.4), 0 0 15px rgba(99, 102, 241, 0.1);
}
.dossier-header-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding-bottom: 0.9rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
    margin-bottom: 1rem;
}
.dossier-title-group {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}
.rank-pill {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.25) 0%, rgba(79, 70, 229, 0.35) 100%);
    color: #C7D2FE;
    border: 1px solid rgba(99, 102, 241, 0.4);
    border-radius: 8px;
    font-size: 0.82rem;
    font-weight: 700;
    padding: 3px 10px;
    letter-spacing: -0.01em;
}
.dossier-name {
    font-size: 1.15rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0;
}
.metric-chip {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 0.82rem;
    color: #CBD5E1;
    display: inline-flex;
    align-items: center;
    gap: 5px;
}
.skill-tag {
    background: rgba(99, 102, 241, 0.12);
    color: #A5B4FC;
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 0.78rem;
    font-weight: 500;
    display: inline-block;
    margin: 2px 4px 4px 0;
}
.dossier-section-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94A3B8;
    margin: 0.75rem 0 0.4rem 0;
    display: flex;
    align-items: center;
    gap: 6px;
}
.dossier-item {
    font-size: 0.84rem;
    color: #E2E8F0;
    margin-bottom: 0.3rem;
    display: flex;
    align-items: flex-start;
    gap: 7px;
    line-height: 1.4;
}
.caveat-banner {
    background: rgba(245, 158, 11, 0.08);
    border-left: 3px solid #F59E0B;
    border-radius: 0 8px 8px 0;
    padding: 0.65rem 0.95rem;
    font-size: 0.82rem;
    color: #FDE68A;
    margin-top: 0.65rem;
    line-height: 1.45;
}

/* File Explorer Tiles */
.file-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(165px, 1fr));
    gap: 0.85rem;
    margin-top: 0.5rem;
}
.file-tile {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.45rem;
    padding: 1rem 0.8rem;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    background: rgba(19, 27, 46, 0.65);
    text-align: center;
    transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1);
    position: relative;
    overflow: hidden;
}
.file-tile:hover {
    background: rgba(28, 39, 66, 0.85);
    border-color: rgba(99, 102, 241, 0.45);
    transform: translateY(-2px);
    box-shadow: 0 8px 24px -4px rgba(0, 0, 0, 0.4), 0 0 16px rgba(99, 102, 241, 0.2);
}
.file-tile .file-icon-box {
    width: 44px;
    height: 44px;
    border-radius: 10px;
    background: rgba(99, 102, 241, 0.12);
    border: 1px solid rgba(99, 102, 241, 0.22);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.5rem;
    box-shadow: 0 2px 10px rgba(99, 102, 241, 0.15);
}
.file-tile .file-name {
    font-size: 0.82rem;
    font-weight: 500;
    color: #E2E8F0;
    max-width: 100%;
    overflow-wrap: anywhere;
    line-height: 1.35;
}

/* Streamlit Native Widget Overrides */
div[data-testid="stAlert"] {
    background-color: rgba(19, 27, 46, 0.75);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    backdrop-filter: blur(10px);
}

.stButton > button {
    background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.35rem !important;
    box-shadow: 0 2px 12px rgba(99, 102, 241, 0.35) !important;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #7C3AED 0%, #6366F1 100%) !important;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.55) !important;
    transform: translateY(-1px) !important;
    border-color: rgba(255, 255, 255, 0.25) !important;
}

.stDownloadButton > button {
    background: rgba(30, 41, 59, 0.75) !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.35rem !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2) !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton > button:hover {
    background: rgba(51, 65, 85, 0.9) !important;
    border-color: #6366F1 !important;
    box-shadow: 0 4px 16px rgba(99, 102, 241, 0.25) !important;
    transform: translateY(-1px) !important;
}

.stTextInput > div > div > input, 
.stSelectbox > div > div {
    background-color: rgba(19, 27, 46, 0.75) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #F8FAFC !important;
    border-radius: 9px !important;
    transition: all 0.2s ease !important;
}
.stTextInput > div > div > input:focus, 
.stSelectbox > div > div:focus-within {
    border-color: #6366F1 !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.3) !important;
}

div[data-testid="stExpander"] {
    background-color: rgba(19, 27, 46, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
}

div[data-testid="stDataFrame"] {
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    overflow: hidden;
    background-color: rgba(15, 23, 42, 0.7);
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: rgba(19, 27, 46, 0.6);
    padding: 5px;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.07);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 7px;
    color: #94A3B8;
    font-weight: 500;
    padding: 7px 18px;
    border: none;
    transition: all 0.15s ease;
}
.stTabs [aria-selected="true"] {
    background-color: #4F46E5 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 10px rgba(79, 70, 229, 0.4);
}

section[data-testid="stSidebar"] {
    background-color: #0F172A;
    border-right: 1px solid rgba(255, 255, 255, 0.07);
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

/* Custom Scrollbars */
::-webkit-scrollbar {
    width: 7px;
    height: 7px;
}
::-webkit-scrollbar-track {
    background: rgba(11, 15, 25, 0.8);
}
::-webkit-scrollbar-thumb {
    background: rgba(255, 255, 255, 0.15);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(99, 102, 241, 0.4);
}
</style>
"""


def inject_custom_css() -> None:
    """Applies the modern executive dark visual polish (fonts, glassmorphic
    cards, glowing buttons, spacing, KPI cards). Call once per page load from
    each entry point."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_hero_banner(title: str, subtitle: str, badge: str = "Decision Support AI", icon: str = "🧭") -> None:
    """Renders a sleek executive header banner with subtle gradient glow
    and live status badge."""
    banner_html = f"""
    <div class="hero-banner">
        <div class="hero-title-group">
            <div class="hero-icon-box">{icon}</div>
            <div>
                <h1 class="hero-title">{html.escape(title)}</h1>
                <p class="hero-subtitle">{html.escape(subtitle)}</p>
            </div>
        </div>
        <div class="hero-badge">
            <span class="live-dot"></span>
            <span>{html.escape(badge)}</span>
        </div>
    </div>
    """
    st.markdown(banner_html, unsafe_allow_html=True)


def render_kpi_row(cards: list) -> None:
    """Renders a row of responsive executive KPI stat cards.
    Each card dict format:
      {
        "label": "Total Screened",
        "value": "24",
        "subtext": "candidates evaluated",
        "icon": "👥",
        "accent": "linear-gradient(90deg, #6366F1, #8B5CF6)"  (optional)
      }
    """
    card_htmls = []
    default_accents = [
        "linear-gradient(90deg, #6366F1, #8B5CF6)",
        "linear-gradient(90deg, #10B981, #059669)",
        "linear-gradient(90deg, #F59E0B, #D97706)",
        "linear-gradient(90deg, #EF4444, #DC2626)",
        "linear-gradient(90deg, #06B6D4, #0284C7)",
    ]

    for idx, card in enumerate(cards):
        accent = card.get("accent") or default_accents[idx % len(default_accents)]
        label = html.escape(str(card.get("label", "")))
        value = html.escape(str(card.get("value", "")))
        subtext = html.escape(str(card.get("subtext", "")))
        icon = card.get("icon", "📊")

        subtext_html = f'<div class="kpi-subtext">{subtext}</div>' if subtext else ""
        card_htmls.append(
            f"""
            <div class="kpi-card">
                <div class="kpi-accent-bar" style="background: {accent};"></div>
                <div class="kpi-header">
                    <span class="kpi-label">{label}</span>
                    <div class="kpi-icon-wrap">{icon}</div>
                </div>
                <div class="kpi-value">{value}</div>
                {subtext_html}
            </div>
            """
        )

    grid_html = f'<div class="kpi-grid">{"".join(card_htmls)}</div>'
    # Markdown ends an HTML block at a blank line and shows the indented lines
    # after it as code, so the template's blank lines and indents have to go.
    lines = (line.strip() for line in grid_html.splitlines())
    st.markdown("\n".join(line for line in lines if line), unsafe_allow_html=True)


def file_version(path: str):
    """Changes when a file is edited or replaced. Pass it to a cached reader,
    along with the path, so the cache doesn't serve the old text."""
    info = os.stat(path)
    return info.st_mtime_ns, info.st_size


def list_pdf_names(folder_path, keywords=None):
    """Sorted filenames of the PDFs in `folder_path`; [] if the folder is
    blank, missing, or unreadable. If `keywords` is given, only filenames
    containing at least one (case-insensitive) are kept."""
    try:
        names = sorted(f for f in os.listdir(folder_path) if f.lower().endswith(".pdf"))
    except OSError:
        return []
    if keywords is not None:
        names = [n for n in names if any(kw in n.lower() for kw in keywords)]
    return names


def render_file_tiles(folder, title, empty_message, keywords=None) -> None:
    """Shows each PDF in `folder` as an executive document tile inside an
    expander headed `title (N)`."""
    if not folder.strip():
        return
    names = list_pdf_names(folder.strip(), keywords)
    with st.expander(f"{title} ({len(names)})", expanded=True):
        if not names:
            st.caption(empty_message)
            return
        tiles = "".join(
            f'<div class="file-tile" title="{html.escape(name)}">'
            f'<div class="file-icon-box">📄</div>'
            f'<div class="file-name">{html.escape(Path(name).stem)}</div>'
            f"</div>"
            for name in names
        )
        st.markdown(f'<div class="file-grid">{tiles}</div>', unsafe_allow_html=True)

