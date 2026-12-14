# Screening Suite

Two decision-support tools behind one app:

- **Resume Screening** — ranks resumes against a matched job description
  (verdict, current-company tenure, core skills, matched requirements,
  gaps, caveats).
- **TS ↔ Proposal Matching** — ranks vendor proposals against a matched
  technical spec, relative to each other (price, delivery timeline,
  requirement coverage, key strengths, gaps, caveats). The delivery
  column shows "As per TS" when a proposal gives no timeline of its own
  and just defers to the spec's schedule, and "—" when none is stated at
  all.

Both export their results table as CSV.

## What is removed before sending

Both tools edit the text in memory; your PDFs are never changed. Job
descriptions are sent as written.

| | Resumes | Specs | Proposals |
|---|---|---|---|
| Person names | The candidate's own, taken from the top of the resume | Only on sign-off and contact lines | Whatever spaCy reads as a person, unless the spec names it |
| Email addresses and phone numbers | Removed | Removed | Removed |
| LinkedIn and GitHub links | Removed | Kept | Kept |
| Company names and money | Kept | Kept | Kept |

**Why specs are treated differently.** spaCy reads products and standards
such as Tekla, Navisworks and Eurocode as people, so removing names from
every line deleted requirements. A sign-off or contact line is one with an
honorific (`Mr.`, `Dr.`) or a label such as `Approved by:` or `Contact:`, or
the line below a label that has nothing beside it. A name written anywhere
else in a spec is sent as it is. A proposal can still lose a product that
the spec never mentions.

**Names spaCy misses are sent.** In specs and proposals it is still spaCy
that recognises the name, and it misses many Indian ones: in testing it
missed a common one after `Prepared by:`.

**How the candidate's name is found.** A line near the top counts as the
name only if it also matches the file name or an email address, so name
each file after its candidate. If no name is found, the Notes column says
so and the resume is sent with the name still in it. Resumes don't use
spaCy: in testing it removed skills such as Java and Tekla as if they were
people, and missed many Indian names.

**Not removed from resumes:** other people's names (referees, managers),
addresses, date of birth, gender, marital status, nationality and
graduation years. This is not an anonymised or bias-tested screen.

## Setup

1. Install dependencies (the pinned versions were tested on Python 3.11):
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```
2. Set your [OpenRouter](https://openrouter.ai/keys) API key, either way:
   - **Environment variable** (session-only unless set at the user/system level):
     ```powershell
     $env:OPENROUTER_API_KEY = "your-key-here"
     ```
   - **.env file** (persists across sessions, convenient for local dev):
     copy `.env.example` to `.env` and fill in your real key. `.env` is
     gitignored, so it never gets committed. A real environment variable
     always takes precedence over `.env` if both are set.

   The model defaults to `deepseek/deepseek-v4.1-flash` (`DEFAULT_MODEL` in
   `screening_utils.py`) — an open-weights, MIT-licensed model, served by
   many providers so one provider's rate limit doesn't stall a run. To try
   a different one without editing code, set `OPENROUTER_MODEL` to another
   [OpenRouter model slug](https://openrouter.ai/models) — as an env var or
   in `.env`. Stick to open-weights models (e.g. `z-ai/glm-5.3-flash`,
   `qwen/qwen3.6-35b-a3b`, `google/gemma-4-31b-it`). Note that OpenRouter forwards your prompts
   (resume / proposal text) to whichever provider serves that model, so
   check the provider's data policy if that matters for your documents.
3. Run the combined app:
   ```bash
   streamlit run app_screening_suite.py
   ```
   Or run either tool standalone:
   ```bash
   streamlit run app_batch_screen.py
   streamlit run app_ts_proposal_match.py
   ```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The model call is faked, so no API key or credit is needed. The spaCy
model from step 1 above is.

## Building a standalone .exe (Windows)

For giving this to someone without Python installed. Build it yourself
from this environment — see `ScreeningSuite.spec` for exactly what it
bundles and why (there's a fair amount of frozen-Streamlit-specific
plumbing that's easy to break by "simplifying").

1. Install build tools (in addition to `requirements.txt`):
   ```bash
   pip install pyinstaller pyinstaller-hooks-contrib
   ```
2. Build:
   ```bash
   pyinstaller --noconfirm ScreeningSuite.spec
   ```
3. Ship the whole `dist/ScreeningSuite/` folder (not just the `.exe` —
   it needs everything in `_internal` alongside it).
4. Each recipient uses their own OpenRouter key: they copy
   `.env.example` to a file named `.env` next to `ScreeningSuite.exe` and
   put their key in it, or set `OPENROUTER_API_KEY` as an environment
   variable.

   No key is bundled into the build. Don't add one: anyone with the folder
   could read it. Don't ship a folder you have run yourself without
   removing your own `.env` from it.

**Known trade-offs of the current build:**
- It's `--onedir`, not `--onefile` — a folder (~1 GB; the biggest pieces
  are spaCy, pyarrow, and the MKL math DLLs, with Streamlit's own files on
  top — dropping the Google SDK for OpenRouter only saved a few MB)
  rather than a single file, and deliberately so:
  `--onefile` re-extracts everything to a temp directory on every launch,
  which for this dependency set means a much slower startup. `--onedir`
  starts fast and is easier to debug if something goes wrong on a
  recipient's machine — prioritized over shipping a single file.
- The build environment (`myenv`) also has PyTorch/TensorFlow/Keras
  installed for unrelated projects, and spaCy's PyInstaller hook tries to
  bundle them if it sees them importable — `ScreeningSuite.spec` excludes
  those explicitly (see the `excludes` list and its comments). Building
  from a conda env that doesn't have them at all would skip the need for
  that specific workaround, though the exclude list still trims other
  genuinely-unused packages (PyQt5, matplotlib, scipy, jedi/IPython/Jupyter,
  and spaCy's own test suite) regardless of what else is installed in the
  build env — verified spaCy's full NER pipeline (load → tag → parse →
  extract entities) still works with scipy excluded, and both tools load
  cleanly end-to-end in the built exe. That took the build from ~1.3GB
  down to ~1GB; spaCy's own compiled Cython binaries
  (pipeline/tokens/matcher) and pyarrow (needed by Streamlit's dataframe
  rendering) make up most of what's left, and aren't trimmable without
  losing functionality.

Three non-obvious things `run_frozen.py` (the actual PyInstaller entry
point, distinct from the normal `streamlit run` path) has to handle,
documented there in more depth:
- Streamlit's `developmentMode` heuristic misfires under PyInstaller and
  silently drops its own frontend (blank 404 on every page) unless
  explicitly forced off via a CLI flag — env vars don't work for this
  option in the installed Streamlit version.
- Config (theme, dev mode, etc.) has to be passed as `streamlit run` CLI
  flags, not env vars or `.streamlit/config.toml` — this Streamlit version
  only honors env vars for options marked "sensitive", which excludes
  most of what we need to set.
- `config.json`/`.env` are read/written next to the `.exe` itself
  (`sys.executable`'s folder), not wherever the frozen bundle happens to
  extract code to — otherwise settings wouldn't survive between runs.

## Configuring folders

Neither tool has folder paths hardcoded in the source. Each one has a
**"Folder settings"** expander in its UI — fill in the paths there and
click **Save** to persist them to `config.json`, so they're pre-filled
the next time you open the app. The JD/Resume folders and the TS/Proposal
folders are independent of each other; TS and Proposal PDFs can share one
folder since they're told apart by filename keywords (also editable in
that same expander).

Once a JD folder is set, Resume Screening lists the JDs it finds there as
icon tiles ("Available job descriptions"), so you can see which roles are
on offer — the "Role to screen for" box matches against these filenames.
Hover a tile for the full filename.

## Files

| File | Purpose |
|---|---|
| `app_screening_suite.py` | Combined entry point — sidebar picks which tool to show. |
| `app_batch_screen.py` | Resume screening tool (also runs standalone). |
| `app_ts_proposal_match.py` | TS ↔ proposal matching tool (also runs standalone). |
| `redact.py` | Local PII redaction used by both tools; also usable as a standalone CLI — see its own docstring. |
| `tests/` | Parser, redaction, file-loading and screen tests. |
| `screening_utils.py` | Shared OpenRouter call, response-parsing helpers, and config.json load/save. |
| `config.json` | Your saved folder paths and keywords (created/updated from the UI, not meant to be hand-edited). |
| `run_frozen.py` | PyInstaller entry point — only used when building the `.exe`, not part of the normal `streamlit run` workflow. |
| `ScreeningSuite.spec` | PyInstaller build recipe — see "Building a standalone .exe" above. |

## Notes

- Decision-support only — both tools flag things for a human to verify,
  not to auto-decide anything.
- No vector database or embedding search here by design — fine for the
  handful-of-documents-per-run scale this is built for. If a folder grows
  into the hundreds, add a cheap local pre-filter before sending
  everything to the LLM.
