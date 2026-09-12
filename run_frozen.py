"""
PyInstaller entry point for the Screening Suite.

This is only used when building the packaged .exe — it isn't part of
the normal `streamlit run app_screening_suite.py` workflow at all.
Streamlit's own CLI is what actually serves the app; this just invokes
that CLI programmatically against the bundled app_screening_suite.py,
passing config as CLI flags rather than relying on .streamlit/config.toml
(found relative to a working directory that shifts depending on how the
frozen exe was launched) or STREAMLIT_* env vars (this Streamlit version
only honors env vars for options explicitly marked "sensitive" — plain
options like global.developmentMode silently ignore them).
"""

import sys
from pathlib import Path

# When frozen by PyInstaller (--onefile), data files added via
# --add-data are extracted to sys._MEIPASS, a temp dir recreated on
# every launch. In --onedir mode they sit next to the .exe instead.
# Either way, this is where app_screening_suite.py (and its sibling
# modules, added the same way) end up at runtime.
if getattr(sys, "frozen", False):
    BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
else:
    BASE_DIR = Path(__file__).resolve().parent

APP_ENTRY = BASE_DIR / "app_screening_suite.py"

# Belt-and-suspenders: Streamlit's script runner adds the target script's
# own directory to sys.path, but do it ourselves too so
# `import app_batch_screen` etc. can't fail on a path-resolution quirk.
sys.path.insert(0, str(BASE_DIR))

if __name__ == "__main__":
    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit", "run", str(APP_ENTRY),
        # Streamlit decides "developmentMode" by checking whether
        # "site-packages" appears in its own __file__ path — a heuristic
        # for "installed normally vs. running from a source checkout".
        # Under PyInstaller, streamlit's code lives under
        # _internal/streamlit/, which never contains "site-packages", so
        # it misdetects dev mode and — critically — skips mounting its
        # own static frontend (HTML/JS/CSS) entirely in that mode, which
        # serves a bare 404 for every page. Force it off explicitly.
        "--global.developmentMode=false",
        # Same palette as .streamlit/config.toml, passed as flags since
        # this is what's actually reliable for a frozen build (see
        # module docstring).
        "--theme.base=light",
        "--theme.primaryColor=#6C5CE7",
        "--theme.backgroundColor=#FFFFFF",
        "--theme.secondaryBackgroundColor=#F4F5F9",
        "--theme.textColor=#1E1E2E",
        "--theme.font=sans serif",
        "--browser.gatherUsageStats=false",
        "--server.headless=false",
    ]
    sys.exit(stcli.main())
