# -*- mode: python ; coding: utf-8 -*-
#
# Build with:  pyinstaller ScreeningSuite.spec
#
# This is a real, from-scratch spec rather than CLI flags because the
# myenv conda environment also has torch/tensorflow/keras installed for
# unrelated projects, and spaCy's PyInstaller hook tries to pull all of
# them in when it sees them importable — hence the excludes below and
# the raised recursion limit (PyInstaller's own recommended workaround
# for the RecursionError that caused).
#
# Size trimming notes (things that look excludable but AREN'T):
#   - spacy.cli can't be excluded wholesale: spacy/__init__.py does
#     `from .cli.info import info` unconditionally, and spacy/cli/__init__.py
#     itself unconditionally imports most of its subcommands at package-init
#     time — there's no clean submodule boundary to cut there.
#   - googleapiclient can't be excluded: google.generativeai's client.py does
#     `import googleapiclient.http` / `.discovery` at module level. Its bulk
#     (~100MB) is a bundled discovery_cache of static JSON for every Google
#     API, though — dead weight since our code path is build_from_document()
#     (an explicit document), never build(serviceName) (which is what
#     actually consults that cache). That gets stripped from a.datas below
#     instead of via `excludes`, since it's data, not a module.

import sys
sys.setrecursionlimit(sys.getrecursionlimit() * 5)

from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = ["streamlit.web.cli"]

for pkg in (
    "streamlit", "spacy", "en_core_web_sm", "google.generativeai",
    "PyPDF2", "docx", "dotenv",
):
    pkg_datas, pkg_binaries, pkg_hiddenimports = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hiddenimports

# Our own app modules — Streamlit's `run` command reads these as plain
# source files off disk, so they need to ship as data, not as compiled
# imports (though Python's import system also picks them up normally
# once they're sitting next to the entry script at runtime).
datas += [
    ("app_screening_suite.py", "."),
    ("app_batch_screen.py", "."),
    ("app_ts_proposal_match.py", "."),
    ("screening_utils.py", "."),
    ("redact.py", "."),
]

a = Analysis(
    ["run_frozen.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch", "torchvision", "torchaudio", "torchtext",
        "tensorflow", "tensorboard", "keras",
        # None of these are imported anywhere in our own code or in
        # spaCy/streamlit/pandas's actual runtime paths — spaCy's
        # PyInstaller hook just collects everything it sees as
        # optionally importable in this environment.
        "PyQt5", "PyQt6", "PySide2", "PySide6",
        "matplotlib",
        "h5py",
        "psycopg2",
        "sqlalchemy",
        "tkinter", "_tkinter",
        "jedi", "IPython", "ipykernel",
        "notebook", "jupyter", "jupyter_client", "jupyter_core",
        # spaCy's own test suite — never imported by spaCy itself, only
        # swept in by collect_all()'s blanket submodule collection.
        "spacy.tests",
        # Trial exclude: en_core_web_sm's pipeline (tok2vec/tagger/parser/
        # ner/attribute_ruler/lemmatizer) runs on thinc's numpy_ops by
        # default and shouldn't need scipy. If the app fails to load with
        # a scipy-related traceback after this, remove this one line and
        # rebuild — everything else here is safe regardless.
        "scipy",
    ],
    noarchive=False,
    optimize=0,
)

# googleapiclient.discovery_cache is a bundled JSON cache for every
# Google API's discovery document, used only by discovery.build(name) —
# our code (via google.generativeai) uses build_from_document() instead,
# which never touches it. ~100MB of dead weight otherwise.
a.datas = [d for d in a.datas if "discovery_cache" not in d[0]]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ScreeningSuite",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="ScreeningSuite",
)
