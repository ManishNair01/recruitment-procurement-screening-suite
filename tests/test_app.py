"""Runs the real Streamlit screen, with the model call faked."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

import screening_utils

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app_batch_screen.py")
PROPOSAL_APP = str(ROOT / "app_ts_proposal_match.py")

REPLY = """\
VERDICT: Partial fit, not a strong fit.
CURRENT COMPANY: Acme: 2.0 years
COMPANY EXPERIENCE:
- Acme: 2.0 years
CORE SKILLS:
- Tekla
MATCHED REQUIREMENTS:
- Detailing
GAPS:
- Site experience
CAVEATS:
- Confirm dates
"""


def test_screening_sends_no_personal_details_and_flags_a_name_it_missed(
    tmp_path, monkeypatch, write_pdf
):
    prompts = []

    def fake_model(prompt, max_tokens=None):
        prompts.append(prompt)
        return REPLY

    monkeypatch.setattr(screening_utils, "generate_text", fake_model)
    jds, resumes = tmp_path / "jds", tmp_path / "resumes"
    jds.mkdir()
    resumes.mkdir()
    write_pdf(jds / "Structural_Engineer.pdf", ["Structural engineer, steel."])
    write_pdf(resumes / "Priya_Raghunathan.pdf",
              ["Priya Raghunathan", "9876543210", "Detailing in Tekla."])
    write_pdf(resumes / "resume.pdf", ["Quality Lead", "Audit work."])

    app = AppTest.from_file(APP, default_timeout=60).run()
    app.text_input(key="resume_jd_folder_input").input(str(jds))
    app.text_input(key="resume_resume_folder_input").input(str(resumes))
    app.text_input(key="resume_role_input").input("Structural")
    app.button(key="resume_run_button").click().run()

    assert not app.exception
    assert len(prompts) == 2
    assert not any("Priya" in p or "9876543210" in p for p in prompts)

    table = app.dataframe[0].value
    notes = dict(zip(table["Candidate"], table["Notes"]))
    assert notes["Priya_Raghunathan.pdf"] == "—"
    assert notes["resume.pdf"].startswith("Name not found")
    assert set(table["Verdict"]) == {"Partial fit"}


def test_comparison_sends_the_products_but_not_the_vendors_contact(
    tmp_path, monkeypatch, write_pdf
):
    prompts = []

    def fake_model(prompt, max_tokens=None):
        prompts.append(prompt)
        return "PRICE: 100 INR\nGAPS:\n- None"

    monkeypatch.setattr(screening_utils, "generate_text", fake_model)
    write_pdf(tmp_path / "steel_spec.pdf",
              ["Models shall be prepared in Tekla Structures and coordinated in Navisworks."])
    write_pdf(tmp_path / "offer_one.pdf",
              ["We model in Tekla Structures and coordinate in Navisworks.",
               "Contact: John Smith, Project Manager"])

    app = AppTest.from_file(PROPOSAL_APP, default_timeout=60).run()
    app.text_input(key="ts_folder_input").input(str(tmp_path))
    app.text_input(key="ts_proposal_folder_input").input(str(tmp_path))
    app.text_input(key="ts_spec_input").input("steel")
    app.button(key="ts_run_button").click().run()

    assert not app.exception
    [prompt] = prompts
    assert prompt.count("Tekla Structures") == 2 and prompt.count("Navisworks") == 2
    assert "John Smith" not in prompt
