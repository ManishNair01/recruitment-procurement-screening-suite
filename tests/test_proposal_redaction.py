"""Specs and proposals, using the real spaCy model, which reads "Tekla
Structures", "Navisworks" and "Eurocode" as people."""
import pytest

import app_ts_proposal_match as app
from redact import redact_proposal, redact_spec

PRODUCTS = ("Tekla Structures", "Navisworks", "Eurocode")
REQUIREMENTS = [
    "Models shall be prepared in Tekla Structures and coordinated in Navisworks.",
    "All steel connections shall be designed to Eurocode.",
]
OFFER_LINE = "We model in Tekla Structures, coordinate in Navisworks and design to Eurocode."


def redacted_proposal(lines, spec_lines):
    return "\n".join(redact_proposal(lines, app.get_nlp(), "\n".join(spec_lines)))


def test_a_spec_keeps_its_requirements_and_loses_its_sign_off_details():
    sign_off = "Approved by: John Smith, john@example.com, 9876543210"

    text = "\n".join(redact_spec(REQUIREMENTS + [sign_off], app.get_nlp()))

    for product in PRODUCTS:
        assert product in text
    for private in ("John Smith", "@", "9876543210"):
        assert private not in text


def test_a_proposal_keeps_what_the_spec_names_and_loses_the_vendors_people():
    text = redacted_proposal(
        [OFFER_LINE, "Contact: John Smith, Project Manager"], REQUIREMENTS
    )

    for product in PRODUCTS:
        assert product in text
    assert "John Smith" not in text


def test_a_name_on_the_specs_sign_off_line_is_not_treated_as_a_term():
    spec = REQUIREMENTS + ["Prepared by: John Smith"]

    text = redacted_proposal(["Contact: John Smith, Project Manager"], spec)

    assert "John Smith" not in text


@pytest.mark.parametrize("sign_off", [
    ["Approved by:", "John Smith"],
    ["Prepared by", "John Smith, Chief Engineer"],
    ["Approved by John Smith"],
])
def test_a_name_is_removed_however_the_sign_off_is_laid_out(sign_off):
    text = "\n".join(redact_spec(sign_off, app.get_nlp()))

    assert "John Smith" not in text


@pytest.mark.parametrize("lines", [
    ["Models approved by the Engineer shall be issued from Navisworks."],
    ["Drawings must be checked and approved by",
     "the Engineer before the Navisworks model is issued."],
    ["Approved by: the Engineer", "Models shall be coordinated in Navisworks."],
])
def test_a_requirement_about_approval_is_not_taken_for_a_sign_off(lines):
    assert redact_spec(lines, app.get_nlp()) == lines


def test_a_contacts_name_is_removed_even_if_the_spec_uses_those_words():
    spec = ["Each steel member shall carry a piece mark."]

    text = redacted_proposal(["Contact: Mark Steel, Project Manager"], spec)

    assert "Mark Steel" not in text
