import pytest

import app_batch_screen as batch
from redact import redact_phones, redact_resume


def load_one(folder, filename):
    """(text that would be sent to the model, whether the name was found)"""
    return batch.load_resumes_from_folder(str(folder))[filename]


def test_a_resume_is_sent_without_name_email_phone_or_profile_link(tmp_path, write_pdf):
    write_pdf(tmp_path / "Priya_Raghunathan.pdf", [
        "PRIYA RAGHUNATHAN",
        "priya.r@example.com | Mobile: 9876543210",
        "linkedin.com/in/priya-raghunathan",
        "Structural engineer using Tekla, Navisworks and Java.",
        "Award citation: Priya led the Raghunathan method review.",
    ])

    text, name_found = load_one(tmp_path, "Priya_Raghunathan.pdf")

    assert name_found
    for private in ("priya", "raghunathan", "9876543210", "@", "linkedin"):
        assert private not in text.lower()
    for skill in ("Tekla", "Navisworks", "Java", "Structural engineer"):
        assert skill in text


@pytest.mark.parametrize("header", [
    ["Priya Raghunathan"],
    ["Priya Raghunathan | Bengaluru"],
    ["Name: Priya Raghunathan"],
    ["CURRICULUM VITAE", "Dr. Priya Raghunathan, PMP"],
    ["PRIYA", "RAGHUNATHAN"],
    ["Priya Raghunathan priya.raghunathan@example.com"],
])
def test_the_name_is_found_in_common_header_layouts(header):
    lines = header + ["Senior Engineer", "Priya Raghunathan designed a bridge."]

    text, name_found = redact_resume(lines, "Priya_Raghunathan_CV")

    assert name_found
    assert "priya" not in text.lower() and "raghunathan" not in text.lower()
    assert "Senior Engineer" in text and "designed a bridge" in text


def test_an_email_is_enough_when_the_file_name_says_nothing():
    lines = ["Priya Raghunathan", "raghunathan.p@example.com"]

    text, name_found = redact_resume(lines, "resume")

    assert name_found and "Priya" not in text


def test_a_headline_is_not_mistaken_for_the_name():
    lines = ["Steel Detailing Lead", "x@example.com", "Steel detailing in Tekla."]

    text, name_found = redact_resume(lines, "Steel_Detailing_Lead")

    assert not name_found
    assert "Steel Detailing Lead" in text and "Steel detailing in Tekla." in text


@pytest.mark.parametrize("number", [
    "+91 98765 43210", "+91-98765-43210", "+919876543210", "9876543210",
    "09876543210", "98765 43210", "(080) 2345 6789", "555-123-4567",
])
def test_phone_numbers_are_removed_whole(number):
    assert redact_phones(f"Call {number}.")[0] == "Call [PHONE REDACTED]."


@pytest.mark.parametrize("line", [
    "Total 9500000000 INR", "Total INR 9500000000", "Rs. 9500000000/-",
    "Price 8500000 INR", "GSTIN 27AAPFU0939F1ZV",
])
def test_amounts_are_not_mistaken_for_phone_numbers(line):
    assert redact_phones(line)[0] == line


def test_a_later_line_that_matches_the_file_name_is_left_alone():
    lines = ["Priya Raghunathan", "Tekla Detailer", "Ten years with Tekla."]

    text, _ = redact_resume(lines, "Priya_Tekla_Detailer")

    assert "Tekla Detailer" in text and "with Tekla" in text


def test_a_name_made_of_two_letter_parts_is_removed_as_a_whole():
    text, name_found = redact_resume(["Li Na", "Online analytics."], "Li_Na_Resume")

    assert name_found and "Li Na" not in text
    assert "Online analytics." in text
