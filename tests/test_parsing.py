import pytest

import app_batch_screen as batch
import app_ts_proposal_match as proposals


def test_a_verdict_is_read_from_how_the_line_opens():
    reply = "VERDICT: Partial fit, not a strong fit.\nGAPS:\n- No PE licence"
    assert batch.extract_verdict(reply) == "Partial fit"
    reply = "VERDICT: Not a fit. Would be a strong fit for a QA role."
    assert batch.extract_verdict(reply) == "Not a fit"


def test_an_unclear_verdict_is_unknown_rather_than_guessed():
    assert batch.extract_verdict("VERDICT: Not a strong fit overall.") == "Unknown"


MARKDOWN_REPLY = """\
**VERDICT:** **Partial fit** - no licence.

**CURRENT COMPANY:** **Acme Corp**: 2.0 years

## GAPS
* No PE licence

**CAVEATS**:
- Confirm dates
"""


def test_a_reply_in_markdown_is_split_into_the_same_sections():
    assert batch.extract_verdict(MARKDOWN_REPLY) == "Partial fit"
    assert batch.extract_current_company(MARKDOWN_REPLY) == ("Acme Corp", 2.0)
    _, gaps, caveats = batch.extract_matched_gaps_caveats(MARKDOWN_REPLY)
    assert gaps == ["No PE licence"]
    assert caveats == ["Confirm dates"]


def test_commas_do_not_cut_a_price_or_timeline_short():
    assert proposals.extract_price("PRICE: 8,500,000 INR") == (8500000.0, "INR")
    # Indian grouping
    assert proposals.extract_price("PRICE: 85,00,000 INR") == (8500000.0, "INR")
    assert proposals.extract_timeline("DELIVERY TIMELINE: 1,095 days") == (156.4, False)


@pytest.mark.parametrize("nothing", [
    "None", "- None.", "N/A", "Nil",
    "- None identified - all requirements are met.",
    "No significant gaps identified.",
])
def test_a_section_that_says_there_is_nothing_is_empty(nothing):
    reply = f"MATCHED REQUIREMENTS:\n- Detailing\nGAPS:\n{nothing}\nCAVEATS:\nNone"

    assert proposals.extract_requirements(reply) == (["Detailing"], [], 100.0)
    assert proposals.extract_caveats(reply) == []


@pytest.mark.parametrize("gap", [
    "No PE licence",
    "None of the drawings are included",
    "None, except the erection plan is missing",
])
def test_a_real_gap_that_opens_like_none_is_kept(gap):
    assert proposals.extract_requirements(f"GAPS:\n- {gap}")[1] == [gap]
