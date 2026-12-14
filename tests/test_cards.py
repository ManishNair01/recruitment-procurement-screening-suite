import screening_utils


def test_every_summary_card_is_sent_as_html_rather_than_code(monkeypatch):
    sent = []
    monkeypatch.setattr(
        screening_utils.st, "markdown", lambda body, **kwargs: sent.append(body)
    )

    screening_utils.render_kpi_row([
        {"label": "Evaluated", "value": "2"},
        {"label": "Strong Fits", "value": "1", "subtext": "top tier"},
    ])

    # Markdown ends an HTML block at a blank line, then shows the indented
    # lines after it as code.
    assert all(line.strip() for line in sent[0].splitlines())
    assert "Strong Fits" in sent[0]
