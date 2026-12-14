import app_batch_screen as batch
import app_ts_proposal_match as proposals


def test_a_resume_added_or_edited_while_the_app_runs_is_read(tmp_path, write_pdf):
    write_pdf(tmp_path / "a.pdf", ["first version"])
    assert list(batch.load_pdfs_from_folder(str(tmp_path))) == ["a.pdf"]

    write_pdf(tmp_path / "a.pdf", ["second version, edited"])
    write_pdf(tmp_path / "b.pdf", ["another resume"])
    texts = batch.load_pdfs_from_folder(str(tmp_path))

    assert list(texts) == ["a.pdf", "b.pdf"]
    assert "second version" in texts["a.pdf"]


def test_a_proposal_added_while_the_app_runs_is_read(tmp_path, write_pdf):
    def load():
        return proposals.load_proposals_from_folder(str(tmp_path), ("offer",), "")

    write_pdf(tmp_path / "offer_one.pdf", ["price on request"])
    assert list(load()) == ["offer_one.pdf"]

    write_pdf(tmp_path / "offer_two.pdf", ["price on request"])

    assert list(load()) == ["offer_one.pdf", "offer_two.pdf"]
