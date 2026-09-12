#!/usr/bin/env python3
"""
redact_document.py — local, offline redaction tool
------------------------------------------------------------------
Reads a .pdf, .docx, or .txt file, redacts:
  - company / organization names
  - person names
  - email addresses
  - phone numbers
  - monetary figures
and writes the result as a .docx file.

Everything runs on your machine. No network calls, no API keys. The
NER model (spaCy) is loaded from a local install; nothing in the
document is sent anywhere.

Install (once):
    pip install python-docx PyPDF2 spacy
    python -m spacy download en_core_web_sm

Usage:
    python redact_document.py input.pdf
    python redact_document.py input.docx -o redacted.docx
    python redact_document.py input.txt --labels ORG,PERSON,GPE
    python redact_document.py input.pdf --no-people      # keep person names, redact orgs/emails/phones/money only
    python redact_document.py input.pdf --no-money        # skip money redaction
    python redact_document.py input.pdf --no-emails       # skip email redaction
    python redact_document.py input.pdf --no-phones       # skip phone number redaction

------------------------------------------------------------------
What this does and does not guarantee
------------------------------------------------------------------
- Money, email, and phone number redaction are regex-based. They catch
  common formats but commercial documents vary a lot (pricing tables
  with a currency symbol only in a header row, obfuscated emails like
  "name (at) company (dot) com", phone numbers written with unusual
  separators or extensions, etc). Spot-check the output against the
  source.
- Company/person redaction uses a local NER model (spaCy's small
  English model by default). Small NER models miss some names and can
  over-flag others (e.g. product names, standards bodies). Use
  --allowlist to protect specific terms from ever being redacted.
- This is a risk-reduction tool, not a guarantee of complete removal.
  If the document is going somewhere sensitive (e.g. a public filing,
  an external submission), have a human review the redacted output
  before it leaves your hands.
"""

import argparse
import re
import sys
from pathlib import Path

import docx as docx_writer_lib
import PyPDF2
import spacy


MONEY_PATTERNS = [
    r'(?:₹|Rs\.?|INR|USD|US\$|\$|€|EUR|£|GBP)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:crore|lakh|lac|million|mn|billion|bn|k|K|M|B))?\b',
    r'\b\d[\d,]*(?:\.\d+)?(?:\s?(?:crore|lakh|lac|million|mn|billion|bn))\b',
    r'\b\d[\d,]{3,}(?:\.\d+)?\s?(?:USD|INR|EUR|GBP|dollars|rupees)\b',
]

EMAIL_PATTERN = r'[A-Za-z0-9._%+\-]+@\s*[A-Za-z0-9]+(?:\s*[.\-]\s*[A-Za-z0-9]+)+'

PHONE_PATTERNS = [
    r'\+\d{1,3}[\s.\-]?\(?\d{1,4}\)?(?:[\s.\-]?\d{2,4}){2,4}',
    r'\(\d{2,4}\)[\s.\-]?\d{3,4}[\s.\-]?\d{3,4}',
    r'\b\d{3}[\s.\-]\d{3}[\s.\-]\d{4}\b',
    r'\b\d{5}[\s.\-]\d{5}\b',
]

DEFAULT_ENTITY_LABELS = ("ORG", "PERSON")


def read_txt(path: Path) -> list[str]:
    return path.read_text(errors="ignore").splitlines()


def read_pdf(path: Path) -> list[str]:
    lines = []
    reader = PyPDF2.PdfReader(str(path))
    for page in reader.pages:
        text = page.extract_text() or ""
        lines.extend(text.splitlines())
    return lines


def read_docx(path: Path) -> list[str]:
    doc = docx_writer_lib.Document(str(path))
    return [p.text for p in doc.paragraphs]


READERS = {".txt": read_txt, ".pdf": read_pdf, ".docx": read_docx}


def redact_money(text: str) -> tuple[str, int]:
    count = 0
    for pattern in MONEY_PATTERNS:
        text, n = re.subn(pattern, "[AMOUNT REDACTED]", text, flags=re.IGNORECASE)
        count += n
    return text, count


def redact_emails(text: str) -> tuple[str, int]:
    return re.subn(EMAIL_PATTERN, "[EMAIL REDACTED]", text)


def redact_phones(text: str) -> tuple[str, int]:
    count = 0
    for pattern in PHONE_PATTERNS:
        text, n = re.subn(pattern, "[PHONE REDACTED]", text)
        count += n
    return text, count


def redact_entities(text: str, nlp, labels, allowlist) -> tuple[str, int]:
    if not text.strip():
        return text, 0
    doc = nlp(text)
    count = 0
    redacted = text
    for ent in sorted(doc.ents, key=lambda e: e.start_char, reverse=True):
        if ent.label_ in labels and ent.text.strip().lower() not in allowlist:
            redacted = redacted[: ent.start_char] + f"[{ent.label_} REDACTED]" + redacted[ent.end_char :]
            count += 1
    return redacted, count


def redact_lines(lines, nlp, labels, allowlist, do_money, do_emails, do_phones):
    audit = {"amounts": 0, "emails": 0, "phones": 0, "entities": 0}
    redacted_lines = []
    for line in lines:
        if do_money:
            line, n = redact_money(line)
            audit["amounts"] += n
        if do_emails:
            line, n = redact_emails(line)
            audit["emails"] += n
        if do_phones:
            line, n = redact_phones(line)
            audit["phones"] += n
        if labels:
            line, n = redact_entities(line, nlp, labels, allowlist)
            audit["entities"] += n
        redacted_lines.append(line)
    return redacted_lines, audit


def write_docx(lines: list[str], audit: dict, source_name: str, out_path: Path):
    doc = docx_writer_lib.Document()
    doc.add_heading("Redacted Document", level=1)

    meta = doc.add_paragraph()
    meta.add_run(f"Source file: {source_name}").italic = True

    summary = doc.add_paragraph()
    summary.add_run(
        f"Redactions applied — amounts: {audit['amounts']}, "
        f"emails: {audit['emails']}, phone numbers: {audit['phones']}, "
        f"names/organizations: {audit['entities']}"
    ).italic = True

    doc.add_paragraph(
        "This is an automated, local redaction pass. Review before sharing "
        "if the document is going somewhere sensitive."
    ).italic = True

    doc.add_paragraph("")  # spacer

    for line in lines:
        if line.strip():
            doc.add_paragraph(line)
        else:
            doc.add_paragraph("")

    doc.save(str(out_path))


def main():
    parser = argparse.ArgumentParser(description="Locally redact a document and save the result as .docx")
    parser.add_argument("input", type=Path, help="Path to input file (.pdf, .docx, or .txt)")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Path to output .docx (default: <input>_redacted.docx)")
    parser.add_argument("--labels", type=str, default=",".join(DEFAULT_ENTITY_LABELS),
                         help="Comma-separated spaCy entity labels to redact (default: ORG,PERSON). Use GPE for locations, empty string to skip name redaction entirely.")
    parser.add_argument("--no-people", action="store_true", help="Shorthand: redact ORG only, keep person names")
    parser.add_argument("--no-money", action="store_true", help="Skip monetary figure redaction")
    parser.add_argument("--no-emails", action="store_true", help="Skip email redaction")
    parser.add_argument("--no-phones", action="store_true", help="Skip phone number redaction")
    parser.add_argument("--allowlist", type=str, default="", help="Comma-separated terms to never redact (e.g. 'IEC,ISO,YourCompany')")
    parser.add_argument("--model", type=str, default="en_core_web_sm", help="spaCy model to use (default: en_core_web_sm)")
    args = parser.parse_args()

    if not args.input.exists():
        sys.exit(f"Input file not found: {args.input}")

    ext = args.input.suffix.lower()
    reader = READERS.get(ext)
    if reader is None:
        sys.exit(f"Unsupported file type '{ext}'. Supported: {', '.join(READERS)}")

    labels = set()
    if args.labels.strip():
        labels = {label.strip().upper() for label in args.labels.split(",") if label.strip()}
    if args.no_people:
        labels.discard("PERSON")

    allowlist = {term.strip().lower() for term in args.allowlist.split(",") if term.strip()}

    print(f"Loading local NER model ({args.model})...")
    try:
        nlp = spacy.load(args.model)
    except OSError:
        sys.exit(
            f"spaCy model '{args.model}' is not installed. Run:\n"
            f"    python -m spacy download {args.model}"
        )

    print(f"Reading {args.input}...")
    lines = reader(args.input)

    print("Redacting locally (no data leaves this machine)...")
    redacted_lines, audit = redact_lines(
        lines, nlp, labels, allowlist,
        do_money=not args.no_money,
        do_emails=not args.no_emails,
        do_phones=not args.no_phones,
    )

    out_path = args.output or args.input.with_name(args.input.stem + "_redacted.docx")
    write_docx(redacted_lines, audit, args.input.name, out_path)

    print(f"Done. Redactions — amounts: {audit['amounts']}, emails: {audit['emails']}, "
          f"phones: {audit['phones']}, names/orgs: {audit['entities']}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
