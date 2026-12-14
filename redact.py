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
    # +91 98765 43210. Has to run before the general "+" pattern, which stops
    # one digit short on this grouping.
    r'\+\d{1,3}[\s.\-]?\d{5}[\s.\-]?\d{5}\b',
    r'\+\d{1,3}[\s.\-]?\(?\d{1,4}\)?(?:[\s.\-]?\d{2,4}){2,4}',
    r'\(\d{2,4}\)[\s.\-]?\d{3,4}[\s.\-]?\d{3,4}',
    r'\b\d{3}[\s.\-]\d{3}[\s.\-]\d{4}\b',
    r'\b\d{5}[\s.\-]\d{5}\b',
    # 9876543210 with no separators, unless a currency marks it as an amount.
    r'(?<![\w₹$€£])(?<!\d[.,])(?<!INR )(?<!Rs )(?<!Rs\. )(?:0|91)?[6-9]\d{9}'
    r'(?!\w|[.,]\d)(?!\s*(?:INR|USD|EUR|GBP|rupees|/-))',
]

PROFILE_LINK_PATTERN = r'(?:https?://)?(?:www\.)?(?:linkedin\.com/in|github\.com)/[^\s|,;)]+'

_SIGN_OFF = r"(?:prepared|reviewed|checked|approved|issued|signed)\s+by"
_CONTACT = r"(?:name|contact(?:\s+person)?|attn|attention)"

# A line about people: it has an honorific, or a sign-off or contact label.
# Inside a sentence the label needs its colon, or "approved by the Engineer"
# would count.
ABOUT_PEOPLE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Er|Shri|Smt)\.?\s+[A-Z]"
    rf"|(?i:\b(?:{_SIGN_OFF}|{_CONTACT})\s*:)"
    rf"|^\s*(?i:{_SIGN_OFF})\s+[A-Z]"
)
# A label with no name after it: the name is on the next line. Several labels
# on one line are a table heading.
BARE_LABEL = re.compile(
    rf"(?i:^\s*(?:{_SIGN_OFF}\s*:?\s*)+$|\b(?:{_SIGN_OFF}|{_CONTACT})\s*:\s*$)"
)

DEFAULT_ENTITY_LABELS = ("ORG", "PERSON")

# Used to find the candidate's name on a resume. A line holding one of
# NOT_NAME_WORDS is a heading or a job title, not a name. NAME_EXTRAS are the
# honorifics and qualifications written around a name, which are skipped.
NOT_NAME_WORDS = set("""
    about analyst architect associate business career civil consultant contact
    coordinator curriculum cv data design designer details developer director
    education electrical engineer engineering executive experience history
    intern lead manager mechanical objective officer personal product profile
    professional project projects resume résumé scientist senior site skills
    software specialist structural student summary supervisor technician
    trainee vitae work
""".split())
NAME_EXTRAS = set("""
    mr mrs ms miss dr er prof pe pmp mba phd cfa cpa csm ceng meng beng btech
    mtech msc bsc
""".split())
NAME_PARTICLES = set("al bin binti da de del den der di du la le van von".split())
_NAME_WORD = re.compile(r"[^\W\d_]+(?:['’.\-][^\W\d_]+)*\.?")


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


def redact_entities(text: str, nlp, labels, allowlist, keep_words=frozenset()) -> tuple[str, int]:
    if not text.strip():
        return text, 0
    doc = nlp(text)
    count = 0
    redacted = text
    for ent in sorted(doc.ents, key=lambda e: e.start_char, reverse=True):
        if ent.label_ not in labels or ent.text.strip().lower() in allowlist:
            continue
        words = re.findall(r"\w+", ent.text.lower())
        if words and all(word in keep_words for word in words):
            continue
        redacted = redacted[: ent.start_char] + f"[{ent.label_} REDACTED]" + redacted[ent.end_char :]
        count += 1
    return redacted, count


def redact_lines(lines, nlp, labels, allowlist, do_money, do_emails, do_phones,
                 keep_words=frozenset()):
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
            line, n = redact_entities(line, nlp, labels, allowlist, keep_words)
            audit["entities"] += n
        redacted_lines.append(line)
    return redacted_lines, audit


def _people_lines(lines: list[str]) -> list[bool]:
    """For each line, whether it is about people rather than requirements."""
    return [
        bool(ABOUT_PEOPLE.search(line) or (i and BARE_LABEL.search(lines[i - 1])))
        for i, line in enumerate(lines)
    ]


def _redact_private(line: str, nlp, names: bool, keep_words=frozenset()) -> str:
    """`line` without email addresses, phone numbers and, if `names`, people."""
    (redacted,), _ = redact_lines(
        [line], nlp, labels={"PERSON"} if names else set(), allowlist=set(),
        do_money=False, do_emails=True, do_phones=True, keep_words=keep_words,
    )
    return redacted


def redact_spec(lines: list[str], nlp) -> list[str]:
    """A specification with email addresses and phone numbers removed, and
    person names removed from the lines that are about people. On the other
    lines spaCy's "people" are mostly products and standards ("Tekla",
    "Eurocode"), so deleting one would delete a requirement."""
    return [
        _redact_private(line, nlp, names=about_people)
        for line, about_people in zip(lines, _people_lines(lines))
    ]


def redact_proposal(lines: list[str], nlp, spec_text: str) -> list[str]:
    """A proposal with person names, email addresses and phone numbers
    removed. A "person" made only of words from the spec's requirement lines
    is something the spec asks for, so it is kept, except on a line about
    people."""
    spec_lines = spec_text.splitlines()
    spec_words = frozenset(
        word
        for line, about_people in zip(spec_lines, _people_lines(spec_lines))
        if not about_people
        for word in re.findall(r"\w+", line.lower())
    )
    return [
        _redact_private(
            line, nlp, names=True,
            keep_words=frozenset() if about_people else spec_words,
        )
        for line, about_people in zip(lines, _people_lines(lines))
    ]


def _name_words(line: str) -> list[str]:
    """The words of `line` if it could be a person's name, else []."""
    line = re.sub(r"^\s*name\s*:", "", line, flags=re.IGNORECASE).strip()
    # Keep what comes before the first separator: "Name | City", "Name, PMP".
    first_part = re.split(r"[|,;•·:\[(]|\s[-–—]\s|\s{3,}", line)[0]
    words = [w for w in first_part.split() if w.strip(".").lower() not in NAME_EXTRAS]
    if not 1 <= len(words) <= 5:
        return []
    for word in words:
        # Names are capitalised; this is what tells one from a short sentence.
        capitalised = word[0].isupper() or word in NAME_PARTICLES
        if not capitalised or not _NAME_WORD.fullmatch(word):
            return []
        if word.strip(".").lower() in NOT_NAME_WORDS:
            return []
    return words


def find_candidate_name(lines: list[str], clues: str) -> list[str]:
    """The words of the candidate's name, or [] if it can't be told. It is the
    first line near the top that looks like a name AND shares a word with
    `clues` (the file name and email addresses). The second test stops an
    unusual headline from being removed all through the resume."""
    clues = clues.lower()
    letters_only = re.sub(r"[\W\d_]", "", clues)
    top = [line for line in lines if line.strip()][:5]
    for index, line in enumerate(top):
        words = _name_words(line)
        parts = [w.strip(".").lower() for w in words]
        # The joined form catches names like "Li Na", whose parts are too short
        # to mean anything on their own.
        joined = "".join(parts)
        matches = any(len(part) >= 3 and part in clues for part in parts)
        if not matches and not (len(joined) >= 4 and joined in letters_only):
            continue
        # First name and surname are sometimes on separate lines.
        following = _name_words(top[index + 1]) if index + 1 < len(top) else []
        if len(words) == 1 and len(following) == 1:
            words += following
        return words
    return []


def redact_name(text: str, words: list[str]) -> str:
    """Removes the full name, and each part of three letters or more, as
    written, in Title Case or in CAPITALS. Shorter parts are left alone when
    they appear by themselves: "K" or "Al" would also match ordinary text."""
    if not words:
        return text
    parts = [w.rstrip(".") for w in words if w.lower() not in NAME_PARTICLES]
    targets = [" ".join(words)] + [part for part in parts if len(part) >= 3]
    variants = {v for t in targets for v in (t, t.title(), t.upper())}
    # Longest first, so a full name is replaced in one piece.
    pattern = "|".join(
        r"\s+".join(map(re.escape, v.split()))
        for v in sorted(variants, key=len, reverse=True)
    )
    return re.sub(rf"(?<!\w)(?:{pattern})(?!\w)", "[NAME REDACTED]", text)


def redact_resume(lines: list[str], filename: str) -> tuple[str, bool]:
    """What resume screening sends to the model: the text without the
    candidate's name, email addresses, phone numbers or profile links.
    Returns (text, name_found).

    Deliberately no spaCy here, unlike proposals. On resumes it removed
    skills ("Java", "Tekla") as if they were people, and it missed many
    Indian names while catching "John Smith"."""
    emails = re.findall(EMAIL_PATTERN, "\n".join(lines))
    clues = " ".join([filename] + [email.split("@")[0] for email in emails])

    lines, _ = redact_lines(
        lines, None, labels=set(), allowlist=set(),
        do_money=False, do_emails=True, do_phones=True,
    )
    lines = [
        re.sub(PROFILE_LINK_PATTERN, "[LINK REDACTED]", line, flags=re.IGNORECASE)
        for line in lines
    ]
    name = find_candidate_name(lines, clues)
    return redact_name("\n".join(lines), name), bool(name)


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
