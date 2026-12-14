import os
import sys
from pathlib import Path

import pytest

# The apps are plain scripts in the repo root, not an installed package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Both apps check for a key as soon as they are imported. Overwriting any real
# one means a test that forgets to fake the API call can't spend your credit.
os.environ["OPENROUTER_API_KEY"] = "test-key-not-real"


def _write_pdf(path: Path, lines) -> None:
    """A one-page PDF holding `lines` as real, extractable text."""
    escaped = [
        line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        for line in lines
    ]
    text = " ".join(f"({line}) Tj T*" for line in escaped)
    stream = f"BT /F1 11 Tf 14 TL 50 780 Td {text} ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        "/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
        "/Encoding /WinAnsiEncoding >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("cp1252")
    xref_at = len(out)
    xref = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += (
        f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{xref}"
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    path.write_bytes(out)


@pytest.fixture
def write_pdf():
    return _write_pdf
