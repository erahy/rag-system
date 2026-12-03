"""Builds minimal, valid text PDFs (Type 1 Helvetica, one text line per input line).

``tests/fixtures/sample.pdf`` is produced by ``python -m tests.pdf_builder``; a test checks
the committed file still matches this builder's output.
"""

from pathlib import Path

SAMPLE_PDF_PATH = Path(__file__).parent / "fixtures" / "sample.pdf"
SAMPLE_PDF_TITLE = "Sample PDF Fixture"
SAMPLE_PDF_PAGES = [
    "Retrieval augmented generation\nPage one explains ingestion.",
    "Page two covers chunking and offsets.",
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _content_stream(page_text: str) -> bytes:
    commands = ["BT", "/F1 12 Tf", "16 TL", "72 720 Td"]
    for line_number, line in enumerate(page_text.split("\n")):
        if line_number:
            commands.append("T*")
        commands.append(f"({_escape(line)}) Tj")
    commands.append("ET")
    return "\n".join(commands).encode("latin-1")


def build_text_pdf(pages: list[str], title: str | None = None) -> bytes:
    """Return the bytes of a PDF with one page per entry in ``pages`` (Latin-1 text only)."""
    first_page_object = 4
    page_refs = " ".join(f"{first_page_object + 2 * i} 0 R" for i in range(len(pages)))
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{page_refs}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for index, page_text in enumerate(pages):
        content_object = first_page_object + 2 * index + 1
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_object} 0 R >>"
            ).encode()
        )
        stream = _content_stream(page_text)
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    info_ref = ""
    if title is not None:
        objects.append(f"<< /Title ({_escape(title)}) >>".encode("latin-1"))
        info_ref = f" /Info {len(objects)} 0 R"

    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_offset = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode()
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R{info_ref} >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(output)


def build_sample_pdf() -> bytes:
    return build_text_pdf(SAMPLE_PDF_PAGES, title=SAMPLE_PDF_TITLE)


if __name__ == "__main__":
    SAMPLE_PDF_PATH.write_bytes(build_sample_pdf())
    print(f"wrote {SAMPLE_PDF_PATH}")
