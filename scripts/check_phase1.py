"""Verify the live Phase 1 HTTP endpoints against visually checked PDF pages."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "[HIT教材]概率论与数理统计第三版.pdf"

# Read from the printed directory and independently checked in the scan.
DIRECTORY_SAMPLES = {
    "0.2": (3, 15),
    "2.1": (28, 40),
    "2.4": (35, 47),
    "3.2": (51, 63),
    "6.3.2": (159, 171),
    "6.4": (163, 175),
    "7.2.1": (186, 198),
    "appendix-2": (266, 278),
}


def entries(nodes):
    for node in nodes:
        yield node
        yield from entries(node.get("children", []))


def check(base_url):
    with urlopen(f"{base_url}/api/health", timeout=15) as response:
        assert json.load(response)["status"] == "ok"
    with urlopen(f"{base_url}/api/textbook/toc", timeout=15) as response:
        toc = json.load(response)
    all_entries = list(entries(toc["chapters"] + toc["back_matter"]))
    by_id = {entry["id"]: entry for entry in all_entries}
    assert len(by_id) == len(all_entries), "Directory IDs must be unique."
    assert [chapter["id"] for chapter in toc["chapters"]] == [
        f"chapter-{n}" for n in range(10)
    ]
    assert toc["toc_pdf_pages"] == [9, 10, 11]
    assert toc["page_count"] == 306
    for entry_id, (printed_page, pdf_page) in DIRECTORY_SAMPLES.items():
        entry = by_id[entry_id]
        assert entry["verified"], entry_id
        assert (entry["printed_page"], entry["pdf_page"]) == (printed_page, pdf_page)

    pages = {1, 46, 306} | {pdf for _, pdf in DIRECTORY_SAMPLES.values()}
    with pymupdf.open(BOOK) as book:
        assert toc["page_count"] == len(book)
        for page in sorted(pages):
            with urlopen(f"{base_url}/api/textbook/pages/{page}", timeout=20) as response:
                assert response.headers.get_content_type() == "image/png", page
                served = response.read()
            original = book[page - 1].get_pixmap(dpi=144, alpha=False)
            assert served == original.tobytes("png"), f"Wrong page image for PDF page {page}"

    for invalid_page in (0, 307):
        try:
            urlopen(f"{base_url}/api/textbook/pages/{invalid_page}", timeout=15).close()
        except HTTPError as error:
            assert error.code == 404, error.code
        else:
            raise AssertionError(f"Invalid PDF page accepted: {invalid_page}")

    print(f"PASS: {len(DIRECTORY_SAMPLES)} directory links, {len(pages)} PNGs, 2 range checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    check(parser.parse_args().base_url.rstrip("/"))
