"""Extraction turns a PDF into blocks of text and tables, each with its page number."""

from pathlib import Path

import pytest

from conftest import MakePdf, PageSpec
from orbitdocs.ingest.extract import ExtractionError, _make_line, extract_document
from orbitdocs.types import DocumentSpec


def spec_for(skip: frozenset[int] = frozenset()) -> DocumentSpec:
    return DocumentSpec(id="t", title="Test", short_title="Test", file="t.pdf", skip_pages=skip)


def body_page(n: int, **extra: object) -> PageSpec:
    return PageSpec(
        header="ACME SPEC",
        footer=f"Page {n}",
        paragraphs=[f"Body text of page {n} describing the satellite bus in some detail."],
        **extra,  # type: ignore[arg-type]
    )


def test_skip_pages_not_read(tmp_path: Path, make_pdf: MakePdf) -> None:
    pdf = make_pdf(tmp_path / "t.pdf", [body_page(n) for n in range(1, 5)])
    result = extract_document(pdf, spec_for(frozenset({1, 4})))
    assert result.pages_read == 2
    assert result.pages_skipped == 2
    assert {block.page for block in result.blocks} == {2, 3}


def test_running_header_and_footer_removed(tmp_path: Path, make_pdf: MakePdf) -> None:
    pdf = make_pdf(tmp_path / "t.pdf", [body_page(n) for n in range(1, 5)])
    result = extract_document(pdf, spec_for(frozenset({1, 4})))
    text = " ".join(block.text for block in result.blocks)
    assert "ACME SPEC" not in text
    assert "Page 2" not in text
    assert "Page 3" not in text
    assert "Body text of page 2" in text  # the body itself is kept


def test_page_numbers_are_the_pdf_page_numbers(tmp_path: Path, make_pdf: MakePdf) -> None:
    pdf = make_pdf(tmp_path / "t.pdf", [body_page(n) for n in range(1, 5)])
    result = extract_document(pdf, spec_for())
    by_page = {block.page: block.text for block in result.blocks}
    assert "page 3" in by_page[3]
    assert "page 1" in by_page[1]


def test_heading_has_larger_size(tmp_path: Path, make_pdf: MakePdf) -> None:
    pages = [body_page(n, heading="Mass limits") for n in range(1, 5)]
    result = extract_document(make_pdf(tmp_path / "t.pdf", pages), spec_for())
    heading = next(b for b in result.blocks if b.text == "Mass limits")
    body = next(b for b in result.blocks if b.text.startswith("Body text"))
    assert heading.size >= 1.2 * body.size
    assert heading.bold
    assert not body.bold


def test_heading_directly_above_body_text_is_still_its_own_block(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    """Even when the PDF groups a heading and its paragraph into one block, they must not merge."""
    body = "The satellite bus carries the payload and its power system through launch and orbit."
    pages = [body_page(n, merged_heading_and_body=("Mass limits", body)) for n in range(1, 5)]
    result = extract_document(make_pdf(tmp_path / "t.pdf", pages), spec_for())
    page_two = [b for b in result.blocks if b.page == 2]
    heading = next(b for b in page_two if "Mass limits" in b.text)
    assert heading.text == "Mass limits"
    assert heading.size > 14
    assert any(b.text.startswith("The satellite bus") and b.size < 12 for b in page_two)


def test_dot_leader_line_dropped(tmp_path: Path, make_pdf: MakePdf) -> None:
    pages = [body_page(n, dot_leader="Introduction ............ 5") for n in range(1, 5)]
    result = extract_document(make_pdf(tmp_path / "t.pdf", pages), spec_for())
    assert all("...." not in block.text for block in result.blocks)
    assert all("Introduction" not in block.text for block in result.blocks)


def test_table_block(tmp_path: Path, make_pdf: MakePdf) -> None:
    table = [["Size", "Mass"], ["1U", "2.00"], ["3U", "6.00"]]
    pages = [body_page(n) for n in range(1, 5)]
    pages[1] = body_page(2, table=table)
    result = extract_document(make_pdf(tmp_path / "t.pdf", pages), spec_for())
    tables = [b for b in result.blocks if b.kind == "table"]
    assert len(tables) == 1
    assert tables[0].page == 2
    assert "Size | Mass" in tables[0].text
    assert "3U | 6.00" in tables[0].text
    for block in result.blocks:
        if block.kind == "text":
            assert "6.00" not in block.text
            assert "Mass" not in block.text


def test_blank_cells_of_merged_table_columns_are_dropped(tmp_path: Path, make_pdf: MakePdf) -> None:
    """PDF tables often have empty cells from merged columns: "1U |  |  | 2.00" reads badly."""
    table = [["Size", "", "Mass"], ["1U", "", "2.00"], ["3U", "", "6.00"]]
    pages = [body_page(n) for n in range(1, 5)]
    pages[1] = body_page(2, table=table)
    result = extract_document(make_pdf(tmp_path / "t.pdf", pages), spec_for())
    (block,) = [b for b in result.blocks if b.kind == "table"]
    assert block.text.splitlines() == ["Size | Mass", "1U | 2.00", "3U | 6.00"]


def test_fully_blank_table_rows_are_dropped(tmp_path: Path, make_pdf: MakePdf) -> None:
    table = [["Size", "Mass"], ["", ""], ["1U", "2.00"], ["3U", "6.00"]]
    pages = [body_page(n) for n in range(1, 5)]
    pages[1] = body_page(2, table=table)
    result = extract_document(make_pdf(tmp_path / "t.pdf", pages), spec_for())
    (block,) = [b for b in result.blocks if b.kind == "table"]
    assert block.text.splitlines() == ["Size | Mass", "1U | 2.00", "3U | 6.00"]


def test_a_boxed_paragraph_is_text_not_a_table(tmp_path: Path, make_pdf: MakePdf) -> None:
    """A call-out box drawn with a border is not a table: its words must stay ordinary text."""
    pages = [body_page(n) for n in range(1, 5)]
    pages[1] = body_page(
        2, table=[["Did you know?", ""], ["Cube satellites are measured in units.", ""]]
    )
    result = extract_document(make_pdf(tmp_path / "t.pdf", pages), spec_for())
    assert not [b for b in result.blocks if b.kind == "table"]
    text = " ".join(b.text for b in result.blocks if b.page == 2)
    assert "Did you know?" in text
    assert "measured in units" in text


def test_image_only_page_flagged(tmp_path: Path, make_pdf: MakePdf) -> None:
    pages = [body_page(n) for n in range(1, 5)]
    pages.append(PageSpec(header="ACME SPEC", footer="Page 5", image_only=True))
    result = extract_document(make_pdf(tmp_path / "t.pdf", pages), spec_for())
    assert result.flagged_pages == [5]
    assert result.pages_read == 5


def test_a_normal_document_flags_nothing(tmp_path: Path, make_pdf: MakePdf) -> None:
    pdf = make_pdf(tmp_path / "t.pdf", [body_page(n) for n in range(1, 5)])
    assert extract_document(pdf, spec_for()).flagged_pages == []


def test_text_keeps_non_ascii_letters(tmp_path: Path, make_pdf: MakePdf) -> None:
    pages = [
        PageSpec(paragraphs=["Température maximale: 85 °C"]),
        PageSpec(paragraphs=["Masse"]),
        PageSpec(paragraphs=["Mass"]),
    ]
    result = extract_document(make_pdf(tmp_path / "t.pdf", pages), spec_for())
    assert any("Température" in block.text for block in result.blocks)


def test_not_a_pdf_raises(tmp_path: Path) -> None:
    fake = tmp_path / "t.pdf"
    fake.write_text("this is plain text, not a PDF", encoding="utf-8")
    with pytest.raises(ExtractionError, match="t.pdf"):
        extract_document(fake, spec_for())


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ExtractionError, match="nope.pdf"):
        extract_document(tmp_path / "nope.pdf", spec_for())


def test_control_characters_are_removed_from_a_line() -> None:
    raw = {
        "bbox": (0, 0, 10, 10),
        "spans": [{"text": "2.10 \x07Ground Station", "size": 12, "flags": 0, "font": "F"}],
    }
    line = _make_line(raw)
    assert line is not None
    assert line.text == "2.10 Ground Station"
