"""Chunking: structure-aware passages that never cross a page."""

from collections.abc import Iterable

from orbitdocs.ingest.chunk import chunk_document, chunk_id
from orbitdocs.ingest.extract import Block, ExtractResult
from orbitdocs.types import DocumentSpec

SPEC = DocumentSpec(id="doc", title="Test", short_title="Test", file="doc.pdf")


def result(blocks: Iterable[Block]) -> ExtractResult:
    items = list(blocks)
    pages = {b.page for b in items}
    return ExtractResult(blocks=items, pages_read=len(pages), pages_skipped=0, flagged_pages=[])


def body(page: int, text: str, size: float = 11.0) -> Block:
    return Block(page, "text", text, size, False)


def heading(page: int, text: str, size: float = 16.0) -> Block:
    return Block(page, "text", text, size, True)


def sentences(count: int, tag: str = "S") -> str:
    return " ".join(
        f"{tag}{i} describes how the satellite structure is mounted on its rails."
        for i in range(count)
    )


def test_chunk_id_is_the_first_16_hex_characters_of_a_sha1() -> None:
    assert chunk_id("cds", 12, 0) == "99d7837eb5b69bfe"


def test_chunk_never_crosses_page() -> None:
    blocks = [body(1, "ALPHA " + sentences(8)), body(2, "BETA " + sentences(8))]
    chunks = chunk_document(result(blocks), SPEC)
    assert [c.page for c in chunks] == [1, 2]
    assert "BETA" not in chunks[0].text
    assert "ALPHA" not in chunks[1].text


def test_chunk_size_limits() -> None:
    blocks = [body(1, sentences(12, f"P{n}_")) for n in range(6)]
    blocks.append(heading(1, "A heading at the very end of the page"))
    chunks = chunk_document(result(blocks), SPEC)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 1500 for c in chunks)
    assert all(c.text != "A heading at the very end of the page" for c in chunks)


def test_long_paragraph_splits_with_overlap() -> None:
    paragraph = sentences(60)
    assert len(paragraph) > 3500
    chunks = chunk_document(result([body(1, paragraph)]), SPEC)
    assert len(chunks) >= 3
    assert chunks[1].text[:40] in chunks[0].text
    assert all(len(c.text) <= 1500 for c in chunks)


def test_long_paragraph_splits_at_sentence_boundaries_with_inverted_marks() -> None:
    paragraph = " ".join(
        f"¿Cuál es la masa máxima número {i} del satélite? ¡Es una pregunta importante sobre él!"
        for i in range(40)
    )
    chunks = chunk_document(result([body(1, paragraph)]), SPEC)
    assert len(chunks) >= 2
    assert all(c.text.rstrip()[-1] in ".?!" for c in chunks)
    assert all(c.text.startswith(("¿", "¡")) for c in chunks)


def test_text_without_spaces_is_still_cut_to_the_limit() -> None:
    chunks = chunk_document(result([body(1, "x" * 4000)]), SPEC)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 1500 for c in chunks)


def test_table_row_groups_repeat_header() -> None:
    rows = [f"Row {i} of the table | " + "w" * 60 for i in range(40)]
    table = Block(1, "table", "\n".join(["Size | Mass", *rows]), 0.0, False)
    chunks = chunk_document(result([table]), SPEC)
    assert len(chunks) >= 2
    assert all(c.kind == "table" for c in chunks)
    assert all(c.text.startswith("Size | Mass\n") for c in chunks)
    assert all(len(c.text) <= 1500 for c in chunks)
    joined = "\n".join(c.text for c in chunks)
    assert all(joined.count(f"Row {i} of the table") == 1 for i in range(40))


def test_small_table_is_one_chunk() -> None:
    table = Block(1, "table", "Size | Mass\n1U | 2.00\n3U | 6.00", 0.0, False)
    (chunk,) = chunk_document(result([table]), SPEC)
    assert chunk.text == "Size | Mass\n1U | 2.00\n3U | 6.00"
    assert chunk.kind == "table"


def test_oversized_table_row_is_split_to_the_limit() -> None:
    table = Block(1, "table", "Item | Notes\nA | " + sentences(80), 0.0, False)
    chunks = chunk_document(result([table]), SPEC)
    assert len(chunks) >= 2
    assert all(len(c.text) <= 1500 for c in chunks)
    assert all(c.kind == "table" for c in chunks)


def test_heading_path() -> None:
    blocks = [
        heading(1, "2 Specification", 16.0),
        heading(1, "2.3 Electrical", 14.0),
        body(1, sentences(10)),
    ]
    (chunk,) = chunk_document(result(blocks), SPEC)
    assert chunk.heading == "2 Specification > 2.3 Electrical"
    assert "Electrical" not in chunk.text
    assert "Specification" not in chunk.text


def test_a_sibling_heading_replaces_the_previous_one_in_the_path() -> None:
    blocks = [
        heading(1, "2 Specification", 16.0),
        heading(1, "2.3 Electrical", 14.0),
        body(1, sentences(10, "E")),
        heading(1, "2.4 Mechanical", 14.0),
        body(1, sentences(10, "M")),
    ]
    first, second = chunk_document(result(blocks), SPEC)
    assert first.heading == "2 Specification > 2.3 Electrical"
    assert second.heading == "2 Specification > 2.4 Mechanical"


def test_the_heading_carries_over_to_the_next_page() -> None:
    blocks = [heading(1, "3 Testing"), body(1, sentences(5, "A")), body(2, sentences(5, "B"))]
    first, second = chunk_document(result(blocks), SPEC)
    assert (first.page, second.page) == (1, 2)
    assert first.heading == second.heading == "3 Testing"


def test_bold_short_line_at_body_size_is_a_heading() -> None:
    blocks = [
        Block(1, "text", "1.1 Purpose", 12.0, True),
        body(1, sentences(10), 12.0),
    ]
    (chunk,) = chunk_document(result(blocks), SPEC)
    assert chunk.heading == "1.1 Purpose"
    assert "Purpose" not in chunk.text


def test_a_lone_section_number_joins_the_title_that_follows() -> None:
    blocks = [
        Block(1, "text", "1.", 14.0, True),
        Block(1, "text", "SCOPE", 12.0, True),
        body(1, sentences(10), 12.0),
    ]
    (chunk,) = chunk_document(result(blocks), SPEC)
    assert chunk.heading == "1. SCOPE"


def test_a_list_number_is_glued_to_the_item_it_numbers() -> None:
    blocks = [
        body(1, "1."),
        body(1, "Contact the launch provider early in the project."),
        body(1, sentences(8)),
    ]
    (chunk,) = chunk_document(result(blocks), SPEC)
    assert chunk.text.startswith("1. Contact the launch provider")


def test_tiny_section_merges_into_the_next_one_on_the_same_page() -> None:
    blocks = [
        heading(1, "2.1 Scope"),
        body(1, "Short note."),
        heading(1, "2.2 Mass"),
        body(1, sentences(10)),
    ]
    (chunk,) = chunk_document(result(blocks), SPEC)
    assert chunk.heading == "2.2 Mass"
    assert chunk.text.startswith("2.1 Scope\nShort note.\n")


def test_a_heading_with_no_text_makes_no_chunk() -> None:
    assert chunk_document(result([heading(1, "Appendix A")]), SPEC) == []


def test_chunk_ids_stable_and_unique() -> None:
    blocks = [body(1, sentences(60)), body(2, sentences(60, "T"))]
    first = chunk_document(result(blocks), SPEC)
    second = chunk_document(result(blocks), SPEC)
    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == len(first)


def test_chunks_carry_document_and_language() -> None:
    spec = DocumentSpec(id="d", title="T", short_title="T", file="d.pdf", language="fr")
    (chunk,) = chunk_document(result([body(3, "Une phrase en français sur la masse.")]), spec)
    assert (chunk.doc_id, chunk.language, chunk.page, chunk.kind) == ("d", "fr", 3, "text")
    assert "français" in chunk.text


def test_no_blocks_no_chunks() -> None:
    assert chunk_document(result([]), SPEC) == []


def bold(page: int, text: str, size: float = 12.0) -> Block:
    return Block(page, "text", text, size, True)


def test_a_bold_title_that_asks_a_question_is_still_a_heading() -> None:
    blocks = [bold(1, "What’s the IARU?"), body(1, sentences(10), 12.0)]
    (chunk,) = chunk_document(result(blocks), SPEC)
    assert chunk.heading == "What’s the IARU?"


def test_bold_text_that_is_not_a_title_is_a_paragraph() -> None:
    # Each of these is bold at body size in the CubeSat 101 PDF but is not a title: a run-in term
    # with its definition, a callout label, a sentence, a line cut mid-parenthesis, a bare bullet,
    # a link, a fragment that starts in lower case.
    not_titles = [
        "mission integrator: You may be",
        "WARNING!",
        "Pictured above:",
        "FLEXIBILITY IS KEY. Keep your",
        "USE OF HIGH-MELTING POINT MATERIALS. (See inset in",
        "•",
        "https://sam.gov",
        "the CubeSat Interface Review (CIR).",
        "terminal node controller",
        "Extra Volume is also an optional feature for the 6U configuration.",
        "Mission integrator: You may be",
        "Register at https://sam.gov",
        "Mission Review (see inset",
    ]
    for text in not_titles:
        blocks = [bold(1, "1.1 Purpose"), bold(1, text), body(1, sentences(10), 12.0)]
        (chunk,) = chunk_document(result(blocks), SPEC)
        assert chunk.heading == "1.1 Purpose", text
        assert text in chunk.text, text


def test_a_single_large_letter_is_not_a_heading() -> None:
    # A drop cap: the first letter of a paragraph set in a big size.
    blocks = [heading(1, "1 Overview"), heading(1, "T", 40.0), body(1, sentences(10), 12.0)]
    (chunk,) = chunk_document(result(blocks), SPEC)
    assert chunk.heading == "1 Overview"


def test_a_short_bold_title_may_end_with_a_period() -> None:
    blocks = [bold(1, "2.1 Scope."), body(1, sentences(10), 12.0)]
    (chunk,) = chunk_document(result(blocks), SPEC)
    assert chunk.heading == "2.1 Scope."


def test_a_large_callout_label_ending_in_an_exclamation_mark_is_not_a_heading() -> None:
    blocks = [heading(1, "2.2 Funding"), heading(1, "WARNING!", 14.0), body(1, sentences(10), 11.0)]
    (chunk,) = chunk_document(result(blocks), SPEC)
    assert chunk.heading == "2.2 Funding"
    assert "WARNING!" in chunk.text


def test_a_passage_with_almost_no_letters_is_dropped() -> None:
    # What is left of a table of contents once its titles and dot leaders are gone: numbers only.
    blocks = [body(1, "1.0"), body(1, "2.0"), body(1, "2.1"), body(1, "i"), body(2, sentences(4))]
    chunks = chunk_document(result(blocks), SPEC)
    assert [c.page for c in chunks] == [2]


def test_a_list_number_alone_on_a_page_with_text_is_kept_with_its_item() -> None:
    blocks = [body(1, "1."), body(1, "Mount the rails first.")]
    (chunk,) = chunk_document(result(blocks), SPEC)
    assert chunk.text == "1. Mount the rails first."
