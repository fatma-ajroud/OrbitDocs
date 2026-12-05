"""Page images, and the rectangles that mark a passage on its page.

The rectangles are checked against the rendered picture of the page, not only against the numbers
the code computes: a box is right when it covers ink in the picture the person will see, whatever
the page's rotation or crop.
"""

import math
from pathlib import Path

import pymupdf
import pytest

from conftest import PAGE_HEIGHT, PAGE_WIDTH, MakePdf, PageSpec
from orbitdocs.highlight import (
    Box,
    PageOutOfRange,
    _continues,
    _fraction,
    align_words,
    locate_passage,
    page_count,
    render_page_png,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
FIRST = (
    "Each CubeSat shall survive the vibration loads of launch and shall not release any debris "
    "during deployment into orbit. The mass of the satellite shall be measured before it is "
    "handed over for integration."
)
SECOND = (
    "Radio licensing is the responsibility of the developer. Frequency coordination must begin "
    "early, because national regulators need several months to review an application for a new "
    "satellite."
)


def two_paragraphs(tmp_path: Path, make_pdf: MakePdf) -> Path:
    return make_pdf(tmp_path / "doc.pdf", [PageSpec(paragraphs=[FIRST, SECOND]), PageSpec()])


def ink(png: bytes, box: Box) -> float:
    """The share of dark pixels inside `box` (fractions of the picture)."""
    pix = pymupdf.Pixmap(png)
    samples, step = pix.samples, pix.n
    x0, x1 = int(box[0] * pix.width), math.ceil(box[2] * pix.width)
    y0, y1 = int(box[1] * pix.height), math.ceil(box[3] * pix.height)
    dark = total = 0
    for y in range(y0, y1):
        row = samples[y * pix.stride + x0 * step : y * pix.stride + x1 * step]
        values = row[::step]
        dark += sum(1 for value in values if value < 128)
        total += len(values)
    return dark / total


def elsewhere(box: Box) -> Box:
    """The same box moved clear of its line of text, across the line (these pages have text only
    in a band; the move lands on blank paper)."""
    sideways = box[2] - box[0] < box[3] - box[1]  # a vertical line of text, on a turned page
    step = 0.3
    dx, dy = (step, 0.0) if sideways else (0.0, step)
    if box[2] + dx > 1 or box[3] + dy > 1:
        dx, dy = -dx, -dy
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


# --- aligning the words of a passage with the words of a page ----------------------------------


def aligned(page: str, passage: str) -> list[int]:
    return align_words(page.split(), passage.split())


def test_the_words_of_the_passage_are_found_in_the_page_in_order() -> None:
    page = "Intro text. The mass of a 1U CubeSat is 2 kg. More text follows here."
    assert aligned(page, "The mass of a 1U CubeSat is 2 kg.") == list(range(2, 11))


def test_a_single_matching_word_is_chance_and_is_ignored() -> None:
    assert aligned("alpha beta gamma delta", "beta xxx yyy") == []
    assert aligned("alpha beta gamma delta", "beta gamma xxx") == [1, 2]  # two in a row count


def test_words_match_whatever_their_case_punctuation_or_ligatures() -> None:
    page = "Shall (be) measured; ­the ﬁnal MASS, in kg."
    assert aligned(page, "shall be measured the final mass in kg") == [0, 1, 2, 3, 4, 5, 6, 7]


def test_symbols_that_are_not_words_are_skipped_on_both_sides() -> None:
    page = "Mass | 2 kg | Max"
    assert aligned(page, "Mass 2 kg Max") == [0, 2, 3, 5]
    assert aligned("Mass 2 kg Max", page) == [0, 1, 2, 3]


def test_words_found_out_of_order_are_not_matched() -> None:
    assert aligned("one two three four five six", "five six one two") == [0, 1]


def test_a_long_page_full_of_common_words_still_aligns() -> None:
    filler = " ".join(["the of and the of and"] * 60)  # more than 200 words, all very common
    target = "the radio licence is the duty of the developer"
    assert len(aligned(f"{filler} {target} {filler}", target)) == len(target.split())


def test_a_long_passage_that_repeats_its_words_is_aligned_whole() -> None:
    words = [f"w{n % 20}" for n in range(240)]  # 20 different words, each used 12 times
    page = ["start", "of", *words, "end", "of", "page"]
    assert align_words(page, words) == list(range(2, 242))


def test_characters_that_only_look_different_do_not_stop_a_match() -> None:
    assert aligned("area 5 m\u00b2 here", "area 5 m2 here") == [0, 1, 2, 3]  # a superscript two
    assert aligned("foo\x07bar baz", "foobar baz") == [0, 1]  # a control character
    assert aligned("co\u00admputing now", "computing now") == [0, 1]  # a soft hyphen
    assert aligned("a ____ b", "a b") == [0, 2]  # a rule drawn with underscores is not a word


def test_nothing_aligns_with_nothing() -> None:
    assert align_words([], ["a", "b"]) == []
    assert align_words(["a", "b"], []) == []
    assert align_words(["|", "-"], ["|", "-"]) == []


# --- locating a passage -------------------------------------------------------------------------


def test_the_second_paragraph_is_marked_below_the_first(tmp_path: Path, make_pdf: MakePdf) -> None:
    pdf = two_paragraphs(tmp_path, make_pdf)
    first, second = locate_passage(pdf, 1, FIRST), locate_passage(pdf, 1, SECOND)
    assert first and second
    for x0, y0, x1, y1 in [*first, *second]:
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
    assert min(box[1] for box in second) > max(box[3] for box in first)
    assert min(box[1] for box in second) >= 280 / PAGE_HEIGHT - 0.005  # the paragraph's own area
    assert max(box[3] for box in second) <= 340 / PAGE_HEIGHT


def test_each_line_of_the_passage_gets_one_box(tmp_path: Path, make_pdf: MakePdf) -> None:
    pdf = two_paragraphs(tmp_path, make_pdf)
    with pymupdf.open(pdf) as document:
        words = document[0].get_text("words")
    lines = {round(word[1]) for word in words if word[1] > 270}  # the second paragraph
    boxes = locate_passage(pdf, 1, SECOND)
    assert len(lines) == 3 and len(boxes) == 3
    assert [box[1] for box in boxes] == sorted(box[1] for box in boxes)  # in reading order


def test_a_passage_that_is_not_on_the_page_has_no_boxes(tmp_path: Path, make_pdf: MakePdf) -> None:
    pdf = two_paragraphs(tmp_path, make_pdf)
    assert locate_passage(pdf, 2, SECOND) == []  # the right text on the wrong page
    assert locate_passage(pdf, 1, "Nothing like this appears anywhere in the document.") == []
    assert locate_passage(pdf, 1, "") == []


def test_a_passage_with_a_gap_in_its_middle_marks_both_parts(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    pdf = two_paragraphs(tmp_path, make_pdf)
    # The text of the chunk lost a sentence (as when a header line is removed): both sides of the
    # gap are still found, the gap itself is not marked.
    passage = (
        "Each CubeSat shall survive the vibration loads of launch and shall not release "
        "any debris during deployment into orbit. handed over for integration."
    )
    boxes = locate_passage(pdf, 1, passage)
    covered = "".join(
        pymupdf.open(pdf)[0].get_textbox(
            pymupdf.Rect(
                b[0] * PAGE_WIDTH, b[1] * PAGE_HEIGHT, b[2] * PAGE_WIDTH, b[3] * PAGE_HEIGHT
            )
        )
        for b in boxes
    )
    assert "vibration loads" in covered and "integration" in covered
    assert "measured" not in covered


def test_cells_of_a_table_row_get_a_box_each(tmp_path: Path) -> None:
    path = tmp_path / "row.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        row = "Mass" + " " * 14 + "2 kg" + " " * 14 + "Maximum"
        page.insert_text((72, 100), row, fontsize=10, fontname="helv")
        document.save(path)
    boxes = locate_passage(path, 1, "Mass | 2 kg | Maximum")
    assert len(boxes) == 3
    assert boxes[0][2] < boxes[1][0] and boxes[1][2] < boxes[2][0]  # side by side, not merged


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_the_boxes_cover_the_text_in_the_picture_whatever_the_page_rotation(
    tmp_path: Path, make_pdf: MakePdf, rotation: int
) -> None:
    source = two_paragraphs(tmp_path, make_pdf)
    pdf = tmp_path / f"rotated-{rotation}.pdf"
    with pymupdf.open(source) as document:
        document[0].set_rotation(rotation)
        document.save(pdf)
    picture = render_page_png(pdf, 1)
    boxes = locate_passage(pdf, 1, SECOND)
    assert len(boxes) == 3
    for box in boxes:
        assert ink(picture, box) > 0.05
        assert ink(picture, elsewhere(box)) < 0.01  # the measure can tell text from paper


def test_the_boxes_follow_a_page_whose_visible_area_is_cropped(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    source = two_paragraphs(tmp_path, make_pdf)
    pdf = tmp_path / "cropped.pdf"
    with pymupdf.open(source) as document:
        document[0].set_cropbox(pymupdf.Rect(40, 150, 520, 600))
        document.save(pdf)
    picture = render_page_png(pdf, 1)
    boxes = locate_passage(pdf, 1, SECOND)
    assert len(boxes) == 3
    for box in boxes:
        assert ink(picture, box) > 0.05


def test_a_page_outside_the_document_is_refused(tmp_path: Path, make_pdf: MakePdf) -> None:
    pdf = two_paragraphs(tmp_path, make_pdf)
    for page in (0, -1, 3):
        with pytest.raises(PageOutOfRange) as caught:
            locate_passage(pdf, page, SECOND)
        assert str(tmp_path) not in str(caught.value)  # never a path in a message
        with pytest.raises(PageOutOfRange):
            render_page_png(pdf, page)
    assert isinstance(PageOutOfRange("x"), ValueError)


def test_a_file_that_is_not_there_is_an_error_not_an_empty_answer(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        locate_passage(tmp_path / "missing.pdf", 1, "some words here")


# --- page images and counts ----------------------------------------------------------------------


def test_a_page_is_rendered_as_a_png_of_the_expected_size(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    pdf = two_paragraphs(tmp_path, make_pdf)
    default = pymupdf.Pixmap(render_page_png(pdf, 1))
    assert render_page_png(pdf, 1).startswith(PNG_SIGNATURE)
    assert abs(default.width - PAGE_WIDTH * 1.6) <= 1
    assert abs(default.height - PAGE_HEIGHT * 1.6) <= 1
    double = pymupdf.Pixmap(render_page_png(pdf, 1, scale=3.2))
    assert abs(double.width - 2 * default.width) <= 2


def test_a_scale_of_zero_or_less_is_refused(tmp_path: Path, make_pdf: MakePdf) -> None:
    pdf = two_paragraphs(tmp_path, make_pdf)
    for scale in (0, -1.0):
        with pytest.raises(ValueError, match="scale"):
            render_page_png(pdf, 1, scale=scale)


def test_the_page_count_is_the_number_of_pages(tmp_path: Path, make_pdf: MakePdf) -> None:
    assert page_count(two_paragraphs(tmp_path, make_pdf)) == 2


# --- which words share a rectangle --------------------------------------------------------------


def word(x0: float, x1: float, text: str = "w", block: int = 0, line: int = 0, y1: float = 10.0):  # noqa: ANN201
    """A word as PyMuPDF lists it: (x0, y0, x1, y1, text, block, line, word number)."""
    return (x0, 0.0, x1, y1, text, block, line, 0)


def test_words_one_ordinary_space_apart_share_a_rectangle_wide_gaps_do_not() -> None:
    assert _continues([word(0, 20), word(35, 55)], 0, 1)  # 15 apart, a text is 10 high
    assert _continues([word(0, 20), word(40, 60)], 0, 1)  # exactly two text heights
    assert not _continues([word(0, 20), word(41, 61)], 0, 1)  # a bit more than two


def test_the_taller_of_two_words_sets_how_far_apart_they_may_be() -> None:
    small_then_big = [word(0, 20, y1=10.0), word(60, 80, y1=30.0)]  # 40 apart: under 2 x 30
    assert _continues(small_then_big, 0, 1)


def test_words_in_another_block_or_line_never_share_a_rectangle() -> None:
    assert not _continues([word(0, 20), word(30, 50, block=1)], 0, 1)
    assert not _continues([word(0, 20), word(30, 50, line=1)], 0, 1)
    assert not _continues([word(0, 20, block=1, line=1), word(30, 50, block=2, line=1)], 0, 1)


def test_a_word_of_the_page_between_two_matched_words_splits_them() -> None:
    other = [word(0, 20), word(22, 30, text="between"), word(32, 50)]
    assert not _continues(other, 0, 2)
    rule = [word(0, 20), word(22, 30, text="|"), word(32, 50)]  # a symbol is not a word
    assert _continues(rule, 0, 2)


def test_a_position_is_a_fraction_of_the_page_kept_inside_it() -> None:
    assert _fraction(0.5) == 0.5
    assert _fraction(1.5) == 1.0 and _fraction(-0.2) == 0.0
    assert _fraction(0.123456) == 0.1235


def test_a_line_of_different_sizes_gets_one_box_covering_all_its_words(tmp_path: Path) -> None:
    path = tmp_path / "sizes.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        page.insert_htmlbox(
            pymupdf.Rect(72, 90, PAGE_WIDTH - 72, 190),
            '<p><span style="font-size:8pt">small words</span> '
            '<span style="font-size:22pt">BIG words</span> '
            '<span style="font-size:8pt">tail</span></p>',
        )
        words = page.get_text("words")
        document.save(path)
    (box,) = locate_passage(path, 1, "small words BIG words tail")
    expected = (
        min(w[0] for w in words) / PAGE_WIDTH,
        min(w[1] for w in words) / PAGE_HEIGHT,
        max(w[2] for w in words) / PAGE_WIDTH,
        max(w[3] for w in words) / PAGE_HEIGHT,
    )
    assert box == pytest.approx(expected, abs=1e-4)


def test_a_long_passage_is_marked_to_its_last_line(tmp_path: Path, make_pdf: MakePdf) -> None:
    text = " ".join(f"{chr(97 + n // 26)}{chr(97 + n % 26)}" for n in range(80))  # 80 words
    pdf = make_pdf(tmp_path / "long.pdf", [PageSpec(paragraphs=[text])])
    with pymupdf.open(pdf) as document:
        lines = {round(word[1]) for word in document[0].get_text("words")}
    assert len(lines) >= 3  # words 51 to 80 do not fit on the lines of the first fifty
    assert len(locate_passage(pdf, 1, text)) == len(lines)
