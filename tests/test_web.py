"""The web pages hold together: every id, file, import and class a page uses exists.

Nothing here runs a browser. These are the mistakes that only show on the screen otherwise: a
renamed id, a script that imports a name its module does not export, a class with no style.
"""

import re
from pathlib import Path

import pytest

from orbitdocs.corpus import load_manifest

WEB = Path(__file__).resolve().parents[1] / "web"
ASK_JS_FILES = ["ask.js", "viewer.js", "api.js", "dom.js", "format.js"]


def read(*parts: str) -> str:
    return WEB.joinpath(*parts).read_text(encoding="utf-8")


def css() -> str:
    return read("css", "site.css") + read("css", "app.css")


def exports(module: Path) -> set[str]:
    return set(
        re.findall(
            r"^export\s+(?:async\s+)?(?:function|class|const|let)\s+(\w+)",
            module.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
    )


def test_every_id_the_ask_script_looks_up_is_in_the_page():
    page = read("ask.html")
    ids = set(re.findall(r'getElementById\("([\w-]+)"\)', read("js", "ask.js")))
    assert {"ask-form", "question", "scope", "submit", "state", "result", "shelf", "viewer"} <= ids
    for name in sorted(ids):
        assert f'id="{name}"' in page, f"ask.js looks for #{name}, which ask.html does not have"


def test_the_viewer_hides_the_selector_it_names():
    page = read("ask.html")
    selector = re.search(r'data-inert="#([\w-]+)"', page)
    assert selector, "the viewer root names no element to put out of reach while it covers the page"
    assert f'id="{selector.group(1)}"' in page


def test_files_the_pages_link_to_exist():
    for name in ("ask.html", "index.html"):
        page = read(name)
        for ref in re.findall(r'(?:href|src)="([^"]+)"', page):
            if re.match(r"(?:[a-z]+:|#|data:|/)", ref):
                continue
            target = ref.split("#")[0].split("?")[0]
            assert (WEB / target).is_file(), f"{name} refers to {ref}, which is not in web/"


def test_the_start_page_leads_to_the_ask_page_and_has_no_placeholder_left():
    page = read("index.html")
    assert 'href="ask.html"' in page
    assert "data-soon" not in page
    assert "toast" not in page.lower()
    assert "toast" not in read("js", "landing.js").lower()
    assert ".toast" not in read("css", "site.css")


def library_rows(page: str) -> list[list[str]]:
    """The cells of each row of the start page's library table body, tags removed."""
    body = re.search(r"<tbody>(.*?)</tbody>", page, re.DOTALL)
    assert body, "the start page has no library table"
    rows = re.findall(r"<tr>(.*?)</tr>", body.group(1), re.DOTALL)
    return [re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.DOTALL) for row in rows]


def number(text: str) -> int:
    return int(text.replace(",", ""))


def test_the_start_page_does_not_say_the_assistant_is_unfinished_or_borrowed_from_a_prototype():
    page = read("index.html").lower()
    assert "none of it is running" not in page
    assert "will follow" not in page
    assert "prototype" not in page


def test_the_library_lists_every_document_in_the_manifest():
    rows = library_rows(read("index.html"))
    manifest = load_manifest(Path(__file__).resolve().parents[1] / "config" / "corpus.toml")
    assert len(rows) == len(manifest)


def test_the_library_numbers_add_up_and_the_page_quotes_the_same_total():
    page = read("index.html")
    rows = library_rows(page)
    footer = re.search(r"<tfoot>(.*?)</tfoot>", page, re.DOTALL)
    assert footer, "the library table has no total row"
    total_passages, total_pages = (
        number(cell) for cell in re.findall(r'<td class="num">([\d,]+)</td>', footer.group(1))
    )
    assert sum(number(row[2]) for row in rows) == total_passages
    assert sum(number(row[3]) for row in rows) == total_pages
    heading = re.search(r"<h2 id=\"library-title\">.*?([\d,]+) searchable passages", page)
    assert heading and number(heading.group(1)) == total_passages
    step = re.search(r"matched against ([\d,]+) passages", page)
    assert step and number(step.group(1)) == total_passages


@pytest.mark.parametrize("name", ASK_JS_FILES)
def test_every_import_resolves_to_a_module_that_exports_the_name(name):
    source = read("js", name)
    for names, target in re.findall(r'^import\s*\{([^}]*)\}\s*from\s*"(\./[^"]+)"', source, re.M):
        module = WEB / "js" / target
        assert module.is_file(), f"{name} imports {target}, which does not exist"
        missing = {n.strip() for n in names.split(",") if n.strip()} - exports(module)
        assert not missing, f"{name} imports {sorted(missing)} that {target} does not export"


def test_the_page_loads_one_module_script_and_both_stylesheets_in_order():
    page = read("ask.html")
    assert re.findall(r'<script[^>]*src="([^"]+)"', page) == ["js/ask.js"]
    assert 'type="module"' in page
    sheets = re.findall(r'<link rel="stylesheet" href="([^"]+)"', page)
    assert sheets == ["css/site.css", "css/app.css"]


def test_the_page_declares_language_viewport_and_a_main_landmark_the_skip_link_reaches():
    page = read("ask.html")
    assert '<html lang="en">' in page
    assert 'name="viewport"' in page
    assert 'id="main"' in page
    assert 'href="#main"' in page
    assert re.search(r"<textarea[^>]*\bdir=\"auto\"", page)


def test_every_class_the_ask_page_and_scripts_use_has_a_style():
    used: set[str] = set()
    for chunk in re.findall(r'class="([^"]+)"', read("ask.html")):
        used.update(chunk.split())
    for name in ASK_JS_FILES:
        for chunk in re.findall(r'class:\s*"([^"]+)"', read("js", name)):
            used.update(chunk.split())
    sheet = css()
    missing = sorted(c for c in used if not re.search(rf"\.{re.escape(c)}(?![\w-])", sheet))
    assert not missing, f"classes with no rule in site.css or app.css: {missing}"


def test_the_hidden_attribute_wins_over_every_display_rule():
    # `.viewer-empty { display: grid }` outranks the browser's own [hidden] rule, so without this
    # line the empty-state text stayed on screen beside the open page.
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important", read("css", "app.css"))


def rule(sheet: str, selector: str) -> str:
    match = re.search(rf"(?m)^{re.escape(selector)}\s*\{{([^}}]*)\}}", sheet)
    assert match, f"no rule for {selector}"
    return match.group(1)


def test_the_full_screen_viewer_sits_above_the_header_so_its_close_button_can_be_pressed():
    # A z-index on .app made it a stacking context, which trapped the fixed viewer beneath the
    # header (z-index 10): on a phone the Close button was covered and could not be tapped.
    header = int(re.search(r"z-index:\s*(\d+)", rule(read("css", "site.css"), ".bar")).group(1))
    app = read("css", "app.css")
    assert "z-index" not in rule(app, ".app")
    overlay = re.search(r"\.viewer\[data-open\]\s*\{[^}]*z-index:\s*(\d+)", app)
    assert overlay and int(overlay.group(1)) > header
