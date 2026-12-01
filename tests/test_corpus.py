"""The corpus manifest: page ranges, the real manifest, and clear errors for broken ones."""

from pathlib import Path

import pytest

from orbitdocs.corpus import ManifestError, load_manifest, parse_page_ranges

REAL_MANIFEST = Path(__file__).resolve().parent.parent / "config" / "corpus.toml"

ALL_IDS = {
    "cubesat101",
    "cds",
    "soa2026",
    "lspreq317",
    "proposers",
    "lessons",
    "gsfc8007",
    "jspoc",
}


def write_manifest(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "corpus.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_page_ranges_expand_ranges_and_single_pages() -> None:
    assert parse_page_ranges(["1-4", "9"]) == frozenset({1, 2, 3, 4, 9})


@pytest.mark.parametrize("bad", ["4-1", "a", "0", "1-", "-3"])
def test_page_ranges_reject_bad_items(bad: str) -> None:
    with pytest.raises(ManifestError, match="page"):
        parse_page_ranges([bad])


def test_real_manifest_lists_the_eight_documents() -> None:
    specs = load_manifest(REAL_MANIFEST)
    assert {spec.id for spec in specs} == ALL_IDS
    assert len(specs) == 8
    assert all(spec.language == "en" for spec in specs)


def test_real_manifest_cds_skips_cover_and_drawings_but_not_body() -> None:
    cds = next(spec for spec in load_manifest(REAL_MANIFEST) if spec.id == "cds")
    assert 1 in cds.skip_pages
    assert 34 in cds.skip_pages
    assert 12 not in cds.skip_pages


def test_optional_fields_default_when_absent(tmp_path: Path) -> None:
    path = write_manifest(
        tmp_path,
        '[[documents]]\nid = "a"\ntitle = "Alpha"\nshort_title = "A"\nfile = "a.pdf"\n',
    )
    (spec,) = load_manifest(path)
    assert spec.language == "en"
    assert spec.source_url is None
    assert spec.license is None
    assert spec.skip_pages == frozenset()


def test_language_can_be_set_per_document(tmp_path: Path) -> None:
    path = write_manifest(
        tmp_path,
        '[[documents]]\nid = "a"\ntitle = "Alpha"\nshort_title = "A"\nfile = "a.pdf"\n'
        'language = "fr"\n',
    )
    (spec,) = load_manifest(path)
    assert spec.language == "fr"


def test_duplicate_id_is_named(tmp_path: Path) -> None:
    doc = '[[documents]]\nid = "a"\ntitle = "T"\nshort_title = "S"\nfile = "a.pdf"\n'
    with pytest.raises(ManifestError, match="duplicate.*'a'"):
        load_manifest(write_manifest(tmp_path, doc + doc))


@pytest.mark.parametrize("missing", ["id", "title", "short_title", "file"])
def test_missing_required_key_is_named(tmp_path: Path, missing: str) -> None:
    keys = {"id": "a", "title": "T", "short_title": "S", "file": "a.pdf"}
    del keys[missing]
    body = "".join(f'{k} = "{v}"\n' for k, v in keys.items())
    with pytest.raises(ManifestError, match=f"missing.*'{missing}'"):
        load_manifest(write_manifest(tmp_path, "[[documents]]\n" + body))


def test_unknown_key_is_rejected_so_typos_do_not_pass_silently(tmp_path: Path) -> None:
    path = write_manifest(
        tmp_path,
        '[[documents]]\nid = "a"\ntitle = "T"\nshort_title = "S"\nfile = "a.pdf"\n'
        'skip_page = ["1"]\n',
    )
    with pytest.raises(ManifestError, match="unknown.*'skip_page'"):
        load_manifest(path)


def test_id_with_slash_is_rejected_because_ids_appear_in_urls(tmp_path: Path) -> None:
    path = write_manifest(
        tmp_path,
        '[[documents]]\nid = "a/b"\ntitle = "T"\nshort_title = "S"\nfile = "a.pdf"\n',
    )
    with pytest.raises(ManifestError, match="id"):
        load_manifest(path)


def test_manifest_without_documents_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="documents"):
        load_manifest(write_manifest(tmp_path, "# nothing here\n"))


def test_invalid_toml_names_the_file(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, "[[documents]\nid = ")
    with pytest.raises(ManifestError, match="corpus.toml"):
        load_manifest(path)


def test_missing_manifest_file_is_a_manifest_error(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="not found"):
        load_manifest(tmp_path / "nope.toml")
