"""The package can be imported and reports its version."""

import orbitdocs


def test_version() -> None:
    assert orbitdocs.__version__ == "0.1.0"
