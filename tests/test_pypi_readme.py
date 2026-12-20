"""README_PYPI.md (the description PyPI shows) must match README.md, as scripts/make_pypi_readme.py writes it."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location(
        "make_pypi_readme", ROOT / "scripts" / "make_pypi_readme.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pypi_readme_is_up_to_date():
    expected = _module().pypi_readme((ROOT / "README.md").read_text(encoding="utf-8"))
    actual = (ROOT / "README_PYPI.md").read_text(encoding="utf-8")
    assert actual == expected, "README_PYPI.md is stale: run `python scripts/make_pypi_readme.py`"


def test_pypi_readme_has_no_relative_paths_or_mermaid():
    text = (ROOT / "README_PYPI.md").read_text(encoding="utf-8")
    assert "```mermaid" not in text
    relative = re.findall(
        r"\]\((?!https?://|mailto:)[^)]+\)|(?:src|srcset|href)=\"(?!https?://)[^\"]+\"", text
    )
    assert not relative, f"relative links or images left: {relative}"


def test_pyproject_uses_pypi_readme():
    assert 'readme = "README_PYPI.md"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_pypi_readme_images_exist_in_repo():
    text = (ROOT / "README_PYPI.md").read_text(encoding="utf-8")
    raw = _module().RAW
    paths = re.findall(re.escape(raw) + r"([^)\"\s]+)", text)
    assert paths
    missing = [p for p in paths if not (ROOT / p).exists()]
    assert not missing, f"images referenced but not in the repository: {missing}"
