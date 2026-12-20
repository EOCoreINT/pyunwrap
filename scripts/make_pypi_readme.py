"""Write README_PYPI.md, the long description shown on PyPI, from README.md.

PyPI shows only the text of the README: relative paths to images and files in the repository do not resolve
there, in-page anchors do not work, and Mermaid diagrams are shown as code. This script keeps README.md as
the single source (as GitHub shows it) and writes a copy for PyPI in which

* the Mermaid diagram is replaced by its picture, docs/figures/31_method_flow.png;
* relative images point to raw.githubusercontent.com, relative links to github.com;
* in-page anchors (#section) point to the README on GitHub.

Run it after every change to README.md (tests/test_pypi_readme.py fails while the two differ):

    python scripts/make_pypi_readme.py
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = "EOCoreINT/pyunwrap"
BRANCH = "main"
ROOT = Path(__file__).resolve().parents[1]
RAW = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/"
BLOB = f"https://github.com/{REPO}/blob/{BRANCH}/"
TREE = f"https://github.com/{REPO}/tree/{BRANCH}/"
HOME = f"https://github.com/{REPO}"
IMAGE_EXT = (".png", ".svg", ".jpg", ".jpeg", ".gif", ".webp")
FLOW_IMAGE = (
    "![The pyunwrap method: a calibrated simulator trains AmbiguityNet, which predicts cycles on "
    "256 x 256 tiles from 16 views; where coherence is below 0.15 the network is used, elsewhere SNAPHU, "
    "and every pixel gets a trust level](docs/figures/31_method_flow.png)"
)


def _absolute(target: str) -> str:
    if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):  # http:, https:, mailto: ...
        return target
    if target.startswith("#"):
        return HOME + target
    path = target.split("#")[0].removeprefix("./")
    if path.lower().endswith(IMAGE_EXT):
        return RAW + path
    if target.endswith("/") or (ROOT / path).is_dir():
        return TREE + target.removeprefix("./")
    return BLOB + target.removeprefix("./")


def pypi_readme(text: str) -> str:
    """README.md as PyPI should show it."""
    text = re.sub(r"```mermaid\n.*?\n```", FLOW_IMAGE, text, flags=re.DOTALL)
    text = re.sub(r"\]\(([^)\s]+)\)", lambda m: "](" + _absolute(m.group(1)) + ")", text)
    text = re.sub(
        r'\b(src|srcset|href)="([^"]+)"', lambda m: f'{m.group(1)}="{_absolute(m.group(2))}"', text
    )
    return text


def main() -> None:
    out = ROOT / "README_PYPI.md"
    out.write_text(pypi_readme((ROOT / "README.md").read_text(encoding="utf-8")), encoding="utf-8")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
