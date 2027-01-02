#!/usr/bin/env python3
"""Run the examples in the documentation and compare their output with the page.

    python docs/tools/run_examples.py                 # check every page
    python docs/tools/run_examples.py guides/stacks.md --write

Blocks of a page marked ``:class: gf-in`` run in order, in one session. What they print must equal
the ``gf-print`` block after them. A figure is saved to ``_static/img/examples/<page>-<n>.webp``,
where n counts the blocks. ``--write`` updates the page instead of checking it. Plain ``python``
blocks are only compiled. The pages that use the released model need access to it.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
IMAGES = DOCS / "_static" / "img" / "examples"
CELL = re.compile(
    r"```\{code-block\} python\n:class: gf-in\n\n(?P<code>.*?)\n```\n"
    r"(?P<out>\n```\{code-block\} text\n:class: gf-print\n\n(?P<text>.*?)\n```\n)?",
    re.S,
)
PLAIN = re.compile(r"```python\n(.*?)```", re.S)


def run(page: Path, write: bool) -> bool:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = page.read_text(encoding="utf-8")
    for code in PLAIN.findall(source):
        compile(code, str(page), "exec")
    session: dict = {"__name__": "__main__"}
    good, count = True, 0

    def cell(match: re.Match) -> str:
        nonlocal good, count
        count += 1
        out = io.StringIO()
        with contextlib.redirect_stdout(out), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(compile(match["code"], f"{page.name}:{count}", "exec"), session)  # noqa: S102
        text = "\n".join(line.rstrip() for line in out.getvalue().rstrip().splitlines())
        if plt.get_fignums():
            if write:
                IMAGES.mkdir(parents=True, exist_ok=True)
                plt.savefig(IMAGES / f"{page.stem}-{count}.webp", dpi=110, bbox_inches="tight")
            plt.close("all")
        if text != (match["text"] or ""):
            good = good and write
            if not write:
                print(f"--- {page.name}, example {count}: the page says\n{match['text']}\n--- it prints\n{text}")
        shown = f"\n```{{code-block}} text\n:class: gf-print\n\n{text}\n```\n" if text else ""
        return f"```{{code-block}} python\n:class: gf-in\n\n{match['code']}\n```\n{shown}"

    here, start = os.getcwd(), time.time()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            new = CELL.sub(cell, source)
        finally:
            os.chdir(here)
    if write and new != source:
        page.write_text(new, encoding="utf-8")
    print(f"{'ok  ' if good else 'FAIL'} {page.relative_to(DOCS)}: {count} examples, {time.time() - start:.0f} s")
    return good


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--write"]
    pages = [(DOCS / a).resolve() for a in args] or sorted(
        p for p in DOCS.rglob("*.md") if not {"api", "_build"} & set(p.relative_to(DOCS).parts)
    )
    results = [run(p, "--write" in sys.argv) for p in pages]
    sys.exit(not all(results))
