#!/usr/bin/env python3
"""Write one API page per pyunwrap module into ``docs/api/``.

``conf.py`` runs this at the start of every build, so the API reference always matches
the code. The pages are not committed. Their text comes from the docstrings.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "pyunwrap"

# (folder, title, what it holds, modules), in sidebar order
SECTIONS = [
    (
        "released",
        "Released model",
        "The simulator, the network's inputs, prediction, trust levels and training of the released model.",
        ["realistic", "training.realistic_advanced"],
    ),
    (
        "stacks",
        "Stacks and sites",
        "Closure correction, alignment checks, windows from your own stacks and the test sites.",
        ["stack_correction", "alignment", "local_stack", "sites"],
    ),
    (
        "models",
        "Network and losses",
        "`AmbiguityNet` and the loss of the first networks.",
        ["models.ambiguity_net", "models.losses"],
    ),
    (
        "inference",
        "GeoTIFF inference",
        "`PhaseUnwrapper` and `HybridUnwrapper`, which read and write GeoTIFF files.",
        ["inference.unwrapper", "inference.hybrid"],
    ),
    (
        "data",
        "Synthetic and training data",
        "The first simulator, tiling, datasets and deformation injected into real data.",
        ["synthetic.generator", "data.preprocessing", "data.dataloader", "data.real_injection"],
    ),
    (
        "training",
        "First-generation training",
        "The trainer behind `pyunwrap-train`, and its curriculum.",
        ["training.trainer", "training.curriculum"],
    ),
    (
        "analytics",
        "Analytics and plots",
        "Residues, gradients, errors, explanations, benchmarks, reports, charts and maps.",
        [
            "analytics.phase_stats",
            "analytics.explainability",
            "analytics.benchmark",
            "analytics.report_generator",
            "visualization.phase_plots",
            "visualization.charts",
            "visualization.maps",
        ],
    ),
    (
        "utils",
        "SNAPHU and deployment",
        "Running SNAPHU, and exporting a network to ONNX.",
        ["utils.snaphu_integration", "utils.deployment"],
    ),
]


def generate(docs: Path) -> int:
    """Rewrite ``docs/api`` and return the number of module pages."""
    on_disk = {
        ".".join(p.relative_to(PACKAGE).with_suffix("").parts)
        for p in PACKAGE.rglob("*.py")
        if not p.name.startswith("_")
    }
    listed = {m for *_, modules in SECTIONS for m in modules}
    if on_disk != listed:
        msg = f"SECTIONS in {Path(__file__).name} does not match the package: {sorted(on_disk ^ listed)}"
        raise RuntimeError(msg)

    out = docs / "api"
    pages: dict[Path, str] = {}
    rows = []
    for folder, title, summary, modules in SECTIONS:
        for module in modules:
            pages[out / folder / f"{module.split('.')[-1]}.md"] = (
                f"# {module}\n\n```{{eval-rst}}\n.. automodule:: pyunwrap.{module}\n"
                "   :members:\n   :undoc-members:\n   :show-inheritance:\n```\n"
            )
        names = [m.split(".")[-1] for m in modules]
        pages[out / folder / "index.md"] = (
            f"# {title}\n\n{summary}\n\n## Modules\n\n```{{toctree}}\n:maxdepth: 1\n\n"
            + "\n".join(f"{m} <{n}>" for m, n in zip(modules, names))
            + "\n```\n"
        )
        links = ", ".join(f"[`{m}`]({folder}/{n}.md)" for m, n in zip(modules, names))
        rows.append(f"| [{title}]({folder}/index.md) | {links} | {summary} |")

    pages[out / "index.md"] = (
        "# API reference\n\nEvery public module, class and function in pyunwrap, built from the code itself. "
        "Each entry shows its inputs and what it returns. **[source]** opens the code.\n\n"
        "New to the package? Start with the [Python API guide](../reference/python-api.md), "
        "which shows the usual order of calls.\n\n"
        "| Section | Modules | What it holds |\n|---|---|---|\n"
        + "\n".join(rows)
        + "\n\n```{toctree}\n:hidden:\n:maxdepth: 2\n\n"
        + "\n".join(f"{s[0]}/index" for s in SECTIONS)
        + "\n```\n"
    )

    # Write only what changed, so a repeat build does not read every page again.
    for old in set(out.rglob("*.md")) - set(pages):
        old.unlink()
    for path, text in pages.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
    return len(listed)


if __name__ == "__main__":
    print(generate(ROOT / "docs"), "module pages")
