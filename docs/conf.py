"""Sphinx configuration for pyunwrap. Same theme and style as the pygeofetch documentation."""

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "tools"))

project = "pyunwrap"
copyright = "2026, Samuel Appiah Kubi"
author = "Samuel Appiah Kubi"
release = re.search(
    r'^version = "([^"]+)"', (HERE.parent / "pyproject.toml").read_text(encoding="utf-8"), re.M
).group(1)
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "myst_parser",
    "sphinx_design",
    "sphinx_reredirects",
]

myst_enable_extensions = ["colon_fence", "deflist", "fieldlist"]
# Headings up to h4 get anchors, so links like `page.md#some-heading` resolve.
myst_heading_anchors = 4

# Copy buttons on code, not on the output of the notebook-style examples
copybutton_selector = "div:not(.gf-out):not(.gf-print) > div.highlight > pre"

# autodoc imports the real package. Everything heavy is mocked; numpy and scipy are really there.
autodoc_mock_imports = [
    "asf_search",
    "folium",
    "geopandas",
    "h5py",
    "huggingface_hub",
    "hyp3_sdk",
    "jinja2",
    "leafmap",
    "matplotlib",
    "onnx",
    "onnxconverter_common",
    "onnxruntime",
    "openvino",
    "pandas",
    "plotly",
    "pygeofetch",
    "pyproj",
    "pyvista",
    "rasterio",
    "safetensors",
    "shap",
    "skimage",
    "sklearn",
    "snaphu",
    "torch",
    "torchvision",
    "tqdm",
]
# The same short name (size, looks) is an attribute of several classes.
suppress_warnings = ["ref.python"]
toc_object_entries_show_parents = "hide"
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_format = "short"
autodoc_preserve_defaults = True
viewcode_follow_imported_members = False  # link each object to the page of its own module
napoleon_use_rtype = True
napoleon_use_ivar = True

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = {".md": "markdown"}
master_doc = "index"

html_theme = "sphinx_book_theme"
html_title = "pyunwrap"
html_favicon = "_static/favicon-64.png"
html_theme_options = {
    "repository_url": "https://github.com/EOCoreINT/pyunwrap",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_download_button": True,
    "use_fullscreen_button": True,
    "show_toc_level": 2,
    "max_navbar_depth": 2,
    "navbar_persistent": [],  # search is already in the sidebar
    "logo": {
        "image_light": "_static/img/pyunwrap-light.svg",
        "image_dark": "_static/img/pyunwrap-dark.svg",
        "alt_text": "pyunwrap documentation home",
    },
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["gf.js"]

# Pages that moved when the documentation was rebuilt. Old addresses keep working.
redirects = {
    "installation": "getting-started/installation.html",
    "quickstart": "getting-started/quickstart.html",
    "architecture": "how-it-works/architecture.html",
    "experiments": "results/first-generation.html",
    "tutorials/index": "../results/notebooks.html",
    "changelog": "project/changelog.html",
    "contributing": "project/contributing.html",
    "api/analytics": "index.html",
    "api/data": "index.html",
    "api/inference": "index.html",
    "api/models": "index.html",
    "api/synthetic": "index.html",
    "api/training": "index.html",
    "api/utils": "index.html",
    "api/visualization": "index.html",
}


def setup(app):
    from docstring_format import process
    from gen_api_pages import generate

    app.connect("builder-inited", lambda app: generate(Path(app.srcdir)))
    app.connect("autodoc-process-docstring", process, priority=100)
