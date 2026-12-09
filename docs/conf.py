"""Sphinx configuration for LinkCell documentation (Org-mode -> RST -> Shibuya)."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

ROOT = Path(os.environ.get("LINKCELL_ROOT", Path(__file__).resolve().parents[1]))
_cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))

project = "LinkCell"
author = "d-SEAMS developers"
copyright = "d-SEAMS developers"
version = _cargo["package"]["version"]
release = version

extensions = [
    "sphinx_copybutton",
]
source_suffix = {
    ".rst": "restructuredtext",
}
exclude_patterns = ["_build", "orgmode", "assets"]
root_doc = "index"

html_theme = "shibuya"
html_title = "LinkCell"
html_baseurl = "https://linkcell.dseams.info/"
html_static_path = ["_static"]
html_favicon = "_static/dseams/favicon.ico"
html_css_files = [
    "dseams/dseams-tokens.css",
    "dseams/dseams-family.css",
    "dseams/dseams-shibuya.css",
]
html_theme_options = {
    "github_url": "https://github.com/d-SEAMS/linkcell",
    "accent_color": "blue",
    "dark_code": True,
    "show_ai_links": False,
    "globaltoc_expand_depth": 1,
    "toctree_collapse": True,
    "toctree_maxdepth": 3,
    "toctree_titles_only": True,
    "nav_links": [
        {"title": "Tutorials", "url": "tutorials/two-points"},
        {"title": "How-to", "url": "how-to/embed-c"},
        {"title": "Reference", "url": "reference/c-api"},
        {"title": "Explanation", "url": "explanation/mic-and-cells"},
        {"title": "Rust API", "url": "https://linkcell.dseams.info/api/linkcell/", "external": True},
    ],
}
html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
    ],
}
templates_path = ["_templates"]
html_show_sourcelink = False
