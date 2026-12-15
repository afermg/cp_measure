"""Sphinx configuration for the cp_measure docs site."""

from datetime import datetime
from importlib.metadata import metadata

info = metadata("cp_measure")
project = info["Name"]
author = info["Author"] or "Alan Munoz"
copyright = f"{datetime.now():%Y}, {author}"
release = version = info["Version"]

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_autodoc_typehints",
]

autosummary_generate = True
autodoc_member_order = "bysource"
napoleon_numpy_docstring = True
myst_heading_anchors = 3
myst_enable_extensions = ["colon_fence", "deflist"]
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}
# measurement-*.md move into the site pages in later commits.
exclude_patterns = ["_build", "releases", "measurement-*.md", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_book_theme"
html_title = project
html_logo = "../logos/cpm.svg"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_theme_options = {
    "repository_url": "https://github.com/afermg/cp_measure",
    "use_repository_button": True,
    "path_to_docs": "docs/",
}
