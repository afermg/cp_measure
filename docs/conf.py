"""Sphinx configuration for the cp_measure docs site, on the shared scverse theme."""

import os
from datetime import datetime
from importlib.metadata import metadata

info = metadata("cp_measure")
project = info["Name"]
author = info["Author"] or "Alan Munoz"
copyright = f"{datetime.now():%Y}, {author}"
release = version = info["Version"]
source_repository = "https://github.com/afermg/cp_measure"

extensions = ["scverse_doc", "sphinx_autodoc_typehints"]
intersphinx_timeout = 60

napoleon_google_docstring = False
napoleon_numpy_docstring = True
myst_heading_anchors = 3
# The measurement functions' docstrings name this private helper, which has no page.
nitpick_ignore = [("py:func", "cp_measure._sanitize.sanitize")]
# measurement-notes.md holds contributor notes, linked from the site on GitHub.
exclude_patterns = [
    "_build",
    "releases",
    "measurement-*.md",
    "Thumbs.db",
    ".DS_Store",
    "**.ipynb_checkpoints",
]

html_static_path = ["_static"]
html_logo = "../logos/cpm.svg"
# The logo's dark blue and orange.
html_theme_options = {
    "accent": "#09719d",
    "secondary_accent": "#fcaf38",
    "show_ecosystem_dropdown": False,
}
html_show_sphinx = False
html_favicon = "_static/favicon.png"

# Link previews (Slack, Mastodon, ...): absolute URLs, so a PR build points at itself.
ogp_site_url = os.environ.get(
    "READTHEDOCS_CANONICAL_URL", "https://cp-measure.readthedocs.io/en/latest/"
)
ogp_image = "_static/social_card.png"
ogp_image_alt = "cp_measure logo"
ogp_custom_meta_tags = ['<meta name="twitter:card" content="summary" />']
