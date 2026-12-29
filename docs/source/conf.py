import matplotlib

matplotlib.use("Agg")
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath("../../src"))

# Prefer a bundled pandoc binary (from the optional pypandoc-binary package)
# when no system pandoc is on PATH, so `uv run sphinx-build` works locally.
try:
    import pypandoc

    _pandoc = Path(pypandoc.get_pandoc_path())
    if _pandoc.is_file():
        os.environ["PATH"] = (
            str(_pandoc.parent) + os.pathsep + os.environ.get("PATH", "")
        )
except Exception:
    pass
# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "vangja"
author = "Jovan Krajevski, Biljana Tojtovska Ribarski"
try:
    from importlib.metadata import version as _pkg_version

    release = _pkg_version("vangja")
except Exception:
    release = "0.2.4"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",  # Generates docs from docstrings
    "sphinx.ext.napoleon",  # Supports Google/NumPy style docstrings
    "sphinx.ext.viewcode",  # Links to source code
    "sphinx.ext.intersphinx",  # Links to other projects' docs
    "sphinx.ext.autosummary",  # Generate summary tables
    "myst_parser",  # Parses Markdown (README.md)
    "nbsphinx",  # Parses Jupyter Notebooks
]

# Add support for both .rst and .md files
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

templates_path = []
exclude_patterns = []

# -- Options for autodoc -----------------------------------------------------
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "special-members": "__init__",
    "undoc-members": True,
    "show-inheritance": True,
}
# Inherited component attributes are documented on the base class once.
autodoc_inherit_docstrings = False

# Don't show the full module path in class names
add_module_names = False

# Napoleon settings for NumPy-style docstrings
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = True

# Intersphinx mapping
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "pymc": ("https://www.pymc.io/projects/docs/en/stable/", None),
    "arviz": ("https://python.arviz.org/en/stable/", None),
}

# -- Options for nbsphinx ----------------------------------------------------
nbsphinx_execute = "never"  # Don't execute notebooks during build
nbsphinx_allow_errors = True  # Don't fail on notebook errors

nbsphinx_execute_arguments = [
    "--InlineBackend.figure_formats={'svg', 'pdf'}",
]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_book_theme"
html_static_path = []

html_theme_options = {
    "repository_url": "https://github.com/jovan-krajevski/vangja",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "path_to_docs": "docs/source",
    "show_navbar_depth": 2,
}
