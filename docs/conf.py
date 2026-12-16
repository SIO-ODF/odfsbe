# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "odf.sbe"
copyright = "2025, odf.sbe Contributors"
author = "odf.sbe Contributors"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ["myst_nb", "autoapi.extension"]
myst_enable_extensions = ["colon_fence"]

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "jupyter_execute",
    "**.ipynb_checkpoints",
    "Thumbs.db",
    ".DS_Store",
]

# -- Notebooks (myst-nb) -----------------------------------------------------
# https://myst-nb.readthedocs.io/en/latest/computation/execute.html
# Re-run notebooks at build time (cached between builds) so outputs match the current code.
nb_execution_mode = "cache"
nb_execution_timeout = 300
nb_execution_raise_on_error = True
# demo.ipynb reads a local file (test_data/S03C01.hex) that isn't in the repo.
nb_execution_excludepatterns = ["examples/demo.ipynb"]


autoapi_dirs = ["../src/odf"]
# odf is a namespace package (no odf/__init__.py), so pages show as odf.sbe
autoapi_python_use_implicit_namespaces = True
autoapi_ignore = ["*/tests/*"]
# autoapi's own index skips namespace packages, so index.md links odf.sbe directly
autoapi_add_toctree_entry = False

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
