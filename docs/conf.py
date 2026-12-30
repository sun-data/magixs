# Configuration file for the Sphinx documentation builder.
#
# For the full list of options, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys

package_path = os.path.abspath("../")
sys.path.insert(0, package_path)
os.environ["PYTHONPATH"] = os.pathsep.join(
    (package_path, os.environ.get("PYTHONPATH", ""))
)

# -- Project information -----------------------------------------------------

project = "magixs"
copyright = "2026, Roy T. Smart"
author = "Roy T. Smart"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.inheritance_diagram",
    "sphinx.ext.viewcode",
    "sphinxcontrib.bibtex",
    "jupyter_sphinx",
    "nbsphinx",
]
autosummary_generate = True
autosummary_imported_members = True
autosummary_ignore_module_all = False
autodoc_typehints = "description"

# Put a link to download the notebook at the top of each tutorial page.
# nbsphinx copies each notebook, with the outputs from executing it,
# into the build next to its page, so the link is relative to the page.
# The link is raw HTML because nbsphinx turns a reST link to a notebook into
# a link to that notebook's page.
nbsphinx_prolog = r"""
{% set notebook = env.docname.split('/')[-1] + '.ipynb' %}

.. note::

    Download this tutorial as a Jupyter notebook: |notebook|

.. |notebook| raw:: html

    <a href="{{ notebook|e }}" download>{{ notebook|e }}</a>
"""

graphviz_output_format = "png"
inheritance_graph_attrs = dict(rankdir="TB")

templates_path = ["_templates"]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]

# -- Options for HTML output -------------------------------------------------

html_theme = "pydata_sphinx_theme"

html_static_path = ["_static"]

html_theme_options = {
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/sun-data/magixs",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/magixs",
            "icon": "fa-brands fa-python",
        },
    ],
}

# https://github.com/readthedocs/readthedocs.org/issues/2569
master_doc = "index"

bibtex_bibfiles = ["refs.bib"]
bibtex_default_style = "plain"
bibtex_reference_style = "author_year"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
    "astropy": ("https://docs.astropy.org/en/stable/", None),
    "named_arrays": ("https://named-arrays.readthedocs.io/en/stable/", None),
    "msfc_ccd": ("https://msfc-ccd.readthedocs.io/en/stable/", None),
    "optika": ("https://optika.readthedocs.io/en/stable/", None),
}
