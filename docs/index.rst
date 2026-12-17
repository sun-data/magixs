Introduction
============

The Marshall Grazing Incidence X-ray Spectrometer (MaGIXS) is a sounding
rocket experiment led by the NASA Marshall Space Flight Center which captures
spatially resolved spectra of the solar corona in soft X-rays,
from 6 to 24 Angstroms.

This Python package models the optical system of MaGIXS using :mod:`optika`
and :mod:`named_arrays`.
It is built from the published descriptions of the instrument and from the
Zemax model of its optical design,
and it is not a product of the MaGIXS team.

The instrument has flown twice, and there is a model of each flight:
:func:`magixs.flights.f1.optics.design` for the flight of 2021 July 30,
which imaged a slot through a pair of spectrometer mirrors,
and :func:`magixs.flights.f2.optics.design` for the flight of 2024 July 16,
in which the telescope fed the grating directly.

Installation
============

This package is available on PyPI and can be installed using pip.

.. code-block::

    pip install magixs

API Reference
=============

.. autosummary::
    :toctree: _autosummary
    :template: module_custom.rst
    :recursive:

    magixs


Citation
========

If you use :mod:`magixs` in your research, please cite it.
The citation metadata is kept in
`CITATION.cff <https://github.com/sun-data/magixs/blob/main/CITATION.cff>`_,
which the "Cite this repository" button on the
`GitHub page <https://github.com/sun-data/magixs>`_
can export as BibTeX or APA.
Please include the version of :mod:`magixs` that you used,
which is given by ``importlib.metadata.version("magixs")``.

.. code-block:: bibtex

    @software{magixs,
      author = {Smart, Roy T.},
      title = {magixs},
      version = {X.Y.Z},
      url = {https://github.com/sun-data/magixs},
    }

References
==========

.. bibliography::

|


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
