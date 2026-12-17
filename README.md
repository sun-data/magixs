# magixs

[![tests](https://github.com/sun-data/magixs/actions/workflows/tests.yml/badge.svg)](https://github.com/sun-data/magixs/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/sun-data/magixs/graph/badge.svg)](https://codecov.io/gh/sun-data/magixs)
[![Black](https://github.com/sun-data/magixs/actions/workflows/black.yml/badge.svg)](https://github.com/sun-data/magixs/actions/workflows/black.yml)
[![Ruff](https://github.com/sun-data/magixs/actions/workflows/ruff.yml/badge.svg)](https://github.com/sun-data/magixs/actions/workflows/ruff.yml)
[![Documentation Status](https://readthedocs.org/projects/magixs/badge/?version=latest)](https://magixs.readthedocs.io/en/latest/?badge=latest)
[![PyPI version](https://badge.fury.io/py/magixs.svg)](https://badge.fury.io/py/magixs)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25314338.svg)](https://doi.org/10.5281/zenodo.25314338)

A Python library for modeling the Marshall Grazing Incidence X-ray
Spectrometer (MaGIXS), a sounding rocket experiment led by the
NASA Marshall Space Flight Center which captures spatially resolved spectra
of the solar corona in soft X-rays, from 6 to 24 Å.

The optical system is modeled using [`optika`](https://optika.readthedocs.io)
and [`named-arrays`](https://named-arrays.readthedocs.io).
It is built from the published descriptions of the instrument and from the
Zemax model of its optical design.

The instrument has flown twice, and there is a model of each flight:

- [`magixs.flights.f1.optics.design()`](https://magixs.readthedocs.io/en/latest/_autosummary/magixs.flights.f1.optics.design.html),
  the flight of 2021 July 30,
  which imaged a slot through a pair of spectrometer mirrors.
- [`magixs.flights.f2.optics.design()`](https://magixs.readthedocs.io/en/latest/_autosummary/magixs.flights.f2.optics.design.html),
  the flight of 2024 July 16,
  in which the telescope fed the grating directly.

This package is not a product of the MaGIXS team.

More information is available in the [documentation](https://magixs.readthedocs.io/en/latest/).

## Installation

`magixs` is available on PyPI and can be installed using pip:

```shell
pip install magixs
```

## Citation

If you use magixs in your research, please cite it.
The citation metadata is kept in [`CITATION.cff`](https://github.com/sun-data/magixs/blob/main/CITATION.cff),
which the "Cite this repository" button on GitHub can export as BibTeX or APA.

Every release of magixs is archived on Zenodo with its own DOI.
The concept DOI, [10.5281/zenodo.25314338](https://doi.org/10.5281/zenodo.25314338),
always resolves to the latest version,
and the Zenodo page lists the DOI of every version.
Please include the version of magixs that you used,
which is given by `importlib.metadata.version("magixs")`.
The BibTeX entry below uses the concept DOI.
To cite a specific version instead,
replace `doi` with the DOI of that version.

```bibtex
@software{magixs,
  author = {Smart, Roy T.},
  title = {magixs},
  version = {X.Y.Z},
  doi = {10.5281/zenodo.25314338},
  url = {https://github.com/sun-data/magixs},
}
```
