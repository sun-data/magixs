import dataclasses
import re
import astropy.units as u
import named_arrays as na
import optika

__all__ = [
    "Polyimide",
]

_atomic_weight = dict(
    H=1.008,
    B=10.81,
    C=12.011,
    N=14.007,
    O=15.999,
)
"""The standard atomic weight of each element used in this module."""


def _composition(formula: str) -> dict[str, int]:
    """
    The number of atoms of each element in a chemical formula.

    Parameters
    ----------
    formula
        A chemical formula without parentheses, such as ``"C22H10N2O5"``.
    """
    result = {}
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        result[element] = result.get(element, 0) + int(count or 1)
    return result


def _weight(composition: dict[str, int]) -> float:
    """
    The weight of one formula unit in atomic mass units.

    Parameters
    ----------
    composition
        The number of atoms of each element in the formula unit.
    """
    return sum(_atomic_weight[e] * composition[e] for e in composition)


def _density(chemical: optika.chemicals.Chemical) -> u.Quantity:
    """
    The density at which the optical constants of a chemical were tabulated,
    read from the header of its table.

    Parameters
    ----------
    chemical
        A chemical whose table states its density.
    """
    with open(chemical.file_nk.ndarray.item()) as f:
        for line in f:
            match = re.search(r"Density\s*=\s*([\d.]+)\s*g/cm3", line)
            if match:
                return float(match.group(1)) * u.g / u.cm**3
    raise ValueError(f"the table of {chemical.formula} does not state a density.")


def _refractivity_molar(
    formula: str,
    wavelength: u.Quantity | na.AbstractScalar,
    is_amorphous: bool = False,
) -> na.AbstractScalar:
    """
    The complex refractivity, :math:`n - 1`, of a tabulated chemical,
    divided by the number of its formula units in a unit volume.

    Parameters
    ----------
    formula
        The formula of a chemical tabulated from atomic scattering factors.
    wavelength
        The wavelength of the light in vacuum.
    is_amorphous
        Whether the tabulated chemical is amorphous.
    """
    chemical = optika.chemicals.Chemical(
        formula=formula,
        is_amorphous=is_amorphous,
        table="llnl_cxro",
    )
    weight = _weight(_composition(formula)) * u.g / u.mol
    return (chemical.n(wavelength) - 1) * weight / _density(chemical)


def _refractivity_atomic(
    wavelength: u.Quantity | na.AbstractScalar,
) -> dict[str, na.AbstractScalar]:
    """
    The complex refractivity, :math:`n - 1`, which each of the elements of
    an organic compound contributes, divided by the number of its atoms in a
    unit volume.

    For soft X-rays the refractivity of a compound is the sum of the
    refractivities of its atoms, so the contribution of an element is the
    difference between two tabulated chemicals which differ only by that
    element.

    Parameters
    ----------
    wavelength
        The wavelength of the light in vacuum.
    """
    carbon = _refractivity_molar("C", wavelength, is_amorphous=True)
    hydrogen = (_refractivity_molar("CH2", wavelength) - carbon) / 2
    oxygen = _refractivity_molar("H2O", wavelength) - 2 * hydrogen
    boron = _refractivity_molar("B", wavelength)
    nitrogen = _refractivity_molar("BN", wavelength) - boron
    return dict(
        H=hydrogen,
        C=carbon,
        N=nitrogen,
        O=oxygen,
    )


def _index_refraction(
    formula: str,
    density: u.Quantity | na.AbstractScalar,
    wavelength: u.Quantity | na.AbstractScalar,
) -> na.AbstractScalar:
    """
    The complex index of refraction of a compound of hydrogen, carbon,
    nitrogen and oxygen, for soft X-rays.

    Parameters
    ----------
    formula
        The formula of the compound.
    density
        The density of the compound.
    wavelength
        The wavelength of the light in vacuum.
    """
    composition = _composition(formula)
    refractivity = _refractivity_atomic(wavelength)
    result = 0
    for element in composition:
        result = result + composition[element] * refractivity[element]
    weight = _weight(composition) * u.g / u.mol
    result = result * density / weight
    return 1 + result.to(u.dimensionless_unscaled).value


@dataclasses.dataclass(eq=False, repr=False)
class Polyimide(
    optika.chemicals.AbstractChemical,
):
    r"""
    The optical constants of polyimide for soft X-rays.

    Polyimide, :math:`\text{C}_{22}\text{H}_{10}\text{N}_2\text{O}_5`,
    is the plastic film which supports the focal plane filter.
    It is not among the chemicals tabulated by :cite:t:`Windt1998`,
    so its index of refraction is the sum of the contributions of its
    atoms, each taken from the chemicals which are tabulated.
    This is how the tables themselves were computed from atomic scattering
    factors, and it holds only for soft X-rays, at wavelengths shorter
    than about 100 Angstroms and away from absorption edges.

    Examples
    --------

    Plot the transmission of a 200 nm film of polyimide.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import magixs

        chemical = magixs.optics.Polyimide()

        wavelength = na.linspace(6, 24, axis="wavelength", num=181) * u.AA

        thickness = 200 * u.nm
        transmission = np.exp(-chemical.absorption(wavelength) * thickness)

        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots(constrained_layout=True)
            na.plt.plot(wavelength, transmission, ax=ax)
            ax.set_xlabel(f"wavelength ({ax.get_xlabel()})")
            ax.set_ylabel("transmission")
    """

    density: u.Quantity | na.AbstractScalar = 1.43 * u.g / u.cm**3
    """
    The density of the film.
    """

    @property
    def formula(self) -> str:
        return "C22H10N2O5"

    @property
    def is_amorphous(self) -> bool:
        return True

    @property
    def table(self) -> None:
        return None

    @property
    def shape(self) -> dict[str, int]:
        return optika.shape(self.density)

    def n(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
    ) -> na.AbstractScalar:
        wavelength = na.as_named_array(wavelength)
        return _index_refraction(
            formula=self.formula,
            density=self.density,
            wavelength=wavelength.to(u.AA, equivalencies=u.spectral()),
        )
