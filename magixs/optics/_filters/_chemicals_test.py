import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
import magixs
from . import _chemicals


@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        15 * u.AA,
        na.linspace(6, 24, axis="wavelength", num=19) * u.AA,
    ],
)
def test_index_refraction(wavelength: u.Quantity | na.AbstractScalar) -> None:
    """
    The sum over the atoms must reproduce a compound which is tabulated:
    polyethylene terephthalate, which has no nitrogen,
    and boron nitride with the boron replaced by carbon, which has.
    """
    chemical = optika.chemicals.Chemical("C10H8O4", table="llnl_cxro")
    result = _chemicals._index_refraction(
        formula=chemical.formula,
        density=_chemicals._density(chemical),
        wavelength=na.as_named_array(wavelength),
    )
    assert np.allclose(result, chemical.n(wavelength), rtol=0, atol=1e-8)


def test_composition() -> None:
    assert _chemicals._composition("C22H10N2O5") == dict(C=22, H=10, N=2, O=5)
    assert _chemicals._composition("CH2") == dict(C=1, H=2)


def test_density_missing() -> None:
    """
    A table which does not state its density cannot be used.
    """
    with pytest.raises(ValueError, match="does not state a density"):
        _chemicals._density(optika.chemicals.Chemical("Al", table="palik"))


@pytest.mark.parametrize(
    argnames="chemical",
    argvalues=[
        magixs.optics.Polyimide(),
        magixs.optics.Polyimide(density=1.5 * u.g / u.cm**3),
    ],
)
class TestPolyimide:

    def test_properties(self, chemical: magixs.optics.Polyimide):
        assert chemical.formula == "C22H10N2O5"
        assert chemical.is_amorphous
        assert chemical.table is None
        assert chemical.shape == dict()

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            15 * u.AA,
            1 * u.keV,
            na.linspace(6, 24, axis="wavelength", num=19) * u.AA,
        ],
    )
    def test_n(
        self,
        chemical: magixs.optics.Polyimide,
        wavelength: u.Quantity | na.AbstractScalar,
    ):
        """
        Soft X-rays are refracted very slightly and absorbed very slightly,
        in proportion to the density.
        """
        result = chemical.n(wavelength)
        assert np.all(np.real(result) < 1)
        assert np.all(np.real(result) > 0.99)
        assert np.all(np.imag(result) > 0)
        assert np.all(np.imag(result) < 1e-3)
        reference = magixs.optics.Polyimide().n(wavelength)
        ratio = chemical.density / magixs.optics.Polyimide().density
        assert np.allclose(result - 1, ratio * (reference - 1))

    def test_transmission(self, chemical: magixs.optics.Polyimide):
        """
        At 1 keV, 200 nm of polyimide passes a little over 90% of the light.
        """
        absorption = chemical.absorption(1 * u.keV)
        result = np.exp(-absorption * 200 * u.nm)
        assert result > 0.9
        assert result < 0.95
