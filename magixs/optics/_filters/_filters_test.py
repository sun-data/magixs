import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
import magixs


@pytest.mark.parametrize(
    argnames="filter",
    argvalues=[
        magixs.optics.Filter(),
        magixs.optics.Filter(
            material=optika.materials.MultilayerFilm(
                layers=[
                    optika.materials.Layer(
                        chemical="Al",
                        thickness=150 * u.nm,
                    ),
                    optika.materials.Layer(
                        chemical=magixs.optics.Polyimide(),
                        thickness=200 * u.nm,
                    ),
                ],
            ),
            distance=10 * u.mm,
        ),
    ],
)
class TestFilter:

    def test_surface(self, filter: magixs.optics.Filter):
        result = filter.surface
        assert isinstance(result, optika.surfaces.Surface)
        if filter.material is None:
            assert isinstance(result.material, optika.materials.Vacuum)
        else:
            assert result.material is filter.material
        assert result.aperture is None

    def test_transmission(self, filter: magixs.optics.Filter):
        """
        A filter with a material absorbs some of the light and not all,
        and one without passes all of it.
        """
        material = filter.surface.material
        rays = optika.rays.RayVectorArray(
            wavelength=na.linspace(6, 24, axis="wavelength", num=7) * u.AA,
            direction=na.Cartesian3dVectorArray(0, 0, 1),
        )
        result = material.efficiency(
            rays=rays,
            normal=na.Cartesian3dVectorArray(0, 0, -1),
        )
        if filter.material is None:
            assert np.all(result == 1)
        else:
            assert np.all(result > 0.5)
            assert np.all(result < 1)
