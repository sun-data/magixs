import dataclasses
import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
import magixs


def _trace(
    instrument: magixs.optics.Instrument,
    wavelength: u.Quantity | na.AbstractScalar,
    field: na.AbstractCartesian2dVectorArray,
) -> optika.rays.RayVectorArray:
    """
    Trace a grid of rays which fills the illuminated sector of the telescope
    and return the rays at every surface, in global coordinates.

    Parameters
    ----------
    instrument
        The instrument to trace rays through.
    wavelength
        The wavelengths of the rays.
    field
        The angles of the rays on the sky.
    """
    aperture = instrument.telescope_mirror.primary.aperture
    radius = na.linspace(
        start=aperture.radius_inner,
        stop=aperture.radius_outer,
        axis="radius",
        num=7,
    )[dict(radius=slice(1, ~0))]
    azimuth = na.linspace(
        start=aperture.angle_start,
        stop=aperture.angle_stop,
        axis="azimuth",
        num=9,
    )[dict(azimuth=slice(1, ~0))]
    pupil = na.Cartesian2dVectorArray(
        x=radius * np.cos(azimuth),
        y=radius * np.sin(azimuth),
    )
    system = instrument.system
    rays = system.raytrace(
        wavelength=wavelength,
        field=field,
        pupil=pupil,
        normalized_field=False,
        normalized_pupil=False,
    )
    return rays.outputs


def _area_effective(
    instrument: magixs.optics.Instrument,
    wavelength: u.Quantity | na.AbstractScalar,
) -> u.Quantity | na.AbstractScalar:
    """
    The effective area of an instrument at the center of its field.

    Parameters
    ----------
    instrument
        The instrument to trace rays through.
    wavelength
        The wavelengths of the rays.
    """
    axis = ("pupil_azimuth", "pupil_radius")
    rays = instrument.system.rayfunction_from_pupil_vertices(
        wavelength=wavelength,
        field=na.Cartesian2dVectorArray(0, 0) * u.arcmin,
        pupil=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray(*axis),
            num=32,
        ),
        axis_pupil=axis,
        normalized_field=False,
    )
    rays = rays.outputs
    return (rays.intensity * rays.unvignetted).sum(axis).to(u.cm**2)


def test_design_single() -> None:
    """
    A default grid with one point along every axis must be the center of
    the passband, of the field, and of the pupil, which reaches the sensor.
    """
    instrument = magixs.flights.f1.optics.design(
        num_wavelength=1,
        num_field=1,
        num_pupil=1,
    )
    assert np.all(instrument.wavelength == 15 * u.AA)
    assert np.all(instrument.field == 0)
    assert np.all(instrument.pupil == 0)
    rays = instrument.system.rayfunction_default.outputs
    assert np.all(rays.unvignetted)


@pytest.mark.parametrize(
    argnames="instrument",
    argvalues=[
        magixs.flights.f1.optics.design(),
    ],
)
class TestDesign:

    def test_length(self, instrument: magixs.optics.Instrument):
        """
        Compare the layout to Figure 2 of Champey et al. (2022).
        """
        z_spectrometer = instrument.z_slot + instrument.distance_spectrometer
        distance_sensor = instrument.position_sensor.z - z_spectrometer
        assert np.isclose(instrument.length, 2513 * u.mm, rtol=0.005)
        assert np.isclose(distance_sensor, 645 * u.mm, atol=2 * u.mm)

    def test_exposure(self, instrument: magixs.optics.Instrument):
        """
        The exposure time must reach the sensor of the optical system.
        """
        result = instrument.system.sensor.timedelta_exposure
        assert result == 2 * u.s

    def test_telescope_mirror(self, instrument: magixs.optics.Instrument):
        """
        The design gives only the paraboloid of the telescope, so compare
        the hyperboloid which follows from it, and the radii of the ends of
        both mirrors, to those of the Zemax model.
        """
        mirror = instrument.telescope_mirror
        primary = mirror.primary
        secondary = mirror.secondary
        curvature = 0.8176202027694 / u.mm
        assert np.isclose(np.abs(secondary.sag.radius), 1 / curvature, rtol=1e-8)
        assert np.isclose(secondary.sag.conic, -1.00223999425, rtol=1e-9)
        radius_outer = primary.aperture.radius_outer
        radius_inner = secondary.aperture.radius_inner
        assert np.isclose(radius_outer, 75.0411209 * u.mm, atol=1 * u.nm)
        assert np.isclose(radius_inner, 67.007036 * u.mm, atol=1 * u.nm)

    def test_spectrometer_mirrors(self, instrument: magixs.optics.Instrument):
        """
        The two spectrometer mirrors face each other across a small gap.
        """
        mirror = instrument.spectrometer_mirror
        gap = 2 * (instrument.distance_spectrometer - mirror.distance_max)
        assert gap > 0 * u.mm
        assert gap < mirror.length

    def test_image(self, instrument: magixs.optics.Instrument):
        """
        Every ray from the center of the field must reach the sensor,
        every wavelength must come to a focus,
        and the central wavelength must land on the center of the sensor.
        """
        system = instrument.system
        wavelength_center = instrument.sensor.wavelength_center
        wavelength = na.stack(
            arrays=[6 * u.AA, wavelength_center, 24 * u.AA],
            axis="wavelength",
        )
        rays = _trace(
            instrument=instrument,
            wavelength=wavelength,
            field=na.Cartesian2dVectorArray(0, 0) * u.arcmin,
        )
        assert np.all(rays.unvignetted)

        # the rays start at the entrance of the telescope
        # and never travel backward between surfaces
        z = rays.position.z
        assert np.all(np.diff(z, axis=system.axis_surface) > 0 * u.mm)

        # the beam fits on the ruled area of the grating
        names = [surface.name for surface in system.surfaces_all]
        index = names.index("grating")
        grating = system.surfaces_all[index]
        index_grating = {system.axis_surface: index}
        position_grating = rays.position[index_grating]
        position_grating = grating.transformation.inverse(position_grating)
        assert np.all(position_grating.x > instrument.grating.position_start)
        assert np.all(position_grating.x < instrument.grating.position_stop)

        rays = rays[{system.axis_surface: ~0}]
        position = system.sensor.transformation.inverse(rays.position)
        axis = ("radius", "azimuth")
        width_pixel = instrument.sensor.width_pixel

        # the spots are smaller than a pixel
        assert np.all(position.x.std(axis) < width_pixel)
        assert np.all(position.y.std(axis) < width_pixel)

        # the central wavelength lands on the center of the sensor
        center = position.mean(axis)[dict(wavelength=1)]
        assert np.abs(center.x) < width_pixel
        assert np.abs(center.y) < width_pixel

        # the whole passband fits on the sensor
        width_sensor = system.sensor.num_pixel.x * width_pixel
        assert np.all(np.abs(position.x) < width_sensor / 2)

        # and longer wavelengths land at larger x
        x = position.x.mean(axis)
        assert np.all(np.diff(x, axis="wavelength") > 0 * u.mm)

    def test_plate_scale(self, instrument: magixs.optics.Instrument):
        """
        Compare the plate scale across the dispersion to the 2.8 arcseconds
        per pixel of Champey et al. (2022).
        """
        system = instrument.system
        angle = 5 * u.arcmin
        field = na.Cartesian2dVectorArray(
            x=0 * u.arcmin,
            y=na.linspace(-angle, angle, axis="field", num=2),
        )
        rays = _trace(
            instrument=instrument,
            wavelength=15 * u.AA,
            field=field,
        )
        rays = rays[{system.axis_surface: ~0}]
        position = system.sensor.transformation.inverse(rays.position)
        y = position.y.mean(("radius", "azimuth"))
        separation = np.abs(np.diff(y, axis="field")) / instrument.sensor.width_pixel
        result = (2 * angle / separation).to(u.arcsec)
        assert np.allclose(result, 2.8 * u.arcsec, rtol=0.02)

    def test_dispersion(self, instrument: magixs.optics.Instrument):
        """
        Compare the dispersion to the 10 to 15 milliangstroms per pixel
        measured by Athiray et al. (2021).
        """
        system = instrument.system
        delta = 0.1 * u.AA
        wavelength = 15 * u.AA + na.linspace(-delta, delta, axis="wavelength", num=2)
        rays = _trace(
            instrument=instrument,
            wavelength=wavelength,
            field=na.Cartesian2dVectorArray(0, 0) * u.arcmin,
        )
        rays = rays[{system.axis_surface: ~0}]
        position = system.sensor.transformation.inverse(rays.position)
        x = position.x.mean(("radius", "azimuth"))
        separation = np.diff(x, axis="wavelength") / instrument.sensor.width_pixel
        result = (2 * delta / separation).to(u.mAA)
        assert np.all(result > 10 * u.mAA)
        assert np.all(result < 15 * u.mAA)

    def test_system(self, instrument: magixs.optics.Instrument):
        """
        The default grid, in normalized coordinates, must reach the sensor,
        and nearly all of it must do so from the center of the field,
        since the polar pupil follows the illuminated sector.
        """
        rays = instrument.system.rayfunction_default.outputs
        center = dict(field_x=2, field_y=2)
        axis = ("pupil_azimuth", "pupil_radius")
        fraction = rays.unvignetted[center].mean(axis)
        assert np.all(fraction > 0.8)

    def test_filters(self, instrument: magixs.optics.Instrument):
        """
        The light passes the entrance filter first and the focal plane
        filter last, and each is 10 mm in front of the optic behind it.
        """
        system = instrument.system
        names = [surface.name for surface in system.surfaces]
        assert names[0] == "entrance filter"
        assert names[~0] == "focal plane filter"
        rays = _trace(
            instrument=instrument,
            wavelength=15 * u.AA,
            field=na.Cartesian2dVectorArray(0, 0) * u.arcmin,
        )
        position = rays.position.mean(("radius", "azimuth"))
        position_entrance = position[{system.axis_surface: 1}]
        position_focal_plane = position[{system.axis_surface: ~1}]
        position_sensor = position[{system.axis_surface: ~0}]
        length_primary = instrument.telescope_mirror.length_primary
        distance = (position_sensor - position_focal_plane).length
        assert np.isclose(position_entrance.z, -length_primary - 10 * u.mm)
        assert np.isclose(distance, 10 * u.mm, rtol=1e-3)

    def test_filters_optional(self, instrument: magixs.optics.Instrument):
        """
        Without filters, the rays start at the entrance of the telescope
        and more of the light reaches the sensor.
        """
        bare = dataclasses.replace(
            instrument,
            filter_entrance=None,
            filter_focal_plane=None,
        )
        system = bare.system
        names = [surface.name for surface in system.surfaces]
        assert "entrance filter" not in names
        assert "focal plane filter" not in names
        assert bare.surface_filter_entrance is None
        assert bare.surface_filter_focal_plane is None
        length_primary = bare.telescope_mirror.length_primary
        assert np.all(system.object.transformation.vector.z == -length_primary)
        wavelength = 15 * u.AA
        assert _area_effective(bare, wavelength) > _area_effective(
            instrument, wavelength
        )

    def test_area_effective(self, instrument: magixs.optics.Instrument):
        """
        Compare the effective area at 12.25 Angstroms to the 0.005 square
        centimeters measured by Athiray et al. (2021), who found that the
        mirrors reflect 0.216 of what their coatings should.
        """
        result = 0.216 * _area_effective(instrument, 12.25 * u.AA)
        assert np.isclose(result, 0.005 * u.cm**2, rtol=0.2)

    def test_coatings(self, instrument: magixs.optics.Instrument):
        """
        The light must strike the front of every optic,
        so that the system can be traced once the optics are coated.
        """
        material = optika.materials.MultilayerMirror(
            layers=optika.materials.Layer(
                chemical="Ni",
                thickness=30 * u.nm,
            ),
            substrate=optika.materials.Layer(
                chemical="SiO2",
                thickness=10 * u.mm,
            ),
        )
        instrument = dataclasses.replace(
            instrument,
            telescope_mirror=dataclasses.replace(
                instrument.telescope_mirror,
                material=material,
            ),
            spectrometer_mirror=dataclasses.replace(
                instrument.spectrometer_mirror,
                material=material,
            ),
            grating=dataclasses.replace(
                instrument.grating,
                material=material,
            ),
        )
        rays = _trace(
            instrument=instrument,
            wavelength=15 * u.AA,
            field=na.Cartesian2dVectorArray(0, 0) * u.arcmin,
        )
        rays = rays[{instrument.system.axis_surface: ~0}]
        assert np.all(rays.unvignetted)
        assert np.all(rays.intensity > 0)
        assert np.all(rays.intensity < 1)
