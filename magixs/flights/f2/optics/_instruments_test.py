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


def test_system_invalid() -> None:
    """
    An instrument with no field stop, or with a slot in front of which the
    grating would be, must be rejected instead of traced.
    """
    f1 = magixs.flights.f1.optics.design()
    f2 = magixs.flights.f2.optics.design()
    with pytest.raises(ValueError, match="no field stop"):
        dataclasses.replace(f2, field_half_width=None).system
    with pytest.raises(ValueError, match="must have spectrometer mirrors"):
        dataclasses.replace(f1, spectrometer_mirror=None).system


@pytest.mark.parametrize(
    argnames="instrument",
    argvalues=[
        magixs.flights.f2.optics.design(),
    ],
)
class TestDesign:

    def test_layout(self, instrument: magixs.optics.Instrument):
        """
        The telescope feeds the grating directly, from the side of the axis
        which the grating is on, and the instrument is shorter than that of
        the first flight by the 1304.574 mm of the Zemax model.
        """
        f1 = magixs.flights.f1.optics.design()
        assert instrument.surface_slot is None
        assert instrument.surface_spectrometer_entrance is None
        assert instrument.surface_spectrometer_mirror_1 is None
        assert instrument.surface_spectrometer_mirror_2 is None
        assert not f1.surface_object.is_field_stop

        names = [surface.name for surface in instrument.system.surfaces]
        assert names == [
            "entrance filter",
            "paraboloid",
            "hyperboloid",
            "grating",
            "focal plane filter",
        ]
        assert instrument.system.object.is_field_stop

        mirror = instrument.telescope_mirror
        angle = (mirror.angle_start + mirror.angle_stop) / 2
        assert np.isclose(angle, 180 * u.deg)
        assert instrument.position_grating.x < 0 * u.mm
        assert instrument.z_focus == instrument.z_slot
        assert np.isclose(instrument.angle_grating, f1.angle_grating)

        difference = f1.length - instrument.length
        assert np.isclose(difference, 1304.574 * u.mm, atol=1 * u.mm)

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
        The plate scale across the dispersion is that of the first flight,
        the 2.8 arcseconds per pixel of Champey et al. (2022).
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
        The dispersion is that of the first flight, the 10 to 15
        milliangstroms per pixel measured by Athiray et al. (2021).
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

    def test_area_effective(self, instrument: magixs.optics.Instrument):
        """
        Compare the effective area at 12.25 Angstroms to the 0.021 square
        centimeters predicted by Champey et al. (2023), with the telescope
        mirror reflecting the 0.4 of what its coating should which
        Athiray et al. (2021) measured on the first flight.
        """
        result = 0.4 * _area_effective(instrument, 12.25 * u.AA)
        assert np.isclose(result, 0.021 * u.cm**2, rtol=0.25)

    def test_plate_scale_system(self, instrument: magixs.optics.Instrument):
        """
        The field stop must be narrow enough along the dispersion for the
        plate scale of the whole field to be close to that of its center.
        """
        result = instrument.system.plate_scale()
        assert np.all(result.x > 4 * u.arcsec / u.pix)
        assert np.all(result.x < 10 * u.arcsec / u.pix)
        assert np.allclose(result.y, 2.8 * u.arcsec / u.pix, rtol=0.05)
