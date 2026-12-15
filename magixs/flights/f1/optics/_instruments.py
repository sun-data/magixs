import astropy.units as u
import numpy as np
import named_arrays as na
import magixs

__all__ = [
    "design",
]


def _coefficients_spacing() -> dict[int, u.Quantity]:
    """
    The polynomial which gives the ruling spacing along the grating.

    The Zemax model of the instrument gives the spacing as a quartic in the
    position along the grating, which reproduces the four ruling periods
    tabulated by :cite:t:`Champey2022` (their Table 4).
    The Zemax model measures the position toward the upstream end of the
    grating and this package measures it toward the downstream end,
    so the sign of the odd coefficients is reversed.
    """
    coefficients = [
        (1 / 2.1) * u.um,
        1.97553109145e-3 * u.um / u.mm,
        2.104850113814e-6 * u.um / u.mm**2,
        1.751041711764e-9 * u.um / u.mm**3,
        -5.58562373838e-11 * u.um / u.mm**4,
    ]
    return {
        power: (-1) ** power * coefficient
        for power, coefficient in enumerate(coefficients)
    }


def _grid(
    start: float | u.Quantity,
    stop: float | u.Quantity,
    axis: str,
    num: int,
) -> na.AbstractScalar:
    """
    A grid of evenly spaced points which includes both ends of an interval,
    or the middle of the interval if there is only one point.

    Parameters
    ----------
    start
        The start of the interval.
    stop
        The end of the interval.
    axis
        The name of the axis of the grid.
    num
        The number of points in the grid.
    """
    if num == 1:
        center = (start + stop) / 2
        return na.linspace(center, center, axis=axis, num=num)
    return na.linspace(start, stop, axis=axis, num=num)


def design(
    num_wavelength: int = 5,
    num_field: int = 5,
    num_pupil: int = 21,
) -> magixs.optics.Instrument:
    """
    The optical design of the instrument for the first flight, with perfect
    mirrors and a perfect grating.

    The figure and the position of every optic are those of the Zemax model
    of the instrument, with two exceptions.
    The Zemax model has a slit at the focus of the telescope and a circular
    entrance pupil, neither of which flew,
    so the size of the slot and the width of the illuminated sector of the
    telescope are those published by :cite:t:`Champey2022`.

    The exposure time is the 2 second cadence of the flight,
    since the sensor was read out in frame-transfer mode with no gap
    between the images :cite:p:`Savage2023`.

    Parameters
    ----------
    num_wavelength
        The number of wavelengths in the default grid.
        If one, it is the middle of the passband.
    num_field
        The number of field positions along each axis of the default grid.
        If one, it is the center of the field.
    num_pupil
        The number of pupil positions around the azimuth and along the
        radius of the default grid.
        If one, it is the center of the illuminated sector.

    Examples
    --------

    Plot the layout of the instrument in the plane of the dispersion,
    with the rays from the center of the field at three wavelengths.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.visualization
        import magixs

        instrument = magixs.flights.f1.optics.design(
            num_wavelength=3,
            num_field=1,
            num_pupil=5,
        )

        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots(figsize=(9, 3), constrained_layout=True)
            instrument.system.plot(
                ax=ax,
                components=("z", "x"),
                color="black",
                kwargs_rays=dict(
                    color="tab:blue",
                    linewidth=0.5,
                ),
            )
    """
    # The paraboloid of the telescope is given by the curvature of its vertex
    # and the hyperboloid is the one which is confocal with it,
    # so the grazing angle at the plane where they meet fixes the focal length.
    curvature_telescope = 0.8185354228071 / u.mm
    radius_telescope = 73.061366 * u.mm
    angle_telescope = np.arctan(1 / (curvature_telescope * radius_telescope))
    focal_length = radius_telescope / np.tan(4 * angle_telescope)
    width_sector = 34 * u.deg

    # The spectrometer mirrors are given by the curvature of their vertex
    # and the radii of their ends, which fixes their length.
    # The vertex of each is behind its focus by its own focal length.
    curvature_spectrometer = 0.7254817753227345 / u.mm
    radius_spectrometer_min = 39.39 * u.mm
    radius_spectrometer_max = 41.74 * u.mm
    length_spectrometer = (
        (np.square(radius_spectrometer_max) - np.square(radius_spectrometer_min))
        * curvature_spectrometer
        / 2
    )
    distance_vertex = 652.58 * u.mm
    distance_spectrometer = distance_vertex - 1 / (2 * curvature_spectrometer)

    # The origin of the grating is given by its distance from the vertex of
    # the second spectrometer mirror and from the axis,
    # and its surface by its inclination to the axis.
    # The focus of that mirror is in front of its vertex by its focal length.
    coefficients_spacing = _coefficients_spacing()
    distance_grating = 479.8960739504 * u.mm - 1 / (2 * curvature_spectrometer)
    offset_grating = 31.97628008202 * u.mm
    inclination_grating = (90 - 84.10918499306) * u.deg
    angle_central = np.arctan2(offset_grating, distance_grating)
    angle_grazing = inclination_grating - angle_central

    # The sensor is perpendicular to the line from the origin of the grating
    # to its center, which fixes the wavelength that lands there.
    angle_sensor = (90 - 85.1680524805) * u.deg
    wavelength_center = coefficients_spacing[0] * (
        np.cos(angle_grazing) - np.cos(angle_sensor)
    )

    return magixs.optics.Instrument(
        telescope_mirror=magixs.optics.TelescopeMirror(
            focal_length=focal_length.to(u.mm),
            radius=radius_telescope,
            length_primary=120 * u.mm,
            length_secondary=120 * u.mm,
            angle_start=-width_sector / 2,
            angle_stop=width_sector / 2,
        ),
        slot=magixs.optics.Slot(
            half_width=na.Cartesian2dVectorArray(3.84, 10.6) * u.mm / 2,
        ),
        spectrometer_mirror=magixs.optics.SpectrometerMirror(
            radius_min=radius_spectrometer_min,
            radius_max=radius_spectrometer_max,
            length=length_spectrometer.to(u.mm),
        ),
        grating=magixs.optics.Grating(
            coefficients_spacing=coefficients_spacing,
            diffraction_order=1,
            position_start=-32 * u.mm,
            position_stop=41 * u.mm,
            width=25 * u.mm,
            angle_grazing=angle_grazing.to(u.deg),
            distance=distance_grating.to(u.mm),
            offset=offset_grating,
        ),
        sensor=magixs.optics.Sensor(
            wavelength_center=wavelength_center.to(u.AA),
            distance=480.1883704296 * u.mm,
            timedelta_exposure=2 * u.s,
        ),
        distance_spectrometer=distance_spectrometer.to(u.mm),
        wavelength=_grid(6 * u.AA, 24 * u.AA, axis="wavelength", num=num_wavelength),
        field=na.Cartesian2dVectorArray(
            x=_grid(-1, 1, axis="field_x", num=num_field),
            y=_grid(-1, 1, axis="field_y", num=num_field),
        ),
        pupil=na.Cartesian2dVectorArray(
            x=_grid(-1, 1, axis="pupil_azimuth", num=num_pupil),
            y=_grid(-1, 1, axis="pupil_radius", num=num_pupil),
        ),
    )
