import dataclasses
import astropy.units as u
import numpy as np
import named_arrays as na
import magixs

__all__ = [
    "design",
]


def design(
    num_wavelength: int = 5,
    num_field: int = 5,
    num_pupil: int = 21,
) -> magixs.optics.Instrument:
    """
    The optical design of the instrument for the second flight.

    The second flight reused the telescope mirror and the grating of the
    first flight, with a new sensor of the same design,
    and it had neither a slot nor spectrometer mirrors:
    the grating is in the converging beam of the telescope,
    as far from the focus of the telescope as it was from the focus of the
    second spectrometer mirror on the first flight.
    Without the spectrometer mirrors the beam does not cross the axis before
    it reaches the grating,
    so the illuminated sector of the telescope is on the opposite side of the
    axis.

    The position of every optic is that of the Zemax model of the instrument.
    The illuminated sector of the telescope is the widest part of the
    entrance aperture of the Zemax model, a circle centered on the mirror.

    The exposure time is that of the first flight,
    since no published value for the second flight was found.
    The coating of the telescope mirror, the efficiency of the grating and
    both filters are also those of the first flight,
    see :func:`magixs.flights.f1.optics.design`,
    since nothing published says that the filters were changed.

    With no slot, the field of view is limited across the dispersion by the
    height of the sensor and along the dispersion by the length of the
    grating, which the beam leaves a few arcminutes from the axis.
    The field stop of this model is a patch of sky as wide across the
    dispersion as the sensor is tall, and 15 arcminutes in half-width along
    the dispersion.
    In this model the light ends about 11 arcminutes from the axis on one
    side along the dispersion, and about 17 arcminutes from it on the other,
    so the field stop cuts off the last few percent of the light on that
    side.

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

        instrument = magixs.flights.f2.optics.design(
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
    f1 = magixs.flights.f1.optics.design(
        num_wavelength=num_wavelength,
        num_field=num_field,
        num_pupil=num_pupil,
    )

    # The entrance aperture is a circle centered on the mirror,
    # so the illuminated sector is as wide as the circle seen from the axis.
    radius_aperture = 25 * u.mm
    offset_aperture = 74.25 * u.mm
    width_sector = 2 * np.arcsin(radius_aperture / offset_aperture).to(u.deg)
    angle_sector = 180 * u.deg

    # The grating is as far from the axis and as inclined to it as on the
    # first flight, and only its distance from the focus is different,
    # so the central ray meets it at a slightly different grazing angle.
    grating = f1.grating
    distance_grating = 479.22 * u.mm
    angle_central = np.arctan2(grating.offset, distance_grating)
    angle_grazing = f1.angle_grating - angle_central

    # The sensor is as far from the grating and as inclined to it as on the
    # first flight, which fixes the wavelength that lands on its center.
    sensor = f1.sensor
    angle_sensor = grating.angle_diffracted(sensor.wavelength_center)
    wavelength_center = grating.spacing * (np.cos(angle_grazing) - np.cos(angle_sensor))

    # The field stop is as wide across the dispersion as the sensor is tall.
    height_sensor = sensor.num_pixel_active.y * sensor.width_pixel
    focal_length = f1.telescope_mirror.focal_length
    angle_field = np.arctan2(height_sensor / 2, focal_length).to(u.arcmin)

    return dataclasses.replace(
        f1,
        telescope_mirror=dataclasses.replace(
            f1.telescope_mirror,
            angle_start=angle_sector - width_sector / 2,
            angle_stop=angle_sector + width_sector / 2,
        ),
        slot=None,
        spectrometer_mirror=None,
        grating=dataclasses.replace(
            grating,
            angle_grazing=angle_grazing.to(u.deg),
            distance=distance_grating,
        ),
        sensor=dataclasses.replace(
            sensor,
            wavelength_center=wavelength_center.to(u.AA),
        ),
        distance_spectrometer=0 * u.mm,
        field_half_width=na.Cartesian2dVectorArray(
            x=15 * u.arcmin,
            y=angle_field,
        ),
    )
