from typing import Any
import abc
import dataclasses
import functools
import astropy.units as u
import numpy as np
import named_arrays as na
import optika
from .._filters import AbstractFilter
from .._telescope_mirrors import AbstractTelescopeMirror
from .._slots import AbstractSlot
from .._spectrometer_mirrors import AbstractSpectrometerMirror
from .._gratings import AbstractGrating
from .._sensors import Sensor

__all__ = [
    "AbstractInstrument",
    "Instrument",
]


@dataclasses.dataclass(eq=False, repr=False)
class AbstractInstrument(
    optika.mixins.Printable,
):
    """
    An interface describing the entire optical system.

    The optic axis is the :math:`z` axis, and the origin is the center of
    the intersection plane of the telescope.
    The grating folds the beam in the :math:`x`-:math:`z` plane,
    so the illuminated sector of the telescope is centered on the
    :math:`x` axis and the spectrum is dispersed along :math:`x`.
    """

    @property
    @abc.abstractmethod
    def telescope_mirror(self) -> AbstractTelescopeMirror:
        """
        A model of the mirror of the Wolter-I telescope.
        """

    @property
    @abc.abstractmethod
    def slot(self) -> None | AbstractSlot:
        """
        A model of the slot at the focus of the telescope.
        If :obj:`None`, there is no slot and the field stop is the patch of
        sky given by :attr:`field_half_width`.
        """

    @property
    @abc.abstractmethod
    def spectrometer_mirror(self) -> None | AbstractSpectrometerMirror:
        """
        A model of the two spectrometer mirrors, which are identical.
        If :obj:`None`, there are no spectrometer mirrors and the telescope
        feeds the grating directly.
        """

    @property
    @abc.abstractmethod
    def grating(self) -> AbstractGrating:
        """
        A model of the diffraction grating.
        """

    @property
    @abc.abstractmethod
    def sensor(self) -> Sensor:
        """
        A model of the CCD sensor.
        """

    @property
    @abc.abstractmethod
    def filter_entrance(self) -> None | AbstractFilter:
        """
        A model of the filter in front of the telescope.
        If :obj:`None`, there is no entrance filter.
        """

    @property
    @abc.abstractmethod
    def filter_focal_plane(self) -> None | AbstractFilter:
        """
        A model of the filter in front of the sensor.
        If :obj:`None`, there is no focal plane filter.
        """

    @property
    @abc.abstractmethod
    def distance_spectrometer(self) -> u.Quantity | na.AbstractScalar:
        """
        The axial distance from the slot to the midpoint between the two
        spectrometer mirrors.
        This is also the axial distance from that midpoint to the focus of
        the second spectrometer mirror.
        It is ignored if there are no spectrometer mirrors.
        """

    @property
    @abc.abstractmethod
    def field_half_width(self) -> None | na.AbstractCartesian2dVectorArray:
        """
        The angular half-width of the patch of sky which is the field stop
        if there is no slot, along the dispersion direction, :math:`x`,
        and along the cross-dispersion direction, :math:`y`.
        It is ignored if there is a slot.
        """

    @property
    @abc.abstractmethod
    def wavelength(self) -> None | u.Quantity | na.AbstractScalar:
        """
        A default grid of wavelengths to trace through the system.
        """

    @property
    @abc.abstractmethod
    def field(self) -> None | na.AbstractCartesian2dVectorArray:
        """
        A default grid of field positions to trace through the system.
        """

    @property
    @abc.abstractmethod
    def pupil(self) -> None | na.AbstractCartesian2dVectorArray:
        """
        A default grid of pupil positions to trace through the system.

        A normalized pupil is read in polar coordinates:
        its first component is the azimuth around the illuminated sector
        of the telescope and its second is the distance from the inner
        edge of the sector to the outer.
        """

    @property
    @abc.abstractmethod
    def kwargs_plot(self) -> None | dict[str, Any]:
        """
        Extra keyword arguments used to plot the optical system.
        """

    @property
    def z_slot(self) -> u.Quantity | na.AbstractScalar:
        """
        The axial position of the slot, which is at the focus of the
        telescope.
        """
        return self.telescope_mirror.focal_length

    @property
    def z_focus(self) -> u.Quantity | na.AbstractScalar:
        """
        The axial position of the focus of the beam which converges onto
        the grating, where it would come to a focus if the grating were
        removed.

        This is the focus of the second spectrometer mirror,
        or the focus of the telescope if there are no spectrometer mirrors.
        """
        result = self.z_slot
        if self.spectrometer_mirror is not None:
            result = result + 2 * self.distance_spectrometer
        return result

    @property
    def position_grating(self) -> na.Cartesian3dVectorArray:
        """
        The position of the origin of the grating.

        The grating is at negative :math:`x`.
        The beam crosses the axis at the focus of the telescope,
        so with spectrometer mirrors the illuminated sector of the telescope
        is at positive :math:`x`, and without them it is at negative
        :math:`x`.
        """
        z = self.z_focus - self.grating.distance
        x = -self.grating.offset
        return na.Cartesian3dVectorArray(x=x, y=0 * x, z=z)

    @property
    def angle_central(self) -> u.Quantity | na.AbstractScalar:
        """
        The angle between the axis and the central ray of the beam which
        converges onto the grating: the ray which passes the origin of the
        grating on its way to the focus of the beam.
        """
        position = self.position_grating
        z = self.z_focus - position.z
        return np.arctan2(-position.x, z).to(u.deg)

    @property
    def distance_grating_focus(self) -> u.Quantity | na.AbstractScalar:
        """
        The distance from the origin of the grating to the focus of the
        beam which converges onto it, measured along the central ray.
        """
        position = self.position_grating
        z = self.z_focus - position.z
        return np.sqrt(np.square(position.x) + np.square(z))

    @property
    def angle_grating(self) -> u.Quantity | na.AbstractScalar:
        """
        The angle between the axis and the surface of the grating.

        The central ray climbs toward the axis and the grating lies beneath
        it, so the grating is steeper than the ray by the grazing angle.
        """
        return self.angle_central + self.grating.angle_grazing

    def angle_diffracted(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
    ) -> u.Quantity | na.AbstractScalar:
        """
        The angle between the axis and the central ray after it is
        diffracted by the grating.

        Parameters
        ----------
        wavelength
            The wavelength of the ray.
        """
        return self.angle_grating + self.grating.angle_diffracted(wavelength)

    @property
    def position_sensor(self) -> na.Cartesian3dVectorArray:
        """
        The position of the center of the sensor.

        It is on the central ray of the wavelength which lands on its
        center, after that ray is diffracted by the grating.
        """
        angle = self.angle_diffracted(self.sensor.wavelength_center)
        direction = na.Cartesian3dVectorArray(
            x=np.sin(angle),
            y=0 * np.sin(angle),
            z=np.cos(angle),
        )
        return self.position_grating + self.sensor.distance * direction

    @property
    def length(self) -> u.Quantity | na.AbstractScalar:
        """
        The axial distance from the entrance of the telescope to the center
        of the sensor.
        """
        return self.telescope_mirror.length_primary + self.position_sensor.z

    @property
    def surface_object(self) -> optika.surfaces.Surface:
        """
        The plane from which the rays start, at the entrance of the
        telescope, so that they travel forward to reach its mirror.

        If there is no slot, this is also the field stop:
        the patch of sky given by :attr:`field_half_width`.
        The Sun is at infinity, so the aperture of this surface is in
        direction cosines instead of lengths.

        If there is an entrance filter, this plane is as far in front of
        the filter as the filter is in front of the telescope.
        """
        z = -self.telescope_mirror.length_primary
        if self.filter_entrance is not None:
            z = z - 2 * self.filter_entrance.distance
        aperture = None
        half_width = self.field_half_width
        is_field_stop = self.slot is None and half_width is not None
        if is_field_stop:
            aperture = optika.apertures.RectangularAperture(
                half_width=np.sin(half_width).to(u.dimensionless_unscaled),
            )
        return optika.surfaces.Surface(
            name="sun",
            aperture=aperture,
            is_field_stop=is_field_stop,
            transformation=na.transformations.Cartesian3dTranslation(
                z=z,
            ),
        )

    @property
    def surface_filter_entrance(self) -> None | optika.surfaces.Surface:
        """
        The entrance filter, moved in front of the telescope,
        or :obj:`None` if there is no entrance filter.
        """
        if self.filter_entrance is None:
            return None
        z = -self.telescope_mirror.length_primary - self.filter_entrance.distance
        return dataclasses.replace(
            self.filter_entrance.surface,
            name="entrance filter",
            transformation=na.transformations.Cartesian3dTranslation(
                z=z,
            ),
        )

    @property
    def surface_slot(self) -> None | optika.surfaces.Surface:
        """
        The slot, moved to the focus of the telescope,
        or :obj:`None` if there is no slot.
        """
        if self.slot is None:
            return None
        return dataclasses.replace(
            self.slot.surface,
            transformation=na.transformations.Cartesian3dTranslation(
                z=self.z_slot,
            ),
        )

    @property
    def surface_spectrometer_entrance(self) -> None | optika.surfaces.Surface:
        """
        A transparent plane just upstream of the first spectrometer mirror.

        A ray leaving the slot crosses the paraboloid of the first
        spectrometer mirror twice: once next to its vertex, which is just
        behind the slot, and once on the mirror itself.
        The raytrace takes the nearer crossing, so the rays are first
        carried to this plane, from which the mirror is the nearer one.

        This is :obj:`None` if there are no spectrometer mirrors.
        """
        if self.spectrometer_mirror is None:
            return None
        distance = 0.9 * self.spectrometer_mirror.distance_min
        return optika.surfaces.Surface(
            name="spectrometer entrance",
            transformation=na.transformations.Cartesian3dTranslation(
                z=self.z_slot + distance,
            ),
        )

    @property
    def surface_spectrometer_mirror_1(self) -> None | optika.surfaces.Surface:
        """
        The first spectrometer mirror, which is confocal with the telescope
        and collimates the light diverging from the slot,
        or :obj:`None` if there are no spectrometer mirrors.
        """
        if self.spectrometer_mirror is None:
            return None
        surface = self.spectrometer_mirror.surface
        return dataclasses.replace(
            surface,
            name="spectrometer mirror 1",
            transformation=na.transformations.TransformationList(
                [
                    surface.transformation,
                    na.transformations.Cartesian3dTranslation(z=self.z_slot),
                ]
            ),
        )

    @property
    def surface_spectrometer_mirror_2(self) -> None | optika.surfaces.Surface:
        """
        The second spectrometer mirror, which faces the first and focuses
        the collimated beam,
        or :obj:`None` if there are no spectrometer mirrors.
        """
        if self.spectrometer_mirror is None:
            return None
        surface = self.spectrometer_mirror.surface
        return dataclasses.replace(
            surface,
            name="spectrometer mirror 2",
            transformation=na.transformations.TransformationList(
                [
                    surface.transformation,
                    na.transformations.Cartesian3dRotationY(180 * u.deg),
                    na.transformations.Cartesian3dTranslation(
                        z=self.z_focus,
                    ),
                ]
            ),
        )

    @property
    def surface_grating(self) -> optika.surfaces.Surface:
        """
        The grating, tilted to graze the central ray and moved onto it.
        """
        position = self.position_grating
        return dataclasses.replace(
            self.grating.surface,
            transformation=na.transformations.TransformationList(
                [
                    na.transformations.Cartesian3dRotationY(
                        angle=self.angle_grating - 90 * u.deg,
                    ),
                    na.transformations.Cartesian3dTranslation(
                        x=position.x,
                        y=position.y,
                        z=position.z,
                    ),
                ]
            ),
        )

    @property
    def surface_filter_focal_plane(self) -> None | optika.surfaces.Surface:
        """
        The focal plane filter, parallel to the sensor and in front of it,
        or :obj:`None` if there is no focal plane filter.
        """
        if self.filter_focal_plane is None:
            return None
        angle = self.angle_diffracted(self.sensor.wavelength_center)
        direction = na.Cartesian3dVectorArray(
            x=np.sin(angle),
            y=0 * np.sin(angle),
            z=np.cos(angle),
        )
        position = self.position_sensor
        position = position - self.filter_focal_plane.distance * direction
        return dataclasses.replace(
            self.filter_focal_plane.surface,
            name="focal plane filter",
            transformation=na.transformations.TransformationList(
                [
                    na.transformations.Cartesian3dRotationY(
                        angle=angle,
                    ),
                    na.transformations.Cartesian3dTranslation(
                        x=position.x,
                        y=position.y,
                        z=position.z,
                    ),
                ]
            ),
        )

    @property
    def surface_sensor(self) -> optika.sensors.ImagingSensor:
        """
        The sensor, perpendicular to the central ray of the wavelength which
        lands on its center.
        """
        position = self.position_sensor
        return dataclasses.replace(
            self.sensor.surface,
            transformation=na.transformations.TransformationList(
                [
                    na.transformations.Cartesian3dRotationY(
                        angle=self.angle_diffracted(self.sensor.wavelength_center),
                    ),
                    na.transformations.Cartesian3dTranslation(
                        x=position.x,
                        y=position.y,
                        z=position.z,
                    ),
                ]
            ),
        )

    @functools.cached_property
    def system(self) -> optika.systems.SequentialSystem:
        """
        Convert this model into an instance of
        :class:`optika.systems.SequentialSystem`.

        The paraboloid of the telescope is the pupil stop and the slot is
        the field stop.
        If there is no slot, the field stop is the patch of sky given by
        :attr:`field_half_width`.
        The pupil is a thin sector of an annulus, so normalized pupil
        coordinates are polar.

        This is a cached property that is only computed once.

        Raises
        ------
        ValueError
            If there is a slot and no spectrometer mirrors,
            since the grating would then be in front of the slot,
            or if there is neither a slot nor a :attr:`field_half_width`,
            since the system would then have no field stop.
        """
        if self.slot is not None:
            if self.spectrometer_mirror is None:
                raise ValueError(
                    "an instrument with a slot must have spectrometer mirrors, "
                    "set `spectrometer_mirror` or set `slot` to `None`."
                )
        elif self.field_half_width is None:
            raise ValueError(
                "an instrument without a slot has no field stop, "
                "set `field_half_width` to the half-width of the field of view."
            )
        surfaces = []
        if self.filter_entrance is not None:
            surfaces.append(self.surface_filter_entrance)
        surfaces += self.telescope_mirror.surfaces
        if self.slot is not None:
            surfaces.append(self.surface_slot)
        if self.spectrometer_mirror is not None:
            surfaces += [
                self.surface_spectrometer_entrance,
                self.surface_spectrometer_mirror_1,
                self.surface_spectrometer_mirror_2,
            ]
        surfaces.append(self.surface_grating)
        if self.filter_focal_plane is not None:
            surfaces.append(self.surface_filter_focal_plane)
        return optika.systems.SequentialSystem(
            object=self.surface_object,
            surfaces=surfaces,
            sensor=self.surface_sensor,
            grid_input=optika.vectors.ObjectVectorArray(
                wavelength=self.wavelength,
                field=self.field,
                pupil=self.pupil,
            ),
            coordinates_pupil="polar",
            kwargs_plot=self.kwargs_plot,
        )


@dataclasses.dataclass(eq=False, repr=False)
class Instrument(
    AbstractInstrument,
):
    """
    A model of the entire optical system.

    On the first flight, sunlight is focused by a Wolter-I telescope onto a
    slot.
    Past the slot, a pair of identical grazing-incidence paraboloids relays
    the slot at unit magnification: the first collimates the diverging beam
    and the second focuses it.
    A planar varied-line-space grating in the converging beam then
    disperses the light onto a CCD sensor, which records an image of the
    slot in every spectral line.

    On the second flight there is no slot and there are no spectrometer
    mirrors: the grating is in the converging beam of the telescope,
    and the sensor records an image of the Sun in every spectral line.

    A thin-film filter in front of the telescope and another in front of
    the sensor block the visible and ultraviolet light of the Sun.

    The optic axis is the :math:`z` axis, and the origin is the center of
    the intersection plane of the telescope.
    The grating folds the beam in the :math:`x`-:math:`z` plane,
    so the illuminated sector of the telescope is centered on the
    :math:`x` axis and the spectrum is dispersed along :math:`x`.
    """

    telescope_mirror: AbstractTelescopeMirror = dataclasses.MISSING
    """
    A model of the mirror of the Wolter-I telescope.
    """

    grating: AbstractGrating = dataclasses.MISSING
    """
    A model of the diffraction grating.
    """

    sensor: Sensor = dataclasses.MISSING
    """
    A model of the CCD sensor.
    """

    slot: None | AbstractSlot = None
    """
    A model of the slot at the focus of the telescope.
    If :obj:`None`, there is no slot and the field stop is the patch of sky
    given by :attr:`field_half_width`.
    """

    spectrometer_mirror: None | AbstractSpectrometerMirror = None
    """
    A model of the two spectrometer mirrors, which are identical.
    If :obj:`None`, there are no spectrometer mirrors and the telescope
    feeds the grating directly.
    """

    filter_entrance: None | AbstractFilter = None
    """
    A model of the filter in front of the telescope.
    If :obj:`None`, there is no entrance filter.
    """

    filter_focal_plane: None | AbstractFilter = None
    """
    A model of the filter in front of the sensor.
    If :obj:`None`, there is no focal plane filter.
    """

    distance_spectrometer: u.Quantity | na.AbstractScalar = 0 * u.mm
    """
    The axial distance from the slot to the midpoint between the two
    spectrometer mirrors.
    This is also the axial distance from that midpoint to the focus of the
    second spectrometer mirror.
    It is ignored if there are no spectrometer mirrors.
    """

    field_half_width: None | na.AbstractCartesian2dVectorArray = None
    """
    The angular half-width of the patch of sky which is the field stop
    if there is no slot, along the dispersion direction, :math:`x`,
    and along the cross-dispersion direction, :math:`y`.
    It is ignored if there is a slot.
    """

    wavelength: None | u.Quantity | na.AbstractScalar = None
    """
    A default grid of wavelengths to trace through the system.
    """

    field: None | na.AbstractCartesian2dVectorArray = None
    """
    A default grid of field positions to trace through the system.
    """

    pupil: None | na.AbstractCartesian2dVectorArray = None
    """
    A default grid of pupil positions to trace through the system.

    A normalized pupil is read in polar coordinates:
    its first component is the azimuth around the illuminated sector
    of the telescope and its second is the distance from the inner
    edge of the sector to the outer.
    """

    kwargs_plot: None | dict[str, Any] = None
    """
    Extra keyword arguments used to plot the optical system.
    """
