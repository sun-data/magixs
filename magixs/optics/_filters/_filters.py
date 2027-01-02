import abc
import dataclasses
import astropy.units as u
import named_arrays as na
import optika

__all__ = [
    "AbstractFilter",
    "Filter",
]


@dataclasses.dataclass(eq=False, repr=False)
class AbstractFilter(
    optika.mixins.Printable,
):
    """
    An interface describing a thin-film filter.
    """

    @property
    @abc.abstractmethod
    def material(self) -> None | optika.materials.AbstractMaterial:
        """
        The material of the filter.
        """

    @property
    @abc.abstractmethod
    def distance(self) -> u.Quantity | na.AbstractScalar:
        """
        The distance from the filter to the optic behind it.
        """

    @property
    def surface(self) -> optika.surfaces.Surface:
        """
        Represent this object as an :mod:`optika` surface, centered on the
        origin and perpendicular to the :math:`z` axis.

        The surface has no aperture, since the frame of a filter is larger
        than the beam.
        """
        return optika.surfaces.Surface(
            name="filter",
            material=self.material,
        )


@dataclasses.dataclass(eq=False, repr=False)
class Filter(
    AbstractFilter,
):
    """
    A thin-film filter.

    The Sun is far brighter in visible and ultraviolet light than in soft
    X-rays, and the sensor is sensitive to all three,
    so a thin film of aluminum, which soft X-rays pass through and longer
    wavelengths do not, is placed in the beam.
    The instrument has two: an entrance filter in front of the telescope,
    which also keeps the heat of the Sun off the mirror,
    and a focal plane filter in front of the sensor.
    """

    material: None | optika.materials.AbstractMaterial = None
    """
    The material of the filter.
    If :obj:`None`, the default, the filter passes all of the light.
    """

    distance: u.Quantity | na.AbstractScalar = 0 * u.mm
    """
    The distance from the filter to the optic behind it.
    """
