# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What X-rays, electrons and neutrons see: the total structure factor and
the pair distribution function, weighted by the scattering of each element,
and the patterns of powder and electron diffraction."""

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy import _core
from mdapy.analysis._distribution import (
    METHODS,
    RadialDistributionFunction,
    StructureFactor,
)
from mdapy.analysis._fourier import (
    _grid_steps,
    _GridTransform,
    _NonUniformTransform,
    _Report,
    _spans,
)
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import (
    electron_form_factors,
    neutron_scattering_lengths,
    xray_form_factors,
)
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList
from mdapy.units import ELEMENTARY_CHARGE, PLANCK_SI

_native = _core.analysis

#: What scatters: X-rays, by the form factors of the atoms, or neutrons, by
#: the coherent scattering lengths of their nuclei.
RADIATIONS = ("xray", "neutron")

# the form factors of X-rays are fitted up to sin θ / λ = 6 1/Å
_XRAY_Q_MAX = 4 * np.pi * 6

# how the powder pattern sums over the wave vectors
_POWDER_METHODS = ("auto", "direct", "nufft")
_POLARIZATIONS = ("unpolarized", None)
# the Gaussian of the broadening is cut where it falls below 1e-16 of its
# peak, this many standard deviations from it
_GAUSSIAN_REACH = math.sqrt(2.0 * math.log(1e16))


def _finite(x: object) -> bool:
    """Whether x is a finite real number, not text or a bool."""
    return (
        isinstance(x, (int, float, np.integer, np.floating))
        and not isinstance(x, bool)
        and bool(np.isfinite(x))
    )


def _anomalous_terms(
    anomalous: Mapping[str, Any] | None,
    radiation: str | None,
    weights: Mapping[str, float],
) -> dict[str, complex]:
    """The anomalous terms f' + i f'' of each element given, checked: two
    finite numbers, for X-rays, of an element without a weight."""
    if not anomalous:
        return {}
    if radiation != "xray":
        raise InvalidParameter(
            f"anomalous terms are for X-rays, not radiation {radiation!r}"
        )
    terms = {}
    for element, value in dict(anomalous).items():
        try:
            real, imaginary = value
        except (TypeError, ValueError):
            raise InvalidParameter(
                f"the anomalous terms of {element!r} must be two numbers, "
                f"f' and f'', not {value!r}"
            ) from None
        if not (_finite(real) and _finite(imaginary)):
            raise InvalidParameter(
                f"the anomalous terms of {element!r} must be finite numbers, "
                f"not {value!r}"
            )
        if element in weights:
            raise InvalidParameter(
                f"{element} has both a weight and anomalous terms: give one"
            )
        terms[element] = complex(float(real), float(imaginary))
    return terms


def _broaden(intensity: np.ndarray, step: float, fwhm: float) -> np.ndarray:
    """Each bin spread over a Gaussian of a full width at half maximum,
    keeping its intensity: a convolution with the Gaussian at whole numbers
    of bins, cut where it falls below 1e-16 of its peak."""
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    band = min(len(intensity) - 1, math.ceil(_GAUSSIAN_REACH * sigma / step))
    offsets = np.arange(-band, band + 1) * step
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
    return np.convolve(intensity, kernel * step)[band : band + len(intensity)]


def _lorentz_polarization(
    theta: np.ndarray, lorentz: bool, polarization: str | None, radiation: str | None
) -> np.ndarray | None:
    """The Lorentz factor of a powder, 1 / (sin²θ cos θ), and the
    polarization factor of an unpolarized beam of X-rays, 1 + cos² 2θ, as
    asked; None for neither."""
    factor = None
    if lorentz:
        factor = 1.0 / (np.sin(theta) ** 2 * np.cos(theta))
    if polarization == "unpolarized" and radiation != "neutron":
        if factor is None:
            factor = 1.0 + np.cos(2 * theta) ** 2
        else:
            factor *= 1.0 + np.cos(2 * theta) ** 2
    return factor


def _reciprocal_rows(matrix: np.ndarray) -> np.ndarray:
    """The reciprocal vectors b_i of the rows a_i of a box, a_i . b_j =
    2π δ_ij, by the cross products of the rows as the sums over the atoms
    take them."""
    det = np.dot(matrix[0], np.cross(matrix[1], matrix[2]))
    return np.array(
        [
            2 * np.pi * np.cross(matrix[(i + 1) % 3], matrix[(i + 2) % 3]) / det
            for i in range(3)
        ]
    )


def _tiles(reach: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The first and the last mode along each axis of the tiles that cover
    the half space h >= 0 of the modes within reach."""
    return [
        (np.array([f0, f1, f2]), np.array([g0, g1, g2]))
        for f0, g0 in _spans(0, int(reach[0]))
        for f1, g1 in _spans(-int(reach[1]), int(reach[1]))
        for f2, g2 in _spans(-int(reach[2]), int(reach[2]))
    ]


class _Default:
    """The default of a parameter that is going away: it shows as its value,
    and a value given is told from it."""

    def __init__(self, value: Any):
        self.value = value

    def __repr__(self) -> str:
        return repr(self.value)


_LORENTZ_POLARIZATION = _Default(True)


def _scattering_weight(
    element: str, q: Any, radiation: str, weights: Mapping[str, float]
) -> Any:
    """What an element weighs in the total structure factor: the number given
    for it, its X-ray form factor at each q, or its neutron scattering length."""
    if element in weights:
        return float(weights[element])
    if radiation == "xray":
        return xray_form_factors([element], q)[0]
    return float(neutron_scattering_lengths([element])[0])


@dataclass(frozen=True)
class TotalScatteringResult(Result):
    """The total structure factor and the pair distribution function of a
    system, weighted by the scattering of its elements.

    Attributes
    ----------
    q : numpy.ndarray
        (bins,) float64 centers of the bins of |q| in 1/Å.
    s : numpy.ndarray
        (bins,) float64, the total structure factor S(q), which tends to 1 at
        large q; with the direct method NaN in bins without wave vectors.
    f : numpy.ndarray
        (bins,) float64, the total scattering F(q) = (S(q) - 1) <w>², in
        electrons² for X-rays and fm² for neutrons.
    partial : dict
        (bins,) float64 share of each pair of elements ``(a, b)`` in
        S(q) - 1, ``a`` not after ``b`` by atomic number, both orders
        counted; they sum to S(q) - 1.
    r : numpy.ndarray
        (r_bins,) float64 centers of the bins of distance in Å.
    g : numpy.ndarray
        (r_bins,) float64, the weighted radial distribution function.
    pdf : numpy.ndarray
        (r_bins,) float64, the reduced pair distribution function
        G(r) = 4π ρ r (g(r) - 1) in 1/Å².
    weights : dict
        The weight of each element: (bins,) float64 form factors in
        electrons for X-rays, a float64 scattering length in fm for
        neutrons; in real space X-rays weigh with their form factors at
        q = 0.
    radiation : str
        ``"xray"`` or ``"neutron"``.
    density : float64
        Number density of the atoms in 1/Å³.
    """

    q: np.ndarray
    s: np.ndarray
    f: np.ndarray
    partial: dict[tuple[str, str], np.ndarray]
    r: np.ndarray
    g: np.ndarray
    pdf: np.ndarray
    weights: dict[str, Any]
    radiation: str
    density: float

    def transform(
        self,
        r: Any = None,
        *,
        q_range: tuple[float, float] | None = None,
        lorch: bool = False,
    ) -> np.ndarray:
        """The reduced pair distribution function from the structure factor,
        G(r) = (2/π) ∫ q (S(q) - 1) sin(qr) dq over a range of q, as an
        experiment that measures S(q) only there gives it.

        Parameters
        ----------
        r : array_like, optional
            Distances in Å; default ``r`` of the result.
        q_range : tuple of float64, optional
            The range of q in 1/Å, ``(q_min, q_max)``; default all the bins.
        lorch : bool, optional
            Whether to damp the ends of the range with the function of Lorch,
            sin(πq/q_max) / (πq/q_max), against the ripples of the cut.
            Default False.

        Returns
        -------
        numpy.ndarray
            (len(r),) float64, G(r) in 1/Å².

        Raises
        ------
        InvalidParameter
            For a range outside the bins or not increasing.
        """
        r = self.r if r is None else np.asarray(r, dtype=np.float64)
        q, s = self.q, self.s
        low, high = (q[0], q[-1]) if q_range is None else map(float, q_range)
        if not q[0] - 1e-12 <= low < high <= q[-1] + 1e-12:
            raise InvalidParameter(
                f"q_range must be increasing and within {q[0]:.4g} to {q[-1]:.4g} 1/Å"
            )
        keep = (q >= low) & (q <= high) & np.isfinite(s)
        q, s = q[keep], s[keep]
        dq = self.q[1] - self.q[0] if len(self.q) > 1 else 1.0
        damping = np.sinc(q / high) if lorch else 1.0  # numpy's sinc has the π
        integrand = q * (s - 1.0) * damping
        return 2.0 / np.pi * np.sin(np.outer(r, q)) @ integrand * dq


class TotalScattering:
    """The total structure factor S(q) and the pair distribution function of
    a periodic system as X-rays or neutrons see them, its pairs of elements
    weighted by their scattering.

    Parameters
    ----------
    radiation : {"xray", "neutron"}
        What scatters: X-rays, weighted by the form factors of neutral atoms,
        or neutrons, by the coherent scattering lengths of the natural
        elements.
    q_max : float64
        Largest |q| in 1/Å; at most 75.4 for X-rays.
    bins : int32, optional
        Number of bins of |q|. Default 200.
    r_max : float64, optional
        Largest distance of the pair distribution function in Å. Default 10.
    r_bins : int32, optional
        Number of bins of distance. Default 500.
    method : {"direct", "debye"}, optional
        How the structure factor is computed, as ``StructureFactor`` does.
        Default "direct".
    cutoff : float64, optional
        Largest distance of the Debye method in Å, as ``StructureFactor``.
    weights : dict of str to float64, optional
        Weights that replace those of the radiation for some elements, as
        the scattering length of deuterium, 6.6681 fm, for the hydrogen of
        heavy water.
    """

    def __init__(
        self,
        radiation: str,
        q_max: float,
        bins: int = 200,
        *,
        r_max: float = 10.0,
        r_bins: int = 500,
        method: str = "direct",
        cutoff: float | None = None,
        weights: Mapping[str, float] | None = None,
    ):
        if radiation not in RADIATIONS:
            raise InvalidParameter(
                f"radiation must be one of {RADIATIONS}, not {radiation!r}"
            )
        if radiation == "xray" and q_max > _XRAY_Q_MAX:
            raise InvalidParameter("q_max of X-rays must be at most 75.40 1/Å")
        if method not in METHODS:
            raise InvalidParameter(f"method must be one of {METHODS}, not {method!r}")
        self.radiation = radiation
        self.weights = dict(weights or {})
        self.__factor = StructureFactor(q_max, bins, method=method, cutoff=cutoff)
        self.__rdf = RadialDistributionFunction(r_max, r_bins)

    def compute(
        self,
        system: System,
        *,
        neighbors: NeighborList | None = None,
        progress: Any = None,
        cancel: Any = None,
    ) -> TotalScatteringResult:
        """The structure factor and the pair distribution function.

        Parameters
        ----------
        system : System
            The atoms, with an ``element`` column, in a box periodic in
            every direction.
        neighbors : NeighborList, optional
            A neighbor list of this system reaching ``r_max``, and the
            cutoff of the Debye method.

        Returns
        -------
        TotalScatteringResult
            The weighted functions.

        Raises
        ------
        MissingProperty
            Without an ``element`` column.
        InvalidParameter
            For an element without a weight, or a box that is not periodic.
        """
        if "element" not in system.table.columns:
            raise MissingProperty("total scattering needs an element column")
        factor = self.__factor.compute(
            system, neighbors=neighbors, progress=progress, cancel=cancel
        )
        rdf = self.__rdf.compute(system, neighbors=neighbors)
        symbols = system["element"]
        present = sorted(set(symbols.tolist()), key=lambda e: list(symbols).index(e))
        fractions = {e: float(np.mean(symbols == e)) for e in present}
        weights = {
            e: _scattering_weight(e, factor.q, self.radiation, self.weights)
            for e in present
        }
        at_zero = {
            e: float(_scattering_weight(e, 0.0, self.radiation, self.weights))
            for e in present
        }
        mean = sum(fractions[e] * np.asarray(weights[e]) for e in present)
        mean0 = sum(fractions[e] * at_zero[e] for e in present)
        if np.any(np.asarray(mean) == 0) or mean0 == 0:
            raise InvalidParameter("the mean weight of the atoms is zero")
        partial, fsum = {}, 0.0
        g = np.zeros_like(rdf.g)
        for (a, b), shape in factor.faber_ziman.items():
            both = 1.0 if a == b else 2.0
            wa, wb = np.asarray(weights[a]), np.asarray(weights[b])
            share = both * fractions[a] * fractions[b] * wa * wb * (shape - 1.0)
            fsum = fsum + share
            partial[a, b] = share / mean**2
            g += (
                both
                * fractions[a]
                * fractions[b]
                * at_zero[a]
                * at_zero[b]
                * rdf.pair(a, b)
            )
        g /= mean0**2
        density = len(system) / float(system.box.volume)
        s = 1.0 + fsum / mean**2
        return TotalScatteringResult(
            q=factor.q,
            s=s,
            f=fsum,
            partial=partial,
            r=rdf.r,
            g=g,
            pdf=4.0 * np.pi * density * rdf.r * (g - 1.0),
            weights=weights,
            radiation=self.radiation,
            density=density,
        )


@dataclass(frozen=True)
class PowderDiffractionResult(Result):
    """A powder diffraction pattern.

    Attributes
    ----------
    two_theta : numpy.ndarray
        (bins,) float64 centers of the bins of the angle 2θ in degrees.
    intensity : numpy.ndarray
        (bins,) float64 intensity of each bin, the squared amplitudes of the
        wave vectors in it per atom, in electrons² for X-rays and fm² for
        neutrons, with the factors asked for; broadened when asked.
    wavelength : float64
        Wavelength in Å.
    radiation : str or None
        ``"xray"`` or ``"neutron"``; None for a pattern of weights given for
        every element.
    diffuse : numpy.ndarray or None
        (bins,) float64 the part of ``intensity`` between the Bragg peaks,
        for a pattern from ``PowderProfile.pattern``; None otherwise.
    bragg : numpy.ndarray or None
        (bins,) float64 the part of ``intensity`` of the Bragg peaks, for a
        pattern from ``PowderProfile.pattern``; None otherwise.
    """

    two_theta: np.ndarray
    intensity: np.ndarray
    wavelength: float
    radiation: str | None
    diffuse: np.ndarray | None = None
    bragg: np.ndarray | None = None


class PowderDiffraction:
    """The powder diffraction pattern of a periodic system: the scattering of
    the wave vectors of its box, binned by the angle 2θ.

    Parameters
    ----------
    wavelength : float64, optional
        Wavelength in Å. Default 1.5406, Cu Kα1.
    two_theta : tuple of float64, optional
        Range of 2θ in degrees, ``(low, high)``, within 0 to 180. Default
        (10, 90).
    bins : int32, optional
        Number of bins of 2θ. Default 1600.
    radiation : {"xray", "neutron"}, optional
        X-rays, weighted by the form factors of neutral atoms, or neutrons,
        by the coherent scattering lengths. Default "xray".
    lorentz_polarization : bool, optional
        Deprecated, use ``lorentz`` and ``polarization``: given, it sets
        both, True the Lorentz factor and an unpolarized beam, False
        neither, and refuses ``lorentz`` or ``polarization`` other than
        their defaults. Default both, as ``lorentz`` and ``polarization``
        say.
    debye_waller : float64, optional
        An isotropic displacement factor B in Å², which multiplies by
        exp(-2B (sin θ / λ)²), for a crystal without thermal motion; the
        atoms of molecular dynamics carry their own. Default None.
    broadening : float64, optional
        Full width at half maximum of a Gaussian in degrees of 2θ that each
        bin is spread over. Default None, none.
    weights : dict of str to float64, optional
        Weights that replace those of the radiation for some elements.
    anomalous : dict of str to tuple of float64, optional
        The anomalous terms f' and f'' in electrons of some elements, which
        their X-ray form factors take as f(q) + f' + i f''; X-rays only.
    lorentz : bool, optional
        Whether to multiply by the Lorentz factor of a powder. Default True.
    polarization : {"unpolarized", None}, optional
        The polarization factor of X-rays: "unpolarized", that of an
        unpolarized beam; None, none, as for a beam polarized normal to the
        plane of scattering. Neutrons take none. Default "unpolarized".
    method : {"auto", "direct", "nufft"}, optional
        How the sums over the atoms are computed: "direct", at each wave
        vector; "nufft", by a non-uniform fast Fourier transform within
        ``tolerance``; "auto", by a fast Fourier transform, exact, for
        atoms on a grid of the box, as in a crystal without displacements,
        and as "nufft" otherwise. Default "auto".
    tolerance : float64, optional
        Relative tolerance of the non-uniform transform, from 1e-14 to 0.1,
        relative to the scattering of atoms of random kinds at random
        positions. Default 1e-6.
    """

    def __init__(
        self,
        wavelength: float = 1.5406,
        two_theta: tuple[float, float] = (10.0, 90.0),
        bins: int = 1600,
        *,
        radiation: str = "xray",
        lorentz_polarization: bool = _LORENTZ_POLARIZATION,  # type: ignore[assignment]
        debye_waller: float | None = None,
        broadening: float | None = None,
        weights: Mapping[str, float] | None = None,
        anomalous: Mapping[str, tuple[float, float]] | None = None,
        lorentz: bool = True,
        polarization: str | None = "unpolarized",
        method: str = "auto",
        tolerance: float = 1e-6,
    ):
        if not wavelength > 0:
            raise InvalidParameter(f"wavelength must be positive, not {wavelength!r}")
        low, high = (float(v) for v in two_theta)
        if not 0.0 <= low < high <= 180.0:
            raise InvalidParameter(
                "two_theta must be increasing, within 0 to 180 degrees"
            )
        if bins < 1:
            raise InvalidParameter(f"bins must be at least 1, not {bins!r}")
        if radiation not in RADIATIONS:
            raise InvalidParameter(
                f"radiation must be one of {RADIATIONS}, not {radiation!r}"
            )
        if debye_waller is not None and not debye_waller >= 0:
            raise InvalidParameter("debye_waller must be at least 0")
        if broadening is not None and not broadening > 0:
            raise InvalidParameter("broadening must be positive")
        if polarization not in _POLARIZATIONS:
            raise InvalidParameter(
                f"polarization must be one of {_POLARIZATIONS}, not {polarization!r}"
            )
        if method not in _POWDER_METHODS:
            raise InvalidParameter(
                f"method must be one of {_POWDER_METHODS}, not {method!r}"
            )
        if not (_finite(tolerance) and 1e-14 <= tolerance <= 0.1):
            raise InvalidParameter(
                f"tolerance must be from 1e-14 to 0.1, not {tolerance!r}"
            )
        q_max = 4 * np.pi * np.sin(np.radians(high) / 2) / wavelength
        if radiation == "xray" and q_max > _XRAY_Q_MAX:
            raise InvalidParameter("the X-ray form factors hold up to q = 75.40 1/Å")
        self.weights = dict(weights or {})
        self.anomalous = _anomalous_terms(anomalous, radiation, self.weights)
        if lorentz_polarization is not _LORENTZ_POLARIZATION:
            if not lorentz or polarization != "unpolarized":
                raise InvalidParameter(
                    "lorentz_polarization, deprecated, sets both lorentz and "
                    "polarization: give lorentz and polarization without it"
                )
            warnings.warn(
                "lorentz_polarization of PowderDiffraction is deprecated since "
                "2.4 and goes in 3.0: use lorentz and polarization",
                DeprecationWarning,
                stacklevel=2,
            )
            lorentz = bool(lorentz_polarization)
            polarization = "unpolarized" if lorentz else None
        self.wavelength = float(wavelength)
        self.two_theta = (low, high)
        self.bins = int(bins)
        self.radiation = radiation
        self.lorentz = bool(lorentz)
        self.polarization = polarization
        self.lorentz_polarization = self.lorentz and polarization is not None
        self.debye_waller = None if debye_waller is None else float(debye_waller)
        self.broadening = None if broadening is None else float(broadening)
        self.method = method
        self.tolerance = float(tolerance)
        self.__q_max = q_max

    def compute(
        self,
        system: System,
        *,
        progress: Any = None,
        cancel: Any = None,
    ) -> PowderDiffractionResult:
        """The pattern of a system.

        Parameters
        ----------
        system : System
            The atoms, with an ``element`` column, in a box periodic in
            every direction.

        Returns
        -------
        PowderDiffractionResult
            The pattern.

        Raises
        ------
        MissingProperty
            Without an ``element`` column.
        InvalidParameter
            For an element without a weight, or a box that is not periodic.
        """
        if "element" not in system.table.columns:
            raise MissingProperty("powder diffraction needs an element column")
        box = system.box
        if not np.all(box.pbc):
            raise InvalidParameter(
                "powder diffraction needs a box periodic in every direction"
            )
        symbols = system["element"]
        names = sorted(set(symbols.tolist()))
        index = np.searchsorted(np.array(names), symbols).astype(np.int32)
        low, high = self.two_theta
        edges = np.linspace(low, high, self.bins + 1)
        centers = 0.5 * (edges[1:] + edges[:-1])
        token = _native_token(cancel)
        if self.method == "direct":
            lengths, rho_re, rho_im = _native.wave_densities(
                np.ascontiguousarray(system["positions"]),
                np.ascontiguousarray(box.matrix),
                index,
                len(names),
                self.__q_max,
                progress,
                token,
            )
            weights = self.__weights(names, lengths)
            intensity = self.__binned(
                lengths, weights, self.__imaginary(names), rho_re, rho_im,
                len(system), edges,
            )  # fmt: skip
        else:
            intensity = self.__transformed(
                system, names, index, edges, progress, cancel, token
            )
        if self.broadening is not None:
            intensity = _broaden(intensity, edges[1] - edges[0], self.broadening)
        return PowderDiffractionResult(
            two_theta=centers,
            intensity=intensity,
            wavelength=self.wavelength,
            radiation=self.radiation,
        )

    def __weights(self, names: list[str], lengths: np.ndarray) -> np.ndarray:
        """The real part of the weight of each element at the length of each
        vector."""
        weights = np.empty((len(names), len(lengths)))
        for t, e in enumerate(names):
            if e in self.weights:
                weights[t] = float(self.weights[e])
            elif self.radiation == "xray":
                weights[t] = xray_form_factors([e], lengths)[0]
                if e in self.anomalous:
                    weights[t] += self.anomalous[e].real
            else:
                weights[t] = float(neutron_scattering_lengths([e])[0])
        return weights

    def __imaginary(self, names: list[str]) -> np.ndarray | None:
        """The imaginary part f'' of the weight of each element, None when
        all are real."""
        f2 = np.array([self.anomalous.get(e, 0j).imag for e in names])
        return f2 if np.any(f2 != 0) else None

    def __binned(
        self,
        lengths: np.ndarray,
        weights: np.ndarray,
        f2: np.ndarray | None,
        rho_re: np.ndarray,
        rho_im: np.ndarray,
        atoms: int,
        edges: np.ndarray,
    ) -> np.ndarray:
        """The intensity of the vectors of the half space, each with its
        opposite, in the bins of 2θ."""
        real = np.einsum("tv,vt->v", weights, rho_re)
        imaginary = np.einsum("tv,vt->v", weights, rho_im)
        # per atom, each vector and its opposite
        intensity_v = 2.0 * (real * real + imaginary * imaginary) / atoms
        if f2 is not None:
            # 2 sum_st Re(f_s f_t*) Re(ρ_s ρ_t*): the part of f'' f''
            real = rho_re @ f2
            imaginary = rho_im @ f2
            intensity_v += 2.0 * (real * real + imaginary * imaginary) / atoms
        theta = np.arcsin(np.clip(lengths * self.wavelength / (4 * np.pi), 0.0, 1.0))
        factor = _lorentz_polarization(
            theta, self.lorentz, self.polarization, self.radiation
        )
        if factor is not None:
            intensity_v = intensity_v * factor
        if self.debye_waller is not None:
            s = lengths / (4 * np.pi)
            intensity_v = intensity_v * np.exp(-2 * self.debye_waller * s**2)
        angle = np.degrees(2 * theta)
        which = np.searchsorted(edges, angle, side="right") - 1
        inside = (which >= 0) & (which < self.bins)
        return np.bincount(which[inside], intensity_v[inside], self.bins)

    def __transformed(
        self,
        system: System,
        names: list[str],
        index: np.ndarray,
        edges: np.ndarray,
        progress: Any,
        cancel: Any,
        token: Any,
    ) -> np.ndarray:
        """The intensity in the bins of 2θ from the sums over the atoms at the
        modes of the box, tile by tile of the half space: q = 2π m B with
        integer m, so q . r = 2π m . f, f the fractional coordinates."""
        box = system.box
        matrix = np.asarray(box.matrix, dtype=np.float64)
        reciprocal = _reciprocal_rows(matrix)
        fractional = (np.asarray(system["positions"]) - box.origin) @ np.linalg.inv(
            matrix
        )
        reach = np.ceil(
            self.__q_max * np.linalg.norm(matrix, axis=1) / (2 * np.pi)
        ).astype(np.int64)
        # weights that do not depend on q take one transform of all atoms
        constant = all(e in self.weights or self.radiation == "neutron" for e in names)
        if constant:
            weight = self.__weights(names, np.zeros(1))[:, 0]
            strengths = [weight[index]]
        else:
            strengths = [(index == t).astype(np.float64) for t in range(len(names))]
        f2 = None if constant else self.__imaginary(names)
        smallest = float(np.linalg.svd(reciprocal, compute_uv=False).min())
        tiles = [
            (first, last)
            for first, last in _tiles(reach)
            if self.__reaches(first, last, smallest)
        ]
        # a grid through the first atom: moving all atoms changes the phases
        # of the sums alike, not the intensity
        relative = fractional - fractional[0]
        steps = None if self.method == "nufft" else _grid_steps(relative)
        report = _Report(
            progress, 0 if steps is not None else len(tiles) * len(strengths)
        )
        if steps is not None:
            transform = _GridTransform(relative * steps, tuple(steps), cancel)
            spectra = [transform.spectrum(s) for s in strengths]
        else:
            precision = max(1e-14, self.tolerance / math.sqrt(len(system)))
            transform = _NonUniformTransform(fractional, precision, report, token)
        intensity = np.zeros(self.bins)
        for first, last in tiles:
            if cancel is not None and cancel.cancelled:
                raise Cancelled("the powder pattern was cancelled")
            # the cube of modes around the middle of the tile, which may reach
            # one mode beyond it, cut to the tile
            center = (first + last) // 2
            half = last - center
            cut = tuple(
                slice(f - c + m, g - c + m + 1)
                for f, g, c, m in zip(first, last, center, half)
            )
            axes = [np.arange(first[e], last[e] + 1) for e in range(3)]
            h, k, l = np.meshgrid(*axes, indexing="ij", sparse=True)  # noqa: E741
            q = h[..., None] * reciprocal[0] + k[..., None] * reciprocal[1]
            q = q + l[..., None] * reciprocal[2]
            length = np.sqrt(q[..., 0] ** 2 + q[..., 1] ** 2 + q[..., 2] ** 2)
            del q
            # the vectors of the half space: h > 0, or h = 0 and k > 0, or
            # h = k = 0 and l > 0, as the direct sums take them
            half_space = (
                (h > 0) | ((h == 0) & (k > 0)) | ((h == 0) & (k == 0) & (l > 0))
            )
            keep = half_space & (length <= self.__q_max)
            if steps is not None:
                cubes = [transform.gather(s, center, half)[cut] for s in spectra]
            else:
                cubes = [transform(s, [center], half)[0][cut] for s in strengths]
            # the transforms sum exp(-i q.r), the densities exp(i q.r)
            rho = np.stack([c[keep] for c in cubes], axis=1)
            lengths = length[keep]
            weights = (
                np.ones((1, len(lengths)))
                if constant
                else self.__weights(names, lengths)
            )
            intensity += self.__binned(
                lengths, weights, f2, rho.real, -rho.imag, len(system), edges
            )
        report.finish()
        return intensity

    def __reaches(self, first: np.ndarray, last: np.ndarray, smallest: float) -> bool:
        """Whether a tile of modes may hold a vector within q_max: the nearest
        point of its box of modes to the origin, by the smallest singular
        value of the reciprocal vectors."""
        nearest = np.where(first > 0, first, np.where(last < 0, -last, 0))
        return bool(smallest * np.linalg.norm(nearest) <= self.__q_max)


# CODATA 2018, SI: the mass of the electron in kg and the speed of light in m/s
_ELECTRON_MASS = 9.1093837015e-31
_LIGHT = 299792458.0


def _electron_wavelength(voltage: float) -> float:
    """The relativistic wavelength in Å of electrons accelerated through a
    voltage in kV."""
    energy = ELEMENTARY_CHARGE * voltage * 1e3  # J
    momentum = np.sqrt(
        2.0
        * _ELECTRON_MASS
        * energy
        * (1.0 + energy / (2.0 * _ELECTRON_MASS * _LIGHT**2))
    )
    return float(PLANCK_SI / momentum * 1e10)


def _interval(start: np.ndarray, step: np.ndarray, radius: float):
    """The parameters t of the lines start + t step inside a sphere of a radius
    around the origin, as (low, high, crossed), one line per row of start."""
    a = float(step @ step)
    p = start @ step / a
    disc = p * p - (np.einsum("ij,ij->i", start, start) - radius * radius) / a
    crossed = disc > 0.0
    root = np.sqrt(np.where(crossed, disc, 0.0))
    return -p - root, -p + root, crossed


@dataclass(frozen=True)
class ElectronDiffractionResult(Result):
    """An electron diffraction pattern.

    Attributes
    ----------
    k : numpy.ndarray
        (M, 3) float64 reciprocal lattice vectors of the box on the Ewald
        sphere, Cartesian, in 1/Å without the factor 2π, so that a spot of
        spacing d lies at 1/d; the transmitted beam at the origin among them.
    hkl : numpy.ndarray
        (M, 3) int32 indices of each vector on the reciprocal lattice of the
        box.
    intensity : numpy.ndarray
        (M,) float64 intensity of each vector per atom, the squared amplitude
        divided by the number of atoms, in Å².
    plane : numpy.ndarray
        (M, 2) float64 components of each vector along the two axes of the
        pattern, in 1/Å.
    axes : numpy.ndarray
        (2, 3) float64 unit vectors of the plane of the pattern, perpendicular
        to the zone axis: the first box vector that is not along the zone
        axis, made perpendicular to it, then the zone axis crossed with it.
    zone_axis : numpy.ndarray
        (3,) float64 unit vector of the zone axis.
    wavelength : float64
        Wavelength of the electrons in Å.
    """

    k: np.ndarray
    hkl: np.ndarray
    intensity: np.ndarray
    plane: np.ndarray
    axes: np.ndarray
    zone_axis: np.ndarray
    wavelength: float


class ElectronDiffraction:
    """The selected area electron diffraction pattern of a periodic system:
    the scattering of the reciprocal lattice vectors of its box that lie on
    the Ewald sphere of the beam, each atom weighted by its scattering factor
    for electrons, in the kinematic approximation.

    Parameters
    ----------
    zone_axis : tuple of float64, optional
        Cartesian direction from the sample toward the source, the beam going
        the other way. Default (0, 0, 1).
    voltage : float64, optional
        Accelerating voltage of the electrons in kV, which sets their
        wavelength. Default 200.
    k_max : float64, optional
        Largest length of the vectors in 1/Å, 1/d of the finest spacing d,
        at most 4. Default 1.7.
    thickness : float64, optional
        Thickness in 1/Å of the shell around the Ewald sphere within which a
        vector counts as on it. Default 0.01.
    """

    def __init__(
        self,
        zone_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        voltage: float = 200.0,
        k_max: float = 1.7,
        thickness: float = 0.01,
    ):
        axis = np.asarray(zone_axis, dtype=np.float64)
        if axis.shape != (3,) or not np.isfinite(axis).all() or not axis.any():
            raise InvalidParameter(
                "zone_axis must be three finite numbers, not all zero"
            )
        if not voltage > 0:
            raise InvalidParameter(f"voltage must be positive, not {voltage!r}")
        if not 0 < k_max <= 4.0:
            raise InvalidParameter(
                f"k_max must be above 0 and at most 4 1/Å, where the scattering "
                f"factors of electrons end, not {k_max!r}"
            )
        if not thickness > 0:
            raise InvalidParameter(f"thickness must be positive, not {thickness!r}")
        self.zone_axis = tuple(float(v) for v in axis)
        self.voltage = float(voltage)
        self.k_max = float(k_max)
        self.thickness = float(thickness)
        self.wavelength = _electron_wavelength(self.voltage)

    def compute(
        self,
        system: System,
        *,
        progress: Any = None,
        cancel: Any = None,
    ) -> ElectronDiffractionResult:
        """The pattern of a system.

        Parameters
        ----------
        system : System
            The atoms, with an ``element`` column, in a box periodic in
            every direction.

        Returns
        -------
        ElectronDiffractionResult
            The pattern.

        Raises
        ------
        MissingProperty
            Without an ``element`` column.
        InvalidParameter
            For an element without a scattering factor, or a box that is not
            periodic.
        """
        if "element" not in system.table.columns:
            raise MissingProperty("electron diffraction needs an element column")
        box = system.box
        if not np.all(box.pbc):
            raise InvalidParameter(
                "electron diffraction needs a box periodic in every direction"
            )
        matrix = np.ascontiguousarray(box.matrix, dtype=np.float64)
        reciprocal = np.linalg.inv(matrix).T  # rows b_i, a_i . b_j = δ_ij
        zone = np.array(self.zone_axis) / np.linalg.norm(self.zone_axis)
        radius = 1.0 / self.wavelength
        center = zone * radius
        half = self.thickness / 2
        hkl = self.__shell(matrix, reciprocal, center, radius, half)
        k = hkl @ reciprocal
        length = np.sqrt(np.einsum("ij,ij->i", k, k))
        symbols = system["element"]
        names = sorted(set(symbols.tolist()))
        index = np.searchsorted(np.array(names), symbols).astype(np.int32)
        factors = electron_form_factors(names, 2.0 * np.pi * length)  # q = 4π s
        rho_re, rho_im = _native.wave_densities_at(
            np.ascontiguousarray(system["positions"]),
            matrix,
            index,
            len(names),
            hkl,
            progress,
            _native_token(cancel),
        )
        real = np.einsum("tv,vt->v", factors, rho_re)
        imaginary = np.einsum("tv,vt->v", factors, rho_im)
        intensity = (real * real + imaginary * imaginary) / len(system)
        # the axes of the plane: the first box vector not along the zone axis
        for a in matrix:
            u = a - (a @ zone) * zone
            if np.linalg.norm(u) > 1e-6 * np.linalg.norm(a):
                break
        u /= np.linalg.norm(u)
        axes = np.array([u, np.cross(zone, u)])
        return ElectronDiffractionResult(
            k=k,
            hkl=hkl,
            intensity=intensity,
            plane=k @ axes.T,
            axes=axes,
            zone_axis=zone,
            wavelength=self.wavelength,
        )

    def __shell(self, matrix, reciprocal, center, radius, half) -> np.ndarray:
        """The indices (M, 3) int32 of the vectors K of the box, |K| < k_max,
        whose distance from the center of the Ewald sphere lies within half of
        the thickness of its radius, by the lines of l of each (h, k)."""
        k_max = self.k_max
        reach = np.ceil(k_max * np.linalg.norm(matrix, axis=1)).astype(np.int64)
        h, k = np.meshgrid(
            np.arange(-reach[0], reach[0] + 1),
            np.arange(-reach[1], reach[1] + 1),
            indexing="ij",
        )
        h, k = h.ravel(), k.ravel()
        start = h[:, None] * reciprocal[0] + k[:, None] * reciprocal[1]
        step = reciprocal[2]
        low, high, inside = _interval(start, step, k_max)
        outer_low, outer_high, crossed = _interval(start - center, step, radius + half)
        low, high = np.maximum(low, outer_low), np.minimum(high, outer_high)
        keep = inside & crossed & (low < high)
        inner_low, inner_high, hollow = _interval(start - center, step, radius - half)
        # the parts of [low, high] outside the inner sphere, widened by one
        # index and sifted below
        parts = []
        for first, last in (
            (low, np.where(hollow, np.minimum(high, inner_low), high)),
            (np.where(hollow, np.maximum(low, inner_high), high), high),
        ):
            first, last = np.floor(first) - 1, np.ceil(last) + 1
            ok = keep & (first <= last)
            count = np.where(ok, last - first + 1, 0).astype(np.int64)
            column = np.repeat(np.arange(len(h)), count)
            offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
            parts.append(
                np.column_stack(
                    [h[column], k[column], first[column].astype(np.int64) + offset]
                )
            )
        hkl = np.unique(np.concatenate(parts), axis=0)
        vectors = hkl @ reciprocal
        r2 = np.einsum("ij,ij->i", vectors - center, vectors - center)
        on = (
            (np.einsum("ij,ij->i", vectors, vectors) < k_max * k_max)
            & (r2 > (radius - half) ** 2)
            & (r2 < (radius + half) ** 2)
        )
        return np.ascontiguousarray(hkl[on], dtype=np.int32)
