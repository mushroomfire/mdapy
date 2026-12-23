# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The luminescence and absorption lineshapes of point defects: the
displacement between the structures of two electronic states, the Huang-Rhys
factors of the phonons of the ground state, the lineshape by the generating
function, and the configuration coordinate diagram in one dimension with the
overlaps of displaced and distorted oscillators."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._force_constants import ForceConstants
from mdapy.properties._phonons import Phonons, _kinds, _masses

# hbar^2 in eV amu Å²: the quantum of a mode of the eigenvalue x in eV/(Å² amu)
# is sqrt(_HBAR2 x), and its Huang-Rhys factor quantum q² / (2 _HBAR2)
_HBAR2 = (units.PLANCK / (2 * math.pi)) ** 2 / units.AMU_A2_PER_PS2_TO_EV

# modes of a smaller quantum (eV) are no vibrations: the structure is no minimum
_SOFT = 1e-4

# what is left out of a lineshape: exp(-_SMALL)
_SMALL = 30.0

# the most points of a lineshape
_POINTS = 2**22

# the most levels of an oscillator: beyond some 700 the lowest one is zero in
# double precision where the highest is not
_LEVELS = 600


@dataclass(frozen=True)
class DisplacementResult(Result):
    """How the atoms of a defect move from the structure of one electronic
    state to that of another.

    Attributes
    ----------
    displacement : numpy.ndarray
        (N, 3) float64 displacement of each atom from the ground to the
        excited structure in Å, without the common translation.
    delta_r : float64
        The root of the sum of the squares of the displacements in Å.
    delta_q : float64
        The same with each square times the mass of the atom, in amu^(1/2) Å.
    ground : System
        The ground structure.
    """

    displacement: np.ndarray
    delta_r: float
    delta_q: float
    ground: System = field(repr=False)

    def columns(self) -> dict[str, np.ndarray]:
        """The displacement of each atom, ``displacement``."""
        return {"displacement": self.displacement}

    def along(self, fractions: ArrayLike) -> list[System]:
        """Structures on the straight path between the two.

        Parameters
        ----------
        fractions : array_like
            (P,) float64 places on the path: 0 the ground structure, 1 the
            excited one. Times ``delta_q`` they are the coordinates of
            ``configuration_coordinate``.

        Returns
        -------
        list of System
            The structure at each place, with the columns of the ground
            structure.
        """
        fractions = np.atleast_1d(np.asarray(fractions, dtype=float))
        if fractions.ndim != 1 or not np.isfinite(fractions).all():
            raise InvalidParameter("fractions are finite numbers")
        start = self.ground["positions"]
        return [
            self.ground.with_columns(positions=start + x * self.displacement)
            for x in fractions
        ]


@dataclass(frozen=True)
class LineshapeResult(Result):
    """A luminescence or absorption band.

    Attributes
    ----------
    energies : numpy.ndarray
        (P,) float64 photon energies in eV, ascending and equally spaced.
    intensity : numpy.ndarray
        (P,) float64 intensity in 1/eV, its integral 1: the photons emitted
        per time and energy, or the absorption cross-section.
    spectral : numpy.ndarray
        (P,) float64 the spectral function in 1/eV: the intensity without
        the factor of the photon energy, its integral 1 but for the ends of
        the Lorentzians.
    kind : str
        ``"luminescence"`` or ``"absorption"``.
    zero_phonon_line : float64
        The energy of the zero-phonon line in eV.
    temperature : float64
        The temperature in K.
    debye_waller : float64
        The part of the zero-phonon line in ``spectral``, from 0 to 1.
    zero_phonon_weight : float64
        The part of the zero-phonon line in ``intensity``, from 0 to 1.
    """

    energies: np.ndarray
    intensity: np.ndarray
    spectral: np.ndarray
    kind: str
    zero_phonon_line: float
    temperature: float
    debye_waller: float
    zero_phonon_weight: float


@dataclass(frozen=True)
class HuangRhysResult(Result):
    """The coupling of an electronic transition to the phonons of the ground
    state.

    Attributes
    ----------
    energies : numpy.ndarray
        (3N - 3,) float64 quantum of each mode in eV, ascending, the three
        translations left out.
    vectors : numpy.ndarray
        (3N - 3, N, 3) float64 polarization vector of each mode, normalized
        over the atoms; atom i moves along its vector over the root of its
        mass.
    q : numpy.ndarray
        (3N - 3,) float64 displacement along each mode in amu^(1/2) Å.
    partial : numpy.ndarray
        (3N - 3,) float64 Huang-Rhys factor of each mode, the mean number of
        its phonons that the transition makes at 0 K.
    total : float64
        The Huang-Rhys factor, the sum of ``partial``.
    delta_q : float64
        The length of ``q`` in amu^(1/2) Å.
    relaxation_energy : float64
        The energy in eV that the phonons take on average, the sum of
        ``partial`` times ``energies``: that of the ground state between the
        two structures.
    effective_energy : float64
        The quantum in eV of an oscillator with the curvature of the ground
        state along the displacement.
    """

    energies: np.ndarray
    vectors: np.ndarray = field(repr=False)
    q: np.ndarray
    partial: np.ndarray
    total: float
    delta_q: float
    relaxation_energy: float
    effective_energy: float

    def spectral_function(
        self, energies: ArrayLike, *, smearing: float = 0.006
    ) -> np.ndarray:
        """The Huang-Rhys factor per phonon energy, each mode a Gaussian.

        Parameters
        ----------
        energies : array_like
            (P,) float64 phonon energies in eV.
        smearing : float64, optional
            Standard deviation of each Gaussian in eV. Default 0.006.

        Returns
        -------
        numpy.ndarray
            (P,) float64 spectral function in 1/eV, its integral ``total``.
        """
        if not (smearing > 0 and math.isfinite(smearing)):
            raise InvalidParameter(f"smearing must be positive, not {smearing!r}")
        x = np.atleast_1d(np.asarray(energies, dtype=float))
        out = np.zeros(x.shape)
        for quantum, factor in zip(self.energies, self.partial):
            out += factor * np.exp(-0.5 * ((x - quantum) / smearing) ** 2)
        return out / (smearing * math.sqrt(2 * math.pi))

    def debye_waller(self, temperature: float = 0.0) -> float:
        """The part of the zero-phonon line in the spectral function.

        Parameters
        ----------
        temperature : float64, optional
            Temperature in K. Default 0.

        Returns
        -------
        float64
            The Debye-Waller factor, from 0 to 1.
        """
        thermal = 1 + 2 * _occupation(self.energies, temperature)
        return math.exp(-float(self.partial @ thermal))

    def luminescence(
        self,
        zero_phonon_line: float,
        *,
        temperature: float = 0.0,
        width: float = 0.002,
        smearing: float = 0.006,
    ) -> LineshapeResult:
        """The luminescence band.

        Parameters
        ----------
        zero_phonon_line : float64
            The energy of the zero-phonon line in eV.
        temperature : float64, optional
            Temperature of the phonons in K. Default 0.
        width : float64, optional
            Full width at half maximum of the zero-phonon line, a
            Lorentzian, in eV. Default 0.002.
        smearing : float64, optional
            Standard deviation in eV of the Gaussian that each mode of the
            cell stands for; 0 for sharp modes. Default 0.006.

        Returns
        -------
        LineshapeResult
            The band against the photon energy.
        """
        return self.__band(
            "luminescence", zero_phonon_line, temperature, width, smearing
        )

    def absorption(
        self,
        zero_phonon_line: float,
        *,
        temperature: float = 0.0,
        width: float = 0.002,
        smearing: float = 0.006,
    ) -> LineshapeResult:
        """The absorption band, with the phonons of the ground state in both
        states.

        Parameters
        ----------
        zero_phonon_line : float64
            The energy of the zero-phonon line in eV.
        temperature : float64, optional
            Temperature of the phonons in K. Default 0.
        width : float64, optional
            Full width at half maximum of the zero-phonon line, a
            Lorentzian, in eV. Default 0.002.
        smearing : float64, optional
            Standard deviation in eV of the Gaussian that each mode of the
            cell stands for; 0 for sharp modes. Default 0.006.

        Returns
        -------
        LineshapeResult
            The band against the photon energy.
        """
        return self.__band("absorption", zero_phonon_line, temperature, width, smearing)

    def __band(self, kind, line, temperature, width, smearing) -> LineshapeResult:
        width, smearing = _broadening(width, smearing)
        occupation = _occupation(self.energies, temperature)
        coupled = self.partial > 1e-15 * max(self.total, 1e-300)
        e, s = self.energies[coupled], self.partial[coupled]
        thermal = 1 + 2 * occupation[coupled]
        whole = float(s @ thermal)

        def signal(t: np.ndarray) -> np.ndarray:
            angle = np.outer(t, e)
            sums = np.cos(angle) @ (s * thermal) - 1j * (np.sin(angle) @ s)
            return np.exp(np.exp(-0.5 * (smearing * t) ** 2) * sums - whole)

        # the phonon energy has the mean s.e and the variance below; the
        # negative side is the positive one times exp(-energy / kT)
        mean = float(s @ e)
        spread = math.sqrt(float((s * thermal) @ (e**2 + smearing**2)))
        reach = 10 * spread + 10 * float(e.max(initial=0.0))
        below = min(reach, _SMALL * units.BOLTZMANN * float(temperature))
        return _lineshape(
            kind, line, float(temperature), math.exp(-whole), signal,
            lambda t: math.exp(-whole), len(e),
            -below - 10 * smearing, mean + reach + 10 * smearing, width, smearing,
        )  # fmt: skip


@dataclass(frozen=True)
class ConfigurationCoordinateResult(Result):
    """The configuration coordinate diagram of two electronic states in one
    dimension.

    Attributes
    ----------
    coordinates : numpy.ndarray
        (P,) float64 the coordinates given, in amu^(1/2) Å.
    ground_energies, excited_energies : numpy.ndarray
        (P,) float64 the energies given of the two states in eV.
    ground_curve, excited_curve : numpy.ndarray
        (degree + 1,) float64 coefficients of the polynomial fitted to each,
        from the constant upward, in eV and amu^(1/2) Å.
    ground_minimum, excited_minimum : float64
        The coordinate of the minimum of each in amu^(1/2) Å.
    delta_q : float64
        The distance between the minima in amu^(1/2) Å.
    ground_quantum, excited_quantum : float64
        The quantum in eV of the oscillator with the curvature of each state
        at its minimum.
    zero_phonon_line : float64
        The energy of the excited minimum less that of the ground one in eV.
    vertical_absorption, vertical_emission : float64
        The difference of the two states in eV at the minimum of the ground
        state and at that of the excited one.
    huang_rhys_absorption, huang_rhys_emission : float64
        The Huang-Rhys factor with the quantum of the state that the
        transition ends in: of absorption the excited one, of emission the
        ground one.
    residual : float64
        The largest difference in eV of the energies given from the curves.
    """

    coordinates: np.ndarray
    ground_energies: np.ndarray
    excited_energies: np.ndarray
    ground_curve: np.ndarray
    excited_curve: np.ndarray
    ground_minimum: float
    excited_minimum: float
    delta_q: float
    ground_quantum: float
    excited_quantum: float
    zero_phonon_line: float
    vertical_absorption: float
    vertical_emission: float
    huang_rhys_absorption: float
    huang_rhys_emission: float
    residual: float

    def luminescence(
        self,
        zero_phonon_line: float | None = None,
        *,
        temperature: float = 0.0,
        width: float = 0.002,
        smearing: float = 0.006,
    ) -> LineshapeResult:
        """The luminescence band, from the oscillator of the excited state to
        that of the ground state.

        Parameters
        ----------
        zero_phonon_line : float64, optional
            The energy of the zero-phonon line in eV. Default the
            ``zero_phonon_line`` of the diagram.
        temperature : float64, optional
            Temperature in K of the oscillator the transition starts from.
            Default 0.
        width : float64, optional
            Full width at half maximum of each line, a Lorentzian, in eV.
            Default 0.002.
        smearing : float64, optional
            Standard deviation in eV of the Gaussian of a line of one
            phonon, that of n phonons the root of n times as wide. Default
            0.006.

        Returns
        -------
        LineshapeResult
            The band against the photon energy.
        """
        return self.__band(
            "luminescence", zero_phonon_line, temperature, width, smearing
        )

    def absorption(
        self,
        zero_phonon_line: float | None = None,
        *,
        temperature: float = 0.0,
        width: float = 0.002,
        smearing: float = 0.006,
    ) -> LineshapeResult:
        """The absorption band, from the oscillator of the ground state to
        that of the excited state.

        Parameters
        ----------
        zero_phonon_line : float64, optional
            The energy of the zero-phonon line in eV. Default the
            ``zero_phonon_line`` of the diagram.
        temperature : float64, optional
            Temperature in K of the oscillator the transition starts from.
            Default 0.
        width : float64, optional
            Full width at half maximum of each line, a Lorentzian, in eV.
            Default 0.002.
        smearing : float64, optional
            Standard deviation in eV of the Gaussian of a line of one
            phonon, that of n phonons the root of n times as wide. Default
            0.006.

        Returns
        -------
        LineshapeResult
            The band against the photon energy.
        """
        return self.__band("absorption", zero_phonon_line, temperature, width, smearing)

    def __band(self, kind, line, temperature, width, smearing) -> LineshapeResult:
        width, smearing = _broadening(width, smearing)
        line = self.zero_phonon_line if line is None else line
        initial, final = self.excited_quantum, self.ground_quantum
        shift = self.excited_minimum - self.ground_minimum
        if kind == "absorption":
            initial, final, shift = final, initial, -shift
        ratio = float(_occupation(np.array([initial]), temperature)[0])
        ratio = ratio / (1 + ratio)  # exp(-initial / kT)
        levels = 1 if ratio == 0 else 1 + math.ceil(-_SMALL / math.log(ratio))
        if levels > _LEVELS:
            raise InvalidParameter(
                f"{levels} levels of {initial:.2g} eV are occupied at this temperature: "
                "the oscillator is too soft"
            )
        occupied = (1 - ratio) * ratio ** np.arange(levels)
        overlaps = _complete_overlaps(shift, initial, final, occupied)
        weights = overlaps**2 * occupied
        m, n = np.indices(weights.shape)
        zero = float(weights[m == n].sum())
        weights /= weights.sum()  # 1, but for 1e-10
        kept = weights > 1e-14
        weight = weights[kept] + 0j
        energy = (m * final - n * initial)[kept]
        variance = smearing**2 * np.abs(m - n)[kept]
        still = (m == n)[kept]

        def signal(t: np.ndarray) -> np.ndarray:
            if smearing > 0:
                damping = np.outer(0.5 * t**2, variance)
                return np.exp(-1j * np.outer(t, energy) - damping) @ weight
            # over the levels of each oscillator, not over the pairs
            ends = np.exp(-1j * np.outer(t, final * np.arange(len(weights))))
            starts = np.exp(1j * np.outer(t, initial * np.arange(levels)))
            return ((ends @ (weights + 0j)) * starts).sum(axis=1)

        def late(t: np.ndarray) -> np.ndarray:  # the lines without a width
            return np.exp(-1j * np.outer(t, energy[still])) @ weight[still]

        reach = 10 * math.sqrt(float(variance.max()))
        return _lineshape(
            kind, line, float(temperature), zero, signal, late, len(weight),
            min(0.0, float(energy.min())) - reach,
            max(0.0, float(energy.max())) + reach, width, smearing,
        )  # fmt: skip


def _occupation(quanta: np.ndarray, temperature: float) -> np.ndarray:
    """The mean number of phonons of each quantum in eV."""
    temperature = float(temperature)
    if not (temperature >= 0 and math.isfinite(temperature)):
        raise InvalidParameter(f"temperature must not be negative, not {temperature!r}")
    if temperature == 0:
        return np.zeros(len(quanta))
    x = np.minimum(quanta / (units.BOLTZMANN * temperature), 700.0)
    return 1 / np.expm1(x)


def _broadening(width: float, smearing: float) -> tuple[float, float]:
    width, smearing = float(width), float(smearing)
    if not (width > 0 and math.isfinite(width)):
        raise InvalidParameter(f"width must be positive, not {width!r}")
    if not (smearing >= 0 and math.isfinite(smearing)):
        raise InvalidParameter(f"smearing must not be negative, not {smearing!r}")
    return width, smearing


def _lineshape(
    kind: str,
    line: float,
    temperature: float,
    zero: float,
    signal: Callable[[np.ndarray], np.ndarray],
    late: Callable[[np.ndarray], np.ndarray | float],
    terms: int,
    low: float,
    high: float,
    width: float,
    smearing: float,
) -> LineshapeResult:
    """The band of the generating function signal(t), t in 1/eV, a sum of terms
    exponentials: the distribution of the energy that the phonons take, which
    lies between low and high (eV), as a Fourier integral, and with it the
    photons. late(t) is what is left of the signal once a smearing has
    dephased the phonons, zero the weight of the zero-phonon line."""
    line = float(line)
    if not (line > 0 and math.isfinite(line)):
        raise InvalidParameter(f"zero_phonon_line must be positive, not {line!r}")
    # the damping of the longest time, half a period, is exp(-_SMALL)
    step = 0.5 * width * math.pi / _SMALL
    # the ends of the Lorentzians come back at the other side of the period:
    # it takes the band and its length on both sides, which are then cut off
    low, high = low - 100 * width, high + 100 * width
    below, shown = math.ceil(-low / step), math.ceil((high - low) / step)
    if 3 * shown > _POINTS:
        raise InvalidParameter(
            f"a band of {high - low:.3g} eV with lines {width:.3g} eV wide takes "
            f"{shown} points: take a larger width"
        )
    count = 2 ** math.ceil(math.log2(3 * shown))
    t = np.arange(count // 2 + 1) * (2 * math.pi / (count * step))
    values = np.empty(len(t), dtype=complex)
    active = len(t)
    if smearing > 0:
        active = min(active, int(np.searchsorted(smearing * t, 9.0)))
    chunk = max(1, 4_000_000 // max(terms, 1))
    for start in range(0, len(t), chunk):
        part = np.arange(start, min(start + chunk, len(t)))
        early = part < active
        values[part[early]] = signal(t[part[early]])
        values[part[~early]] = late(t[part[~early]])
    values *= np.exp(-0.5 * width * t - 1j * below * step * t)
    phonon = (np.arange(shown) - below) * step
    spectral = np.fft.irfft(values, count)[:shown] / step
    if kind == "luminescence":
        energies, spectral, power = (line - phonon)[::-1], spectral[::-1], 3
    else:
        energies, power = line + phonon, 1
    light = energies > 0
    energies, spectral = energies[light], np.maximum(spectral[light], 0.0)
    intensity = energies**power * spectral
    norm = float(intensity.sum()) * step
    return LineshapeResult(
        energies=energies,
        intensity=intensity / norm,
        spectral=spectral,
        kind=kind,
        zero_phonon_line=line,
        temperature=temperature,
        debye_waller=zero,
        zero_phonon_weight=zero * line**power / norm,
    )


def _levels(y: np.ndarray, count: int) -> np.ndarray:
    """(count, G) the first eigenfunctions of an oscillator at the coordinates y
    in units of its length, normalized over y."""
    out = np.empty((max(count, 2), len(y)))
    out[0] = math.pi**-0.25 * np.exp(-0.5 * y * y)
    out[1] = math.sqrt(2) * y * out[0]
    for k in range(2, count):
        out[k] = math.sqrt(2 / k) * y * out[k - 1] - math.sqrt((k - 1) / k) * out[k - 2]
    return out[:count]


def _overlaps(shift: float, initial: float, final: float, m: int, n: int) -> np.ndarray:
    """(m, n) the overlaps of the first m levels of an oscillator of the
    quantum final (eV) around 0 with the first n levels of one of the quantum
    initial around shift (amu^(1/2) Å), as sums over a grid. Recursions from one
    overlap to the next lose every digit between high levels. The sums are exact
    to rounding: a level k reaches no further than sqrt(2k + 1) + 8 lengths, in
    space and, over them, in wave vectors."""
    scales = math.sqrt(final / _HBAR2), math.sqrt(initial / _HBAR2)
    reaches = math.sqrt(2 * m - 1) + 8, math.sqrt(2 * n - 1) + 8
    low = max(-reaches[0] / scales[0], shift - reaches[1] / scales[1])
    high = min(reaches[0] / scales[0], shift + reaches[1] / scales[1])
    if low >= high:
        return np.zeros((m, n))
    waves = reaches[0] * scales[0] + reaches[1] * scales[1]
    x = np.linspace(low, high, math.ceil((high - low) * waves / (2 * math.pi)) + 2)
    first = _levels(scales[0] * x, m)
    second = _levels(scales[1] * (x - shift), n)
    return (first @ second.T) * (math.sqrt(scales[0] * scales[1]) * (x[1] - x[0]))


def _complete_overlaps(
    shift: float, initial: float, final: float, occupied: np.ndarray
) -> np.ndarray:
    """The overlaps with as many final levels as the occupied initial ones
    reach."""
    m = 32
    while True:
        overlaps = _overlaps(shift, initial, final, m, len(occupied))
        missing = 1 - float((overlaps**2).sum(axis=0) @ occupied) / occupied.sum()
        if abs(missing) < 1e-10:
            return overlaps
        if m == _LEVELS:
            raise InvalidParameter(
                f"the transition ends in more than {_LEVELS} levels of {final:.2g} eV: "
                "the two states lie too far apart for this model"
            )
        m = min(2 * m, _LEVELS)


def _displacement(ground: System, excited: System, masses: np.ndarray) -> np.ndarray:
    """(N, 3) the displacements between two structures, their mean by mass
    zero."""
    if len(ground) == 0 or len(ground) != len(excited):
        raise InvalidParameter(
            f"the two structures hold the same atoms, not {len(ground)} and "
            f"{len(excited)}"
        )
    cell = ground.box.matrix
    if (ground.box.pbc != excited.box.pbc).any() or not np.allclose(
        excited.box.matrix, cell, rtol=0.0, atol=1e-6 * np.abs(cell).max()
    ):
        raise InvalidParameter("the two structures must be in the same box")
    for name in ("element", "type"):
        if name in ground.table.columns and name in excited.table.columns:
            before, after = (
                s.table[name].cast(str).to_list() for s in (ground, excited)
            )
            if before != after:
                raise InvalidParameter(
                    f"the atoms of the two structures differ in their {name}: they "
                    "must come in the same order"
                )
    apart = excited["positions"] - ground["positions"]
    # from the first atom, so that a common translation of any length does not
    # take the atoms to different images
    apart = ground.box.minimum_image(apart - apart[0])
    return apart - masses @ apart / masses.sum()


def configuration_displacement(ground: System, excited: System) -> DisplacementResult:
    """The displacement between the relaxed structures of two electronic
    states.

    Parameters
    ----------
    ground : System
        The structure of the ground state; each atom needs an element or a
        mass.
    excited : System
        That of the excited state: the same atoms in the same order and box,
        in any periodic images and shifted as a whole or not.

    Returns
    -------
    DisplacementResult
        The displacement of each atom, and its length with and without the
        masses.

    Raises
    ------
    InvalidParameter
        For structures that differ in their atoms or their box, or atoms
        without a mass.
    """
    masses = _masses(ground)
    d = _displacement(ground, excited, masses)
    square = (d**2).sum(axis=1)
    return DisplacementResult(
        displacement=d,
        delta_r=math.sqrt(float(square.sum())),
        delta_q=math.sqrt(float(masses @ square)),
        ground=ground,
    )


def _hessian(
    constants: "Phonons | ForceConstants | ArrayLike", ground: System
) -> np.ndarray:
    """(3N, 3N) the force constants of the atoms of a cell that move alike in
    every image, in eV/Å²."""
    n = len(ground)
    if isinstance(constants, (Phonons, ForceConstants)):
        if len(constants.cell) != n or (_kinds(constants.cell) != _kinds(ground)).any():
            raise InvalidParameter(
                "the force constants are of a cell with other atoms than the ground "
                "structure"
            )
        block = (
            constants.force_constants
            if isinstance(constants, Phonons)
            else constants.second
        )
        block = block.reshape(n, -1, n, 3, 3).sum(axis=1)
    else:
        block = np.asarray(constants, dtype=float)
        if block.shape == (3 * n, 3 * n):
            block = block.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
        elif block.shape != (n, n, 3, 3):
            raise InvalidParameter(
                f"force constants of {n} atoms are ({n}, {n}, 3, 3) or ({3 * n}, "
                f"{3 * n}), not {block.shape}"
            )
    matrix = block.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    if not np.isfinite(matrix).all():
        raise InvalidParameter("the force constants must be finite")
    if np.abs(matrix - matrix.T).max() > 0.1 * np.abs(matrix).max():
        raise InvalidParameter("the force constants are not symmetric in the two atoms")
    return 0.5 * (matrix + matrix.T)


def huang_rhys(
    ground: System,
    force_constants: "Phonons | ForceConstants | ArrayLike",
    *,
    excited: System | None = None,
    force_difference: ArrayLike | None = None,
) -> HuangRhysResult:
    """The Huang-Rhys factors of an electronic transition of a defect, for
    each phonon of the ground state in its cell.

    Parameters
    ----------
    ground : System
        The relaxed structure of the ground state; each atom needs an element
        or a mass.
    force_constants : Phonons, ForceConstants or array_like
        The force constants of the ground state in the cell of ``ground``,
        its atoms in the same order: of ``phonons(ground, calculator,
        supercell=1)``, of ``read_force_constants``, or an (N, N, 3, 3) or
        (3N, 3N) float64 array in eV/Å².
    excited : System, optional
        The relaxed structure of the excited state, as for
        ``configuration_displacement``.
    force_difference : array_like, optional
        Instead of ``excited``, (N, 3) float64 forces of the excited state
        less those of the ground state in eV/Å, both at the same positions:
        the relaxed ones of the excited state, where they are those that the
        force constants of the ground state give; at the relaxed ones of the
        ground state the force constants of the excited state enter.

    Returns
    -------
    HuangRhysResult
        The quantum, the displacement and the Huang-Rhys factor of each mode,
        and the lineshapes.

    Raises
    ------
    InvalidParameter
        Unless one of ``excited`` and ``force_difference`` is given; for
        structures or arrays that do not match, or force constants with a
        mode, other than the three translations, that is not a vibration.
    """
    if (excited is None) == (force_difference is None):
        raise InvalidParameter("give either excited or force_difference")
    if len(ground) < 2:
        raise InvalidParameter("the ground structure needs two atoms or more")
    n = len(ground)
    masses = _masses(ground)
    matrix = _hessian(force_constants, ground)
    root = np.repeat(np.sqrt(masses), 3)
    # the modes across the three translations
    shifts = np.repeat(np.sqrt(masses), 3)[:, None] * np.tile(np.eye(3), (n, 1))
    across = np.linalg.qr(shifts, mode="complete")[0][:, 3:]
    values, vectors = np.linalg.eigh(
        across.T @ (matrix / np.outer(root, root)) @ across
    )
    energies = np.sign(values) * np.sqrt(_HBAR2 * np.abs(values))
    if energies[0] < _SOFT:
        raise InvalidParameter(
            f"{int((energies < _SOFT).sum())} modes besides the translations are no "
            f"vibrations, the lowest of {1000 * energies[0]:.2f} meV (negative: "
            "imaginary): the structure is not a minimum of these force constants, or "
            "turns freely"
        )
    vectors = (across @ vectors).T
    if excited is not None:
        q = vectors @ (root * _displacement(ground, excited, masses).reshape(-1))
    else:
        forces = np.asarray(force_difference, dtype=float)
        if forces.shape != (n, 3) or not np.isfinite(forces).all():
            raise InvalidParameter(f"force_difference is ({n}, 3) finite values")
        q = vectors @ (forces.reshape(-1) / root) / values
    partial = energies * q**2 / (2 * _HBAR2)
    square = float(q @ q)
    return HuangRhysResult(
        energies=energies,
        vectors=vectors.reshape(-1, n, 3),
        q=q,
        partial=partial,
        total=float(partial.sum()),
        delta_q=math.sqrt(square),
        relaxation_energy=float(partial @ energies),
        effective_energy=math.sqrt(float(energies**2 @ q**2) / square)
        if square > 0
        else math.nan,
    )


def _well(
    coordinates: np.ndarray, energies: np.ndarray, degree: int, name: str
) -> tuple[np.ndarray, float, float]:
    """The polynomial fitted to a curve, its minimum and the quantum there."""
    curve = np.polynomial.Polynomial.fit(coordinates, energies, degree)
    slope, bend = curve.deriv(), curve.deriv(2)
    # of the stationary points the lowest one with an upward curvature; it may
    # lie outside of the coordinates given, but no further than they reach
    points = slope.roots()
    points = points[np.abs(points.imag) < 1e-9].real
    # a last coefficient that is but rounding puts a root far away, beside which
    # the eigenvalues lose the digits of the others: Newton's steps restore them
    for _ in range(4):
        curvature = bend(points)
        curvature[curvature == 0] = np.inf
        points = points - slope(points) / curvature
    low, high = coordinates.min(), coordinates.max()
    points = points[(points > 2 * low - high) & (points < 2 * high - low)]
    points = points[bend(points) > 0]
    if len(points) == 0:
        raise InvalidParameter(
            f"the energies of the {name} state have no minimum on or near the path"
        )
    at = float(points[np.argmin(curve(points))])
    quantum = math.sqrt(_HBAR2 * float(bend(at)))
    coefficients = curve.convert().coef
    return np.pad(coefficients, (0, degree + 1 - len(coefficients))), at, quantum


def configuration_coordinate(
    coordinates: ArrayLike,
    ground_energies: ArrayLike,
    excited_energies: ArrayLike,
    *,
    degree: int = 2,
) -> ConfigurationCoordinateResult:
    """The configuration coordinate diagram of two electronic states from
    their energies on the path between their structures.

    Parameters
    ----------
    coordinates : array_like
        (P,) float64 places on the path in amu^(1/2) Å: the fractions of
        ``DisplacementResult.along`` times ``delta_q``.
    ground_energies, excited_energies : array_like
        (P,) float64 energy of each state there in eV.
    degree : int32, optional
        Degree of the polynomial fitted to each curve, from 2 to 6. Default
        2, a parabola.

    Returns
    -------
    ConfigurationCoordinateResult
        The minima, the quanta, the Huang-Rhys factors of both directions,
        and the lineshapes.

    Raises
    ------
    InvalidParameter
        For arrays that do not match, fewer coordinates than the polynomial
        has coefficients, another degree, or a curve without a minimum near
        the path.
    """
    x = np.array(coordinates, dtype=float)
    curves = [np.array(e, dtype=float) for e in (ground_energies, excited_energies)]
    if x.ndim != 1 or any(e.shape != x.shape for e in curves):
        raise InvalidParameter("coordinates and both energies are of one length")
    if not all(np.isfinite(a).all() for a in (x, *curves)):
        raise InvalidParameter("coordinates and energies must be finite")
    if degree not in range(2, 7):
        raise InvalidParameter(f"degree is an integer from 2 to 6, not {degree!r}")
    if len(np.unique(x)) < degree + 1:
        raise InvalidParameter(
            f"a polynomial of degree {degree} needs {degree + 1} coordinates or more"
        )
    fits = [_well(x, e, degree, s) for e, s in zip(curves, ("ground", "excited"))]
    (ground, at_ground, lower), (excited, at_excited, upper) = fits
    value = np.polynomial.polynomial.polyval
    square = (at_excited - at_ground) ** 2
    return ConfigurationCoordinateResult(
        coordinates=x,
        ground_energies=curves[0],
        excited_energies=curves[1],
        ground_curve=ground,
        excited_curve=excited,
        ground_minimum=at_ground,
        excited_minimum=at_excited,
        delta_q=abs(at_excited - at_ground),
        ground_quantum=lower,
        excited_quantum=upper,
        zero_phonon_line=float(value(at_excited, excited) - value(at_ground, ground)),
        vertical_absorption=float(value(at_ground, excited) - value(at_ground, ground)),
        vertical_emission=float(value(at_excited, excited) - value(at_excited, ground)),
        huang_rhys_absorption=upper * square / (2 * _HBAR2),
        huang_rhys_emission=lower * square / (2 * _HBAR2),
        residual=max(
            float(np.abs(value(x, c) - e).max())
            for c, e in zip((ground, excited), curves)
        ),
    )
