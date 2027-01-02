# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electron density of the free neutral atoms, for the superposition of
atoms: the spherical Kohn-Sham equation of Dirac in the local density
approximation (Perdew and Wang 1992) or with PBE or PBEsol, with the relativistic
exchange of MacDonald and Vosko, in the ground-state configuration of the atom or
that of a pseudopotential. In hartree atomic units.

The functions of an orbital are expanded in sinc functions of x = ln r. With
P and Q its large and small components times r^(1/2),

  (V - E) P + c (-d/dr + kappa / r) Q = 0,
  c (d/dr + kappa / r) P + (V - 2 c^2 - E) Q = 0

become one symmetric matrix for each kappa, whose eigenvectors are all
orbitals at once. For kappa > 0 the lowest of the electron states is not a
solution of the equation: the basis of Q lacks what the kinetic energy of P at
the nucleus asks for. It lies below all others and is left out."""

import functools
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from mdapy.calculators._dft.core_spin import LIGHT, _energy, potentials
from mdapy.elements import atomic_numbers
from mdapy.errors import CalculationFailed, InvalidParameter

HEAVIEST = 103

_POINTS = 460
_REACH = 45.0  # bohr, the end of the mesh
_STEPS = 100
_TOLERANCE = 1e-7  # part of the electrons that the last step moved
_KEPT = 8  # densities that the mixing remembers
# electrons per bohr^3 below which a gradient says nothing
_THIN = 1e-12

# the shells in the order in which they fill
_ORDER = ("1s", "2s", "2p", "3s", "3p", "4s", "3d", "4p", "5s", "4d", "5p", "6s",
          "4f", "5d", "6p", "7s", "5f", "6d", "7p")  # fmt: skip
# the atoms that fill them otherwise: electrons moved from a shell to another
_MOVED = {
    24: "4s 3d", 29: "4s 3d", 41: "5s 4d", 42: "5s 4d", 44: "5s 4d", 45: "5s 4d",
    46: "5s 4d 5s 4d", 47: "5s 4d", 57: "4f 5d", 58: "4f 5d", 64: "4f 5d",
    78: "6s 5d", 79: "6s 5d", 89: "5f 6d", 90: "5f 6d 5f 6d", 91: "5f 6d",
    92: "5f 6d", 93: "5f 6d", 96: "5f 6d", 103: "6d 7p",
}  # fmt: skip


def configuration(number: int) -> dict[str, int]:
    """The electrons of each shell of the free neutral atom."""
    shells: dict[str, int] = {}
    left = number
    for shell in _ORDER:
        if left == 0:
            break
        shells[shell] = min(left, 4 * "spdf".index(shell[1]) + 2)
        left -= shells[shell]
    moved = _MOVED.get(number, "").split()
    for source, target in zip(moved[::2], moved[1::2]):
        shells[source] -= 1
        shells[target] = shells.get(target, 0) + 1
    return {shell: count for shell, count in shells.items() if count}


def core_shells(number: int) -> set[str]:
    """The shells counted as core: those of the noble gas before the element,
    a full f shell under open d or p shells and a full d shell under p."""
    shells = configuration(number)
    noble = max((z for z in (2, 10, 18, 36, 54, 86) if z < number), default=0)
    core = set(configuration(noble))
    outer = [shell for shell in shells if shell not in core]
    kinds = {shell[1] for shell in outer}
    full = {"f": 14, "d": 10}
    for shell in outer:
        above = kinds & ({"d", "p"} if shell[1] == "f" else {"p"})
        if shell[1] in full and shells[shell] == full[shell[1]] and above:
            core.add(shell)
    return core


def _inner(electrons: float, valence: dict[str, float]) -> dict[str, float] | None:
    """The shells that electrons fill besides those of the valence; None if the last
    stays open."""
    shells: dict[str, float] = {}
    left = round(electrons, 6)
    for shell in _ORDER:
        if left <= 0:
            break
        if shell not in valence:
            shells[shell] = 4 * "spdf".index(shell[1]) + 2
            left -= shells[shell]
    return shells if left == 0 else None


@dataclass(frozen=True)
class FreeAtom:
    """A free atom on a logarithmic mesh.

    Attributes
    ----------
    number : int32
        The atomic number.
    r : numpy.ndarray
        (M,) float64 the mesh in bohr.
    density : numpy.ndarray
        (M,) float64 electrons per bohr^3.
    core : numpy.ndarray
        (M,) float64 the part of the core shells.
    screened : numpy.ndarray
        (M,) float64 r times the electrostatic potential of the nucleus and
        the electrons, from the atomic number at the nucleus to 0.
    levels : dict
        The energy in hartree of each shell with twice its total angular
        momentum, such as ("2p", 3).
    """

    number: int
    r: np.ndarray
    density: np.ndarray
    core: np.ndarray
    screened: np.ndarray
    levels: dict[tuple[str, int], float]

    def reach(self, density: float) -> float:
        """The radius in bohr beyond which the density stays below a value."""
        return float(self.r[np.flatnonzero(self.density > density)[-1]])

    def at(self, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The density, the part of the core and r times the potential at other
        radii (bohr), by the polynomials through four points of the mesh."""
        x, points = np.log(self.r), np.log(radii)
        first = np.searchsorted(x, points) - 2
        first = np.clip(first, 0, len(x) - 4)
        t = (points - x[first]) / (x[1] - x[0])
        weights = [
            math.prod((t - m) / (j - m) for m in range(4) if m != j) for j in range(4)
        ]
        # smooth on a logarithmic scale; what is below the least number stays there
        logs = [np.log(np.maximum(f, 1e-60)) for f in (self.density, self.core)]
        density, core = (
            np.exp(sum(w * f[first + j] for j, w in enumerate(weights))) for f in logs
        )
        screened = sum(w * self.screened[first + j] for j, w in enumerate(weights))
        return density, core, screened


def _exchange_correlation(density: np.ndarray) -> np.ndarray:
    """The potential of exchange and correlation of a density."""
    n = np.maximum(density, 1e-24)
    step = 1e-30
    both = _energy("lda", 0.5 * n + 1j * step, 0.5 * n + 0j, 0.0, 0.0, 0.0)
    fermi = (3 * math.pi**2 * n) ** (1 / 3)
    beta = fermi / LIGHT
    eta = np.sqrt(1 + beta**2)
    exchange = -fermi / math.pi
    # 1.5 ln(beta + eta) / (beta eta) - 0.5, 1 where beta vanishes
    factor = 1.5 * np.arcsinh(beta) / (beta * eta) - 0.5
    return np.where(density > 1e-24, both.imag / step + (factor - 1) * exchange, 0.0)


def _gradient_correction(
    functional: str, density: np.ndarray, r: np.ndarray, step: float
) -> np.ndarray:
    """What a functional of the gradient adds to the potential of the local density
    approximation on a mesh of ln r of this step."""
    logs = np.log(np.maximum(density, 1e-60))
    slope = density * np.gradient(logs, step, edge_order=2) / r
    half = (0.5 * density, 0.5 * density, 0.5 * slope, 0.5 * slope)
    v, _, w, _ = potentials(functional, *half)
    local = potentials("lda", *half)[0]
    change = v - local - np.gradient(r * r * w, step, edge_order=2) / r**3
    return np.where(density > _THIN, change, 0.0)


def _derivatives(r: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """On a mesh of ln r: the matrix of d/dr between functions times r^(1/2), and that
    of the second derivative by ln r."""
    count = np.arange(len(r))
    apart = np.subtract.outer(count, count)
    sign = np.where(apart % 2, -1.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.where(apart == 0, 0.0, sign / apart) / step
        second = np.where(apart == 0, -(math.pi**2) / 3, -2 * sign / apart**2)
    root = np.sqrt(r)
    return first / np.outer(root, root), second / step**2


def _states(
    kappa: int, potential: np.ndarray, r: np.ndarray, derivative: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """The energies and the states of one kappa, the two components below each other,
    and the place of the lowest electron state."""
    points = len(r)
    matrix = np.zeros((2 * points, 2 * points))
    np.fill_diagonal(matrix, np.concatenate([potential, potential - 2 * LIGHT**2]))
    matrix[points:, :points] = LIGHT * (derivative + np.diag(kappa / r))
    energies, vectors = np.linalg.eigh(matrix)  # of the lower triangle
    lowest = int(np.searchsorted(energies, -(LIGHT**2))) + (kappa > 0)
    return energies, vectors, lowest


def orbital(atom: FreeAtom, shell: str, double: int) -> np.ndarray:
    """The large component of an orbital of an atom in the local density approximation.

    Parameters
    ----------
    atom : FreeAtom
        The atom, solved with the functional "lda".
    shell : str
        The shell, such as "2p".
    double : int32
        Twice the total angular momentum, such as 3.

    Returns
    -------
    numpy.ndarray
        (M,) float64 r times the radial function on the mesh of the atom; its square
        and that of the small component integrate to 1.
    """
    step = math.log(atom.r[1] / atom.r[0])
    angular = "spdf".index(shell[1])
    kappa = angular if double < 2 * angular else -angular - 1
    potential = -atom.screened / atom.r + _exchange_correlation(atom.density)
    _, vectors, lowest = _states(
        kappa, potential, atom.r, _derivatives(atom.r, step)[0]
    )
    state = vectors[: len(atom.r), lowest + int(shell[0]) - angular - 1]
    return state / np.sqrt(step * atom.r)


@functools.lru_cache(maxsize=None)
def free_atom(
    element: str,
    valence: Iterable[tuple[str, float]] | None = None,
    functional: str = "lda",
    charge: float = 0.0,
) -> FreeAtom:
    """The free atom of an element, solved the first time and kept.

    Parameters
    ----------
    element : str
        Its symbol, H to Lr.
    valence : tuple of (str, float64), optional
        The electrons of each shell of the valence, such as (("3d", 9.5), ("4s",
        1.5)); the others fill the lowest of the other shells, the core. Default
        None, the ground-state configuration.
    functional : {"lda", "pbe", "pbesol"}, optional
        Of exchange and correlation. Default "lda".
    charge : float64, optional
        The electrons that a valence given has less than that of the neutral atom.
        Default 0.

    Returns
    -------
    FreeAtom
        On its mesh.

    Raises
    ------
    InvalidParameter
        For an element beyond Lr, or a valence that leaves a shell of the core open.
    CalculationFailed
        If the density does not converge.
    """
    number = int(atomic_numbers([element])[0])
    if number > HEAVIEST:
        raise InvalidParameter(
            f"the free atom of {element} is not available: the elements end at Lr"
        )
    if valence is None:
        shells: dict[str, float] = dict(configuration(number))
        inner = core_shells(number)
    else:
        electrons = number - charge - sum(count for _, count in valence)
        core = _inner(electrons, dict(valence))
        if core is None:
            raise InvalidParameter(
                f"{element}: no closed core is left without the valence {dict(valence)}"
            )
        shells = {**core, **dict(valence)}
        inner = set(core)
    x = np.linspace(math.log(1e-5 / number), math.log(_REACH), _POINTS)
    h, r = x[1] - x[0], np.exp(x)
    derivative, second = _derivatives(r, h)
    root = np.sqrt(r)
    # the potential of the electrons: that of a density number a^3 exp(-a r) / 8 pi,
    # known, and r^(-1/2) y of the rest, y'' - y / 4 = -4 pi r^(5/2) n
    green = np.linalg.inv(second - 0.25 * np.eye(_POINTS))
    weight = 4 * math.pi * h * r**3
    alpha = 1.8 * number ** (1 / 3)
    known = number * alpha**3 / (8 * math.pi) * np.exp(-alpha * r)
    screening = number * np.exp(-alpha * r) * (1 + 0.5 * alpha * r)  # Z - r V

    def screened(density: np.ndarray) -> np.ndarray:
        rest = green @ (-4 * math.pi * r**2.5 * (density - known))
        return screening - root * rest

    channels: dict[int, list[str]] = {}
    for shell in shells:
        angular = "spdf".index(shell[1])
        for kappa in (angular, -angular - 1):
            if kappa:
                channels.setdefault(kappa, []).append(shell)

    def orbitals(density: np.ndarray):
        potential = -screened(density) / r + _exchange_correlation(density)
        if functional != "lda":
            potential += _gradient_correction(functional, density, r, h)
        total, core, levels = np.zeros(_POINTS), np.zeros(_POINTS), {}
        for kappa, names in channels.items():
            energies, vectors, lowest = _states(kappa, potential, r, derivative)
            for name in names:
                angular = "spdf".index(name[1])
                at = lowest + int(name[0]) - angular - 1
                both = vectors[:, at] ** 2
                share = shells[name] * abs(kappa) / (2 * angular + 1)
                part = share * (both[:_POINTS] + both[_POINTS:]) / weight
                total += part
                if name in inner:
                    core += part
                levels[name, 2 * abs(kappa) - 1] = float(energies[at])
        return total, core, levels

    density = known
    past: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(_STEPS):
        new, core, levels = orbitals(density)
        change = new - density
        if weight @ np.abs(change) < _TOLERANCE * number:
            break
        # Anderson: the mean of the past densities of the least change
        past = [*past, (density, change)][-_KEPT:]
        overlaps = np.array([[a @ (r**3 * b) for _, b in past] for _, a in past])
        overlaps /= overlaps[-1, -1]
        count = len(past)
        system = np.ones((count + 1, count + 1))
        system[:count, :count] = overlaps + 1e-13 * np.trace(overlaps) * np.eye(count)
        system[count, count] = 0.0
        share = np.linalg.solve(system, np.append(np.zeros(count), 1.0))[:count]
        density = sum(s * (n + 0.35 * c) for s, (n, c) in zip(share, past))
        density = np.maximum(density, 1e-60)
    else:
        raise CalculationFailed(
            f"the density of the free atom of {element} does not converge"
        )
    return FreeAtom(number, r, new, core, screened(new), levels)
