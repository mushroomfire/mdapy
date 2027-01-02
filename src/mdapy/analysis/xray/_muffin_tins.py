# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""How the atoms of a structure scatter the electron that an X-ray sets free: free
atoms superposed around the mean neighbors of each element, cut into spheres that
overlap a little (muffin tins), with a flat potential between them. In hartree atomic units."""

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from mdapy import _core
from mdapy.calculators._dft.core_spin import LIGHT
from mdapy.elements import atomic_numbers
from mdapy.properties._free_atoms import (
    FreeAtom,
    _exchange_correlation,
    configuration,
    free_atom,
    orbital,
)

_native = _core.analysis

BOHR = 0.529177210903  # Å
HARTREE = 27.211386245988  # eV
WAVES = 31  # l of the scattered waves, from 0

_POINTS = 3000  # of the mesh of a site
_REACH = 12.0  # bohr, its end
_STEPS = 900  # of the radial equation
# of the muffin tins: the steps of the potential at their edges, which scatter too, are
# smaller than for spheres that touch
_OVERLAP = 1.15
_HOLES = {"K": ("1s", 1), "L1": ("2s", 1), "L2": ("2p", 1), "L3": ("2p", 3)}

# distances in bohr and mean numbers of the neighbors at them
Shell = tuple[np.ndarray, np.ndarray]


@functools.lru_cache(maxsize=None)
def _atom(element: str, hole: str | None) -> FreeAtom:
    """The free atom, or that with a hole in a shell and the electron more that the
    next element has."""
    if hole is None:
        return free_atom(element)
    number = int(atomic_numbers([element])[0])
    shells = dict(configuration(number))
    more = next(
        shell
        for shell, count in configuration(number + 1).items()
        if count > shells.get(shell, 0)
    )
    shells[more] = shells.get(more, 0) + 1
    shells[hole] -= 1
    return free_atom(element, tuple(shells.items()))


def _running(values: np.ndarray, step: float) -> np.ndarray:
    """The integral of a function on an even mesh up to each of its points."""
    slope = np.gradient(values, step, edge_order=2)
    parts = 0.5 * (values[:-1] + values[1:]) - step / 12 * (slope[1:] - slope[:-1])
    return np.concatenate([[0.0], np.cumsum(step * parts)])


@functools.lru_cache(maxsize=64)
def _tails(element: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ln r, and the integrals of s n(s) and of s V(s) ds of the free atom up to r."""
    atom = free_atom(element)
    x = np.linspace(math.log(atom.r[0]), math.log(atom.r[-1]), 2 * _POINTS)
    r = np.exp(x)
    density, _, screened = atom.at(r)
    step = x[1] - x[0]
    return x, _running(density * r**2, step), _running(-screened * r, step)


class Site:
    """The density and the electrostatic potential around an atom with its neighbors.

    Parameters
    ----------
    element : str
        The element of the atom.
    neighbors : dict of str to tuple of numpy.ndarray
        For each element the distances in bohr and the numbers of atoms there.
    hole : str, optional
        The shell of the atom that lacks an electron.
    """

    def __init__(
        self, element: str, neighbors: Mapping[str, Shell], hole: str | None = None
    ):
        atom = _atom(element, hole)
        self.charge = atom.number
        x = np.linspace(math.log(atom.r[0]), math.log(_REACH), _POINTS)
        self.x, self.r, self.__step = x, np.exp(x), x[1] - x[0]
        density, _, screened = atom.at(self.r)
        potential = -screened / self.r
        for other, (distances, counts) in neighbors.items():
            at, *integrals = _tails(other)
            # the mean over a sphere of what an atom outside its center has there
            far = np.log(distances[:, None] + self.r)
            near = np.log(np.maximum(np.abs(distances[:, None] - self.r), 1e-12))
            share = counts / (2 * distances)
            means = [
                share @ (np.interp(far, at, part) - np.interp(near, at, part)) / self.r
                for part in integrals
            ]
            density, potential = density + means[0], potential + means[1]
        self.density, self.potential = density, potential
        # the sphere of Norman holds as many electrons as the nucleus has protons
        self.norman = float(np.interp(self.charge, self.integral(self.density), self.r))

    def integral(self, values: np.ndarray) -> np.ndarray:
        """That of a function over the sphere of each radius."""
        return _running(4 * math.pi * self.r**3 * values, self.__step)


@dataclass(frozen=True)
class Scattering:
    """The amplitudes of the atoms at some momenta.

    Attributes
    ----------
    elements : tuple of str
        The elements in the order of t.
    momentum : numpy.ndarray
        (K,) complex128 of the electron between the atoms, in 1/bohr.
    t : numpy.ndarray
        (S + 1, K, L) complex128 exp(i delta) sin(delta) of each element, the last that
        of the absorber.
    finals : numpy.ndarray
        (F, K) complex128 for each wave of the electron at the absorber its part of the
        absorption times exp(2 i delta).
    final_waves : numpy.ndarray
        (F,) int32 their l.
    """

    elements: tuple[str, ...]
    momentum: np.ndarray
    t: np.ndarray
    finals: np.ndarray
    final_waves: np.ndarray


@dataclass(frozen=True)
class Level:
    """The flat potential between the atoms and the electron above it.

    Attributes
    ----------
    potential : float64
        Electrostatic, in hartree.
    density : float64
        Electrons per bohr^3.
    width : float64
        Half the full width of the hole, in hartree.
    """

    potential: float
    density: float
    width: float

    @property
    def fermi(self) -> float:
        """The Fermi momentum between the atoms."""
        return float(np.cbrt(3 * math.pi**2 * self.density))

    @property
    def fermi_energy(self) -> float:
        exchange = float(_exchange_correlation(np.array([self.density]))[0])
        return self.potential + exchange + 0.5 * self.fermi**2

    def outside(self, k: np.ndarray) -> np.ndarray:
        """E - V between the atoms, k the momentum above the Fermi level."""
        inner = np.sqrt(k**2 + self.fermi**2)
        loss = _native.self_energy(inner[None], np.full((1, len(k)), self.fermi), True)[
            0
        ]
        return 0.5 * inner**2 - loss + 1j * self.width

    def momentum(self, k: np.ndarray) -> np.ndarray:
        above = self.outside(k)
        return np.sqrt(2 * above * (1 + above / (2 * LIGHT**2)))


def _mesh(first: float, last: float, most: float) -> tuple[np.ndarray, ...]:
    """Radii, even in s = ln r + most r, with dr / ds and the step of s: fine at the
    nucleus and for waves of the momentum most."""
    ends = [math.log(r) + most * r for r in (first, last)]
    s = np.linspace(*ends, 2 * _STEPS + 1)
    x = np.linspace(math.log(first), math.log(last), len(s))
    for _ in range(100):
        r = np.exp(x)
        change = (x + most * r - s) / (1 + most * r)
        x = np.minimum(x - change, math.log(last) + 1.0)
        if np.abs(change).max() < 1e-13:
            break
    r = np.exp(x)
    return r, r / (1 + most * r), s[1] - s[0]


def scatter(
    site: Site,
    radius: float,
    level: Level,
    k: np.ndarray,
    kappas: np.ndarray,
    orbital_of: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The amplitudes of a muffin tin.

    Parameters
    ----------
    site : Site
        The density and the potential in it.
    radius : float64
        Its radius in bohr.
    level : Level
        What is outside.
    k : numpy.ndarray
        (K,) float64 momenta above the Fermi level in 1/bohr.
    kappas : numpy.ndarray
        (C,) int32 the quantum numbers of the waves.
    orbital_of : numpy.ndarray, optional
        (2, R) float64 the ln r and the values of a function r P(r); the electron then
        has no self energy.

    Returns
    -------
    t : numpy.ndarray
        (K, C) complex128 the amplitudes.
    overlap : numpy.ndarray
        (K, C) complex128 the integrals of that function with the waves, or (0, C).
    """
    r, stretch, step = _mesh(1e-5 / max(site.charge, 1), radius, k[-1] + 1.0)
    x = np.log(r)
    potential = np.interp(x, site.x, site.r * site.potential) / r
    density = np.exp(np.interp(x, site.x, np.log(site.density)))
    local = potential + _exchange_correlation(density)
    kinetic = level.fermi_energy + 0.5 * k[:, None] ** 2 - local + 0j
    weight = np.zeros(0)
    if orbital_of is None:
        fermi = np.broadcast_to(np.cbrt(3 * math.pi**2 * density), kinetic.shape)
        inner = np.sqrt(k[:, None] ** 2 + fermi**2)
        kinetic += 1j * level.width - _native.self_energy(inner, fermi.copy(), True)
        outside, momentum = level.outside(k), level.momentum(k)
    else:
        weight = np.interp(x, *orbital_of)
        outside = 0.5 * (k**2 + level.fermi**2) + 0j
        momentum = np.sqrt(2 * outside * (1 + outside / (2 * LIGHT**2)))
    return _native.muffin_tin_scattering(
        radius=r, stretch=stretch, step=step, charge=float(site.charge),
        kinetic=kinetic, outside=outside, momentum=momentum,
        kappas=np.asarray(kappas, np.int32), weight=weight,
    )  # fmt: skip


def amplitudes(site: Site, radius: float, level: Level, k: np.ndarray) -> np.ndarray:
    """(K, L) complex128 exp(i delta_l) sin(delta_l) of a muffin tin, the mean over the
    spin of the electron."""
    l = np.arange(WAVES)  # noqa: E741
    both = np.concatenate([-l - 1, l[1:]])
    t, _ = scatter(site, radius, level, k, both)
    lower = np.concatenate([np.zeros((len(k), 1)), t[:, WAVES:]], axis=1)
    return ((l + 1) * t[:, :WAVES] + l * lower) / (2 * l + 1)


def scattering(
    shells: Mapping[tuple[str, str], Shell],
    fractions: Mapping[str, float],
    absorber: str,
    edge: str,
    k: np.ndarray,
    width: float,
) -> Scattering:
    """The amplitudes of all atoms of a structure.

    Parameters
    ----------
    shells : dict of tuple of str to tuple of numpy.ndarray
        For each pair of elements the distances in bohr of the second from the first
        and the mean numbers of atoms there.
    fractions : dict of str to float64
        The part of each element among the atoms.
    absorber : str
        The element that absorbs.
    edge : {"K", "L1", "L2", "L3"}
        The shell of its hole.
    k : numpy.ndarray
        (K,) float64 momenta above the Fermi level in 1/bohr.
    width : float64
        The full width of the hole in hartree.

    Returns
    -------
    Scattering
        At the momenta.
    """
    elements = tuple(sorted(fractions))
    around = {
        a: {b: shells[a, b] for b in elements if (a, b) in shells} for a in elements
    }
    sites = {a: Site(a, around[a]) for a in elements}
    hole, double = _HOLES[edge]
    core = Site(absorber, around[absorber], hole)

    # spheres that share a distance as their Norman spheres would
    radii = {}
    for a in elements:
        own = sites[a].norman
        radii[a] = _OVERLAP * min(
            (
                _nearest(shell) * own / (own + sites[b].norman)
                for b, shell in around[a].items()
            ),
            default=own,
        )
    volume = potential = density = 0.0
    for a, site in sites.items():
        # what lies between the two spheres; a thin shell where they are alike
        limits = np.array([min(radii[a], 0.97 * site.norman), site.norman])
        part = [
            fractions[a] * np.diff(np.interp(limits, site.r, site.integral(f))).item()
            for f in (np.ones(len(site.r)), site.potential, site.density)
        ]
        volume += part[0]
        potential += part[1]
        density += part[2]
    level = Level(potential / volume, density / volume, 0.5 * width)

    own = radii[absorber] * min(core.norman / sites[absorber].norman, 1.05)
    t = [amplitudes(sites[a], radii[a], level, k) for a in elements]
    t.append(amplitudes(core, own, level, k))
    waves, parts = np.array([1]), np.ones((1, len(k)))
    if hole == "2p":
        # 2p goes to d, twice as strongly for equal integrals, and to s
        atom = free_atom(absorber)
        shape = np.stack([np.log(atom.r), atom.r * orbital(atom, hole, double)])
        kappas = np.array([-3 if double == 3 else 2, -1])
        _, overlap = scatter(core, own, level, k, kappas, shape)
        strength = np.abs(overlap.T) ** 2 * np.array([[2.0], [1.0]])
        waves, parts = np.array([2, 0]), strength / strength.sum(axis=0)
    finals = parts * (1 + 2j * t[-1][:, waves].T)
    return Scattering(
        elements, level.momentum(k), np.array(t), finals, waves.astype(np.int32)
    )


def _nearest(shell: Shell) -> float:
    """The mean distance of the nearest neighbor, one atom of the numbers."""
    distances, counts = shell
    before = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
    share = np.clip(1.0 - before, 0.0, counts)
    return float(share @ distances / share.sum())
