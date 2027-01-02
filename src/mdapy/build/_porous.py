# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Nanoporous structures, cut out of a solid by a periodic field."""

import numpy as np

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.neighbor._overlapping import _molecules_of

# the wave vectors of the random field have lengths within this fraction of 2 pi /
# wavelength, at most _MOST of them are used and at least _FEWEST are needed
_WIDTH = 0.1
_MOST = 256
_FEWEST = 12
# atoms times waves evaluated at once
_BLOCK = 1 << 20


def _gyroid(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


def _schwarz_p(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.cos(x) + np.cos(y) + np.cos(z)


def _schwarz_d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    return sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz


_SURFACES = {"gyroid": _gyroid, "schwarz_p": _schwarz_p, "schwarz_d": _schwarz_d}


def _waves(box: Box, wavelength: float, rng: np.random.Generator) -> np.ndarray:
    """(M, 3) int64 waves n of the random field, whose value is a sum of cos(2 pi n.s)
    over the fractional coordinates s: the wave vectors of the periodic box near
    2 pi / wavelength, one of each pair k and -k."""
    # |k| = 2 pi |inverse @ n|, and n_i = k . a_i / (2 pi)
    longest = (1 + _WIDTH) / wavelength
    most = np.floor(longest * np.linalg.norm(box.matrix, axis=1)).astype(np.int64)
    second, third = (np.arange(-m, m + 1) for m in most[1:])
    found = []
    # one plane of the grid at a time, and only one half of the grid
    for first in range(int(most[0]) + 1):
        n = np.empty((len(second) * len(third), 3), dtype=np.int64)
        n[:, 0] = first
        n[:, 1] = np.repeat(second, len(third))
        n[:, 2] = np.tile(third, len(second))
        if first == 0:
            n = n[(n[:, 1] > 0) | ((n[:, 1] == 0) & (n[:, 2] > 0))]
        length = np.linalg.norm(n @ box.inverse.T, axis=1) * wavelength
        found.append(n[np.abs(length - 1) <= _WIDTH])
    waves = np.concatenate(found)
    if len(waves) < _FEWEST:
        raise InvalidParameter(
            f"the box has only {len(waves)} wave vectors of length 2 pi / "
            f"{wavelength:g} Å and {_FEWEST} are needed: repeat the system so that "
            f"every side of the box is about 3 wavelengths, {3 * wavelength:g} Å"
        )
    if len(waves) > _MOST:
        waves = waves[rng.choice(len(waves), _MOST, replace=False)]
    return waves


def _random_field(
    fractional: np.ndarray, waves: np.ndarray, phases: np.ndarray
) -> np.ndarray:
    """The field of zero mean and unit variance at fractional coordinates."""
    values = np.empty(len(fractional))
    size = max(_BLOCK // len(waves), 1)
    turns = (2 * np.pi) * waves.T
    for start in range(0, len(fractional), size):
        block = fractional[start : start + size] @ turns
        block += phases
        values[start : start + size] = np.cos(block, out=block).sum(axis=1)
    values *= np.sqrt(2 / len(waves))
    return values


def build_porous(
    system: System,
    solid_fraction: float,
    wavelength: float,
    *,
    surface: str = "random",
    seed: int | np.random.Generator | None = None,
) -> System:
    """A nanoporous structure, such as dealloyed gold: the atoms of a solid where a
    periodic field is lowest. With a ``molecule`` column, the molecules stay whole.

    Parameters
    ----------
    system : System
        The solid, in a box periodic in every direction: a crystal, a polycrystal or
        a glass.
    solid_fraction : float64
        The fraction of the atoms that are kept, between 0 and 1.
    wavelength : float64
        The length in Å that sets the size of the ligaments and pores: the wavelength
        of the waves of the random field, or the side of the cubic cell of the
        periodic surface.
    surface : str, optional
        The field: ``"random"``, a sum of plane waves with random phases, or
        ``"gyroid"``, ``"schwarz_p"`` or ``"schwarz_d"``, one of the periodic
        minimal surfaces in their trigonometric approximation. Default random.
    seed : int64 or numpy.random.Generator, optional
        Seed of the random field. The periodic surfaces are not random.

    Returns
    -------
    System
        The atoms that are kept, in their order, with the same box.
    """
    if not system.box.pbc.all() or len(system) == 0:
        raise InvalidParameter("system must be a periodic box with atoms")
    if not 0 < solid_fraction < 1:
        raise InvalidParameter(
            f"solid_fraction must be between 0 and 1, not {solid_fraction!r}"
        )
    spacing = (system.box.volume / len(system)) ** (1 / 3)
    if not wavelength > 2 * spacing:
        raise InvalidParameter(
            f"wavelength must be more than twice the distance between atoms, "
            f"{2 * spacing:.2f} Å, not {wavelength!r}"
        )
    if surface != "random" and surface not in _SURFACES:
        raise InvalidParameter(
            f"surface must be random, gyroid, schwarz_p or schwarz_d, not {surface!r}"
        )
    positions = system["positions"]
    molecule = None
    if "molecule" in system.table.columns:
        # the field at the center of each molecule, taken in one piece
        molecule = _molecules_of(system)
        leaders = np.unique(molecule, return_index=True)[1][molecule]
        step = system.box.minimum_image(positions - positions[leaders])
        sizes = np.bincount(molecule)
        positions = np.stack(
            [np.bincount(molecule, x) for x in (positions[leaders] + step).T], axis=1
        )
        positions /= sizes[:, None]
    else:
        sizes = np.ones(len(system), dtype=np.int64)
    fractional = system.box.to_fractional(positions)
    fractional -= np.floor(fractional)
    if surface == "random":
        rng = np.random.default_rng(seed)
        waves = _waves(system.box, float(wavelength), rng)
        values = _random_field(fractional, waves, rng.uniform(0, 2 * np.pi, len(waves)))
    else:
        cells = np.rint(np.linalg.norm(system.box.matrix, axis=1) / wavelength)
        x, y, z = (2 * np.pi * np.maximum(cells, 1) * fractional).T
        values = _SURFACES[surface](x, y, z)
    # the level is where the atoms below it are as many as asked for
    order = np.argsort(values, kind="stable")
    total = np.cumsum(sizes[order])
    target = solid_fraction * len(system)
    count = int(np.searchsorted(total, target))
    # of the two numbers of molecules around the target, the closer one
    below = total[count - 1] if count else 0
    count += bool(total[count] - target <= target - below)
    keep = np.zeros(len(sizes), dtype=bool)
    keep[order[:count]] = True
    return system.filter(keep if molecule is None else keep[molecule])
