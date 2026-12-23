# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The kinetic energy density of the frozen core of a PAW dataset, which a
meta-GGA takes with the core charge and no UPF file holds: that of the core
orbitals of the free atom, solved here (core_spin.CoreSpin) in the functional
the dataset was made with,

  tau_c(r) = 1/2 sum_nl 2 (2l + 1) [(dR/dr)^2 + l (l + 1) R^2 / r^2] / (4 pi),

R the large component, which holds the whole norm as in the charge of the
file; and a smooth one that equals it where the pseudo core charge equals the
core charge."""

import dataclasses
import math
import weakref

import numpy as np

from mdapy.calculators._dft import core_spin, paw
from mdapy.elements import atomic_numbers

# the largest int |n - n_file| of the core charge by its electrons: 1e-3 moves the
# one-center energy of 0.3 electrons between two shells by less than 1 meV
_MISMATCH = 1e-3


def orbitals_density(r: np.ndarray, shells, orbitals) -> tuple[np.ndarray, np.ndarray]:
    """(n, tau), (M,) float64 each: the density and the kinetic energy density
    of full shells (n, l) of orbitals r R on the mesh r."""
    density, kinetic = np.zeros(len(r)), np.zeros(len(r))
    for (_, ell), u in zip(shells, orbitals):
        share = 2 * (2 * ell + 1) / (4 * math.pi)
        density += share * (u / r) ** 2
        slope = core_spin.slope(u / r, r)
        kinetic += 0.5 * share * (slope**2 + ell * (ell + 1) * (u / r**2) ** 2)
    return density, kinetic


def core_kinetic(pp, functional: str) -> tuple[np.ndarray, np.ndarray]:
    """The kinetic energy density of the core of a PAW dataset and its smooth
    counterpart.

    Parameters
    ----------
    pp : Pseudopotential
        With its PAW dataset, not fully relativistic.
    functional : str
        The functional the dataset was made with, ``"lda..."``, ``"pbe..."`` or
        ``"pbesol..."``.

    Returns
    -------
    tuple of numpy.ndarray
        (M,) float64 twice, in hartree/bohr^3 on the mesh of the file, zero
        without a core; the second is that of the grid and of the pseudo
        one-center term.

    Raises
    ------
    ValueError
        For a core of open shells, or one whose charge the orbitals solved
        here do not give.
    """
    r = np.asarray(pp.r)
    z = int(atomic_numbers([pp.element])[0])
    if round(z - pp.valence) == 0:
        return np.zeros(len(r)), np.zeros(len(r))
    core = core_spin.CoreSpin(pp, paw.onecenter(pp, False), z, functional)
    density, kinetic = orbitals_density(r, core.shells, core.orbitals)
    weights = 4 * math.pi * r * r * np.asarray(pp.rab)
    mismatch = float(weights @ np.abs(density - pp.paw.ae_core)) / (z - pp.valence)
    if not mismatch < _MISMATCH:
        raise ValueError(
            f"the core orbitals of {pp.element} do not give the core charge of its "
            f"dataset (off by {mismatch:.1e} of its electrons)"
        )
    return kinetic, _smooth(pp, kinetic)


_DATASETS: dict[int, object] = {}  # those of dataset, while the first live


def dataset(pp, functional: str):
    """A PAW dataset with the kinetic energy densities of its core: ``core_tau``
    the smooth one of the grid and ``paw.ae_core_tau`` that of the core
    orbitals; made the first time and kept while pp lives.

    Parameters
    ----------
    pp : Pseudopotential
        With its PAW dataset, not fully relativistic.
    functional : str
        The functional it was made with, as core_kinetic takes it.

    Returns
    -------
    Pseudopotential
        ``pp`` itself if it holds them.
    """
    if pp.paw.ae_core_tau is not None:
        return pp
    made = _DATASETS.get(id(pp))
    if made is None:
        kinetic, smooth = core_kinetic(pp, functional)
        made = dataclasses.replace(
            pp,
            core_tau=smooth,
            paw=dataclasses.replace(pp.paw, ae_core_tau=kinetic),
        )
        _DATASETS[id(pp)] = made
        weakref.finalize(pp, _DATASETS.pop, id(pp), None)
    return made


def _smooth(pp, kinetic: np.ndarray) -> np.ndarray:
    """The kinetic energy density beyond the radius where the pseudo core
    charge joins the core charge, a + b r^2 + c r^4 inside with its value and
    first two derivatives there; zero without a pseudo core charge."""
    if pp.core is None:
        return np.zeros(len(kinetic))
    r = np.asarray(pp.r)
    apart = np.abs(pp.core - pp.paw.ae_core) > 1e-6 * pp.paw.ae_core
    apart &= pp.paw.ae_core > 1e-10
    join = int(np.flatnonzero(apart)[-1]) + 1 if apart.any() else 0
    if join == 0:
        return kinetic.copy()
    slope = core_spin.slope(kinetic, r)
    bend = core_spin.slope(slope, r)
    x = r[join]
    matrix = [[1, x**2, x**4], [0, 2 * x, 4 * x**3], [0, 2, 12 * x**2]]
    a, b, c = np.linalg.solve(matrix, [kinetic[join], slope[join], bend[join]])
    out = kinetic.copy()
    out[:join] = a + b * r[:join] ** 2 + c * r[:join] ** 4
    return out
