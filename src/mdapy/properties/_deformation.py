# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electrons of a crystal of the DFT less those of the free atoms behind the
scattering factors of electron microscopy.

The density of the DFT is that of the valence alone, smooth in the spheres of its
pseudopotentials. What it changes from the superposition of the free atoms of the
same files is the bonding. To this the difference between a true free atom, with
the functional and the configuration of the file, and the atom of the scattering
factors is added: the sum no longer depends on which scattering factors are used,
and the cores and the nuclei cancel. NumPy only, in hartree atomic units."""

import functools
import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from mdapy.calculators._dft import hirshfeld, radial, scf
from mdapy.elements import atomic_numbers, electron_form_factors
from mdapy.errors import InvalidParameter
from mdapy.properties._free_atoms import FreeAtom, configuration, free_atom

BOHR = 0.529177210903
# electrons of the free atom of a file that may lie elsewhere than those of the
# all-electron atom outside the core radius
_APART = 0.06
# points of the mesh of an atom for each of free_atom, to transform it
_FINER = 4


def occupations(pp: Any) -> list[dict[str, float]]:
    """The electrons of each shell of the valence of the free atom, or ion, in the file
    of a pseudopotential. Of a file that does not name its shells all that are likely:
    the ground state, and with f electrons one of them in the next d shell."""
    shells: dict[str, float] = {}
    for orbital in pp.orbitals:
        label = orbital.label.strip().lower()
        if not re.fullmatch("[1-7][spdf]", label):
            shells = {}
            break
        shells[label] = shells.get(label, 0.0) + max(orbital.occupation, 0.0)
    found = [shells]
    if not shells:
        left = pp.valence
        ground = configuration(int(atomic_numbers([pp.element])[0]))
        # the outermost first: a d shell lies with the s and p shells of the next
        # period, an open f shell with those of the one after it
        later = {"d": 1, "f": 2}
        order = sorted(
            ground,
            key=lambda s: (
                int(s[0]) + (later.get(s[1], 0) if ground[s] < 14 else 0),
                s[1] in "sp",
            ),
            reverse=True,
        )
        for shell in order:
            if left <= 0:
                break
            shells[shell] = float(min(left, ground[shell]))
            left -= ground[shell]
        for shell in [s for s in shells if s[1] == "f"]:
            above = f"{int(shell[0]) + 1}d"
            moved = {shell: shells[shell] - 1, above: shells.get(above, 0.0) + 1}
            found.append({**shells, **moved})
    return [{s: n for s, n in shells.items() if n > 1e-6} for shells in found]


def reference_atom(pp: Any) -> tuple[tuple, float]:
    """The arguments of free_atom for the all-electron atom with the functional and
    the configuration of a pseudopotential, and the electrons of the atom of the
    file that lie elsewhere outside the core radius."""
    try:
        functional = scf.functional_of([pp]).split("_")[0]
    except ValueError:  # of r2SCAN
        functional = "pbe"
    tried = []
    for shells in occupations(pp):
        # some files hold an ion
        charge = round(pp.valence - sum(shells.values()), 6)
        tried.append((pp.element, tuple(sorted(shells.items())), functional, charge))
    found = [(_apart(pp, free_atom(*atom)), atom) for atom in tried]
    least, atom = min(found, key=lambda pair: pair[0])
    return atom, least


def _apart(pp: Any, atom: FreeAtom) -> float:
    """The electrons of the free atom of a file that lie elsewhere than those of the
    valence of an all-electron atom outside the core radius."""
    n = radial.reach(pp.r, pp.reach)
    r = np.maximum(pp.r[:n], atom.r[0])
    density, core, _ = atom.at(r)
    change = 4 * math.pi * r**2 * (density - core) - pp.atom[:n]
    ends = [pp.r[min(b.cutoff_index, n - 1)] for b in pp.projectors]
    outside = r > max(ends, default=0.0)
    return float((np.abs(change) * outside) @ radial.simpson_weights(pp.rab[:n]))


@functools.lru_cache(maxsize=None)
def _table(atom: tuple, points: int) -> np.ndarray:
    """(points,) the transform of the density of a free atom, electrons, every
    radial.DQ from 0."""
    found = free_atom(*atom)
    x = np.log(found.r)
    fine = np.linspace(x[0], x[-1], _FINER * (len(x) - 1) + 1)
    r = np.exp(fine)
    values = 4 * math.pi * r**3 * found.at(r)[0]
    weights = np.full(len(r), fine[1] - fine[0])
    return radial.transforms(
        values[None], [0], r, weights, radial.DQ * np.arange(points)
    )[0]


def _change(pp: Any, q: np.ndarray) -> np.ndarray:
    """The electrons at the waves q (1/bohr) of the all-electron atom less those of
    the free atom of a file and those of the atom of the scattering factors."""
    number = int(atomic_numbers([pp.element])[0])
    atom, found = reference_atom(pp)
    if found > _APART:
        raise InvalidParameter(
            f"the free atom of the pseudopotential of {pp.element} is not that of its "
            f"configuration: {found:.2g} electrons lie elsewhere outside the core; "
            "use another pseudopotential"
        )
    points = int(q.max() / radial.DQ) + 5
    table = _table(atom, points)
    whole = radial.interpolate(table[None], q)[0]
    smooth = radial.radial_density(pp.atom, pp, q, 1.0, False)
    # by Mott and Bethe, from the scattering factors for electrons
    factors = electron_form_factors([pp.element], q / BOHR, parametrization="lobato")[0]
    return whole - smooth - (number - 0.5 * factors / BOHR * q**2)


def deformation(fixed: Mapping[str, Any], total: np.ndarray) -> np.ndarray:
    """The density of the crystal less that of the atoms of the scattering factors.

    Parameters
    ----------
    fixed : mapping
        What the self-consistent field holds: the cell in bohr, the positions in
        fractions of it, the kinds, the pseudos and the density_cutoff in hartree.
    total : numpy.ndarray
        (n1, n2, n3) float64 the density of the valence in electrons per bohr^3.

    Returns
    -------
    numpy.ndarray
        (n1, n2, n3) float64 electrons per bohr^3, without the waves beyond the
        cutoff of the density; its integral is zero.
    """
    cell = np.asarray(fixed["cell"], dtype=float)
    grid = total.shape
    waves = [np.rint(np.fft.fftfreq(n) * n).astype(np.int32) for n in grid]
    miller = np.stack(np.meshgrid(*waves, indexing="ij"), axis=-1).reshape(-1, 3)
    q = np.linalg.norm(miller @ (2 * math.pi * np.linalg.inv(cell).T), axis=1)
    inside = (0.5 * q**2 <= fixed["density_cutoff"]) & (q > 0)
    miller, q = miller[inside], q[inside]
    series = np.fft.fftn(total)[tuple(miller.T)] / total.size
    # as many lengths of the waves as the crystal has, each once
    lengths, which = np.unique(np.round(q, 10), return_inverse=True)
    factors = np.array([_change(pp, lengths)[which] for pp in fixed["pseudos"]])
    factors /= abs(np.linalg.det(cell))
    for _, components in hirshfeld._atoms(
        miller, factors, fixed["positions"], fixed["kinds"]
    ):
        series += components.sum(axis=0)
    return scf.on_grid(series, miller, grid)
