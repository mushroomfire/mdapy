# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Hirshfeld's partition of the density among the atoms: each point of the
grid is shared in proportion to the densities of the free atoms there, those
of the pseudopotentials, whose sum is the promolecule. The integrals of an
atom's share are sums over the G of the sphere of the density, of the form
factor of its free atom, its structure factor and the transform of the field
over the promolecule (Parseval), as the local forces are; nothing per atom
goes on the grid. NumPy only."""

import math

import numpy as np

# below this density of the promolecule (electrons per bohr^3) a point of the
# grid, in a vacuum, goes to no atom
FLOOR = 1e-10
# atoms whose phases on the sphere are formed at a time
_CHUNK = 16


def _on_grid(components: np.ndarray, miller: np.ndarray, grid) -> np.ndarray:
    """The real function on the grid of Fourier components on a sphere, f(r) =
    sum_G c(G) exp(2 pi i m . r) for r in fractions of the cell."""
    box = np.zeros(tuple(grid), dtype=complex)
    m = np.mod(miller, grid)
    box[m[:, 0], m[:, 1], m[:, 2]] = components
    return np.fft.ifftn(box).real * box.size


def _atoms(miller, atom_f, fractions, kinds):
    """The Fourier components on the sphere of the free atoms, a chunk of
    atoms at a time: (indices, (chunk, n) complex)."""
    m = np.asarray(miller, dtype=float)
    for first in range(0, len(kinds), _CHUNK):
        part = slice(first, min(first + _CHUNK, len(kinds)))
        phases = np.exp(-2j * math.pi * (np.asarray(fractions)[part] @ m.T))
        yield part, np.asarray(atom_f)[np.asarray(kinds)[part]] * phases


def partition(
    density: np.ndarray,
    miller: np.ndarray,
    atom_f: np.ndarray,
    fractions: np.ndarray,
    kinds: np.ndarray,
    valence: np.ndarray,
    volume: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Hirshfeld's charges and, with spin, moments of the atoms.

    Parameters
    ----------
    density : numpy.ndarray
        (n1, n2, n3) float64 valence density on the grid in electrons per
        bohr^3, (2, n1, n2, n3) of spin up and down, or (4, n1, n2, n3) of
        spinors, the density then mx, my, mz.
    miller : numpy.ndarray
        (n, 3) int32 Miller indices of the G of the sphere of the density.
    atom_f : numpy.ndarray
        (species, n) float64 Fourier components of the density of each free
        atom at those G, per unit volume of the cell.
    fractions : numpy.ndarray
        (N, 3) float64 positions of the atoms in fractions of the cell.
    kinds : numpy.ndarray
        (N,) int32 species of each atom.
    valence : numpy.ndarray
        (species,) float64 valence charge of each species.
    volume : float64
        Volume of the cell in bohr^3.

    Returns
    -------
    tuple of numpy.ndarray
        (N,) float64 charges in elementary charges, the valence less the
        electrons of each atom's share, and with spin (N,) float64 moments in
        Bohr magnetons, its share of the magnetization, of magnetized spinors
        (N, 3) float64 vectors (None without spin or magnetization).
    """
    density = np.asarray(density, dtype=float)
    # of spinors (n, mx, my, mz), magnetized when m is not zero
    spinors = density.ndim == 4 and len(density) == 4
    spin = density.ndim == 4 and (not spinors or bool(np.any(density[1:])))
    total = (
        density[0]
        if spinors
        else (density.sum(axis=0) if density.ndim == 4 else density)
    )
    grid = total.shape
    miller = np.asarray(miller)
    index = tuple(np.mod(miller, grid).T)
    kinds = np.asarray(kinds)
    promolecule = np.zeros(len(miller), dtype=complex)
    for _, components in _atoms(miller, atom_f, fractions, kinds):
        promolecule += components.sum(axis=0)
    pro = _on_grid(promolecule, miller, grid)
    inside = pro > FLOOR

    def shares(field: np.ndarray) -> np.ndarray:
        # each atom's integral of field rho_atom / rho_promolecule: the mean
        # over the grid of rho_atom times the ratio, by Parseval a sum over
        # the sphere, where alone rho_atom has components
        ratio = np.where(inside, field / np.where(inside, pro, 1.0), 0.0)
        transform = np.conj(np.fft.fftn(ratio)[index]) / ratio.size
        out = np.empty(len(kinds))
        for part, components in _atoms(miller, atom_f, fractions, kinds):
            out[part] = volume * (components @ transform).real
        return out

    charges = np.asarray(valence, dtype=float)[kinds] - shares(total)
    moments = None
    if spin:
        moments = (
            np.stack([shares(density[c]) for c in (1, 2, 3)], axis=1)
            if spinors
            else shares(density[0] - density[1])
        )
    return charges, moments
