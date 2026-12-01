# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Bader's partition of the valence density among the atoms, by the weight
method of Yu and Trinkle on the grid of the density: the basins of the
maxima of the valence density with the partial core charges of the
pseudopotentials, which put a maximum at each nucleus; the electrons, the
volume and with spin the moment of each basin. A basin of a maximum away from
every atom goes to the nearest one and is reported. In hartree atomic units."""

import numpy as np

from mdapy._core import analysis as _native

# e/bohr^3 (1e-3 e/Å^3, as the program of Henkelman's group takes it): points
# of the reference below it are vacuum and belong to no atom
VACUUM = 1e-3 * 0.529177210903**3
# bohr: a maximum farther than this from every atom is reported
NONNUCLEAR = 1.0


def grid_neighbors(cell: np.ndarray, grid) -> tuple[np.ndarray, np.ndarray]:
    """The neighbors of a point of the grid across the faces of its Voronoi
    cell: (K, 3) int32 offsets in grid indices and (K,) float64 weights, the
    area of each face over the distance to the neighbor."""
    step = np.ascontiguousarray(
        np.asarray(cell, dtype=float) / np.asarray(grid)[:, None]
    )
    _, _, _, faces, _ = _native.voronoi(
        np.zeros((1, 3)), step, np.zeros(3), np.ones(3, dtype=bool),
        0.0, 0.0, 0.0, True, False, None, None,
    )  # fmt: skip
    _, _, shifts, areas, _ = faces
    shifts = np.asarray(shifts, dtype=np.int32).reshape(-1, 3)
    distances = np.linalg.norm(shifts @ step, axis=1)
    return np.ascontiguousarray(shifts), np.asarray(areas, dtype=float) / distances


def _nearest(points: np.ndarray, fractions: np.ndarray, cell: np.ndarray):
    """The nearest atom to each point (fractions of the cell) over the
    periodic images, and the distance."""
    images = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
    d = points[:, None, :] - fractions[None, :, :]
    d -= np.round(d)
    shifted = (d[:, :, None, :] + images[None, None, :, :]) @ cell
    distance = np.linalg.norm(shifted, axis=-1).min(axis=2)
    atom = np.argmin(distance, axis=1)
    return atom, distance[np.arange(len(points)), atom]


def partition(
    reference: np.ndarray,
    integrands: np.ndarray,
    cell: np.ndarray,
    fractions: np.ndarray,
    vacuum: float = VACUUM,
) -> dict:
    """The basins of the maxima of reference (n1, n2, n3) on the grid of the
    cell (rows), each given to the nearest atom (fractions (N, 3)): of each
    atom the sums of integrands (count, n1, n2, n3) times the volume of a
    point, and its volume; the positions (fractions) of the maxima farther
    than NONNUCLEAR from every atom; and the sums and the volume of the
    vacuum."""
    reference = np.ascontiguousarray(reference, dtype=float)
    grid = reference.shape
    integrands = np.ascontiguousarray(integrands, dtype=float).reshape((-1,) + grid)
    count = len(integrands)
    offsets, weights = grid_neighbors(cell, grid)
    maxima, sums, outside = _native.basins(
        reference, integrands, offsets, weights, float(vacuum)
    )
    sums = np.asarray(sums).reshape(len(maxima), count + 1)
    point = abs(float(np.linalg.det(cell))) / reference.size
    where = np.stack(np.unravel_index(np.asarray(maxima), grid), axis=1) / np.asarray(
        grid
    )
    atom, distance = _nearest(
        where, np.asarray(fractions, dtype=float), np.asarray(cell, dtype=float)
    )
    per_atom = np.zeros((len(fractions), count + 1))
    np.add.at(per_atom, atom, sums)
    return {
        "sums": per_atom[:, :count] * point,
        "volumes": per_atom[:, count] * point,
        "nonnuclear": where[distance > NONNUCLEAR],
        "vacuum": np.asarray(outside[:count]) * point,
        "vacuum_volume": float(outside[count]) * point,
    }


def analyze(
    density: np.ndarray,
    cell: np.ndarray,
    fractions: np.ndarray,
    kinds,
    valence: np.ndarray,
    miller: np.ndarray | None = None,
    core_f: np.ndarray | None = None,
) -> dict:
    """The Bader charges of a field: density (n1, n2, n3), (2, n1, n2, n3)
    of spin up and down, or (4, n1, n2, n3) of spinors (n, mx, my, mz),
    electrons per bohr^3 on the grid of the cell (rows,
    bohr), partitioned with the partial core charges core_f (species, n), on
    the sphere of Miller indices miller (n, 3), per unit volume of the cell
    (none without cores). The charge of each atom is its valence (valence of
    each species) less the electrons of its basin; with spin also the moment
    of its basin, of spinors with magnetization its vector (N, 3). Volumes in
    bohr^3, the maxima away from the atoms in fractions of the cell."""
    from mdapy.calculators._dft import hirshfeld

    rho = np.asarray(density, dtype=float)
    spinors = rho.ndim == 4 and len(rho) == 4
    spin = rho.ndim == 4 and (not spinors or bool(np.any(rho[1:])))
    total = rho[0] if spinors else (rho.sum(axis=0) if spin else rho)
    reference = total.copy()
    if core_f is not None:
        components = np.zeros(len(miller), dtype=complex)
        for _, part in hirshfeld._atoms(miller, core_f, fractions, kinds):
            components += part.sum(axis=0)
        reference += hirshfeld._on_grid(components, miller, total.shape)
    if spinors:
        integrands = list(rho) if spin else [total]
    else:
        integrands = [total] + ([rho[0] - rho[1]] if spin else [])
    found = partition(reference, np.array(integrands), cell, fractions)
    charges = np.asarray(valence, dtype=float)[np.asarray(kinds)] - found["sums"][:, 0]
    moments = None
    if spin:
        moments = found["sums"][:, 1:] if spinors else found["sums"][:, 1]
    return {
        "charges": charges,
        "moments": moments,
        "volumes": found["volumes"],
        "nonnuclear": found["nonnuclear"],
        "vacuum_electrons": float(found["vacuum"][0]),
        "vacuum_volume": found["vacuum_volume"],
    }
