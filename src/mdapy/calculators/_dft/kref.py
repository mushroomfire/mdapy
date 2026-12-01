# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The error of the k-point mesh of a self-consistent field, modelled by a
reduced (Shirley) Hamiltonian on a fixed set of plane waves.

At the potential of the field every band of every k lives on one set of plane
waves, |G| <= sqrt(2 E_cut) + k_max, k within [-1/2, 1/2] of each reciprocal
vector (folding into the Wigner-Seitz cell instead made the error of the model
differ between the meshes: a control variate five times worse on aluminium).
The bands of a closed coarse mesh on that set, reduced by a
singular value decomposition to r functions B, give at any k the r x r
problem H_B(k) = A0 + k.A1 + k^2/2 + P(k)^H D P(k) (dft/reduced). The band
free energy of the model on two meshes, F(D) - F(mD), estimates the error of
the mesh D of the field. Norm-conserving pseudopotentials without spin, for
now. Atomic units throughout.
"""

import itertools
import math

import numpy as np

from . import loader, radial, scf


def folded(
    kpoints: np.ndarray, reciprocal: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The k-points (K, 3), fractions of the reciprocal vectors (rows of
    reciprocal, 1/bohr), moved by reciprocal lattice vectors to their shortest
    Cartesian vector, the Wigner-Seitz cell; and those lengths (K,)."""
    k = np.asarray(kpoints, dtype=float)
    k = k - np.round(k)
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
    candidates = k[:, None, :] + shifts[None]
    lengths = np.linalg.norm(candidates @ reciprocal, axis=2)
    best = np.argmin(lengths, axis=1)
    rows = np.arange(len(k))
    return candidates[rows, best], lengths[rows, best]


def hamiltonian(
    cell,
    positions,
    kinds,
    pseudos,
    density,
    grid,
    cutoff,
    density_cutoff,
    functional,
    k_max,
    kernels="mdapy",
):
    """The Hamiltonian of a fixed sphere of radius sqrt(2 cutoff) + k_max in the
    potential V_loc + V_H + V_xc of a density without spin (n1, n2, n3) on the
    grid of the bands, at Gamma."""
    if any(pp.ultrasoft for pp in pseudos):
        raise ValueError(
            "the reduced Hamiltonian takes norm-conserving pseudopotentials for now"
        )
    density = np.asarray(density, dtype=float)
    if density.shape != tuple(grid):
        raise ValueError("a density without spin on the grid of the bands")
    _dft = loader.module()
    cell = np.ascontiguousarray(cell, dtype=float)
    positions = np.ascontiguousarray(positions, dtype=float)
    kinds = np.ascontiguousarray(kinds, dtype=np.int32)
    volume = abs(np.linalg.det(cell))
    miller = np.ascontiguousarray(
        _dft.sphere(cell, [0.0, 0.0, 0.0], density_cutoff, list(grid))[0],
        dtype=np.int32,
    )
    local_f, core_f, _ = scf.form_factors(cell, pseudos, miller)
    ones = np.ones(len(kinds))
    local = scf.on_grid(
        _dft.structure_sum(
            miller, positions, kinds, ones, np.ascontiguousarray(local_f)
        ),
        miller,
        grid,
    )
    core = None
    if core_f is not None:
        core = np.ascontiguousarray(
            scf.on_grid(
                _dft.structure_sum(
                    miller, positions, kinds, ones, np.ascontiguousarray(core_f)
                ),
                miller,
                grid,
            )
        )
    hxc, _ = _dft.potentials(
        cell, density_cutoff, functional, np.ascontiguousarray(density[None]), core
    )
    # the projectors at |k + G| up to the sphere's radius plus k_max
    qmax = math.sqrt(2.0 * cutoff) + 2.0 * k_max + 0.5
    tables = [
        np.ascontiguousarray(radial.projector_table(pp, qmax, volume)) for pp in pseudos
    ]
    angular = [[p.angular for p in pp.projectors] for pp in pseudos]
    dij = [np.ascontiguousarray(pp.dij, dtype=float) for pp in pseudos]
    h = _dft.Hamiltonian(
        cell,
        list(grid),
        cutoff,
        tables,
        angular,
        dij,
        radial.DQ,
        positions,
        kinds,
        kernels=kernels,
    )
    h.set_potential(np.ascontiguousarray(local + hxc[0]))
    h.set_fixed_sphere(k_max)
    h.set_k([0.0, 0.0, 0.0])
    return h


def snapshots(
    h, kpoints: np.ndarray, bands: int, tolerance: float = 1e-8, seed: int = 0
) -> tuple[np.ndarray, list]:
    """The lowest bands at each k-point: the eigenvalues (K, bands) and the
    vectors, (bands, n) at each k-point; on a fixed sphere each band starts
    from that of the k-point before."""
    _dft = loader.module()
    rng = np.random.default_rng(seed)
    values, vectors, previous = [], [], None
    for k in kpoints:
        h.set_k([float(x) for x in k])
        n = len(h.miller)
        guess = 1e-3 * (rng.normal(size=(bands, n)) + 1j * rng.normal(size=(bands, n)))
        if previous is not None and previous.shape == guess.shape:
            guess += previous
        e, vec, _, converged, _ = _dft.davidson(
            h, np.ascontiguousarray(guess), tolerance, -1, tolerance, 300
        )
        if not converged:
            raise RuntimeError("a band of the basis did not converge")
        values.append(e)
        vectors.append(vec)
        previous = vec
    return np.array(values), vectors


def basis(vectors, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """The first rank left singular vectors of the bands of a fixed sphere,
    (count, n) or a list of such, as rows (rank, n), and all the singular
    values."""
    vectors = (
        np.concatenate(list(vectors))
        if not isinstance(vectors, np.ndarray)
        else vectors
    )
    if rank > min(vectors.shape):
        raise ValueError("the rank exceeds the bands or the plane waves of the basis")
    u, s, _ = np.linalg.svd(vectors.T, full_matrices=False)
    return np.ascontiguousarray(u[:, :rank].T), s


def eigenvalues(
    reduced, kpoints: np.ndarray, bands: int, rank: int = 0, chunk: int = 256
) -> np.ndarray:
    """The lowest bands (K, bands) of the reduced Hamiltonian at each k-point,
    in chunks of k-points (threads of Python over the small problems were
    slower than LAPACK's own on the stack)."""
    out = np.empty((len(kpoints), bands))
    for first in range(0, len(kpoints), chunk):
        matrices, overlaps = reduced.matrices(
            np.ascontiguousarray(kpoints[first : first + chunk]), rank
        )
        if overlaps is not None:
            raise ValueError("an overlap: a generalized problem, not yet")
        out[first : first + len(matrices)] = np.linalg.eigvalsh(matrices)[:, :bands]
    return out


def free_energy(
    values: np.ndarray,
    weights: np.ndarray,
    electrons: float,
    smearing: str,
    sigma: float,
) -> float:
    """The band free energy 2 sum_k w_k sum_b f_kb e_kb - TS of one Fermi level,
    without spin (two electrons a band)."""
    _dft = loader.module()
    w = np.asarray(weights, dtype=float)
    f, _, entropy, _ = _dft.occupy(np.ascontiguousarray(values), np.ascontiguousarray(w / w.sum()), electrons, 2.0,
                                   smearing, sigma)  # fmt: skip
    return float(
        2.0 * np.sum((w / w.sum())[:, None] * np.asarray(f) * values) + entropy
    )
