# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Crystal orbital Hamilton and overlap populations of pairs of atoms (COHP
and COOP): the bands of a self-consistent field on a mesh of wave vectors,
projected on the pseudo-orbitals of the atoms made orthonormal as Löwdin did,
make a Hamiltonian between those orbitals, which each state shares out among
the pairs of atoms. NumPy, on the processor, from the projections of
``projections.amplitudes``.

With the coefficients C~ = O^-1/2 <phi|S|psi> (F, B) of the B bands of a wave
vector on the F orthonormal functions, U = (C~ C~^+)^-1/2 C~ are made
orthonormal over the functions and H~(k) = U diag(e) U^+; the matrices between
the orbitals of the home cell and of the cell R are H(R) = 1/K sum_k
exp(-2 pi i k.R) H~(k) over the whole mesh, and a state of energy e shares
Re[exp(2 pi i k.R) sum U*_mu U_nu H_mu,nu(R)] of it with the pair of mu in the
home cell and nu in the cell R, summed over the orbitals of each of its two
atoms. Over all pairs, the atoms with themselves included, that is e itself
when B = F. The populations of overlap take the coefficients of the
pseudo-orbitals themselves, C = O^-1/2 U, and their overlap O(R)."""

import math
from dataclasses import dataclass

import numpy as np

from mdapy.core.result import Result
from mdapy.errors import CalculationFailed


@dataclass(frozen=True)
class CrystalOrbitalPopulations(Result):
    """The crystal orbital Hamilton and overlap populations (COHP and COOP)
    of pairs of atoms.

    Attributes
    ----------
    energies : numpy.ndarray
        (F,) float64 energies in eV relative to ``fermi``.
    pairs : numpy.ndarray
        (P, 5) int32 of each pair the first atom, the second atom and the
        cell (three integers along the box vectors) of the image of the
        second atom, each pair of atoms once.
    distances : numpy.ndarray
        (P,) float64 the distance of each pair in Å.
    cohp : numpy.ndarray
        (S, P, F) float64 the COHP of each pair at the energies, in eV per
        eV, negative where the states bond the two atoms and positive where
        they are antibonding; S = 2 with collinear spin, up then down, else
        1 with both spins together.
    coop : numpy.ndarray
        (S, P, F) float64 the COOP of each pair at the energies, electrons
        per eV, positive where the states bond.
    icohp : numpy.ndarray
        (S, P) float64 the COHP of each pair integrated up to the Fermi
        level by the linear tetrahedron method, in eV.
    icoop : numpy.ndarray
        (S, P) float64 the COOP of each pair integrated up to the Fermi
        level by the linear tetrahedron method, in electrons.
    spilling : float64
        The part of the occupied states outside the pseudo-orbitals, from 0.
    completeness : float64
        The smallest over the mesh of the part of a combination of the
        pseudo-orbitals that the bands hold: near 1 when the bands are
        enough, smaller when some pseudo-orbital reaches above them.
    fermi : float64
        The Fermi level of the self-consistent field in eV.
    mesh : numpy.ndarray
        (3,) int32 number of wave vectors along each reciprocal lattice
        vector.
    """

    energies: np.ndarray
    pairs: np.ndarray
    distances: np.ndarray
    cohp: np.ndarray
    coop: np.ndarray
    icohp: np.ndarray
    icoop: np.ndarray
    spilling: float
    completeness: float
    fermi: float
    mesh: np.ndarray


def _pairs(system, cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    """(P, 5) int64 the pairs of atoms of a periodic system closer than
    cutoff, (a, b, cell of b), each once, and (P,) float64 their distances:
    in the order of the first atom, then the distance."""
    from mdapy.neighbor import NeighborList

    nl = NeighborList.build(system, cutoff)
    i = np.repeat(np.arange(len(system)), np.diff(nl.offsets))
    j, shifts = np.asarray(nl.j), np.asarray(nl.shifts, dtype=np.int64)
    x = system["positions"]
    d = np.linalg.norm(x[j] - x[i] + shifts @ system.box.matrix, axis=1)
    # each pair once: from the lower atom, or of an atom with its image the
    # cell whose first nonzero index is positive
    nonzero = shifts != 0
    leading = shifts[np.arange(len(shifts)), np.argmax(nonzero, axis=1)]
    keep = (i < j) | ((i == j) & (leading > 0))
    pairs = np.concatenate([i[keep, None], j[keep, None], shifts[keep]], axis=1)
    order = np.lexsort((d[keep], pairs[:, 0]))
    return pairs[order], d[keep][order]


def _orthonormal(amplitudes: np.ndarray) -> tuple[np.ndarray, float]:
    """U (B, F) of the coefficients C~ (B, F) of B >= F bands on F
    orthonormal functions, (C~ C~^+)^-1/2 C~ transposed, and the smallest
    eigenvalue of C~ C~^+."""
    c = np.asarray(amplitudes).T
    values, vectors = np.linalg.eigh(c @ np.conj(c).T)
    if not values[0] > 1e-8:
        raise CalculationFailed(
            "the bands do not hold every pseudo-orbital: take more bands"
        )
    root = (vectors / np.sqrt(values)) @ np.conj(vectors).T
    return (root @ c).T, float(values[0])


def _hamiltonians(u: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """(K, F, F) H~(k) = U diag(e) U^+ of u (K, B, F) and energies (K, B)."""
    return np.einsum("kbf,kb,kbg->kfg", u, energies, np.conj(u))


def _in_cells(
    matrices: np.ndarray, kpoints: np.ndarray, cells: np.ndarray
) -> np.ndarray:
    """(R, F, F) M(R) = 1/K sum_k exp(-2 pi i k.R) M(k) of matrices (K, F,
    F) on the whole mesh kpoints (K, 3), at the cells (R, 3)."""
    phases = np.exp(-2j * math.pi * (np.asarray(cells, dtype=float) @ kpoints.T))
    return np.einsum("rk,kfg->rfg", phases, matrices) / len(kpoints)


def _pair_weights(
    coefficients: np.ndarray,
    kpoints: np.ndarray,
    pairs: np.ndarray,
    cells: np.ndarray,
    matrices: np.ndarray,
    rows: list[np.ndarray],
) -> np.ndarray:
    """(K, B, P) the share of each state of the pairs: of a pair (a, b, n)
    Re[exp(2 pi i k.n) sum_(mu of a, nu of b) c*_mu c_nu M_mu,nu(n)], with
    coefficients (K, B, F), the matrices (R, F, F) at the cells (R, 3) that
    the pairs' cells index into by position, and the functions rows of each
    atom."""
    index = {tuple(c): i for i, c in enumerate(np.asarray(cells).tolist())}
    out = np.zeros((len(kpoints), coefficients.shape[1], len(pairs)))
    for p, (a, b, *n) in enumerate(np.asarray(pairs).tolist()):
        block = matrices[index[tuple(n)]][np.ix_(rows[a], rows[b])]
        left = np.conj(coefficients[:, :, rows[a]])
        right = coefficients[:, :, rows[b]]
        phase = np.exp(2j * math.pi * (kpoints @ np.asarray(n, dtype=float)))
        value = np.einsum("kbm,mn,kbn->kb", left, block, right)
        out[:, :, p] = (phase[:, None] * value).real
    return out


def _classes(
    pairs: np.ndarray,
    fractions: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    atoms: np.ndarray,
) -> np.ndarray:
    """(P,) int64 of each pair (a, b, n) the least pair of its class, the
    pairs that the operations x -> R x + t carry onto each other, a pair or
    its reverse (b, a, -n); fractions (N, 3) of the atoms, rotations (K, 3,
    3), translations (K, 3) and the atom each operation takes each atom to,
    atoms (K, N)."""
    pairs = np.asarray(pairs).tolist()
    index = {}
    for p, (a, b, *n) in enumerate(pairs):
        index[(a, b, *n)] = p
        index.setdefault((b, a, *(-c for c in n)), p)
    parent = list(range(len(pairs)))

    def root(p: int) -> int:
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    fractions = np.asarray(fractions, dtype=float)
    for r, t, moved in zip(rotations, translations, atoms):
        # the cell of the image of each atom
        shifts = np.round(fractions @ np.asarray(r).T + t - fractions[moved])
        for p, (a, b, *n) in enumerate(pairs):
            image = np.asarray(r) @ n + shifts[b] - shifts[a]
            q = index.get((int(moved[a]), int(moved[b]), *image.astype(int).tolist()))
            if q is not None:
                low, high = sorted((root(p), root(q)))
                parent[high] = low
    return np.array([root(p) for p in range(len(pairs))], dtype=np.int64)


def _class_mean(values: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """values (S, P, ...) with each pair's the mean over its class."""
    out = np.array(values, dtype=float)
    for c in np.unique(classes):
        members = classes == c
        out[:, members] = out[:, members].mean(axis=1, keepdims=True)
    return out


def _occupied(e1, e2, e3, e4, x):
    """The part of the states of tetrahedra with the ascending values e1 <=
    e2 <= e3 <= e4 at their corners below x, the integral of
    ``_tetrahedron_density`` up to x; the arrays broadcast together."""

    def safe(value):
        return np.where(value == 0, 1.0, value)

    rising = (x - e1) ** 3 / safe((e2 - e1) * (e3 - e1) * (e4 - e1))
    d = x - e2
    middle = (
        (e2 - e1) ** 2
        + 3 * (e2 - e1) * d
        + 3 * d**2
        - (e3 - e1 + e4 - e2) * d**3 / safe((e3 - e2) * (e4 - e2))
    ) / safe((e3 - e1) * (e4 - e1))
    falling = 1 - (e4 - x) ** 3 / safe((e4 - e1) * (e4 - e2) * (e4 - e3))
    return np.select(
        [x <= e1, x < e2, x < e3, x < e4], [0.0, rising, middle, falling], 1.0
    )


def _tetrahedron_integral(
    energies: np.ndarray, tetrahedra: np.ndarray, parts: np.ndarray, x: float = 0.0
) -> np.ndarray:
    """(S, P) the integral up to x of the densities that ``_tetrahedron_sum``
    gives of energies (S, K, B) with the weights parts (S, K, B, P): of each
    tetrahedron of each band the part of its states below x times the mean
    of the weights at its corners, over the tetrahedra (T, 4)."""
    out = np.zeros((len(energies), parts.shape[-1]))
    for s, values in enumerate(energies):
        corners = np.sort(values[tetrahedra], axis=1)  # (T, 4, B)
        below = _occupied(*(corners[:, j] for j in range(4)), x)  # (T, B)
        out[s] = np.einsum("tb,tbp->p", below, parts[s][tetrahedra].mean(axis=1))
    return out / len(tetrahedra)
