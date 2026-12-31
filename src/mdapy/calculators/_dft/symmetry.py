# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The symmetry of a crystal for the plane-wave DFT. An operation takes the
fractional coordinates x to R x + t (R integer, rows of the cell as its
vectors); it takes atom I to atom J of the same kind (and first moment). With
vectors of the moments (noncollinear spin) the operations are those of the
magnetic group: C on Cartesian vectors takes the moment of I, an axial
vector, to that of J, det(C) C m_I = tau m_J, tau -1 for an operation joined
with time reversal. By them:
  - the k-points of a mesh reduce to the irreducible ones, k equivalent to
    tau R^T k (and to -k with time reversal), each weighted by the points it
    stands for;
  - the density is the average of rho(R x + t), on the sphere rho(m') =
    1/N sum rho(R^-T m') exp(2 pi i (R^-T m') . t), the magnetization of
    noncollinear spin the average of tau det(C) C^T m(R x + t);
  - the occupations of the projectors of atom J are the average of M B_I M^T,
    M the rotation of the real harmonics, Y(C^-1 v) = M^T Y(v) with C the
    operation on Cartesian vectors;
  - the forces on J the average of C F_I, the stress of C s C^T."""

import itertools
import math
from dataclasses import dataclass

import numpy as np

from mdapy.calculators._dft import angular


@dataclass(frozen=True)
class Symmetry:
    """The operations of a crystal.

    Attributes
    ----------
    rotations : numpy.ndarray
        (K, 3, 3) int32 R on fractional coordinates.
    translations : numpy.ndarray
        (K, 3) float64 t, fractions of the cell vectors.
    cartesian : numpy.ndarray
        (K, 3, 3) float64 C on Cartesian vectors.
    atoms : numpy.ndarray
        (K, N) int32 the atom J that each operation takes atom I to.
    reversals : numpy.ndarray
        (K,) float64 tau, -1 for an operation joined with time reversal (of
        the magnetic group of noncollinear moments), else 1.
    """

    rotations: np.ndarray
    translations: np.ndarray
    cartesian: np.ndarray
    atoms: np.ndarray
    reversals: np.ndarray | None = None

    def __post_init__(self):
        if self.reversals is None:
            object.__setattr__(self, "reversals", np.ones(len(self.rotations)))

    def __len__(self) -> int:
        return len(self.rotations)

    def k_rotations(self) -> np.ndarray:
        """(K, 3, 3) int32 tau R, whose transposes take a k-point to one of
        the same energies."""
        return (self.rotations * self.reversals[:, None, None]).astype(np.int32)

    def axial(self) -> np.ndarray:
        """(K, 3, 3) float64 tau det(C) C^T, the inverse of the operation on
        an axial vector such as the magnetization."""
        det = np.linalg.det(self.cartesian)
        return (self.reversals * np.sign(det))[:, None, None] * np.transpose(
            self.cartesian, (0, 2, 1)
        )


def wanted(symmetry: bool | None) -> bool:
    """Whether the operations of the crystal are used: as symmetry says, by
    default yes."""
    return True if symmetry is None else bool(symmetry)


def fft_factors(symmetry: Symmetry) -> tuple[int, int, int]:
    """Of each lattice vector the number the FFT grid is a multiple of, so that
    the fractional translations of the operations fit it, as Quantum ESPRESSO
    makes its grid: the least common multiple of their denominators of 2, 3, 4
    or 6 (others QE drops with their operation; they add nothing here)."""
    factors = [1, 1, 1]
    for t in np.asarray(symmetry.translations, dtype=float):
        for i in range(3):
            x = t[i] - round(t[i])
            for d in (1, 2, 3, 4, 6):
                if abs(x * d - round(x * d)) < 1e-5:
                    factors[i] = math.lcm(factors[i], d)
                    break
    return tuple(factors)


def _part(symmetry: Symmetry, keep) -> Symmetry:
    """The operations of the indices or the mask keep."""
    return Symmetry(
        symmetry.rotations[keep], symmetry.translations[keep], symmetry.cartesian[keep],
        symmetry.atoms[keep], symmetry.reversals[keep],
    )  # fmt: skip


def keeping(symmetry: Symmetry, vectors) -> Symmetry:
    """The operations that leave each of the Cartesian vectors (M, 3) as it
    is, as those of a crystal in a uniform field along them; they are a
    group."""
    vectors = np.asarray(vectors, dtype=float).reshape(-1, 3)
    size = np.abs(vectors).max(initial=0.0)
    turned = np.einsum("kij,mj->kmi", symmetry.cartesian, vectors)
    return _part(
        symmetry, np.abs(turned - vectors).max(axis=(1, 2), initial=0.0) <= 1e-5 * size
    )


def _onto_itself(symmetry: Symmetry, counts, offset) -> np.ndarray:
    """Whether the transposed rotation of each operation takes the mesh of
    k-points (j + offset) / counts to itself modulo the reciprocal vectors,
    (K,) bool."""
    counts, offset = np.asarray(counts, dtype=float), np.asarray(offset, dtype=float)
    # with k = (j + offset) / counts, counts R^T k - offset is whole for every
    # j: W = counts R^T / counts whole, and (W - 1) offset too
    w = np.transpose(symmetry.k_rotations(), (0, 2, 1)) * (
        counts[:, None] / counts[None]
    )
    moved = w @ offset - offset
    return (np.abs(w - np.round(w)).max(axis=(1, 2)) < 1e-9) & (
        np.abs(moved - np.round(moved)).max(axis=1) < 1e-9
    )


def on_mesh(symmetry: Symmetry, counts, offset) -> Symmetry:
    """The operations that take the mesh of k-points of three counts and an
    offset in steps, as monkhorst_pack makes it, to itself; they are a
    group."""
    return _part(symmetry, _onto_itself(symmetry, counts, offset))


def half_step(symmetry: Symmetry, counts) -> tuple[float, float, float]:
    """The offset of a mesh of three counts, half a step along as many
    reciprocal vectors as leave it a three-fold axis where the mesh through
    Gamma has one: all three in cubic crystals, the axis alone in hexagonal
    ones. Of several with as many, that of the most operations. In the
    primitive cells of face-centred crystals no mesh but that through Gamma
    has all the operations: the shifted one keeps those of one [111], and
    completed adds the images under the others."""

    def score(offset):
        kept = _onto_itself(symmetry, counts, offset)
        threefold = bool((kept & (np.abs(traces) == 0)).any())
        return threefold, sum(offset), int(kept.sum())

    # of a proper or improper three-fold rotation the trace is 0
    traces = np.trace(symmetry.rotations, axis1=1, axis2=2)
    return max(itertools.product((0.5, 0.0), repeat=3), key=score)


def completed(kpoints, rotations) -> tuple[np.ndarray, np.ndarray]:
    """The mesh kpoints (K, 3) with its images under the transposed rotations
    of a group, which then take it to itself: the distinct points modulo the
    reciprocal vectors, those of kpoints first, and their weights adding up to
    one, of how often each is met."""
    kpoints = np.asarray(kpoints, dtype=float)
    images = np.concatenate([kpoints, *(kpoints @ r for r in rotations)])
    images -= np.floor(images + 0.5 + 1e-9)
    keys = np.round(images * 1e6).astype(np.int64)
    _, first, place = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    times = np.bincount(place.reshape(-1)[len(kpoints) :], minlength=len(first))
    order = np.argsort(first)
    return images[first[order]], times[order] / times.sum()


def on_grid(symmetry: Symmetry, grid) -> Symmetry:
    """The operations that take every point of the FFT grid (three sizes) to
    another, for what is moved on the grid itself, as the bands of the exact
    exchange; they are a group. The others are dropped, as Quantum ESPRESSO
    drops those of the first kind for every functional: a translation between
    the points, such as that of the inversion about the middle of two atoms
    off their sites, or a rotation that mixes two cell vectors whose numbers
    of points do not fit."""
    sizes = np.asarray(grid, dtype=float)
    translations = np.round(symmetry.translations * sizes) / sizes
    turned = symmetry.rotations * (sizes[:, None] / sizes[None])
    keep = np.flatnonzero(
        (np.abs(symmetry.translations - translations).max(axis=1) < 1e-5)
        & (np.abs(turned - np.round(turned)).max(axis=(1, 2)) < 1e-9)
    )
    return Symmetry(
        symmetry.rotations[keep], translations[keep], symmetry.cartesian[keep],
        symmetry.atoms[keep], symmetry.reversals[keep],
    )  # fmt: skip


def operations(
    cell, fractions, kinds, magmoms=None, tolerance: float = 1e-5
) -> Symmetry:
    """The operations of a cell of rows cell (bohr) with atoms of kinds at
    fractions, those of first moments magmoms keeping them; tolerance in bohr,
    as spglib's symprec. Moments (N, 3), Cartesian vectors, give the magnetic
    group: the operations of the crystal that take each moment to that of its
    image, or to its opposite joined with time reversal."""
    import spglib

    cell = np.asarray(cell, dtype=float)
    fractions = np.asarray(fractions, dtype=float)
    labels = np.asarray(kinds, dtype=np.int64)
    vectors = None
    if magmoms is not None and np.ndim(magmoms) == 2:
        vectors, magmoms = np.asarray(magmoms, dtype=float), None
    if magmoms is not None:
        pairs = [(int(k), round(float(m), 8)) for k, m in zip(labels, magmoms)]
        index = {p: i for i, p in enumerate(dict.fromkeys(pairs))}
        labels = np.array([index[p] for p in pairs], dtype=np.int64)
    # it gives None or raises, as a setting of its own says, which phonopy changes
    try:
        found = spglib.get_symmetry((cell, fractions, labels), symprec=tolerance)
    except spglib.SpglibError:
        found = None
    if found is None:
        rotations, translations = np.eye(3, dtype=np.int32)[None], np.zeros((1, 3))
    else:
        rotations = np.asarray(found["rotations"], dtype=np.int32)
        translations = np.asarray(found["translations"], dtype=float)
    # x_cart = A^T x with A the rows of the cell
    lattice = cell.T
    cartesian = lattice @ rotations @ np.linalg.inv(lattice)
    n = len(fractions)
    atoms = np.zeros((len(rotations), n), dtype=np.int32)
    for k, (r, t) in enumerate(zip(rotations, translations)):
        images = fractions @ r.T + t
        apart = images[:, None, :] - fractions[None, :, :]
        off = np.linalg.norm((apart - np.round(apart)) @ cell, axis=2)
        atoms[k] = np.argmin(off, axis=1)
        if not (off[np.arange(n), atoms[k]] < 10 * tolerance).all():
            raise ValueError("an operation of spglib takes an atom to none")
        if not (labels[atoms[k]] == labels).all():
            raise ValueError("an operation of spglib takes an atom to another kind")
    if vectors is None:
        return Symmetry(rotations, translations, cartesian, atoms)
    return _magnetic(Symmetry(rotations, translations, cartesian, atoms), vectors)


def _magnetic(crystal: Symmetry, vectors: np.ndarray) -> Symmetry:
    """The operations of crystal that keep the moments vectors (N, 3), axial:
    det(C) C m_I = tau m_J for every atom I and its image J, tau 1, else -1
    with time reversal; the others dropped."""
    scale = max(1.0, float(np.abs(vectors).max()))
    keep, reversals = [], []
    for k, (c, atoms) in enumerate(zip(crystal.cartesian, crystal.atoms)):
        image = np.sign(np.linalg.det(c)) * vectors @ c.T
        for tau in (1.0, -1.0):
            if np.abs(image - tau * vectors[atoms]).max() < 1e-6 * scale:
                keep.append(k)
                reversals.append(tau)
                break
    keep = np.asarray(keep, dtype=np.int64)
    return Symmetry(
        crystal.rotations[keep], crystal.translations[keep],
        crystal.cartesian[keep], crystal.atoms[keep], np.asarray(reversals),
    )  # fmt: skip


def identity(atoms: int) -> Symmetry:
    """The identity alone, for a cell taken without symmetry."""
    return Symmetry(
        np.eye(3, dtype=np.int32)[None], np.zeros((1, 3)), np.eye(3)[None],
        np.arange(atoms, dtype=np.int32)[None],
    )  # fmt: skip


def irreducible(
    kpoints: np.ndarray, rotations: np.ndarray, reversal: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """The irreducible k-points (fractions of the reciprocal vectors) of a
    full mesh kpoints (K, 3), each the first of its star under R^T and -1
    (R^T alone without reversal) met in the mesh, and their weights adding
    up to one."""
    owner = stars(kpoints, rotations, reversal)
    first = np.unique(owner)
    weights = np.array([(owner == i).sum() for i in first], dtype=float)
    return np.asarray(kpoints, dtype=float)[first], weights / weights.sum()


def mesh(
    counts, cell, fractions, kinds, moments, spinors: bool, reduced: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The k-points of a mesh through Gamma of three counts, as a field of the
    cell takes them, and their weights adding up to one: irreducible under the
    operations that keep the first moments, None, (N,) or, of spinors, (N, 3)
    too, if reduced, else under time reversal alone, which spinors with
    moments lack."""
    from . import loader

    if spinors and moments is not None and np.ndim(moments) == 1:  # along z
        moments = np.outer(moments, [0.0, 0.0, 1.0])
    reversal = not (spinors and moments is not None)
    full = np.asarray(
        loader.module().monkhorst_pack([int(c) for c in counts], [0.0, 0.0, 0.0], False)[0]
    )  # fmt: skip
    group = (
        operations(cell, fractions, kinds, moments) if reduced else identity(len(kinds))
    )
    kpoints, weights = irreducible(full, group.k_rotations(), reversal)
    return np.ascontiguousarray(kpoints), weights


def stars(
    kpoints: np.ndarray, rotations: np.ndarray, reversal: bool = True
) -> np.ndarray:
    """Of each k-point of a full mesh kpoints (K, 3), fractions of the
    reciprocal vectors, the index of the first of its star under R^T and -1
    (R^T alone without reversal) met in the mesh, (K,) int64."""
    return star_operations(kpoints, rotations, reversal)[0]


def star_operations(
    kpoints: np.ndarray, rotations: np.ndarray, reversal: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of each k-point of a full mesh kpoints (K, 3), fractions of the
    reciprocal vectors, the first of its star met in the mesh, the operation
    (an index into rotations, the first identity for the first of the star
    itself) and the sign s with k = s R^T k_first modulo the reciprocal
    lattice: three (K,) arrays, int64, int64 and float64. Without reversal
    (time reversal, which magnetized spinors break) s is always 1."""
    kpoints = np.asarray(kpoints, dtype=float)
    rotations = np.asarray(rotations)

    def key(k):
        wrapped = k - np.floor(k + 1e-9)
        return tuple(np.round(wrapped * 1e6).astype(np.int64))

    identity = int(
        np.flatnonzero(
            (rotations == np.eye(3, dtype=rotations.dtype)).all(axis=(1, 2))
        )[0]
    )
    where = {}
    for i, k in enumerate(kpoints):
        where.setdefault(key(k), i)
    owner = np.full(len(kpoints), -1)
    operation = np.full(len(kpoints), identity)
    signs = np.ones(len(kpoints))
    for i, k in enumerate(kpoints):
        if owner[i] >= 0:
            continue
        owner[i] = i
        for index, r in enumerate(rotations):
            for sign in (1.0, -1.0) if reversal else (1.0,):
                j = where.get(key(sign * (r.T @ k)))
                if j is not None and owner[j] < 0:
                    owner[j], operation[j], signs[j] = i, index, sign
    return owner, operation, signs


def harmonics(cartesian: np.ndarray, lmax: int = 3) -> list[list[np.ndarray]]:
    """For each operation C, the matrices M of l = 0 ... lmax with Y_l(C^-1 v)
    = M^T Y_l(v), Y_l the column of the real harmonics of l (angular's)."""
    rng = np.random.default_rng(0)
    v = rng.normal(size=(64, 3))
    y = angular.real_harmonics(lmax, v).T  # (64, (lmax + 1)^2)
    out = []
    for c in cartesian:
        rotated = angular.real_harmonics(lmax, v @ np.linalg.inv(c).T).T
        blocks = []
        for ell in range(lmax + 1):
            part = slice(ell * ell, (ell + 1) * (ell + 1))
            m, *_ = np.linalg.lstsq(y[:, part], rotated[:, part], rcond=None)
            blocks.append(np.ascontiguousarray(m))
        out.append(blocks)
    return out


def forces(symmetry: Symmetry, f: np.ndarray) -> np.ndarray:
    """(N, 3) the forces made symmetric: F_J the average of C F_I over the
    operations that take I to J."""
    f = np.asarray(f, dtype=float)
    out = np.zeros_like(f)
    for c, atoms in zip(symmetry.cartesian, symmetry.atoms):
        out[atoms] += f @ c.T
    return out / len(symmetry)


def tensor(symmetry: Symmetry, s: np.ndarray) -> np.ndarray:
    """(3, 3) a tensor made symmetric, the average of C s C^T."""
    s = np.asarray(s, dtype=float)
    return sum(c @ s @ c.T for c in symmetry.cartesian) / len(symmetry)


def payload(symmetry: Symmetry, lmax: int = 3) -> dict:
    """The operations for the GPU: rotations (K, 9) and their inverse
    transposes R^-T (K, 9) as integers, translations (K, 3), atoms (K, N),
    the matrices of the harmonics (K, l, (2l+1)^2) flat and those of the
    magnetization, tau det(C) C^T (K, 9)."""
    inverse_t = np.array(
        [np.round(np.linalg.inv(r).T).astype(np.int32) for r in symmetry.rotations]
    )
    blocks = harmonics(symmetry.cartesian, lmax)
    flat = np.array([np.concatenate([b.ravel() for b in op]) for op in blocks])
    return {
        "rotations": np.ascontiguousarray(symmetry.rotations.reshape(-1, 9)),
        "inverse_transposes": np.ascontiguousarray(inverse_t.reshape(-1, 9)),
        "translations": np.ascontiguousarray(symmetry.translations),
        "atoms": np.ascontiguousarray(symmetry.atoms),
        "harmonics": np.ascontiguousarray(flat),
        "axial": np.ascontiguousarray(symmetry.axial().reshape(-1, 9)),
        "lmax": lmax,
    }
