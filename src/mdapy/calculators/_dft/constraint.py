# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The constraint of the magnetic moments of the atoms, an augmented
Lagrangian: the moment of atom I is M_I = sum of w(|r - tau_I|) m(r) dV over
the grid, w 1 within the inner radius of its sphere and falling to 0 at the
outer one, 1.2 times longer, smoothly (smoothstep) or linearly as Quantum
ESPRESSO's constrained_magnetization = 'atomic'; the energy mu0_I (M_I - t_I)
+ lambda (M_I - t_I)^2 with its field mu_I = mu0_I + 2 lambda (M_I - t_I). The
GPU adds the field to the potentials of each density; here are the spheres,
their points on the grid, and the force and the strain derivative of the
energy as the spheres move with the atoms. In hartree atomic units."""

import numpy as np

# the outer radius of a sphere over its inner one, as Quantum ESPRESSO's
OUTER = 1.2
SHAPES = ("smooth", "linear")


def _images(cell: np.ndarray, reach: float) -> np.ndarray:
    """(K, 3) integer translations of the cell that reach within reach of
    the cell."""
    heights = 1.0 / np.linalg.norm(np.linalg.inv(cell).T, axis=1)
    count = np.ceil(reach / heights).astype(int) + 1
    axes = [np.arange(-c, c + 1) for c in count]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def inner_radii(cell: np.ndarray, fractions: np.ndarray, kinds) -> np.ndarray:
    """(N,) the inner radius of the sphere of each atom by Quantum ESPRESSO's
    rule: 0.99 / 2 / 1.2 of the shortest distance from an atom of its species
    to another atom, periodic images included, so that the outer spheres do
    not meet."""
    cell = np.asarray(cell, dtype=float)
    x = np.asarray(fractions, dtype=float)
    kinds = np.asarray(kinds)
    shortest = np.full(int(kinds.max()) + 1, np.inf)
    images = _images(cell, float(np.linalg.norm(cell, axis=1).max()))
    for i in range(len(x)):
        d = (x[None, :, :] - x[i] + images[:, None, :]) @ cell
        r = np.linalg.norm(d, axis=-1)
        r[r < 1e-8] = np.inf
        near = r.min(axis=0)
        shortest[kinds[i]] = min(shortest[kinds[i]], near.min())
        # the atom is also as near the species of the others
        for j in np.flatnonzero(np.isfinite(near)):
            shortest[kinds[j]] = min(shortest[kinds[j]], near[j])
    return (0.99 * 0.5 * shortest / OUTER)[kinds]


def weight(d: np.ndarray, inner: float, shape: str) -> tuple[np.ndarray, np.ndarray]:
    """w(d) and dw/dd of distances d from an atom of the inner radius."""
    outer = OUTER * inner
    x = np.clip((outer - d) / (outer - inner), 0.0, 1.0)
    inside = (d > inner) & (d < outer)
    if shape == "linear":
        return x, np.where(inside, -1.0 / (outer - inner), 0.0)
    return x * x * (3.0 - 2.0 * x), np.where(
        inside, -6.0 * x * (1.0 - x) / (outer - inner), 0.0
    )


def spheres(cell, grid, fractions, radii, shape: str) -> dict:
    """The points of the grid of the cell (rows) in the outer sphere of each
    atom: offsets (N + 1,) int64, points (K,) int64 flat indices on the grid,
    weights (K,), and for the forces dw/dd (K,) and the vectors (K, 3) from
    the atom to each point."""
    cell = np.asarray(cell, dtype=float)
    grid = np.asarray(grid)
    x = np.asarray(fractions, dtype=float)
    offsets, points, weights, slopes, vectors = [0], [], [], [], []
    for i, inner in enumerate(np.asarray(radii, dtype=float)):
        outer = OUTER * inner
        heights = 1.0 / np.linalg.norm(np.linalg.inv(cell).T, axis=1)
        reach = np.ceil(outer / heights * grid).astype(int) + 1
        center = np.floor(x[i] * grid).astype(int)
        steps = [np.arange(c - r, c + r + 1) for c, r in zip(center, reach)]
        index = np.stack(np.meshgrid(*steps, indexing="ij"), -1).reshape(-1, 3)
        d = (index / grid - x[i]) @ cell
        r = np.linalg.norm(d, axis=1)
        keep = r < outer
        index, d, r = index[keep], d[keep], r[keep]
        flat = np.ravel_multi_index(tuple(np.mod(index, grid).T), tuple(grid))
        if len(np.unique(flat)) != len(flat):
            raise ValueError("the sphere of an atom meets its own periodic image")
        w, dw = weight(r, inner, shape)
        points.append(flat)
        weights.append(w)
        slopes.append(dw)
        vectors.append(d)
        offsets.append(offsets[-1] + len(flat))
    all_points = np.concatenate(points).astype(np.int64)
    if len(np.unique(all_points)) != len(all_points):
        raise ValueError("the spheres of two atoms meet")
    return {
        "offsets": np.array(offsets, dtype=np.int64),
        "points": all_points,
        "weights": np.concatenate(weights),
        "slopes": np.concatenate(slopes),
        "vectors": np.concatenate(vectors),
    }


def moments(found: dict, magnetization: np.ndarray, volume: float) -> np.ndarray:
    """(N,) M_I of a magnetization (n1, n2, n3) per bohr^3."""
    m = np.asarray(magnetization, dtype=float).reshape(-1)
    point = volume / m.size
    out = np.zeros(len(found["offsets"]) - 1)
    np.add.at(out, np.repeat(np.arange(len(out)), np.diff(found["offsets"])),
              found["weights"] * m[found["points"]] * point)  # fmt: skip
    return out


def forces(found: dict, magnetization, volume: float, fields) -> np.ndarray:
    """(N, 3) the force on each atom of the energy of the constraint as its
    sphere moves with it: mu_I sum of w'(d) (r - tau_I) / d m dV."""
    m = np.asarray(magnetization, dtype=float).reshape(-1)
    point = volume / m.size
    d = found["vectors"]
    r = np.linalg.norm(d, axis=1)
    safe = np.where(r > 0, r, 1.0)
    each = (found["slopes"] * m[found["points"]] * point / safe)[:, None] * d
    out = np.zeros((len(found["offsets"]) - 1, 3))
    np.add.at(out, np.repeat(np.arange(len(out)), np.diff(found["offsets"])), each)
    return np.asarray(fields, dtype=float)[:, None] * out


def strain_derivative(found: dict, magnetization, volume: float, fields) -> np.ndarray:
    """(3, 3) dE/d epsilon of the energy of the constraint at fixed fractions
    of the density as the spheres keep their radii: sum_I mu_I sum of w'(d)
    d_a d_b / d m dV."""
    m = np.asarray(magnetization, dtype=float).reshape(-1)
    point = volume / m.size
    d = found["vectors"]
    r = np.linalg.norm(d, axis=1)
    safe = np.where(r > 0, r, 1.0)
    atom = np.repeat(np.arange(len(found["offsets"]) - 1), np.diff(found["offsets"]))
    factor = (
        np.asarray(fields, dtype=float)[atom]
        * found["slopes"]
        * m[found["points"]]
        * point
        / safe
    )
    return np.einsum("k,ka,kb->ab", factor, d, d)
