# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The projectors of norm-conserving pseudopotentials in real space: their
radial parts filtered for the grid of the bands, so that the projections
taken on the points of a sphere about each atom equal those of reciprocal
space.

On a grid the sum over the points within the sphere of an atom equals the
integral of the projector times the band plus the aliases of the grid: the
transform of the radial function at |k+G+G_L| for the vectors G_L of the
lattice of the grid (N_i b_i), all longer than the largest |k+G| of the bands
by q_stop. A radial function b(r) that vanishes from a radius R on, whose
transform equals that of the projector up to the largest |k+G| (q_pass) and
nearly vanishes from q_stop on, then gives the projections of reciprocal space
to the error of the fit; the operator beta D beta^H made of it is Hermitian
whatever that error.

The function is a uniform cubic B-spline with knots every DELTA bohr, of the
parity of l (even about r = 0 for even l, odd for odd l) and with its value,
slope and curvature zero at R: it is smooth, so that its own transform falls
fast above the stop band, and the GPU evaluates it exactly from four
coefficients. The coefficients minimize, by least squares,
int_0^q_pass (b~ - f)^2 q^2 dq + STOP_WEIGHT int_q_stop^(0.95 2 pi / DELTA) b~^2 q^2 dq,
the transforms by Gauss-Legendre quadrature on each interval of the knots.
At R = 1.5 times the cutoff of the projectors their relative error is near
1e-8 (the stop band beyond 0.95 2 pi / DELTA holds the images of the pass
band, of relative size (q_pass DELTA / 2 pi)^4, which no fit removes)."""

import math

import numpy as np

from . import radial

DELTA = 0.01  # bohr, the spacing of the knots
REACH = 1.5  # the radius of the spheres in cutoffs of the projectors
STOP_WEIGHT = 10.0
_RIDGE = 1e-14  # of the columns scaled to unit norm
_PASS_NODES = 300
_STOP_PIECE = 2.0  # 1/bohr, the pieces of the stop band of 16 nodes each


def alias_reach(cell: np.ndarray, grid) -> float:
    """The length of the shortest non-zero vector of the lattice of the
    aliases of a grid, m_i N_i b_i (1/bohr), cell rows in bohr."""
    recip = 2 * math.pi * np.linalg.inv(np.asarray(cell, dtype=float)).T
    lattice = np.asarray(grid, dtype=float)[:, None] * recip
    shifts = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1)
    shifts = shifts.reshape(-1, 3)
    shifts = shifts[np.any(shifts != 0, axis=1)]
    return float(np.linalg.norm(shifts @ lattice, axis=1).min())


def _bspline(t: np.ndarray) -> np.ndarray:
    """The uniform cubic B-spline of support (-2, 2)."""
    a = np.abs(t)
    inner = (4.0 - 6.0 * a * a + 3.0 * a**3) / 6.0
    outer = (2.0 - a) ** 3 / 6.0
    return np.where(a < 1.0, inner, np.where(a < 2.0, outer, 0.0))


def _basis(ell: int, knots: int, r: np.ndarray) -> np.ndarray:
    """(len(r), unknowns): B(r / DELTA - j) + (-1)^l B(r / DELTA + j) for j
    from 0 (even l) or 1 (odd l) to knots - 2, so that the function and its
    first two derivatives vanish at knots DELTA."""
    js = np.arange(ell % 2, knots - 1)
    t = r[:, None] / DELTA
    mirror = np.where(js > 0, (-1.0) ** ell * _bspline(t + js), 0.0)
    return _bspline(t - js) + mirror


def _transforms(ell: int, knots: int, q: np.ndarray) -> np.ndarray:
    """(len(q), unknowns) int_0^R r^2 phi_j(r) j_l(q r) dr of the basis."""
    x, w = np.polynomial.legendre.leggauss(12)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    r = (np.arange(knots)[:, None] + x).reshape(-1) * DELTA
    weights = np.tile(w, knots) * DELTA * r * r
    phi = _basis(ell, knots, r)
    out = np.empty((len(q), phi.shape[1]))
    for start in range(0, len(q), 256):
        part = q[start : start + 256]
        out[start : start + 256] = (
            radial.bessel(ell, np.multiply.outer(part, r)) * weights
        ) @ phi
    return out


def _bands(q_pass: float, q_stop: float) -> tuple:
    """The nodes and weights (with q^2) of the pass and the stop band."""
    nodes, weights = np.polynomial.legendre.leggauss(_PASS_NODES)
    qa = 0.5 * q_pass * (nodes + 1.0)
    wa = 0.5 * q_pass * weights * qa * qa
    top = 0.95 * 2.0 * math.pi / DELTA
    pieces = int(math.ceil((top - q_stop) / _STOP_PIECE))
    edges = np.linspace(q_stop, top, pieces + 1)
    gx, gw = np.polynomial.legendre.leggauss(16)
    half = 0.5 * (edges[1:] - edges[:-1])
    qb = (half[:, None] * (gx + 1.0) + edges[:-1, None]).reshape(-1)
    wb = (half[:, None] * gw).reshape(-1) * qb * qb
    return qa, wa, qb, wb


def filtered(pp, q_pass: float, q_stop: float, reach: float = REACH) -> tuple:
    """The filtered projectors of a species for bands up to |k+G| = q_pass
    (1/bohr) on a grid whose aliases start at q_stop: (P, knots + 3) float64
    coefficients of the B-spline of each projector function of pp, its
    coefficient j at column j + 1 from j = -1 to knots + 1 (zero from knots - 1
    on); the radius R (bohr) from
    which they vanish; and the worst relative errors of the transforms on the
    pass band and on the stop band, against q^2 weighted norms."""
    if not pp.projectors:
        return np.zeros((0, 3)), 0.0, 0.0, 0.0
    if not 0.0 < q_pass < q_stop:
        raise ValueError("the stop band starts beyond the pass band")
    cutoff = max(pp.r[p.cutoff_index - 1] for p in pp.projectors)
    knots = int(math.ceil(reach * cutoff / DELTA))
    key = f"real-space {q_pass:.9g} {q_stop:.9g} {reach:.9g} {DELTA:.9g}"

    def make():
        n = pp.kkbeta
        r, rab = pp.r[:n], pp.rab[:n]
        rows = np.array([p.r_beta[:n] * r for p in pp.projectors])
        ells = [p.angular for p in pp.projectors]
        qa, wa, qb, wb = _bands(q_pass, q_stop)
        target = radial.transforms(rows, ells, r, radial.simpson_weights(rab), qa)
        out = np.zeros((len(ells), knots + 3 + 2))  # the errors in the last two
        for ell in sorted(set(ells)):
            ta, tb = _transforms(ell, knots, qa), _transforms(ell, knots, qb)
            a = np.vstack(
                [ta * np.sqrt(wa)[:, None], tb * np.sqrt(STOP_WEIGHT * wb)[:, None]]
            )
            scale = np.linalg.norm(a, axis=0)
            scale[scale == 0.0] = 1.0
            big = np.vstack([a / scale, math.sqrt(_RIDGE) * np.eye(a.shape[1])])
            js = np.arange(ell % 2, knots - 1)
            for p in [i for i, e in enumerate(ells) if e == ell]:
                f = target[p]
                y = np.concatenate([f * np.sqrt(wa), np.zeros(len(qb) + a.shape[1])])
                c = np.linalg.lstsq(big, y, rcond=None)[0] / scale
                norm = max(float(np.sum(wa * f * f)), 1e-300)
                out[p, -2] = math.sqrt(np.sum(wa * (ta @ c - f) ** 2) / norm)
                out[p, -1] = math.sqrt(np.sum(wb * (tb @ c) ** 2) / norm)
                coefficients = np.zeros(knots + 3)  # j = -1 .. knots + 1
                coefficients[js + 1] = c
                # j = -1 mirrors j = 1
                coefficients[0] = (-1.0) ** ell * coefficients[2]
                out[p, : knots + 3] = coefficients
        return out

    table = radial._kept(pp, key, knots, make)
    return (
        np.ascontiguousarray(table[:, :-2]),
        knots * DELTA,
        float(table[:, -2].max()),
        float(table[:, -1].max()),
    )


def evaluate(coefficients: np.ndarray, radius: float, d: np.ndarray) -> np.ndarray:
    """(P, len(d)) the filtered radial functions of filtered() at the distances
    d (bohr), as the GPU takes them."""
    d = np.asarray(d, dtype=float)
    s = d / DELTA
    i = np.minimum(np.floor(s).astype(int), coefficients.shape[1] - 4)
    t = s - i
    w = [
        (1.0 - t) ** 3 / 6.0,
        (3.0 * t**3 - 6.0 * t * t + 4.0) / 6.0,
        (-3.0 * t**3 + 3.0 * t * t + 3.0 * t + 1.0) / 6.0,
        t**3 / 6.0,
    ]
    out = sum(coefficients[:, i + j] * w[j] for j in range(4))
    return np.where(d < radius, out, 0.0)
