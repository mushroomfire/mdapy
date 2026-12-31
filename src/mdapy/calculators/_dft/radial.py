# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Fourier transforms of the radial parts of a pseudopotential, in hartree
atomic units, with the conventions of Quantum ESPRESSO, so that totals compare
to a microhartree:
  - integrals by Simpson's rule on the radial mesh with its weights rab, an
    even number of points closed by the three-point rule on the last
    interval, the local parts up to the first point beyond 10 bohr (for psp8
    the whole mesh, pp.reach), made odd, and the projectors of a species all
    up to the largest of their cutoffs;
  - the local potential with the long-range -Z/r taken out by -Z erf(r)/r and
    added back in reciprocal space, and its G = 0 limit of the potential plus
    Z/r;
  - the pseudo-orbitals of the free atom normalized as QE does on reading
    the file, <chi|S|chi> = 1 where the file's are off by more than 1e-6
    (upf_check_atwfc_norm), which the occupations of DFT+U feel;
  - the local potential without its long range, the densities and the
    projectors tabulated every 0.01 / bohr and interpolated by Lagrange
    polynomials of four points, as QE 7.6; their slopes in q are those of the
    interpolation, the exact derivatives of the values used.
Every transform is per unit volume of the cell: 4 pi / Omega for the local
parts, 4 pi / sqrt(Omega) for the projectors.

The integrals of the tables of a pseudopotential, which do not depend on the
cell, are kept while the pseudopotential lives: a calculator reads its
pseudopotentials once and runs an SCF at each step of molecular dynamics."""

import math
import threading
import weakref

import numpy as np

DQ = 0.01  # 1/bohr, the step of the tables of the projectors

# id of the pseudopotential -> its tables, without the factor of the volume, by
# (what, points). They go with the pseudopotential, taken out in one step and
# without the lock: the garbage collector may take one anywhere, also while this
# thread holds the lock for another.
_TABLES: dict[int, dict[tuple[str, int], np.ndarray]] = {}
_LOCK = threading.Lock()


def _kept(pp, what: str, nq: int, make) -> np.ndarray:
    """The table `what` of nq points of the pseudopotential pp, made by make()
    the first time and kept, read only, while pp lives."""
    tables = _TABLES.get(id(pp))
    if tables is None:
        with _LOCK:  # so that two threads do not watch pp twice
            tables = _TABLES.get(id(pp))
            if tables is None:
                tables = _TABLES[id(pp)] = {}
                weakref.finalize(pp, _TABLES.pop, id(pp), None)
    table = tables.get((what, nq))
    if table is None:
        table = make()
        table.flags.writeable = False
        tables[what, nq] = table
    return table


def simpson(f: np.ndarray, rab: np.ndarray, n: int | None = None) -> float:
    """The integral of f by Simpson's rule on a mesh of weights rab, over its
    first n points (all by default); with n even, Simpson's rule on the first
    n - 1 and the last interval by (-g[n-3] + 8 g[n-2] + 5 g[n-1]) / 12, exact
    for parabolas, g = f rab."""
    n = len(f) if n is None else n
    if n < 3:
        return 0.0
    g = f[:n] * rab[:n]
    last = n - 1 if n % 2 == 1 else n - 2
    total = (
        g[0:last:2].sum() + 4.0 * g[1:last:2].sum() + g[2 : last + 1 : 2].sum()
    ) / 3
    if n % 2 == 0:
        total += (-g[n - 3] + 8.0 * g[n - 2] + 5.0 * g[n - 1]) / 12.0
    return float(total)


def simpson_weights(rab: np.ndarray, n: int | None = None) -> np.ndarray:
    """The weights of simpson over the first n points (all by default), zero
    beyond: simpson(f, rab, n) is (f * weights).sum()."""
    n = len(rab) if n is None else n
    w = np.zeros(len(rab))
    if n < 3:
        return w
    last = n - 1 if n % 2 == 1 else n - 2
    w[0:last:2] += 1.0 / 3
    w[1:last:2] += 4.0 / 3
    w[2 : last + 1 : 2] += 1.0 / 3
    if n % 2 == 0:
        w[n - 3] -= 1.0 / 12
        w[n - 2] += 8.0 / 12
        w[n - 1] += 5.0 / 12
    w[:n] *= rab[:n]
    return w


def reach(r: np.ndarray, limit: float = 10.0) -> int:
    """The points of the mesh that the local parts are integrated over: up to
    the first beyond limit in bohr, an odd number."""
    beyond = np.nonzero(r > limit)[0]
    n = int(beyond[0]) + 1 if len(beyond) else len(r)
    return 2 * ((n + 1) // 2) - 1


def bessel(l: int, x: np.ndarray) -> np.ndarray:  # noqa: E741
    """The spherical Bessel function j_l(x), l from 0 to 6: below x = max(1, l)
    by its series, whose cancellation is harmless there; beyond, for l up to 3
    by its closed form and above by the upward recurrence from j_0 and j_1,
    stable for x > l."""
    if not 0 <= l <= 6:
        raise ValueError("spherical Bessel functions up to l = 6")
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < max(1.0, float(l))
    xs, xl = x[small], x[~small]
    # x^l / (2l+1)!! sum_k (-x^2/2)^k / (k! (2l+3)(2l+5)...(2l+2k+1))
    term = xs**l / math.prod(range(1, 2 * l + 2, 2))
    total = term.copy()
    for k in range(1, 13 + 4 * l):
        term = term * (-0.5 * xs * xs) / (k * (2 * l + 2 * k + 1))
        total += term
    out[small] = total
    s, c = np.sin(xl), np.cos(xl)
    if l == 0:
        out[~small] = s / xl
    elif l == 1:
        out[~small] = s / xl**2 - c / xl
    elif l == 2:
        out[~small] = (3 / xl**3 - 1 / xl) * s - 3 * c / xl**2
    elif l == 3:
        out[~small] = (15 / xl**4 - 6 / xl**2) * s - (15 / xl**3 - 1 / xl) * c
    else:
        before, now = s / xl, s / xl**2 - c / xl
        for n in range(1, l):
            before, now = now, (2 * n + 1) / xl * now - before
        out[~small] = now
    return out


_CHUNK = 256  # rows of q of a block of the transforms


def transforms(
    rows: np.ndarray, ells: list[int], r: np.ndarray, weights: np.ndarray, q: np.ndarray
) -> np.ndarray:
    """(len(rows), len(q)): sum_r weights(r) rows_i(r) j_l_i(q r) for each row
    rows_i of values on the mesh r, with the spherical Bessel function of its
    l_i: the Simpson integrals of the tables at every q at once, j_l(q r) made
    once for each l, a block of q at a time."""
    rows = np.asarray(rows, dtype=float)
    out = np.empty((len(rows), len(q)))
    for ell in sorted(set(ells)):
        which = [i for i, e in enumerate(ells) if e == ell]
        weighted = rows[which] * weights
        for start in range(0, len(q), _CHUNK):
            j = bessel(ell, np.multiply.outer(q[start : start + _CHUNK], r))
            out[which, start : start + _CHUNK] = np.einsum("qr,kr->kq", j, weighted)
    return out


def _table_points(q: np.ndarray) -> int:
    """The points of a table every DQ that interpolates to the largest q."""
    largest = float(np.max(q)) if len(q) else 0.0
    return int(largest / DQ) + 5


def local_table(pp, nq: int, volume: float) -> np.ndarray:
    """(nq,) the local potential without its long range, every DQ from 0:
    (4 pi / Omega) int (r V(r) + Z erf(r)) sin(qr)/q dr, at q = 0 the limit
    (4 pi / Omega) int r (r V(r) + Z erf(r)) dr."""

    def make():
        n = reach(pp.r, pp.reach)
        r, rab, z = pp.r[:n], pp.rab[:n], pp.valence
        base = r * pp.local[:n] + z * np.vectorize(math.erf)(r)
        weighted = base * simpson_weights(rab)
        table = np.empty(nq)
        table[0] = (weighted * r).sum()
        for start in range(1, nq, _CHUNK):
            g = DQ * np.arange(start, min(start + _CHUNK, nq))
            sines = np.sin(np.multiply.outer(g, r))
            table[start : start + len(g)] = np.einsum("qr,r->q", sines, weighted) / g
        return table

    return 4 * math.pi / volume * _kept(pp, "local", nq, make)


def alpha(pp, volume: float) -> float:
    """The G = 0 term of the local potential, (4 pi / Omega) int r (r V(r) + Z)
    dr."""
    n = reach(pp.r, pp.reach)
    r, rab = pp.r[:n], pp.rab[:n]
    return 4 * math.pi / volume * simpson(r * (r * pp.local[:n] + pp.valence), rab)


def local_potential(pp, q: np.ndarray, volume: float) -> np.ndarray:
    """V_loc(q) of the pseudopotential pp at the moduli q (1/bohr), per unit
    volume of a cell of volume Omega: the table of local_table interpolated,
    less (4 pi / Omega) Z exp(-q^2/4) / q^2, and alpha at q = 0."""
    q = np.asarray(q, dtype=float)
    table = local_table(pp, _table_points(q), volume)
    out = interpolate(table[None], q)[0]
    zero = q < 1e-8
    safe = np.where(zero, 1.0, q)
    out -= 4 * math.pi / volume * pp.valence * np.exp(-0.25 * safe * safe) / safe**2
    out[zero] = alpha(pp, volume)
    return out


def local_potential_slope(pp, q: np.ndarray, volume: float) -> np.ndarray:
    """dV_loc/dq of local_potential at the moduli q (1/bohr) at a fixed volume:
    the slope of the interpolation plus (4 pi / Omega) Z exp(-q^2/4) (1/(2q) +
    2/q^3); zero at q = 0."""
    q = np.asarray(q, dtype=float)
    table = local_table(pp, _table_points(q), volume)
    out = interpolate_slope(table[None], q)[0]
    zero = q < 1e-8
    safe = np.where(zero, 1.0, q)
    out += (4 * math.pi / volume * pp.valence * np.exp(-0.25 * safe * safe)
            * (0.5 / safe + 2.0 / safe**3))  # fmt: skip
    out[zero] = 0.0
    return out


def density_table(
    f: np.ndarray, pp, nq: int, volume: float, weight_r2: bool
) -> np.ndarray:
    """(nq,) int f(r) j0(qr) dr / Omega every DQ from 0, times r^2 4 pi when
    weight_r2; kept for the densities of the pseudopotential, pp.atom,
    pp.core, pp.core_tau and neutral_atom(pp)."""

    def make():
        n = reach(pp.r, pp.reach)
        r, rab = pp.r[:n], pp.rab[:n]
        g = f[:n] * (4 * math.pi * r * r if weight_r2 else 1.0)
        return transforms(g[None], [0], r, simpson_weights(rab), DQ * np.arange(nq))[0]

    which = next(
        (a for a in ("atom", "core", "core_tau") if getattr(pp, a, None) is f), None
    )
    if which is None and _TABLES.get(id(pp), {}).get(("neutral atom", 0)) is f:
        which = "neutral"
    if which is None:
        return make() / volume
    return _kept(pp, f"density {which} {weight_r2}", nq, make) / volume


def neutral_atom(pp) -> np.ndarray:
    """(M,) float64 4 pi r^2 rho(r) of the free atom made neutral, the first
    density of the self-consistent field. Some files hold the density of an
    ion in PP_RHOATOM (GBRV's nickel that of 3d8 4s0, 16 of its 18
    electrons): scaled up to the valence it puts the missing electrons into
    the shells it holds, and starts a slab with an energy of the first change
    of the density 10^4 eV and more. Here they go into the most diffuse s
    pseudo-orbital, r chi(r)^2 normalized, as in the neutral atom. pp.atom
    itself, the same array, when it holds the valence to 0.05 or more, or
    the file has no s pseudo-orbital. A file without a density of the free
    atom, zeros alone (the analytical pseudopotentials of Goedecker, Teter and
    Hutter), starts from the valence in a Gaussian exp(-r^2 / 4), of about
    the width of an atom."""

    def make():
        n = reach(pp.r, pp.reach)
        if not np.any(pp.atom):
            return pp.valence * pp.r**2 * np.exp(-0.25 * pp.r**2) / (2 * math.sqrt(math.pi))  # fmt: skip
        missing = pp.valence - simpson(pp.atom, pp.rab, n)
        shells = [o.r_chi**2 for o in pp.orbitals if o.angular == 0]
        if missing < 0.05 or not shells:
            return np.empty(0)
        chi2 = max(
            shells, key=lambda c: simpson(pp.r * c, pp.rab, n) / simpson(c, pp.rab, n)
        )
        return pp.atom + missing * chi2 / simpson(chi2, pp.rab, n)

    made = _kept(pp, "neutral atom", 0, make)
    return pp.atom if made.size == 0 else made


def radial_density(
    f: np.ndarray, pp, q: np.ndarray, volume: float, weight_r2: bool
) -> np.ndarray:
    """int f(r) j0(qr) dr / Omega, times r^2 4 pi when weight_r2, interpolated
    from density_table: the Fourier transform of a density per unit volume,
    rho_core (f = rho) or the free atom (f = 4 pi r^2 rho)."""
    q = np.asarray(q, dtype=float)
    table = density_table(f, pp, _table_points(q), volume, weight_r2)
    return interpolate(table[None], q)[0]


def radial_density_slope(
    f: np.ndarray, pp, q: np.ndarray, volume: float, weight_r2: bool
) -> np.ndarray:
    """d/dq of radial_density at a fixed volume, the slope of its
    interpolation; zero at q = 0."""
    q = np.asarray(q, dtype=float)
    table = density_table(f, pp, _table_points(q), volume, weight_r2)
    out = interpolate_slope(table[None], q)[0]
    out[q < 1e-8] = 0.0
    return out


def augmentation_tables(pp, qmax: float, volume: float) -> tuple[list, np.ndarray]:
    """The keys (p, q, L) of the augmentation charges of an ultrasoft
    pseudopotential and their transforms (tables, nq), (4 pi / Omega) int r^2
    Q^L_pq(r) j_L(qr) dr up to kkbeta, every DQ from 0 to qmax and three
    steps more."""
    nq = int(qmax / DQ) + 4
    keys = sorted(pp.augmentation)

    def make():
        n = pp.kkbeta
        r, rab = pp.r[:n], pp.rab[:n]
        if not keys:
            return np.empty((0, nq))
        rows = np.array([pp.augmentation[k][:n] for k in keys])
        ells = [ell for _, _, ell in keys]
        return transforms(rows, ells, r, simpson_weights(rab), DQ * np.arange(nq))

    return keys, 4 * math.pi / volume * _kept(pp, "augmentation", nq, make)


def projector_table(pp, qmax: float, volume: float) -> np.ndarray:
    """(P, nq) the transforms of the projectors, (4 pi / sqrt(Omega)) int r^2
    beta(r) j_l(qr) dr up to kkbeta (the largest cutoff of the species, for PAW
    at least its augmentation points), every DQ from 0 to qmax and three steps
    more for the interpolation."""
    nq = int(qmax / DQ) + 4

    def make():
        n = pp.kkbeta
        r, rab = pp.r[:n], pp.rab[:n]
        if not pp.projectors:
            return np.empty((0, nq))
        rows = np.array([p.r_beta[:n] * r for p in pp.projectors])
        ells = [p.angular for p in pp.projectors]
        return transforms(rows, ells, r, simpson_weights(rab), DQ * np.arange(nq))

    return 4 * math.pi / math.sqrt(volume) * _kept(pp, "projectors", nq, make)


def orbital_scales(pp) -> np.ndarray:
    """(orbitals,) the factor that Quantum ESPRESSO gives each pseudo-orbital
    when it reads the file: 1 / sqrt(<chi|S|chi>) where that norm is off one
    by more than 1e-6, else 1. The norm is the integral of chi^2 over the
    whole mesh, with an overlap plus q_ij <beta_i|chi> <beta_j|chi> of the
    projectors of its l up to kkbeta, q that of the file; orbitals of negative
    occupation or without norm keep theirs."""
    scales = np.ones(len(pp.orbitals))
    for i, o in enumerate(pp.orbitals):
        norm = simpson(o.r_chi**2, pp.rab)
        if norm < 1e-8 or o.occupation < 0.0:
            continue
        if pp.ultrasoft:
            n = pp.kkbeta
            w = np.array([
                simpson(p.r_beta * o.r_chi, pp.rab, n) if p.angular == o.angular else 0.0
                for p in pp.projectors
            ])  # fmt: skip
            norm += float(w @ pp.q @ w)
        norm = math.sqrt(norm)
        if abs(norm - 1.0) > 1e-6:
            scales[i] = 1.0 / norm
    return scales


def orbital_table(pp, qmax: float, volume: float) -> np.ndarray:
    """(orbitals, nq) the transforms of the pseudo-orbitals of the free atom,
    (4 pi / sqrt(Omega)) int r^2 chi(r) j_l(qr) dr up to the reach of the local
    parts, on the steps of projector_table, each orbital times its
    orbital_scales; for the first bands, the projections and DFT+U."""
    nq = int(qmax / DQ) + 4

    def make():
        n = reach(pp.r, pp.reach)
        r, rab = pp.r[:n], pp.rab[:n]
        if not pp.orbitals:
            return np.empty((0, nq))
        scales = orbital_scales(pp)
        rows = np.array([s * o.r_chi[:n] * r for s, o in zip(scales, pp.orbitals)])
        ells = [o.angular for o in pp.orbitals]
        return transforms(rows, ells, r, simpson_weights(rab), DQ * np.arange(nq))

    return 4 * math.pi / math.sqrt(volume) * _kept(pp, "orbitals", nq, make)


def interpolate(table: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The values of a table every DQ at the moduli q, by Lagrange polynomials
    of the four points from the one at or below q on: (P, len(q))."""
    x = q / DQ
    i0 = np.floor(x).astype(int)
    p = x - i0
    u, v, w = 1 - p, 2 - p, 3 - p
    t = table
    return (t[:, i0] * (u * v * w / 6) + t[:, i0 + 1] * (p * v * w / 2)
            - t[:, i0 + 2] * (p * u * w / 2) + t[:, i0 + 3] * (p * u * v / 6))  # fmt: skip


def interpolate_slope(table: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The derivatives by q of interpolate, the slopes of its polynomials."""
    x = q / DQ
    i0 = np.floor(x).astype(int)
    p = x - i0
    u, v, w = 1 - p, 2 - p, 3 - p
    t = table
    return (t[:, i0] * (-(v * w + u * w + u * v) / 6)
            + t[:, i0 + 1] * ((v * w - p * w - p * v) / 2)
            - t[:, i0 + 2] * ((u * w - p * w - p * u) / 2)
            + t[:, i0 + 3] * ((u * v - p * v - p * u) / 6)) / DQ  # fmt: skip
