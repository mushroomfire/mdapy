# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The one-center parts of PAW for the GPU, as Quantum ESPRESSO 7.6 takes
them: the densities of each atom on its radial mesh as sums of Y_LM(r^) n_LM(r)
/ r^2 from its occupations becsum,

  n_LM(r) = sum_ab becsum_ab G(LM, a, b) phi_a(r) phi_b(r)            (AE)
  n~_LM(r) = sum_ab becsum_ab G(LM, a, b) (phi~_a phi~_b + r^2 Q^L_ab)(r)  (PS)

G the Gaunt coefficients of the real harmonics; their Hartree and XC
energies, XC on directions of Gauss-Legendre in cos(theta) times a uniform
grid in phi of order 3 lmax_rho (and 2 more with gradients), and the
strengths D_ab = dE/d becsum_ab of AE less PS."""

import math

import numpy as np

from mdapy.calculators._dft import angular, radial


def _harmonics(lmax: int, theta, phi) -> np.ndarray:
    """((lmax + 1)^2, n) the real Y_lm of angular.real_harmonics at the angles
    (theta, phi), by operations that take complex angles, for the derivatives
    by the complex step."""
    z, rho = np.cos(theta), np.sin(theta)
    out = np.zeros(((lmax + 1) ** 2, len(z)), dtype=np.result_type(z, phi))
    p = {(0, 0): np.ones_like(z)}
    for m in range(0, lmax + 1):
        if m > 0:
            p[(m, m)] = p[(m - 1, m - 1)] * (2 * m - 1) * rho
        if m + 1 <= lmax:
            p[(m + 1, m)] = z * (2 * m + 1) * p[(m, m)]
        for ell in range(m + 2, lmax + 1):
            p[(ell, m)] = (
                (2 * ell - 1) * z * p[(ell - 1, m)] - (ell + m - 1) * p[(ell - 2, m)]
            ) / (ell - m)
    for ell in range(lmax + 1):
        for m in range(-ell, ell + 1):
            a = abs(m)
            norm = math.sqrt((2 * ell + 1) / (4 * math.pi)
                             * math.factorial(ell - a) / math.factorial(ell + a))  # fmt: skip
            if m == 0:
                value = norm * p[(ell, 0)]
            elif m > 0:
                value = math.sqrt(2) * norm * p[(ell, a)] * np.cos(a * phi)
            else:
                value = math.sqrt(2) * norm * p[(ell, a)] * np.sin(a * phi)
            out[angular.index(ell, m)] = value
    return out


def quadrature(lmax_rho: int, gga: bool, meta: bool = False) -> dict:
    """The directions of the one-center integrals as QE's PAW_rad_init: order
    3 lmax_rho, 2 more for the gradients of GGA (none for a spherical
    density), Gauss-Legendre in cos(theta) and a uniform grid in phi. A
    meta-GGA, whose energy changes faster over the directions, takes 7
    lmax_rho and no harmonics beyond the density's. Gives
    the weights ww (nx,), the harmonics of l up to lmax_rho + extra, extra 2
    with GGA (else 0), ylm (nx, lh), dY/dtheta (dylmt) and dY/dphi /
    sin(theta) (dylmp), the angles and the sin and cos of theta, l2 =
    (lmax_rho + 1)^2 and lh =
    (lmax_rho + 1 + extra)^2."""
    order, extra = (0, 0) if lmax_rho == 0 else (3 * lmax_rho, 2 if gga else 0)
    if meta:
        order, extra = 7 * lmax_rho, 0
    total = order + extra
    nphi = total + 1 + total % 2
    x, w = np.polynomial.legendre.leggauss((total + 2) // 2)
    theta = np.repeat(np.arccos(x), nphi)
    phi = np.tile(2 * math.pi * np.arange(nphi) / nphi, len(x))
    ww = np.repeat(w, nphi) * 2 * math.pi / nphi
    top = lmax_rho + extra
    h = 1e-30
    ylm = _harmonics(top, theta, phi).real
    dt = _harmonics(top, theta + 1j * h, phi).imag / h
    dp = _harmonics(top, theta, phi + 1j * h).imag / h / np.sin(theta)
    return {
        "ww": ww, "ylm": np.ascontiguousarray(ylm.T),
        "dylmt": np.ascontiguousarray(dt.T), "dylmp": np.ascontiguousarray(dp.T),
        "theta": theta, "phi": phi, "sin": np.sin(theta), "cos": np.cos(theta),
        "l2": (lmax_rho + 1) ** 2, "lh": (top + 1) ** 2,
    }  # fmt: skip


def radial_pairs(pp) -> list[tuple[int, int]]:
    """The pairs (p, q), p <= q, of the projectors of pp, in QE's order of
    the augmentation charges: q major."""
    n = len(pp.projectors)
    return [(p, q) for q in range(n) for p in range(q + 1)]


def slope(f: np.ndarray, r: np.ndarray) -> np.ndarray:
    """df/dr of the rows of f on a logarithmic mesh, by differences of fourth
    order in log r, of second at its ends."""
    step = math.log(r[1] / r[0])
    out = np.gradient(f, step, axis=-1)
    out[..., 2:-2] = (
        f[..., :-4] - 8 * f[..., 1:-3] + 8 * f[..., 3:-1] - f[..., 4:]
    ) / (12 * step)
    return out / r


def kinetic_pairs(pp, waves: np.ndarray) -> np.ndarray:
    """(Q, lmax_rho + 1, M) float64 r^2 times the kinetic energy densities of
    the radial pairs of the partial waves r phi (P, M) of a PAW species, by the
    L of their product: 1/2 grad(phi_a) . grad(phi_b) = sum_LM G(LM, a, b)
    Y_LM t^L(r),

      t^L = 1/2 {R_p' R_q' + [l_p (l_p + 1) + l_q (l_q + 1) - L (L + 1)] / 2
            R_p R_q / r^2}, R = phi radial,

    from grad f . grad g = (lap(f g) - f lap g - g lap f) / 2 on the sphere.
    The waves end at the augmentation points, the slopes there are one-sided."""
    r, n = np.asarray(pp.r), pp.paw.augmentation_points
    shape = np.asarray(waves)[:, :n] / r[:n]
    slopes = slope(shape, r[:n])
    ells = [b.angular for b in pp.projectors]
    pairs = radial_pairs(pp)
    out = np.zeros((len(pairs), pp.paw.lmax_rho + 1, len(r)))
    for i, (p, q) in enumerate(pairs):
        for big in range(pp.paw.lmax_rho + 1):
            turn = ells[p] * (ells[p] + 1) + ells[q] * (ells[q] + 1) - big * (big + 1)
            out[i, big, :n] = 0.5 * (
                r[:n] ** 2 * slopes[p] * slopes[q] + 0.5 * turn * shape[p] * shape[q]
            )
    return out


def onecenter(pp, gga: bool, meta: bool = False) -> dict:
    """The one-center data of a PAW species for the GPU:
    - the radial mesh r, rab, dx, its points mesh, kkbeta and the weights of
      Simpson's rule over the mesh (whole) and up to kkbeta (inner);
    - the quadrature of quadrature();
    - ae (Q, M) the products of AE partial waves of the radial pairs, ps (Q,
      lmax_rho + 1, M) those of the PS ones plus r^2 Q^L of each L; of a
      fully relativistic dataset ae with the products of the small
      components, which small (Q, M) holds apart, and phi the angle of each
      direction;
    - coef (P, l2) the Gaunt coefficients G(LM, a, b) of the pairs a <= b of
      projector functions, pair (P,) their radial pair;
    - the AE and PS core charges;
    - with meta, for a meta-GGA, of a dataset that holds the kinetic energy
      densities of its core (core_kinetic.dataset), those as ae_core_tau and
      ps_core_tau (M,), and ae_tau and ps_tau (Q, lmax_rho + 1, M),
      kinetic_pairs of the AE and PS partial waves."""
    data = pp.paw
    if data is None:
        raise ValueError(f"{pp.element}: not a PAW dataset")
    m = len(pp.r)
    lmax_rho = data.lmax_rho
    radial_ = radial_pairs(pp)
    where = {pair: i for i, pair in enumerate(radial_)}
    ae = np.array([data.ae_waves[p] * data.ae_waves[q] for p, q in radial_])
    small = None
    if data.ae_small_waves is not None:  # as QE: in the charge, and apart
        s = data.ae_small_waves
        small = np.array([s[p] * s[q] for p, q in radial_])
        ae = ae + small
    ps = np.zeros((len(radial_), lmax_rho + 1, m))
    for i, (p, q) in enumerate(radial_):
        ps[i] = data.ps_waves[p] * data.ps_waves[q]
        for ell in range(lmax_rho + 1):
            charge = pp.augmentation.get((p, q, ell))
            if charge is not None:
                ps[i, ell] += charge
    functions = [(p, beta.angular, mm) for p, beta in enumerate(pp.projectors)
                 for mm in range(-beta.angular, beta.angular + 1)]  # fmt: skip
    l2 = (lmax_rho + 1) ** 2
    gaunt = angular.gaunt(pp.lmax)
    coef, pair = [], []
    for a, (pa, la, ma) in enumerate(functions):
        for pb, lb, mb in functions[a:]:
            coef.append(gaunt[angular.index(la, ma), angular.index(lb, mb), :l2])
            pair.append(where[(min(pa, pb), max(pa, pb))])
    kkbeta = pp.kkbeta
    out = quadrature(lmax_rho, gga, meta)
    out.update(
        mesh=m, kkbeta=kkbeta, r=pp.r, rab=pp.rab, dx=data.dx,
        whole=radial.simpson_weights(pp.rab), inner=radial.simpson_weights(pp.rab, kkbeta),
        ae=np.ascontiguousarray(ae), ps=np.ascontiguousarray(ps),
        coef=np.ascontiguousarray(coef), pair=[int(p) for p in pair],
        ae_core=data.ae_core, ps_core=np.zeros(m) if pp.core is None else pp.core,
        lmax_rho=lmax_rho, functions=len(functions),
    )  # fmt: skip
    if small is not None:
        out["small"] = np.ascontiguousarray(small)
    if meta:
        out["ae_core_tau"], out["ps_core_tau"] = data.ae_core_tau, pp.core_tau
        out["ae_tau"] = kinetic_pairs(pp, data.ae_waves)
        out["ps_tau"] = kinetic_pairs(pp, data.ps_waves)
    return out


def initial_becsum(pp, spins: int, moment=0.0) -> np.ndarray:
    """(spins, P) the occupations of the free atom as QE's PAW_atomic_becsum:
    oc / (2l + 1) on the diagonal, shared between the spins by moment (in Bohr
    magnetons) over the valence; of noncollinear spins (spins 4, moment a
    3-vector), n and the magnetization, moment over the valence times n."""
    occ = []
    for p, beta in enumerate(pp.projectors):
        occ += [pp.paw.occupations[p] / (2 * beta.angular + 1)] * (2 * beta.angular + 1)
    n = len(occ)
    diagonal = np.zeros(n * (n + 1) // 2)
    k = 0
    for a in range(n):
        diagonal[k] = occ[a]
        k += n - a
    if spins == 1:
        return diagonal[None, :]
    if spins == 4:
        share = np.asarray(moment, dtype=float) / pp.valence
        return np.stack([diagonal] + [s * diagonal for s in share])
    share = moment / pp.valence
    return np.stack([0.5 * (1 + share) * diagonal, 0.5 * (1 - share) * diagonal])


def _cubics(d: np.ndarray, r: np.ndarray) -> np.ndarray:
    """(4, count) b0..b3 of the cubics through the four points (r, d[i]) of
    each row d[i] of d (count, 4), from Newton's divided differences."""
    d1 = [(d[:, i + 1] - d[:, i]) / (r[i + 1] - r[i]) for i in range(3)]
    d2 = [(d1[i + 1] - d1[i]) / (r[i + 2] - r[i]) for i in range(2)]
    b3 = (d2[1] - d2[0]) / (r[3] - r[0])
    b2 = d2[0] - b3 * (r[0] + r[1] + r[2])
    b1 = d1[0] - b2 * (r[1] + r[0]) - b3 * (r[0] ** 2 + r[1] ** 2 + r[0] * r[1])
    b0 = d[:, 0] - r[0] * (b1 + r[0] * (b2 + r[0] * b3))
    return np.array([b0, b1, b2, b3])


def _hartree(ell: int, f: np.ndarray, r: np.ndarray, dx: float) -> np.ndarray:
    """(count, M) the potentials of l of the rows of f (count, M), each 4 pi
    r^2 n_l(r) / (2l + 1) on the logarithmic mesh r of step dx, by Numerov's
    method as the one-center Hartree terms: y = sqrt(r) V, y'' - (l + 1/2)^2
    y = -(2l + 1) f sqrt(r), a cubic series at the origin for l < 2."""
    count, m = f.shape
    k21, nst = 2 * ell + 1, 2 * ell + 2
    sqr = np.sqrt(r)
    c2 = c3 = np.zeros(count)
    if nst - ell - 1 < 3:
        e = np.zeros((6, count))
        e[nst - ell - 2 : nst - ell + 2] = _cubics(
            -k21 * f[:, :4] / r[:4] ** nst, r[:4]
        )
        c2, c3 = e[0] / (4 * ell + 6), e[1] / (6 * ell + 12)
    ch = dx * dx / 12
    xkh2 = ch * (ell + 0.5) ** 2
    ei, di = 1.0 - xkh2, -(2.0 + 10.0 * xkh2)
    s = (k21 * ch * sqr * f).T  # (M, count)
    rhs = s[:-2] + 10.0 * s[1:-1] + s[2:]
    diag = np.full(m - 2, -di)
    fn = (sqr[m - 2] / sqr[m - 1]) ** k21
    diag[0] -= ei * (sqr[0] / sqr[1]) ** k21
    diag[-1] -= ei * fn
    rhs[0] -= (
        ei
        * sqr[0] ** k21
        * (c2 * (r[1] ** 2 - r[0] ** 2) + c3 * (r[1] ** 3 - r[0] ** 3))
    )
    # the symmetric tridiagonal system, off-diagonal -ei, by elimination
    n, off = m - 2, -ei
    c, x = np.empty(n), np.empty((n, count))
    w = diag[0]
    c[0], x[0] = off / w, rhs[0] / w
    for i in range(1, n):
        w = diag[i] - off * c[i - 1]
        c[i] = off / w
        x[i] = (rhs[i] - off * x[i - 1]) / w
    for i in range(n - 2, -1, -1):
        x[i] -= c[i] * x[i + 1]
    y = np.empty((count, m))
    y[:, 1:-1] = x.T
    c0 = y[:, 1] / sqr[1] ** k21 - c2 * r[1] ** 2 - c3 * r[1] ** 3
    y[:, 0] = sqr[0] ** k21 * (c0 + c2 * r[0] ** 2 + c3 * r[0] ** 3)
    y[:, -1] = y[:, -2] * fn
    return y / sqr


def fock_kernel(data: dict) -> np.ndarray:
    """(P, P) float64 the one-center Fock kernel of a PAW species, from the
    data of onecenter: K_pq = sum_LM G_p(LM) G_q(LM) (R^L_AE - R^L_PS)(pair
    p, pair q) over the pairs a <= b of its projector functions, R^L(a, b) =
    int F_a V^L[F_b] dr over the whole mesh, V^L the potential of the bare
    Coulomb kernel as Quantum ESPRESSO's PAW_fock_onecenter; made symmetric.
    Half of b K b is the one-center Hartree energy, AE less PS, of the
    occupations b (P,)."""
    r, dx, w = data["r"], data["dx"], data["whole"]
    coef, pair = data["coef"], np.asarray(data["pair"])
    ells = np.array([math.isqrt(lm) for lm in range(data["l2"])])
    k = np.zeros((len(pair), len(pair)))
    for ell in range(data["lmax_rho"] + 1):
        g = coef[:, ells == ell]  # (P, 2l + 1)
        if not g.any():
            continue
        scale = 4 * math.pi / (2 * ell + 1)
        parts = []
        for f in (data["ae"], data["ps"][:, ell]):  # (Q, M)
            parts.append((f * w) @ _hartree(ell, scale * f, r, dx).T)
        k += (g @ g.T) * (parts[0] - parts[1])[np.ix_(pair, pair)]
    return 0.5 * (k + k.T)
