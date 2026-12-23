# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The spin density of the core electrons of a PAW dataset, whose core is
frozen without spin: the core orbitals up and down of the spherical
scalar-relativistic Kohn-Sham equation of the atom, in the exchange-correlation
potential of the valence density of each spin about the nucleus and of their
own spin density, until that stands still. In hartree atomic units.

The equation of the large component R of a shell of energy e (Koelling and
Harmon), M = 1 + (e - V) / (2 c^2),

  -(1 / 2 r^2) d/dr (r^2 / M dR/dr) + (l (l + 1) / (2 M r^2) + V) R = e R,

that of Dirac for an s shell, is solved by finite elements, polynomials between
some of the points of the radial mesh times r^(s - 1), s = sqrt(1 - (Z / c)^2)
for an s shell; their matrix elements take the potential of a gradient
functional by its first derivatives alone. HSE06 is taken as PBE0 here, a
quarter of the exchange of PBE replaced by that of the orbitals: its screening,
of 1 / 0.11 bohr, is far wider than a core. (Slater functions of many exponents
leave some percent of the small difference between the spins at the nucleus,
where the potential of a gradient functional is singular.)"""

import math

import numpy as np

from mdapy.calculators._dft import paw, radial
from mdapy.errors import CalculationFailed

LIGHT = 137.035999177  # the speed of light, CODATA 2022
_FLOOR = 1e-14  # the least density of a spin, 1/bohr^3
_STEPS = 60  # of the spin density of the core
# the shells as they fill the cores of datasets, (n, l); the 4f shell comes
# before 5s and 5p where these are left to the valence
_SHELLS = ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2))
_OUTER = ((5, 0), (5, 1), (4, 3), (5, 2), (6, 0), (6, 1))


# ----- the functional -----


def _pw92(rs, a, a1, b1, b2, b3, b4):
    x = np.sqrt(rs)
    q = 2 * a * x * (b1 + x * (b2 + x * (b3 + x * b4)))
    return -2 * a * (1 + a1 * rs) * np.log(1 + 1 / q)


def _energy(name: str, up, down, uu, ud, dd):
    """The exchange-correlation energy per volume of LDA (Perdew and Wang
    1992), PBE or PBEsol from the densities of the spins and the products of
    their gradients, by operations that take complex numbers; of ``"hse"``
    that of PBE with three quarters of its exchange."""
    gradient = not name.startswith("lda")
    solid = name.startswith("pbesol")
    beta = 0.046 if solid else 0.06672455060314922
    mu = 10 / 81 if solid else 0.06672455060314922 * math.pi**2 / 3
    total = 0.0
    for n, g in ((up, uu), (down, dd)):  # exchange, of each spin alone
        rho = 2 * n
        e = -0.75 * (3 / math.pi) ** (1 / 3) * rho ** (4 / 3)
        if gradient:
            s2 = g / ((3 * math.pi**2) ** (2 / 3) * rho ** (8 / 3))
            e = e * (1.804 - 0.804 / (1 + mu * s2 / 0.804))
        total = total + (0.375 if name == "hse" else 0.5) * e
    n = up + down
    zeta = (up - down) / n
    rs = (3 / (4 * math.pi * n)) ** (1 / 3)
    e0 = _pw92(rs, 0.0310906908696549, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    e1 = _pw92(rs, 0.01554534543482745, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    stiffness = -_pw92(
        rs, 0.0168868639404269, 0.11125, 10.357, 3.6231, 0.88026, 0.49671
    )
    f = ((1 + zeta) ** (4 / 3) + (1 - zeta) ** (4 / 3) - 2) / (2 ** (4 / 3) - 2)
    z4 = zeta**4
    ec = (
        e0 + stiffness * f / 1.7099209341613657 * (1 - z4) + (e1 - e0) * f * z4
    )  # f''(0) = 1.7099...
    if gradient:
        gamma = (1 - math.log(2)) / math.pi**2
        phi = 0.5 * ((1 + zeta) ** (2 / 3) + (1 - zeta) ** (2 / 3))
        fermi = (3 * math.pi**2 * n) ** (1 / 3)
        t2 = (uu + 2 * ud + dd) * math.pi / (16 * phi**2 * fermi * n**2)
        a = beta / gamma / (np.exp(-ec / (gamma * phi**3)) - 1)
        x = a * t2
        ec = ec + gamma * phi**3 * np.log(
            1 + beta / gamma * t2 * (1 + x) / (1 + x + x * x)
        )
    return total + n * ec


def potentials(name: str, up, down, slope_up, slope_down) -> tuple:
    """(v_up, v_down, w_up, w_down) of radial densities and their slopes: the
    matrix element of the exchange-correlation potential of a spin with a
    product p(r) of spherical functions is int (v p + w p') 4 pi r^2 dr. By the
    complex step."""
    n = [np.maximum(up, _FLOOR), np.maximum(down, _FLOOR)]
    s = [np.where(up > _FLOOR, slope_up, 0.0), np.where(down > _FLOOR, slope_down, 0.0)]
    h = 1e-30
    out = []
    for shifted in range(4):
        x = [np.asarray(v, dtype=complex) for v in (*n, *s)]
        x[shifted] = x[shifted] + 1j * h
        a, b, ga, gb = x
        out.append(_energy(name, a, b, ga * ga, ga * gb, gb * gb).imag / h)
    return tuple(out)


# ----- the nucleus -----


def contact_weights(r: np.ndarray, rab: np.ndarray, z: float, relativistic: bool):
    """(M,) float64 the weights of the values of a spherical density on the
    mesh r in its contact with a nucleus of charge z: the density at the
    nucleus, or of a relativistic one, which diverges there as r^(2s - 2), s =
    sqrt(1 - (z / c)^2), its mean over the sphere of Thomson's radius T = z / c^2,
    of the weight (T / 2) / (r + T / 2)^2 dr. Below the mesh the density goes
    on from its first point with that power and Kato's cusp."""
    out = np.zeros(len(r))
    if not relativistic:
        out[0] = 1 + 2 * z * r[0]
        return out
    half = 0.5 * z / LIGHT**2
    out += radial.simpson_weights(rab) * half / (r + half) ** 2
    power = 2 * math.sqrt(1 - (z / LIGHT) ** 2) - 2
    x, w = np.polynomial.legendre.leggauss(60)
    x, w = 20 * (x + 1), 20 * w  # r = r_0 exp(-x)
    inner = r[0] * np.exp(-x)
    out[0] += (
        w * inner * half / (inner + half) ** 2
        * np.exp(-power * x) * (1 + 2 * z * (r[0] - inner))
    ).sum()  # fmt: skip
    return out


def slope(f: np.ndarray, r: np.ndarray) -> np.ndarray:
    """df/dr of the rows of f on a logarithmic mesh, by differences of fourth
    order in log r, of second at its ends."""
    step = math.log(r[1] / r[0])
    out = np.gradient(f, step, axis=-1)
    out[..., 2:-2] = (
        f[..., :-4] - 8 * f[..., 1:-3] + 8 * f[..., 3:-1] - f[..., 4:]
    ) / (12 * step)
    return out / r


def elements(r: np.ndarray, z: float, reach: float, power: float) -> tuple:
    """Finite elements on the mesh r up to about reach, where they vanish:
    r^power times polynomials of degree 6, continuous, over the intervals from 0
    to about 0.25 / z and on by factors of about 1.6. (points, weights, values,
    slopes): the points of the mesh interval by interval (T,), an end shared by
    two of them twice, as the slopes differ there; the weights dr of Simpson's
    rule (T,); the functions and their derivatives (K, T)."""
    step = math.log(r[1] / r[0])
    stride = 2 * max(1, round(math.log(1.6) / step / 2))
    first = 2 * max(1, round(math.log(0.25 / z / r[0]) / step / 2))
    last = min(round(math.log(reach / r[0]) / step), len(r) - 1)
    ends = [0, *range(first, last + 1, stride)]
    degree = 6
    nodes = -np.cos(math.pi * np.arange(degree + 1) / degree)  # of Chebyshev
    points, weights, parts = [], [], []
    for i, (a, b) in enumerate(zip(ends[:-1], ends[1:])):
        inside = np.arange(a, b + 1)
        left = 0.0 if i == 0 else r[a]
        half = 0.5 * (r[b] - left)
        x = (r[inside] - left) / half - 1
        value = np.empty((degree + 1, len(x)))
        derivative = np.empty_like(value)
        for j in range(degree + 1):
            others = np.delete(nodes, j)
            scale = np.prod(nodes[j] - others)
            factors = x - others[:, None]
            value[j] = np.prod(factors, axis=0) / scale
            derivative[j] = sum(
                np.prod(np.delete(factors, m, axis=0), axis=0) for m in range(degree)
            ) / (scale * half)
        points.append(inside)
        weights.append(radial.simpson_weights(step * r[inside]))
        parts.append((value, derivative))
    points = np.concatenate(points)
    values = np.zeros((degree * len(parts) + 1, len(points)))
    slopes = np.zeros_like(values)
    at = 0
    for i, (value, derivative) in enumerate(parts):
        block = np.s_[degree * i : degree * (i + 1) + 1, at : at + value.shape[1]]
        values[block], slopes[block] = value, derivative
        at += value.shape[1]
    x = r[points]
    front = x**power
    slopes = (slopes + power / x * values) * front
    return points, np.concatenate(weights), (values * front)[:-1], slopes[:-1]


def shells(electrons: int) -> list[tuple[int, int]]:
    """The shells (n, l) of a core of closed shells; ValueError for a number
    of electrons that no such core has."""
    out, left = [], electrons
    queue = list(_SHELLS)
    while left > 0:
        if not queue:
            if len(out) != len(_SHELLS):
                break
            queue = list(_OUTER)
            if left >= 14 and left < 22:  # 4f without 5s and 5p
                queue = [(4, 3), *[s for s in _OUTER if s != (4, 3)]]
        n, ell = queue.pop(0)
        out.append((n, ell))
        left -= 2 * (2 * ell + 1)
        if len(out) == len(_SHELLS) + len(_OUTER):
            break
    if left != 0:
        raise ValueError(f"{electrons} electrons are no core of closed shells")
    return out


class CoreSpin:
    """The core of a PAW species for its spin density.

    Parameters
    ----------
    pp : Pseudopotential
        With its PAW dataset.
    data : dict
        What paw.onecenter gives for it.
    z : int32
        The charge of the nucleus.
    functional : str
        ``"lda..."``, ``"pbe..."``, ``"pbesol..."`` or ``"hse"``.
    """

    def __init__(self, pp, data: dict, z: int, functional: str):
        self.functional, self.element = functional, pp.element
        self.r, self.rab = np.asarray(pp.r), np.asarray(pp.rab)
        r = self.r
        self.contact = contact_weights(r, self.rab, z, pp.paw.relativistic)
        self.shells = shells(round(z - pp.valence))
        # the sphere of the partial waves, whose edge the window smooths
        edge = r[min(pp.paw.augmentation_points, len(r)) - 1]
        x = np.clip((r / edge - 0.7) / 0.25, 0.0, 1.0)
        self.window = 1 - x * x * (3 - 2 * x)
        self.core = np.asarray(data["ae_core"], dtype=float)
        self.core_slope = slope(self.core, r)
        atom = np.asarray(pp.atom) / (4 * math.pi * r * r)
        free = np.zeros(data["coef"].shape[0])
        at, functions = 0, [
            (p, m) for p, b in enumerate(pp.projectors) for m in range(2 * b.angular + 1)
        ]  # fmt: skip
        for a, (p, _) in enumerate(functions):
            free[at] = pp.paw.occupations[p] / (2 * pp.projectors[p].angular + 1)
            at += len(functions) - a
        self.spherical = (
            data["coef"][:, 0][:, None] * data["ae"][data["pair"]]
        ) / (math.sqrt(4 * math.pi) * r * r)  # fmt: skip
        self.free = self.window * (free @ self.spherical) + (1 - self.window) * atom
        if self.shells:
            self.__solve(z, pp.paw.relativistic)
            if functional == "hse":
                self.__valence_exchange(pp, data)

    def __solve(self, z: int, relativistic: bool) -> None:
        """The bases of the shells and their orbitals in the free atom."""
        self.orbitals = []  # of the shells, r R
        r = self.r
        charge = 4 * math.pi * (self.core + self.free)
        hartree = paw._hartree(0, (charge * r * r)[None], r, math.log(r[1] / r[0]))[0]
        potential = hartree - z / r
        self.bases, self.fixed, self.energies = [], [], []
        half = 0.5 * (self.core + self.free)
        v, _, w, _ = potentials(
            self.functional, half, half, *[slope(half, r)] * 2
        )  # fmt: skip
        # the potential in the mass holds that of exchange and correlation too
        whole = potential + v - slope(w * r * r, r) / (r * r)
        for n, ell in self.shells:
            power = (
                math.sqrt(1 - (z / LIGHT) ** 2) - 1
                if relativistic and ell == 0
                else ell
            )
            points, weights, values, slopes = elements(r, z, 12.0, power)
            self.points, self.measure = points, weights * r[points] ** 2
            measure, local, full = self.measure, potential[points], whole[points]
            make = np.linalg.inv(np.linalg.cholesky((values * measure) @ values.T))
            values, slopes = make @ values, make @ slopes
            energy = 0.0
            mean = self.elements(values, slopes, v, w)
            for _ in range(12 if relativistic else 1):
                mass = 1 + (energy - full) / (2 * LIGHT**2) if relativistic else 1.0
                fixed = 0.5 * (slopes * measure / mass) @ slopes.T
                fixed += 0.5 * ell * (ell + 1) * (values * weights / mass) @ values.T
                fixed += (values * measure * local) @ values.T
                before, energy = energy, np.linalg.eigvalsh(fixed + mean)[n - ell - 1]
                if abs(energy - before) < 1e-9 * abs(energy):
                    break
            self.bases.append((values, slopes))
            self.fixed.append(fixed)
            self.energies.append(float(energy))
            state = np.linalg.eigh(fixed + mean)[1][:, n - ell - 1]
            self.orbitals.append(self.on_mesh(state @ values) * r)

    def on_mesh(self, f: np.ndarray) -> np.ndarray:
        """(..., M) on the mesh of functions (..., T) on the points."""
        out = np.zeros((*f.shape[:-1], len(self.r)))
        out[..., self.points] = f
        return out

    def exchange(self, shell: int, left, right, ell: int) -> np.ndarray:
        """(..., K, K) minus the exchange integrals of the functions a, b of
        the basis of a shell with the orbitals r R, left and right (..., M), of
        angular momentum ell: the sum over their 2 ell + 1 places divided by it,
        sum_L (2 ell + 1) (3j)^2 int a left V_L[right b] / (2 ell + 1), V_L of the kernel
        r_<^L / r_>^(L+1)."""
        r, own = self.r, self.shells[shell][1]
        count = self.points[-1] + 1
        basis = self.bases[shell][0]
        rows = self.on_mesh(basis)[:, :count] * r[:count]
        products = right[..., None, :count] * rows
        shape = products.shape
        first = basis * self.measure / r[self.points]
        out = 0.0
        x, weights = np.polynomial.legendre.leggauss(own + ell + 2)
        legendre = [
            np.polynomial.legendre.legval(x, np.eye(ell + own + 1)[k])
            for k in range(ell + own + 1)
        ]
        for big in range(abs(own - ell), own + ell + 1, 2):
            square = (
                0.5 * (weights * legendre[own] * legendre[ell] * legendre[big]).sum()
            )
            v = paw._hartree(
                big, products.reshape(-1, count), r[:count], math.log(r[1] / r[0])
            ).reshape(shape)
            v = v[..., self.points] * left[..., None, self.points]
            out = out - square * np.einsum("ir,...jr->...ij", first, v)
        return 0.5 * (out + np.swapaxes(out, -1, -2))

    def __valence_exchange(self, pp, data: dict) -> None:
        """Of each shell (P, K, K), what an occupation of each pair of
        projector functions adds to the exchange operator of its spin: that of
        two functions of the same l and m with their AE partial waves."""
        waves, angular = pp.paw.ae_waves, [b.angular for b in pp.projectors]
        functions = [(p, m) for p, b in enumerate(angular) for m in range(2 * b + 1)]
        pairs = [
            (p, q) if angular[p] == angular[q] and m == n else None
            for a, (p, m) in enumerate(functions)
            for q, n in functions[a:]
        ]
        self.valence = []
        for shell in range(len(self.shells)):
            size = len(self.bases[shell][0])
            made = {
                (p, q): self.exchange(shell, waves[p], waves[q], angular[p])
                for p, q in set(pairs) - {None}
            }
            none = np.zeros((size, size))
            self.valence.append(np.array([made.get(pair, none) for pair in pairs]))

    def elements(self, values, slopes, v, w) -> np.ndarray:
        """(..., K, K) the matrix elements of the potential (v, w) of
        potentials (..., M) between the functions of a basis."""
        v = v[..., self.points] * self.measure
        w = w[..., self.points] * self.measure
        first = np.einsum("ir,...r,jr->...ij", values, v, values, optimize=True)
        second = np.einsum("ir,...r,jr->...ij", slopes, w, values, optimize=True)
        return first + second + np.swapaxes(second, -1, -2)

    def spin_density(self, becsum: np.ndarray, tolerance: float = 1e-9) -> np.ndarray:
        """(A, M) float64 the spin density of the core, spherical, on the
        mesh, of the occupations (A, 2, P) of the projector functions of
        atoms of this species. CalculationFailed when it does not stand still
        after _STEPS steps."""
        r = self.r
        spin = np.zeros((len(becsum), len(r)))
        if not self.shells:
            return spin
        if not np.isfinite(becsum).all():
            raise CalculationFailed(self.__failure("is not finite"))
        valence = becsum @ self.spherical  # (A, 2, M)
        moment = self.window * (valence[:, 0] - valence[:, 1])
        total = self.window * valence.sum(axis=1) + (1 - self.window) * self.free
        total_slope = slope(total, r) + self.core_slope
        moment_slope = slope(moment, r)
        total = total + self.core
        spin_slope = np.zeros_like(spin)
        hybrid = self.functional == "hse"
        orbitals = [np.broadcast_to(o, (len(spin), 2, len(r))) for o in self.orbitals]
        # the rounding of the two spins, each of half the core at the nucleus
        tolerance = max(tolerance, 2e-12 * float(self.core @ self.contact))
        for _ in range(_STEPS):
            m, dm = moment + spin, moment_slope + spin_slope
            v_up, v_down, w_up, w_down = potentials(
                self.functional, 0.5 * (total + m), 0.5 * (total - m),
                0.5 * (total_slope + dm), 0.5 * (total_slope - dm),
            )  # fmt: skip
            v, w = np.stack([v_up, v_down], 1), np.stack([w_up, w_down], 1)
            found = np.zeros((len(spin), len(self.points)))
            found_slope = np.zeros_like(found)
            following = []
            for i, (n, ell) in enumerate(self.shells):
                values, slopes = self.bases[i]
                h = self.fixed[i] + self.elements(values, slopes, v, w)
                if hybrid:
                    h += 0.25 * np.einsum("asp,pij->asij", becsum, self.valence[i])
                    for (_, other), o in zip(self.shells, orbitals):
                        h += 0.25 * (2 * other + 1) * self.exchange(i, o, o, other)
                c = np.linalg.eigh(h)[1][..., n - ell - 1]  # (A, 2, K)
                orbital, its_slope = c @ values, c @ slopes
                following.append(self.on_mesh(orbital) * r)
                share = (2 * ell + 1) / (4 * math.pi) * np.array([1.0, -1.0])
                found += np.einsum("s,asr->ar", share, orbital**2)
                found_slope += np.einsum("s,asr->ar", 2 * share, orbital * its_slope)
            orbitals = following
            before = spin
            spin, spin_slope = self.on_mesh(found), self.on_mesh(found_slope)
            change = np.abs((spin - before) @ self.contact).max()
            if change < tolerance:
                return spin
        raise CalculationFailed(
            self.__failure(
                f"at the nucleus still changes by {change:.1e} 1/bohr^3 after {_STEPS} steps"
            )
        )

    def __failure(self, what: str) -> str:
        return f"the spin density of the core of {self.element} {what}"
