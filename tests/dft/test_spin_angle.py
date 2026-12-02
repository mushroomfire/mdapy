# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The spin-angle coefficients of fully relativistic projectors, on the
processor: F^{l j} against L.S built from the real spherical harmonics of the
GPU by differences, (l + 1 + 2 L.S) / (2l + 1) for j = l + 1/2 and
(l - 2 L.S) / (2l + 1) for j = l - 1/2; and D on spinors of a species."""

import numpy as np
import pytest

from mdapy.calculators._dft import spin_orbit
from mdapy.calculators._dft.upf import Projector, read_upf

from dft import hamiltonians, upf_files

PAULI = (
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]]),
    np.array([[1, 0], [0, -1]], dtype=complex),
)


def angular_momentum(ell):
    """L_x, L_y, L_z on the real harmonics of l (m from -l to l): L = -i r x
    grad of each harmonic by central differences at random points, fitted
    back onto the harmonics."""
    rng = np.random.default_rng(3)
    q = rng.normal(size=(400, 3))
    q /= np.linalg.norm(q, axis=1)[:, None]
    basis = np.stack(
        [hamiltonians.ylm(ell, m, q) for m in range(-ell, ell + 1)], axis=1
    )
    h = 1e-5
    gradients = []
    for m in range(-ell, ell + 1):
        g = np.zeros_like(q)
        for d in range(3):
            step = np.zeros(3)
            step[d] = h
            g[:, d] = (
                hamiltonians.ylm(ell, m, q + step) - hamiltonians.ylm(ell, m, q - step)
            ) / (2 * h)
        gradients.append(g)
    out = []
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        columns = [-1j * (q[:, a] * g[:, b] - q[:, b] * g[:, a]) for g in gradients]
        coefficients, *_ = np.linalg.lstsq(
            basis.astype(complex), np.stack(columns, axis=1), rcond=None
        )
        out.append(coefficients)
    return out


@pytest.mark.parametrize("ell", [0, 1, 2, 3])
def test_the_projectors_of_j(ell):
    width = 2 * ell + 1
    lx, ly, lz = angular_momentum(ell)
    two_ls = sum(np.kron(s, m) for s, m in zip(PAULI, (lx, ly, lz)))  # spin the slowest
    identity = np.eye(2 * width)
    plus = spin_orbit.spin_angle(ell, ell + 0.5)
    np.testing.assert_allclose(plus, ((ell + 1) * identity + two_ls) / width, atol=1e-8)
    assert np.trace(plus).real == pytest.approx(2 * ell + 2)
    if ell > 0:
        minus = spin_orbit.spin_angle(ell, ell - 0.5)
        np.testing.assert_allclose(minus, (ell * identity - two_ls) / width, atol=1e-8)
        np.testing.assert_allclose(plus + minus, identity, atol=1e-12)
        np.testing.assert_allclose(plus @ minus, 0.0, atol=1e-12)
    np.testing.assert_allclose(plus @ plus, plus, atol=1e-12)
    # the states |l j m_j>: orthonormal, J_z = L_z + S_z of each m_j
    states = spin_orbit.spin_angle_states(ell, ell + 0.5)
    np.testing.assert_allclose(
        states.conj().T @ states, np.eye(2 * ell + 2), atol=1e-12
    )
    jz = np.kron(np.eye(2), lz) + np.kron(PAULI[2] / 2, np.eye(width))
    np.testing.assert_allclose(
        jz @ states, states * np.arange(-ell - 0.5, ell + 1), atol=1e-8
    )


def test_what_j_is_refused():
    with pytest.raises(ValueError, match="not l"):
        spin_orbit.spin_angle(1, 2.5)


def test_strengths_of_a_species(tmp_path):
    """D on spinors: of a scalar-relativistic species D alike on both spins;
    of a fully relativistic one D F^{l j} between the projectors of one l and
    j, Hermitian, and none between those of different j."""
    pp = read_upf(upf_files.write(tmp_path / "X.upf", "NC"))
    d = spin_orbit.strengths(pp)
    angular = [p.angular for p in pp.projectors]
    width = sum(2 * ell + 1 for ell in angular)
    scalar = np.zeros((width, width))
    first = np.cumsum([0] + [2 * ell + 1 for ell in angular])
    for a, la in enumerate(angular):
        for b, lb in enumerate(angular):
            if la == lb:
                for m in range(2 * la + 1):
                    scalar[first[a] + m, first[b] + m] = pp.dij[a, b]
    np.testing.assert_allclose(d, np.kron(np.eye(2), scalar), atol=1e-15)
    js = [0.5, 0.5, 1.5, 2.5]  # the angular momenta of the synthetic file, 0 0 1 2
    relativistic = type(pp)(**{**pp.__dict__, "projectors": tuple(
        Projector(p.angular, p.r_beta, p.cutoff_index, j) for p, j in zip(pp.projectors, js))})  # fmt: skip
    d = spin_orbit.strengths(relativistic)
    np.testing.assert_allclose(d, d.conj().T, atol=1e-15)
    for a, (la, ja) in enumerate(zip(angular, js)):
        size = 2 * la + 1
        block = d[np.ix_(np.r_[first[a] : first[a] + size, width + first[a] : width + first[a] + size],
                         np.r_[first[a] : first[a] + size, width + first[a] : width + first[a] + size])]  # fmt: skip
        np.testing.assert_allclose(
            block, pp.dij[a, a] * spin_orbit.spin_angle(la, ja), atol=1e-14
        )
    # two projectors of l = 1, j = 1/2 and 3/2: nothing between them, whatever
    # D_nn' couples them (Quantum ESPRESSO's fcoef, of one l and one j)
    p = pp.projectors[2]
    pair = type(pp)(**{**pp.__dict__, "dij": np.array([[0.7, 0.3], [0.3, -0.4]]),
                       "projectors": (Projector(1, p.r_beta, p.cutoff_index, 0.5),
                                      Projector(1, p.r_beta, p.cutoff_index, 1.5))})  # fmt: skip
    d = spin_orbit.strengths(pair)
    one, other = np.r_[0:3, 6:9], np.r_[3:6, 9:12]  # each projector's rows, up and down
    np.testing.assert_array_equal(d[np.ix_(one, other)], 0)
    np.testing.assert_allclose(
        d[np.ix_(one, one)], 0.7 * spin_orbit.spin_angle(1, 0.5), atol=1e-15
    )
    np.testing.assert_allclose(
        d[np.ix_(other, other)], -0.4 * spin_orbit.spin_angle(1, 1.5), atol=1e-15
    )
