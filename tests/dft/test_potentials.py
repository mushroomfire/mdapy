# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The potentials of a density on the GPU: the Hartree energy and potential
against NumPy on the sphere of the density cutoff; the exchange-correlation
energy against libxc with the gradients of NumPy; and each potential the
derivative of its energy, by central differences of the energy along a change
of the density, for LDA and PBE, with and without spin and core charge."""

import math

import numpy as np
import pytest

from dft import gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
CUTOFF = 12.0  # hartree, of the density


def cell():
    rng = np.random.default_rng(3)
    return np.diag([8.0, 9.0, 10.0]) + rng.uniform(-1.0, 1.0, (3, 3))


def waves(grid, seed, amplitude, modes=8, reach=2):
    """A sum of a few cosines of low Fourier components, Miller indices up
    to reach, well inside the sphere, of mean zero."""
    rng = np.random.default_rng(seed)
    j = np.stack(np.meshgrid(*(np.arange(n) / n for n in grid), indexing="ij"), axis=-1)
    values = np.zeros(tuple(grid))
    for _ in range(modes):
        m = rng.integers(-reach, reach + 1, 3)
        if not m.any():
            m[0] = 1
        values += (
            amplitude
            / modes
            * np.cos(2 * math.pi * (j @ m) + rng.uniform(0, 2 * math.pi))
        )
    return values


def smooth(a, grid, seed, mean=0.05, amplitude=0.3):
    """A positive density: mean (1 + waves of the relative amplitude)."""
    return mean * (1.0 + waves(grid, seed, amplitude))


def sphere_part(values, a, grid, cutoff):
    """The Fourier components on the sphere, and the values of those alone."""
    miller, _, box, _ = _dft.sphere(a, [0, 0, 0], cutoff, grid)
    c = np.fft.fftn(values).ravel()[box] / values.size
    return miller, c


def test_hartree_against_numpy():
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)
    rho = smooth(a, grid, 0)[None]
    hxc, (hartree, xc, _) = _dft.potentials(a, CUTOFF, "lda_pw", rho)
    miller, c = sphere_part(rho[0], a, grid, CUTOFF)
    g = miller @ (2 * math.pi * np.linalg.inv(a).T)
    g2 = (g * g).sum(axis=1)
    volume = abs(np.linalg.det(a))
    expected = 0.5 * volume * (4 * math.pi * np.abs(c[1:]) ** 2 / g2[1:]).sum()
    assert hartree == pytest.approx(expected, rel=1e-12)


def energy(a, functional, rho, core=None):
    return _dft.potentials(a, CUTOFF, functional, rho, core)[1]


@pytest.mark.parametrize("functional", ["lda_pw", "pbe"])
@pytest.mark.parametrize("spins", [1, 2])
@pytest.mark.parametrize("with_core", [False, True])
def test_the_potential_is_the_derivative_of_the_energy(functional, spins, with_core):
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)
    rho = np.stack([smooth(a, grid, 1 + s, mean=0.05 / spins) for s in range(spins)])
    core = smooth(a, grid, 9, mean=0.02) if with_core else None
    hxc, _ = _dft.potentials(a, CUTOFF, functional, rho, core)
    volume = abs(np.linalg.det(a))
    dv = volume / np.prod(grid)
    for s in range(spins):
        delta = np.zeros_like(rho)
        delta[s] = waves(grid, 20 + s, 0.05 * rho[s].mean())
        eps = 1e-3
        plus = energy(a, functional, rho + eps * delta, core)
        minus = energy(a, functional, rho - eps * delta, core)
        numeric = (plus[0] + plus[1] - minus[0] - minus[1]) / (2 * eps)
        analytic = dv * (hxc[s] * delta[s]).sum()
        assert abs(analytic) > 1e-6  # a change the energy feels
        # the energies are sums on the GPU in no fixed order, each to about
        # 1e-15 hartree: 1e-12 in their difference over 2 eps
        assert numeric == pytest.approx(analytic, rel=1e-6, abs=5e-12)


def test_xc_against_libxc():
    pylibxc = pytest.importorskip("pylibxc")
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)
    rho = np.stack([smooth(a, grid, 4, mean=0.03), smooth(a, grid, 5, mean=0.02)])
    _, (_, xc, _) = _dft.potentials(a, CUTOFF, "pbe", rho)
    miller, _ = sphere_part(rho[0], a, grid, CUTOFF)
    _, _, box, _ = _dft.sphere(a, [0, 0, 0], CUTOFF, grid)
    g = miller @ (2 * math.pi * np.linalg.inv(a).T)
    grads = []
    for s in range(2):
        c = np.fft.fftn(rho[s]).ravel()[box] / rho[s].size
        parts = []
        for j in range(3):
            full = np.zeros(np.prod(grid), dtype=complex)
            full[box] = 1j * g[:, j] * c
            parts.append(np.fft.ifftn(full.reshape(grid)).real * np.prod(grid))
        grads.append(np.stack(parts))
    sigma = np.stack([(grads[0] * grads[0]).sum(0), (grads[0] * grads[1]).sum(0),
                      (grads[1] * grads[1]).sum(0)], axis=-1).reshape(-1, 3)  # fmt: skip
    r = np.stack([rho[0], rho[1]], axis=-1).reshape(-1, 2)
    total = np.zeros(len(r))
    for part in ("gga_x_pbe", "gga_c_pbe"):
        out = pylibxc.LibXCFunctional(part, "polarized").compute(
            {"rho": r.ravel(), "sigma": sigma.ravel()}
        )
        total += out["zk"].ravel() * r.sum(axis=1)
    volume = abs(np.linalg.det(a))
    assert xc == pytest.approx(volume / np.prod(grid) * total.sum(), rel=1e-11)


@pytest.mark.parametrize("functional", ["lda_pw", "pbe"])
@pytest.mark.parametrize("spins", [1, 2])
@pytest.mark.parametrize("with_core", [False, True])
def test_the_response_of_the_potential(functional, spins, with_core):
    """Potentials::respond, the change of V_H + V_xc by a change of the
    densities: central differences of the potential of smooth densities, and
    the symmetry of its kernel, int dn1 K dn2 = int dn2 K dn1."""
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)
    rho = np.stack([smooth(a, grid, 1 + s, mean=0.05 / spins) for s in range(spins)])
    core = smooth(a, grid, 9, mean=0.02) if with_core else None
    first = np.stack([waves(grid, 30 + s, 0.05 * rho[s].mean()) for s in range(spins)])
    second = np.stack([waves(grid, 40 + s, 0.05 * rho[s].mean()) for s in range(spins)])
    change = _dft.potential_response(a, CUTOFF, functional, rho, first, core)
    eps = 1e-4
    plus = _dft.potentials(a, CUTOFF, functional, rho + eps * first, core)[0]
    minus = _dft.potentials(a, CUTOFF, functional, rho - eps * first, core)[0]
    differences = (plus - minus) / (2 * eps)
    np.testing.assert_allclose(
        change, differences, atol=1e-7 * np.abs(differences).max()
    )
    other = _dft.potential_response(a, CUTOFF, functional, rho, second, core)
    assert (first * other).sum() == pytest.approx((second * change).sum(), rel=1e-8)


@pytest.mark.parametrize("functional", ["lda_pw", "pbe"])
@pytest.mark.parametrize("with_core", [False, True])
def test_the_response_at_a_wave_vector(functional, with_core):
    """Potentials::respond_q, the change of V_H + V_xc by exp(iq.r) times a
    periodic complex change: at q = 0 that of respond on its real and on its
    imaginary part; at half a reciprocal vector the real change it is in the
    cell doubled, by respond there; its kernel Hermitian, int conj(dn1) K
    dn2 = conj(int conj(dn2) K dn1); the part of exchange and correlation of
    the change with the core's. The densities and their changes are waves
    of the first Miller indices, weak: the divergence of the flux of GGA
    keeps the components G of the sphere, as Quantum ESPRESSO's, where the
    doubled cell keeps those of q + G, and the two part by the components
    of the flux at the edge of the sphere, here products of three waves."""
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)

    def low(seed, amplitude):
        return waves(grid, seed, amplitude, modes=6, reach=1)

    rho = 0.05 * (1.0 + low(1, 0.03))
    core = 0.02 * (1.0 + low(9, 0.03)) if with_core else None
    first = low(30, 0.05 * rho.mean()) + 1j * low(31, 0.05 * rho.mean())
    second = low(40, 0.05 * rho.mean()) + 1j * low(41, 0.05 * rho.mean())
    moved = None
    if with_core:
        moved = low(50, 0.01 * rho.mean()) + 1j * low(51, 0.01 * rho.mean())
    zero = [0.0, 0.0, 0.0]
    change, _ = _dft.potential_response_q(a, CUTOFF, functional, rho, zero, first, core)
    for part, values in ((change.real, first.real), (change.imag, first.imag)):
        expected = _dft.potential_response(
            a, CUTOFF, functional, rho[None], np.ascontiguousarray(values)[None], core
        )[0]
        np.testing.assert_allclose(part, expected, atol=1e-9 * np.abs(expected).max())
    # q = b1 / 2: periodic in the cell doubled along the first vector
    q = [0.5, 0.0, 0.0]
    change, xc = _dft.potential_response_q(
        a, CUTOFF, functional, rho, q, first, core, moved
    )
    doubled = a * np.array([[2.0], [1.0], [1.0]])
    big = (2 * grid[0], grid[1], grid[2])
    turn = np.exp(1j * np.pi * np.arange(big[0]) / grid[0])[:, None, None]

    def twice(values):
        return np.concatenate([values, values])

    real = (turn * twice(first)).real
    if (
        with_core
    ):  # the change of the core as one of the density, without its Hartree term
        real_core = (turn * twice(moved)).real
        both = _dft.potential_response(
            doubled, CUTOFF, functional, twice(rho)[None],
            np.ascontiguousarray(real + real_core)[None], twice(core),
        )[0]  # fmt: skip
        miller, c = sphere_part(real_core, doubled, big, CUTOFF)
        g2 = ((miller @ (2 * math.pi * np.linalg.inv(doubled).T)) ** 2).sum(axis=1)
        _, _, box, _ = _dft.sphere(doubled, [0, 0, 0], CUTOFF, big)
        full = np.zeros(np.prod(big), dtype=complex)
        full[box] = np.where(
            g2 > 1e-12, 4 * math.pi * c / np.where(g2 > 1e-12, g2, 1.0), 0.0
        )
        expected = both - np.fft.ifftn(full.reshape(big)).real * np.prod(big)
    else:
        expected = _dft.potential_response(
            doubled, CUTOFF, functional, twice(rho)[None],
            np.ascontiguousarray(real)[None], None,
        )[0]  # fmt: skip
    np.testing.assert_allclose(
        (turn * twice(change)).real, expected, atol=5e-7 * np.abs(expected).max()
    )
    # the kernel is Hermitian; with the change of the core, that of exchange
    # and correlation alone on the changes with theirs
    q = [0.3, -0.2, 0.45]
    one, xc_one = _dft.potential_response_q(
        a, CUTOFF, functional, rho, q, first, core, moved
    )
    two, xc_two = _dft.potential_response_q(
        a, CUTOFF, functional, rho, q, second, core, moved
    )
    if with_core:
        left = np.vdot(first + moved, xc_two)
        right = np.vdot(second + moved, xc_one)
    else:
        left, right = np.vdot(first, two), np.vdot(second, one)
    assert left == pytest.approx(np.conj(right), rel=1e-8)
    assert abs(left.imag) > 1e-3 * abs(left)


@pytest.mark.parametrize("functional", ["lda_pw", "pbe"])
@pytest.mark.parametrize("with_core", [False, True])
def test_the_response_at_a_wave_vector_with_spin(functional, with_core):
    """Potentials::respond_q of two spins: of two equal spins the response
    without spin, on both; of a polarized density at q = 0 that of respond on
    the real and on the imaginary part; at half a reciprocal vector the real
    change it is in the cell doubled; its kernel Hermitian over both spins,
    with the change of the core that of exchange and correlation alone on
    the changes with half of it each. Weak waves of the first Miller
    indices, as without spin."""
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)

    def low(seed, amplitude):
        return waves(grid, seed, amplitude, modes=6, reach=1)

    def complex_low(seed, amplitude):
        return low(seed, amplitude) + 1j * low(seed + 1, amplitude)

    core = 0.02 * (1.0 + low(9, 0.03)) if with_core else None
    moved = complex_low(50, 5e-6) if with_core else None
    q = [0.3, -0.2, 0.45]
    # two equal spins
    rho = 0.05 * (1.0 + low(1, 0.03))
    first = complex_low(30, 0.05 * rho.mean())
    one, xc_one = _dft.potential_response_q(
        a, CUTOFF, functional, rho, q, first, core, moved
    )
    halves = np.stack([0.5 * rho, 0.5 * rho])
    two, xc_two = _dft.potential_response_q_spins(
        a, CUTOFF, functional, halves, q, np.stack([0.5 * first, 0.5 * first]), core, moved
    )  # fmt: skip
    for s in range(2):
        np.testing.assert_allclose(two[s], one, atol=1e-7 * np.abs(one).max())
        np.testing.assert_allclose(xc_two[s], xc_one, atol=1e-7 * np.abs(xc_one).max())
    # a polarized density
    rho = np.stack([0.03 * (1.0 + low(1, 0.03)), 0.02 * (1.0 + low(2, 0.03))])
    first = np.stack([complex_low(30, 1e-3), complex_low(32, 1e-3)])
    second = np.stack([complex_low(40, 1e-3), complex_low(42, 1e-3)])
    zero = [0.0, 0.0, 0.0]
    change, _ = _dft.potential_response_q_spins(
        a, CUTOFF, functional, rho, zero, first, core
    )
    for part, values in ((change.real, first.real), (change.imag, first.imag)):
        expected = _dft.potential_response(
            a, CUTOFF, functional, rho, np.ascontiguousarray(values), core
        )
        np.testing.assert_allclose(part, expected, atol=1e-7 * np.abs(expected).max())
    # q = b1 / 2: periodic in the cell doubled along the first vector
    half = [0.5, 0.0, 0.0]
    change, _ = _dft.potential_response_q_spins(
        a, CUTOFF, functional, rho, half, first, core
    )
    doubled = a * np.array([[2.0], [1.0], [1.0]])
    big = (2 * grid[0], grid[1], grid[2])
    turn = np.exp(1j * np.pi * np.arange(big[0]) / grid[0])[:, None, None]

    def twice(values):
        return np.concatenate([values, values], axis=-3)

    expected = _dft.potential_response(
        doubled, CUTOFF, functional, twice(rho),
        np.ascontiguousarray((turn * twice(first)).real),
        None if core is None else twice(core),
    )  # fmt: skip
    np.testing.assert_allclose(
        (turn * twice(change)).real, expected, atol=2e-6 * np.abs(expected).max()
    )
    # the kernel is Hermitian
    one, xc_one = _dft.potential_response_q_spins(
        a, CUTOFF, functional, rho, q, first, core, moved
    )
    two, xc_two = _dft.potential_response_q_spins(
        a, CUTOFF, functional, rho, q, second, core, moved
    )
    if with_core:
        left = np.vdot(first + 0.5 * moved, xc_two)
        right = np.vdot(second + 0.5 * moved, xc_one)
    else:
        left, right = np.vdot(first, two), np.vdot(second, one)
    assert left == pytest.approx(np.conj(right), rel=1e-7)
    assert abs(left.imag) > 1e-3 * abs(left)


@pytest.mark.parametrize(
    "functional, spins", [("pbe", 2), ("pbesol", 1), ("pbesol", 2)]
)
def test_the_response_where_the_density_is_flat(functional, spins):
    """Potentials::respond and respond_q where the gradient of the density
    vanishes, as at the points of high symmetry of a crystal: the potential
    does not feel the gradient corrections there, and its change does.
    (Without spin those of the exchange and of the correlation of PBE cancel
    there, those of PBEsol do not.) Densities even in every coordinate, flat
    at the origin and at the halves of the cell; the change of the potential
    against the differences of the potential itself at two steps,
    extrapolated, and at one so small that it leaves the gradients there far
    below the thresholds of Quantum ESPRESSO."""
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)
    j = np.stack(np.meshgrid(*(np.arange(n) / n for n in grid), indexing="ij"), axis=-1)

    def even(seed):
        rng = np.random.default_rng(seed)
        values = np.zeros(tuple(grid))
        for m in rng.integers(-1, 2, (6, 3)):
            values += rng.uniform(0.01, 0.05) * np.cos(2 * math.pi * (j @ m))
        return values

    rho = np.stack([0.03 * (1.0 + even(1)), 0.012 * (1.0 + even(2))][:spins])
    change = np.stack([waves(grid, 30 + 2 * s, 1e-3, modes=6, reach=1) for s in range(spins)])  # fmt: skip
    zero = [0.0, 0.0, 0.0]
    if spins == 2:
        found = _dft.potential_response_q_spins(
            a, CUTOFF, functional, rho, zero, change.astype(complex)
        )[0]
    else:
        found = _dft.potential_response_q(
            a, CUTOFF, functional, rho[0], zero, change[0].astype(complex)
        )[0][None]

    def difference(step):
        plus = _dft.potentials(a, CUTOFF, functional, rho + step * change)[0]
        minus = _dft.potentials(a, CUTOFF, functional, rho - step * change)[0]
        return (plus - minus) / (2 * step)

    near, far = difference(0.2), difference(0.4)
    expected = near + (near - far) / 3
    scale = np.abs(expected).max()
    assert np.abs(found.imag).max() < 1e-12
    np.testing.assert_allclose(found.real, expected, atol=1e-5 * scale)
    along = _dft.potential_response(a, CUTOFF, functional, rho, change)
    np.testing.assert_allclose(along, expected, atol=1e-5 * scale)
    np.testing.assert_allclose(difference(1e-3), found.real, atol=1e-7 * scale)


def _restricted(a, values):
    """values cut at the sphere of the density, as a density of plane waves."""
    box = _dft.sphere(a, [0, 0, 0], CUTOFF, _dft.fft_grid(a, CUTOFF))[2]
    c = np.zeros(values.size, dtype=complex)
    c[box] = np.fft.fftn(values).ravel()[box]
    return np.fft.ifftn(c.reshape(values.shape)).real


@pytest.mark.parametrize("functional", ["lda_pw", "pbe", "hse"])
@pytest.mark.parametrize("spins", [1, 2])
def test_the_potentials_in_a_vacuum(functional, spins):
    """Electrons at the middle of a box, their density cut at its cutoff and
    so ringing about zero far from them: that of two equal spins has the
    energy without spin, the potential is the derivative of the energy there
    too, and the response, the derivative of the potential, is finite and
    symmetric."""
    a = np.diag([9.0, 10.0, 11.0])
    grid = _dft.fft_grid(a, CUTOFF)
    x = np.stack(np.meshgrid(*(np.arange(n) / n - 0.5 for n in grid), indexing="ij"), -1) @ a  # fmt: skip
    r2 = (x**2).sum(-1)
    blob = np.exp(-1.2 * r2)
    rho = np.stack([0.9 * blob, 0.4 * np.exp(-1.5 * r2)][:spins])
    rho = np.stack([_restricted(a, r) for r in rho])
    assert (rho < 0).any() and np.abs(rho[..., 0, 0, 0]).max() < 1e-3
    volume = np.linalg.det(a) / blob.size

    def energy(n):
        return sum(_dft.potentials(a, CUTOFF, functional, n)[1][:2])

    hxc = _dft.potentials(a, CUTOFF, functional, rho)[0]
    if spins == 1:
        half = _dft.potentials(a, CUTOFF, functional, np.concatenate([rho, rho]) / 2)
        assert sum(half[1][:2]) == pytest.approx(energy(rho), abs=1e-13)
        np.testing.assert_allclose(half[0][1], hxc[0], atol=1e-11)
    changes = [
        np.stack([_restricted(a, 0.1 * blob * (1 + x[..., k]))] * spins)
        for k in range(2)
    ]
    if spins == 2:
        changes[0][1] *= -0.3
    step = 1e-4
    found = (energy(rho + step * changes[0]) - energy(rho - step * changes[0])) / (2 * step)  # fmt: skip
    assert found == pytest.approx((hxc * changes[0]).sum() * volume, rel=1e-6)
    first, second = (_dft.potential_response(a, CUTOFF, functional, rho, c) for c in changes)  # fmt: skip
    assert np.isfinite(first).all()
    assert (first * changes[1]).sum() == pytest.approx(
        (second * changes[0]).sum(), rel=1e-9
    )
