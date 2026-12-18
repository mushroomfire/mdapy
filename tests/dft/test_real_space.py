# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The projectors of norm-conserving pseudopotentials applied in real space,
scf.run(real_space=True), on the GPU, against reciprocal space: H psi of
random bands at k-points of an oblique cell, Hermitian; the ground states of
silicon, of copper with smearing and of tungsten with collinear spins, their
energy, forces, stress, eigenvalues and moments; the forces against central
differences of the energy of real space; the atoms shifted together within a
step of the grid; what it refuses."""

import math

import numpy as np
import pytest

from mdapy.calculators._dft import radial, realspace, scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu, upf_files

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
TIGHT = dict(
    functional="pbe_pw",
    symmetry=False,
    energy_tolerance=1e-11,
    density_tolerance=1e-13,
    max_iterations=200,
)


@pytest.mark.parametrize("name, cutoff", [("Si_std.upf", 15.0), ("W_std.upf", 30.0)])
def test_the_operator_of_reciprocal_space(name, cutoff):
    pp = read_upf(espresso.pseudo(name))
    cell = 7.6 * np.array([[1.0, 0.0, 0.0], [0.31, 0.95, 0.0], [0.22, 0.18, 1.05]])
    positions = np.array([[0.113, 0.071, 0.052], [0.587, 0.463, 0.538]])
    kinds = np.zeros(2, dtype=np.int32)
    grid = list(_dft.fft_grid(cell, 4 * cutoff))
    volume = abs(np.linalg.det(cell))
    table = radial.projector_table(pp, math.sqrt(2 * cutoff) + 1.0, volume)
    angular = [p.angular for p in pp.projectors]
    dij = np.ascontiguousarray(pp.dij, dtype=float)
    q_pass = 1.02 * math.sqrt(2 * cutoff)
    q_stop = realspace.alias_reach(cell, grid) - q_pass
    coefficients, radius, _, _ = realspace.filtered(pp, q_pass, q_stop)
    rs = (q_pass, [(coefficients, realspace.DELTA, radius)])

    def make(d, real=None):
        return _dft.Hamiltonian(cell, grid, cutoff, [table], [angular], [d], radial.DQ,
                                positions, kinds, real_space=real)  # fmt: skip

    full, local, real = make(dij), make(np.zeros_like(dij)), make(dij, rs)
    rng = np.random.default_rng(1)
    v = rng.normal(size=tuple(grid))
    for k in ([0.31, -0.17, 0.43], [0.0, 0.0, 0.0], [0.5, 0.25, -0.125]):
        for h in (full, local, real):
            h.set_k(k)
            h.set_potential(v)
        for count in (1, 7):
            psi = rng.normal(size=(count, full.rows)) + 1j * rng.normal(
                size=(count, full.rows)
            )
            psi /= np.linalg.norm(psi, axis=1)[:, None]
            a, b = full.apply(psi), real.apply(psi)
            nonlocal_ = a - local.apply(psi)
            assert np.linalg.norm(b - a) / np.linalg.norm(nonlocal_) < 3e-7
            e0 = np.einsum("bi,bi->b", psi.conj(), a).real
            e1 = np.einsum("bi,bi->b", psi.conj(), b).real
            assert np.abs(e1 - e0).max() < 2e-8
            m = psi.conj() @ b.T
            assert np.abs(m - m.conj().T).max() < 1e-14 * np.abs(m).max()


def crystal(basis, a, seed=3):
    rng = np.random.default_rng(seed)
    basis = np.asarray(basis, dtype=float)
    return a * np.eye(3), basis + 0.01 * rng.normal(size=basis.shape)


DIAMOND = [[0, 0, 0], [0.25, 0.25, 0.25], [0.5, 0.5, 0], [0.75, 0.75, 0.25],
           [0.5, 0, 0.5], [0.75, 0.25, 0.75], [0, 0.5, 0.5], [0.25, 0.75, 0.75]]  # fmt: skip
FCC = [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]
BCC = [[0, 0, 0], [0.5, 0.5, 0.5]]
CASES = {
    "silicon": ("Si_std.upf", DIAMOND, 5.431, 15.0, (2, 2, 2), {}),
    "copper": ("Cu_std.upf", FCC, 3.61, 45.0, (3, 3, 3), dict(smearing="gaussian", sigma=0.01)),
    "tungsten": ("W_std.upf", BCC, 3.17, 30.0, (4, 4, 4),
                 dict(smearing="gaussian", sigma=0.01, magmoms=[0.5, -0.3])),
}  # fmt: skip


@pytest.mark.parametrize("name", CASES)
def test_ground_states_as_in_reciprocal_space(name):
    file, basis, a, cutoff, kgrid, extra = CASES[name]
    pp = read_upf(espresso.pseudo(file))
    cell, positions = crystal(basis, a / BOHR)
    out = [
        scf.run(
            cell,
            positions,
            [0] * len(positions),
            [pp],
            cutoff,
            kgrid=kgrid,
            stress=True,
            real_space=rs,
            **TIGHT,
            **extra,
        )  # fmt: skip
        for rs in (False, True)
    ]
    a0, a1 = out
    assert a0["converged"] and a1["converged"]
    assert abs(a1["energy"] - a0["energy"]) < 2e-7
    np.testing.assert_allclose(a1["forces"], a0["forces"], rtol=0, atol=5e-8)
    volume = abs(np.linalg.det(cell))
    np.testing.assert_allclose(
        a1["strain_derivative"] / volume,
        a0["strain_derivative"] / volume,
        rtol=0,
        atol=5e-9,
    )
    for x, y in zip(a1["eigenvalues"], a0["eigenvalues"]):
        np.testing.assert_allclose(x, y, rtol=0, atol=5e-8)
    if "magmoms" in extra:
        np.testing.assert_allclose(
            a1["magnetization"], a0["magnetization"], rtol=0, atol=1e-7
        )


def test_forces_against_differences_and_a_shift_within_the_grid():
    """The forces of real space (computed in reciprocal space) against central
    differences of its energy, as those of reciprocal space; the atoms all
    moved by part of a step of the grid change its energy as little as
    reciprocal space's (the egg-box effect of the grid of the density)."""
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    a = 5.431 / BOHR
    cell, positions = crystal(DIAMOND, a)
    options = dict(kgrid=(2, 2, 2), **TIGHT)
    run = lambda x, rs: scf.run(cell, x, [0] * 8, [pp], 15.0, real_space=rs, **options)  # noqa: E731
    h = 0.005  # bohr
    for rs in (False, True):
        base = run(positions, rs)
        moved = positions.copy()
        moved[3, 1] += h / a
        plus = run(moved, rs)["energy"]
        moved[3, 1] -= 2 * h / a
        minus = run(moved, rs)["energy"]
        assert -(plus - minus) / (2 * h) == pytest.approx(
            base["forces"][3, 1], abs=2e-6
        )
    grid = _dft.fft_grid(cell, 60.0)
    step = np.array([1.0, 0.7, 0.3]) / np.asarray(grid)
    shifts = {}
    for rs in (False, True):
        energies = np.array(
            [run(positions + f * step, rs)["energy"] for f in (0.0, 0.25, 0.5)]
        )
        shifts[rs] = energies[1:] - energies[0]
    assert np.abs(shifts[True]).max() < 2e-7
    np.testing.assert_allclose(shifts[True], shifts[False], rtol=0, atol=1e-8)


def test_what_it_refuses(tmp_path):
    cell, positions = crystal(FCC, 3.61 / BOHR)
    nc = read_upf(espresso.pseudo("Cu_std.upf"))
    us = read_upf(upf_files.write(tmp_path / "X.upf", "US"))
    options = dict(
        kgrid=(2, 2, 2),
        smearing="gaussian",
        sigma=0.01,
        max_iterations=2,
        real_space=True,
    )
    for pseudos, extra, match in (
        ([us], {}, "ultrasoft or PAW"),
        ([nc], dict(magmoms=[[0.0, 0.0, 0.5]] * 4), "noncollinear spin"),
        ([nc], dict(gamma=True, kgrid=(1, 1, 1)), "gamma"),
        ([nc], dict(hubbard={0: ("3D", 0.1)}), "hubbard"),
        ([nc], dict(density_cutoff=60.0), "too coarse"),
    ):
        with pytest.raises(ValueError, match=match):
            scf.run(cell, positions, [0] * 4, pseudos, 30.0, **{**options, **extra})
