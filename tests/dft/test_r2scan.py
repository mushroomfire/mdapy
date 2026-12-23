# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The self-consistent field of r2SCAN: against Quantum ESPRESSO's pw.x built
with libxc 7 (MDAPY_PW_LIBXC names it; checked with libxc 7.1.2, while a pw.x of
libxc 6.2.2 puts the stress 3e-6 Ha/bohr^3 off), silicon without spin and iron
with spin in sheared cells, the energy, forces, stress, eigenvalues and
magnetization; the strain derivative and the forces against central differences
of the energy at a fixed basis (the forces before their mean is taken out: the
grid makes r2SCAN feel where the atoms are against it, more than PBE); the real
bands of Gamma and the symmetry of a crystal against the plain path; DFT+U on
iron against pw.x and central differences, U = 0 the plain run; adaptive damping
and mixed precision against the plain run; and what it refuses."""

import warnings

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu, upf_files

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
EV = 1 / 27.211386245988  # hartree
SHEAR = np.array([[1.01, 0.02, 0.0], [0.02, 0.98, 0.01], [0.0, 0.01, 1.0]])
TIGHT = dict(density_tolerance=1e-15, energy_tolerance=1e-13, functional="r2scan")


def fcc(a):
    h = a / 2 / BOHR
    return np.array([[0, h, h], [h, 0, h], [h, h, 0]])


@pytest.mark.parametrize("core_tau", [False, True])
@pytest.mark.parametrize("case", ["Si", "Fe with spin"])
def test_against_pw(case, core_tau, tmp_path):
    """With core_tau, files that hold a kinetic energy density of the core. That
    of iron is a twentieth of the uniform gas's: of the whole, which the grid
    does not resolve, the waves at the edge of the core are below zero, where
    the two treat the floor of tau apart (3e-5 hartree; without spin pw.x leaves
    the exchange-correlation energy of such points out, 0.2 hartree)."""
    if case == "Si":
        cell, positions, element = (
            fcc(5.431) @ SHEAR,
            [[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]],
            "Si",
        )
        cutoff, smearing, magmoms = 15.0, "fixed", None
    else:
        h = 2.87 / 2 / BOHR
        cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]]) @ SHEAR
        positions, element, cutoff, smearing, magmoms = (
            [[0.0, 0.0, 0.0]],
            "Fe",
            20.0,
            "gaussian",
            [2.5],
        )
    files = {element: espresso.pseudo(f"{element}_std.upf")}
    if core_tau:
        name = f"{element}_tau.upf"
        files = {element: upf_files.with_core_tau(files[element], tmp_path / name, 1.0 if element == "Si" else 0.05)}  # fmt: skip
    kpoints, weights = _dft.monkhorst_pack([3] * 3, [0.0, 0.0, 0.0], True)
    qe = espresso.run(cell, positions, [element] * len(positions), files, cutoff, kpoints, weights, smearing,
                      0.01, conv_thr=1e-14, magmoms=magmoms, beta=0.3, extra="input_dft = 'r2scan'",
                      libxc=True)  # fmt: skip
    r = scf.run(cell, np.array(positions), [0] * len(positions), [read_upf(files[element])], cutoff,
                kgrid=(3, 3, 3), smearing=smearing, sigma=0.01, grid=qe["grid"], magmoms=magmoms,
                symmetry=False, **TIGHT)  # fmt: skip
    assert r["converged"]
    assert r["energy"] == pytest.approx(qe["energy"], abs=1e-7)
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=5e-8)
    stress = -r["strain_derivative"] / abs(np.linalg.det(cell))
    np.testing.assert_allclose(
        stress, qe["stress"], atol=2e-8, err_msg="is the libxc of pw.x older than 7?"
    )
    # the occupied bands, which pw.x converges tightly (the empty ones of
    # smearing more loosely)
    mine, theirs = np.asarray(r["eigenvalues"]), np.asarray(qe["eigenvalues"])
    width = min(mine.shape[-1], theirs.shape[-1])
    occupied = np.asarray(r["occupations"])[..., :width] > 1e-3
    np.testing.assert_allclose(
        mine[..., :width][occupied], theirs[..., :width][occupied], atol=1e-7
    )
    if magmoms is not None:
        assert r["magnetization"] == pytest.approx(qe["magnetization"], abs=1e-7)


@pytest.mark.parametrize("core_tau", [False, True])
def test_against_differences(core_tau, tmp_path):
    cell = fcc(5.431) @ SHEAR
    positions = np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])
    path = espresso.pseudo("Si_std.upf")
    if core_tau:
        path = upf_files.with_core_tau(path, tmp_path / "Si_tau.upf")
    pp = read_upf(path)
    options = dict(kgrid=(2, 2, 2), symmetry=False, **TIGHT)
    r = scf.run(cell, positions, [0, 0], [pp], 15.0, **options)

    def energy(strain=None, move=None):
        x = positions.copy()
        if move is not None:
            x[0] += np.linalg.solve(cell.T, move)
        strained = cell if strain is None else cell @ (np.eye(3) + strain)
        return scf.run(strained, x, [0, 0], [pp], 15.0, grid=r["grid"], basis_cell=cell, stress=False,
                       **options)["energy"]  # fmt: skip

    step = 1e-4
    fd = np.zeros((3, 3))
    for a, b in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]:
        e = np.zeros((3, 3))
        e[a, b] += 0.5 * step
        e[b, a] += 0.5 * step
        fd[a, b] = fd[b, a] = (energy(strain=e) - energy(strain=-e)) / (2 * step)
    np.testing.assert_allclose(r["strain_derivative"], fd, atol=2e-8)
    # the force on the first atom along x, before the mean of the forces (the
    # net force of the grid) is taken out; to the convergence of the fields of
    # three runs, whose bands start from different random parts
    d = 1e-3
    along = np.array([d, 0.0, 0.0])
    slope = -(energy(move=along) - energy(move=-along)) / (2 * d)
    assert r["forces"][0][0] + r["net_force"][0] == pytest.approx(slope, abs=3e-9)


def test_real_bands_and_symmetry():
    """Silicon in its perfect cell: at Gamma the real bands equal the complex
    ones, stress too; on a mesh, the symmetry of the crystal (its k-points
    and the kinetic energy density made symmetric) equals the plain path."""
    cell = fcc(5.431)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    real = scf.run(
        cell,
        positions,
        [0, 0],
        [pp],
        12.0,
        kgrid=(1, 1, 1),
        gamma=True,
        symmetry=False,
        **TIGHT,
    )
    complex_ = scf.run(cell, positions, [0, 0], [pp], 12.0, kgrid=(1, 1, 1), gamma=False, symmetry=False,
                       **TIGHT)  # fmt: skip
    assert real["energy"] == pytest.approx(complex_["energy"], abs=1e-10)
    # to the convergence of the field, as the bands start from different random parts
    np.testing.assert_allclose(
        real["strain_derivative"], complex_["strain_derivative"], atol=1e-8
    )
    plain = scf.run(
        cell, positions, [0, 0], [pp], 12.0, kgrid=(3, 3, 3), symmetry=False, **TIGHT
    )
    reduced = scf.run(
        cell, positions, [0, 0], [pp], 12.0, kgrid=(3, 3, 3), symmetry=True, **TIGHT
    )
    assert len(reduced["eigenvalues"]) < len(plain["eigenvalues"])  # fewer k-points
    assert reduced["energy"] == pytest.approx(plain["energy"], abs=1e-10)
    np.testing.assert_allclose(
        reduced["strain_derivative"], plain["strain_derivative"], atol=1e-8
    )


@pytest.mark.parametrize("polarized", [True, False])
def test_negative_densities(polarized):
    """The energy is that of |n| of each spin, or of their sum, and that of tau
    = 0 below zero: the potentials are its derivatives, against differences."""
    rng = np.random.default_rng(6)
    rho = 10 ** rng.uniform(-4, 0, (400, 2))
    if not polarized:
        rho[:, 1] = rho[:, 0]
    slope = rho ** (4 / 3) * rng.uniform(0.2, 2.0, (400, 1))
    sigma = np.stack([slope[:, 0] ** 2, slope[:, 0] * slope[:, 1], slope[:, 1] ** 2], 1)
    tau = sigma[:, [0, 2]] / (8 * rho) + 4.6 * rho ** (5 / 3)
    rho[::2] *= -1
    if polarized:
        rho[1::4, 1] *= -1

    def energy(x):
        return _dft.xc("r2scan", x, sigma, tau=tau, polarized=polarized)[0]

    v = _dft.xc("r2scan", rho, sigma, tau=tau, polarized=polarized)[1]
    for change in ([1, 0], [0, 1]) if polarized else ([1, 1],):
        step = 1e-5 * np.abs(rho) * change
        found = (energy(rho + step) - energy(rho - step)) / 2
        np.testing.assert_allclose((v * step).sum(1), found, rtol=1e-5, atol=1e-15)

    tau[::3] *= -1
    e, _, _, vt = _dft.xc("r2scan", rho, sigma, tau=tau, polarized=polarized)
    assert not vt[::3].any() and vt[1::3].any()
    np.testing.assert_array_equal(
        e,
        _dft.xc("r2scan", rho, sigma, tau=np.maximum(tau, 0.0), polarized=polarized)[0],
    )


def test_a_core_the_grid_does_not_resolve(tmp_path):
    """The kinetic energy density of iron's core as that of the uniform gas is
    below zero beside the core on this grid: the stress is still the derivative
    of the energy."""
    h = 2.87 / 2 / BOHR
    cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]]) @ SHEAR
    path = espresso.pseudo("Fe_std.upf")
    pp = read_upf(upf_files.with_core_tau(path, tmp_path / "Fe_tau.upf"))
    options = dict(kgrid=(2, 2, 2), smearing="gaussian", sigma=0.01, symmetry=False, **TIGHT)  # fmt: skip
    r = scf.run(cell, np.zeros((1, 3)), [0], [pp], 20.0, **options)
    unit = np.diag([1e-4, 0.0, 0.0])
    ends = [scf.run(cell @ (np.eye(3) + s * unit), np.zeros((1, 3)), [0], [pp], 20.0, grid=r["grid"],
                    basis_cell=cell, stress=False, **options)["energy"] for s in (1, -1)]  # fmt: skip
    fd = (ends[0] - ends[1]) / 2e-4
    print(f"\niron {r['strain_derivative'][0][0]:.8f} {r['strain_derivative'][0][0] - fd:.1e}")  # fmt: skip
    assert r["strain_derivative"][0][0] == pytest.approx(fd, abs=1e-5)


def test_what_r2scan_refuses():
    cell = fcc(5.431)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    si = read_upf(espresso.pseudo("Si_std.upf"))
    with pytest.raises(ValueError, match="noncollinear spin"):
        scf.run(cell, positions, [0, 0], [si], 12.0, kgrid=(2, 2, 2), symmetry=False,
                magmoms=[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], **TIGHT)  # fmt: skip


def test_the_calculator(tmp_path):
    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.errors import InvalidParameter
    from mdapy.properties.electronic import electronic_structure

    a = 5.431
    silicon = System(np.array([[0.0, 0.0, 0.0], [a / 4, a / 4, a / 4]]),
                     Box(np.array([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])),
                     elements=["Si", "Si"])  # fmt: skip
    files = {"Si": espresso.pseudo("Si_std.upf")}
    dft = DFT(400.0, kpoints=(2, 2, 2), functional="r2scan", pseudopotentials=files)
    with warnings.catch_warnings(record=True) as told:  # besides those of spglib
        warnings.simplefilter("always")
        result = dft.compute(silicon, ("energy", "forces", "virial"))
    assert any(
        "Si has a core charge without its kinetic" in str(w.message) for w in told
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        dft.compute(silicon)  # told once
        held = {"Si": upf_files.with_core_tau(files["Si"], tmp_path / "Si.upf")}
        DFT(
            400.0, kpoints=(2, 2, 2), functional="r2scan", pseudopotentials=held
        ).compute(silicon)
    pbe = DFT(400.0, kpoints=(2, 2, 2), pseudopotentials=files).compute(silicon)
    assert result.energy != pytest.approx(pbe.energy, abs=0.1)
    assert dft.last["provenance"]["functional"] == "r2scan"
    # the bands at the density and kinetic energy density of the field
    structure = electronic_structure(silicon, dft)
    gamma = structure.energies([0.0, 0.0, 0.0], bands=4)
    assert gamma.shape == (1, 4) and np.isfinite(gamma).all()
    with pytest.raises(InvalidParameter, match="wave vectors must be"):
        structure.energies([0.0, 0.0])


def test_bands_at_a_fixed_density():
    """One pass of the bands at the density and the kinetic energy density of
    a field gives its eigenvalues; Thomas and Fermi's tau instead does not."""
    cell = fcc(5.431)
    positions = np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    options = dict(kgrid=(2, 2, 2), symmetry=False, **TIGHT)
    r = scf.run(cell, positions, [0, 0], [pp], 12.0, **options)
    assert r["kinetic_density"].shape == r["density"].shape
    fixed = dict(options, max_iterations=1, first_tolerance=1e-10, davidson_iterations=300,
                 start_density=r["density"], stress=False)  # fmt: skip
    again = scf.run(
        cell, positions, [0, 0], [pp], 12.0, start_tau=r["kinetic_density"], **fixed
    )
    # the occupied bands, which the field converges tightly
    np.testing.assert_allclose(
        again["eigenvalues"][:, :4], r["eigenvalues"][:, :4], atol=1e-8
    )
    guess = scf.run(cell, positions, [0, 0], [pp], 12.0, **fixed)
    assert np.abs(guess["eigenvalues"][:, :4] - r["eigenvalues"][:, :4]).max() > 1e-4
    with pytest.raises(ValueError, match="first kinetic energy density"):
        scf.run(cell, positions, [0, 0], [pp], 12.0, start_tau=np.zeros(5), **fixed)


# two atoms of iron in the cubic cell of bcc, sheared and displaced, with spin
IRON = 2.87 / BOHR * np.eye(3) @ SHEAR
IRON_SITES = np.array([[0.01, -0.02, 0.0], [0.51, 0.49, 0.52]])
IRON_OPTIONS = dict(kgrid=(2, 2, 2), smearing="gaussian", sigma=0.01, magmoms=[2.5, 2.5], symmetry=False,
                    max_iterations=200, **TIGHT)  # fmt: skip


def iron(u=2.0 * EV, positions=IRON_SITES, cell=IRON, **options):
    pp = read_upf(espresso.pseudo("Fe_std.upf"))
    return scf.run(cell, positions, [0, 0], [pp], 20.0, hubbard=None if u is None else {0: ("3D", u)},
                   **dict(IRON_OPTIONS, **options))  # fmt: skip


def test_with_u_against_pw():
    files = {"Fe": espresso.pseudo("Fe_std.upf")}
    kpoints, weights = _dft.monkhorst_pack([2] * 3, [0.0, 0.0, 0.0], True)
    u = 2.0 * EV
    qe = espresso.run(IRON, IRON_SITES, ["Fe", "Fe"], files, 20.0, kpoints, weights, "gaussian", 0.01,
                      conv_thr=1e-14, magmoms=[2.5, 2.5], beta=0.3, extra="input_dft = 'r2scan'",
                      hubbard={"Fe": ("3d", u)}, libxc=True)  # fmt: skip
    r = iron(u, grid=qe["grid"])
    assert r["converged"]
    assert r["energy"] == pytest.approx(qe["energy"], abs=2e-7)
    assert r["hubbard_energy"] == pytest.approx(qe["hubbard_energy"], abs=1e-7)
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=1e-6)
    stress = -r["strain_derivative"] / abs(np.linalg.det(IRON))
    np.testing.assert_allclose(stress, qe["stress"], atol=1e-7)
    assert r["magnetization"] == pytest.approx(qe["magnetization"], abs=1e-6)


def test_with_u_against_differences():
    """The strain derivative and a force of r2SCAN with U against central
    differences of the energy at a fixed basis, the force before the mean of
    the forces is taken out."""
    r = iron()
    assert r["converged"] and r["hubbard_energy"] > 0.0

    def energy(strain=None, move=None):
        x = IRON_SITES.copy()
        if move is not None:
            x[0] += np.linalg.solve(IRON.T, move)
        strained = IRON if strain is None else IRON @ (np.eye(3) + strain)
        return iron(
            positions=x, cell=strained, grid=r["grid"], basis_cell=IRON, stress=False
        )["energy"]

    step = 1e-4
    for a, b in [(0, 0), (0, 1)]:
        e = np.zeros((3, 3))
        e[a, b] += 0.5 * step
        e[b, a] += 0.5 * step
        fd = (energy(strain=e) - energy(strain=-e)) / (2 * step)
        assert r["strain_derivative"][a][b] == pytest.approx(fd, abs=1e-7)
    d = 1e-3
    along = np.array([d, 0.0, 0.0])
    slope = -(energy(move=along) - energy(move=-along)) / (2 * d)
    assert r["forces"][0][0] + r["net_force"][0] == pytest.approx(slope, abs=1e-7)


def test_no_u_is_the_plain_run():
    """U = 0 mixes the occupations of the 3d of iron along with tau, by
    channel, and ends where the run without U does."""
    zero, plain = iron(0.0), iron(None)
    assert zero["converged"] and plain["converged"]
    assert zero["hubbard_energy"] == 0.0
    assert zero["energy"] == pytest.approx(plain["energy"], abs=1e-10)
    assert zero["magnetization"] == pytest.approx(plain["magnetization"], abs=1e-8)
    np.testing.assert_allclose(zero["forces"], plain["forces"], atol=1e-8)
    np.testing.assert_allclose(
        zero["strain_derivative"], plain["strain_derivative"], atol=1e-8
    )


SILICON = (fcc(5.431), np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]]), "Si_std.upf", 12.0,
           dict(kgrid=(3, 3, 3), symmetry=False))  # fmt: skip
CASES = {
    "silicon": SILICON,
    "iron": (IRON, IRON_SITES, "Fe_std.upf", 20.0,
             {k: v for k, v in IRON_OPTIONS.items() if k not in TIGHT}),
}  # fmt: skip


def plain_and(case, **changed):
    cell, positions, name, cutoff, options = CASES[case]
    pp = read_upf(espresso.pseudo(name))
    args = (cell, positions, [0] * len(positions), [pp], cutoff)
    common = dict(options, **TIGHT)
    return scf.run(*args, **common), scf.run(*args, **changed, **common)


@pytest.mark.parametrize("case", list(CASES))
def test_adaptive_damping_reaches_the_ground_state(case):
    """Adaptive damping, tau and V_tau in its model and trials, ends where the
    fixed damping does, every step taken lower in energy or in residual than
    the one it came from; the output energies above the ground state."""
    fixed, adaptive = plain_and(case, adaptive_damping=True)
    assert fixed["converged"] and adaptive["converged"]
    assert adaptive["energy"] == pytest.approx(fixed["energy"], abs=1e-9)
    taken = np.flatnonzero(adaptive["accepted"])
    out, acc = np.asarray(adaptive["output_energies"]), np.asarray(adaptive["accuracy"])
    for before, after in zip(taken[:-1], taken[1:]):
        assert out[after] < out[before] or acc[after] < acc[before]
    assert (out >= adaptive["energy"] - 1e-7).all()


@pytest.mark.parametrize("case", list(CASES))
def test_mixed_precision_reaches_the_ground_state_of_double(case):
    """The first steps in single precision, −½ ∇·(V_tau ∇ψ) in single
    precision too, the last in double: the energy and forces of double."""
    double, mixed = plain_and(case, precision="mixed")
    assert double["converged"] and mixed["converged"]
    assert "single" not in double and 0 < sum(mixed["single"]) < len(mixed["single"])
    assert mixed["single"][-1] == 0
    assert mixed["energy"] == pytest.approx(double["energy"], abs=1e-9)
    np.testing.assert_allclose(mixed["forces"], double["forces"], atol=2e-6)


def test_mixed_precision_of_the_real_bands_of_gamma():
    cell = fcc(5.431)
    positions = np.array([[0.0, 0.0, 0.0], [0.26, 0.25, 0.24]])
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    args = (cell, positions, [0, 0], [pp], 12.0)
    double, mixed = (scf.run(*args, kgrid=(1, 1, 1), gamma=True, precision=p, **TIGHT)
                     for p in ("double", "mixed"))  # fmt: skip
    assert double["gamma"] and mixed["gamma"]
    assert 0 < sum(mixed["single"]) < len(mixed["single"]) and mixed["single"][-1] == 0
    assert mixed["energy"] == pytest.approx(double["energy"], abs=1e-9)
    np.testing.assert_allclose(mixed["forces"], double["forces"], atol=2e-6)
