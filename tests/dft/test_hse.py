# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""HSE06 at Gamma and on k-points: against Quantum ESPRESSO's pw.x 7.6 run live on the same
cell, pseudopotential, cutoff and FFT grid (input_dft = 'hse', one q-point,
without the extrapolation and the regularization of q = 0, so that both take
pi / omega^2 there), silicon of eight atoms moved off their sites: the energy
of HSE06 over that of PBE, the occupied levels and the forces; the outer loop
ends with the exact exchange of the last bands that of the field; triplet O2
with U on the 2p of oxygen and with its moments held, against pw.x likewise;
spinors: those of two collinear spins without spin-orbit coupling, and gold
with it against pw.x; and what it refuses."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu
from dft.gradient_cut import left_out

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
EV = 1 / 27.211386245988  # hartree
EXACT = (
    "nqx1 = 1, nqx2 = 1, nqx3 = 1, x_gamma_extrapolation = .false., "
    "exxdiv_treatment = 'none'"
)


def silicon():
    cubic = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0], [1, 1, 1], [1, 3, 3], [3, 1, 3],
                      [3, 3, 1]]) / 4  # fmt: skip
    cubic = cubic + np.random.default_rng(0).normal(scale=0.01, size=cubic.shape)
    return np.eye(3) * 5.431 / BOHR, cubic


def test_against_pw():
    cell, positions = silicon()
    file = espresso.pseudo("Si_std.upf")
    pp = read_upf(file)
    options = dict(
        gamma=True,
        stress=False,
        symmetry=False,
        energy_tolerance=1e-10,
        density_tolerance=1e-13,
    )
    hse = scf.run(
        cell,
        positions,
        [0] * 8,
        [pp],
        10.0,
        functional="hse",
        **dict(options, stress=True),
    )
    pbe = scf.run(cell, positions, [0] * 8, [pp], 10.0, functional="pbe_pw", **options)
    assert hse["converged"] and not hse["restarted"]
    assert hse["hybrid_steps"] == hse["exchange_builds"] > 1
    # fields of a fixed exact exchange, each from the bands of the last, as
    # Quantum ESPRESSO's outer loop: the same ground state
    state = _dft.State()
    r = scf.run(
        cell,
        positions,
        [0] * 8,
        [pp],
        10.0,
        functional="pbe_pw",
        state=state,
        **options,
    )
    for _ in range(100):
        r = scf.run(cell, positions, [0] * 8, [pp], 10.0, functional="hse", state=state,
                    exchange_occupations=r["occupations"], **options)  # fmt: skip
        if abs(r["exchange_energy"] - r["exchange_ace"]) < 1e-11:
            break
    assert r["energy"] == pytest.approx(hse["energy"], abs=1e-9)
    assert abs(hse["exchange_energy"] - hse["exchange_ace"]) < 1e-10
    run = dict(conv_thr=1e-12, threads=8)
    qe_hse = espresso.run(cell, positions, ["Si"] * 8, {"Si": file}, 10.0, [[0.0, 0.0, 0.0]], [1.0],
                          extra="input_dft = 'hse', " + EXACT, **run)  # fmt: skip
    qe_pbe = espresso.run(
        cell, positions, ["Si"] * 8, {"Si": file}, 10.0, [[0.0, 0.0, 0.0]], [1.0], **run
    )
    assert hse["grid"] == qe_hse["grid"]
    # what exact exchange adds, over the PBE of each
    assert hse["energy"] - pbe["energy"] == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"], abs=1e-8
    )
    mine, theirs = (
        np.asarray(hse["eigenvalues"]).ravel(),
        np.asarray(qe_hse["eigenvalues"]).ravel(),
    )
    np.testing.assert_allclose(mine[:16], theirs[:16], atol=1e-7)
    np.testing.assert_allclose(hse["forces"], qe_hse["forces"], atol=1e-6)
    # the stress: pw.x's differs by a pressure, half the derivative by the
    # volume of the term of q + G = 0, the exchange of each band with itself
    # in pi / omega^2 / Omega, whose energy both hold; ours agrees with
    # differences of the energy (test_stress_against_differences); the rest
    # parts by up to 1e-6 hartree/bohr^3
    volume = np.linalg.det(cell)
    stress = -hse["strain_derivative"] / volume
    held = np.asarray(hse["occupations"]).ravel()
    zero = (
        0.25 * 2 * (-0.5 * np.sum(held**2) * np.pi / 0.106**2 / volume)
    )  # its energy, f_max 2
    np.testing.assert_allclose(
        stress - qe_hse["stress"], 0.5 * zero / volume * np.eye(3), atol=2e-6
    )


def test_stress_against_differences():
    """The strain derivative of HSE06, its exact exchange with the rest,
    against central differences of the energy of strained cells whose plane
    waves keep their Miller indices."""
    cell, positions = silicon()
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    options = dict(
        gamma=True,
        symmetry=False,
        energy_tolerance=1e-11,
        density_tolerance=1e-13,
        functional="hse",
    )
    # the strain derivative is of first order in what is left of the field,
    # the energies of the differences of second: a field ended at 1e-11 after
    # 92 steps on a V100 gave it to 2.4e-7, one at 1e-13 to 4e-8
    exact = {**options, "energy_tolerance": 1e-13}
    r = scf.run(cell, positions, [0] * 8, [pp], 10.0, stress=True, **exact)
    assert r["converged"]
    # five points of a step of 5e-4: the energies settle to ~1e-11, which a
    # central difference of 5e-5 turned into 2e-7
    step, fd = 5e-4, np.zeros((3, 3))
    for a, b in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]:
        e = np.zeros((3, 3))
        e[a, b] += 0.5 * step
        e[b, a] += 0.5 * step
        p1, m1, p2, m2 = (
            scf.run(cell @ (np.eye(3) + s * e), positions, [0] * 8, [pp], 10.0, grid=r["grid"], basis_cell=cell,
                    stress=False, **options)["energy"]
            for s in (1, -1, 2, -2)
        )  # fmt: skip
        fd[a, b] = fd[b, a] = (8 * (p1 - m1) - (p2 - m2)) / (12 * step)
    np.testing.assert_allclose(r["strain_derivative"], fd, atol=1e-7)


def test_oxygen_with_spin_against_pw():
    """Triplet O2 in a box at Gamma, spin up and down each with its own exact
    exchange: what HSE06 adds to PBE (pw.x's with the part that it leaves out),
    its shift of the levels, the forces and the moment."""
    cell = np.diag([11.0, 9.0, 9.5])
    positions = np.array([[0.41, 0.5, 0.5], [0.4 + 2.28 / 11.0, 0.51, 0.5]])
    file = espresso.pseudo("O_std.upf")
    pp = read_upf(file)
    options = dict(gamma=True, stress=False, symmetry=False, energy_tolerance=1e-10, density_tolerance=1e-13,
                   smearing="gaussian", sigma=0.005, magmoms=[1.0, 1.0])  # fmt: skip
    hse = scf.run(cell, positions, [0, 0], [pp], 40.0, functional="hse", **options)
    pbe = scf.run(cell, positions, [0, 0], [pp], 40.0, functional="pbe_pw", **options)
    assert hse["converged"] and hse["magnetization"] == pytest.approx(2.0, abs=1e-8)
    tail = [left_out(r, cell, positions, [0, 0], [pp], 160.0) for r in (hse, pbe)]
    run = dict(conv_thr=1e-12, magmoms=[1.0, 1.0], beta=0.3, threads=8)
    args = (
        cell,
        positions,
        ["O", "O"],
        {"O": file},
        40.0,
        [[0.0, 0.0, 0.0]],
        [1.0],
        "gaussian",
        0.005,
    )
    qe_hse = espresso.run(*args, extra="input_dft = 'hse', " + EXACT, **run)
    qe_pbe = espresso.run(*args, **run)
    assert hse["energy"] - pbe["energy"] == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"] + tail[0] - tail[1], abs=1e-8
    )
    # the levels of a molecule shift with the mean of the potential, which the
    # two codes take apart alike for both functionals; with exact exchange the
    # occupied ones of the two part by 3e-6 to 4.4e-6 hartree more
    # the bands that both have: their default counts differ with a moment
    width = min(np.shape(r["eigenvalues"])[-1] for r in (hse, qe_hse))

    def shift(r, q):
        ours, theirs = (np.asarray(x["eigenvalues"])[..., :width] for x in (r, q))
        return ours - theirs

    occupied = np.asarray(hse["occupations"]) > 1e-3
    assert not occupied[..., width:].any()
    occupied = occupied[..., :width]
    np.testing.assert_allclose(
        shift(hse, qe_hse)[occupied], shift(pbe, qe_pbe)[occupied], atol=1e-5
    )
    np.testing.assert_allclose(hse["forces"], qe_hse["forces"], atol=2e-6)


@pytest.mark.parametrize("gamma", [True, False])
def test_a_spin_without_electrons(gamma):
    """The hydrogen atom, whose spin down holds no electron and has no exact
    exchange. That of its one electron is its Hartree energy of the screened
    kernel, 4 pi / G^2 (1 - exp(-G^2 / 4 w^2)), here by the density in NumPy;
    with the electron in the other spin all is the same."""
    pp = read_upf(espresso.pseudo("H_std.upf"))
    box = np.array([8.0, 8.5, 9.0])
    options = dict(functional="hse", smearing="fixed", symmetry=False, stress=True, gamma=gamma,
                   energy_tolerance=1e-10, density_tolerance=1e-12, preconditioner="ldos")  # fmt: skip
    up, down = (scf.run(np.diag(box), [[0.5, 0.49, 0.5]], [0], [pp], 15.0,
                        total_magnetization=m, **options) for m in (1.0, -1.0))  # fmt: skip
    assert up["converged"] and down["converged"]
    assert not up["occupations"][1].any()
    n = np.fft.fftn(up["density"].sum(axis=0))
    n /= n.size
    g = np.meshgrid(*(2 * np.pi * np.fft.fftfreq(k, 1 / k) / a for k, a in zip(n.shape, box)),
                    indexing="ij")  # fmt: skip
    g2 = sum(x * x for x in g)
    w = 0.106
    kernel = np.full(g2.shape, np.pi / w**2)
    held = g2 > 0
    kernel[held] = 4 * np.pi / g2[held] * (1 - np.exp(-g2[held] / (4 * w * w)))
    kernel[0.5 * g2 > 60.0] = 0.0
    expected = -0.25 * 0.5 * np.prod(box) * float((kernel * np.abs(n) ** 2).sum())
    assert up["exchange_energy"] == pytest.approx(expected, abs=1e-8)
    assert down["energy"] == pytest.approx(up["energy"], abs=1e-9)
    np.testing.assert_allclose(
        down["strain_derivative"], up["strain_derivative"], atol=1e-6
    )


def oxygen(mdapy=None, pw=None):
    """Triplet O2 in a box at Gamma: HSE06 and PBE of MDAPY and of pw.x, with
    the options of MDAPY and of pw.x given."""
    cell = np.diag([11.0, 9.0, 9.5])
    positions = np.array([[0.41, 0.5, 0.5], [0.4 + 2.28 / 11.0, 0.51, 0.5]])
    file = espresso.pseudo("O_std.upf")
    pp = read_upf(file)
    options = dict(gamma=True, stress=False, symmetry=False, energy_tolerance=1e-10, density_tolerance=1e-13,
                   smearing="gaussian", sigma=0.005, magmoms=[1.0, 1.0])  # fmt: skip
    options.update(mdapy or {})
    hse = scf.run(cell, positions, [0, 0], [pp], 40.0, functional="hse", **options)
    pbe = scf.run(cell, positions, [0, 0], [pp], 40.0, functional="pbe_pw", **options)
    run = dict(conv_thr=1e-12, magmoms=[1.0, 1.0], beta=0.3, threads=8)
    run.update(pw or {})
    args = (
        cell,
        positions,
        ["O", "O"],
        {"O": file},
        40.0,
        [[0.0, 0.0, 0.0]],
        [1.0],
        "gaussian",
        0.005,
    )
    words = run.pop("extra", "")
    qe_hse = espresso.run(*args, extra="input_dft = 'hse', " + EXACT + words, **run)
    qe_pbe = espresso.run(*args, extra=words.lstrip(", "), **run)
    return hse, pbe, qe_hse, qe_pbe


def test_oxygen_with_u_against_pw():
    """U = 3 eV on the 2p of oxygen: the occupations of the field of PBE carried
    into that of HSE06, what HSE06 adds to PBE+U, the Hubbard energy of PBE+U,
    the forces and the moment."""
    u = 3.0 * EV
    hse, pbe, qe_hse, qe_pbe = oxygen(
        mdapy=dict(hubbard={0: ("2P", u)}), pw=dict(hubbard={"O": ("2p", u)})
    )
    assert hse["converged"] and hse["hubbard_energy"] > 0.0
    cell = np.diag([11.0, 9.0, 9.5])
    positions = np.array([[0.41, 0.5, 0.5], [0.4 + 2.28 / 11.0, 0.51, 0.5]])
    pp = read_upf(espresso.pseudo("O_std.upf"))
    tail = [left_out(r, cell, positions, [0, 0], [pp], 160.0) for r in (hse, pbe)]
    assert hse["energy"] - pbe["energy"] == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"] + tail[0] - tail[1], abs=1e-8
    )
    # pw.x prints no Hubbard energy in a hybrid run: that of PBE+U
    assert pbe["hubbard_energy"] == pytest.approx(qe_pbe["hubbard_energy"], abs=1e-7)
    assert hse["magnetization"] == pytest.approx(qe_hse["magnetization"], abs=1e-6)
    np.testing.assert_allclose(hse["forces"], qe_hse["forces"], atol=2e-6)


def test_oxygen_with_its_moments_held_against_pw():
    """The moment of each atom held near 0.6 Bohr magnetons, as pw.x's
    constrained_magnetization = 'atomic' holds it: the moments, the energy of
    the constraint and what HSE06 adds to the Kohn-Sham energy of PBE."""
    target, strength = 0.6, 0.5  # Bohr magnetons, Ry
    hse, pbe, qe_hse, qe_pbe = oxygen(
        mdapy=dict(
            constraint=dict(
                targets=[target, target], strength=strength / 2, shape="linear"
            )
        ),
        pw=dict(
            magmoms=[target, target],
            extra=f', constrained_magnetization = "atomic", lambda = {strength}',
        ),
    )
    assert hse["converged"] and pbe["converged"]

    def held(qe):
        lines = [x for x in qe["text"].splitlines() if "magn=" in x and "constr=" in x]
        moments = [float(x.split("magn=")[1].split()[0]) for x in lines[-2:]]
        energy = [x for x in qe["text"].splitlines() if "constraint energy (Ry)" in x][
            -1
        ]
        return np.array(moments), float(energy.split()[-1]) / 2

    for ours, theirs in ((hse, qe_hse), (pbe, qe_pbe)):
        moments, energy = held(theirs)
        np.testing.assert_allclose(ours["constraint_moments"], moments, atol=1e-4)
        assert ours["constraint_energy"] == pytest.approx(energy, abs=1e-6)
    # pw.x's total energy leaves out that of the constraint
    added = (hse["energy"] - hse["constraint_energy"]) - (
        pbe["energy"] - pbe["constraint_energy"]
    )
    assert added == pytest.approx(qe_hse["energy"] - qe_pbe["energy"], abs=1e-7)


def test_a_field_that_does_not_converge(monkeypatch):
    """A field of HSE06 that does not converge, in its steps or in the energy
    of its last bands, is no result, nor is one whose field of PBE does not:
    one field of each, no other scheme after them. The calculator raises with
    the last energies, and names the noise that no tolerance goes under."""
    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.errors import CalculationFailed

    cell, positions = silicon()
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    options = dict(gamma=True, stress=False, symmetry=False, energy_tolerance=1e-7, density_tolerance=1e-10,
                   functional="hse")  # fmt: skip
    real, fields, change = scf.run, [], [0.0]

    def run(*args, **kwargs):
        r = real(*args, **kwargs)
        if kwargs["functional"] == "pbe_pw" or kwargs.get("exchange_each_step"):
            fields.append((kwargs["functional"], len(r["energies"])))
            if kwargs["functional"] == "hse":
                r["exchange_energy"] += change[0]
        return r

    monkeypatch.setattr(scf, "run", run)
    args = (cell, positions, [0] * 8, [pp], 10.0)
    r = scf.run(*args, **options)
    assert r["converged"] and [f for f, _ in fields] == ["pbe_pw", "hse"]
    # the energy of the last bands off by more than the tolerance
    fields.clear()
    change[0] = 2e-7
    assert not scf.run(*args, **options)["converged"]
    assert [f for f, _ in fields] == ["pbe_pw", "hse"]
    change[0] = 0.0
    # PBE does not converge
    fields.clear()
    r = scf.run(*args, **dict(options, max_iterations=2))
    assert not r["converged"] and fields == [("pbe_pw", 2)] and "hybrid_steps" not in r
    # a tolerance under the noise: every step of the field, and no more
    fields.clear()
    system = System(positions @ cell * BOHR, Box(cell * BOHR), elements=["Si"] * 8)
    dft = DFT(10 * 27.211386245988, kpoints=(1, 1, 1), functional="hse", symmetry=False,
              pseudopotentials={"Si": espresso.pseudo("Si_std.upf")}, tolerance=1e-5, max_iterations=12)  # fmt: skip
    monkeypatch.setattr(
        scf,
        "run",
        lambda *a, **k: run(
            *a,
            **(dict(k, energy_tolerance=1e-30) if k.get("exchange_each_step") else k),
        ),
    )
    with pytest.raises(
        CalculationFailed, match=r"did not converge in 36 steps.*eV.*noise"
    ):
        dft.compute(system)
    assert [f for f, _ in fields] == ["pbe_pw", "hse"] and fields[1][1] == 36


def test_when_the_exchange_is_in_single_precision():
    """By default the pairs of the exact exchange are made in single
    precision at the tolerances of production, not below _SINGLE_EXCHANGE,
    where their rounding costs exchanges."""
    cell, positions = silicon()
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    least = scf._SINGLE_EXCHANGE
    assert 1e-10 <= least <= 1e-6 / 27.211386245988  # the default of the calculator
    for tolerance, single in ((least, True), (0.99 * least, False)):
        for given in (None, not single):
            r = scf.run(cell, positions, [0] * 8, [pp], 8.0, gamma=True, functional="hse", stress=False,
                        symmetry=False, energy_tolerance=1e-7, density_tolerance=tolerance,
                        exchange_single=given)  # fmt: skip
            used = single if given is None else given
            assert r["converged"] and ("exchange_single" in r) == used
            assert not used or np.any(r["exchange_single"])


def test_kpoints_against_pw():
    """HSE06 on a mesh of k-points, the exchange of each with every other
    at k - k' + G: two atoms of silicon in a sheared cell, one off its site,
    on 2 x 2 x 2, against pw.x with nqx 2 (q the same mesh); and the strain
    derivative against differences of the energy."""
    bohr = 5.431 / BOHR
    shear = np.array([[1.0, 0.02, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    cell = 0.5 * bohr * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float) @ shear
    positions = np.array([[0.0, 0.0, 0.0], [0.26, 0.24, 0.255]])
    file = espresso.pseudo("Si_std.upf")
    pp = read_upf(file)
    options = dict(
        kgrid=(2, 2, 2), symmetry=False, energy_tolerance=1e-11, density_tolerance=1e-13
    )
    hse = scf.run(
        cell, positions, [0, 0], [pp], 10.0, functional="hse", stress=True, **options
    )
    pbe = scf.run(
        cell,
        positions,
        [0, 0],
        [pp],
        10.0,
        functional="pbe_pw",
        stress=False,
        **options,
    )
    assert hse["converged"] and len(hse["kpoints"]) == 8  # the whole mesh
    full, weights = gpu.module().monkhorst_pack([2, 2, 2], [0, 0, 0], False)
    full, weights = np.asarray(full), np.asarray(weights)
    q = "nqx1 = 2, nqx2 = 2, nqx3 = 2, x_gamma_extrapolation = .false., exxdiv_treatment = 'none'"
    qe_hse = espresso.run(cell, positions, ["Si"] * 2, {"Si": file}, 10.0, full, weights, conv_thr=1e-12,
                          threads=16, extra="input_dft = 'hse', " + q)  # fmt: skip
    qe_pbe = espresso.run(
        cell,
        positions,
        ["Si"] * 2,
        {"Si": file},
        10.0,
        full,
        weights,
        conv_thr=1e-12,
        threads=16,
    )
    assert hse["energy"] - pbe["energy"] == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"], abs=1e-9
    )
    np.testing.assert_allclose(hse["forces"], qe_hse["forces"], atol=5e-8)
    mine = np.asarray(hse["eigenvalues"]).reshape(8, -1)[:, :4]
    theirs = np.asarray(qe_hse["eigenvalues"]).reshape(8, -1)[:, :4]
    shift = (mine - theirs).mean()  # the mean of the potential, as for PBE
    np.testing.assert_allclose(mine - theirs, shift, atol=5e-8)
    step = 5e-5
    strain = np.zeros((3, 3))
    strain[0, 1] = strain[1, 0] = 0.5 * step
    energies = [
        scf.run(cell @ (np.eye(3) + s * strain), positions, [0, 0], [pp], 10.0, grid=hse["grid"], basis_cell=cell,
                functional="hse", stress=False, **options)["energy"]
        for s in (1, -1)
    ]  # fmt: skip
    assert (energies[0] - energies[1]) / (2 * step) == pytest.approx(
        hse["strain_derivative"][0, 1], abs=1e-7
    )


def test_kpoints_with_spin_against_a_supercell():
    """Spin on a mesh of k-points: a crystal of triplet O2 on 2 x 1 x 1 is the
    cell twice as long at Gamma alone, whose real bands hold the same plane
    waves; the exchange of each spin of k with the same spin of every k'."""
    cell = np.diag([6.5, 7.0, 7.5])
    positions = np.array([[0.2, 0.5, 0.5], [0.2 + 2.28 / 6.5, 0.52, 0.49]])
    pp = read_upf(espresso.pseudo("O_std.upf"))
    options = dict(stress=False, symmetry=False, energy_tolerance=1e-11, density_tolerance=1e-14,
                   smearing="gaussian", sigma=0.005, functional="hse")  # fmt: skip
    mesh = scf.run(cell, positions, [0, 0], [pp], 30.0, kgrid=(2, 1, 1), magmoms=[1.0, 1.0], **options)  # fmt: skip
    grid = np.asarray(mesh["grid"]) * [2, 1, 1]
    twice = np.diag([13.0, 7.0, 7.5])
    doubled = np.concatenate(
        [positions * [0.5, 1, 1], positions * [0.5, 1, 1] + [0.5, 0, 0]]
    )
    gamma = scf.run(twice, doubled, [0] * 4, [pp], 30.0, gamma=True, grid=grid, magmoms=[1.0] * 4, **options)  # fmt: skip
    assert mesh["converged"] and gamma["converged"]
    assert abs(mesh["magnetization"]) > 1.0  # magnetic
    assert gamma["energy"] == pytest.approx(2 * mesh["energy"], abs=1e-10)
    assert gamma["magnetization"] == pytest.approx(2 * mesh["magnetization"], abs=1e-10)
    forces = np.asarray(mesh["forces"])
    np.testing.assert_allclose(
        gamma["forces"], np.concatenate([forces, forces]), atol=1e-8
    )


def test_the_blocks_of_the_exchange():
    """The bands taken in blocks, each pair of bands made once: with blocks
    of 1, 3 and 5 of the held bands and the empty ones the same exchange,
    forces and strain derivative as with one block of all: silicon with 16
    held bands of 21, aluminium with many bands of part of an electron, and
    triplet O2."""
    cell, positions = silicon()
    fcc = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]]) / 4
    fcc = fcc + np.random.default_rng(1).normal(scale=0.01, size=fcc.shape)
    box, pair, *_ = restart_case("spin")
    common = dict(gamma=True, symmetry=False, stress=True, functional="hse", energy_tolerance=1e-10,
                  density_tolerance=1e-13)  # fmt: skip
    cases = [
        ("Si", cell, positions, 10.0, dict(bands=21)),
        (
            "Al",
            np.eye(3) * 4.05 / BOHR,
            fcc,
            10.0,
            dict(bands=14, smearing="gaussian", sigma=0.05),
        ),
        (
            "O",
            box,
            pair,
            20.0,
            dict(bands=11, smearing="gaussian", sigma=0.005, magmoms=[1.0, 1.0]),
        ),
    ]
    try:
        for element, cell, positions, cutoff, case in cases:
            pp = read_upf(espresso.pseudo(f"{element}_std.upf"))
            results = []
            for block in (0, 1, 3, 5):
                _dft.set_exchange_block(block)
                r = scf.run(
                    cell,
                    positions,
                    [0] * len(positions),
                    [pp],
                    cutoff,
                    **common,
                    **case,
                )
                assert r["converged"], element
                results.append(r)
            for r in results[1:]:
                print(element, r["energy"] - results[0]["energy"],
                      np.abs(np.subtract(r["forces"], results[0]["forces"])).max(),
                      np.abs(np.subtract(r["strain_derivative"], results[0]["strain_derivative"])).max())  # fmt: skip
                assert r["energy"] == pytest.approx(results[0]["energy"], abs=1e-9)
                for key in ("forces", "strain_derivative"):
                    np.testing.assert_allclose(r[key], results[0][key], atol=2e-6)
    finally:
        _dft.set_exchange_block(0)


def restart_case(case):
    """The arguments of scf.run of a hybrid: diamond of eight atoms at Gamma,
    triplet O2, and silicon on k-points, norm-conserving and PAW. O2 with its
    density to eight times the cutoff of the bands, "spin", and to four times,
    "ringing", where the core charge, cut off there, swings the density of a
    spin through zero in the vacuum."""
    options = dict(symmetry=False, stress=False, energy_tolerance=1e-9, density_tolerance=1e-12,
                   functional="hse")  # fmt: skip
    cell, positions = silicon()
    if case == "gamma":
        cell, file, cutoff = cell * 3.567 / 5.431, "C_std.upf", 25.0
        options.update(gamma=True, bands=21)
    elif case in ("spin", "ringing"):
        cell, positions = (
            np.diag([11.0, 9.0, 9.5]),
            np.array([[0.41, 0.5, 0.5], [0.4 + 2.28 / 11.0, 0.51, 0.5]]),
        )
        file, cutoff = "O_std.upf", 25.0
        options.update(gamma=True, smearing="gaussian", sigma=0.005, magmoms=[1.0, 1.0],
                       density_cutoff=(8 if case == "spin" else 4) * cutoff)  # fmt: skip
    else:
        cell, positions = (
            cell / 2 @ (np.ones((3, 3)) - np.eye(3)),
            np.array([[0, 0, 0], [0.26, 0.25, 0.24]]),
        )
        options.update(kgrid=(2, 2, 2))
        file, cutoff = "Si_std.upf", 10.0
        if case == "paw":
            file, cutoff = "pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF", 12.0
            options.update(density_cutoff=8 * cutoff)
    pp = read_upf(espresso.pseudo(file))
    return cell, positions, ([0] * len(positions), [pp], cutoff), options


@pytest.mark.parametrize("case", ["gamma", "spin", "ringing", "kpoints", "paw"])
def test_a_restart_from_the_last_hybrid_field(case, monkeypatch):
    """With the state of a field of HSE06 the next one starts from its bands
    and exchange, without a field of PBE, when the atoms moved little (0.02
    angstrom), and from a field of PBE when they moved more (0.2 angstrom):
    the energy and the forces of a cold start either way. From other bands, or
    a state of PBE, likewise."""
    cell, positions, rest, options = restart_case(case)
    real, fields = scf.run, []

    def run(*args, **kwargs):
        r = real(*args, **kwargs)
        if (
            kwargs["functional"] == "pbe_pw"
            or kwargs.get("exchange_occupations") is not None
        ):
            fields.append(
                (kwargs["functional"], len(r["energies"]), r.get("exchange_builds"))
            )
        return r

    monkeypatch.setattr(scf, "run", run)
    state = _dft.State()
    assert not state.hybrid
    assert run(cell, positions, *rest, state=state, **options)["converged"]
    assert state.hybrid
    for step, direct in ((0.0, True), (0.02, True), (0.2, False)):
        moved = positions.copy()
        moved[1] += step / BOHR / 3**0.5 * np.linalg.inv(cell).sum(axis=0)
        fields.clear()
        warm = run(cell, moved, *rest, state=state, **options)
        assert [f[0] for f in fields] == (["hse"] if direct else ["pbe_pw", "hse"])
        assert warm["converged"] and warm["restarted"]
        first = list(fields)
        fields.clear()
        cold = run(cell, moved, *rest, **options)
        assert [f[0] for f in fields] == ["pbe_pw", "hse"] and not cold["restarted"]
        print(f"\n{case}, {step} angstrom: (steps, exchanges) {first}, cold {fields}, "
              f"energy {warm['energy'] - cold['energy']:.1e}, "
              f"forces {np.abs(np.subtract(warm['forces'], cold['forces'])).max():.1e}")  # fmt: skip
        # the bands and the exchange of now, and at most one more operator that
        # shows that they stay. Where the density rings about zero the exchange
        # swings between two states, and the field ends once that is seen: in 5
        # or 6 steps with 4 or 5 exchanges for this molecule and seven like it,
        # their atoms moved by about 0.01 bohr; two more are allowed here
        if step == 0.0 and case != "paw":
            steps, exchanges = (8, 7) if case == "ringing" else (4, 3)
            assert first[0][1] <= steps and first[0][2] <= exchanges
        assert warm["energy"] == pytest.approx(cold["energy"], abs=1e-8)
        np.testing.assert_allclose(warm["forces"], cold["forces"], atol=5e-6)
    # no state that fits: PBE first
    fields.clear()
    r = run(
        cell,
        moved,
        *rest,
        state=state,
        **dict(options, bands=options.get("bands", 12) + 1),
    )
    assert [f[0] for f in fields] == ["pbe_pw", "hse"] and r["converged"]
    run(cell, moved, *rest, state=state, **dict(options, functional="pbe_pw"))
    assert state.valid and not state.hybrid


def test_the_exchange_in_single_precision():
    """The products of the bands of all exchanges but the last ones in single
    precision, those in double: the energy, forces and strain derivative of
    double alone, in as many steps, of an insulator, a metal, triplet O2 and a
    charged cell."""
    cell, positions, rest, options = restart_case("gamma")
    box, pair, molecule, spin = restart_case("spin")
    fcc = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]]) / 4
    fcc = fcc + np.random.default_rng(1).normal(scale=0.01, size=fcc.shape)
    aluminium = read_upf(espresso.pseudo("Al_std.upf"))
    metal = dict(options, bands=16, smearing="gaussian", sigma=0.01)
    cases = {
        "diamond": ((cell, positions, *rest), options),
        "aluminium": (
            (np.eye(3) * 4.05 / BOHR, fcc, [0] * 4, [aluminium], 10.0),
            metal,
        ),
        "O2": ((box, pair, *molecule), spin),
        "O2-": (
            (box, pair, *molecule),
            dict(
                spin,
                charge=-1.0,
                magmoms=[1.5, 1.5],
                total_magnetization=3.0,
                # the field in the vacuum around the ion stops at a residual of
                # 1e-12 to 1e-11, where rounding alone decides the steps
                density_tolerance=1e-10,
            ),
        ),
    }
    for name, (args, case) in cases.items():
        case = dict(case, stress=True)
        double = scf.run(*args, exchange_single=False, **case)
        single = scf.run(*args, exchange_single=True, **case)
        flags = np.asarray(single["exchange_single"])
        assert (
            single["converged"]
            and double["converged"]
            and flags.any()
            and not flags[-1]
        )
        assert "exchange_single" not in double
        off = {
            k: np.abs(np.subtract(single[k], double[k])).max()
            for k in ("energy", "forces", "strain_derivative")
        }
        print(name, "steps", len(double["energies"]), len(single["energies"]), "single", flags.sum(),
              "exchanges", double["exchange_builds"], single["exchange_builds"], off)  # fmt: skip
        assert single["exchange_builds"] <= double["exchange_builds"] + 1
        assert off["energy"] < 1e-9
        assert off["forces"] < 2e-6 and off["strain_derivative"] < 2e-6


def test_whole_exchanges_where_the_field_ends():
    """An insulator, a metal of slow steps and O2-, whose last steps are
    rounding: every operator is the exchange of the last bands whole, none
    mixed with the one before, as in a field that swings between two states
    (test_a_hybrid_whose_field_swings), so that the steps are those without
    that remedy."""
    cell, positions, rest, options = restart_case("gamma")
    box, pair, molecule, spin = restart_case("spin")
    fcc = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]]) / 4
    fcc = fcc + np.random.default_rng(1).normal(scale=0.01, size=fcc.shape)
    aluminium = read_upf(espresso.pseudo("Al_std.upf"))
    ion = dict(charge=-1.0, magmoms=[1.5, 1.5], total_magnetization=3.0)
    cases = {
        "diamond": ((cell, positions, *rest), options),
        "aluminium": ((np.eye(3) * 4.05 / BOHR, fcc, [0] * 4, [aluminium], 10.0),
                      dict(options, bands=16, smearing="gaussian", sigma=0.01)),
        "O2-": ((box, pair, *molecule), dict(spin, **ion, density_tolerance=1e-11)),
    }  # fmt: skip
    for name, (args, case) in cases.items():
        r = scf.run(*args, exchange_single=False, **case)
        print(name, "steps", r["iterations"], "exchanges", r["exchange_builds"])
        assert r["converged"] and len(r["exchange_shares"]) > 5, name
        np.testing.assert_array_equal(r["exchange_shares"], 1.0, err_msg=name)


def test_spinors_are_two_spins():
    """Spinors without spin-orbit coupling: the crystal of triplet O2 on 2 x
    1 x 1 with its moments along z and along a slanted axis, each band of two
    components exchanging through both with every band of every k', is that
    of collinear spins: the energy, its exact exchange, the forces, the
    strain derivative and the magnetization."""
    cell = np.diag([6.5, 7.0, 7.5])
    positions = np.array([[0.2, 0.5, 0.5], [0.2 + 2.28 / 6.5, 0.52, 0.49]])
    pp = read_upf(espresso.pseudo("O_std.upf"))
    options = dict(kgrid=(2, 1, 1), stress=True, symmetry=False, energy_tolerance=1e-11, density_tolerance=1e-14,
                   smearing="gaussian", sigma=0.005, functional="hse")  # fmt: skip
    collinear = scf.run(cell, positions, [0, 0], [pp], 30.0, magmoms=[1.0, 1.0], **options)  # fmt: skip
    assert collinear["converged"] and collinear["magnetization"] > 1.0
    for axis in ([0.0, 0.0, 1.0], [1 / 3, 2 / 3, 2 / 3]):
        r = scf.run(cell, positions, [0, 0], [pp], 30.0, magmoms=np.outer([1.0, 1.0], axis), **options)  # fmt: skip
        assert r["converged"] and len(r["kpoints"]) == 2
        assert r["energy"] == pytest.approx(collinear["energy"], abs=1e-9)
        # the PBE part of spinors is the multi-collinear average, which
        # crosses the change of form of Quantum ESPRESSO's short-range
        # exchange at s = 0.08 (see test_noncollinear_gga.hse_factor): the
        # exchange 2e-7, the forces 4e-7, the strain derivative 4e-6 from
        # collinear spins at any tolerance of the field (PBE: 3e-9, 1e-8)
        assert r["exchange_energy"] == pytest.approx(
            collinear["exchange_energy"], abs=1e-6
        )
        np.testing.assert_allclose(
            r["magnetization"], collinear["magnetization"] * np.asarray(axis), atol=1e-7
        )
        np.testing.assert_allclose(r["forces"], collinear["forces"], atol=2e-6)
        np.testing.assert_allclose(
            r["strain_derivative"], collinear["strain_derivative"], atol=2e-5
        )


def test_spin_orbit_against_pw():
    """Spin-orbit coupling: two atoms of gold in a sheared cell, one off its
    site (a fully relativistic pseudopotential, bands of spinors), on 2 x 2 x
    1 against pw.x with noncolin, lspinorb and nqx 2 x 2 x 1: what HSE06 adds
    to PBE, the forces and the levels; the strain derivative against
    differences of the energy."""
    a = 4.08 / BOHR
    shear = np.array([[1.0, 0.02, 0.0], [0.0, 1.0, -0.01], [0.0, 0.0, 1.0]])
    fcc = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float) @ shear
    cell = np.vstack([fcc[0], fcc[1], 2 * fcc[2]])
    positions = np.array([[0.0, 0.0, 0.0], [0.01, -0.02, 0.51]])
    file = espresso.pseudo("pd-fr/Au-sp_r.upf")
    pp = read_upf(file)
    # the energy of 290 hartree settles to 3e-10 from step to step
    options = dict(kgrid=(2, 2, 1), symmetry=False, energy_tolerance=1e-9, density_tolerance=1e-13,
                   smearing="gaussian", sigma=0.01, spin_orbit=True, beta=0.3)  # fmt: skip
    hse = scf.run(cell, positions, [0, 0], [pp], 20.0, functional="hse", stress=True, **options)  # fmt: skip
    pbe = scf.run(cell, positions, [0, 0], [pp], 20.0, functional="pbe_pw", stress=False, **options)  # fmt: skip
    assert hse["converged"] and len(hse["kpoints"]) == 4  # the whole mesh
    full, weights = gpu.module().monkhorst_pack([2, 2, 1], [0, 0, 0], False)
    full, weights = np.asarray(full), np.asarray(weights)
    soc = "noncolin = .true., lspinorb = .true."
    q = "nqx1 = 2, nqx2 = 2, nqx3 = 1, x_gamma_extrapolation = .false., exxdiv_treatment = 'none'"
    args = (
        cell,
        positions,
        ["Au"] * 2,
        {"Au": file},
        20.0,
        full,
        weights,
        "gaussian",
        0.01,
    )
    run = dict(conv_thr=1e-12, threads=16, beta=0.3, maxstep=200)
    # pw.x has no stress of the exact exchange of spinors (exx_stress2)
    qe_hse = espresso.run(
        *args,
        extra=f"input_dft = 'hse', {q}, {soc}",
        control="tstress = .false.",
        **run,
    )
    qe_pbe = espresso.run(*args, extra=soc, **run)
    assert hse["energy"] - pbe["energy"] == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"], abs=1e-8
    )
    np.testing.assert_allclose(hse["forces"], qe_hse["forces"], atol=1e-6)
    mine = np.asarray(hse["eigenvalues"]).reshape(4, -1)[:, :20]
    theirs = np.asarray(qe_hse["eigenvalues"]).reshape(4, -1)[:, :20]
    shift = (mine - theirs).mean()  # the mean of the potential, as for PBE
    np.testing.assert_allclose(mine - theirs, shift, atol=1e-6)
    # five points of a step of 1e-3: 1.5e-7 of the noise of the energies
    step = 1e-3
    strain = np.zeros((3, 3))
    strain[0, 1] = strain[1, 0] = 0.5 * step
    p1, m1, p2, m2 = (
        scf.run(cell @ (np.eye(3) + s * strain), positions, [0, 0], [pp], 20.0, grid=hse["grid"], basis_cell=cell,
                functional="hse", stress=False, **options)["energy"]
        for s in (1, -1, 2, -2)
    )  # fmt: skip
    assert (8 * (p1 - m1) - (p2 - m2)) / (12 * step) == pytest.approx(
        hse["strain_derivative"][0, 1], abs=1e-6
    )


def test_magnetic_spin_orbit_against_pw():
    """Spin-orbit coupling with a moment: bcc iron along z (a fully
    relativistic pseudopotential) on 2 x 2 x 2 against pw.x: the gradients of
    the short-range PBE exchange take the signed size of m about the axis of
    the moments, as those of PBE and as QE's compute_ux for every gradient
    functional; what HSE06 adds to PBE and the moment. The atom off the
    points of the grid: Quantum ESPRESSO drops the short-range exchange where
    a gradient vanishes, at a centre of inversion on the grid, which MDAPY
    keeps (test_moved_off_the_grid)."""
    a = 2.87 / BOHR
    cell = 0.5 * a * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=float)
    positions = np.array([[0.013, 0.027, 0.041]])
    file = espresso.pseudo("pd-fr/Fe-sp_r.upf")
    pp = read_upf(file)
    m = np.array([[0.0, 0.0, 2.2]])
    # a density_tolerance of 1e-13 is not reached: the moment, whose size
    # stays to 1e-8, goes on turning, by 1e-6 rad in 200 steps
    options = dict(kgrid=(2, 2, 2), symmetry=False, energy_tolerance=1e-10, density_tolerance=1e-11,
                   smearing="gaussian", sigma=0.01, spin_orbit=True, magmoms=m, beta=0.3, stress=False,
                   grid=(20, 20, 20))  # fmt: skip
    hse = scf.run(cell, positions, [0], [pp], 20.0, functional="hse", **options)
    pbe = scf.run(cell, positions, [0], [pp], 20.0, functional="pbe_pw", **options)
    assert hse["converged"] and pbe["converged"]
    full, weights = gpu.module().monkhorst_pack([2, 2, 2], [0, 0, 0], False)
    args = (cell, positions, ["Fe"], {"Fe": file}, 20.0, np.asarray(full), np.asarray(weights), "gaussian", 0.01)  # fmt: skip
    q = "nqx1 = 2, nqx2 = 2, nqx3 = 2, x_gamma_extrapolation = .false., exxdiv_treatment = 'none'"
    run = dict(conv_thr=1e-11, threads=8, beta=0.3, maxstep=300, magmoms=m)
    grids = ", nr1 = 20, nr2 = 20, nr3 = 20"
    qe_pbe = espresso.run(*args, extra="lspinorb = .true." + grids, **run)
    qe_hse = espresso.run(*args, extra=f"lspinorb = .true., input_dft = 'hse', {q}" + grids,
                          control="tstress = .false.", **run)  # fmt: skip
    # -3.6e-8 hartree apart, the moments 4.6e-9 (without the axis, with the
    # atom at the origin on 21^3: 4.6e-7 hartree)
    print(f"\nFe: HSE06 - PBE {hse['energy'] - pbe['energy'] - qe_hse['energy'] + qe_pbe['energy']:.1e} Ha, "
          f"m_z {hse['magnetization'][2] - qe_hse['magnetization'][2]:.1e}")  # fmt: skip
    assert hse["energy"] - pbe["energy"] == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"], abs=2e-7
    )
    assert hse["magnetization"][2] == pytest.approx(
        qe_hse["magnetization"][2], abs=1e-6
    )


@pytest.mark.parametrize("spin", ["none", "collinear", "noncollinear"])
def test_moved_off_the_grid(spin):
    """The short-range exchange of HSE06 does not vanish with the gradient,
    so it stays where the gradient does, at the atoms and centres of
    inversion of perfect diamond silicon on the points of a grid of 32 a
    side: the crystal moved off them changes its energy by no more than PBE's
    (the egg-box effect of the grid), without spin, with two spins and with
    spinors (whose moments vanish)."""
    cell = np.eye(3) * 5.431 / BOHR
    perfect = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0], [1, 1, 1], [1, 3, 3], [3, 1, 3],
                        [3, 3, 1]]) / 4  # fmt: skip
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    options = dict(symmetry=False, energy_tolerance=1e-11, density_tolerance=1e-13, grid=(32, 32, 32))  # fmt: skip
    if spin == "collinear":
        options["magmoms"] = [0.2, -0.2] * 4
    elif spin == "noncollinear":
        options["magmoms"] = np.random.default_rng(1).normal(scale=0.2, size=(8, 3))
    shift = np.array([0.37, 0.21, 0.13]) / 32
    energy = {
        (f, s): scf.run(
            cell,
            perfect + s * shift,
            [0] * 8,
            [pp],
            10.0,
            functional=f,
            stress=False,
            **options,
        )["energy"]
        for f in ("pbe_pw", "hse")
        for s in (0, 1)
    }
    pbe = energy["pbe_pw", 1] - energy["pbe_pw", 0]
    hse = energy["hse", 1] - energy["hse", 0]
    print(f"\nSi moved ({spin}): PBE {pbe:.1e} Ha, HSE06 {hse:.1e} Ha")
    # 5e-8 apart in each case, PBE moving by 4.7e-7; with the exchange dropped
    # where the gradient vanishes, as Quantum ESPRESSO does, 9.4e-3 hartree
    # without spin and 3.8e-6 with spinors
    assert abs(hse - pbe) < 2e-7


def mixed_case(case):
    """The arguments of a run of each kind of bands: real ones of silicon at
    Gamma, complex ones of silicon on 2 x 2 x 2, spinors of the crystal of
    triplet O2 on 2 x 1 x 1 with its moments along a slanted axis."""
    options = dict(symmetry=False, energy_tolerance=1e-10, density_tolerance=1e-13, functional="hse")  # fmt: skip
    if case == "gamma":
        cell, positions = silicon()
        pp = read_upf(espresso.pseudo("Si_std.upf"))
        return (cell, positions, [0] * 8, [pp], 10.0), dict(options, gamma=True)
    if case == "kpoints":
        bohr = 5.431 / BOHR
        cell = 0.5 * bohr * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
        positions = np.array([[0.0, 0.0, 0.0], [0.26, 0.24, 0.255]])
        pp = read_upf(espresso.pseudo("Si_std.upf"))
        return (cell, positions, [0, 0], [pp], 10.0), dict(options, kgrid=(2, 2, 2))
    cell = np.diag([6.5, 7.0, 7.5])
    positions = np.array([[0.2, 0.5, 0.5], [0.2 + 2.28 / 6.5, 0.52, 0.49]])
    pp = read_upf(espresso.pseudo("O_std.upf"))
    magmoms = np.outer([1.0, 1.0], [1 / 3, 2 / 3, 2 / 3])
    return (cell, positions, [0, 0], [pp], 30.0), dict(
        options, kgrid=(2, 1, 1), smearing="gaussian", sigma=0.005, magmoms=magmoms
    )


@pytest.mark.parametrize("case", ["gamma", "kpoints", "spinors"])
def test_mixed_precision_reaches_the_ground_state_of_double(case):
    """The first steps in single precision, the exact exchange of the bands
    in single precision too, the last in double: the energy and the forces of
    double, and the last step in single precision already near them."""
    args, options = mixed_case(case)
    double = scf.run(*args, precision="double", **options)
    mixed = scf.run(*args, precision="mixed", **options)
    assert double["converged"] and mixed["converged"]
    single = np.asarray(mixed["single"])
    assert 0 < single.sum() < len(single) and single[-1] == 0
    assert mixed["energy"] == pytest.approx(double["energy"], abs=1e-9)
    np.testing.assert_allclose(mixed["forces"], double["forces"], atol=2e-6)
    # the last step in single precision as near the end as that step of
    # double: spinors leave single precision after the first step of the
    # field, 2e-4 hartree from its end in either precision
    k = np.flatnonzero(single == 1)[-1]
    last = mixed["energies"][k] - mixed["energies"][-1]
    same = double["energies"][k] - double["energies"][-1]
    print(case, "last single step off by", last, "the same step of double", same)
    assert abs(last) <= max(1e-5, 2 * abs(same))


def test_what_hse_refuses():
    cell, positions = silicon()
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    with pytest.raises(ValueError, match="starts from the bands"):
        scf.run(cell, positions, [0] * 8, [pp], 8.0, gamma=True, functional="hse", stress=False, symmetry=False,
                exchange_occupations=np.ones(16))  # fmt: skip
    # refused before the field of PBE
    paw = read_upf(espresso.pseudo("pslibrary/Al.pbe-n-kjpaw_psl.1.0.0.UPF"))
    with pytest.raises(
        ValueError, match="hse takes none of ultrasoft or PAW pseudopotentials with"
    ):
        scf.run(
            np.eye(3) * 7.6,
            np.zeros((1, 3)),
            [0],
            [paw],
            12.0,
            gamma=True,
            functional="hse",
        )
    with pytest.raises(ValueError, match="hse takes none of smearing 'methfessel"):
        scf.run(cell, positions, [0] * 8, [pp], 8.0, gamma=True, functional="hse", symmetry=False,
                smearing="methfessel-paxton", sigma=0.01)  # fmt: skip
    with pytest.raises(ValueError, match="hse takes none of adaptive_damping"):
        scf.run(cell, positions, [0] * 8, [pp], 8.0, gamma=True, functional="hse", symmetry=False,
                adaptive_damping=True)  # fmt: skip


def test_the_calculator():
    import mdapy
    from mdapy.calculators import DFT

    cell, positions = silicon()
    system = mdapy.System(
        positions @ cell * BOHR, mdapy.Box(cell * BOHR), elements=["Si"] * 8
    )
    files = {"Si": espresso.pseudo("Si_std.upf")}
    dft = DFT(8 * 27.211386245988, kpoints=(1, 1, 1), functional="hse", pseudopotentials=files,
              symmetry=False, tolerance=1e-6)  # fmt: skip
    result = dft.compute(system, ("energy", "forces"))
    assert dft.last["hybrid_steps"] >= 1 and dft.last["exchange_energy"] < 0.0
    assert result.info["exchange_energy"] == dft.last["exchange_energy"]
    assert dft.last["provenance"]["functional"] == "hse"
    pbe = DFT(
        8 * 27.211386245988, kpoints=(1, 1, 1), pseudopotentials=files, symmetry=False
    ).compute(system)
    assert result.energy > pbe.energy
