# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The constraint of the moments of noncollinear spins, vectors held near
vector targets, their fields added to the magnetic potential. Against pw.x
7.6 run live with noncolin and constrained_magnetization = 'atomic': iron
with its moment tilted from z and held below its own size, the moment, the
magnetization, the energy and the energy of the constraint; two atoms of
iron off their sites with moments in two directions, the forces and the
strain derivative against differences of the energy with the constraint;
through the calculator, the targets reached, of noncollinear spins and of
spin-orbit coupling with moments as numbers along z."""

import numpy as np
import pytest

from mdapy.calculators._dft import constraint, scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
HARTREE = 27.211386245988
TIGHT = dict(
    density_tolerance=1e-13, energy_tolerance=1e-12, functional="lda_pw", symmetry=False
)
THETA, PHI = np.radians(40.0), np.radians(30.0)
AXIS = np.array(
    [np.sin(THETA) * np.cos(PHI), np.sin(THETA) * np.sin(PHI), np.cos(THETA)]
)


def bcc(a=2.83):
    h = a / 2 / BOHR
    return np.array([[-h, h, h], [h, -h, h], [h, h, -h]])


def test_tilted_iron_against_quantum_espresso():
    gpu.device()
    file = espresso.pseudo("Fe_std.upf")
    pp = read_upf(file)
    cell, fractions = bcc(), np.zeros((1, 3))
    k = np.stack(np.meshgrid(*[[0.0, 0.5]] * 3, indexing="ij"), -1).reshape(-1, 3)
    w = np.full(len(k), 1 / len(k))
    # held well below iron's own moment, along a direction of no symmetry
    target, strength = 1.5 * AXIS, 0.5  # Bohr magnetons, Ry
    qe = espresso.run(cell, fractions, ["Fe"], {"Fe": file}, 20.0, k, w, "gaussian", 0.02,
                      conv_thr=1e-12, magmoms=[target], beta=0.3, maxstep=300,
                      extra=f", input_dft = 'sla+pw', constrained_magnetization = 'atomic', "
                            f"lambda = {strength}")  # fmt: skip
    text = qe["text"].splitlines()
    print("\n" + "\n".join(x for x in text if "magn" in x and "constr" in x)[-600:])
    theirs_ep = (
        float([x for x in text if "constraint energy (Ry)" in x][-1].split()[-1]) / 2
    )
    r = scf.run(cell, fractions, [0], [pp], 20.0, kpoints=k, weights=w, smearing="gaussian",
                sigma=0.02, magmoms=np.array([target]), grid=qe["grid"], beta=0.3,
                constraint=dict(targets=np.array([target]), strength=strength / 2, shape="linear"),
                **TIGHT)  # fmt: skip
    assert r["converged"]
    moment = r["constraint_moments"][0]
    ks = r["energy"] - r["constraint_energy"]
    print(f"Fe held at {target.round(4)}: M = {moment.round(6)}, |M| {np.linalg.norm(moment):.6f}, "
          f"E_p = {r['constraint_energy']:.8f} Ha (QE {theirs_ep:.8f}), E_KS - QE = "
          f"{ks - qe['energy']:.1e} Ha, M of the cell {np.asarray(r['magnetization']).round(6)} "
          f"(QE {np.asarray(qe['magnetization']).round(6)})")  # fmt: skip
    # held along its target, off it by the field over twice the strength
    assert np.linalg.norm(np.cross(moment, AXIS)) < 1e-6
    assert 1e-3 < np.linalg.norm(moment - target) < 1e-2
    np.testing.assert_allclose(
        r["constraint_fields"][0], strength * (moment - target), rtol=1e-6
    )
    assert r["constraint_energy"] == pytest.approx(theirs_ep, abs=1e-6)
    np.testing.assert_allclose(r["magnetization"], qe["magnetization"], atol=1e-5)
    # pw.x's total energy leaves out that of the constraint
    assert ks == pytest.approx(qe["energy"], abs=1e-7)


def iron_pair():
    a = 2.83 / BOHR
    return np.diag([a, a, a]), np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.51]])


@pytest.mark.parametrize("functional", ["lda_pw", "pbe_pw"])
def test_forces_and_virial_against_differences(functional):
    # with PBE, moments that are not parallel: the gradients of the spins along
    # m from those of n and m, B the derivative of that energy on the grid
    gpu.device()
    pp = read_upf(espresso.pseudo("Fe_std.upf"))
    cell, fractions = iron_pair()
    radii = constraint.inner_radii(cell, fractions, [0, 0])
    targets = np.array([[0.0, 0.0, 1.3], 3.1 * AXIS])
    options = dict(kinds=[0, 0], pseudos=[pp], cutoff=16.0, kgrid=(2, 2, 2), smearing="gaussian",
                   sigma=0.01, magmoms=np.array([[0.0, 0.0, 2.0], 2.0 * AXIS]), beta=0.3,
                   constraint=dict(targets=targets, strength=0.05, radii=radii),
                   **dict(TIGHT, functional=functional))  # fmt: skip
    with pytest.raises(ValueError, match="vectors of noncollinear spin"):
        scf.run(
            cell,
            fractions,
            **dict(options, constraint=dict(targets=[1.3, 3.1], strength=0.05)),
        )
    r = scf.run(cell, fractions, **options)
    assert r["converged"]
    fields = r["constraint_fields"]
    assert fields.shape == (2, 3) and r["constraint_moments"].shape == (2, 3)
    print(f"\nFe held at {targets.round(3).tolist()}: M = {r['constraint_moments'].round(4).tolist()}, "
          f"mu = {fields.round(5).tolist()} Ha/muB")  # fmt: skip
    assert (np.linalg.norm(fields, axis=1) > 1e-3).all()  # the constraint pulls both
    step = 1e-3

    def energy(x, strain=None):
        c = cell if strain is None else cell @ (np.eye(3) + strain)
        return scf.run(c, x, **options, grid=r["grid"], stress=False,
                       basis_cell=None if strain is None else cell)["energy"]  # fmt: skip

    for atom, axis in ((1, 0), (1, 2)):
        moved = [fractions.copy(), fractions.copy()]
        moved[0][atom] += step * np.linalg.inv(cell)[axis]
        moved[1][atom] -= step * np.linalg.inv(cell)[axis]
        fd = -(energy(moved[0]) - energy(moved[1])) / (2 * step)
        force = r["forces"][atom, axis] + r["net_force"][axis]
        print(f"force {atom} {axis}: {force:.8f}, differences {fd:.8f}")
        assert force == pytest.approx(fd, abs=2e-6)
    for a, b in ((0, 0), (0, 1)):
        e = np.zeros((3, 3))
        e[a, b] += 0.5e-4
        e[b, a] += 0.5e-4
        fd = (energy(fractions, e) - energy(fractions, -e)) / 2e-4
        print(f"dE/de {a}{b}: {r['strain_derivative'][a, b]:.8f}, differences {fd:.8f}")
        # dE/de 00 of 11.4 hartree: the differences 11.41872520 on a V100, an
        # A100 and an H100, the derivative 11.41872533 to 11.41872545 with
        # the start of the field (other tests run before it in the process)
        assert r["strain_derivative"][a, b] == pytest.approx(fd, abs=5e-7)


def bcc_pair():
    a = 2.83 / BOHR
    return np.diag([a, a, a]), np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])


def test_moments_turned_slightly_in_pbe():
    # the two moments of bcc iron held theta apart, PBE: E(theta) - E(0) of
    # second order, its derivative the torque of the fields of the
    # constraint, dE/dtheta = -mu_2 . dt_2/dtheta; held parallel the energy of
    # collinear spins, and antiparallel too. The gradients of |m| gave a cusp
    # a |theta| from the interstitial, where m changes sign.
    gpu.device()
    pp = read_upf(espresso.pseudo("Fe_std.upf"))
    cell, fractions = bcc_pair()
    radii = constraint.inner_radii(cell, fractions, [0, 0])
    options = dict(kinds=[0, 0], pseudos=[pp], cutoff=16.0, kgrid=(2, 2, 2), smearing="gaussian",
                   sigma=0.01, beta=0.3, max_iterations=200, **dict(TIGHT, functional="pbe_pw"))  # fmt: skip
    size = 2.5

    def held(targets):
        r = scf.run(cell, fractions, magmoms=targets,
                    constraint=dict(targets=targets, strength=0.05, radii=radii), **options)  # fmt: skip
        assert r["converged"]
        return r

    energies, torques, runs = [], [], []
    angles = np.radians([0.0, 1.0, 3.0])
    for t in angles:
        r = held(size * np.array([[0.0, 0.0, 1.0], [np.sin(t), 0.0, np.cos(t)]]))
        runs.append(r)
        energies.append(r["energy"])
        torques.append(
            -r["constraint_fields"][1] @ (size * np.array([np.cos(t), 0.0, -np.sin(t)]))
        )
    rise = np.array(energies[1:]) - energies[0]
    print(f"\nFe turned 1 and 3 degrees in PBE: E - E(0) {rise} Ha, ratio {rise[1] / rise[0]:.4f}, "
          f"2 dE / theta {2 * rise / angles[1:]} torque {np.array(torques[1:])} Ha/rad")  # fmt: skip
    # on this coarse mesh turning lowers the energy, with LDA too
    assert abs(rise[0]) > 1e-6
    assert rise[1] / rise[0] == pytest.approx(9.0, rel=0.01)
    np.testing.assert_allclose(2 * rise / angles[1:], torques[1:], rtol=0.01)
    for targets in ([size, size], [size, -size]):  # parallel and antiparallel
        collinear = held(np.array(targets))
        vectors = (
            runs[0]
            if targets[1] > 0
            else held(np.array(targets)[:, None] * [0.0, 0.0, 1.0])
        )
        print(
            f"moments {targets}: E - E(collinear) {vectors['energy'] - collinear['energy']:.1e} Ha"
        )
        assert vectors["energy"] == pytest.approx(collinear["energy"], abs=1e-9)
        np.testing.assert_allclose(vectors["forces"], collinear["forces"], atol=1e-7)


@pytest.mark.parametrize(
    "case",
    [
        ("noncollinear", "Fe_std.upf", False, tuple(1.8 * AXIS), 1.8 * AXIS),
        (
            "spin-orbit, a number along z",
            "pd-fr/Fe-sp_r.upf",
            True,
            1.8,
            [0.0, 0.0, 1.8],
        ),
    ],
    ids=lambda c: c[0],
)
def test_the_calculator_reaches_the_targets(case, tmp_path):
    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.io import read, write

    gpu.device()
    _, file, spin_orbit, moment, target = case
    system = System(np.zeros((1, 3)), Box(bcc() * BOHR), elements=["Fe"])
    dft = DFT(18 * HARTREE, kpoints=(4, 4, 4), smearing="gaussian", sigma=0.1, tolerance=1e-8,
              functional="lda_pw", pseudopotentials={"Fe": espresso.pseudo(file)},
              spin_orbit=spin_orbit, magmoms={"Fe": moment}, constrain_moments=True,
              constraint_strength=2.0)  # fmt: skip
    result = dft.compute(system)
    print(f"\n{case[0]}: M {dft.last['magnetic_moments'].round(6).tolist()}, steps "
          f"{dft.last['constraint_steps']}, fields {dft.last['constraint_fields'].round(5).tolist()}")  # fmt: skip
    assert dft.last["magnetic_moments"].shape == (1, 3)
    np.testing.assert_allclose(dft.last["magnetic_moments"][0], target, atol=1e-4)
    assert dft.last["constraint_fields"].shape == (1, 3)
    assert dft.last["constraint_steps"] > 1
    assert abs(dft.last["constraint_energy"]) < 1e-5
    write(tmp_path / "held.xyz", result.attach(system))
    header = (tmp_path / "held.xyz").read_text().splitlines()[1]
    assert "magmoms:R:3" in header and "mforces:R:3" in header
    frame = read(tmp_path / "held.xyz")
    np.testing.assert_array_equal(frame["magmoms"], dft.last["magnetic_moments"])
    np.testing.assert_array_equal(frame["mforces"], dft.last["constraint_fields"])
