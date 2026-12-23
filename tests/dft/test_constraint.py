# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The constraint of the moments of the atoms. Without a GPU: the radii of
Quantum ESPRESSO's rule, the weights and their slopes, the points of the
spheres, which must not meet, and the force and the strain derivative of the
energy of the constraint against central differences of the moments of the
spheres moved with the atom and strained with the cell. With a GPU, against
pw.x 7.6 run live with constrained_magnetization = 'atomic' on the same
spheres: fcc nickel's moment, magnetization, energy and energy of the
constraint; iron's forces and virial against differences of the energy with
the constraint; the targets reached; dE/dt = -mu; the errors."""

import math

import numpy as np
import pytest

from mdapy.calculators._dft import constraint

BOHR = 0.529177210903
HARTREE = 27.211386245988


def test_the_radii_of_quantum_espresso():
    a = 6.0
    cell = np.diag([a, a, a])
    # two species: B nearer to A than A to A
    fractions = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.5, 0.5, 0.5]])
    radii = constraint.inner_radii(cell, fractions, [0, 1, 0])
    near = 0.3 * a  # A0 to B
    np.testing.assert_allclose(radii, 0.99 * 0.5 * near / 1.2)
    # one species alone: its nearest images
    radii = constraint.inner_radii(cell, fractions[:1], [0])
    np.testing.assert_allclose(radii, 0.99 * 0.5 * a / 1.2)


@pytest.mark.parametrize("shape", constraint.SHAPES)
def test_the_weights(shape):
    d = np.linspace(0.0, 2.0, 200001)
    w, slope = constraint.weight(d, 1.0, shape)
    assert (w[d <= 1.0] == 1.0).all() and (w[d >= 1.2] == 0.0).all()
    assert (np.diff(w) <= 0).all()
    inside = (d > 1.001) & (d < 1.199)
    np.testing.assert_allclose(
        slope[inside], np.gradient(w, d)[inside], rtol=1e-5, atol=1e-9
    )
    if shape == "smooth":  # no kinks at the two radii
        assert abs(slope[np.argmin(abs(d - 1.0))]) < 1e-12
        assert abs(slope[np.argmin(abs(d - 1.2))]) < 1e-12


def _field(cell, grid):
    """A magnetization varying over the cell, per bohr^3."""
    f = np.stack(np.meshgrid(*[np.arange(n) / n for n in grid], indexing="ij"), -1)
    return 0.3 + np.sin(2 * math.pi * f[..., 0]) * np.cos(
        2 * math.pi * (f[..., 1] + 2 * f[..., 2])
    )


@pytest.mark.parametrize("shape", constraint.SHAPES)
def test_the_spheres_and_their_terms(shape):
    cell = np.array([[7.0, 0.2, 0.0], [0.5, 6.5, 0.1], [0.3, 0.4, 8.0]])
    grid = (40, 36, 48)
    fractions = np.array([[0.1, 0.2, 0.3], [0.55, 0.6, 0.7]])
    radii = np.array([1.4, 1.2])
    volume = abs(np.linalg.det(cell))
    m = _field(cell, grid)
    found = constraint.spheres(cell, grid, fractions, radii, shape)
    assert found["offsets"][0] == 0 and found["offsets"][-1] == len(found["points"])
    # every point within the outer radius, with its weight
    for i in range(2):
        part = slice(found["offsets"][i], found["offsets"][i + 1])
        r = np.linalg.norm(found["vectors"][part], axis=1)
        assert r.max() < 1.2 * radii[i]
        np.testing.assert_allclose(
            found["weights"][part], constraint.weight(r, radii[i], shape)[0]
        )
    fields = np.array([0.7, -0.4])
    # the force of mu M as an atom moves, its sphere with it
    h = 1e-5
    expected = np.zeros((2, 3))
    for i in range(2):
        for a in range(3):
            moved = []
            for s in (1, -1):
                x = fractions.copy()
                x[i] += s * h * np.linalg.inv(cell)[a]
                moved.append(
                    constraint.moments(
                        constraint.spheres(cell, grid, x, radii, shape), m, volume
                    )
                )
            expected[i, a] = -fields[i] * (moved[0][i] - moved[1][i]) / (2 * h)
    np.testing.assert_allclose(
        constraint.forces(found, m, volume, fields), expected, atol=2e-6
    )
    # the derivative of sum mu M under a strain, the field moving with the cell
    out = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            e = np.zeros((3, 3))
            e[a, b] += 0.5 * h
            e[b, a] += 0.5 * h
            values = []
            for s in (1, -1):
                strained = cell @ (np.eye(3) + s * e)
                v = abs(np.linalg.det(strained))
                values.append(
                    fields
                    @ constraint.moments(
                        constraint.spheres(strained, grid, fractions, radii, shape),
                        m * volume / v,
                        v,
                    )
                )
            out[a, b] = (values[0] - values[1]) / (2 * h)
    np.testing.assert_allclose(
        constraint.strain_derivative(found, m, volume, fields), out, atol=2e-6
    )


def test_spheres_that_meet():
    cell = np.diag([6.0, 6.0, 6.0])
    with pytest.raises(ValueError, match="spheres of two atoms meet"):
        constraint.spheres(
            cell, (30, 30, 30), [[0, 0, 0], [0.3, 0, 0]], [1.5, 1.5], "smooth"
        )
    with pytest.raises(ValueError, match="meets its own periodic image"):
        constraint.spheres(cell, (30, 30, 30), [[0, 0, 0]], [2.6], "smooth")


# -- with a GPU ---------------------------------------------------------------

TIGHT = dict(
    density_tolerance=1e-13, energy_tolerance=1e-12, functional="pbe_pw", symmetry=False
)


def test_nickel_against_quantum_espresso():
    from mdapy.calculators._dft import scf
    from mdapy.calculators._dft.upf import read_upf

    from dft import espresso, gpu

    gpu.device()
    file = espresso.pseudo("Ni_std.upf")
    pp = read_upf(file)
    h = 3.52 / 2 / BOHR
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    fractions = np.zeros((1, 3))
    kpoints = np.stack(np.meshgrid(*[[0.0, 0.5]] * 3, indexing="ij"), -1).reshape(-1, 3)
    weights = np.full(8, 1 / 8)
    # pw.x holds the moment at starting_magnetization times the valence: 5.4,
    # far above nickel's own 0.6
    target, strength = 0.3 * pp.valence, 0.5  # Bohr magnetons, Ry
    qe = espresso.run(cell, fractions, ["Ni"], {"Ni": file}, 20.0, kpoints, weights, "gaussian", 0.01,
                      conv_thr=1e-12, magmoms=[target], beta=0.3, maxstep=300,
                      extra=f'constrained_magnetization = "atomic", lambda = {strength}')  # fmt: skip
    lines = [x for x in qe["text"].splitlines() if "magn=" in x and "constr=" in x]
    theirs_m = float(lines[-1].split("magn=")[1].split()[0])
    theirs_ep = (
        float(
            [x for x in qe["text"].splitlines() if "constraint energy (Ry)" in x][
                -1
            ].split()[-1]
        )
        / 2
    )
    radius = float(
        [x for x in qe["text"].splitlines() if "new r_m" in x][-1].split()[6]
    )
    r = scf.run(cell, fractions, [0], [pp], 20.0, kpoints=kpoints, weights=weights,
                smearing="gaussian", sigma=0.01, magmoms=np.array([target]), grid=qe["grid"],
                beta=0.3, constraint=dict(targets=[target], strength=strength / 2, shape="linear"),
                **TIGHT)  # fmt: skip
    assert r["converged"]
    gamma = espresso.rounded_gamma(r, cell, fractions, [0], [pp], 4 * 20.0)
    ks = r["energy"] - r["constraint_energy"]
    print(f"\nNi held at {target} muB: M = {r['constraint_moments'][0]:.6f} (QE {theirs_m}), "
          f"E_p = {r['constraint_energy']:.8f} Ha (QE {theirs_ep:.8f}), "
          f"E_KS - QE = {ks + gamma - qe['energy']:.1e} Ha")  # fmt: skip
    assert r["constraint_radii"][0] == pytest.approx(radius, abs=1e-4)
    assert r["constraint_moments"][0] == pytest.approx(theirs_m, abs=1e-4)
    assert r["magnetization"] == pytest.approx(qe["magnetization"], abs=1e-5)
    # pw.x's total energy leaves out that of the constraint. The two parts
    # are of first order in what is left of the fields, the moment known to
    # about 1e-6 (on V100s of Triton: E_KS 8.2e-7 below pw.x's and E_p 8.4e-7
    # above, or on another node E_p 1.3e-6 below), their sum of second order
    assert r["constraint_energy"] == pytest.approx(theirs_ep, abs=2e-6)
    assert ks + gamma + r["constraint_energy"] == pytest.approx(
        qe["energy"] + theirs_ep, abs=1e-7
    )
    # the field from the moment and the energy
    off = r["constraint_moments"][0] - target
    assert r["constraint_fields"][0] == pytest.approx(2 * strength / 2 * off, rel=1e-3)


def _iron():
    """Two atoms of bcc iron, one moved off its site."""
    a = 2.83 / BOHR
    cell = np.diag([a, a, a])
    fractions = np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.51]])
    return cell, fractions


def test_iron_forces_and_virial_against_differences():
    from mdapy.calculators._dft import scf
    from mdapy.calculators._dft.upf import read_upf

    from dft import espresso, gpu

    gpu.device()
    pp = read_upf(espresso.pseudo("Fe_std.upf"))
    cell, fractions = _iron()
    # the spheres of the cell at rest, kept as the atoms move and the cell strains
    radii = constraint.inner_radii(cell, fractions, [0, 0])
    # held below and above their own moments
    options = dict(kinds=[0, 0], pseudos=[pp], cutoff=16.0, kgrid=(2, 2, 2), smearing="gaussian",
                   sigma=0.01, magmoms=np.array([1.3, 3.1]), beta=0.3,
                   constraint=dict(targets=[1.3, 3.1], strength=0.05, radii=radii), **TIGHT)  # fmt: skip
    with pytest.raises(ValueError, match="needs spin"):
        scf.run(cell, fractions, **dict(options, magmoms=None))
    with pytest.raises(ValueError, match="a target, a multiplier and a radius"):
        scf.run(
            cell,
            fractions,
            **dict(options, constraint=dict(targets=[1.3], strength=0.05)),
        )
    r = scf.run(cell, fractions, **options)
    assert r["converged"]
    fields = r["constraint_fields"]
    print(
        f"\nFe held at 1.3 and 3.1: M = {r['constraint_moments']}, mu = {fields} Ha/muB"
    )
    assert (abs(fields) > 1e-3).all()  # the constraint pulls both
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
        assert r["strain_derivative"][a, b] == pytest.approx(fd, abs=2e-7)


def test_the_targets_reached_and_their_field(monkeypatch, tmp_path):
    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.errors import CalculationFailed, InvalidParameter
    from mdapy.io import read, write

    from dft import espresso, gpu

    gpu.device()
    a = 2.83
    system = System(
        np.array([[0.0, 0.0, 0.0], [1.47, 1.39, 1.44]]), Box(a), elements=["Fe", "Fe"]
    )
    options = dict(kpoints=(3, 3, 3), smearing="gaussian", sigma=0.1, tolerance=1e-8,
                   pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")}, symmetry=False)  # fmt: skip

    def held(targets):
        dft = DFT(1000.0, **options, magmoms=list(targets), constrain_moments=True,
                  constraint_strength=2.0)  # fmt: skip
        result = dft.compute(system)
        return dft, result

    dft, result = held([1.8, 2.4])
    np.testing.assert_allclose(dft.last["magnetic_moments"], [1.8, 2.4], atol=1e-4)
    assert dft.last["constraint_steps"] > 1
    # the energy of the constraint vanishes as the moments reach the targets
    assert abs(dft.last["constraint_energy"]) < 1e-5
    mu = dft.last["constraint_fields"]
    # dE/dt = -mu, eV per Bohr magneton
    h = 0.01
    e = [held([1.8 + s * h, 2.4])[1].energy for s in (1, -1)]
    print(f"\ndE/dt_1 {(e[0] - e[1]) / (2 * h):.5f}, -mu_1 {-mu[0]:.5f} eV/muB")
    assert (e[0] - e[1]) / (2 * h) == pytest.approx(-mu[0], abs=2e-3)
    # the label, through a file: the moments and the force on each
    write(tmp_path / "held.xyz", result.attach(system))
    frame = read(tmp_path / "held.xyz")
    np.testing.assert_array_equal(frame["magmoms"], dft.last["magnetic_moments"])
    np.testing.assert_array_equal(frame["mforces"], mu)
    np.testing.assert_array_equal(frame["forces"], result.forces)
    assert frame.info["energy"] == result.energy
    assert frame.info["fermi"] == dft.last["fermi"]
    assert frame.info["constraint_energy"] == dft.last["constraint_energy"]
    # and the spheres of the constraint: the same from the record
    record = frame.info["dft"]
    assert record["constraint_radii"] == {
        "Fe": pytest.approx(dft.last["constraint_radii"][0], rel=1e-12)
    }
    assert record["constraint_inner_radii"] == {
        "Fe": pytest.approx(
            dft.last["constraint_radii"][0] / constraint.OUTER, rel=1e-12
        )
    }
    # magmoms are those of the smooth spheres of the constraint, and the
    # moments of the spheres of moment_radius go beside them
    assert record["moments"]["magmoms"] == "constraint"
    assert record["energy_less_constraint"] is False
    np.testing.assert_array_equal(frame["sphere_moment"], dft.last["sphere_moments"])
    assert (
        np.abs(dft.last["sphere_moments"] - dft.last["magnetic_moments"]).max() > 1e-3
    )
    assert record["arguments"]["moment_radius"] is None
    again = DFT(pseudopotentials=options["pseudopotentials"], **record["arguments"])
    assert again.compute(frame).energy == pytest.approx(result.energy, abs=1e-6)
    np.testing.assert_array_equal(
        again.last["constraint_radii"], dft.last["constraint_radii"]
    )
    # the penalty alone, in spheres of a radius given: the moments short of
    # their targets, by the field over twice the strength
    dft = DFT(1000.0, **options, magmoms=[1.8, 2.4], constrain_moments="penalty",
              constraint_strength=2.0, moment_radius=1.1)  # fmt: skip
    labels = dft.compute(system)
    np.testing.assert_allclose(dft.last["constraint_radii"], [1.1, 1.1], rtol=1e-12)
    assert labels.info["dft"]["constraint_radii"] == {"Fe": pytest.approx(1.1)}
    assert labels.info["dft"]["arguments"]["moment_radius"] == 1.1
    assert labels.info["dft"]["energy_less_constraint"] is True
    assert dft.last["constraint_steps"] == 1
    off = dft.last["magnetic_moments"] - np.array([1.8, 2.4])
    assert (np.abs(off) > 1e-3).all()
    np.testing.assert_allclose(dft.last["constraint_fields"], 2 * 2.0 * off, rtol=1e-3)
    # its label is that of the moments it reaches: the energy without the
    # constraint's, the forces on atoms and moments as with the same moments
    # held exactly
    frame = labels.attach(system)
    np.testing.assert_array_equal(frame["magmoms"], dft.last["magnetic_moments"])
    np.testing.assert_array_equal(frame["mforces"], dft.last["constraint_fields"])
    assert dft.last["constraint_energy"] > 1e-4
    assert frame.info["energy"] == labels.energy - dft.last["constraint_energy"]
    exact = DFT(1000.0, **options, magmoms=dft.last["magnetic_moments"],
                constrain_moments=True, constraint_strength=2.0, moment_radius=1.1)  # fmt: skip
    same = exact.compute(system)
    print(f"penalty less exact: energy {frame.info['energy'] - same.energy:.1e} eV, forces "
          f"{np.abs(labels.forces - same.forces).max():.1e} eV/A, on the moments "
          f"{np.abs(frame['mforces'] - exact.last['constraint_fields']).max():.1e} eV/muB")  # fmt: skip
    assert frame.info["energy"] == pytest.approx(same.energy, abs=2e-4)
    np.testing.assert_allclose(labels.forces, same.forces, atol=2e-3)
    np.testing.assert_allclose(
        frame["mforces"], exact.last["constraint_fields"], atol=2e-3
    )
    with pytest.raises(InvalidParameter, match="give magmoms"):
        DFT(1000.0, **options, constrain_moments=True).compute(system)
    with pytest.raises(InvalidParameter, match="constrain_moments must be"):
        DFT(1000.0, **options, constrain_moments="sometimes")
    with pytest.raises(InvalidParameter, match="constraint_strength must be positive"):
        DFT(1000.0, **options, constrain_moments=True, constraint_strength=0.0)
    from mdapy.calculators._dft import calculator

    monkeypatch.setattr(calculator, "_CONSTRAINT_STEPS", 2)
    with pytest.raises(
        CalculationFailed, match="did not reach their targets in 2 steps"
    ):
        held([1.7, 2.5])
