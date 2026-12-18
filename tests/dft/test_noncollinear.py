# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Noncollinear spin on the GPU. Without spin-orbit the energy does not depend
on the direction of the magnetization: moments tilted together give the
collinear energy, forces, stress and eigenvalues, in LDA and in PBE (whose
sign of |m| follows the axis of the first moments). Against Quantum ESPRESSO
run live with noncolin: tilted iron, and three atoms of chromium on a
triangular lattice with moments at 120 degrees, breathing so that the forces
are not zero, a state that the symmetry keeps (energy, forces, stress,
eigenvalues, moments); its stress against differences of the energy. The
calculator: moments as vectors, what it refuses."""

import io

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
TIGHT = dict(energy_tolerance=1e-11, density_tolerance=1e-12, symmetry=False)
THETA, PHI = np.radians(40.0), np.radians(30.0)
AXIS = np.array(
    [np.sin(THETA) * np.cos(PHI), np.sin(THETA) * np.sin(PHI), np.cos(THETA)]
)


def iron_pair():
    """Two atoms of bcc iron in the cubic cell, one moved off its site."""
    a = 2.83 / BOHR
    return np.eye(3) * a, np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.51]])


def kmesh(n):
    k = np.stack(np.meshgrid(*[np.arange(n) / n] * 3, indexing="ij"), -1).reshape(-1, 3)
    return k, np.full(len(k), 1.0 / len(k))


@pytest.mark.parametrize("functional", ["lda_pw", "pbe_pw"])
def test_tilted_moments_are_collinear(functional):
    pp = read_upf(espresso.pseudo("Fe_std.upf"))
    cell, x = iron_pair()
    k, w = kmesh(2)
    # tighter than TIGHT: the strain derivatives of the two fields apart by
    # 1.4e-6 at it, 5e-8 at this
    o = dict(kinds=[0, 0], pseudos=[pp], cutoff=18.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.02,
             functional=functional, beta=0.3, **{**TIGHT, "energy_tolerance": 1e-13,
             "density_tolerance": 1e-14})  # fmt: skip
    col = scf.run(cell, x, magmoms=[2.5, 2.5], **o)
    tilted = scf.run(cell, x, magmoms=[2.5 * AXIS, 2.5 * AXIS], **o)
    assert col["converged"] and tilted["converged"]
    print(f"\n{functional}: E {tilted['energy'] - col['energy']:.1e} Ha, "
          f"|M| {np.linalg.norm(tilted['magnetization']) - col['magnetization']:.1e}, "
          f"steps {len(col['energies'])} and {len(tilted['energies'])}")  # fmt: skip
    assert tilted["energy"] == pytest.approx(col["energy"], abs=1e-9)
    # the magnetization along the first moments
    m = tilted["magnetization"]
    assert np.linalg.norm(m) == pytest.approx(col["magnetization"], abs=1e-5)
    assert np.cross(m, AXIS) == pytest.approx(np.zeros(3), abs=1e-5)
    # an integral of |m| over the grid, to the convergence of the field
    assert tilted["absolute_magnetization"] == pytest.approx(
        col["absolute_magnetization"], abs=1e-5
    )
    # to the convergence of the two fields
    np.testing.assert_allclose(tilted["forces"], col["forces"], atol=5e-7)
    np.testing.assert_allclose(
        tilted["strain_derivative"], col["strain_derivative"], atol=5e-7
    )
    # each spinor level a level of one of the two spins
    up_down = np.sort(
        np.concatenate([col["eigenvalues"][0], col["eigenvalues"][1]], axis=1), axis=1
    )
    occupied = int(
        np.sum(col["occupations"][0, 0] > 1e-6)
        + np.sum(col["occupations"][1, 0] > 1e-6)
    )
    np.testing.assert_allclose(
        tilted["eigenvalues"][:, :occupied], up_down[:, :occupied], atol=1e-7
    )
    # the density along m is that of the collinear spins, to the convergence
    size = np.linalg.norm(tilted["density"][1:], axis=0)
    np.testing.assert_allclose(
        tilted["density"][0], col["density"].sum(axis=0), rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        size, np.abs(col["density"][0] - col["density"][1]), rtol=0, atol=1e-6
    )


def test_tilted_iron_against_pw():
    file = espresso.pseudo("Fe_std.upf")
    pp = read_upf(file)
    b = 2.83 / 2 / BOHR
    cell = np.array([[-b, b, b], [b, -b, b], [b, b, -b]])
    k, w = kmesh(4)
    qe = espresso.run(cell, np.zeros((1, 3)), ["Fe"], {"Fe": file}, 20.0, k, w, "gaussian", 0.02,
                      conv_thr=1e-12, magmoms=[2.5 * AXIS], beta=0.3, maxstep=200,
                      extra=", input_dft = 'sla+pw'")  # fmt: skip
    r = scf.run(cell, np.zeros((1, 3)), [0], [pp], 20.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.02,
                magmoms=[2.5 * AXIS], functional="lda_pw", grid=qe["grid"], beta=0.3, **TIGHT)  # fmt: skip
    assert r["converged"]
    print(
        f"\nFe tilted: E - QE {r['energy'] - qe['energy']:.1e} Ha, M {r['magnetization']}, QE {qe['magnetization']}"
    )
    assert r["energy"] == pytest.approx(qe["energy"], abs=1e-7)
    # the size alone: without spin-orbit pw.x lets the direction drift
    assert np.linalg.norm(r["magnetization"]) == pytest.approx(
        np.linalg.norm(qe["magnetization"]), abs=1e-5
    )
    assert r["absolute_magnetization"] == pytest.approx(
        qe["absolute_magnetization"], abs=1e-5
    )
    assert r["fermi"] == pytest.approx(qe["fermi"], abs=1e-6)


def triangle(moved=None):
    """Three Cr on a triangular lattice 3.2 A apart (at 2.6 A they lose their
    moments), a sqrt(3) x sqrt(3) cell, moments of 3 Bohr magnetons at 0, 120
    and 240 degrees in the plane."""
    d, c = 3.2 / BOHR, 3.0 / BOHR
    s3 = np.sqrt(3.0)
    cell = np.array([[s3 * d, 0, 0], [s3 * d / 2, 1.5 * d, 0], [0, 0, c]])
    x = np.array([[0, 0, 0], [1 / 3, 1 / 3, 0], [2 / 3, 2 / 3, 0]])
    if moved is not None:
        x = x + moved
    m = 3.0 * np.array([[np.cos(t), np.sin(t), 0.0] for t in np.radians([0, 120, 240])])
    return cell, x, m


def test_the_calculator_with_vectors():
    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.errors import InvalidParameter

    iron = System(np.zeros((1, 3)), Box(np.array([[-1.415, 1.415, 1.415], [1.415, -1.415, 1.415],
                                                  [1.415, 1.415, -1.415]])), elements=["Fe"])  # fmt: skip
    options = dict(kpoints=(3, 3, 3), smearing="gaussian", sigma=0.1, tolerance=1e-7,
                   pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")})  # fmt: skip
    moment = np.array([0.0, 1.5, 2.0])
    log = io.StringIO()
    dft = DFT(600.0, **options, magmoms={"Fe": moment}, log=log)
    result = dft.compute(iron, ("energy", "forces", "virial"))
    last = dft.last
    assert "noncollinear spins" in log.getvalue()
    assert last["magnetization"].shape == (3,) and last["magnetic_moments"].shape == (
        1,
        3,
    )
    # along the moment it started with, as large as the collinear one
    direction = moment / np.linalg.norm(moment)
    assert np.cross(last["magnetization"], direction) == pytest.approx(
        np.zeros(3), abs=1e-5
    )
    collinear = DFT(600.0, **options, magmoms={"Fe": 2.5})
    energy = collinear.compute(iron).energy
    assert result.energy == pytest.approx(energy, abs=1e-5)
    assert np.linalg.norm(last["magnetization"]) == pytest.approx(
        collinear.last["magnetization"], abs=1e-4
    )
    assert np.linalg.norm(last["magnetic_moments"][0]) == pytest.approx(
        collinear.last["magnetic_moments"][0], abs=1e-4
    )
    assert list(result.info["magnetization"]) == pytest.approx(
        list(last["magnetization"])
    )
    assert last["provenance"]["spins"] == 4 and not last["moments_lost"]
    # a number among vectors is along z; one vector per atom
    DFT(600.0, **options, magmoms=[moment]).compute(iron)
    with pytest.raises(InvalidParameter, match="a number or a 3-vector"):
        DFT(600.0, **options, magmoms={"Fe": (1.0, 2.0)}).compute(iron)


def test_what_noncollinear_spin_refuses():
    pp = read_upf(espresso.pseudo("Fe_std.upf"))
    cell, x = iron_pair()
    with pytest.raises(ValueError, match="noncollinear spin takes none of gamma"):
        scf.run(cell, x, [0, 0], [pp], 15.0, kgrid=(1, 1, 1), smearing="gaussian", sigma=0.02,
                magmoms=[[0.0, 0.0, 2.0], [0.0, 2.0, 0.0]], gamma=True)  # fmt: skip
    # no axis of the sign of |m| without moments
    assert scf._parallel_axis(4, np.zeros((2, 3))) is None


@pytest.mark.parametrize("kind", ["norm-conserving", "paw"])
def test_adaptive_damping_reaches_the_ground_state(kind):
    """Spinors of the triangle of chromium, its moments turning from atom to
    atom, and of two atoms of PAW iron of pslibrary along a skew axis, whose
    occupations come along with the density: adaptive damping ends where the
    fixed damping does, every step taken after fewer than five trials lower in
    energy or in residual than the one it came from."""
    if kind == "paw":
        pp = read_upf(espresso.pseudo("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"))
        cell, x = np.eye(3) * 2.87 / BOHR, np.array([[0.0, 0.0, 0.0], [0.51, 0.5, 0.5]])
        k, w = kmesh(2)
        args = (cell, x, [0, 0], [pp], 15.0)
        common = dict(
            magmoms=[2.5 * AXIS, 2.5 * AXIS], density_cutoff=120.0, functional="pbe_pw"
        )
    else:
        pp = read_upf(espresso.pseudo("Cr_std.upf"))
        cell, x, m = triangle()
        k, w = kmesh(2)
        args = (cell, x, [0, 0, 0], [pp], 25.0)
        common = dict(magmoms=m, functional="lda_pw")
    common.update(
        kpoints=k,
        weights=w,
        smearing="gaussian",
        sigma=0.02,
        beta=0.3,
        max_iterations=250,
        **TIGHT,
    )
    fixed = scf.run(*args, **common)
    adaptive = scf.run(*args, adaptive_damping=True, **common)
    assert fixed["converged"] and adaptive["converged"]
    print(f"\n{kind}: E {adaptive['energy'] - fixed['energy']:.1e}, steps {len(fixed['energies'])} and "
          f"{len(adaptive['energies'])}, taken {int(np.sum(adaptive['accepted']))}")  # fmt: skip
    assert adaptive["energy"] == pytest.approx(fixed["energy"], abs=1e-8)
    # the absolute magnetization: the net one of the triangle, near zero, moves
    # along the soft modes of the angles where both stop
    assert adaptive["absolute_magnetization"] == pytest.approx(
        fixed["absolute_magnetization"], abs=1e-5
    )
    taken = np.flatnonzero(adaptive["accepted"])
    out, acc = np.asarray(adaptive["output_energies"]), np.asarray(adaptive["accuracy"])
    for before, after in zip(taken[:-1], taken[1:]):
        # the sixth trial of a step is taken whatever it gives
        if after - before > 5:
            continue
        assert out[after] < out[before] or acc[after] < acc[before], (before, after)


def test_the_triangle_against_pw():
    # moments that turn from atom to atom, the triangle breathing (forces);
    # LDA, at a cutoff where the core charge of Cr_std leaves no density below
    # zero (at 15 hartree the energy jumps as the atoms move)
    file = espresso.pseudo("Cr_std.upf")
    pp = read_upf(file)
    cell, x, m = triangle()
    x = x + 0.05 * breathing(cell) @ np.linalg.inv(cell)
    k, w = kmesh(2)
    qe = espresso.run(cell, x, ["Cr"] * 3, {"Cr": file}, 25.0, k, w, "gaussian", 0.02, conv_thr=1e-11,
                      magmoms=m, beta=0.3, maxstep=200, threads=12, extra=", input_dft = 'sla+pw'")  # fmt: skip
    r = scf.run(cell, x, [0, 0, 0], [pp], 25.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.02,
                magmoms=m, functional="lda_pw", grid=qe["grid"], beta=0.3, max_iterations=200,
                **TIGHT)  # fmt: skip
    assert r["converged"]
    moments = _moments(r, cell, x)
    angles = [np.degrees(np.arccos(moments[i] @ moments[j] / np.linalg.norm(moments[i]) / np.linalg.norm(moments[j])))
              for i, j in ((0, 1), (1, 2), (2, 0))]  # fmt: skip
    stress = -r["strain_derivative"] / abs(np.linalg.det(cell))
    print(f"\nCr3 at 120: E - QE {r['energy'] - qe['energy']:.1e} Ha, forces "
          f"{np.abs(r['forces'] - qe['forces']).max():.1e}, stress {np.abs(stress - qe['stress']).max():.1e}, "
          f"abs {r['absolute_magnetization']:.6f} QE {qe['absolute_magnetization']:.6f}, angles {angles}")  # fmt: skip
    assert r["energy"] == pytest.approx(qe["energy"], abs=1e-7)
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=2e-7)
    np.testing.assert_allclose(stress, qe["stress"], atol=1e-8)
    assert r["absolute_magnetization"] == pytest.approx(
        qe["absolute_magnetization"], abs=1e-4
    )
    np.testing.assert_allclose(
        r["eigenvalues"][:, :40], np.sort(qe["eigenvalues"], axis=1)[:, :40], atol=2e-6
    )
    assert np.linalg.norm(r["magnetization"]) < 1e-4  # the three cancel
    assert angles == pytest.approx([120.0] * 3, abs=0.1)


def test_first_bands_of_every_kind():
    # the bands of the first step from the orbitals of the atoms, up and down
    # along the moment of each, are those from random functions: the orbitals
    # alone lacked a kind of band below the Fermi level, which only the
    # rounding of many more iterations found
    pp = read_upf(espresso.pseudo("Cr_std.upf"))
    cell, x, m = triangle()
    k, w = kmesh(2)
    bands = {}
    for atomic, first in ((True, 1e-4), (False, 1e-6)):
        r = scf.run(cell, x, [0, 0, 0], [pp], 18.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.004,
                    magmoms=m, functional="lda_pw", max_iterations=1, first_tolerance=first,
                    davidson_iterations=300, stress=False, symmetry=False, atomic_start=atomic)  # fmt: skip
        bands[atomic] = np.asarray(r["eigenvalues"])
        fermi = r["fermi"]
    occupied = int((bands[False] < fermi).sum(axis=1).max())
    print(f"\n{occupied} bands, largest difference "
          f"{np.abs(bands[True] - bands[False])[:, :occupied].max():.1e} Ha")  # fmt: skip
    np.testing.assert_allclose(
        bands[True][:, :occupied], bands[False][:, :occupied], atol=1e-6
    )


def _moments(r, cell, x):
    from mdapy.calculators._dft import moments

    radius = moments.default_radius(cell * BOHR, x @ cell * BOHR)
    return np.stack(
        [
            moments.magnetic_moments(
                r["density"][c] / BOHR**3, cell * BOHR, x @ cell * BOHR, radius
            )
            for c in (1, 2, 3)
        ],
        axis=1,
    )


def breathing(cell):
    """Unit vectors (3, 3) from each atom of triangle() toward the centre of
    its up triangle, the C3 axis that keeps the 120-degree state: A (0, 0), B
    and the image of C at (0, d) around it."""
    a, b, c = (
        np.array(p) @ cell for p in ([0, 0, 0], [1 / 3, 1 / 3, 0], [-1 / 3, 2 / 3, 0])
    )
    centre = (a + b + c) / 3
    u = np.array([centre - a, centre - b, centre - c])
    return u / np.linalg.norm(u, axis=1)[:, None]


@pytest.mark.parametrize("cutoff", [20.0, 25.0])
def test_the_triangle_converges_in_pbe(cutoff):
    # the gradient correction of exchange of the multi-collinear approach is
    # smooth where m vanishes between the atoms: the field of PBE converges
    # as tightly as that of LDA, the moments at 120 degrees. The gradients of
    # (n +- |m|) / 2 have a kink there, at which pw.x stalls (5e-8 Ry after
    # 67 steps at 20 hartree)
    pp = read_upf(espresso.pseudo("Cr_std.upf"))
    cell, x, m = triangle()
    x = x + 0.05 * breathing(cell) @ np.linalg.inv(cell)
    k, w = kmesh(2)
    r = scf.run(cell, x, [0, 0, 0], [pp], cutoff, kpoints=k, weights=w, smearing="gaussian", sigma=0.02,
                magmoms=m, functional="pbe_pw", beta=0.3, max_iterations=100, **TIGHT)  # fmt: skip
    moments = _moments(r, cell, x)
    angles = [np.degrees(np.arccos(moments[i] @ moments[j] / np.linalg.norm(moments[i]) / np.linalg.norm(moments[j])))
              for i, j in ((0, 1), (1, 2), (2, 0))]  # fmt: skip
    print(f"\nCr3 at 120 in PBE, {cutoff} hartree: {len(r['energies'])} steps, angles {np.array(angles)}, "
          f"|M| {np.linalg.norm(moments, axis=1)}")  # fmt: skip
    assert r["converged"]
    assert angles == pytest.approx([120.0] * 3, abs=0.1)


def test_stress_against_differences():
    # strained as the breathing triangle keeps its 120-degree state
    pp = read_upf(espresso.pseudo("Cr_std.upf"))
    cell, x, m = triangle()
    x = x + 0.05 * breathing(cell) @ np.linalg.inv(cell)
    k, w = kmesh(2)
    options = dict(kinds=[0, 0, 0], pseudos=[pp], cutoff=25.0, kpoints=k, weights=w, smearing="gaussian",
                   sigma=0.02, magmoms=m, functional="lda_pw", beta=0.3, max_iterations=200, **TIGHT)  # fmt: skip
    # the strain derivative is of first order in the residual of the field:
    # converged tighter, and with the symmetry that holds the moments at 120
    # degrees (a density tolerance of 1e-12 left it 2e-6 off)
    r = scf.run(
        cell,
        x,
        **dict(options, energy_tolerance=1e-14, density_tolerance=1e-16, symmetry=True),
    )
    assert r["converged"] and r["operations"] > 1
    for e in (np.diag([1.0, 1.0, 0.0]), np.diag([0.0, 0.0, 1.0])):
        energies = []
        for s in (1, -1):
            q = scf.run(cell @ (np.eye(3) + s * 0.5e-4 * e), x, **options, grid=r["grid"], stress=False,
                        basis_cell=cell)  # fmt: skip
            assert q["converged"]
            energies.append(q["energy"])
        fd = (energies[0] - energies[1]) / 1e-4
        exact = float(np.sum(r["strain_derivative"] * e))
        print(f"dE/de {np.diag(e)}: {exact:.8f}, differences {fd:.8f}")
        assert exact == pytest.approx(fd, abs=5e-7)
