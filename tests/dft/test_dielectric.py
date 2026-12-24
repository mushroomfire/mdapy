# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The response to a homogeneous electric field by density-functional
perturbation theory: dH/dk against central differences of H(k), at Gamma
(where the derivative of the projectors of l = 1 is their slope at q = 0) and
off it; epsilon_inf and the Born effective charges against Quantum ESPRESSO's
ph.x 7.6 (epsil) run live on the same cell, pseudopotentials, cutoff and
mesh, SiC off its sites; the tensors turning with the cell and unchanged as
the atoms move together; atoms whose electrons are all of one spin, against
the dipole of the density; what it refuses."""

import math

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu, hamiltonians, public

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903


def applied(h, k, psi, miller):
    """H(k) psi of bands psi on the plane waves miller, whatever order the
    sphere of k keeps them in."""
    h.set_k(list(k))
    order = {tuple(m): i for i, m in enumerate(miller)}
    here = [order[tuple(m)] for m in h.miller]
    assert len(here) == len(miller)
    out = np.zeros_like(psi)
    out[:, here] = h.apply(np.ascontiguousarray(psi[:, here]))
    return out


@pytest.mark.parametrize("k", [(0.0, 0.0, 0.0), (0.13, -0.21, 0.37)])
def test_velocity_against_differences(k):
    h, a, *_ = hamiltonians.setup(list(k))
    miller = h.miller.copy()
    rng = np.random.default_rng(1)
    psi = rng.normal(size=(3, len(miller))) + 1j * rng.normal(size=(3, len(miller)))
    phi = rng.normal(size=(3, len(miller))) + 1j * rng.normal(size=(3, len(miller)))
    b = 2 * math.pi * np.linalg.inv(a).T  # rows
    step = 1e-5
    zero = int(np.flatnonzero((miller == 0).all(axis=1))[0])
    for d in range(3):
        h.set_k(list(k))
        velocity = h.apply_velocity(psi, d)
        # a step of k along d, in fractions of the reciprocal vectors
        shift = step * np.linalg.solve(b.T, np.eye(3)[d])
        ahead = applied(h, np.add(k, shift), psi, miller)
        behind = applied(h, np.subtract(k, shift), psi, miller)
        differences = (ahead - behind) / (2 * step)
        # the projectors' radial tables are cubic between their points, whose
        # slopes step there: differences across a point part by 1e-6
        mine, theirs = phi.conj() @ velocity.T, phi.conj() @ differences.T
        np.testing.assert_allclose(mine, theirs, atol=2e-6 * np.abs(mine).max())
        if not any(k):  # at Gamma, the plane wave G = 0: the slope of l = 1 at q = 0
            np.testing.assert_allclose(
                velocity[:, zero],
                differences[:, zero],
                atol=1e-5 * np.abs(velocity[:, zero]).max(),
            )


def silicon_carbide(shift=(0.0, 0.0, 0.0)):
    a = 4.36 / BOHR
    cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    positions = np.array([[0.0, 0.0, 0.0], [0.26, 0.23, 0.255]]) + np.asarray(shift)
    return cell, positions


TIGHT = dict(bands=8, energy_tolerance=1e-12, density_tolerance=1e-14, stress=False)


def test_against_ph():
    cell, positions = silicon_carbide()
    files = {"Si": espresso.pseudo("Si_std.upf"), "C": espresso.pseudo("C_std.upf")}
    pps = [read_upf(files["Si"]), read_upf(files["C"])]
    r = scf.run(cell, positions, [0, 1], pps, 15.0, kgrid=(3, 3, 3), offset=(0.5, 0.5, 0.5), dielectric=True,
                **TIGHT)  # fmt: skip
    assert r["converged"] and r["dielectric_converged"]
    # the whole mesh of three a side, without Gamma
    k = (np.indices((3, 3, 3)).reshape(3, -1).T + 0.5) / 3
    qe = espresso.run(cell, positions, ["Si", "C"], files, 15.0, k, np.full(len(k), 1 / len(k)),
                      conv_thr=1e-14, threads=8, extra="nbnd = 8",
                      phonon="epsil = .true., trans = .false., tr2_ph = 1e-18")  # fmt: skip
    np.testing.assert_allclose(r["dielectric"], qe["dielectric"], atol=5e-6)
    np.testing.assert_allclose(r["born_charges"], qe["born"], atol=5e-6)
    # polar: the charges of the two far from zero and of opposite signs
    assert np.trace(r["born_charges"][0]) / 3 > 2.0
    assert np.trace(r["born_charges"][1]) / 3 < -2.0


@pytest.mark.parametrize("functional", ["lda_pw", "pbe_pw"])
def test_spins_against_ph(functional):
    """Triplet CH2 in a box at a wave vector off Gamma and its opposite (a
    set that time reversal maps onto itself: at one alone ph.x keeps the
    imaginary part of its change of the density), two electrons more up than
    down, polar: epsilon and Z* with collinear spins. With GGA ph.x leaves out
    the gradient terms of its kernel where the density is below 1e-6, in the
    vacuum around the molecule: 1e-5 in epsilon and 1e-4 in Z*."""
    cell = np.diag([10.0, 9.5, 9.0])
    angstrom = 1 / BOHR
    c = np.array([5.0, 4.6, 4.4])
    h1 = c + 1.08 * angstrom * np.array(
        [np.sin(np.radians(67)), np.cos(np.radians(67)), 0.05]
    )
    h2 = c + 1.08 * angstrom * np.array(
        [-np.sin(np.radians(66)), np.cos(np.radians(66)), -0.04]
    )
    positions = np.array([c, h1, h2]) / np.diag(cell)
    files = {"C": espresso.pseudo("C_std.upf"), "H": espresso.pseudo("H_std.upf")}
    pps = [read_upf(files["C"]), read_upf(files["H"])]
    k = [[0.25, 0.25, 0.25], [-0.25, -0.25, -0.25]]
    r = scf.run(cell, positions, [0, 1, 1], pps, 25.0, kpoints=k, weights=[0.5, 0.5], smearing="gaussian", sigma=0.002,
                magmoms=[2.0, 0.0, 0.0], functional=functional, dielectric=True, **TIGHT)  # fmt: skip
    assert r["converged"] and r["dielectric_converged"]
    assert r["magnetization"] == pytest.approx(2.0, abs=1e-6)
    lda = functional == "lda_pw"
    qe = espresso.run(cell, positions, ["C", "H", "H"], files, 25.0, k, [0.5, 0.5], conv_thr=1e-14, threads=8,
                      magmoms=[2.0, 0.0, 0.0],
                      extra="nbnd = 8, tot_magnetization = 2" + (", input_dft = 'sla+pw'" if lda else ""),
                      phonon="epsil = .true., trans = .false., tr2_ph = 1e-18")  # fmt: skip
    np.testing.assert_allclose(
        r["dielectric"], qe["dielectric"], atol=2e-7 if lda else 2e-5
    )
    np.testing.assert_allclose(
        r["born_charges"], qe["born"], atol=2e-5 if lda else 2e-4
    )
    np.testing.assert_allclose(r["dielectric"], r["dielectric"].T, atol=1e-9)


def test_turned_and_moved():
    """epsilon and Z* turn with the cell, R eps R^T, and stay as all the atoms
    move by one vector."""
    cell, positions = silicon_carbide()
    pps = [
        read_upf(espresso.pseudo("Si_std.upf")),
        read_upf(espresso.pseudo("C_std.upf")),
    ]
    options = dict(kgrid=(2, 2, 2), offset=(0.5, 0.5, 0.5), dielectric=True, **TIGHT)
    r = scf.run(cell, positions, [0, 1], pps, 12.0, **options)
    angle = 0.4
    rotation = np.array([[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0],
                         [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.0, 0.0], [0.0, math.cos(0.3), -math.sin(0.3)],
                                                       [0.0, math.sin(0.3), math.cos(0.3)]])  # fmt: skip
    turned = scf.run(cell @ rotation.T, positions, [0, 1], pps, 12.0, **options)
    np.testing.assert_allclose(
        turned["dielectric"], rotation @ r["dielectric"] @ rotation.T, atol=1e-6
    )
    np.testing.assert_allclose(
        turned["born_charges"], rotation @ r["born_charges"] @ rotation.T, atol=1e-6
    )
    # by whole steps of the grid, which the potentials then follow exactly
    grid = np.asarray(r["grid"])
    moved = scf.run(
        cell, positions + np.array([3, -5, 7]) / grid, [0, 1], pps, 12.0, **options
    )
    np.testing.assert_allclose(moved["dielectric"], r["dielectric"], atol=1e-6)
    np.testing.assert_allclose(moved["born_charges"], r["born_charges"], atol=1e-6)


@pytest.mark.parametrize("kind", ["norm-conserving", "PAW"])
def test_a_spin_without_electrons(kind):
    """Three hydrogen atoms with parallel spins, far enough apart that no
    electron has the other spin: the Born charges against the slope of the
    dipole of the density as an atom moves, and the same with all spins down.
    The box is wide, since the dipole takes no density at its faces (4e-4 off
    at 24 bohr, 1.4e-2 at 16); the mean over the atoms, which the plane waves
    of the cutoff leave of the sum rule, is taken off the charges."""
    length = 24.0
    cell = np.eye(3) * length
    positions = np.array([[-2.3, -2.1, -0.2], [2.4, -1.5, 0.1], [-0.4, 2.6, -0.5]])
    paw = kind == "PAW"
    file = public.path("H.pbe-kjpaw_psl.1.0.0.UPF") if paw else espresso.pseudo("H_std.upf")  # fmt: skip
    pps = [read_upf(file)]

    def run(x, sign=1.0, **settings):
        return scf.run(cell, x / length + 0.5, [0, 0, 0], pps, 20.0, density_cutoff=160.0 if paw else None, kgrid=(1, 1, 1), smearing="gaussian",
                       sigma=0.002, magmoms=[sign] * 3, functional="lda_pw", **{**TIGHT, "bands": 6, **settings})  # fmt: skip

    up, down = run(positions, dielectric=True), run(positions, -1.0, dielectric=True)
    for r, sign in ((up, 1.0), (down, -1.0)):
        assert r["converged"] and r["dielectric_converged"]
        assert r["magnetization"] == pytest.approx(3.0 * sign, abs=1e-9)
    np.testing.assert_allclose(down["dielectric"], up["dielectric"], atol=1e-8)
    np.testing.assert_allclose(down["born_charges"], up["born_charges"], atol=1e-7)
    assert (np.diag(up["dielectric"]) > 1.01).all()

    def dipole(x):
        n = np.asarray(run(x)["density"]).sum(axis=0)
        r = np.stack(np.meshgrid(*(np.arange(m) * length / m for m in n.shape), indexing="ij"))  # fmt: skip
        moment = (n * (r - length / 2)).sum(axis=(1, 2, 3)) * length**3 / n.size
        return x.sum(axis=0) - moment

    charges = np.asarray(up["born_charges"])
    found = charges[0] - charges.mean(axis=0)
    slope = np.empty((3, 3))
    for axis in range(3):
        step = np.zeros((3, 3))
        step[0, axis] = 0.02
        slope[:, axis] = (dipole(positions + step) - dipole(positions - step)) / 0.04
    assert np.abs(slope).max() > 1e-3
    print(f"\n{kind}: charges to {np.abs(found - slope).max():.1e} of {np.abs(slope).max():.3f}, "
          f"down less up {np.abs(np.subtract(down['born_charges'], charges)).max():.1e}, "
          f"mean {np.abs(charges.mean(axis=0)).max():.1e}, eps {np.diag(up['dielectric'])}")  # fmt: skip
    np.testing.assert_allclose(found, slope, atol=1e-4)


def test_what_the_field_refuses():
    cell, positions = silicon_carbide()
    pps = [
        read_upf(espresso.pseudo("Si_std.upf")),
        read_upf(espresso.pseudo("C_std.upf")),
    ]
    with pytest.raises(ValueError, match="dielectric takes none of noncollinear spin"):
        scf.run(cell, positions, [0, 1], pps, 12.0, magmoms=[[0.0, 0.0, 0.5], [0.0, 0.0, 0.0]], dielectric=True,
                **TIGHT)  # fmt: skip
    with pytest.raises(ValueError, match="dielectric takes none of symmetry"):
        scf.run(
            cell, positions, [0, 1], pps, 12.0, symmetry=True, dielectric=True, **TIGHT
        )
    with pytest.raises(ValueError, match="dielectric takes none of gamma"):
        scf.run(
            cell, positions, [0, 1], pps, 12.0, gamma=True, dielectric=True, **TIGHT
        )
    with pytest.raises(ValueError, match="hse takes none of dielectric"):
        scf.run(
            cell,
            positions,
            [0, 1],
            pps,
            12.0,
            functional="hse",
            dielectric=True,
            **TIGHT,
        )
    # a metal: aluminium's bands are partly full
    al = read_upf(espresso.pseudo("Al_std.upf"))
    fcc = 0.5 * 4.05 / BOHR * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    with pytest.raises(ValueError, match="of an insulator"):
        scf.run(fcc, np.zeros((1, 3)), [0], [al], 12.0, kgrid=(4, 4, 4), smearing="gaussian", sigma=0.01,
                dielectric=True, bands=8, stress=False)  # fmt: skip


def test_the_electronic_structure():
    """ElectronicStructure.dielectric: the bands of the field of a symmetric
    mesh at its density on the whole mesh give what one run of the field
    without symmetry gives; zincblende alike along x, y and z."""
    import mdapy
    from mdapy.calculators import DFT
    from mdapy.errors import CalculationFailed, InvalidParameter
    from mdapy.properties.electronic import electronic_structure

    cell = 0.5 * 4.36 / BOHR * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    files = {"Si": espresso.pseudo("Si_std.upf"), "C": espresso.pseudo("C_std.upf")}
    system = mdapy.System(
        positions @ cell * BOHR, mdapy.Box(cell * BOHR), elements=["Si", "C"]
    )
    dft = DFT(
        12 * 27.211386245988,
        kpoints=(4, 4, 4),
        smearing="fixed",
        pseudopotentials=files,
        tolerance=1e-9,
    )
    structure = electronic_structure(system, dft)
    response = structure.dielectric(4)
    assert response.mesh.tolist() == [4, 4, 4]
    epsilon, born = response.epsilon, response.born_charges
    np.testing.assert_array_equal(system.with_columns(response)["born_charges"], born)
    np.testing.assert_allclose(epsilon, epsilon[0, 0] * np.eye(3), atol=1e-6)
    for z in born:
        np.testing.assert_allclose(z, z[0, 0] * np.eye(3), atol=1e-6)
    pps = [read_upf(files["Si"]), read_upf(files["C"])]
    r = scf.run(
        cell, positions, [0, 1], pps, 12.0, kgrid=(4, 4, 4), dielectric=True, **TIGHT
    )
    np.testing.assert_allclose(epsilon, r["dielectric"], atol=1e-5)
    np.testing.assert_allclose(born, r["born_charges"], atol=1e-5)
    # at the default tolerance the field is converged for the response
    loose = DFT(12 * 27.211386245988, kpoints=(4, 4, 4), smearing="fixed",
                pseudopotentials=files)  # fmt: skip
    again = electronic_structure(system, loose).dielectric(4)
    np.testing.assert_allclose(again.epsilon, r["dielectric"], atol=1e-6)
    np.testing.assert_allclose(again.born_charges, r["born_charges"], atol=1e-6)
    with pytest.raises(InvalidParameter, match="mesh"):
        structure.dielectric(0)
    al = mdapy.System(np.zeros((1, 3)), mdapy.Box(0.5 * 4.05 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])),
                      elements=["Al"])  # fmt: skip
    metal = DFT(12 * 27.211386245988, kpoints=(4, 4, 4), smearing="gaussian", sigma=0.2,
                pseudopotentials={"Al": espresso.pseudo("Al_std.upf")})  # fmt: skip
    with pytest.raises(CalculationFailed, match="metal"):
        electronic_structure(al, metal).dielectric(2)


def test_the_mesh_and_the_failures(monkeypatch):
    """The default mesh, at most 0.25 1/Å between neighbours, and how the
    failures of the run reach the caller."""
    import mdapy
    from mdapy.calculators import DFT
    from mdapy.errors import CalculationFailed, InvalidParameter
    from mdapy.properties.electronic import electronic_structure

    cell = 0.5 * 4.36 / BOHR * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    files = {"Si": espresso.pseudo("Si_std.upf"), "C": espresso.pseudo("C_std.upf")}
    system = mdapy.System(np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell * BOHR, mdapy.Box(cell * BOHR),
                          elements=["Si", "C"])  # fmt: skip
    dft = DFT(
        12 * 27.211386245988,
        kpoints=(2, 2, 2),
        smearing="fixed",
        pseudopotentials=files,
    )
    structure = electronic_structure(system, dft)
    seen = []

    def record(fixed, counts):
        seen.append(np.asarray(counts))
        return np.eye(3), np.zeros((2, 3, 3))

    with monkeypatch.context() as m:
        m.setattr(dft, "_dielectric", record)
        response = structure.dielectric()
    lengths = np.linalg.norm(2 * math.pi * np.linalg.inv(cell * BOHR).T, axis=1)
    count = int(np.ceil(lengths.max() / 0.25))  # the same along the three vectors
    assert response.mesh.tolist() == [count] * 3 == seen[0].tolist()
    assert not response.epsilon.flags.writeable

    def failing(**result):
        def run(*args, **kwargs):
            if "error" in result:
                raise ValueError(result["error"])
            return {"unconverged": np.array([0]), "dielectric_converged": True, "dielectric_residual": 0.0,
                    **result}  # fmt: skip

        return run

    for result, kind, words in [
        ({"error": "dielectric takes none of gamma yet"}, InvalidParameter, "gamma"),
        ({"unconverged": np.array([2])}, CalculationFailed, "2 bands did not converge"),
        ({"dielectric_converged": False, "dielectric_residual": 1e-3}, CalculationFailed, "did not converge"),
    ]:  # fmt: skip
        with monkeypatch.context() as m:
            m.setattr(scf, "run", failing(**result))
            with pytest.raises(kind, match=words):
                structure.dielectric(2)
