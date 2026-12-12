# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Spin-orbit coupling with fully relativistic ultrasoft and PAW datasets of
pslibrary 1.0.0 (rel-pbe, made by ld1.x of Quantum ESPRESSO 7.6 from the
inputs of pslibrary's job files, $fct rel-pbe and $nrel 2, as the
scalar-relativistic Pt.pbe-n ones with $nrel 1): the
overlaps on spinors F (q x 1) F, the strengths D0 + F M F of the potential
and the field over the augmentation charges, the occupations of F P, and of
PAW the magnetization of the small components. Against Quantum ESPRESSO's
pw.x 7.6 (lspinorb) run live on the same cells: platinum without magnetism
(energy, forces, stress, levels in Kramers pairs) and tetragonal iron
magnetized along z and along x (energy, magnetization, the energy of
magnetic anisotropy), with LDA and with PBE, whose gradient correction
takes a smooth sign of m along the moments where pw.x's jumps; the moment
of PBE against the grid. The forces and the strain
derivative against central differences of the energy, magnetized too; the
symmetry of the magnetic group, the first steps in single precision and
scalar-relativistic datasets with spin-orbit against the fields they give
without it."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
TIGHT = dict(
    symmetry=False,
    energy_tolerance=1e-11,
    density_tolerance=1e-13,
    beta=0.3,
    max_iterations=300,
)
KINDS = ["ultrasoft", "paw"]
PLATINUM = {
    "ultrasoft": "pslibrary/Pt.rel-pbe-n-rrkjus_psl.1.0.0.UPF",
    "paw": "pslibrary/Pt.rel-pbe-n-kjpaw_psl.1.0.0.UPF",
}
IRON = {
    "ultrasoft": "pslibrary/Fe.rel-pbe-n-rrkjus_psl.1.0.0.UPF",
    "paw": "pslibrary/Fe.rel-pbe-n-kjpaw_psl.1.0.0.UPF",
}
SCALAR_PLATINUM = {
    "ultrasoft": "pslibrary/Pt.pbe-n-rrkjus_psl.1.0.0.UPF",
    "paw": "pslibrary/Pt.pbe-n-kjpaw_psl.1.0.0.UPF",
}
CUTOFF, DUAL = 15.0, 8.0  # hartree, and the density's cutoff over it


def platinum():
    """Two atoms of platinum in a sheared cell, one off its site, and the
    k-points of a shifted 2 x 2 x 1 mesh with their opposites."""
    a = 3.92 / BOHR
    shear = np.array([[1.0, 0.02, 0.0], [0.0, 1.0, -0.01], [0.0, 0.0, 1.0]])
    fcc = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float) @ shear
    cell = np.vstack([fcc[0], fcc[1], 2 * fcc[2]])
    positions = np.array([[0.0, 0.0, 0.0], [0.01, -0.02, 0.51]])
    k = (np.indices((2, 2, 1)).reshape(3, -1).T + 0.5) / np.array([2, 2, 1])
    k = np.vstack([k, -k])
    return cell, positions, k, np.full(len(k), 1 / len(k))


def tetragonal():
    """Body-centred tetragonal iron (c/a 1.1), one atom, and the k-points of
    a shifted 2 x 2 x 2 mesh."""
    a = 2.83 / BOHR
    cell = (
        0.5
        * a
        * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
        @ np.diag([1.0, 1.0, 1.1])
    )
    k = (np.indices((2, 2, 2)).reshape(3, -1).T + 0.5) / 2
    return cell, k, np.full(len(k), 1 / len(k))


def ecutrho():
    return f", ecutrho = {2 * DUAL * CUTOFF:.10f}"


@pytest.mark.parametrize("kind", KINDS)
def test_platinum_against_pw(kind):
    cell, positions, k, w = platinum()
    file = espresso.pseudo(PLATINUM[kind])
    pp = read_upf(file)
    assert pp.spin_orbit and pp.ultrasoft and (pp.paw is not None) == (kind == "paw")
    qe = espresso.run(cell, positions, ["Pt", "Pt"], {"Pt": file}, CUTOFF, k, w, "gaussian", 0.01,
                      conv_thr=1e-12, threads=8, beta=0.3, maxstep=200,
                      extra=", noncolin = .true., lspinorb = .true." + ecutrho())  # fmt: skip
    r = scf.run(cell, positions, [0, 0], [pp], CUTOFF, kpoints=k, weights=w, smearing="gaussian", sigma=0.01,
                spin_orbit=True, stress=True, density_cutoff=DUAL * CUTOFF, grid=qe["grid"],
                smooth_grid=qe["smooth_grid"], **TIGHT)  # fmt: skip
    assert r["converged"]
    stress = -r["strain_derivative"] / abs(np.linalg.det(cell))
    mine = np.asarray(r["eigenvalues"]).reshape(len(k), -1)[:, :20]
    theirs = np.asarray(qe["eigenvalues"]).reshape(len(k), -1)[:, :20]
    print(f"\nPt {kind}: E - QE {r['energy'] - qe['energy']:.1e} Ha, forces "
          f"{np.abs(r['forces'] - qe['forces']).max():.1e} of {np.abs(qe['forces']).max():.1e}, stress "
          f"{np.abs(stress - qe['stress']).max():.1e}, levels {np.abs(mine - theirs).max():.1e}, "
          f"steps {len(r['energies'])}")  # fmt: skip
    assert r["energy"] == pytest.approx(qe["energy"], abs=5e-8)
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=2e-7)
    # pw.x's shear stress here departs from the slope of its own energy by up
    # to 3e-7 hartree/bohr^3, without spin-orbit too: along cells sheared by
    # xz = -0.005, 0, 0.005 the energies of both codes differ by 1.13e-8
    # hartree throughout, while MDAPY's stress is the derivative of its energy
    # (test_forces_and_stress_against_differences)
    np.testing.assert_allclose(np.diag(stress), np.diag(qe["stress"]), atol=2e-8)
    np.testing.assert_allclose(stress, qe["stress"], atol=5e-7)
    np.testing.assert_allclose(mine, theirs, atol=5e-7)
    # held at zero; that of the bands, zero by time reversal, to the
    # convergence of their vectors
    np.testing.assert_allclose(r["magnetization"], 0.0, atol=1e-6)
    # Kramers pairs: without magnetism each level twice, at k and -k alike
    np.testing.assert_allclose(mine[:, 0::2], mine[:, 1::2], atol=1e-8)
    np.testing.assert_allclose(mine[:4], mine[4:], atol=1e-8)


@pytest.mark.parametrize("kind", KINDS)
def test_iron_magnetized_along_z_and_x_against_pw(kind):
    """The energy and the magnetization along z and along x and the energy of
    magnetic anisotropy E(x) - E(z), with LDA; of PAW the small components
    turn the magnetization of the one-center densities (left out, the energy
    along z is 6.0e-3 hartree below pw.x's and the moment 8e-4 larger)."""
    cell, k, w = tetragonal()
    file = espresso.pseudo(IRON[kind])
    pp = read_upf(file)
    energies = {}
    for name, axis in (("z", [0.0, 0.0, 1.0]), ("x", [1.0, 0.0, 0.0])):
        m = 2.5 * np.array([axis])
        qe = espresso.run(cell, np.zeros((1, 3)), ["Fe"], {"Fe": file}, CUTOFF, k, w, "gaussian", 0.01,
                          conv_thr=1e-12, threads=16, beta=0.3, maxstep=300, magmoms=m,
                          extra=", lspinorb = .true., input_dft = 'sla+pw'" + ecutrho())  # fmt: skip
        r = scf.run(cell, np.zeros((1, 3)), [0], [pp], CUTOFF, kpoints=k, weights=w, smearing="gaussian",
                    sigma=0.01, spin_orbit=True, functional="lda_pw", magmoms=m, stress=False,
                    density_cutoff=DUAL * CUTOFF, grid=qe["grid"], smooth_grid=qe["smooth_grid"],
                    **TIGHT)  # fmt: skip
        assert r["converged"]
        along = np.asarray(r["magnetization"]) @ axis
        size = np.linalg.norm(qe["magnetization"])
        print(f"\nFe {kind} along {name}: E - QE {r['energy'] - qe['energy']:.1e} Ha, M "
              f"{along:.7f} QE {size:.7f}, steps {len(r['energies'])}")  # fmt: skip
        assert r["energy"] == pytest.approx(qe["energy"], abs=1e-8)
        # along the moments (2e-8 across them, as the bands converge), which
        # pw.x lets turn by up to 3e-3 while their size converges: their size
        np.testing.assert_allclose(
            r["magnetization"], along * np.asarray(axis), atol=1e-7
        )
        assert along == pytest.approx(size, abs=2e-6)
        energies[name] = (r["energy"], qe["energy"])
    mine = energies["x"][0] - energies["z"][0]
    theirs = energies["x"][1] - energies["z"][1]
    print(f"\nFe {kind}: E(x) - E(z) {mine:.3e} Ha, QE {theirs:.3e}")
    assert abs(mine) > 1e-6  # the direction matters
    assert mine == pytest.approx(theirs, abs=5e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_iron_with_pbe_against_pw(kind):
    """With PBE: spin-orbit coupling turns the magnetization off the axis of
    the moments by up to 0.15 rad around the atoms, and pw.x's sign of m along
    it in the gradient correction (lsign) jumps where m crosses it; its field
    never settles (its accuracy stays near 1e-9 Ry, the energy hops by 3e-7
    hartree) and its moment changes with the grid. MDAPY's smooth sign
    converges: the energy within 1e-5 hartree of pw.x's and the energy of
    magnetic anisotropy within 5e-7, while the moment of PAW is 0.04 below."""
    cell, k, w = tetragonal()
    file = espresso.pseudo(IRON[kind])
    pp = read_upf(file)
    energies = {}
    for name, axis in (("z", [0.0, 0.0, 1.0]), ("x", [1.0, 0.0, 0.0])):
        m = 2.5 * np.array([axis])
        qe = espresso.run(cell, np.zeros((1, 3)), ["Fe"], {"Fe": file}, CUTOFF, k, w, "gaussian", 0.01,
                          conv_thr=1e-8, threads=16, beta=0.3, maxstep=100, magmoms=m,
                          extra=", lspinorb = .true." + ecutrho())  # fmt: skip
        r = scf.run(cell, np.zeros((1, 3)), [0], [pp], CUTOFF, kpoints=k, weights=w, smearing="gaussian",
                    sigma=0.01, spin_orbit=True, magmoms=m, stress=False, density_cutoff=DUAL * CUTOFF,
                    grid=qe["grid"], smooth_grid=qe["smooth_grid"], **TIGHT)  # fmt: skip
        assert r["converged"]
        along = np.asarray(r["magnetization"]) @ axis
        size = np.linalg.norm(qe["magnetization"])
        print(f"\nFe {kind} PBE along {name}: E - QE {r['energy'] - qe['energy']:.1e} Ha, M "
              f"{along:.7f} QE {size:.7f}, steps {len(r['energies'])}")  # fmt: skip
        assert r["energy"] == pytest.approx(qe["energy"], abs=1e-5)
        np.testing.assert_allclose(
            r["magnetization"], along * np.asarray(axis), atol=1e-7
        )
        assert along == pytest.approx(size, abs=0.05)
        energies[name] = (r["energy"], qe["energy"])
    mine = energies["x"][0] - energies["z"][0]
    theirs = energies["x"][1] - energies["z"][1]
    print(f"\nFe {kind} PBE: E(x) - E(z) {mine:.3e} Ha, QE {theirs:.3e}")
    assert mine == pytest.approx(theirs, abs=5e-7)


def test_moment_with_pbe_converges_with_the_grid():
    """PAW iron with PBE along z at 12 and 16 times the cutoff of the bands
    on the grid: the moment of the smooth sign changes by 1e-4 (that of
    pw.x's sign, by 0.02, its field unsettled)."""
    cell, k, w = tetragonal()
    pp = read_upf(espresso.pseudo(IRON["paw"]))
    moments = []
    for dual in (12.0, 16.0):
        r = scf.run(cell, np.zeros((1, 3)), [0], [pp], CUTOFF, kpoints=k, weights=w, smearing="gaussian",
                    sigma=0.01, spin_orbit=True, magmoms=np.array([[0.0, 0.0, 2.5]]), stress=False,
                    density_cutoff=dual * CUTOFF, **TIGHT)  # fmt: skip
        assert r["converged"]
        moments.append(r["magnetization"][2])
    print(f"\nFe paw PBE: moments {moments[0]:.6f} {moments[1]:.6f}")
    assert moments[1] == pytest.approx(moments[0], abs=3e-4)


def iron_pair():
    """Two atoms of bcc iron in the cubic cell, one moved off its site, the
    moments tilted alike, and the k-points of a shifted 2 x 2 x 2 mesh."""
    a = 2.87 / BOHR
    k = (np.indices((2, 2, 2)).reshape(3, -1).T + 0.5) / 2
    axis = np.array([0.3, -0.4, 0.866])
    axis /= np.linalg.norm(axis)
    return (np.eye(3) * a, np.array([[0.0, 0.0, 0.0], [0.51, 0.49, 0.5]]), k,
            np.full(len(k), 1 / len(k)), 2.5 * np.array([axis, axis]))  # fmt: skip


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("magnetized", [False, True])
def test_forces_and_stress_against_differences(kind, magnetized):
    """The forces and the strain derivative against central differences of
    the energy, an atom moved and the cell strained at a fixed set of plane
    waves: platinum without magnetism, iron with its moments tilted, of PAW
    with PBE and its smooth sign, of ultrasoft with LDA and its density to
    1e-12 (with PBE its energy settles to 3e-10 hartree only, too coarse for
    these differences)."""
    functional, tight = None, dict(TIGHT)
    if magnetized:
        cell, positions, k, w, m = iron_pair()
        pp = read_upf(espresso.pseudo(IRON[kind]))
        if kind == "ultrasoft":
            functional, tight["density_tolerance"] = "lda_pw", 1e-12
    else:
        cell, positions, k, w = platinum()
        m = None
        pp = read_upf(espresso.pseudo(PLATINUM[kind]))
    options = dict(kpoints=k, weights=w, smearing="gaussian", sigma=0.01, spin_orbit=True, magmoms=m,
                   functional=functional, density_cutoff=DUAL * 12.0, **tight)  # fmt: skip
    r = scf.run(cell, positions, [0, 0], [pp], 12.0, stress=True, **options)
    assert r["converged"]
    h = 2.5e-4
    direction = np.array([0.3, -0.5, 0.8])
    direction /= np.linalg.norm(direction)
    energies = []
    for s in (1, -1):
        moved = positions.copy()
        moved[1] += s * h * direction @ np.linalg.inv(cell)
        energies.append(
            scf.run(
                cell,
                moved,
                [0, 0],
                [pp],
                12.0,
                grid=r["grid"],
                smooth_grid=r["smooth_grid"],
                stress=False,
                **options,
            )["energy"]  # fmt: skip
        )
    force = (np.asarray(r["forces"]) + np.asarray(r["net_force"]))[1] @ direction
    difference = -(energies[0] - energies[1]) / (2 * h)
    strain = np.zeros((3, 3))
    strain[0, 2] = strain[2, 0] = 0.5 * 1e-4
    strained = [
        scf.run(cell @ (np.eye(3) + s * strain), positions, [0, 0], [pp], 12.0, grid=r["grid"],
                smooth_grid=r["smooth_grid"], basis_cell=cell, stress=False, **options)["energy"]
        for s in (1, -1)
    ]  # fmt: skip
    derivative = (strained[0] - strained[1]) / 2e-4
    print(f"\n{kind} {'Fe magnetized' if magnetized else 'Pt'}: force {force:.6e} difference "
          f"{difference:.6e}, strain derivative {r['strain_derivative'][0, 2]:.6e} difference "
          f"{derivative:.6e}")  # fmt: skip
    assert difference == pytest.approx(force, abs=2e-7)
    assert derivative == pytest.approx(r["strain_derivative"][0, 2], abs=5e-7)


@pytest.mark.parametrize("kind", KINDS)
def test_symmetry_of_the_magnetic_group(kind):
    """Iron magnetized along z: the irreducible k-points and the symmetric
    occupations of the projectors give the energy and the magnetization of
    the whole mesh."""
    cell, k, w = tetragonal()
    pp = read_upf(espresso.pseudo(IRON[kind]))
    options = dict(smearing="gaussian", sigma=0.01, spin_orbit=True, magmoms=np.array([[0.0, 0.0, 2.5]]), stress=False,
                   density_cutoff=DUAL * 12.0, energy_tolerance=1e-11, density_tolerance=1e-13, beta=0.3,
                   max_iterations=300)  # fmt: skip
    whole = scf.run(
        cell,
        np.zeros((1, 3)),
        [0],
        [pp],
        12.0,
        kgrid=(4, 4, 4),
        symmetry=False,
        **options,
    )
    reduced = scf.run(
        cell,
        np.zeros((1, 3)),
        [0],
        [pp],
        12.0,
        kgrid=(4, 4, 4),
        symmetry=True,
        **options,
    )
    assert whole["converged"] and reduced["converged"]
    assert reduced["operations"] > 1
    assert reduced["energy"] == pytest.approx(whole["energy"], abs=1e-9)
    np.testing.assert_allclose(
        reduced["magnetization"], whole["magnetization"], atol=1e-7
    )


@pytest.mark.parametrize("kind", KINDS)
def test_mixed_precision(kind):
    """The first steps in single precision, the overlaps on spinors rounded
    too: the energy of double precision."""
    cell, positions, k, w = platinum()
    pp = read_upf(espresso.pseudo(PLATINUM[kind]))
    o = dict(kpoints=k, weights=w, smearing="gaussian", sigma=0.01, spin_orbit=True, stress=False,
             density_cutoff=DUAL * 12.0, symmetry=False, energy_tolerance=1e-12, density_tolerance=1e-14,
             beta=0.3, max_iterations=300)  # fmt: skip
    double = scf.run(cell, positions, [0, 0], [pp], 12.0, **o)
    mixed = scf.run(cell, positions, [0, 0], [pp], 12.0, precision="mixed", **o)
    assert double["converged"] and mixed["converged"]
    assert 0 < sum(mixed["single"]) and mixed["single"][-1] == 0
    assert mixed["energy"] == pytest.approx(double["energy"], abs=1e-10)


@pytest.mark.parametrize("kind", KINDS)
def test_scalar_relativistic_with_spin_orbit(kind):
    """Scalar-relativistic ultrasoft and PAW datasets act alike on both spins
    (F the identity, D0 and q alike): spinors held without magnetization give
    the field without spin."""
    cell, positions, k, w = platinum()
    pp = read_upf(espresso.pseudo(SCALAR_PLATINUM[kind]))
    options = dict(kpoints=k, weights=w, smearing="gaussian", sigma=0.01, stress=True,
                   density_cutoff=DUAL * 12.0, **TIGHT)  # fmt: skip
    plain = scf.run(cell, positions, [0, 0], [pp], 12.0, **options)
    spinors = scf.run(cell, positions, [0, 0], [pp], 12.0, spin_orbit=True, **options)
    assert plain["converged"] and spinors["converged"]
    assert spinors["energy"] == pytest.approx(plain["energy"], abs=1e-9)
    np.testing.assert_allclose(spinors["forces"], plain["forces"], atol=1e-7)
    np.testing.assert_allclose(
        spinors["strain_derivative"], plain["strain_derivative"], atol=1e-6
    )


def test_the_calculator():
    import mdapy
    from mdapy.calculators import DFT
    from mdapy.errors import InvalidParameter

    cell, positions, *_ = platinum()
    system = mdapy.System(
        positions @ cell * BOHR, mdapy.Box(cell * BOHR), elements=["Pt", "Pt"]
    )
    files = {"Pt": espresso.pseudo(PLATINUM["paw"])}
    dft = DFT(12 * 27.211386245988, kpoints=(2, 2, 1), pseudopotentials=files, spin_orbit=True,
              symmetry=False)  # fmt: skip
    result = dft.compute(system, ("energy", "forces"))
    # the occupations of PAW in the least squares of the mixing: at its
    # default share, 0.7, and 0.1 eV of smearing the field of a smaller share
    # (without them it ran away once the density had converged)
    slow = DFT(12 * 27.211386245988, kpoints=(2, 2, 1), pseudopotentials=files, spin_orbit=True,
               symmetry=False, mixing=0.3)  # fmt: skip
    assert result.energy == pytest.approx(slow.compute(system).energy, abs=1e-5)
    np.testing.assert_allclose(dft.last["magnetization"], 0.0, atol=1e-6)
    # without spin-orbit the fully relativistic dataset is refused, as by
    # Quantum ESPRESSO's average_pp
    with pytest.raises(InvalidParameter, match="takes spin_orbit=True"):
        DFT(12 * 27.211386245988, kpoints=(2, 2, 1), pseudopotentials=files).compute(
            system
        )
