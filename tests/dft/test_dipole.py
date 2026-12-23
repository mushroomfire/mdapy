# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dipole correction of a slab and the work function. Without a GPU:
Quantum ESPRESSO's sawtooth, its jump in the middle of the widest gap, the
field of a density, the forces of the field on the ions, and the strain
derivative of its energy against central differences; the planar average of
a field. With a GPU, against pw.x and pp.x 7.6 run live with tefield and
dipfield on the same jump: a water molecule (norm-conserving) and a slab of
aluminium with silicon on one side (ultrasoft), their energies, forces and
dipoles, water's electrostatic potential and work functions; pw.x gives no
stress with the field, so the stress against central differences of the
energy at a fixed basis, with LDA and PBE;
the vacuum flat on both sides of the jump, which is the step of the
dipole layer; a slab alike on both sides without a field, its work function
that of the same slab without the correction."""

import math

import numpy as np
import pytest

import mdapy
from mdapy.calculators._dft import dipole
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import VolumetricField

from dft import espresso, gpu
from dft.gradient_cut import left_out

BOHR = 0.529177210903
HARTREE = 27.211386245988
RY = HARTREE / 2
TIGHT = dict(density_tolerance=1e-15, energy_tolerance=1e-13, functional="pbe_pw")


# -- without a GPU ------------------------------------------------------------


def test_the_sawtooth_of_quantum_espresso():
    start, width = 0.83, 0.1
    x = np.linspace(-1.0, 2.0, 30001)
    y = dipole.saw(x, start, width)
    # periodic, rising with slope 1 outside the jump, falling back inside it
    np.testing.assert_allclose(dipole.saw(x + 1.0, start, width), y, atol=1e-12)
    assert float(dipole.saw(start, start, width)) == pytest.approx(0.45)
    assert float(dipole.saw(start + width, start, width)) == pytest.approx(-0.45)
    rising = np.mod(x - start, 1.0) > width + 1e-3
    slope = np.gradient(y, x)
    np.testing.assert_allclose(slope[rising][1:-1], 1.0, atol=1e-6)
    period = (x >= 0) & (x < 1)
    assert y[period].mean() == pytest.approx(0.0, abs=1e-4)


def test_the_jump_sits_in_the_middle_of_the_widest_gap():
    cell = np.array([[5.0, 0.0, 0.0], [1.0, 6.0, 0.0], [0.5, 0.2, 30.0]])
    # the atoms from 0.95 across the boundary to 0.3 along c
    fractions = np.array([[0.0, 0.0, 0.95], [0.5, 0.5, 0.1], [0.2, 0.1, 0.3]])
    start, width, gap = dipole.region(cell, fractions, 2)
    assert width == pytest.approx(0.1)
    assert start + width / 2 == pytest.approx(0.625)
    assert gap == pytest.approx(0.65 * 30.0)
    # a narrow gap takes a third of it, across the boundary of the cell
    fractions = np.array([[0.1 * i, 0.0, 0.0] for i in range(9)])
    start, width, gap = dipole.region(cell, fractions, 0)
    assert width == pytest.approx(0.2 / 3)
    assert np.mod(start + width / 2, 1.0) == pytest.approx(0.9)
    assert gap == pytest.approx(0.2 * dipole.plane_distance(cell, 0))


def test_the_ions_and_the_strain():
    cell = np.array([[5.0, 0.3, 0.1], [0.8, 6.0, 0.2], [0.5, 0.4, 30.0]])
    fractions = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.35]])
    charges = [6.0, 1.0]
    total = dipole.ions(fractions, charges, 2, 0.8, 0.1)
    # rising as x - start - (1 + width) / 2 from the end of the jump at 0.9
    assert total == pytest.approx(6.0 * (0.5 - 0.55) + 1.0 * (0.55 - 0.55))
    for axis in (0, 2):
        n = dipole.normal(cell, axis)
        others = [a for a in range(3) if a != axis]
        np.testing.assert_allclose(cell[others] @ n, 0.0, atol=1e-12)
        assert cell[axis] @ n > 0
        forces = dipole.forces(cell, charges, axis, 0.01)
        np.testing.assert_allclose(forces, -0.01 * np.outer(charges, n))
        # E_dip = 2 pi (P d)^2 / Omega with P = sum q saw fixed as the charges
        # keep their fractions
        moment = 0.37

        def energy(c, axis=axis, moment=moment):
            d = dipole.plane_distance(c, axis)
            return 2 * math.pi * (moment * d) ** 2 / abs(np.linalg.det(c))

        d = dipole.plane_distance(cell, axis)
        field = 4 * math.pi * moment * d / abs(np.linalg.det(cell))
        assert abs(np.linalg.det(cell)) * field**2 / (8 * math.pi) == pytest.approx(
            energy(cell)
        )
        step, fd = 1e-6, np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                e = np.zeros((3, 3))
                e[a, b] += 0.5 * step
                e[b, a] += 0.5 * step
                strained = [energy(cell @ (np.eye(3) + s * e)) for s in (1, -1)]
                fd[a, b] = (strained[0] - strained[1]) / (2 * step)
        np.testing.assert_allclose(
            dipole.strain_derivative(cell, axis, field), fd, rtol=1e-6, atol=1e-12
        )


def test_the_field_of_a_density():
    cell = np.diag([6.0, 7.0, 40.0])
    grid = (6, 7, 100)
    # 5 electrons spread evenly over the planes 20 to 40 along c, about 0.30,
    # and ions of 5 at 0.25: p = 5 (saw(0.25) - saw(0.30)) d = -0.05 5 d
    rho = np.zeros(grid)
    volume = float(np.prod(np.diag(cell)))
    rho[:, :, 20:41] = 5.0 / (21 * 6 * 7) * rho.size / volume
    ions = dipole.ions([[0.0, 0.0, 0.25]], [5.0], 2, 0.8, 0.1)
    field = dipole.field_of(rho, cell, 2, 0.8, 0.1, ions)
    assert field == pytest.approx(4 * math.pi * (-0.25 * 40.0) / volume)
    v = dipole.potential(cell, grid, 2, 0.8, 0.1, field)
    assert v.shape == grid
    np.testing.assert_allclose(
        v[2, 3], -field * 40.0 * dipole.saw(np.arange(100) / 100, 0.8, 0.1)
    )


def test_the_planar_average():
    box = mdapy.Box([[6.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.3, 0.2, 20.0]])
    counts = (8, 9, 50)
    profile = np.sin(2 * math.pi * np.arange(50) / 50)
    noise = np.random.default_rng(0).normal(size=counts)
    noise -= noise.mean(axis=(0, 1), keepdims=True)
    field = VolumetricField(values=profile + noise, box=box, unit="eV")
    distances, values = field.planar_average("z")
    np.testing.assert_allclose(values, profile, atol=1e-12)
    # across the planes of a and b: c . n = 20
    np.testing.assert_allclose(distances, np.arange(50) * 20.0 / 50)
    distances, values = field.planar_average(0)
    assert distances.shape == values.shape == (8,)
    with pytest.raises(InvalidParameter, match="axis must be"):
        field.planar_average("w")


# -- with a GPU ---------------------------------------------------------------


def _water():
    """A water molecule upright in a box, its dipole along z, off the middle."""
    angle, length = math.radians(104.5), 0.97
    x, z = length * math.sin(angle / 2), length * math.cos(angle / 2)
    positions = np.array([[0.0, 0.0, 0.0], [x, 0.0, -z], [-x, 0.0, -z]]) + [
        3.0,
        3.2,
        4.0,
    ]
    box = mdapy.Box(np.diag([6.0, 6.5, 11.0]))
    return mdapy.System(positions, box, elements=["O", "H", "H"])


@pytest.fixture(scope="module")
def water():
    gpu.device()
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import electronic_structure

    # with LDA: around a molecule pw.x leaves gradient terms of PBE out, which
    # moves the potential there by 3e-5 eV; the slab below runs with PBE
    files = {"O": espresso.pseudo("O_std.upf"), "H": espresso.pseudo("H_std.upf")}
    system = _water()
    dft = DFT(encut=30 * HARTREE, kpoints=(1, 1, 1), smearing="fixed", functional="lda_pw",
              tolerance=1e-11, pseudopotentials=files, symmetry=False,
              dipole_correction="z")  # fmt: skip
    result = dft.compute(system)
    last = dict(dft.last)
    structure = electronic_structure(system, dft)
    cell = system.box.matrix / BOHR
    fractions = system.box.to_fractional(system["positions"])
    start, width, _ = dipole.region(cell, fractions, 2)
    qe = espresso.run(cell, fractions, ["O", "H", "H"], files, 30.0, [[0.0, 0.0, 0.0]], [1.0],
                      conv_thr=1e-14, control="tefield = .true., dipfield = .true.",
                      extra=f"edir = 3, emaxpos = {start:.15f}, eopreg = {width:.15f}, eamp = 0.0, "
                      "input_dft = 'sla+pw'",
                      plots=(11,))  # fmt: skip
    assert last["grid"] == qe["grid"]
    return system, result, last, structure, qe, (start, width)


def _against_qe(name, energy, forces, dipole_eb, qe):
    """energy (hartree), forces (hartree/bohr) and the dipole (e bohr) against
    pw.x."""
    print(f"\n{name}: dE = {energy - qe['energy']:.1e} Ha, "
          f"max dF = {np.abs(forces - qe['forces']).max():.1e} Ha/bohr, "
          f"p = {dipole_eb:.6f} e bohr (QE {qe['dipole']:.4f})")  # fmt: skip
    assert "stress" not in qe  # "Presently stress not available with electric field"
    assert energy == pytest.approx(qe["energy"], abs=1e-8)
    np.testing.assert_allclose(forces, qe["forces"], atol=2e-6)
    assert dipole_eb == pytest.approx(qe["dipole"], abs=1.5e-4)


def _differences(cell, fractions, options, r, pairs):
    """dE/d epsilon of pairs of a field r against central differences of the
    energy of strained cells at its basis."""
    from mdapy.calculators._dft import scf

    def energy(strain):
        return scf.run(cell @ (np.eye(3) + strain), fractions, **options, grid=r["grid"],
                       smooth_grid=r["smooth_grid"], basis_cell=cell, stress=False)["energy"]  # fmt: skip

    step = 1e-4
    for a, b in pairs:
        e = np.zeros((3, 3))
        e[a, b] += 0.5 * step
        e[b, a] += 0.5 * step
        fd = (energy(e) - energy(-e)) / (2 * step)
        print(
            f"({a}, {b}): dE/de {r['strain_derivative'][a, b]:.10f}, differences {fd:.10f}"
        )
        assert r["strain_derivative"][a, b] == pytest.approx(fd, abs=5e-8)


def test_water_against_quantum_espresso(water):
    system, result, last, structure, qe, (start, width) = water
    _against_qe("water", result.energy / HARTREE, result.forces * BOHR / HARTREE,
                last["dipole"] / BOHR, qe)  # fmt: skip
    # the potential with its sawtooth, point by point, and the work functions
    potential = structure.electrostatic_potential()
    reference = qe["plots"][11] * RY
    worst = np.abs(potential.values - reference).max()
    print(
        f"water potential: max |V - V_QE| = {worst:.1e} eV over {np.ptp(reference):.1f} eV"
    )
    assert worst < 1e-5
    planes = reference.mean(axis=(0, 1))
    n = len(planes)
    theirs = np.array([planes[math.floor(start * n + 1e-9) % n],
                       planes[math.ceil((start + width) * n - 1e-9) % n]]) - qe["fermi"] * HARTREE  # fmt: skip
    np.testing.assert_allclose(structure.work_function(), theirs, atol=1e-5)


def test_the_vacuum_is_flat_and_the_jump_is_the_dipole_layer(water):
    system, _, last, structure, _, (start, width) = water
    distances, planes = structure.electrostatic_potential().planar_average()
    n = len(planes)
    spacing = distances[1]
    # 1.5 Å into the vacuum from each edge of the jump, the potential has not
    # moved: the field of the images is gone
    shift = round(1.5 / spacing)
    upper, lower = math.floor(start * n + 1e-9), math.ceil((start + width) * n - 1e-9)
    assert abs(planes[upper % n] - planes[(upper - shift) % n]) < 2e-3
    assert abs(planes[lower % n] - planes[(lower + shift) % n]) < 2e-3
    # the step between the two vacua, -4 pi p / A for an electron
    area = abs(np.linalg.det(system.box.matrix)) / 11.0
    step = -4 * math.pi * last["dipole"] / area * HARTREE * BOHR
    work = structure.work_function()
    print(f"\nwater: work functions {work}, step {step:.4f} eV")
    assert work[0] - work[1] == pytest.approx(step, rel=2e-3)
    # the molecule's dipole points from the oxygen to the hydrogens, down
    assert last["dipole"] < -0.3
    with pytest.raises(InvalidParameter, match="along the axis 2, not 0"):
        structure.work_function("x")


@pytest.mark.parametrize("functional", ["lda_pw", "pbe_pw"])
def test_water_stress_against_differences(functional):
    gpu.device()
    from mdapy.calculators._dft import scf
    from mdapy.calculators._dft.upf import read_upf

    system = _water()
    cell = system.box.matrix / BOHR
    fractions = system.box.to_fractional(system["positions"])
    pseudos = [
        read_upf(espresso.pseudo("O_std.upf")),
        read_upf(espresso.pseudo("H_std.upf")),
    ]
    start, width, _ = dipole.region(cell, fractions, 2)
    options = dict(kinds=[0, 1, 1], pseudos=pseudos, cutoff=30.0, dipole=(2, start, width),
                   symmetry=False, density_tolerance=1e-15, energy_tolerance=1e-13,
                   functional=functional)  # fmt: skip
    r = scf.run(cell, fractions, **options)
    # the energy of the last input density, the field of the output
    assert r["dipole_energy"] == pytest.approx(
        abs(np.linalg.det(cell)) * r["dipole_field"] ** 2 / (8 * math.pi), rel=1e-5
    )
    _differences(cell, fractions, options, r, ((2, 2), (0, 0), (0, 2)))


def _slab():
    """Three layers of aluminium (111) stacked ABC, silicon in the fcc hollow
    above the top one, vacuum: a hexagonal cell (bohr) and the fractions."""
    a = 4.04 / math.sqrt(2) / BOHR
    layer = 4.04 / math.sqrt(3) / BOHR
    c = 2 * layer + 1.9 / BOHR + 13.0 / BOHR
    cell = np.array([[a, 0.0, 0.0], [a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, c]])
    heights = np.array([0.0, layer, 2 * layer, 2 * layer + 1.9 / BOHR]) + 1.0
    sites = [(0.0, 0.0), (1 / 3, 1 / 3), (2 / 3, 2 / 3), (0.0, 0.0)]
    fractions = np.array([[u, v, h / c] for (u, v), h in zip(sites, heights)])
    return cell, fractions


def test_an_ultrasoft_slab_against_quantum_espresso_and_its_differences():
    _dft = gpu.device()
    from mdapy.calculators._dft import scf
    from mdapy.calculators._dft.upf import read_upf

    names = {"Al": "pslibrary/Al.pbe-n-rrkjus_psl.1.0.0.UPF",
             "Si": "pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF"}  # fmt: skip
    files = {e: espresso.pseudo(n) for e, n in names.items()}
    pseudos = [read_upf(files["Al"]), read_upf(files["Si"])]
    cell, fractions = _slab()
    start, width, _ = dipole.region(cell, fractions, 2)
    cutoff = 15.0
    kpoints, weights = _dft.monkhorst_pack([4, 4, 1], [0.0, 0.0, 0.0], True)
    qe = espresso.run(cell, fractions, ["Al", "Al", "Al", "Si"], files, cutoff, kpoints,
                      weights, "gaussian", 0.02, conv_thr=1e-14, beta=0.3, maxstep=400,
                      control="tefield = .true., dipfield = .true.",
                      extra=f"ecutrho = {16 * cutoff:.10f}, edir = 3, emaxpos = {start:.15f}, "
                      f"eopreg = {width:.15f}, eamp = 0.0")  # fmt: skip
    options = dict(kinds=[0, 0, 0, 1], pseudos=pseudos, cutoff=cutoff, kgrid=(4, 4, 1),
                   smearing="gaussian", sigma=0.02, density_cutoff=8 * cutoff,
                   dipole=(2, start, width), symmetry=False, density_tolerance=1e-15,
                   energy_tolerance=1e-13)  # fmt: skip
    r = scf.run(cell, fractions, **options, functional="pbe_pw", grid=qe["grid"],
                smooth_grid=qe["smooth_grid"], stress=False)  # fmt: skip
    assert r["converged"]
    # pw.x leaves gradient terms out in the vacuum, 4.5e-7 hartree
    tail = left_out(r, cell, fractions, options["kinds"], pseudos, 8 * cutoff)
    print(f"\nleft out by pw.x: {tail:.2e} Ha")
    _against_qe("Al3Si", r["energy"] - tail, r["forces"], r["dipole"], qe)
    # the stress with LDA: the augmentation charges in the sawtooth too
    options["functional"] = "lda_pw"
    r = scf.run(cell, fractions, **options)
    _differences(cell, fractions, options, r, ((2, 2), (0, 0), (0, 2)))


def test_a_slab_alike_on_both_sides():
    gpu.device()
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import electronic_structure

    file = espresso.pseudo("Al_std.upf")
    cell, fractions = _slab()
    system = mdapy.System(fractions[:3] @ cell * BOHR, mdapy.Box(cell * BOHR),
                          elements=["Al"] * 3)  # fmt: skip
    options = dict(encut=12 * HARTREE, kpoints=(6, 6, 1), smearing="gaussian", sigma=0.1,
                   pseudopotentials={"Al": file}, symmetry=False)  # fmt: skip
    dft = DFT(**options, dipole_correction=2)
    corrected = electronic_structure(system, dft)
    assert abs(dft.last["dipole"]) < 1e-4
    assert dft.compute(system).info["dipole"] == dft.last["dipole"]
    work = corrected.work_function()
    plain = electronic_structure(system, DFT(**options)).work_function()
    print(
        f"\nAl(111) three layers: work functions {work}, without the correction {plain}"
    )
    assert work[0] == pytest.approx(work[1], abs=2e-3)
    np.testing.assert_allclose(plain, work, atol=2e-3)
    assert plain[0] == plain[1] and 3.6 < plain[0] < 4.6
    # a cell without the vacuum
    bulk = mdapy.System(fractions[:3] @ cell * BOHR,
                        mdapy.Box(np.vstack([cell[:2], [0.0, 0.0, 3 * 2.3324 / BOHR]]) * BOHR),
                        elements=["Al"] * 3)  # fmt: skip
    with pytest.raises(InvalidParameter, match="needs vacuum along its axis"):
        dft.compute(bulk)
