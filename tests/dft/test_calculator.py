# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The calculator DFT: its results in eV and Å are those of the
self-consistent field in hartree and bohr; rotations, reordering and lattice
translations of the atoms change nothing but the directions of the forces; the
mesh of kspacing as VASP's; spins from the first moments; its errors."""

import os
import warnings

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.calculators._dft.calculator import BOHR, HARTREE
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

FRACTIONS = np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])


def silicon_cell():
    h = 5.431 / 2
    return np.array([[0, h, h], [h, 0, h], [h, h, 0]])


def silicon(cell=None, fractions=FRACTIONS):
    cell = silicon_cell() if cell is None else cell
    return mdapy.System(
        fractions @ cell, mdapy.Box(cell), elements=["Si"] * len(fractions)
    )


@pytest.fixture(scope="module")
def folder():
    espresso.pseudo("Si_std.upf")
    return os.environ["MDAPY_PSEUDO_DIR"]


def calculator(folder, **options):
    settings = dict(encut=12 * HARTREE, kpoints=(2, 2, 2), smearing="fixed", functional="pbe_pw",
                    tolerance=1e-10, pseudopotentials=folder)  # fmt: skip
    settings.update(options)
    return DFT(**settings)


def test_the_units(folder):
    result = calculator(folder, gpu=0).compute(
        silicon(), ("energy", "forces", "virial")
    )
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    r = scf.run(silicon_cell() / BOHR, FRACTIONS, [0, 0], [pp], 12.0, kgrid=(2, 2, 2),
                functional="pbe_pw", energy_tolerance=1e-10 / HARTREE,
                density_tolerance=1e-10 / HARTREE)  # fmt: skip
    assert result.energy == pytest.approx(r["energy"] * HARTREE, abs=1e-8)
    np.testing.assert_allclose(result.forces, r["forces"] * HARTREE / BOHR, atol=1e-7)
    np.testing.assert_allclose(
        result.virial, -r["strain_derivative"] * HARTREE, atol=1e-6
    )
    # the stress of MDAPY, positive under tension, against QE's, positive under pressure
    assert result.stress.trace() < 0  # this cutoff leaves silicon compressed


def test_symmetries(folder):
    dft = calculator(folder)
    base = dft.compute(silicon())
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotated = dft.compute(silicon(silicon_cell() @ q.T))
    assert rotated.energy == pytest.approx(base.energy, abs=1e-8)
    np.testing.assert_allclose(rotated.forces, base.forces @ q.T, atol=1e-6)
    swapped = dft.compute(silicon(fractions=FRACTIONS[::-1] + [1.0, -2.0, 3.0]))
    assert swapped.energy == pytest.approx(base.energy, abs=1e-8)
    np.testing.assert_allclose(swapped.forces, base.forces[::-1], atol=1e-6)
    # a translation that is not of the FFT grid moves the atoms against it:
    # the energy changes only by the ripple of the grid
    moved = dft.compute(silicon(fractions=FRACTIONS + 0.0123))
    assert moved.energy == pytest.approx(base.energy, abs=1e-4)


def test_kspacing_as_vasp(folder):
    dft = calculator(folder, kpoints=None, kspacing=0.5, tolerance=1e-6)
    dft.compute(silicon())
    b = 2 * np.pi * np.linalg.norm(np.linalg.inv(silicon_cell()).T, axis=1)
    assert dft.last["kpoints"] == tuple(int(np.ceil(x / 0.5)) for x in b)
    provenance = dft.last["provenance"]
    assert (
        provenance["pseudopotentials"]["Si"]
        == read_upf(espresso.pseudo("Si_std.upf")).digest
    )
    assert (
        provenance["kpoints"] == dft.last["kpoints"]
        and provenance["functional"] == "pbe_pw"
    )
    assert provenance["encut"] == 12 * HARTREE and provenance["spins"] == 1


def test_spin(folder, tmp_path):
    file = espresso.pseudo("Fe_std.upf")
    a = 2.87
    box = mdapy.Box(np.diag([a, a, a]))
    iron = mdapy.System(
        np.array([[0, 0, 0], [0.5, 0.5, 0.5]]) * a, box, elements=["Fe", "Fe"]
    )
    log = tmp_path / "dft.log"
    dft = DFT(16 * HARTREE, pseudopotentials={"Fe": file}, kpoints=(2, 2, 2),
              magmoms={"Fe": 2.5}, log=log)  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = dft.compute(iron)
    assert dft.last["magnetization"] > 2.0 and dft.last["absolute_magnetization"] > 2.0
    np.testing.assert_allclose(result.forces, 0.0, atol=1e-4)
    # the moments held for the first steps, and kept; the label carries them
    held = dft.last["held_steps"]
    assert 1 <= held <= 12 and dft.last["moments_lost"] is False
    text = log.read_text(encoding="utf-8")
    assert "calculation 1, step 1: the first moments held from here" in text
    assert f"calculation 1, step {held + 1}: the moments free from here" in text
    assert "are gone" not in text
    assert result.info["magnetization"] == dft.last["magnetization"]
    assert result.info["absolute_magnetization"] == dft.last["absolute_magnetization"]
    labelled = result.attach(iron)
    assert labelled.info["magnetization"] == dft.last["magnetization"]
    assert labelled.info["fermi"] == dft.last["fermi"]
    assert labelled.info["charge"] == dft.last["charge"] == 0.0
    plain = calculator(folder)
    labels = plain.compute(silicon())
    assert "magnetization" not in plain.last and plain.last["iterations"] > 1
    assert "held_steps" not in plain.last and "magnetization" not in labels.info


def test_moments_that_are_lost(folder, tmp_path):
    # silicon with fixed occupations has as many electrons of each spin: the
    # moments it starts with are gone at the end
    log = tmp_path / "dft.log"
    dft = calculator(folder, magmoms={"Si": 0.5}, tolerance=1e-8, log=log)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dft.compute(silicon())
    messages = [str(w.message) for w in caught if w.category is UserWarning]
    assert len(messages) == 1
    assert messages[0].startswith("the magnetic moments are gone: 2 atoms started")
    assert dft.last["moments_lost"] is True
    assert dft.last["absolute_magnetization"] < 0.1
    text = log.read_text(encoding="utf-8")
    assert "; the moments it started with are gone" in text
    # the row of a step holds the absolute magnetization after the total one
    rows = np.loadtxt(log)
    assert (rows[:, 6] >= np.abs(rows[:, 5]) - 1e-4).all() and rows[0, 6] > 0.0


def test_magnetic_moments(folder):
    files = {e: espresso.pseudo(f"{e}_std.upf") for e in ("Fe", "Cr")}
    a = 2.87
    positions = np.array([[0, 0, 0], [0.5, 0.5, 0.5]]) * a
    box = mdapy.Box(np.diag([a, a, a]))
    iron = mdapy.System(positions, box, elements=["Fe", "Fe"])
    dft = DFT(
        16 * HARTREE, pseudopotentials=files, kpoints=(2, 2, 2), magmoms={"Fe": 2.5}
    )
    labelled = dft.compute(iron).attach(iron)
    m = dft.last["magnetic_moments"]
    assert m.shape == (2,) and m.dtype == np.float64
    # in the result too, without forces on them, which nothing held
    np.testing.assert_array_equal(labelled["magmoms"], m)
    assert "mforces" not in labelled.table.columns
    assert "constraint_radii" not in labelled.info["dft"]
    # the label says what its moments are, how its field ended and which
    # sources computed it
    record = labelled.info["dft"]
    np.testing.assert_array_equal(labelled["sphere_moment"], m)
    assert record["moments"] == {
        "magmoms": "sphere",
        "sphere_radius": dft.last["moment_radius"],
    }
    assert record["iterations"] == dft.last["iterations"]
    assert 0.0 <= record["accuracy"] <= dft.tolerance
    assert set(record["commit"]) == {"mdapy", "gpu"}
    assert "noncollinear_gga" not in record and "energy_less_constraint" not in record
    assert "iterations" not in dft.last["parameters"]
    # the default radius: half the distance between nearest neighbors
    assert dft.last["moment_radius"] == pytest.approx(a * np.sqrt(3) / 4)
    assert np.all(m > 1.5) and np.all(m < 3.0)
    assert m[0] == pytest.approx(m[1], abs=1e-4)
    # the spheres hold most of the total, never more than a little over it
    assert 0.6 * dft.last["magnetization"] < m.sum() < 1.05 * dft.last["magnetization"]
    # a given radius is used, and a larger one holds more of a ferromagnet
    wide = DFT(16 * HARTREE, pseudopotentials=files, kpoints=(2, 2, 2),
               magmoms={"Fe": 2.5}, moment_radius=1.4)  # fmt: skip
    wide.compute(iron)
    assert wide.last["moment_radius"] == 1.4
    assert np.all(wide.last["magnetic_moments"] > m)
    # antiferromagnetic chromium: moments of opposite signs, a total of zero
    b = 2.88
    chromium = mdapy.System(np.array([[0, 0, 0], [0.5, 0.5, 0.5]]) * b,
                            mdapy.Box(np.diag([b, b, b])), elements=["Cr", "Cr"])  # fmt: skip
    afm = DFT(16 * HARTREE, pseudopotentials=files, kpoints=(2, 2, 2),
              magmoms=[1.0, -1.0])  # fmt: skip
    afm.compute(chromium)
    c = afm.last["magnetic_moments"]
    assert c[0] > 0.3 and c[1] < -0.3
    # the two alike, to the convergence of the field (about 1e-3 at its tolerance)
    assert abs(c[0] + c[1]) < 0.01 * abs(c[0])
    # without spin there are no moments
    plain = calculator(folder)
    plain.compute(silicon())
    assert "magnetic_moments" not in plain.last


def test_the_mixing_with_and_without_spin(folder, monkeypatch):
    """The density mixed by 0.7 without spin, as Quantum ESPRESSO, by 0.4 with
    it, the magnetization by 1.0; a mixing given is kept."""
    seen = []

    class Seen(Exception):
        pass

    def spy(*args, **options):
        seen.append((options["beta"], options["magnetic_beta"]))
        raise Seen

    monkeypatch.setattr(scf, "run", spy)
    for options in (
        {},
        {"magmoms": {"Si": 1.0}},
        {"magmoms": [1.0, 0.0], "mixing": 0.2},
    ):
        with pytest.raises(Seen):
            calculator(folder, **options).compute(silicon())
    assert seen == [(0.7, 1.0), (0.4, 1.0), (0.2, 1.0)]
    with pytest.raises(InvalidParameter, match="0 < mixing <= 1"):
        calculator(folder, mixing=1.5)


def test_a_field_that_ran_away(folder, monkeypatch):
    """A field converged with spin to more absolute magnetization than
    electrons fails, rather than giving that state."""
    real = scf.run

    def runaway(*args, **options):
        r = real(*args, **options)
        return {**r, "absolute_magnetization": found}  # silicon: 8 electrons

    monkeypatch.setattr(scf, "run", runaway)
    dft = calculator(folder, magmoms={"Si": 1.0}, smearing="gaussian")
    found = 8.0001  # all spins parallel, and the density below zero somewhere
    dft.compute(silicon())
    found = 9.0
    with pytest.raises(
        CalculationFailed, match="absolute magnetization of 9.0 Bohr magnetons for 8"
    ):
        dft.compute(silicon())
    # without spin the same number means nothing
    calculator(folder).compute(silicon())


def test_out_of_the_memory_of_the_gpu(folder, monkeypatch):
    """A run that does not fit the GPU says what its bands take, what the
    device holds besides, and what brings it down."""

    def full(*args, **options):
        raise MemoryError("std::bad_alloc")

    monkeypatch.setattr(scf, "run", full)
    for options, counts in (
        ({}, "8 k-points x 1 spins x 8 bands"),
        (
            {"magmoms": {"Si": 1.0}, "bands": 10, "smearing": "gaussian"},
            "8 k-points x 2 spins x 10 bands",
        ),
        (
            {"magmoms": [[0.0, 0.0, 1.0]] * 2, "smearing": "gaussian"},
            "8 k-points x 1 spins x 16 bands",
        ),
    ):
        with pytest.raises(MemoryError, match="the GPU ran out of memory") as caught:
            calculator(folder, **options).compute(silicon())
        assert counts in str(caught.value) and "(comm)" in str(caught.value)
    # the memory of the device, as cudaMemGetInfo and the pool give it
    total = _dft.memory()["total"] / 2**30
    with pytest.raises(MemoryError, match=f"of the {total:.1f} GiB of the device"):
        calculator(folder).compute(silicon())
    gib = 2**30
    monkeypatch.setattr(
        _dft, "memory", lambda: {"total": 80 * gib, "free": gib // 2, "in_use": gib}
    )
    with pytest.raises(MemoryError) as caught:
        calculator(folder).compute(silicon())
    assert (
        "of the 80.0 GiB of the device, 0.5 GiB are free now that the run has "
        "stopped, the DFT of this process keeps 1.0 GiB, and 78.5 GiB are taken by "
        "other processes"
    ) in str(caught.value)
    assert str(caught.value).endswith(
        "fewer calculations sharing the GPU bring it down"
    )

    # a device that cannot tell leaves the bands and what brings them down
    def silent():
        raise RuntimeError("cudaMemGetInfo failed")

    monkeypatch.setattr(_dft, "memory", silent)
    with pytest.raises(MemoryError) as caught:
        calculator(folder).compute(silicon())
    assert "of the device" not in str(caught.value)
    assert "8 bands" in str(caught.value) and "(comm)" in str(caught.value)


def graphene(height, z, pbc):
    a = 2.47
    cell = np.array([[a, 0, 0], [-a / 2, a * 3**0.5 / 2, 0], [0, 0, height]])
    fractions = np.array([[1 / 3, 2 / 3, z / height], [2 / 3, 1 / 3, z / height]])
    return mdapy.System(fractions @ cell, mdapy.Box(cell, pbc=pbc), elements=["C", "C"])


@pytest.fixture(scope="module")
def carbon():
    espresso.pseudo("C_std.upf")
    return DFT(encut=20 * HARTREE, kspacing=0.6, smearing="methfessel-paxton", sigma=0.3,
               functional="pbe_pw", tolerance=1e-9,
               pseudopotentials=os.environ["MDAPY_PSEUDO_DIR"])  # fmt: skip


def test_a_box_open_along_the_vacuum(carbon):
    # the box of a sheet is computed as the periodic one with its vacuum, also of
    # a sheet at the end of its box, on one k-point along the vacuum
    properties = ("energy", "forces", "virial")
    sheet = graphene(12.0, 0.1, (True, True, False))
    sheet = sheet.with_columns(
        positions=sheet["positions"] + np.array([[0.0, 0.0, -0.3], [0.02, 0.0, 0.0]])
    )
    opened = carbon.compute(sheet, properties)
    closed = sheet.with_box(mdapy.Box(sheet.box.matrix))
    periodic = carbon.compute(closed, properties)
    assert opened.energy == pytest.approx(periodic.energy, abs=1e-7)
    np.testing.assert_allclose(opened.forces, periodic.forces, atol=1e-5)
    np.testing.assert_allclose(opened.virial, periodic.virial, atol=1e-4)
    # 0.6 1/Å asks for 2 along a periodic vector of 6 Å
    low = graphene(6.0, 3.0, True)
    assert carbon._kpoint_mesh(low) == (5, 5, 2)
    assert carbon._kpoint_mesh(low.with_box(
        mdapy.Box(low.box.matrix, pbc=(True, True, False))
    )) == (5, 5, 1)  # fmt: skip
    with pytest.raises(InvalidParameter, match=r"leave 6\.0 Å empty there"):
        carbon.compute(low.with_box(mdapy.Box(low.box.matrix, pbc=(True, True, False))))


def test_the_properties_of_a_sheet(carbon):
    from mdapy.properties.elastic import elastic_constants
    from mdapy.properties.phonons import displaced_supercells, force_constants, phonons

    sheet = graphene(12.0, 6.0, (True, True, False))
    strain = 0.005
    ours = elastic_constants(sheet, carbon, strain=strain, relax=False).constants
    # by the stresses of the box periodic along z too, times its height in N/m, for
    # the strains along x and y (this mesh is too coarse for the hexagonal symmetry)
    there = np.zeros((2, 2))
    for axis in (0, 1):
        for sign in (1, -1):
            turn = np.eye(3)
            turn[axis, axis] += sign * strain
            moved = mdapy.System(sheet["positions"] @ turn, mdapy.Box(sheet.box.matrix @ turn),
                                 elements=["C", "C"])  # fmt: skip
            stress = carbon.compute(moved, ("virial",)).stress * 12.0 * 0.1
            there[:, axis] += sign * np.diag(stress)[:2] / (2 * strain)
    ours = ours[:2, :2]
    np.testing.assert_allclose(ours + ours.T, there + there.T, rtol=1e-3)
    # the phonons as from the forces in the periodic box
    here = phonons(sheet, carbon, supercell=2).frequencies([0.0, 0.0, 0.0])
    frames = []
    for big in displaced_supercells(sheet, supercell=2):
        closed = big.with_box(mdapy.Box(big.box.matrix, origin=big.box.origin))
        frames.append(closed.with_columns(forces=carbon.compute(closed).forces))
    there = force_constants(sheet, frames).phonons().frequencies([0.0, 0.0, 0.0])
    np.testing.assert_allclose(here, there, atol=0.1)


def test_errors(folder, tmp_path):
    with pytest.raises(InvalidParameter, match="encut must be positive"):
        DFT(0.0, pseudopotentials=folder)
    with pytest.raises(InvalidParameter, match="smearing must be one of"):
        DFT(300.0, pseudopotentials=folder, smearing="cold")
    with pytest.raises(InvalidParameter, match="kpoints must be three integers"):
        DFT(300.0, pseudopotentials=folder, kpoints=(2, 2))
    with pytest.raises(InvalidParameter, match="is not a folder"):
        DFT(300.0, pseudopotentials=tmp_path / "nowhere")
    with pytest.raises(InvalidParameter, match=r"along c .* leave 2\.\d Å empty"):
        cell = silicon_cell()
        system = mdapy.System(FRACTIONS @ cell, mdapy.Box(cell, pbc=(True, True, False)),
                              elements=["Si", "Si"])  # fmt: skip
        calculator(folder, kpoints=(2, 2, 1)).compute(system)
    with pytest.raises(InvalidParameter, match="kpoints must be 1 along c"):
        calculator(folder).compute(system)
    with pytest.raises(InvalidParameter, match="one pseudopotential of Xe"):
        xenon = mdapy.System(FRACTIONS @ silicon_cell(), mdapy.Box(silicon_cell()),
                             elements=["Xe", "Xe"])  # fmt: skip
        calculator(folder).compute(xenon)
    with pytest.raises(InvalidParameter, match="magmoms holds 1 moments for 2 atoms"):
        calculator(folder, magmoms=[1.0]).compute(silicon())
    with pytest.raises(ValueError, match="no GPU 99"):
        calculator(folder, gpu=99).compute(silicon())
    with pytest.raises(InvalidParameter, match="moment_radius must be positive"):
        calculator(folder, moment_radius=0.0)
    with pytest.raises(InvalidParameter, match="gpu must be at least 0"):
        calculator(folder, gpu=-1)
    with pytest.raises(CalculationFailed, match="did not converge in 2 steps"):
        calculator(folder, max_iterations=2).compute(silicon())
    with pytest.raises(MissingProperty, match="element column"):
        calculator(folder).compute(
            mdapy.System(FRACTIONS @ silicon_cell(), mdapy.Box(silicon_cell()))
        )


def test_restart(folder):
    # the forces of a run are good to about the root of its tolerance, which
    # bounds the density residual by its Hartree energy
    dft = calculator(folder, restart=True, tolerance=1e-10)
    cold = calculator(folder, tolerance=1e-10)
    first = dft.compute(silicon())
    assert not dft.last["restarted"]
    moved = silicon(fractions=FRACTIONS + [[0.003, 0.0, -0.002], [0.0, 0.004, 0.001]])
    warm = dft.compute(moved)
    assert dft.last["restarted"]
    steps = dft.last["iterations"]
    reference = cold.compute(moved)
    # the density of the last run takes no more steps than a cold start from
    # the free atoms and their orbitals
    assert steps <= cold.last["iterations"]
    assert warm.energy == pytest.approx(reference.energy, abs=1e-7)
    np.testing.assert_allclose(warm.forces, reference.forces, atol=1e-5)
    assert first.energy != warm.energy
    # another number of atoms starts cold
    bigger = mdapy.System(np.vstack([FRACTIONS, FRACTIONS + 0.5]) @ silicon_cell(),
                          mdapy.Box(2 * silicon_cell()), elements=["Si"] * 4)  # fmt: skip
    dft.compute(bigger)
    assert not dft.last["restarted"]


def test_molecular_dynamics(folder):
    """MDAPY's dynamics with the DFT as its calculator, the steps on the
    processor, each computation from the bands and the density of the last:
    the total energy of NVE holds, and the potential energy of the last step
    is that of a cold start."""
    from mdapy.simulation import MolecularDynamics

    dft = calculator(folder, restart=True)
    with MolecularDynamics(silicon(), dft, timestep=0.002) as md:
        md.velocities(600.0, seed=1)
        md.run(10, ensemble="nve", thermo=1)
        thermo, last = md.thermo, md.system
    assert dft.last["restarted"]
    assert np.ptp(thermo["total_energy"].to_numpy()) < 2e-3
    # without the virial when the dynamics needs no pressure
    from mdapy.calculators._base import WITHOUT_VIRIAL

    assert (
        dft.compute(last, ("energy", "forces", "virial", WITHOUT_VIRIAL)).virial is None
    )
    cold = calculator(folder).compute(last)
    assert thermo["potential_energy"][-1] == pytest.approx(cold.energy, abs=1e-6)


def test_ultrasoft(folder):
    path = espresso.pseudo("pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF")
    dft = DFT(12 * HARTREE, ecutrho=96 * HARTREE, pseudopotentials={"Si": path}, kpoints=(2, 2, 2),
              smearing="fixed", functional="pbe_pw", tolerance=1e-10)  # fmt: skip
    result = dft.compute(silicon())
    r = scf.run(silicon_cell() / BOHR, FRACTIONS, [0, 0], [read_upf(path)], 12.0, kgrid=(2, 2, 2),
                density_cutoff=96.0, functional="pbe_pw", energy_tolerance=1e-10 / HARTREE,
                density_tolerance=1e-10 / HARTREE)  # fmt: skip
    assert result.energy == pytest.approx(r["energy"] * HARTREE, abs=1e-8)
    assert dft.last["provenance"]["ecutrho"] == 96 * HARTREE
    with_virial = dft.compute(silicon(), ("energy", "forces", "virial"))
    np.testing.assert_allclose(
        with_virial.virial, -r["strain_derivative"] * HARTREE, atol=1e-6
    )
    with pytest.raises(InvalidParameter, match="ecutrho must be at least 4 encut"):
        DFT(300.0, ecutrho=600.0, pseudopotentials=folder)


def test_paw_and_its_restart(folder):
    """PAW silicon through the calculator, as the self-consistent field gives
    it; a restart from the last occupations of the projectors too."""
    path = espresso.pseudo("pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    settings = dict(pseudopotentials={"Si": path}, kpoints=(2, 2, 2), smearing="fixed",
                    functional="pbe_pw", tolerance=1e-10)  # fmt: skip
    dft = DFT(12 * HARTREE, restart=True, **settings)
    result = dft.compute(silicon())
    r = scf.run(silicon_cell() / BOHR, FRACTIONS, [0, 0], [read_upf(path)], 12.0, kgrid=(2, 2, 2),
                functional="pbe_pw", energy_tolerance=1e-10 / HARTREE,
                density_tolerance=1e-10 / HARTREE)  # fmt: skip
    assert result.energy == pytest.approx(r["energy"] * HARTREE, abs=1e-7)
    assert dft.last["provenance"]["ecutrho"] is None
    moved = silicon(fractions=FRACTIONS + [[0.003, 0.0, -0.002], [0.0, 0.004, 0.001]])
    warm = dft.compute(moved)
    assert dft.last["restarted"]
    steps = dft.last["iterations"]
    fresh = DFT(12 * HARTREE, **settings)
    cold = fresh.compute(moved)
    assert steps <= fresh.last["iterations"]
    assert warm.energy == pytest.approx(cold.energy, abs=1e-6)
    np.testing.assert_allclose(warm.forces, cold.forces, atol=1e-5)


def test_mixed_precision_gives_the_label_of_double():
    """DFT(precision="mixed"): the energy and the forces of double precision,
    some steps in single; a precision unknown is refused."""
    a = 4.05
    cell = np.diag([a, a, a])
    fractions = np.array([[0.01, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    system = mdapy.System(fractions @ cell, mdapy.Box(cell), elements=["Al"] * 4)
    pp = {"Al": espresso.pseudo("Al_std.upf")}
    # at 1e-8 eV either label's forces are 1e-5 eV/Å from the converged ones,
    # the spread of the SCF itself; at 1e-10 that is well below the 1e-5 asked
    common = dict(pseudopotentials=pp, kpoints=(3, 3, 3), smearing="marzari-vanderbilt", sigma=0.2,
                  tolerance=1e-10, symmetry=False)  # fmt: skip
    double = DFT(300.0, **common)
    mixed = DFT(300.0, precision="mixed", **common)
    first = double.compute(system, ("energy", "forces"))
    second = mixed.compute(system, ("energy", "forces"))
    assert mixed.last["single_steps"] > 0 and double.last["single_steps"] == 0
    assert second.energy == pytest.approx(first.energy, abs=1e-6)
    np.testing.assert_allclose(second.forces, first.forces, atol=1e-5)
    with pytest.raises(InvalidParameter, match="precision"):
        DFT(300.0, precision="half", **common)


def test_the_preconditioner_of_the_local_density_of_states(folder):
    """DFT(preconditioner="ldos") reaches the energy and the forces of
    Kerker's; an unknown one is refused."""
    kerker = calculator(folder).compute(silicon(), ("energy", "forces"))
    ldos = calculator(folder, preconditioner="ldos").compute(
        silicon(), ("energy", "forces")
    )
    assert ldos.energy == pytest.approx(kerker.energy, abs=1e-6)
    np.testing.assert_allclose(ldos.forces, kerker.forces, atol=1e-5)
    with pytest.raises(InvalidParameter, match="preconditioner"):
        DFT(300.0, preconditioner="tf")
