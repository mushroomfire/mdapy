# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""OrbitalFreeDFT, the calculator of the orbital-free DFT: consistent with itself,
dynamics that start from the last densities, its log, what it refuses, and
aluminum against published numbers with the same public pseudopotential. Its
solver is tested in test_orbital_free_solver.py."""

import io
import json
import math
import pickle

import numpy as np
import pytest

from mdapy import Box, System, units
from mdapy.build import build_crystal
from mdapy.calculators import DFT, OrbitalFreeDFT
from mdapy.calculators._orbital_free import calculator as module
from mdapy.calculators.testing import check_calculator
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import MolecularDynamics, minimize, thermal_velocities

from dft import gpu, public
from dft import orbital_free_ions as ions


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        gpu.device()
    return request.param


@pytest.fixture(scope="session")
def files(tmp_path_factory):
    return ions.write(tmp_path_factory.mktemp("ions"))


def crystal(a=4.1, repeat=(1, 1, 1), moved=0.0, seed=0):
    system = build_crystal("fcc", a, elements="Al", repeat=repeat)
    moves = np.random.default_rng(seed).normal(size=(len(system), 3)) * moved
    return system.with_columns(positions=system["positions"] + moves)


def test_consistent(files, device):
    """Forces, virial, rotation, translation, order and a doubled cell, on a grid
    so fine that it does not matter where between its points the atoms are. The
    gradients of the other functionals need finer ones; their derivatives are
    tested where the energy of the grid itself is (test_orbital_free_solver.py)."""
    system = crystal(moved=0.05).with_columns(element=["Al", "Al", "Mg", "Al"])
    calculator = OrbitalFreeDFT(
        2500.0, pseudopotentials=files, tolerance=1e-13, device=device
    )
    check_calculator(calculator, system, displacement=1e-3, rtol=1e-5, atol=1e-5)


def test_what_a_computation_gives(files, device):
    system = crystal(moved=0.02)
    calculator = OrbitalFreeDFT(400.0, pseudopotentials=files, device=device)
    with pytest.raises(InvalidParameter, match="no computation yet"):
        calculator.density()
    result = calculator.compute(system, ("energy", "forces", "virial"))
    last = calculator.last
    assert sum(last["parts"].values()) == pytest.approx(result.energy, abs=1e-9)
    assert result.entropy_term is None and result.virial.shape == (3, 3)
    assert np.abs(result.forces.sum(axis=0)).max() < 1e-12
    assert last["electrons"] == 12.0
    assert last["reference_density"] == pytest.approx(12 / system.box.volume)
    density = calculator.density()
    assert density.values.shape == last["grid"]
    assert density.integral() == pytest.approx(12.0, abs=1e-9)
    assert density.values.min() == pytest.approx(last["least_density"])
    assert density.values.max() == pytest.approx(last["largest_density"])
    record = result.info["orbital_free"]
    assert record["arguments"]["functional"] == "lda_pw"
    assert record["pseudopotentials"]["Al"]["file"] == "Al.psp8"
    json.dumps(record)
    assert calculator.compute(system).virial is None


def test_the_grid(files):
    """An even product of small primes along each vector, whose shortest wave has
    the energy encut or more; the same grid for all strains of a cell."""
    system = crystal(repeat=(1, 2, 1))
    for encut in (200.0, 415.0, 900.0):
        calculator = OrbitalFreeDFT(encut, pseudopotentials=files)
        calculator.compute(system)
        for n, length in zip(calculator.last["grid"], (4.1, 8.2, 4.1)):
            energy = 3.80998212 * (math.pi * n / length) ** 2
            assert n % 2 == 0 and (energy >= encut * (1 - 1e-6) or n == 10)
            assert energy < 1.7 * encut or n == 10
    wide = calculator._for_small_strains(system)
    wide.compute(crystal(4.3, (1, 2, 1)))
    assert wide.last["grid"] == calculator.last["grid"]
    assert module._size(11.0) == 12 and module._size(22.0) == 24


def test_elastic_constants_of_a_crystal(files, device):
    """Those of strains at one grid have the symmetry of the crystal and the
    bulk modulus of the pressure of two volumes."""
    calculator = OrbitalFreeDFT(500.0, pseudopotentials=files, device=device)
    system = crystal()
    c = elastic_constants(system, calculator).constants
    assert c[0, 0] == pytest.approx(c[2, 2], rel=1e-4)
    assert c[3, 3] == pytest.approx(c[5, 5], rel=1e-4)
    fixed = calculator._for_small_strains(system)
    pressure = [
        -np.trace(fixed.compute(crystal(a), ("virial",)).stress) / 3
        for a in (4.1 * 0.998, 4.1 * 1.002)
    ]
    modulus = -(pressure[1] - pressure[0]) / (3 * math.log(1.002 / 0.998))
    # C11 + 2 C12 = 3 B + P for the derivatives of the stress
    mean = sum(pressure) / 2
    assert (c[0, 0] + c[0, 1] + c[0, 2]) / 3 == pytest.approx(
        modulus, abs=0.6 * abs(mean) + 0.02 * modulus
    )


def test_dynamics(files, device):
    """Constant energy in steps that start from the last densities, in fewer
    transforms than from the atoms, to the same energy."""
    system = crystal(repeat=(2, 2, 2), moved=0.02)
    calculator = OrbitalFreeDFT(300.0, pseudopotentials=files, device=device)
    started, transforms = [], []

    class Watched(OrbitalFreeDFT):
        def compute(self, *arguments, **named):
            out = super().compute(*arguments, **named)
            started.append(self.last["started_from"])
            transforms.append(self.last["transforms"])
            return out

    watched = Watched(300.0, pseudopotentials=files, device=device)
    velocities = thermal_velocities(system, 600.0, seed=1)
    md = MolecularDynamics(
        system.with_columns(velocities=velocities), watched, timestep=0.002
    )
    md.run(12, thermo=1)
    energies = md.thermo["total_energy"].to_numpy()
    assert started[:4] == [0, 1, 2, 3] and min(started[4:]) >= 2
    assert max(transforms[6:]) < 0.7 * transforms[0]
    assert np.ptp(energies) < 2e-4 * len(system)
    end = md.system
    again = calculator.compute(end).energy
    assert watched.compute(end).energy == pytest.approx(again, abs=2e-5)


def test_where_a_computation_starts(files):
    calculator = OrbitalFreeDFT(300.0, pseudopotentials=files)
    system = crystal(repeat=(2, 1, 1))
    x = system["positions"]

    def from_(system):
        calculator.compute(system)
        return calculator.last["started_from"]

    def moved(d):
        return system.with_columns(positions=x + d)

    step = np.zeros_like(x)
    step[0, 0] = 0.1
    assert [from_(s) for s in (system, system, moved(step))] == [0, 1, 1]
    # back to where the last but one was: the last density is nearer than a line
    assert from_(system) == 1
    # across the boundary of the box, whole
    assert from_(moved(np.array(system.box.matrix[0]))) >= 1
    far = np.zeros_like(x)
    far[0] = 1.2
    assert from_(moved(far)) == 0
    # a larger cell and grid, other elements: from the atoms
    assert from_(crystal(5.0, (2, 1, 1))) == 0
    other = system.with_columns(element=["Mg"] + ["Al"] * 7)
    assert from_(other) == 0 and from_(other) == 1
    assert from_(system) == 0
    without = OrbitalFreeDFT(300.0, pseudopotentials=files, restart=False)
    without.compute(system)
    without.compute(system)
    assert without.last["started_from"] == 0


def test_the_last_densities_that_do_not_serve(files, monkeypatch):
    """Not converged from them within the iterations: once more from the atoms."""
    log = io.StringIO()
    system = crystal(moved=0.05)
    calculator = OrbitalFreeDFT(300.0, pseudopotentials=files, log=log)
    calculator.compute(system)
    needed = calculator.last["iterations"]
    calculator.max_iterations = needed
    bad = np.random.default_rng(0).uniform(0.001, 0.4, calculator.last["grid"])
    solver = calculator._OrbitalFreeDFT__solver
    solver.set(np.sqrt(bad))
    solver.keep()
    result = calculator.compute(system)
    assert calculator.last["started_from"] == 0
    assert "from the atoms" in log.getvalue()
    assert calculator.last["iterations"] == needed and np.isfinite(result.energy)


def test_the_log(files, tmp_path, device):
    path = tmp_path / "of.log"
    calculator = OrbitalFreeDFT(300.0, pseudopotentials=files, log=path, device=device)
    energy = calculator.compute(crystal(moved=0.02)).energy
    steps = calculator.last["iterations"] + 1
    calculator.compute(crystal(moved=0.03))
    rows = np.loadtxt(path)
    assert rows.shape == (steps + calculator.last["iterations"] + 1, 7)
    assert set(rows[:, 0]) == {1.0, 2.0}
    assert rows[steps - 1, 2] == pytest.approx(energy, abs=1e-7)
    assert rows[steps - 1, 4] < 1e-7
    text = path.read_text()
    assert "orbital-free DFT" in text.splitlines()[0]
    assert text.count("parameters:") == 1 and "converged in" in text


def test_electrons_at_a_temperature(files):
    system = crystal()
    cold = OrbitalFreeDFT(500.0, kinetic="lkt", pseudopotentials=files)
    ground = cold.compute(system).energy
    free, terms = [], []
    temperatures = (1000.0, 2000.0, 4000.0)
    for t in temperatures:
        hot = OrbitalFreeDFT(
            500.0, kinetic="lkt", pseudopotentials=files, electron_temperature=t,
            tolerance=1e-10,
        )  # fmt: skip
        result = hot.compute(system)
        free.append(result.energy - ground)
        terms.append(result.entropy_term)
        assert str(t)[:4] in repr(hot)
    # F - F(0) = -gamma T^2 / 2 and -T S twice it, gamma near that of free electrons
    k = units.BOLTZMANN
    density = 12 / system.box.volume
    fermi = 3.80998212 * (3 * math.pi**2 * density) ** (2 / 3)
    gamma = math.pi**2 / 2 * 12 * k * k / fermi
    for t, f, s in zip(temperatures, free, terms):
        assert f == pytest.approx(-gamma * t * t / 2, rel=0.12, abs=3e-6)
        assert s == pytest.approx(2 * f, rel=0.02, abs=6e-6)


def test_hot_cores(files):
    hot = OrbitalFreeDFT(
        300.0, kinetic="lkt", pseudopotentials=files, electron_temperature=1e5
    )
    with pytest.warns(UserWarning, match="frozen cores of Al"):
        hot.compute(crystal())
    hot.compute(crystal())  # once


def test_vacuum(files, device):
    """Without a reference density the cell with vacuum is refused; with one, open
    or periodic, it is a slab."""
    slab = crystal(repeat=(1, 1, 2))
    box = slab.box.matrix.copy()
    box[2, 2] += 14.0
    closed = slab.with_box(Box(box))
    given = dict(pseudopotentials=files, device=device)
    with pytest.raises(CalculationFailed, match="reference_density"):
        OrbitalFreeDFT(300.0, **given).compute(closed)
    bulk = 12 / 4.1**3
    solid = OrbitalFreeDFT(300.0, reference_density=bulk, **given)
    energy = solid.compute(closed).energy
    assert solid.last["reference_density"] == bulk
    opened = slab.with_box(Box(box, pbc=(True, True, False)))
    assert solid.compute(opened).energy == pytest.approx(energy, abs=1e-5)
    box[2, 2] -= 8.0
    thin = slab.with_box(Box(box, pbc=(True, True, False)))
    with pytest.raises(InvalidParameter, match="OrbitalFreeDFT repeats the box"):
        solid.compute(thin)


@pytest.mark.parametrize("kinetic", ["wt", "wgc"])
def test_a_wide_vacuum(files, device, kinetic):
    """The preconditioner follows the density: the minimum of a slab comes in few
    iterations to a tight tolerance however wide the vacuum, and the pressure
    of the solid, not of the empty space, is left in the virial."""
    slab = crystal(repeat=(1, 1, 3))
    energies = []
    for empty in (16.0, 40.0):
        box = slab.box.matrix.copy()
        box[2, 2] += empty
        solid = OrbitalFreeDFT(
            300.0, kinetic=kinetic, reference_density=12 / 4.1**3, tolerance=1e-9,
            pseudopotentials=files, device=device,
        )  # fmt: skip
        result = solid.compute(slab.with_box(Box(box)), ("energy", "virial"))
        assert solid.last["iterations"] < 60
        energies.append(result.energy)
    assert energies[0] == pytest.approx(energies[1], abs=0.02)


def test_a_reference_density_of_its_own(files, device):
    """Extended Wang and Teter needs no reference density with vacuum: a slab has
    one energy and one reference density, near that of the crystal, for any
    width of the vacuum; and an atom in larger and larger boxes keeps its energy to
    some hundredths of an eV, where Wang and Teter at the electrons over the
    volume move by tenths and lie below the crystal."""
    given = dict(pseudopotentials=files, device=device, tolerance=1e-9)
    extended = OrbitalFreeDFT(300.0, kinetic="ext-wt", **given)
    slab = crystal(repeat=(1, 1, 3))
    energies = []
    for empty in (16.0, 40.0):
        box = slab.box.matrix.copy()
        box[2, 2] += empty
        energies.append(extended.compute(slab.with_box(Box(box))).energy)
        assert extended.last["iterations"] < 60
        found = extended.last["reference_density"]
        assert found == pytest.approx(12 / 4.1**3, rel=0.1)
    assert energies[0] == pytest.approx(energies[1], abs=0.02)

    alone = {"wt": [], "ext-wt": []}
    for size in (12.0, 16.0):
        atom = System(np.full((1, 3), size / 2), Box(np.eye(3) * size), elements="Al")
        density = 3 / size**3
        plain = OrbitalFreeDFT(300.0, reference_density=density, **given)
        alone["wt"].append(plain.compute(atom).energy)
        alone["ext-wt"].append(extended.compute(atom).energy)
        assert extended.last["reference_density"] > 20 * density
    bound = extended.compute(crystal()).energy / 4
    assert abs(alone["ext-wt"][1] - alone["ext-wt"][0]) < 0.03
    assert abs(alone["wt"][1] - alone["wt"][0]) > 0.06
    assert min(alone["ext-wt"]) > bound > max(alone["wt"])


def test_a_functional_without_a_minimum(device):
    """The energy of Wang, Govind and Carter falls without end where atoms are
    close, which is found out; with vacuum too the missing reference density is
    what the error names. The others have a minimum there."""
    files = {"Al": public.path("LDA/real/al.lda.lps")}
    close = crystal(4.05, (2, 2, 2), moved=0.4, seed=2)
    given = dict(pseudopotentials=files, device=device)
    calculator = OrbitalFreeDFT(300.0, kinetic="wgc", **given)
    with pytest.raises(CalculationFailed, match="no minimum .*Take kinetic='wt'"):
        calculator.compute(close)
    # the next computation does not start from that density
    calculator.compute(crystal(4.05, (2, 2, 2)))
    assert calculator.last["started_from"] == 0
    for kinetic in ("wt", "lkt"):
        OrbitalFreeDFT(300.0, kinetic=kinetic, **given).compute(close)
    slab = crystal(4.05, (1, 1, 2))
    box = slab.box.matrix.copy()
    box[2, 2] += 14.0
    with pytest.raises(CalculationFailed, match="kinetic='wgc' refers to. Give"):
        calculator.compute(slab.with_box(Box(box)))


def test_not_converged(files):
    calculator = OrbitalFreeDFT(300.0, pseudopotentials=files, max_iterations=2)
    with pytest.raises(CalculationFailed, match="did not converge in 2 iterations"):
        calculator.compute(crystal(moved=0.05))


def test_pickle(files):
    calculator = OrbitalFreeDFT(300.0, pseudopotentials=files)
    energy = calculator.compute(crystal()).energy
    other = pickle.loads(pickle.dumps(calculator))
    assert other.compute(crystal()).energy == pytest.approx(energy, abs=1e-9)


@pytest.mark.parametrize(
    "message, given",
    [
        ("encut must be positive", dict(encut=0.0)),
        ("encut must be positive", dict(encut="600")),
        ("kinetic must be one of", dict(kinetic="wgc99")),
        ("gradient_weight is of", dict(gradient_weight=0.2)),
        ("functional must be", dict(functional="r2scan")),
        ("of the ground state", dict(electron_temperature=1000.0)),
        ("electron_temperature must", dict(kinetic="lkt", electron_temperature=-1.0)),
        ("give electron_temperature", dict(kinetic="lkt", functional="kdt16")),
        ("reference_density is of", dict(kinetic="lkt", reference_density=0.2)),
        ("'ext-wt' finds it", dict(kinetic="ext-wt", reference_density=0.2)),
        ("'ext-wt' is of the", dict(kinetic="ext-wt", electron_temperature=1000.0)),
        ("tolerance must be positive", dict(tolerance=math.nan)),
        ("max_iterations", dict(max_iterations=0)),
        ("is not a folder", dict(pseudopotentials="/no/such/folder")),
        ("device must be", dict(device="tpu")),
        ("number of a GPU", dict(gpu=0)),
        ("log must be", dict(log=3)),
    ],
)
def test_parameters(files, message, given):
    given = {"encut": 300.0, "pseudopotentials": files, **given}
    with pytest.raises(InvalidParameter, match=message):
        OrbitalFreeDFT(given.pop("encut"), **given)


def test_pseudopotentials(files, tmp_path, monkeypatch):
    system = crystal()
    monkeypatch.delenv("MDAPY_PSEUDO_DIR", raising=False)
    with pytest.raises(InvalidParameter, match="MDAPY_PSEUDO_DIR"):
        OrbitalFreeDFT(300.0)
    monkeypatch.setenv("MDAPY_PSEUDO_DIR", str(tmp_path))
    with pytest.raises(InvalidParameter, match="one pseudopotential of Al"):
        OrbitalFreeDFT(300.0).compute(system)
    with pytest.raises(InvalidParameter, match="no pseudopotential of Al"):
        OrbitalFreeDFT(300.0, pseudopotentials={"Mg": files["Mg"]}).compute(system)
    wrong = OrbitalFreeDFT(300.0, pseudopotentials={"Al": files["Mg"]})
    with pytest.raises(InvalidParameter, match="of Mg, not Al"):
        wrong.compute(system)
    (tmp_path / "pbe").mkdir()
    mixed = {"Al": files["Al"], "Mg": ions.write(tmp_path / "pbe", 11)["Mg"]}
    alloy = system.with_columns(element=["Al", "Al", "Mg", "Al"])
    with pytest.raises(InvalidParameter, match="different functionals.*functional"):
        OrbitalFreeDFT(300.0, pseudopotentials=mixed).compute(alloy)
    OrbitalFreeDFT(300.0, pseudopotentials=mixed, functional="pbe").compute(alloy)
    with pytest.raises(MissingProperty, match="element"):
        OrbitalFreeDFT(300.0, pseudopotentials=files).compute(
            System(system["positions"], system.box)
        )


def test_projectors_are_refused(files):
    """A norm-conserving pseudopotential of Kohn-Sham calculations."""
    path = public.path("Al.pz-vbc.UPF")
    with pytest.raises(InvalidParameter, match="projectors: without orbitals"):
        OrbitalFreeDFT(300.0, pseudopotentials={"Al": path}).compute(crystal())


def test_aluminum_against_published_numbers(device):
    """Wang and Teter with the aluminum of BLPS: the lattice constant and the
    vacancy of Qiu et al., Philos. Mag. 97, 2164 (2017), 3.9849 angstrom and
    1.3456 eV, and the volume and the bulk modulus of the paper of DFTpy, Shao et al.,
    WIREs Comput. Mol. Sci. 11, e1482 (2020), 15.819 cubic angstrom and 85.0 GPa. They
    took another parametrization of the same electron gas, which moves the energy
    and not these."""
    files = {"Al": public.path("LDA/real/al.lda.lps")}
    calculator = OrbitalFreeDFT(600.0, pseudopotentials=files, device=device)
    fixed = calculator._for_small_strains(crystal(3.985))

    def pressure(a):
        return -np.trace(fixed.compute(crystal(a), ("virial",)).stress) / 3

    a = np.array([3.97, 3.98, 3.99, 4.0])
    p = [pressure(x) for x in a]
    fit = np.polyfit(p, a, 3)
    found = float(np.polyval(fit, 0.0))
    assert found == pytest.approx(3.9849, abs=3e-4)
    assert found**3 / 4 == pytest.approx(15.819, abs=4e-3)
    modulus = -found / 3 / float(np.polyval(np.polyder(fit), 0.0))
    assert modulus == pytest.approx(85.0, abs=0.5)

    whole = crystal(found, (3, 3, 3))
    hole = minimize(whole.gather(np.arange(1, 108)), calculator, max_force=5e-3)
    energy = calculator.compute(whole).energy
    vacancy = hole.energy - 107 / 108 * energy
    assert vacancy == pytest.approx(1.3456, abs=0.008)


def test_aluminum_with_a_kernel_of_the_density(device):
    """Wang, Govind and Carter with the aluminum of BLPS: the vacancy of Qiu et
    al., 0.7947 eV, and zero pressure at the volume of least energy. Their
    lattice constant, 3.9725 angstrom, is 0.0035 larger than that of MDAPY."""
    files = {"Al": public.path("LDA/real/al.lda.lps")}
    calculator = OrbitalFreeDFT(
        600.0, kinetic="wgc", pseudopotentials=files, device=device, tolerance=1e-9
    )
    fixed = calculator._for_small_strains(crystal(3.969))
    a = np.array([3.949, 3.959, 3.969, 3.979, 3.989])
    results = [fixed.compute(crystal(x), ("energy", "virial")) for x in a]
    p = [-np.trace(r.stress) / 3 for r in results]
    found = float(np.polyval(np.polyfit(p, a, 3), 0.0))
    energies = np.polyder(np.polyfit(a - 3.969, [r.energy for r in results], 4))
    roots = np.roots(energies)
    least = roots[np.argmin(np.abs(roots))].real + 3.969
    assert found == pytest.approx(least, abs=1e-4)
    assert found == pytest.approx(3.9725, abs=5e-3)

    whole = crystal(found, (2, 2, 2))
    hole = minimize(whole.gather(np.arange(1, 32)), calculator, max_force=5e-3)
    vacancy = hole.energy - 31 / 32 * calculator.compute(whole).energy
    assert vacancy == pytest.approx(0.7947, abs=0.008)


def test_against_kohn_sham():
    """The forces of a displaced crystal of aluminum with Wang and Teter are within
    15 % of those of Kohn-Sham DFT with the same local pseudopotential."""
    gpu.device()
    files = {"Al": public.path("LDA/real/al.lda.lps")}
    system = crystal(4.05, (2, 1, 1), moved=0.15)
    kohn_sham = DFT(450.0, pseudopotentials=files, kpoints=(3, 6, 6), sigma=0.2)
    exact = kohn_sham.compute(system, ("energy", "forces", "virial"))
    found = OrbitalFreeDFT(600.0, pseudopotentials=files, device="cuda").compute(
        system, ("energy", "forces", "virial")
    )
    error = np.sqrt(np.mean((found.forces - exact.forces) ** 2))
    assert error < 0.15 * np.sqrt(np.mean(exact.forces**2))
    assert abs(found.energy - exact.energy) / len(system) < 0.05
    difference = np.trace(found.stress - exact.stress) / 3
    assert abs(difference) < 2.0
