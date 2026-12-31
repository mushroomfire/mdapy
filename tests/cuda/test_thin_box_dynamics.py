# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamics on the GPU in boxes thinner than the cutoff and the skin, down
to one atom, where the potentials compute in a supercell on the device: the runs
of the processor in double precision, with every ensemble and what the controls
do, while the box becomes thin and thick again; the swaps of atoms with all
their images; and the energy in mixed precision. Skipped without the GPU part
of MDAPY or a device."""

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP, NEP, Overlay, StillingerWeber, _gpu
from mdapy.simulation import MolecularDynamics, ParallelTempering, minimize
from mdapy.simulation.controls import SwapAtoms
from mdapy.simulation.monte_carlo import swap_monte_carlo
from mdapy.transform import replicate

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from simulation import thin_boxes  # noqa: E402

from cuda import swaps  # noqa: E402

from calculators.mirap_files_of_any_size import write_mirap  # noqa: E402
from calculators.nep_files import write_nep  # noqa: E402
from calculators.potential_files import write_sw  # noqa: E402

ON = {"device": "cuda", "precision": "double"}
ELEMENTS = ("Cu", "Ni")


@pytest.mark.parametrize("name", thin_boxes.ENSEMBLES)
def test_the_ensembles(name):
    thin_boxes.ensemble(ON, name, 200)


@pytest.mark.parametrize("name", ["nphug", "msst"])
def test_shocks(name):
    thin_boxes.shock(ON, name, 200)


def test_a_box_that_becomes_thin_and_thick_again():
    thin_boxes.through_the_reach(ON, 200)


def test_a_box_whose_copies_change():
    thin_boxes.deformed(ON, 80)


def test_partly_periodic_boxes():
    thin_boxes.partly_periodic(ON, 200)


def test_one_atom():
    thin_boxes.one_atom(ON, 100)


def test_the_controls():
    thin_boxes.controlled(ON, 200)


@pytest.mark.parametrize("target", ["ufm", "springs", "gas"])
def test_a_switch(target):
    thin_boxes.switched(ON, target, 200)


def test_the_heat_flux():
    thin_boxes.heat(ON, 200)


def test_electronic_stopping():
    thin_boxes.stopped(ON, 100)


@pytest.mark.parametrize("name", thin_boxes.MOMENTS)
def test_moments(name):
    thin_boxes.moments(ON, name, 40)


def test_a_restart(tmp_path):
    thin_boxes.restarted(ON, tmp_path / "md.restart", 200)


def test_atoms_that_arrive():
    thin_boxes.arrivals(ON, 200)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("thin")
    sizes = [32, 20, 12], [8, 4], [32]
    return {
        "nep": write_nep(folder / "nep.txt", zbl="universal"),
        "mirap": write_mirap(folder / "m.txt", *sizes),
        "mirap x": write_mirap(folder / "x.txt", [8, 6, 4], [3, 2], [16], equivariant={}),
        "sw": write_sw(folder / "SiGe.sw", ("Si", "Ge")),
    }  # fmt: skip


def with_elements(system, elements):
    kinds = np.asarray(elements)[np.arange(len(system)) % len(elements)]
    return system.with_columns(element=list(kinds))


@pytest.mark.parametrize("repeat", [(1, 1, 1), (2, 2, 2)])
@pytest.mark.parametrize("name", ["nep", "mirap", "sw"])
def test_the_potentials(files, name, repeat):
    """Four atoms and 32 atoms in a slanted box that a barostat moves."""
    elements = {"nep": ELEMENTS, "mirap": ("Cr", "Co"), "sw": ("Si", "Ge")}[name]
    kind = {"nep": NEP, "mirap": MIRAP, "sw": StillingerWeber}[name]
    a = 5.43 if name == "sw" else 3.6
    structure = "diamond" if name == "sw" else "fcc"
    if name == "sw":
        system = build_crystal(structure, a, elements="Si", repeat=(1, 1, repeat[0]))
    else:
        system = thin_boxes.cell(repeat, tilt=0.2, a=3.3)
    thin_boxes.both(
        with_elements(system, elements), ON, 100,
        lambda **on: kind(files[name], **on), timestep=0.001, start=300.0,
        ensemble="npt", temperature=300.0, pressure=0.0, barostat="tri",
    )  # fmt: skip


def test_mirap_x_as_in_the_box_repeated(files):
    """MIRAP-X, which the processor does not compute: the run of the box
    repeated, thick enough, whose copies move alike."""
    potential = MIRAP(files["mirap x"], **ON)
    system = with_elements(thin_boxes.cell((1, 2, 2)), ("Cr", "Ni"))
    rng = np.random.default_rng(1)
    v = rng.normal(0.0, 3.0, (len(system), 3))
    system = system.with_columns(velocities=v - v.mean(axis=0))
    reach = potential.cutoff + _gpu.SKIN
    copies = _gpu.copies_for(system.box, reach)
    assert copies != (1, 1, 1)
    options = {"timestep": 0.0005, "start": None}
    a, ta = thin_boxes.run(system, potential, 40, **options)
    b, tb = thin_boxes.run(replicate(system, copies), potential, 40, **options)
    count = int(np.prod(copies))
    n = len(system)
    np.testing.assert_allclose(
        ta["potential_energy"], tb["potential_energy"] / count, rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(ta["pressure"], tb["pressure"], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(a["velocities"], b["velocities"][:n], atol=1e-7)


@pytest.mark.parametrize("name", ["eam", "nep", "mirap"])
def test_mixed_precision_keeps_the_energy(files, name):
    potential, elements = {
        "eam": lambda: (EAM.zhou(ELEMENTS, device="cuda"), ELEMENTS),
        "nep": lambda: (NEP(files["nep"], device="cuda"), ELEMENTS),
        "mirap": lambda: (MIRAP(files["mirap"], device="cuda"), ("Cr", "Co")),
    }[name]()
    system = with_elements(thin_boxes.cell((1, 1, 2)), elements)
    _, thermo = thin_boxes.run(
        system, potential, 2000, timestep=0.0005, start=300.0, thermo=50
    )
    total = thermo["total_energy"].to_numpy()
    moved = np.ptp(thermo["kinetic_energy"].to_numpy())
    assert np.ptp(total) < 0.02 * moved


# -- swaps ------------------------------------------------------------------------


def swapping(files, name):
    """The potential on the processor and on the GPU, and 32 atoms of two
    elements in a box thinner than its reach."""
    kind, path, elements = {
        "eam": (None, None, ELEMENTS),
        "nep": (NEP, files["nep"], ELEMENTS),
        "mirap": (MIRAP, files["mirap"], ("Cr", "Co")),
    }[name]
    if kind is None:
        pair = EAM.zhou(ELEMENTS), EAM.zhou(ELEMENTS, **ON)
    else:
        pair = kind(path), kind(path, **ON)
    cube = thin_boxes.cell((2, 2, 2), a=3.3)
    system = with_elements(
        cube if kind is None else thin_boxes.cell((1, 2, 4)), elements
    )
    assert system.box.thickness.min() < pair[0].cutoff + _gpu.SKIN
    masses = {"Cu": 63.546, "Ni": 58.693, "Cr": 51.996, "Co": 58.933}
    return *pair, system.with_columns(mass=[masses[e] for e in system["element"]])


@pytest.mark.parametrize("name", ["eam", "nep", "mirap"])
def test_swap_monte_carlo(files, name):
    """The energy of each record is that of the whole system computed anew by
    the chain, and at the end by the processor."""
    cpu, gpu, system = swapping(files, name)
    out = [
        swap_monte_carlo(system, p, temperature=2000.0, swaps=300, seed=5)
        for p in (cpu, gpu)
    ]
    a, b = out
    assert b.accepted > 5
    assert a.records["accepted"].equals(b.records["accepted"])
    np.testing.assert_allclose(a.records["energy"], b.records["energy"], atol=1e-8)
    assert (a.system["element"] == b.system["element"]).all()
    whole = cpu.compute(b.system).energy
    assert b.records["energy"][-1] == pytest.approx(whole, abs=1e-8)


@pytest.mark.parametrize("max_distance", [None, 2.8])
@pytest.mark.parametrize("name", ["eam", "nep", "mirap"])
def test_swaps_in_the_dynamics(files, name, max_distance, tmp_path):
    cpu, gpu, system = swapping(files, name)
    temperature = 20000.0 if name == "mirap" else 3000.0  # so that some are accepted
    control = SwapAtoms(every=8, swaps=40, temperature=temperature, seed=6, name="mc",
                        max_distance=max_distance)  # fmt: skip
    swaps.same_run(cpu, gpu, system, control, tmp_path / "md.restart")


def test_swaps_while_the_box_crosses_the_reach():
    """The chain of the device and that of a thin box in one run."""
    system = thin_boxes.cell((2, 2, 2), a=3.38, shake=0.0)
    reach = EAM.zhou(ELEMENTS).cutoff + _gpu.SKIN
    out = []
    for potential in (EAM.zhou(ELEMENTS, **ON), EAM.zhou(ELEMENTS)):
        md = MolecularDynamics(system, potential, timestep=0.002)
        md.velocities(300.0, seed=1)
        control = SwapAtoms(every=5, swaps=40, temperature=2000.0, seed=6, name="mc")
        md.run(100, thermo=20, controls=control, ensemble="npt", temperature=300.0,
               pressure=60.0, barostat_damping=0.1)  # fmt: skip
        out.append((md.system, md.thermo))
    thickness = np.cbrt(out[0][1]["volume"].to_numpy())
    assert thickness.min() < reach < thickness.max()
    thin_boxes.same(*out, columns=("mc_energy",))
    assert (out[0][0]["element"] == out[1][0]["element"]).all()


# -- what runs through the dynamics -----------------------------------------------


def test_parallel_tempering():
    done = []
    for options in (ON, {}):
        pt = ParallelTempering(thin_boxes.cell((1, 1, 2)), EAM.zhou(ELEMENTS, **options),
                               [600, 700, 800], timestep=0.002, seed=2)  # fmt: skip
        pt.run(100, exchange_every=5, ensemble="npt", pressure=0.0, thermo=20)
        done.append((pt.exchanges, pt.systems))
    (a, xa), (b, xb) = done
    assert a.equals(b) and a["accepted"].sum() > 5
    for x, y in zip(xa, xb):
        assert thin_boxes.away(x, y) < 1e-7


def test_path_integrals():
    out = []
    for options in (ON, {}):
        eam = EAM.zhou(ELEMENTS, **options)
        system = thin_boxes.cell((1, 1, 2))
        with MolecularDynamics(system, eam, timestep=0.002, beads=3) as md:
            md.velocities(100.0, seed=1)
            md.run(50, temperature=100.0, seed=2, thermo=10, ensemble="npt",
                   thermostat="langevin",
                   pressure=0.0)  # fmt: skip
            out.append((md.system, md.thermo))
    thin_boxes.same(*out)


def test_minimize_with_the_cell():
    system = thin_boxes.cell((1, 1, 1), tilt=0.1)
    a, b = (
        minimize(system, EAM.zhou(ELEMENTS, **o), cell="full", max_force=1e-4)
        for o in (ON, {})
    )
    assert a.converged and b.converged and a.steps == b.steps
    assert a.energy == pytest.approx(b.energy, abs=1e-9)
    np.testing.assert_allclose(a.system.box.matrix, b.system.box.matrix, atol=1e-7)


def test_an_overlay_with_a_longer_cutoff():
    from mdapy.calculators import LennardJones

    def make(**options):
        lj = LennardJones(
            {e: (0.005, 3.0) for e in ELEMENTS}, 9.0, shift=True, **options
        )
        return Overlay([EAM.zhou(ELEMENTS, **options), lj])

    thin_boxes.both(thin_boxes.cell((1, 2, 3)), ON, 100, make, ensemble="npt",
                    temperature=300.0, pressure=0.0, barostat="aniso")  # fmt: skip
