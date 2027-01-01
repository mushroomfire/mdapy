# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Force-bias Monte Carlo on the GPU: the moves of the processor, by the
function and between the steps of molecular dynamics, to the rounding of the
forces, and the energy it keeps. Films that grow are in test_deposit.py.
Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, _gpu
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import (
    ChangeElements,
    ForceBias,
    Hold,
    Langevin,
    Move,
    SwapAtoms,
)
from mdapy.simulation.monte_carlo import force_bias_monte_carlo

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from simulation import processes  # noqa: E402

ELEMENTS = ["Cu", "Ni"]


def crystal(repeat=8):
    """Copper and nickel at random, the box not along the axes."""
    system = build_crystal("fcc", 3.57, elements="Cu", repeat=(repeat,) * 3)
    turn, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    matrix = system.box.matrix @ turn
    system = system.with_box(mdapy.Box(matrix), scale_positions=True)
    kinds = np.random.default_rng(0).choice(ELEMENTS, len(system))
    return system.with_columns(element=list(kinds))


def gap(a, b):
    return np.abs(a.box.minimum_image(a["positions"] - b["positions"])).max()


@pytest.mark.parametrize("precision, within", [("double", 1e-9), ("mixed", 1e-4)])
@pytest.mark.parametrize("still", [False, True])
def test_the_moves_of_the_processor(precision, within, still):
    """Of every atom, and of a mask with atoms that move along some axes."""
    system, mask = crystal(), None
    if still:
        mask = np.arange(len(system)) % 5 > 0
        movable = np.random.default_rng(2).random((len(system), 3)) > 0.2
        system = system.with_columns(movable=movable)
    options = {"temperature": 700.0, "moves": 40, "max_move": 0.12, "mask": mask,
               "record_every": 10, "seed": 6}  # fmt: skip
    a = force_bias_monte_carlo(system, EAM.zhou(ELEMENTS), **options)
    b = force_bias_monte_carlo(
        system, EAM.zhou(ELEMENTS, device="cuda", precision=precision), **options
    )
    assert gap(a.system, b.system) < within
    assert gap(a.system, system) > 0.3
    for name in ("energy", "sampled_temperature"):
        np.testing.assert_allclose(b.records[name], a.records[name], rtol=100 * within)


def test_between_the_steps_as_on_the_processor():
    system = crystal()
    groups = np.arange(len(system)) % 4

    def run(potential):
        controls = [
            Hold(groups == 0, directions="x"),
            Move(groups == 1, (0.5, 0.0, 0.2), name="driven"),
            Langevin(groups == 2, 500.0, damping=0.1, seed=3),
            ForceBias(every=10, moves=4, max_move=0.1, temperature=500.0, seed=5,
                      mask=groups != 3, name="mc"),
        ]  # fmt: skip
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(500, seed=1)
            md.run(40, thermo=10, controls=controls)
            md.run(20, thermo=10, ensemble="npt", temperature=500, pressure=0.0,
                   controls=[ForceBias(every=5, moves=2, max_move=0.1, seed=5)])  # fmt: skip
            return md.system, md.thermo

    a, ta = run(EAM.zhou(ELEMENTS))
    b, tb = run(EAM.zhou(ELEMENTS, device="cuda", precision="double"))
    assert gap(a, b) < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], atol=1e-6)
    for name in ("mc_energy", "mc_sampled_temperature", "potential_energy"):
        np.testing.assert_allclose(tb[name].to_numpy(), ta[name].to_numpy(), rtol=1e-7,
                                   atol=1e-7)  # fmt: skip


def test_the_energy_of_both():
    """Long after the two runs parted, the same mean energy."""
    system = crystal(6)
    means = []
    for potential in (EAM.zhou(ELEMENTS), EAM.zhou(ELEMENTS, device="cuda")):
        records = force_bias_monte_carlo(
            system, potential, temperature=600.0, moves=6000, max_move=0.12,
            record_every=10, seed=len(means),
        ).records["energy"].to_numpy()[100:]  # fmt: skip
        parts = records[: records.size // 10 * 10].reshape(10, -1).mean(axis=1)
        means.append((parts.mean(), parts.std(ddof=1) / 10**0.5))
    (a, da), (b, db) = means
    print("energies", means)
    assert abs(a - b) < 4 * np.hypot(da, db)
    assert np.hypot(da, db) < 2e-3 * len(system)


@pytest.mark.parametrize("size", [2, 4])
def test_split_among_processes(monkeypatch, size):
    """Each holds its atoms on the GPU, which they share here: the run of one."""
    system = build_crystal("fcc", 3.615, elements="Cu", repeat=(9, 9, 9))
    z = system["positions"][:, 2]
    controls = [
        Hold(z < 2.0),
        ForceBias(every=10, moves=4, max_move=0.1, seed=3, mask=z > 4.0, name="mc"),
    ]
    monkeypatch.setenv("MDAPY_GPU_AWARE_MPI", "0")

    def run(rank):
        potential = EAM.zhou(["Cu"], device="cuda", precision="double")
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(300, seed=1)
            md.run(40, thermo=10, ensemble="nvt", temperature=300, controls=controls)
            return md.system, md.thermo

    one, thermo = run(None)
    for other, records in processes.run(size, run, monkeypatch):
        assert gap(one, other) < 1e-8
        np.testing.assert_allclose(one["velocities"], other["velocities"], atol=1e-7)
        for name in ("mc_energy", "mc_sampled_temperature"):
            np.testing.assert_allclose(
                records[name].to_numpy(), thermo[name].to_numpy(), rtol=1e-8, atol=1e-8
            )


def test_after_changes_of_element():
    """The masses that the atoms have after swaps and changes of element, the
    elements of the processor too."""
    system = crystal()

    def run(potential):
        controls = [
            SwapAtoms(every=10, swaps=200, temperature=900.0, seed=1),
            ChangeElements(every=10, changes=400, temperature=900.0, seed=2,
                           chemical_potentials={"Cu": 3.5, "Ni": 4.4}),
            ForceBias(every=10, moves=3, max_move=0.1, temperature=900.0, seed=3),
        ]  # fmt: skip
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(900, seed=1)
            md.run(30, controls=controls)
            return md.system

    a = run(EAM.zhou(ELEMENTS))
    b = run(EAM.zhou(ELEMENTS, device="cuda", precision="double"))
    assert (a["element"] == b["element"]).all()
    assert (a["element"] == "Cu").sum() != (system["element"] == "Cu").sum()
    assert gap(a, b) < 1e-7
