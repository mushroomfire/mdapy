# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Virtual changes of element on the GPU against those of the processor, which
are tested against whole energies: for every part of the potentials, in boxes
with several images of an atom in reach and in systems of more atoms than are
computed at once. Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP, NEP, _gpu
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SwapAtoms

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from properties.test_virtual_change import quiet  # noqa: E402
from simulation import test_swap as fixed  # noqa: E402
from simulation import test_swap_mirap as mirap  # noqa: E402
from simulation import test_swap_nep as nep  # noqa: E402

from calculators.eam_files import write_setfl  # noqa: E402
from calculators.mirap_files_of_any_size import write_mirap  # noqa: E402
from calculators.nep_files import write_nep  # noqa: E402

files = mirap.potentials  # the models of the tests of the processor

_NEP = nep._MODELS | {"high": {"l_max": (6, 2, 1)}}
_MIRAP = tuple(name for name in mirap._MODELS if name != "experts") + ("large",)
_NAMES = (
    "eam alloy",
    "eam fs",
    *(f"nep {name}" for name in _NEP),
    *(f"mirap {name}" for name in _MIRAP),
)


@pytest.fixture(scope="module")
def potentials(files, tmp_path_factory):
    """Each on the processor and on the GPU."""
    folder = tmp_path_factory.mktemp("potentials")
    out = {}
    for name in ("alloy", "fs"):
        write_setfl(folder / name, fs=name == "fs")
        out[f"eam {name}"] = EAM(folder / name), EAM(folder / name, device="cuda")
    for name, options in _NEP.items():
        path = write_nep(folder / f"nep_{name}", **options)
        out[f"nep {name}"] = NEP(path), NEP(path, device="cuda")
    large = ((32, 20, 16, 12, 8), (10, 6, 4, 3), (40, 32, 24))
    models = files | {"large": MIRAP(write_mirap(folder / "large.txt", *large))}
    for name in _MIRAP:
        cpu = models[name]
        out[f"mirap {name}"] = cpu, MIRAP(cpu.path, device="cuda")
    return out


def the_same(cpu, gpu, system, elements):
    one, two = (quiet([system], p, elements, 1000.0) for p in (cpu, gpu))
    for way in ("forward_changes", "backward_changes"):
        a, b = getattr(one, way), getattr(two, way)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-9)
    changes = np.concatenate([one.forward_changes[0], one.backward_changes[0]])
    assert np.abs(changes).max() > 1e-3
    assert two.excess == pytest.approx(one.excess, abs=1e-9)


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize(
    "cells, matrix, pbc",
    [
        ((1, 1, 1), None, (True, True, True)),  # several images of an atom in reach
        ((2, 2, 1), None, (True, True, True)),
        ((3, 3, 3), None, (True, False, False)),
        ((2, 3, 3), [[1, 0, 0], [0.3, 1, 0], [-0.2, 0.25, 1]], (True, True, True)),
        ((8, 8, 8), None, (True, True, True)),  # 2048 atoms, two batches
    ],
)
def test_the_changes_of_the_processor(potentials, name, cells, matrix, pbc):
    matrix = None if matrix is None else np.array(matrix, dtype=float)
    three = name.startswith("mirap")
    system = (mirap.alloy if three else fixed.alloy)(
        cells, seed=3, shake=0.2, matrix=matrix, pbc=pbc
    )
    the_same(*potentials[name], system, ("Co", "Ni") if three else ("Cu", "Ni"))


@pytest.mark.parametrize("name", ["eam alloy", "nep cutoffs", "mirap uneven"])
def test_frames_of_the_dynamics(potentials, name):
    """Of an alloy with swaps, and of a pure crystal, whose dynamics hold a model
    of its element alone while the changes need another: the run goes on as
    without them."""
    cpu, gpu = potentials[name]
    one, other = ("Ni", "Co") if name.startswith("mirap") else ("Ni", "Cu")
    pure = build_crystal("fcc", 3.56, elements=one, repeat=(4, 4, 4))
    mixed = pure.with_columns(
        element=np.where(np.arange(len(pure)) % 3 == 0, other, one)
    )
    for system, controls in (
        (pure, None),
        (mixed, [SwapAtoms(every=5, swaps=50, temperature=900.0, seed=2)]),
    ):
        ends = []
        for tried in (False, True):
            md = MolecularDynamics(system, gpu, timestep=0.001)
            md.velocities(600.0, seed=1)
            frames = md.iterate(40, save_every=10, controls=controls)
            if tried:
                kept = []

                def passed(frames=frames, kept=kept):
                    for frame in frames:
                        kept.append(frame)
                        yield frame

                there = quiet(passed(), gpu, (one, other), 900.0)
                here = quiet(kept, cpu, (one, other), 900.0)
                np.testing.assert_allclose(
                    there.forward_changes, here.forward_changes, rtol=0, atol=1e-9
                )
            else:
                for _ in frames:
                    pass
            ends.append(md.system["positions"])
        np.testing.assert_allclose(*ends, rtol=0, atol=1e-9)


def test_a_chain_without_pairs(potentials):
    """It takes changes of single atoms, those there are, and no swaps."""
    _, gpu = potentials["eam alloy"]
    system = fixed.alloy((2, 2, 2))
    neighbors = fixed.NeighborList.build(system, gpu.cutoff)
    chain = gpu._swap_chain(system, neighbors, [], None, 0)
    with pytest.raises(ValueError, match="need a pair of species"):
        chain.run(1, 0, 0.1)
    with pytest.raises(ValueError, match="no such atom"):
        chain.changes(np.array([0, 32]), np.zeros(2, dtype=np.int32))
    with pytest.raises(ValueError, match="a species for each atom"):
        chain.changes(np.array([0, 1]), np.zeros(1, dtype=np.int32))
