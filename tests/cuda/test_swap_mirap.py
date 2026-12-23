# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Monte Carlo of swaps with MIRAP on the GPU: the chain of the processor swap
by swap, whole energies of the processor, what the kept values gather, the
enumerated transition matrix of a small ring, and SwapAtoms in the dynamics; with
the readout by teams of atoms and by a thread for each. Skipped without the GPU
part of MDAPY or a device."""

from functools import partial

import numpy as np
import pytest

from mdapy.calculators import MIRAP, _gpu
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SwapAtoms

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from simulation import test_swap as fixed  # noqa: E402
from simulation import test_swap_mirap as mirap  # noqa: E402

from cuda import swaps  # noqa: E402

files = mirap.potentials  # the models of the tests of the processor


def written(path, widths, ranks, hidden, norm=True, seed=0):
    """A model file of random numbers with these channels of the degrees, ranks of
    their probes and layers of neurons; norm, whether the norms of the moments
    are features."""
    rng = np.random.default_rng(seed)

    def row(name, values, scale):
        values = scale * np.ravel(values)
        return " ".join([name, *(repr(float(v)) for v in values)])

    top, basis, types = len(widths), 6, 3
    lines = ["mirap 4", "types 3 Cr Co Ni", "cutoff 5.0 4.0", f"basis {basis}"]
    lines.append(" ".join(map(str, ["widths", top, *widths])))
    size = types**2 * basis
    lines.append(row("coef_rad", rng.normal(size=size * widths[0]), 0.5))
    lines.append(row("coef_ang", rng.normal(size=size * widths[1]), 0.5))
    for degree, w in enumerate(widths[1:], 1):
        lines.append(row(f"mix {degree} {w}", rng.normal(size=w * w), 0.2))
    for degree, (w, k) in enumerate(zip(widths[1:], ranks, strict=True), 1):
        lines.append(row(f"probe {degree} {w} {k}", rng.normal(size=w * k), 0.5))
    lines += [f"features {top + norm}", f"scalar {widths[0]}"]
    dim = widths[0] + 2 * norm
    for degree, w in enumerate(widths[1:], 1):
        lines.append(f"gram {degree} {w * (w + 1) // 2}")
        for a in range(w):
            lines += [
                f"{a} {b} {1 if a == b else 1.4142135381698608}" for b in range(a, w)
            ]
        dim += w * (w + 1) // 2
    if norm:
        lines.append("norm")
    lines.append(f"descriptor {dim}")
    lines.append(row("q_mean", rng.normal(size=dim), 1.0))
    lines.append(row("q_inv_std", rng.uniform(0.3, 1.0, dim), 1.0))
    lines.append(" ".join(map(str, ["fitting", len(hidden), *hidden])))
    before = dim
    for n, width in enumerate(hidden):
        lines.append(row("", rng.normal(size=before * width), before**-0.5))
        lines.append(row("", rng.normal(size=(1 if n else types) * width), 0.3))
        before = width
    lines.append(row("", rng.normal(size=types * before), 0.3))
    lines.append(row("", [-9.0, -7.0, -5.0], 1.0))
    lines += [row("linear", rng.normal(size=types * dim), 0.01), "end"]
    path.write_text("\n".join(lines) + "\n")
    return path


_MODELS = (*mirap._MODELS, "large", "no_norm")


@pytest.fixture(scope="module")
def potentials(files, tmp_path_factory):
    """Each model on the processor and on the GPU."""
    folder = tmp_path_factory.mktemp("mirap")
    out = dict(files)
    for name, options in {
        # too many moments for the shared memory of a block with 32 atoms, in
        # double precision; and three layers of neurons
        "large": ((32, 20, 16, 12, 8), (10, 6, 4, 3), (40, 32, 24)),
        "no_norm": ((8, 6, 4), (2, 2), (16, 8), False),
    }.items():
        out[name] = MIRAP(written(folder / f"{name}.txt", *options))
    # the swaps are in double precision with a potential in mixed too
    precision = {"plain": "mixed"}
    return {
        name: (
            cpu,
            MIRAP(cpu.path, device="cuda", precision=precision.get(name, "double")),
        )
        for name, cpu in out.items()
    }


@pytest.fixture(params=["teams", "small teams", "threads"])
def way(request, monkeypatch):
    """The readout by teams of as many atoms as fit, 32 or 16; of 16, and so few
    atoms at once that a batch is cut; and by a thread for each atom."""
    options = {
        "teams": {},
        "small teams": {"team": 16, "at_once": 300},
        "threads": {"team": 0, "at_once": 1000},
    }[request.param]
    monkeypatch.setattr(cuda, "SwapChain", partial(cuda.SwapChain, **options))


@pytest.mark.parametrize("max_distance", [None, 3.1])
@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize(
    "a, cells, size, matrix, pbc",
    [
        (3.56, (10, 10, 10), None, None, (True, True, True)),
        (3.56, (8, 8, 8), 100, [[1, 0, 0], [0.2, 1, 0], [0.1, 0, 1]], (True,) * 3),
        (3.56, (6, 6, 5), 10, None, (True, True, False)),
        (3.56, (1, 2, 3), 1, None, (True, True, True)),  # images of an atom
        # rows longer than there are atoms
        (3.0, (2, 2, 2), 3, None, (True, True, True)),
    ],
)
def test_the_chain_of_the_processor(
    potentials, way, name, a, cells, size, matrix, pbc, max_distance
):
    matrix = None if matrix is None else np.array(matrix, dtype=float)
    system = mirap.alloy(cells, seed=3, a=a, matrix=matrix, pbc=pbc)
    # of the experts too the weights are those of all the atoms
    mask = np.random.default_rng(1).random(len(system)) < 0.9
    swaps.same_chain(
        *potentials[name], system, size=size, mask=mask, max_distance=max_distance
    )


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize(
    "a, cells",
    [(3.56, (1, 1, 1)), (3.56, (2, 2, 1)), (3.56, (4, 4, 4)), (2.9, (3,) * 3)],
)
def test_one_swap_changes_the_whole_energy_by_as_much(potentials, way, name, a, cells):
    swaps.one_swap(*potentials[name], mirap.alloy(cells, seed=3, a=a), within=1e-9)


@pytest.mark.parametrize("name", ["tier_s", "wide_takeover"])
def test_the_changes_of_a_batch_add_up(potentials, way, name):
    swaps.batch_adds_up(*potentials[name], mirap.alloy((14, 14, 14), seed=1))


@pytest.mark.parametrize("name", ["tier_s", "large", "uneven"])
def test_how_the_swaps_are_divided(potentials, name):
    """However many atoms are computed at once, the same bits."""
    system = mirap.alloy((12, 12, 12), seed=1)
    ends = []
    for at_once in (1 << 15, 1000, 64):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(cuda, "SwapChain", partial(cuda.SwapChain, at_once=at_once))
            chain = fixed.chain_of(system, potentials[name][1], size=60)
        start = chain.energy()
        ends.append((start, chain.run(10, 0, 0.3), chain.energy(), chain.origin))
    for end in ends[1:]:
        assert end[:3] == ends[0][:3]
        np.testing.assert_array_equal(end[3], ends[0][3])


def test_atoms_alone(potentials, way):
    """Atoms without a neighbor, whose swap changes nothing."""
    x = 20.0 * np.arange(1.0, 5.0)[:, None] * np.ones(3)
    system = mirap.System(
        x, mirap.Box(np.eye(3) * 100.0, pbc=(False,) * 3),
        elements=["Cr", "Co", "Ni", "Cr"],
    )  # fmt: skip
    for name in ("plain", "experts", "tier_s"):
        chain = fixed.chain_of(system, potentials[name][1], size=1)
        whole = potentials[name][0].compute(system).energy
        assert chain.energy() == pytest.approx(whole, abs=1e-10)
        counts = chain.run(20, 0, 0.05)
        assert counts[2] == counts[1] == 20
        assert counts[3] == pytest.approx(0.0, abs=1e-12)


def test_what_the_kept_values_gather(potentials):
    system = mirap.alloy((4, 4, 4), seed=2)
    swaps.kept_values_gather(*potentials["zbl_takeover"], system, 60_000, 40_000)


def test_the_transitions_of_the_rule(tmp_path, way):
    """As on the processor."""
    system, path = mirap.ring_of(tmp_path)
    exact = fixed.Exact(system, MIRAP(path))
    chain = fixed.chain_of(system, MIRAP(path, device="cuda"), seed=3, size=3)
    counts = fixed.transitions(exact, chain, 50_000)
    away = fixed.excess(counts, exact.matrix(3))
    print("excess of chi squared, in its standard deviations:", away)
    assert away < 4.5


@pytest.mark.parametrize("name, max_distance", [("experts", None), ("tier_s", 3.0)])
def test_the_function(potentials, name, max_distance):
    system = mirap.alloy((9, 9, 9), seed=2)
    swaps.same_function(*potentials[name], system, max_distance)


@pytest.mark.parametrize("name", ["uneven", "experts"])
def test_the_run_of_the_processor(potentials, name, tmp_path):
    system = mirap.alloy((6, 6, 6), shake=0.0)
    masses = {"Cr": 52.0, "Co": 58.9, "Ni": 58.7}
    system = system.with_columns(mass=[masses[e] for e in system["element"]])
    control = SwapAtoms(every=4, swaps=100, temperature=2000.0, seed=4, name="mc")
    swaps.same_run(*potentials[name], system, control, tmp_path / "md.restart")


def test_the_model_of_the_swaps_is_that_of_their_atoms(potentials):
    """A potential used for another composition between the start of a run and its
    first swaps, which merges the experts and the elements anew."""
    cpu, gpu = potentials["experts"]
    system = mirap.alloy((4, 4, 4), shake=0.0).with_columns(mass=55.0)
    other = system.with_columns(element=["Cr", "Ni"] * (len(system) // 2))
    control = SwapAtoms(every=1, swaps=50, temperature=3000.0, seed=4, name="mc")
    with MolecularDynamics(system, gpu, timestep=0.0005) as md:
        frames = md.iterate(4, save_every=1, ensemble="nve", controls=[control])
        next(frames)
        gpu.compute(other)
        for _ in frames:
            pass
        last = md.thermo[-1]
        assert last["potential_energy"][0] == pytest.approx(
            cpu.compute(md.system).energy, abs=1e-8
        )
    with MolecularDynamics(system, gpu, timestep=0.0005) as md:
        md.run(4, ensemble="nve", controls=[control])
        assert md.thermo["mc_energy"][-1] == last["mc_energy"][0]


def test_swaps_after_those_of_a_smaller_model(potentials):
    """Models share their kernels: the swaps of one that needs less shared memory
    leave those of the first, and its forces, as they are."""
    (cpu, large), (_, small) = potentials["tier_s"], potentials["plain"]
    system = mirap.alloy((6, 6, 6), seed=3)
    alone = fixed.chain_of(system, large, seed=7, size=10)
    whole = [alone.run(20, start, 0.5) for start in (0, 20)]
    forces = large.compute(system).forces
    chain = fixed.chain_of(system, large, seed=7, size=10)
    assert chain.run(20, 0, 0.5) == whole[0]
    other = MIRAP(small.path, device="cuda", precision="double")
    other.compute(system)
    assert fixed.chain_of(system, other, seed=7, size=10).run(20, 0, 0.5)[2] > 0
    assert chain.run(20, 20, 0.5) == whole[1]
    assert chain.energy() == pytest.approx(
        swaps.energy_of(cpu, system, chain), abs=1e-9
    )
    assert np.array_equal(large.compute(system).forces, forces)
