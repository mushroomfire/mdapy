# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Measured scattering on the GPU against the processor: energy, forces,
virial and misfit, in double precision to rounding and in mixed to single
precision; finite differences; beside EAM and NEP; the drift of the energy and
the same runs of molecular dynamics. Skipped without the GPU part of MDAPY or a
device."""

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.calculators import (
    EAM,
    NEP,
    MeasuredScattering,
    Overlay,
    ScatteringData,
    _gpu,
)
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import MolecularDynamics, refine_structure
from mdapy.transform import replicate

from calculators.nep_files import write_nep
from calculators.test_measured_scattering import TRICLINIC, alloy, near, sample

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

NAMES = ("energy", "forces", "virial")
# of the largest force and virial, and of the energy
TOLERANCE = {"double": 1e-10, "mixed": 3e-5}
CUTOFF = 5.5
pytestmark = [
    pytest.mark.filterwarnings("ignore:.*begins where"),
    pytest.mark.filterwarnings("ignore:the fitted scale"),
]


def assert_close(a, b, tolerance):
    assert a.energy == pytest.approx(b.energy, rel=tolerance)
    for name in NAMES[1:]:
        scale = np.abs(getattr(b, name)).max()
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=0,
                                   atol=tolerance * scale, err_msg=name)  # fmt: skip


def pair(data, weight=0.05, cutoff=CUTOFF, precision="double"):
    return (
        MeasuredScattering(data, weight, cutoff),
        MeasuredScattering(data, weight, cutoff, device="cuda", precision=precision),
    )


def curves(system, kind, cutoff=CUTOFF):
    if kind == "pdf":
        r = np.arange(1.5, 8.0, 0.03)
        g = np.sin(3.0 * r) * np.exp(-0.3 * r)
        return [
            near(system, "neutron", cutoff),
            ScatteringData.from_pdf(r, g, radiation="xray", q_range=(0.5, 14.0),
                                    error=0.3, lorch=True, scale=False),
        ]  # fmt: skip
    options = {
        "plain": {}, "fitted": {"scale": True, "offset": True}, "damped": {"q_damp": 0.1},
    }[kind]  # fmt: skip
    return [near(system, r, cutoff, **options) for r in ("xray", "neutron")]


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("kind", ["plain", "fitted", "damped", "pdf"])
@pytest.mark.parametrize("matrix", [np.diag([12.0, 13.0, 11.5]), TRICLINIC])
def test_as_the_processor(matrix, kind, precision):
    system = sample(matrix, atoms=90, seed=5)
    here, there = pair(curves(system, kind), precision=precision)
    a, b = there.compute(system, NAMES), here.compute(system, NAMES)
    assert np.abs(b.forces).max() > 1e-3
    assert_close(a, b, TOLERANCE[precision])
    np.testing.assert_allclose(
        there._misfits(system)[0], here._misfits(system)[0], rtol=TOLERANCE[precision]
    )
    np.testing.assert_allclose(
        there.compare(system).sets[0].model, here.compare(system).sets[0].model,
        atol=TOLERANCE[precision],
    )  # fmt: skip


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_many_cells_and_many_elements(precision):
    """Cells beyond the reach in every direction, and numbers of pairs that do
    not fit in the memory of a block."""
    system = replicate(alloy(), (3, 2, 2))
    rng = np.random.default_rng(4)
    system = system.with_columns(
        positions=system["positions"] + rng.normal(0, 0.1, (len(system), 3))
    )
    here, there = pair(curves(alloy(), "plain", 7.0), 0.05, 7.0, precision)
    first = there.compute(system, NAMES)
    assert_close(first, here.compute(system, NAMES), TOLERANCE[precision])
    np.testing.assert_array_equal(there.compute(system, NAMES).forces, first.forces)
    kinds = ("Cu", "Zr", "Al", "Ni", "Fe", "Ti", "Nb")
    many = system.with_columns(element=rng.choice(kinds, len(system)))
    # the weights follow the elements and their numbers of one calculator
    assert_close(there.compute(many, NAMES), here.compute(many, NAMES),
                 TOLERANCE[precision])  # fmt: skip
    assert_close(there.compute(system, NAMES), first, 1e-12)


def test_finite_differences():
    system = sample(seed=3)
    _, there = pair(curves(system, "fitted"))
    result = there.compute(system, NAMES)
    x, h = system["positions"], system.box.matrix
    step = 1e-5
    rng = np.random.default_rng(0)
    move = rng.normal(size=x.shape)
    move /= np.linalg.norm(move)
    strain = rng.normal(size=(3, 3)) * 0.3

    def energy(positions, matrix=h):
        box = Box(matrix, origin=system.box.origin)
        return there.compute(System(positions, box, elements=system["element"])).energy

    slope = (energy(x + step * move) - energy(x - step * move)) / (2 * step)
    assert slope == pytest.approx(-np.sum(result.forces * move), rel=1e-5)
    lo = system.box.origin
    u = energies = []
    for sign in (1, -1):
        f = np.eye(3) + sign * step * strain
        energies.append(energy((x - lo) @ f + lo, h @ f))
    slope = (u[0] - u[1]) / (2 * step)
    assert slope == pytest.approx(-np.sum(result.virial * strain), rel=1e-5)


def models(tmp_path, kind, device, precision=None):
    if kind == "EAM":
        return alloy(), EAM.zhou(["Zr", "Cu", "Al"], device=device, precision=precision)
    from calculators.eam_files import alloy as of_nep

    path = tmp_path / "nep.txt"
    if not path.exists():
        write_nep(path, zbl="universal")
    return of_nep(seed=3, jitter=0.1, a=3.6), NEP(
        path, device=device, precision=precision
    )


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("kind", ["EAM", "NEP"])
def test_beside_a_potential(kind, precision, tmp_path):
    system, here = models(tmp_path, kind, "cpu")
    _, there = models(tmp_path, kind, "cuda", precision)
    cutoff = 0.49 * system.box.thickness.min()
    data = near(system, "xray", cutoff)
    a, b = pair(data, 0.05, cutoff, precision)
    for order in (1, -1):
        on = Overlay([there, b][::order])
        assert_close(on.compute(system, NAMES), Overlay([here, a]).compute(system, NAMES),
                     TOLERANCE[precision])  # fmt: skip


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_dynamics(precision):
    """The steps of the processor, and an energy kept over more of them."""
    system = alloy()
    data = curves(system, "plain", 7.0)
    runs = []
    for device in ("cpu", "cuda"):
        given = None if device == "cpu" else precision
        both = Overlay(
            [
                EAM.zhou(["Zr", "Cu", "Al"], device=device, precision=given),
                MeasuredScattering(data, 0.2, 7.0, device=device, precision=given),
            ]
        )
        md = MolecularDynamics(system, both, timestep=0.001)
        md.velocities(300.0, seed=1)
        md.run(10, thermo=5)
        runs.append((md, md.thermo, md.system["positions"]))
    (first, a, x), (second, b, y) = runs
    tolerance = {"double": 1e-9, "mixed": 1e-5}[precision]
    np.testing.assert_allclose(y, x, atol=tolerance)
    for name in ("potential_energy", "pressure"):
        np.testing.assert_allclose(b[name].to_numpy(), a[name].to_numpy(), rtol=1e-4)
    # the energy wanders and drifts no more than with the processor
    left = []
    for md in (first, second):
        md.run(600, thermo=5)
        total = md.thermo["total_energy"].to_numpy()[-100:]
        line = np.polyfit(np.arange(100) / 99, total, 1)
        left.append((abs(line[0]), np.std(total)))
    assert left[1][1] < 2.0 * left[0][1]
    assert left[1][0] < 2.0 * left[0][0] + left[0][1]


def test_refinement_on_the_gpu():
    system = alloy()
    data = curves(system, "plain", 7.0)
    found = refine_structure(
        system,
        EAM.zhou(["Zr", "Cu", "Al"], device="cuda"),
        data,
        weight=0.01,
        temperature=300.0,
        steps=200,
        cutoff=7.0,
        models=2,
    )
    again = MeasuredScattering(data, 0.01, 7.0)
    for k, last in enumerate(found.systems):
        row = found.records.filter(found.records["model"] == k)[-1]
        assert row["misfit"][0] == pytest.approx(again._misfits(last)[0][0], rel=1e-4)


def test_what_is_refused():
    system = alloy()
    data = near(system, "neutron", 7.0)
    _, there = pair(data, 0.05, 7.0)
    both = Overlay(
        [EAM.zhou(["Zr", "Cu", "Al"], device="cuda", precision="double"), there]
    )
    with pytest.raises(InvalidParameter, match="does not compute"):
        there.compute(system, ("atomic_energies",))
    thin = System(system["positions"] * 0.9, Box(system.box.matrix * 0.9),
                  elements=system["element"])  # fmt: skip
    with pytest.raises(InvalidParameter, match="thinner than twice"):
        both.compute(thin)
    # a structure against the opposite of its curve
    curve = there.compare(system).sets[0]
    upside = ScatteringData(curve.q, 2.0 - curve.model, radiation="neutron", error=0.02,
                            scale=True, offset=True)  # fmt: skip
    _, there = pair(upside, 0.05, 7.0)
    md = MolecularDynamics(system, there, timestep=0.001)
    with pytest.raises(CalculationFailed, match="nothing in common"):
        md.run(1)
