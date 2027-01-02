# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""refine_structure: with a potential whose atoms are too small, the measured
scattering brings the distances of a liquid of larger ones back; its records
against the calculators, and the same models from the same seed."""

import io

import numpy as np
import pytest

from mdapy import CancelToken
from mdapy.analysis import RadialDistributionFunction, TotalScattering
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones, MeasuredScattering, ScatteringData
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.simulation import MolecularDynamics, refine_structure

pytestmark = pytest.mark.filterwarnings("ignore:.*begins where")
CUTOFF = 6.0


def cooled(system, potential, steps, seed=1):
    md = MolecularDynamics(system, potential, timestep=0.004)
    md.velocities(900.0, seed=seed)
    options = {"ensemble": "nvt", "thermostat": "langevin", "seed": seed}
    md.run(steps, temperature=(900.0, 300.0), **options)
    return list(md.iterate(200, save_every=20, temperature=300.0, **options))


@pytest.fixture(scope="module")
def case():
    """A liquid, the curve of another with larger atoms, and its frames."""
    start = build_crystal("fcc", 4.15, elements="Cu", repeat=(3, 3, 3))
    right = LennardJones((0.06, 2.75), 5.5, shift=True)
    wrong = LennardJones((0.06, 2.5), 5.5, shift=True)
    frames = cooled(start, right, 1500)
    # pairs far beyond the cutoff, as a measurement has them
    total = TotalScattering("neutron", 14.0, 280, method="debye", cutoff=30.0)
    curves = [total.compute(f) for f in frames]
    q = curves[0].q
    s = np.mean([c.s for c in curves], axis=0)
    keep = q > 0.4
    data = ScatteringData(q[keep], s[keep], radiation="neutron", error=0.03)
    liquid = cooled(start, wrong, 500, seed=7)[0]
    return start, liquid, wrong, data, frames


def mean_rdf(frames):
    return np.mean(
        [RadialDistributionFunction(6.0, 60).compute(f).g for f in frames], 0
    )


def test_data_bring_back_what_the_potential_has_wrong(case):
    start, liquid, wrong, data, frames = case
    result = refine_structure(
        liquid, wrong, data, weight=0.02, temperature=(900.0, 300.0), steps=1000,
        timestep=0.004, cutoff=CUTOFF, models=3,
    )  # fmt: skip
    without = cooled(start, wrong, 1000, seed=5)
    measured = MeasuredScattering(data, 0.02, CUTOFF)
    far = measured.compare(without[-3:]).misfit
    assert result.comparison.misfit < 0.1 * far
    truth = mean_rdf(frames)
    left = [
        np.sqrt(np.mean((mean_rdf(s) - truth) ** 2))
        for s in (result.systems, without[-3:])
    ]
    assert left[0] < 0.6 * left[1]
    # the scatter among the models, whose starts differ in their velocities only
    assert result.comparison.sets[0].scatter.max() > 0.001
    first, second, _ = (s["positions"] for s in result.systems)
    assert abs(first - second).max() > 0.3
    assert np.array_equal(result.systems[0].box.matrix, liquid.box.matrix)


def test_the_records(case):
    _, liquid, wrong, data, _ = case
    r = np.arange(1.5, 5.0, 0.05)
    pdf = ScatteringData.from_pdf(
        r, 0 * r, radiation="neutron", q_range=(0.5, 14.0), error=1.0
    )
    log, calls = io.StringIO(), []
    options = {
        "weight": 0.02, "temperature": (600.0, 300.0), "steps": 55, "models": 2,
        "cutoff": CUTOFF, "record_every": 20, "seed": 4,
    }  # fmt: skip
    result = refine_structure(
        liquid, wrong, [data, pdf], log=log, progress=lambda *a: calls.append(a),
        **options,
    )  # fmt: skip
    records = result.records
    assert records.columns == [
        "model", "step", "temperature", "energy", "misfit", "misfit_0", "misfit_1",
    ]  # fmt: skip
    assert records["model"].to_list() == [0] * 5 + [1] * 5
    assert records["step"].to_list() == [0, 5, 25, 45, 55] * 2
    assert calls[-1] == (110, 110)
    assert [a for a, _ in calls] == sorted(a for a, _ in calls)
    measured = MeasuredScattering([data, pdf], 0.02, CUTOFF)
    for model, row in ((0, records.row(4)), (1, records.row(9))):
        last = result.systems[model]
        fit = measured.compare(last)
        assert row[3] == pytest.approx(wrong.compute(last).energy, rel=1e-10)
        assert row[4] == pytest.approx(fit.misfit, rel=1e-10)
        assert row[5:] == pytest.approx([c.misfit for c in fit.sets], rel=1e-10)
    assert records["temperature"][0] == pytest.approx(600.0, rel=1e-6)
    assert result.comparison.energies.shape == (2,)
    text = log.getvalue()
    table = np.loadtxt(io.StringIO(text))
    np.testing.assert_allclose(table[:, :-1], records.to_numpy(), rtol=1e-4, atol=1e-3)
    assert "weight 0.02 eV per atom" in text
    # the first model is the same however many follow it
    again = refine_structure(liquid, wrong, [data, pdf], **{**options, "models": 1})
    np.testing.assert_array_equal(
        again.systems[0]["positions"], result.systems[0]["positions"]
    )
    other = refine_structure(
        liquid, wrong, [data, pdf], **{**options, "models": 1, "seed": 5}
    )
    assert abs(other.systems[0]["positions"] - again.systems[0]["positions"]).max() > 0


def test_one_temperature(case):
    _, liquid, wrong, data, _ = case
    result = refine_structure(
        liquid, wrong, data, weight=0.02, temperature=300.0, steps=20, models=1,
        cutoff=CUTOFF, record_every=10,
    )  # fmt: skip
    assert result.records["step"].to_list() == [0, 10, 20]


def test_on_the_gpu(case, monkeypatch):
    """The data follow the potential to the device, here a stand-in, and make
    the same models there."""
    from mdapy.calculators import _gpu

    from calculators.gpu_stand_in import stand_in

    module = stand_in()
    monkeypatch.setattr(_gpu, "cuda", lambda: module)
    _, liquid, _, data, _ = case
    found = [
        refine_structure(
            liquid,
            LennardJones({"Cu": (0.06, 2.5)}, 5.5, shift=True, device=device),
            data,
            weight=0.02,
            temperature=300.0,
            steps=20,
            models=1,
            cutoff=CUTOFF,
            record_every=10,
        )
        for device in ("cpu", "cuda")
    ]
    places = [f.systems[0]["positions"] for f in found]
    np.testing.assert_allclose(*places, atol=1e-8)
    misfits = [f.records["misfit"].to_numpy() for f in found]
    np.testing.assert_allclose(*misfits, rtol=1e-8)


def test_what_is_refused(case):
    _, liquid, wrong, data, _ = case
    options = {
        "weight": 0.02, "temperature": 300.0, "steps": 20, "models": 1,
        "cutoff": CUTOFF,
    }  # fmt: skip
    for name, value in (
        ("weight", 0.0), ("temperature", -3.0), ("temperature", None), ("steps", 5),
        ("models", 0), ("seed", -1), ("record_every", 0), ("timestep", 0.0),
        ("cutoff", 9.0),
    ):  # fmt: skip
        with pytest.raises(InvalidParameter):
            refine_structure(liquid, wrong, data, **{**options, name: value})
    with pytest.raises(InvalidParameter, match="Calculator"):
        refine_structure(liquid, 3, data, **options)

    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        refine_structure(liquid, wrong, data, cancel=token, **options)


def test_a_run_that_the_data_tear_apart(case):
    start, _, wrong, data, _ = case
    with pytest.raises(CalculationFailed, match="smaller weight|finite"):
        refine_structure(
            start, wrong, data, weight=1e4, temperature=300.0, steps=200, models=1,
            timestep=0.01, cutoff=CUTOFF,
        )  # fmt: skip
