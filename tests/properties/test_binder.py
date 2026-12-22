# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The cumulant of Binder and its crossing against what is known of them:
4/9 for Gaussian components and 2/3 for a magnetization of one size, the
susceptibility of numbers written down, a crossing put into samples and found
again within its error, runs in other processes that give what one process
gives, and moments of a small magnet that order as it cools."""

import os

import numpy as np
import pytest

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import SpinHamiltonian
from mdapy.errors import InvalidParameter
from mdapy.properties._binder import (
    BinderCrossing,
    binder_crossing,
    sample_magnetization,
)
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, SpinLangevin

CURIE = 700.0


def drawn(size, temperature, seed):
    """A magnetization whose distribution is the same for every size at
    CURIE: a vector along z that grows with the size below it, in Gaussian
    noise."""
    rng = np.random.default_rng(seed)
    order = 1.5 * np.exp(0.0015 * (CURIE - temperature) * size)
    m = rng.normal(size=(4000, 3))
    m[:, 2] += order
    return m


def threads_of_the_process(size, temperature, seed):
    import mdapy

    return np.full((4, 3), float(mdapy.get_num_threads()))


def magnet(size, temperature, seed):
    """Moments of fixed sizes on a held bcc lattice, their exchange that of
    the nearest neighbors."""
    system = build_crystal("bcc", 2.8665, elements="Fe", repeat=(size,) * 3)
    system = system.with_columns(magmoms=np.tile([0.0, 0.0, 2.2], (len(system), 1)))
    spin = SpinHamiltonian(([2.4825], [0.01]), 2.6)
    hold = Hold(np.ones(len(system), dtype=bool))
    with MolecularDynamics(system, spin, timestep=2e-3) as md:
        md.run(1500, thermo=5, controls=[hold, SpinLangevin(temperature, 0.3, seed=seed)])  # fmt: skip
        return np.array(md.thermo["magnetization"].to_list())


def test_the_cumulant_of_known_distributions():
    rng = np.random.default_rng(1)
    samples = {
        (4, 300.0): rng.normal(size=(200000, 3)),  # Gaussian components
        (4, 100.0): np.full(1000, 2.2),  # one size
        (8, 100.0): [np.array([1.0, 2.0, 3.0, 4.0]), np.array([[0.0, 3.0, 4.0]] * 4)],
    }
    result = binder_crossing(
        samples, atoms={4: 128, 8: 1024}, skip=0.0, blocks=2, seed=1
    )
    gaussian = binder_crossing({(4, 300.0): samples[(4, 300.0)]}, blocks=50, seed=1)
    assert isinstance(result, BinderCrossing)
    np.testing.assert_array_equal(result.sizes, [4, 8])
    np.testing.assert_array_equal(result.temperatures, [100.0, 300.0])
    error = gaussian.binder_error[0, 0]
    assert 5e-4 < error < 5e-3
    assert gaussian.binder[0, 0] == pytest.approx(4 / 9, abs=4 * error)
    assert result.binder[0, 0] == pytest.approx(2 / 3, abs=1e-14)
    assert result.binder_error[0, 0] == pytest.approx(0.0, abs=1e-14)
    assert result.magnetization[0, 0] == pytest.approx(2.2)
    # the two runs of the larger cell together: 1, 2, 3, 4 and four times 5
    m = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0])
    assert result.binder[1, 0] == pytest.approx(
        1 - (m**4).mean() / (3 * (m**2).mean() ** 2)
    )
    assert result.magnetization[1, 0] == pytest.approx(m.mean())
    assert result.susceptibility[1, 0] == pytest.approx(
        1024 * m.var() / (units.BOLTZMANN * 100.0)
    )
    assert np.isnan(result.binder[1, 1]) and np.isnan(result.susceptibility[1, 1])
    np.testing.assert_array_equal(result.counts, [[1000, 200000], [8, 0]])
    assert result.crossing.shape == (1,) and np.isnan(result.crossing[0])
    assert np.isnan(result.crossing_error[0])
    with pytest.raises(ValueError, match="read-only"):
        result.binder[0, 0] = 0.0
    # without the atoms there is no susceptibility; half of a run is skipped
    plain = binder_crossing({(4, 100.0): np.r_[np.full(10, 9.0), np.full(10, 2.0)]})
    assert plain.susceptibility is None and plain.susceptibility_error is None
    assert plain.magnetization[0, 0] == pytest.approx(2.0) and plain.counts[0, 0] == 10


def test_a_crossing_put_into_the_samples_is_found():
    temperatures = [640.0, 670.0, 690.0, 710.0, 730.0, 760.0]
    samples = sample_magnetization(
        drawn, temperatures, [8, 12, 16], replicas=3, processes=1, seed=7
    )
    assert sorted(samples) == sorted((s, t) for s in (8, 12, 16) for t in temperatures)
    assert all(
        len(runs) == 3 and runs[0].shape == (4000, 3) for runs in samples.values()
    )
    # other seeds for the runs of a size and a temperature
    assert np.abs(samples[(8, 640.0)][0] - samples[(8, 640.0)][1]).max() > 0.1
    result = binder_crossing(samples, skip=0.0, seed=3)
    assert result.crossing.shape == (2,)
    for found, error in zip(result.crossing, result.crossing_error):
        assert 0.5 < error < 15.0
        assert found == pytest.approx(CURIE, abs=4 * error)
    # the cumulant of the larger cell is the larger below, the smaller above
    assert (result.binder[2, :2] > result.binder[0, :2]).all()
    assert (result.binder[2, -2:] < result.binder[0, -2:]).all()
    # the same seed, the same draws of the bootstrap
    again = binder_crossing(samples, skip=0.0, seed=3)
    np.testing.assert_array_equal(again.crossing_error, result.crossing_error)
    # where the curves do not cross there is none
    below = {key: runs for key, runs in samples.items() if key[1] < 680.0}
    assert np.isnan(binder_crossing(below, skip=0.0).crossing).all()
    one = {key: runs for key, runs in samples.items() if key[1] == 640.0}
    assert np.isnan(binder_crossing(one, skip=0.0).crossing).all()


def test_runs_in_other_processes():
    temperatures, sizes = [650.0, 750.0], [8, 12]
    inline = sample_magnetization(drawn, temperatures, sizes, processes=1, seed=5)
    before = dict(os.environ)
    spawned = sample_magnetization(drawn, temperatures, sizes, processes=2, seed=5)
    assert dict(os.environ) == before
    assert sorted(inline) == sorted(spawned)
    for key in inline:
        np.testing.assert_array_equal(inline[key][0], spawned[key][0])
    # each process on one thread
    os.environ["OMP_NUM_THREADS"] = "3"
    try:
        counts = sample_magnetization(threads_of_the_process, [1.0, 2.0], [1], seed=1)
        assert os.environ["OMP_NUM_THREADS"] == "3"
    finally:
        del os.environ["OMP_NUM_THREADS"]
    assert all((runs[0] == 1.0).all() for runs in counts.values())
    with pytest.raises(InvalidParameter, match="cannot be sent"):
        sample_magnetization(
            lambda s, t, seed: np.ones(4), [1.0, 2.0], [1], processes=2
        )


def test_the_moments_of_a_small_magnet_order_as_it_cools():
    samples = sample_magnetization(magnet, [200.0, 2500.0], [2], processes=1, seed=2)
    result = binder_crossing(samples, atoms={2: 16}, blocks=4, seed=1)
    cold, hot = result.magnetization[0]
    assert cold > 1.8 and hot < 1.2
    assert result.binder[0, 0] > 0.65 > result.binder[0, 1]
    assert (result.susceptibility[0] > 0.0).all()


def test_what_is_refused():
    with pytest.raises(InvalidParameter, match="must be a function"):
        sample_magnetization(3, [1.0], [1])
    with pytest.raises(InvalidParameter, match="a temperature and a size"):
        sample_magnetization(drawn, [], [1])
    for name in ("replicas", "processes"):
        for bad in (0, 1.5, True):
            with pytest.raises(InvalidParameter, match=name):
                sample_magnetization(drawn, [1.0], [1], **{name: bad})
    good = np.ones(40)
    with pytest.raises(InvalidParameter, match="no samples"):
        binder_crossing({})
    for key in ((1, -5.0), (1.5, 300.0), 7, ("a", 300.0), (1, 2, 3)):
        with pytest.raises(InvalidParameter, match="named"):
            binder_crossing({key: good})
    for bad in (np.ones((40, 2)), np.r_[good, np.nan], np.ones((2, 3, 3))):
        with pytest.raises(InvalidParameter, match="must be finite"):
            binder_crossing({(1, 300.0): bad})
    with pytest.raises(InvalidParameter, match="fewer than its 8 blocks"):
        binder_crossing({(1, 300.0): np.ones(10)})
    with pytest.raises(InvalidParameter, match="of every size"):
        binder_crossing({(1, 300.0): good}, atoms={2: 16})
    for options in ({"skip": 1.0}, {"skip": -0.1}, {"blocks": 1}, {"blocks": 2.5},
                    {"resamples": 0}, {"resamples": True}):  # fmt: skip
        with pytest.raises(InvalidParameter, match=next(iter(options))):
            binder_crossing({(1, 300.0): good}, **options)
