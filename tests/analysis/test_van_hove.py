# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The self part of the Van Hove function against displacements counted in
NumPy, motions whose distribution is known, and the mean squared
displacement."""

import math

import numpy as np
import pytest

import mdapy
from mdapy.analysis import MeanSquaredDisplacement, SelfVanHove
from mdapy.errors import Cancelled, InvalidParameter

BOX = mdapy.Box([[10.0, 0, 0], [2.0, 9.0, 0], [-1.0, 1.0, 11.0]], origin=[1.0, -2, 3])
DT = 0.05
NAMES = ["Zr"] * 11 + ["Cu"] * 12


def walk(count, atoms=23, scale=0.4, seed=0):
    rng = np.random.default_rng(seed)
    steps = rng.normal(scale=scale, size=(count, atoms, 3))
    return rng.random((atoms, 3)) * 9 + np.cumsum(steps, axis=0)


def frames_of(x, elements=None, box=BOX, **columns):
    return [
        mdapy.System(box.wrap(a)[0], box, elements=elements)
        .with_columns(**columns)
        .with_info({"time": k * DT})
        for k, a in enumerate(x)
    ]


def test_the_displacements_are_those_of_every_origin():
    first, second = walk(60), walk(41, seed=1)
    lags, bins, r_max = np.array([1, 13, 40]), 30, 6.0
    analysis = SelfVanHove(lags * DT + 0.01, r_max, bins)
    found = analysis.compute(frames_of(first, NAMES), iter(frames_of(second, NAMES)))
    np.testing.assert_allclose(found.times, lags * DT)
    assert found.num_frames == 101
    width = r_max / bins
    np.testing.assert_allclose(found.r, width * (np.arange(bins) + 0.5))
    for i, lag in enumerate(lags):
        r = np.concatenate(
            [np.linalg.norm(x[lag:] - x[:-lag], axis=2) for x in (first, second)]
        )
        for which, density, msd, extra in (
            (slice(None), found.density, found.msd, found.non_gaussian),
            *(
                (
                    np.array(NAMES) == name,
                    found.partial_density[name],
                    found.partial_msd[name],
                    found.partial_non_gaussian[name],
                )
                for name in ("Zr", "Cu")
            ),
        ):
            d = r[:, which].ravel()
            counts = np.histogram(d, bins, (0, r_max))[0]
            np.testing.assert_allclose(density[i], counts / (d.size * width))
            assert msd[i] == pytest.approx((d**2).mean(), rel=1e-12)
            assert extra[i] == pytest.approx(
                3 * (d**4).mean() / (5 * (d**2).mean() ** 2) - 1, abs=1e-11
            )


def test_the_reading_changes_nothing():
    x = walk(30)
    analysis = SelfVanHove([0.1, 0.5])
    one = analysis.compute(frames_of(x))
    assert one.partial_density == {} and one.partial_msd == {}
    # image flags, unwrapped positions, another order of the atoms
    images = [
        f.with_columns(image=np.round((a - f["positions"]) @ np.linalg.inv(BOX.matrix)))
        for a, f in zip(x, frames_of(x))
    ]
    images = [f.with_columns(image=f["image"].astype(np.int32)) for f in images]
    raw = [f.with_columns(positions=a) for a, f in zip(x, frames_of(x))]
    rng = np.random.default_rng(1)
    mixed = [f.gather(rng.permutation(23)) for f in frames_of(x, id=np.arange(23) + 1)]
    for frames, unwrap in ((images, True), (raw, False), (mixed, True)):
        other = SelfVanHove([0.1, 0.5], unwrap=unwrap).compute(frames)
        np.testing.assert_allclose(other.msd, one.msd, rtol=1e-12)
        np.testing.assert_allclose(other.density, one.density, atol=1e-12)
    msd = MeanSquaredDisplacement().compute(frames_of(x)).msd
    np.testing.assert_allclose(one.msd, msd[[2, 10]], rtol=1e-10)
    # some atoms, by a mask, with another time between frames
    mask = np.arange(23) >= 11
    part = SelfVanHove([0.2]).compute(frames_of(x), atoms=mask, interval=0.1)
    whole = SelfVanHove([0.1]).compute(frames_of(x, NAMES))
    np.testing.assert_allclose(part.density, whole.partial_density["Cu"])
    chosen = SelfVanHove([0.1]).compute(frames_of(x, NAMES), atoms=mask)
    assert list(chosen.partial_msd) == ["Cu"]


def test_a_gaussian_motion_and_jumps():
    # a random walk has Maxwell's distribution and no non-Gaussian parameter
    x = walk(40, atoms=20000, scale=0.2, seed=3)
    found = SelfVanHove([0.05, 0.5], 4.0, 40).compute(frames_of(x))
    np.testing.assert_allclose(found.msd, [3 * 0.04, 30 * 0.04], rtol=0.01)
    assert np.abs(found.non_gaussian).max() < 0.01
    edges = np.arange(41) * 0.1
    for density, square in zip(found.density, found.msd):
        u = edges * math.sqrt(1.5 / square)
        below = np.array([math.erf(v) for v in u])
        below -= 2 / math.sqrt(math.pi) * u * np.exp(-(u**2))
        np.testing.assert_allclose(density, np.diff(below) / 0.1, atol=0.02)
    # a tenth of the atoms jumps by 2.5 Å: 3 / (5 · 0.1) - 1 = 5
    start = np.random.default_rng(0).random((100, 3)) * 9
    end = start + np.where(np.arange(100) < 10, 1.0, 0.0)[:, None] * [0, 1.5, 2.0]
    found = SelfVanHove(DT, 5.0, 50).compute(frames_of([start, end]))
    assert found.msd[0] == pytest.approx(0.1 * 2.5**2)
    assert found.non_gaussian[0] == pytest.approx(5.0)
    np.testing.assert_allclose(found.density[0, 0], 0.9 / 0.1)
    still = SelfVanHove(DT).compute(frames_of([start, start]))
    assert still.msd[0] == 0 and np.isnan(still.non_gaussian[0])
    # beyond the last bin atoms count in the mean, not in the density
    short = SelfVanHove(DT, 1.0, 10).compute(frames_of([start, end]))
    assert short.density.sum() * 0.1 == pytest.approx(0.9)
    assert short.msd[0] == found.msd[0]


def test_what_is_refused():
    frames = frames_of(walk(30))
    for times in ([], 0.0, [-1.0, 1.0], "a", [[1.0]], np.nan):
        with pytest.raises(InvalidParameter, match="times"):
            SelfVanHove(times)
    with pytest.raises(InvalidParameter, match="finite"):
        SelfVanHove(np.inf)
    with pytest.raises(InvalidParameter, match="r_max"):
        SelfVanHove(1.0, 0.0)
    with pytest.raises(InvalidParameter, match="bins"):
        SelfVanHove(1.0, bins=1.5)
    assert repr(SelfVanHove(1.0)) == (
        "SelfVanHove(times=[1.0], r_max=10.0, bins=200, unwrap=True)"
    )
    with pytest.raises(InvalidParameter, match="shorter than half"):
        SelfVanHove(0.02).compute(frames)
    # times that fall on the same frame are one
    found = SelfVanHove([0.5, 0.1, 0.11]).compute(frames)
    np.testing.assert_allclose(found.times, [0.1, 0.5])
    with pytest.raises(InvalidParameter, match="30 frames, 1.45 ps, not more"):
        SelfVanHove([1.5]).compute(frames)
    with pytest.raises(InvalidParameter, match="run 1 has no frames"):
        SelfVanHove(0.1).compute(frames, [])
    with pytest.raises(InvalidParameter, match="no atom"):
        SelfVanHove(0.1).compute(frames, atoms=np.zeros(23, bool))
    token = mdapy.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        SelfVanHove(0.1).compute(frames, cancel=token)
