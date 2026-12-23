# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamic structure factor of moments against sums written out in NumPy,
the precession of a moment in a field, and the spin waves of MDAPY's own
dynamics against linear theory and its first correction."""

import math

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.analysis import SpinStructureFactor, WaveVectors
from mdapy.build import build_crystal
from mdapy.calculators import SpinHamiltonian
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, SpinLangevin

BOX = mdapy.Box([[10.0, 0, 0], [2.0, 9.0, 0], [-1.0, 1.0, 11.0]], origin=[1.0, -2, 3])
DT = 0.01
MEV = units.PLANCK * 1e3  # of a THz


def turning(count, atoms=17, seed=0, mean=(0.0, 0.0, 0.0)):
    """Frames of moments and atoms that wander, with times."""
    rng = np.random.default_rng(seed)
    x = rng.random((atoms, 3)) * 9 + np.cumsum(
        rng.normal(scale=0.05, size=(count, atoms, 3)), axis=0
    )
    m = np.cumsum(rng.normal(scale=0.3, size=(count, atoms, 3)), axis=0) + mean
    return [
        mdapy.System(BOX.wrap(a)[0], BOX)
        .with_columns(magmoms=b, id=np.arange(atoms) + 1)
        .with_info({"time": 2.0 + k * DT})
        for k, (a, b) in enumerate(zip(x, m))
    ]


def moving(system, calculator, time, dt, controls=(), every=0.01):
    """The frames of the moments of a system whose atoms are held."""
    md = MolecularDynamics(system, calculator, timestep=dt)
    hold = Hold(np.ones(len(system), dtype=bool))
    return list(
        md.iterate(
            round(time / dt), save_every=round(every / dt), controls=[hold, *controls]
        )
    )


def peak(frequencies, spectrum):
    """The place of the highest line, a Gaussian: a parabola of logarithms."""
    k = int(np.argmax(spectrum[1:-1])) + 1
    a, b, c = np.log(spectrum[k - 1 : k + 2])
    return frequencies[k] + frequencies[1] * 0.5 * (a - c) / (a - 2 * b + c)


def test_the_tensor_is_the_sum_over_every_origin():
    first, second = turning(41, seed=1), turning(30, seed=2)
    waves = WaveVectors.shells(first[0], 1.6, 3, most=4)
    axis = np.array([1.0, 2.0, -2.0])
    found = SpinStructureFactor(waves, 12.0, axis=axis).compute(first, second)
    lags = len(found.times) - 1
    assert lags == math.ceil(1.5 / (12.0 * DT)) and found.num_frames == 71
    hkl = waves.indices
    expected = np.zeros((len(waves), lags + 1, 3, 3))
    pairs = np.zeros(lags + 1)
    for run in (first, second):
        x = np.array([f["positions"] for f in run])
        m = np.array([f["magmoms"] for f in run])
        phase = np.exp(
            -2j * np.pi * np.einsum("fnd,qd->fqn", x @ np.linalg.inv(BOX.matrix), hkl)
        )
        s = np.einsum("fqn,fna->fqa", phase, m)
        for lag in range(lags + 1):
            product = np.einsum(
                "fqa,fqb->qab", s[lag:], np.conj(s[: len(s) - lag])
            ).real
            np.add.at(expected[:, lag], waves.group, product)
            pairs[lag] += len(s) - lag
    expected += expected.swapaxes(2, 3)
    expected /= 2 * pairs[:, None, None] * 17 * waves.counts[:, None, None, None]
    np.testing.assert_allclose(found.tensor_f, expected, atol=1e-11)
    np.testing.assert_array_equal(found.tensor, found.tensor.swapaxes(2, 3))
    # the parts along and across an axis, and the sum rule
    n = axis / 3
    np.testing.assert_allclose(found.axis, n)
    along = np.einsum("a,qfab,b->qf", n, found.tensor, n)
    total = np.trace(found.tensor, axis1=2, axis2=3)
    np.testing.assert_allclose(found.longitudinal, along, atol=1e-12)
    np.testing.assert_allclose(found.total, total, atol=1e-12)
    np.testing.assert_allclose(found.transverse, (total - along) / 2, atol=1e-12)
    width = found.frequencies[1]
    twice = (2 * total.sum(axis=1) - total[:, 0] - total[:, -1]) * width
    np.testing.assert_allclose(twice, np.trace(expected[:, 0], axis1=1, axis2=2))
    moments = np.concatenate([f["magmoms"] for f in first + second])
    np.testing.assert_allclose(found.magnetization, moments.mean(axis=0))
    assert found.mean_moment == pytest.approx(np.linalg.norm(moments, axis=1).mean())
    np.testing.assert_allclose(found.energies, found.frequencies * MEV)


def test_the_reading_changes_nothing_and_the_axis_is_the_mean_moment():
    frames = turning(120, mean=(0.0, 3.0, 4.0))
    waves = WaveVectors.points(frames[0], np.zeros(3))
    analysis = SpinStructureFactor(waves, 15.0)
    with mdapy.num_threads(1):
        one = analysis.compute(iter(frames))
    rng = np.random.default_rng(3)
    mixed = [f.gather(rng.permutation(len(f))) for f in frames]
    other = analysis.compute(mixed)
    np.testing.assert_allclose(other.tensor, one.tensor, rtol=1e-12, atol=1e-12)
    with mdapy.num_threads(4):
        np.testing.assert_array_equal(analysis.compute(frames).tensor, one.tensor)
    m = one.magnetization
    np.testing.assert_allclose(one.axis, m / np.linalg.norm(m), rtol=1e-14)
    assert one.num_blocks >= 4 and one.total_error.shape == one.total.shape
    assert (one.transverse_error > 0).all() and (one.longitudinal_error > 0).all()
    # four runs are four blocks: the error of the mean of the runs
    runs = [turning(40, seed=k, mean=(0, 0, 3.0)) for k in range(4)]
    analysis = SpinStructureFactor(waves, 15.0, axis=(0, 0, 1))
    alone = np.array([analysis.compute(run).transverse for run in runs])
    both = analysis.compute(*runs)
    assert both.num_blocks == 4
    np.testing.assert_allclose(
        both.transverse_error, alone.std(axis=0, ddof=1) / 2, rtol=1e-10
    )


def test_moments_without_a_direction_have_no_axis():
    frames = turning(30)
    for frame in range(30):
        m = frames[frame]["magmoms"]
        frames[frame] = frames[frame].with_columns(magmoms=m - m.mean(axis=0))
    waves = WaveVectors.shells(frames[0], 1.0, 1)
    found = SpinStructureFactor(waves, 15.0).compute(frames)
    assert found.axis is None and found.transverse is None
    assert found.longitudinal is None and found.total.min() > -1e-3 * found.total.max()


def test_a_moment_precesses_in_a_field():
    # at 27.99 GHz a tesla, across the field alone, m² sin² / 2 in each
    # direction, half of it at positive frequencies
    direction = np.array([1.0, 2.0, 2.0]) / 3
    side = np.cross(direction, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    moment, field = 2.5, 100.0
    start = moment * (0.6 * side + 0.8 * direction)
    system = mdapy.System(np.zeros((1, 3)), mdapy.Box(6.0), elements=["Fe"])
    system = system.with_columns(magmoms=start[None])
    spin = SpinHamiltonian((0.0, 0.0, 1.0), 2.5, field=field * direction)
    frames = moving(system, spin, 12.0, 5e-3, every=0.02)
    # turned the way of a right hand about the field: dm/dt along B x m
    step = frames[1]["magmoms"][0] - frames[0]["magmoms"][0]
    assert step @ np.cross(direction, start) > 0
    waves = WaveVectors.points(system, np.zeros(3))
    found = SpinStructureFactor(waves, 0.5).compute(frames)
    np.testing.assert_allclose(np.abs(found.axis @ direction), 1.0, atol=1e-3)
    found = SpinStructureFactor(waves, 0.5, axis=direction).compute(frames)
    expected = 2 * units.BOHR_MAGNETON * field / units.PLANCK  # THz
    assert expected == pytest.approx(2.799249, rel=1e-6)
    place = peak(found.frequencies, found.transverse[0])
    assert place == pytest.approx(expected, rel=1e-4)
    np.testing.assert_allclose(
        np.trace(found.tensor_f[0], axis1=1, axis2=2),
        moment**2 * (0.64 + 0.36 * np.cos(2 * np.pi * expected * found.times)),
        atol=1e-3,
    )
    near = np.abs(found.frequencies - expected) < 1.5
    height = found.transverse[0][near].sum() * found.frequencies[1]
    assert height == pytest.approx(0.36 * moment**2 / 4, rel=1e-3)
    assert found.longitudinal[0][near].max() < 1e-3 * found.transverse[0].max()


# a body-centered lattice with the exchange of two shells in meV
SIDE, MOMENT = 2.87, 2.2
NEAR = (
    SIDE / 2 * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
)
FAR = SIDE * np.concatenate([np.eye(3), -np.eye(3)])


def coupling(q, value, vectors):
    return value * np.cos(np.atleast_2d(q) @ vectors.T).sum(axis=1)


def magnet(repeat, first, second):
    crystal = build_crystal("bcc", SIDE, elements="Fe", repeat=(repeat,) * 3)
    shells = [SIDE * math.sqrt(3) / 2, SIDE], [first * 1e-3, second * 1e-3]
    return crystal, SpinHamiltonian(shells, 3.0)


def tilted(crystal, signs, size, seed=0):
    rng = np.random.default_rng(seed)
    side = size * rng.normal(size=(len(crystal), 2))
    # a moment of the whole would slowly turn the axis of an antiferromagnet
    e = np.column_stack([side - side.mean(axis=0), signs])
    e /= np.linalg.norm(e, axis=1)[:, None]
    return crystal.with_columns(magmoms=MOMENT * e)


WAVES = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 0], [3, 1, 2], [2, 0, 0]])


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_small_tilts_turn_as_linear_spin_waves(sign):
    # ferromagnet: 4 (J(0) - J(q)) / m; antiferromagnet of two sublattices,
    # J1 between them and J2 within: 4 sqrt((J2(0) - J2(q) - J1(0))² - J1(q)²) / m
    first, second = sign * 2.0, 1.0
    crystal, spin = magnet(4, first, second)
    corner = np.round(2 * crystal["positions"][:, 0] / SIDE).astype(int) % 2 == 0
    system = tilted(crystal, np.where(corner, 1.0, sign), 1e-3)
    q = WAVES / 4 * 2 * np.pi / SIDE
    frames = moving(system, spin, 6.0, 2e-3)
    waves = WaveVectors.points(crystal, q)
    found = SpinStructureFactor(waves, 0.5, axis=(0, 0, 1)).compute(frames)
    zero = np.zeros(3)
    own = coupling(zero, second, FAR) - coupling(q, second, FAR)
    j0, jq = coupling(zero, first, NEAR), coupling(q, first, NEAR)
    if sign > 0:
        energy = 4 * (own + j0 - jq) / MOMENT
    else:
        energy = 4 * np.sqrt((own - j0) ** 2 - jq**2) / MOMENT
        assert np.abs(found.magnetization).max() < 1e-3
    lines = [peak(found.energies, s) for s in found.transverse]
    np.testing.assert_allclose(lines, energy, rtol=3e-4)
    assert found.longitudinal.max() < 1e-5 * found.transverse.max()


def test_spin_waves_at_a_temperature():
    # equipartition gives each direction across the moment 2 m k T / E(q), and
    # the waves lower the energies of each other: to the first order in the
    # temperature by 2 k T / (N m) times the sum over the waves k of the box
    # of (J(0) + J(q - k) - J(k) - J(q)) / (J(0) - J(k)), the first order of
    # Bloch's self-consistent energies with classical numbers of waves
    crystal, spin = magnet(4, 2.0, 1.0)
    n, thermal = len(crystal), units.BOLTZMANN * 1e3 * 20.0
    grid = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1).reshape(-1, 3)
    phases = np.exp(1j * (grid / 4 * 2 * np.pi / SIDE) @ crystal["positions"].T)
    _, keep = np.unique(np.round(phases, 6) + 0.0, axis=0, return_index=True)
    k = grid[np.sort(keep)][1:] / 4 * 2 * np.pi / SIDE
    assert len(k) == n - 1

    def j(q):
        return coupling(q, 2.0, NEAR) + coupling(q, 1.0, FAR)

    j0 = j(np.zeros(3))
    lost = np.array([((j0 + j(q - k) - j(k) - j(q)) / (j0 - j(k))).sum() for q in k])
    harmonic = 4 * (j0 - j(k)) / MOMENT
    energy = harmonic - 2 * thermal / (n * MOMENT) * lost
    assert (0.96 < energy / harmonic).all() and (energy / harmonic < 0.963).all()

    start = tilted(crystal, np.ones(n), 0.1, seed=1)
    bath = SpinLangevin(20.0, 0.1, seed=5)
    warm = moving(start, spin, 11.0, 2e-3, [bath], every=0.02)[50:]
    waves = WaveVectors.points(crystal, k)
    still = SpinStructureFactor(waves, 1.0).compute(warm)
    static = 0.5 * (
        np.trace(still.tensor_f[:, 0], axis1=1, axis2=2)
        - np.einsum("a,qab,b->q", still.axis, still.tensor_f[:, 0], still.axis)
    )
    ratio = static * energy / (2 * MOMENT * thermal)
    assert ratio.mean() == pytest.approx(1.0, abs=0.12)
    free = moving(warm[-1], spin, 5.0, 2e-3)
    found = SpinStructureFactor(waves, 0.5).compute(free)
    lines = np.array([peak(found.energies, s) for s in found.transverse])
    shift = lines / harmonic - 1
    assert np.median(shift) == pytest.approx(
        np.median(energy / harmonic) - 1, abs=0.003
    )


def test_what_is_refused():
    frames = turning(30)
    waves = WaveVectors.shells(frames[0], 1.0, 1)
    with pytest.raises(InvalidParameter, match="WaveVectors"):
        SpinStructureFactor([[1, 0, 0]])
    with pytest.raises(InvalidParameter, match="resolution"):
        SpinStructureFactor(waves, 0.0)
    for axis in ((0, 0, 0), (1, 0), "z", (np.nan, 0, 1)):
        with pytest.raises(InvalidParameter, match="axis"):
            SpinStructureFactor(waves, axis=axis)
    analysis = SpinStructureFactor(waves, 15.0, axis=(0, 0, 2))
    assert "axis=[0.0, 0.0, 1.0]" in repr(analysis)
    assert "axis=None" in repr(SpinStructureFactor(waves))
    with pytest.raises(MissingProperty, match="magmoms"):
        analysis.compute([f.drop("magmoms") for f in frames])
    with pytest.raises(InvalidParameter, match="vectors"):
        analysis.compute([f.with_columns(magmoms=np.ones(17)) for f in frames])
    with pytest.raises(InvalidParameter, match="that of the wave vectors"):
        analysis.compute([f.with_box(mdapy.Box(12.0)) for f in frames])
    token = mdapy.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        analysis.compute(frames, cancel=token)
