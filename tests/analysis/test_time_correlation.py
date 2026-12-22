# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The time correlations of trajectories against sums written out in NumPy,
closed forms, sum rules, phonons and dynasor."""

import numpy as np
import pytest
from mdapy._core import analysis as native

import mdapy
from mdapy import units
from mdapy.analysis import (
    DynamicStructureFactor,
    MeanSquaredDisplacement,
    StructureFactor,
    VelocityAutocorrelation,
    WaveVectors,
)
from mdapy.build import build_crystal
from mdapy.elements import (
    atomic_masses,
    neutron_scattering_lengths,
    xray_form_factors,
)
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty

BOX = mdapy.Box([[10.0, 0, 0], [2.0, 9.0, 0], [-1.0, 1.0, 11.0]], origin=[1.0, -2, 3])
KT = units.BOLTZMANN / units.AMU_A2_PER_PS2_TO_EV  # amu Å²/ps² of a kelvin
DT = 0.01


def frames_of(positions, velocities, elements, box=BOX, dt=DT, **columns):
    """Frames with times, their positions wrapped."""
    return [
        mdapy.System(box.wrap(x)[0], box, elements=elements)
        .with_columns(velocities=v, **columns)
        .with_info({"time": 5.0 + k * dt})
        for k, (x, v) in enumerate(zip(positions, velocities))
    ]


def wander(count=70, atoms=23, seed=0):
    """A random motion that is no equilibrium: positions, velocities."""
    rng = np.random.default_rng(seed)
    v = np.cumsum(rng.normal(size=(count, atoms, 3)), axis=0)
    return np.cumsum(v * DT, axis=0) + rng.random((atoms, 3)) * 9, v


ELEMENTS = ["Al"] * 9 + ["Ni"] * 8 + ["Al"] * 2 + ["Cu"] * 4


def lagged(a, b, lags):
    """<b(t0 + t) a(t0)*> over every origin, the sum over the other axes."""
    count = len(a)
    return np.array(
        [
            np.sum(b[m:] * np.conj(a[: count - m])).real / (count - m)
            for m in range(lags + 1)
        ]
    )


def cosine(correlation, resolution, dt=DT):
    """The broadened spectrum, the trapezoid rule written out."""
    lags = len(correlation) - 1
    t = np.arange(lags + 1) * dt
    s = np.sqrt(2 * np.log(2)) / (np.pi * resolution)
    y = correlation * np.exp(-0.5 * (t / s) ** 2)
    y[[0, -1]] *= 0.5
    nu = np.arange(lags + 1) / (2 * lags * dt)
    return nu, 2 * dt * np.cos(2 * np.pi * np.outer(nu, t)) @ y


def integral(values, frequencies):
    """The integral over the positive frequencies, by the trapezoid rule."""
    ends = 0.5 * (values[..., 0] + values[..., -1])
    return (values.sum(axis=-1) - ends) * (frequencies[1] - frequencies[0])


@pytest.mark.parametrize("atoms", [1, 255, 257, 9000])
def test_wave_modes_are_the_sums(atoms):
    rng = np.random.default_rng(atoms)
    x = rng.normal(scale=3.0, size=(3, atoms, 3))
    w = rng.normal(size=(3, atoms, 2))
    kind = rng.integers(0, 3, atoms).astype(np.int32)
    hkl = np.array([[0, 0, 0], [1, 0, 0], [-7, 3, 0], [2, -5, 11]], dtype=np.int32)
    phase = np.exp(-2j * np.pi * np.einsum("fna,qa->fqn", x, hkl))
    member = kind[None] == np.arange(3)[:, None]
    ones = np.concatenate([np.ones((3, atoms, 1)), w], axis=2)
    expected = np.einsum("fqn,tn,fns->fqts", phase, member, ones)
    results = []
    for threads in (1, 4):
        with mdapy.num_threads(threads):
            got = native.wave_modes(x, kind, 3, hkl, strengths=w)
        results.append(got)
        got = got.view(np.complex128)[..., 0]
        np.testing.assert_allclose(got, expected, atol=1e-13 * atoms + 1e-13)
    np.testing.assert_array_equal(*results)
    bare = native.wave_modes(x, kind, 3, hkl)
    np.testing.assert_array_equal(bare[..., 0, :], results[0][..., 0, :])
    only = native.wave_modes(x, kind, 3, hkl, strengths=w, density=False)
    np.testing.assert_array_equal(only, results[0][..., 1:, :])


def test_wave_modes_refuse_bad_arguments():
    x = np.zeros((1, 2, 3))
    hkl = np.zeros((1, 3), dtype=np.int32)
    kind = np.zeros(2, dtype=np.int32)
    with pytest.raises(ValueError, match="wave modes"):
        native.wave_modes(x, kind[:1], 1, hkl)
    with pytest.raises(ValueError, match="outside"):
        native.wave_modes(x, kind + 1, 1, hkl)
    with pytest.raises(ValueError, match="too large"):
        native.wave_modes(x, kind, 1, hkl + 200000)
    assert native.wave_modes(x[:, :0], kind[:0], 1, hkl).tolist() == [[[[[0.0, 0.0]]]]]


@pytest.mark.parametrize("count", [16, 29, 30, 31, 45, 70])
def test_velocities_are_the_sums_over_every_origin(count):
    x, v = wander(count)
    frames = frames_of(x, v, ELEMENTS)
    resolution = 1.5 / (15 * DT)  # 15 lags
    result = VelocityAutocorrelation(resolution).compute(frames)
    masses = atomic_masses(ELEMENTS)
    n = len(masses)
    expected = lagged(v, v, 15) / n
    np.testing.assert_allclose(result.correlation, expected, rtol=1e-11)
    np.testing.assert_allclose(result.times, np.arange(16) * DT, atol=1e-12)
    weighted = lagged(v, v * masses[:, None], 15)
    nu, dos = cosine(weighted, resolution)
    np.testing.assert_allclose(result.frequencies, nu, rtol=1e-9)
    np.testing.assert_allclose(result.dos, 6 * dos / weighted[0], atol=1e-11)
    np.testing.assert_allclose(integral(result.dos, nu), 3.0, rtol=1e-12)
    np.testing.assert_allclose(result.energies, nu * 4.135667696, rtol=1e-9)
    steps = np.concatenate([[0], (expected[1:] + expected[:-1]) / 2 * DT])
    np.testing.assert_allclose(result.diffusion, np.cumsum(steps) / 3, rtol=1e-10)
    np.testing.assert_allclose(result.temperature, weighted[0] / (3 * n * KT))
    assert result.num_frames == count
    # the elements
    assert list(result.partial_dos) == ["Al", "Ni", "Cu"]
    total = 0
    for element, part in result.partial_correlation.items():
        own = np.array(ELEMENTS) == element
        np.testing.assert_allclose(
            part, lagged(v[:, own], v[:, own], 15) / own.sum(), rtol=1e-10
        )
        total = total + own.sum() / n * result.partial_dos[element]
        np.testing.assert_allclose(
            result.partial_diffusion[element][1], (part[0] + part[1]) / 6 * DT
        )
    np.testing.assert_allclose(total, result.dos, atol=1e-11)


@pytest.mark.parametrize("count", [30, 47])
def test_structure_factors_are_the_sums_over_every_origin(count):
    x, v = wander(count)
    frames = frames_of(x, v, ELEMENTS)
    resolution = 1.5 / (12 * DT)
    waves = WaveVectors.shells(frames[0], 2.2, 3)
    result = DynamicStructureFactor(
        waves, resolution, currents=True, incoherent=True
    ).compute(frames)
    q = waves.indices @ (2 * np.pi * np.linalg.inv(BOX.matrix).T)
    n = len(ELEMENTS)
    phase = np.exp(-1j * np.einsum("tna,qa->tqn", x, q))
    symbols = np.array(ELEMENTS)
    j = np.einsum("tqn,tna->tqa", phase, v)
    unit = q / np.linalg.norm(q, axis=1)[:, None]
    parallel = np.einsum("tqa,qa->tq", j, unit)
    across = j - parallel[..., None] * unit
    assert len(waves) == 3 and waves.counts.min() > 1
    for g in range(3):
        own = waves.group == g
        scale = own.sum() * n
        rho = {e: phase[:, own][:, :, symbols == e].sum(-1) for e in ("Al", "Ni", "Cu")}
        whole = sum(rho.values())
        f = lagged(whole, whole, 12) / scale
        np.testing.assert_allclose(result.f[g], f, atol=1e-11)
        nu, s = cosine(f, resolution)
        np.testing.assert_allclose(result.s[g], s, atol=1e-12)
        for (a, b), part in result.partial_f.items():
            pair = 0.5 * (lagged(rho[a], rho[b], 12) + lagged(rho[b], rho[a], 12))
            np.testing.assert_allclose(part[g], pair / scale, atol=1e-11)
        c = lagged(parallel[:, own], parallel[:, own], 12) / scale
        np.testing.assert_allclose(result.longitudinal_f[g], c, atol=1e-10)
        np.testing.assert_allclose(
            result.longitudinal[g], cosine(c, resolution)[1], atol=1e-10
        )
        c = lagged(across[:, own], across[:, own], 12) / scale / 2
        np.testing.assert_allclose(result.transverse_f[g], c, atol=1e-10)
        c = lagged(phase[:, own], phase[:, own], 12) / scale
        np.testing.assert_allclose(result.incoherent_f[g], c, atol=1e-11)
        for e, part in result.partial_incoherent_f.items():
            one = phase[:, own][:, :, symbols == e]
            np.testing.assert_allclose(
                part[g], lagged(one, one, 12) / one[0].size, atol=1e-11
            )
    np.testing.assert_allclose(result.incoherent_f[:, 0], 1.0, rtol=1e-12)
    # the whole is the sum of the pairs, both orders counted
    whole = sum((1 if a == b else 2) * p for (a, b), p in result.partial_s.items())
    np.testing.assert_allclose(whole, result.s, atol=1e-11)
    own = sum(result.fractions[e] * p for e, p in result.partial_incoherent.items())
    np.testing.assert_allclose(own, result.incoherent, atol=1e-11)
    # the sum rule holds whatever the resolution
    np.testing.assert_allclose(2 * integral(result.s, nu), result.f[:, 0], rtol=1e-11)
    np.testing.assert_allclose(result.energies, nu * units.PLANCK * 1e3, rtol=1e-9)


def test_the_result_does_not_depend_on_how_it_is_read():
    x, v = wander(60, atoms=len(ELEMENTS))
    frames = frames_of(x, v, ELEMENTS, id=np.arange(len(ELEMENTS)) + 1)
    waves = WaveVectors.points(
        frames[0],
        np.array([[1, 0, 2], [3, -1, 0]]) @ (2 * np.pi * np.linalg.inv(BOX.matrix).T),
    )
    analysis = DynamicStructureFactor(waves, 15.0, currents=True, incoherent=True)
    speed = VelocityAutocorrelation(15.0)
    names = ("f", "s", "longitudinal", "transverse", "incoherent")
    with mdapy.num_threads(1):
        result, slow = analysis.compute(frames), speed.compute(frames)
    with mdapy.num_threads(4):
        again, same = analysis.compute(frames), speed.compute(iter(frames))
    for name in names:
        np.testing.assert_array_equal(getattr(result, name), getattr(again, name))
    np.testing.assert_array_equal(slow.dos, same.dos)
    # atoms in another order, matched by their ids, and all of them moved
    rng = np.random.default_rng(3)
    moved = []
    for frame in frames:
        frame = frame.gather(rng.permutation(len(frame)))
        moved.append(frame.with_columns(positions=frame["positions"] + [1.0, 2.0, 0.3]))
    again, same = analysis.compute(moved), speed.compute(moved)
    for name in names:
        np.testing.assert_allclose(
            getattr(again, name), getattr(result, name), atol=1e-9
        )
    np.testing.assert_allclose(same.dos, slow.dos, atol=1e-10)
    # the time between frames given
    bare = [f.with_info({}) for f in frames]
    again = analysis.compute(bare, interval=DT)
    np.testing.assert_allclose(again.s, result.s, atol=1e-9)


def test_several_runs_are_averaged_over_all_their_origins():
    runs, sums, pairs = [], 0.0, 0
    for seed, count in enumerate((40, 33, 52, 40, 41)):
        x, v = wander(count, seed=seed)
        runs.append(frames_of(x, v, ELEMENTS))
        left = count - np.arange(11)
        sums = sums + lagged(v, v, 10) * left
        pairs = pairs + left
    result = VelocityAutocorrelation(1.5 / (10 * DT)).compute(*runs)
    np.testing.assert_allclose(result.correlation, sums / pairs / 23, rtol=1e-11)
    assert result.num_blocks == 5 and result.num_frames == 206
    # each run a block, weighted by its frames
    one = np.array(
        [VelocityAutocorrelation(15.0).compute(run).correlation for run in runs]
    )
    w = np.array([40, 33, 52, 40, 41]) / 206
    error = np.sqrt((w[:, None] ** 2 * (one - w @ one) ** 2).sum(0) * 5 / 4)
    np.testing.assert_allclose(result.correlation_error, error, rtol=1e-9)
    # one run of so few segments has no errors
    result = VelocityAutocorrelation(15.0).compute(runs[0])
    assert result.num_blocks < 4 and result.dos_error is None


def damped(count, atoms, tau, dt, mass, temperature, rng):
    """Velocities of a Langevin particle at the times of the frames."""
    keep = np.exp(-dt / tau)
    scale = np.sqrt(KT * temperature / mass)
    v = np.empty((count, atoms, 3))
    v[0] = rng.normal(scale=scale, size=(atoms, 3))
    noise = rng.normal(scale=scale * np.sqrt(1 - keep**2), size=v.shape)
    for k in range(1, count):
        v[k] = keep * v[k - 1] + noise[k]
    return v


def test_langevin_particles_and_the_errors():
    """The correlation decays as exp(-t / tau), and the errors cover the
    closed form as often as they should."""
    tau, temperature, resolution = 0.05, 300.0, 3.0
    rng = np.random.default_rng(11)
    mass = float(atomic_masses(["Ar"])[0])
    atoms = mdapy.System(np.zeros((2, 3)), BOX, elements="Ar")
    deviations = []
    for _ in range(40):
        v = damped(1640, 2, tau, DT, mass, temperature, rng)
        frames = (atoms.with_columns(velocities=one) for one in v)
        result = VelocityAutocorrelation(resolution).compute(frames, interval=DT)
        exact = 3 * KT * temperature / mass * np.exp(-result.times / tau)
        assert 16 <= result.num_blocks < 32
        c = result.correlation - exact
        spectrum = 6 * cosine(exact / exact[0], resolution)[1]
        deviations.append(
            np.concatenate(
                [
                    (c / result.correlation_error)[[0, 5, 30]],
                    ((result.dos - spectrum) / result.dos_error)[[2, 8, 25]],
                ]
            )
        )
    deviations = np.array(deviations)
    assert 0.60 < (np.abs(deviations) < 1).mean() < 0.76
    assert (np.abs(deviations) < 2).mean() > 0.90
    assert np.abs(deviations.mean()) < 0.2


def test_an_ideal_gas():
    """F = exp(-q² kT t² / 2m) of free atoms, whose coherent and incoherent
    parts are the same, and the second moment q² kT / m."""
    rng = np.random.default_rng(5)
    box = mdapy.Box(20.0)
    mass, temperature = float(atomic_masses(["Ar"])[0]), 300.0
    speed2 = KT * temperature / mass
    runs = []
    t = np.arange(60) * 0.02
    for _ in range(12):
        x = rng.random((400, 3)) * 20
        v = rng.normal(scale=np.sqrt(speed2), size=(400, 3))
        runs.append(frames_of(x + t[:, None, None] * v, [v] * 60, "Ar", box, 0.02))
    waves = WaveVectors.shells(runs[0][0], 2.0, 4, q_min=0.5, most=60)
    result = DynamicStructureFactor(waves, 1.5, currents=True, incoherent=True).compute(
        *runs
    )
    q2 = (
        np.array(
            [
                (np.linalg.norm(waves.indices[waves.group == g], axis=1) ** 2).mean()
                for g in range(4)
            ]
        )
        * (2 * np.pi / 20) ** 2
    )
    exact = np.array(
        [
            np.exp(
                -((np.linalg.norm(waves.indices[waves.group == g], axis=1)) ** 2)[:, None]
                * (2 * np.pi / 20) ** 2 * speed2 * result.times**2 / 2
            ).mean(axis=0)
            for g in range(4)
        ]
    )  # fmt: skip
    np.testing.assert_allclose(result.incoherent_f, exact, atol=0.02)
    assert (np.abs(result.f - exact) / result.f_error)[:, :20].mean() < 1.3
    # kT / m along and across
    for name in ("longitudinal", "transverse"):
        c = getattr(result, f"{name}_f")[:, 0]
        np.testing.assert_allclose(c, speed2, rtol=0.05)
    sigma = 1.5 / np.sqrt(8 * np.log(2))
    nu = result.frequencies
    second = 2 * integral((2 * np.pi * nu) ** 2 * result.incoherent, nu)
    expected = q2 * speed2 + (2 * np.pi * sigma) ** 2
    np.testing.assert_allclose(second, expected, rtol=0.03)


def test_the_static_structure_factor_is_the_integral():
    rng = np.random.default_rng(2)
    x = build_crystal("fcc", 4.0, repeat=(3, 3, 3), elements="Al")
    frames = [
        x.with_columns(positions=x["positions"] + rng.normal(scale=0.2, size=(108, 3)))
        for _ in range(20)
    ]
    bins = 6
    waves = WaveVectors.shells(frames[0], 3.0, bins, most=None)
    result = DynamicStructureFactor(waves, 50.0).compute(frames, interval=0.01)
    static = [StructureFactor(3.0, bins).compute(f) for f in frames]
    held = static[0].vectors > 0
    np.testing.assert_array_equal(waves.counts, static[0].vectors[held])
    expected = np.mean([s.s for s in static], axis=0)[held]
    np.testing.assert_allclose(result.f[:, 0], expected, rtol=1e-11)
    np.testing.assert_allclose(
        2 * integral(result.s, result.frequencies), expected, rtol=1e-11
    )


def test_a_standing_wave_has_its_width_and_place():
    """One plane wave of small amplitude: a line at its frequency, as wide as
    the resolution, in the longitudinal current of its wave vector only."""
    crystal = build_crystal("sc", 3.0, repeat=(8, 3, 3), elements="Po")
    q = np.array([2 * np.pi / 24.0 * 2, 0, 0])
    nu, resolution, dt = 2.0, 0.1, 0.05
    t = np.arange(1000) * dt
    phase = crystal["positions"] @ q - 2 * np.pi * nu * t[:, None]
    u = 1e-4 * np.cos(phase)[..., None] * [1.0, 0, 0]
    v = 1e-4 * 2 * np.pi * nu * np.sin(phase)[..., None] * [1.0, 0, 0]
    frames = [
        crystal.with_columns(positions=crystal["positions"] + a, velocities=b)
        for a, b in zip(u, v)
    ]
    waves = WaveVectors.points(crystal, [q, [0, 2 * np.pi / 9, 0], [0, 0, 0]])
    result = DynamicStructureFactor(waves, resolution, currents=True).compute(
        frames, interval=dt
    )
    line = result.longitudinal[0]
    f = result.frequencies
    assert abs(f[line.argmax()] - nu) < 1e-9
    s = resolution / np.sqrt(8 * np.log(2))
    gauss = np.exp(-0.5 * ((f - nu) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    height = 72 * (1e-4 * 2 * np.pi * nu) ** 2 / 4  # half of it at nu > 0
    np.testing.assert_allclose(line, height / 2 * gauss, atol=1e-3 * line.max())
    assert np.abs(result.transverse[0]).max() < 1e-9 * line.max()
    assert np.abs(result.longitudinal[1]).max() < 1e-9 * line.max()
    # the currents have no direction at zero, where S is that of all atoms
    assert np.isnan(result.longitudinal[2]).all()
    np.testing.assert_allclose(result.f[2], 72.0)
    # both sides of the continuity equation, at the line
    k = line.argmax()
    np.testing.assert_allclose(
        (2 * np.pi * nu) ** 2 * result.s[0, k], q[0] ** 2 * line[k], rtol=0.02
    )


@pytest.fixture(scope="module")
def harmonic():
    """Thermal vibrations of a crystal of two elements, from its phonons."""
    from mdapy.calculators import LennardJones
    from mdapy.properties.phonons import phonons

    cell = build_crystal("l1_2", 4.4, elements=("Ar", "Ne"))
    found = phonons(cell, LennardJones((0.05, 2.8), 6.0), supercell=3)
    return cell, found


def vibrations(cell, found, repeat, temperature, t, rng):
    """Positions and velocities of the harmonic crystal of repeat³ cells at
    the times t, each mode with the energy of the temperature."""
    grid = np.stack(np.meshgrid(*[np.arange(repeat)] * 3, indexing="ij"), -1)
    cells = grid.reshape(-1, 3)
    wave = cells / repeat
    nu, vectors = found.modes(wave)
    omega = 2 * np.pi * nu
    masses = atomic_masses(cell["element"].tolist())
    fractional = cell.box.to_fractional(cell["positions"])
    x = (cells[:, None] + fractional).reshape(-1, 3)
    # u = sum over q of Re(A e exp(i (q r - w t))) / sqrt(m N)
    scale = np.where(nu > 1e-3, np.sqrt(KT * temperature) / np.maximum(omega, 1e-9), 0)
    # each mode with the mean energy of a classical one, of any phase
    amplitude = scale * np.sqrt(2) * np.exp(2j * np.pi * rng.random(nu.shape))
    u = np.zeros((len(t), len(x), 3))
    v = np.zeros_like(u)
    kind = np.tile(np.arange(len(cell)), len(cells))
    for k, q in enumerate(wave):
        space = np.exp(2j * np.pi * (x @ q))
        for b in range(nu.shape[1]):
            shape = (
                vectors[k, b][kind] * space[:, None] / np.sqrt(masses[kind])[:, None]
            )
            turn = amplitude[k, b] * np.exp(-1j * omega[k, b] * t)
            u += np.einsum("t,na->tna", turn, shape).real
            v += np.einsum("t,na->tna", -1j * omega[k, b] * turn, shape).real
    norm = np.sqrt(len(cells))
    return x @ cell.box.matrix, u / norm, v / norm, kind


def test_a_harmonic_crystal_has_the_frequencies_of_its_phonons(harmonic):
    cell, found = harmonic
    repeat, dt, resolution = 3, 0.02, 0.15
    rng = np.random.default_rng(8)
    t = np.arange(1100) * dt
    box = mdapy.Box(cell.box.matrix * repeat)
    runs = []
    for _ in range(3):
        x, u, v, kind = vibrations(cell, found, repeat, 0.01, t, rng)
        names = np.array(cell["element"].tolist())[kind].tolist()
        frames = [
            mdapy.System(x + a, box, elements=names).with_columns(velocities=b)
            for a, b in zip(u, v)
        ]
        runs.append(frames)
    # every wave vector of the box in the first zones, one of each pair
    grid = np.stack(np.meshgrid(*[np.arange(-4, 5)] * 3, indexing="ij"), -1)
    waves = WaveVectors.points(
        runs[0][0], grid.reshape(-1, 3)[365:] / repeat, cell=cell
    )
    result = DynamicStructureFactor(waves, resolution, currents=True).compute(
        *runs, interval=dt
    )
    # the lines lie where the phonons are, weighted by their polarization
    masses = atomic_masses(cell["element"].tolist())
    nu = result.frequencies
    s = resolution / np.sqrt(8 * np.log(2))
    kt = KT * 0.01
    seen = 0
    for k, q in enumerate(waves.reduced):
        frequency, vectors = found.modes(q)
        unit = waves.q[k] / waves.length[k]
        part = (vectors @ unit / np.sqrt(masses)).sum(axis=1)
        weight = kt / len(cell) * np.abs(part) ** 2
        gauss = np.exp(-0.5 * ((nu[:, None] - frequency) / s) ** 2)
        line = gauss @ weight / (s * np.sqrt(2 * np.pi)) / 2
        # modes of one frequency interfere as their phases have it, which
        # changes the height of a line but not its place
        strongest = np.argmax(weight)
        near = np.abs(frequency - frequency[strongest]) < 3 * resolution
        if frequency[strongest] < 1e-3:
            continue  # the whole crystal, which does not move
        same = np.abs(frequency - frequency[strongest]) < 1e-6
        if weight[near & ~same].sum() < 1e-3 * weight[strongest]:
            window = np.abs(nu - frequency[strongest]) < resolution
            measured = result.longitudinal[k][window]
            center = (nu[window] * measured).sum() / measured.sum()
            exact = line[window]
            center0 = (nu[window] * exact).sum() / exact.sum()
            assert abs(center - center0) < 0.01, (q, center, frequency)
            seen += 1
    assert seen > 100, seen
    # the density of states is that of the phonons on the mesh of the box, but
    # for the three modes that move the whole crystal; those of one element
    # are not orthogonal, and beat within the time of the run
    vacf = VelocityAutocorrelation(resolution).compute(*runs, interval=dt)
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1) / 3
    frequency, vectors = found.modes(grid.reshape(-1, 3))
    f = frequency.ravel()
    moving = f > 1e-3
    assert moving.sum() == 3 * 108 - 3
    lines = np.exp(-0.5 * ((nu[:, None] - f[moving]) / s) ** 2)
    lines *= 3 / moving.sum() / (s * np.sqrt(2 * np.pi))
    assert integral(np.abs(vacf.dos - lines.sum(axis=1)), nu) < 0.02
    symbols = np.array(cell["element"].tolist())
    weights = (np.abs(vectors) ** 2).sum(axis=3).reshape(-1, 4)[moving]
    for name in ("Ar", "Ne"):
        own = symbols == name
        dos = lines @ weights[:, own].sum(axis=1) * 4 / own.sum()
        assert integral(np.abs(vacf.partial_dos[name] - dos), nu) < 0.25


def test_diffusion_is_that_of_the_mean_squared_displacement():
    """Langevin particles: both give kT tau / m."""
    rng = np.random.default_rng(4)
    tau, dt, temperature = 0.1, 0.02, 300.0
    mass = float(atomic_masses(["Ar"])[0])
    v = damped(4000, 60, tau, dt, mass, temperature, rng)
    # positions that go with the correlation of the velocities at the frames
    x = np.concatenate([np.zeros((1, 60, 3)), np.cumsum((v[1:] + v[:-1]) / 2 * dt, 0)])
    frames = frames_of(x, v, "Ar", mdapy.Box(50.0), dt)
    result = VelocityAutocorrelation(1.0).compute(frames)
    exact = KT * temperature * tau / mass
    assert abs(result.diffusion[-1] - exact) < 3 * result.diffusion_error[-1]
    msd = MeanSquaredDisplacement().compute(frames).msd
    slope = (msd[75] - msd[45]) / (30 * dt) / 6
    assert abs(result.diffusion[-1] - slope) < 3 * result.diffusion_error[-1]
    # and the density of states at zero is 12 m D / kT, broadened
    assert result.dos[0] == pytest.approx(12 * tau, rel=0.15)


def test_weights_of_xrays_and_neutrons():
    x, v = wander(20)
    frames = frames_of(x, v, ELEMENTS)
    waves = WaveVectors.shells(frames[0], 2.0, 2)
    result = DynamicStructureFactor(waves, 15.0).compute(frames)
    neutron = result.weighted("neutron", weights={"Cu": 2.0})
    b = dict(zip(("Al", "Ni"), neutron_scattering_lengths(["Al", "Ni"])))
    b["Cu"] = 2.0
    expected = sum(
        (1 if e == f else 2) * b[e] * b[f] * part
        for (e, f), part in result.partial_s.items()
    )
    np.testing.assert_allclose(neutron, expected, rtol=1e-12)
    form = dict(
        zip(("Al", "Ni", "Cu"), xray_form_factors(["Al", "Ni", "Cu"], waves.length))
    )
    expected = sum(
        ((1 if e == f else 2) * form[e] * form[f])[:, None] * part
        for (e, f), part in result.partial_s.items()
    )
    np.testing.assert_allclose(result.weighted("xray"), expected, rtol=1e-12)
    with pytest.raises(InvalidParameter, match="radiation"):
        result.weighted("electron")
    plain = [mdapy.System(f["positions"], BOX) for f in frames]
    result = DynamicStructureFactor(waves, 15.0, incoherent=True).compute(
        plain, interval=DT
    )
    assert result.partial_s == {} == result.partial_incoherent == result.fractions
    with pytest.raises(MissingProperty, match="element"):
        result.weighted("xray")


def test_paths_through_the_zone():
    from mdapy.calculators import LennardJones
    from mdapy.properties.phonons import phonons, primitive_cell

    cubic = build_crystal("fcc", 4.0, elements="Al")
    cell = primitive_cell(cubic)
    box = build_crystal("fcc", 4.0, elements="Al", repeat=(4, 4, 4))
    strained = box.with_box(mdapy.Box(box.box.matrix * 1.01), scale_positions=True)
    bands = phonons(cell, LennardJones((0.1, 2.6), 5.0)).band_structure("fcc")
    for system in (box, strained):
        waves = WaveVectors.path(system, cell, "fcc")
        assert waves.labels == bands.labels
        # each point lies on the path of the band structure
        for q, d in zip(waves.reduced, waves.distances):
            at = [np.interp(d, bands.distances, bands.q[:, e]) for e in range(3)]
            if not any(abs(d - x) < 1e-6 for x, _ in bands.labels):
                np.testing.assert_allclose(q, at, atol=1e-6)
        np.testing.assert_allclose(
            waves.q, waves.reduced @ (2 * np.pi * np.linalg.inv(
                cell.box.matrix * (1.01 if system is strained else 1.0)).T), atol=1e-9
        )  # fmt: skip
        np.testing.assert_allclose(np.linalg.norm(waves.q, axis=1), waves.length)
    assert waves.counts.tolist() == [1] * len(waves)
    # Γ to X of four cubic cells: 0, 1, 2, 3, 4 steps
    np.testing.assert_allclose(
        waves.length[:5], np.arange(5) * 2 * np.pi / (4 * 4.0 * 1.01), atol=1e-12
    )
    stars = WaveVectors.path(box, cell, "fcc", symmetry=True)
    assert stars.counts[:5].tolist() == [1, 3, 3, 3, 3]
    lengths = np.linalg.norm(stars.indices, axis=1)
    np.testing.assert_allclose(
        lengths * 2 * np.pi / 16, stars.length[stars.group], atol=1e-9
    )
    auto = WaveVectors.path(box, cell)
    assert auto.labels[0][1] == "Γ" and len(auto) == len(stars)
    own = WaveVectors.path(box, cell, [[("a", (0, 0, 0)), ("b", (0.5, 0.5, 0.5))]])
    steps = np.linspace(0, 0.5, len(own))
    np.testing.assert_allclose(own.reduced, np.outer(steps, [1, 1, 1]), atol=1e-12)
    assert len(own) >= 3
    single = WaveVectors.path(box, cell, [[("a", (0.5, 0, 0)), ("a", (0.5, 0, 0))]])
    assert len(single) == 1
    given = WaveVectors.points(box, own.reduced, cell=cell)
    np.testing.assert_allclose(given.q, own.q, atol=1e-12)
    np.testing.assert_allclose(given.reduced, own.reduced, atol=1e-12)
    assert "path" in repr(own) and "points" in repr(given)


def test_shells():
    x, v = wander(1)
    system = frames_of(x, v, ELEMENTS)[0]
    every = WaveVectors.shells(system, 3.0, 5, q_min=1.0, most=None)
    q = np.linalg.norm(
        every.indices @ (2 * np.pi * np.linalg.inv(BOX.matrix).T), axis=1
    )
    assert q.min() >= 1.0 and q.max() <= 3.0
    bins = np.minimum(((q - 1) / 0.4).astype(int), 4)
    np.testing.assert_array_equal(bins, every.group)
    np.testing.assert_allclose(every.length, [q[bins == k].mean() for k in range(5)])
    few = WaveVectors.shells(system, 3.0, 5, q_min=1.0, most=4)
    assert few.counts.tolist() == [4] * 5
    known = {tuple(i) for i in every.indices.tolist()}
    assert all(tuple(i) in known for i in few.indices.tolist())
    assert not any(tuple(-np.array(i)) in known for i in known)
    again = WaveVectors.shells(system, 3.0, 5, q_min=1.0, most=4)
    np.testing.assert_array_equal(few.indices, again.indices)
    other = WaveVectors.shells(system, 3.0, 5, q_min=1.0, most=4, seed=2)
    assert (few.indices != other.indices).any()
    assert few.q is None and "shells" in repr(few)
    with pytest.raises(ValueError, match="read-only"):
        few.indices[0] = 0


def test_waves_refuse_what_does_not_fit():
    cell = build_crystal("fcc", 4.0, elements="Al")
    box = build_crystal("fcc", 4.0, elements="Al", repeat=(3, 3, 3))
    with pytest.raises(InvalidParameter, match="nearest"):
        WaveVectors.points(box, [0.3, 0.0, 0.0])
    with pytest.raises(InvalidParameter, match=r"nearest that does is \[0.333333"):
        WaveVectors.points(box, [0.3, 0.0, 0.0], cell=cell)
    with pytest.raises(InvalidParameter, match="finite"):
        WaveVectors.points(box, [0.3, 0.0])
    with pytest.raises(InvalidParameter, match="supercell"):
        WaveVectors.path(box, build_crystal("fcc", 4.6, elements="Al"))
    with pytest.raises(InvalidParameter, match="no wave vector"):
        WaveVectors.path(box, cell, [[("a", (0.1, 0.05, 0)), ("b", (0.2, 0.05, 0))]])
    with pytest.raises(InvalidParameter, match="no wave vector"):
        WaveVectors.path(box, cell, [[("a", (0.1, 0, 0)), ("a", (0.1, 0, 0))]])
    with pytest.raises(InvalidParameter, match="above"):
        WaveVectors.shells(box, 1.0, q_min=1.0)
    with pytest.raises(InvalidParameter, match="at least 1"):
        WaveVectors.shells(box, 1.0, 0)
    with pytest.raises(InvalidParameter, match="long"):
        WaveVectors.shells(box, 0.1)
    with pytest.raises(InvalidParameter, match="too many"):
        WaveVectors.shells(box, 1000.0)
    with pytest.raises(InvalidParameter, match="System"):
        WaveVectors.shells(box.box, 1.0)
    sheet = box.with_box(mdapy.Box(box.box.matrix, pbc=(True, True, False)))
    with pytest.raises(InvalidParameter, match="periodic"):
        WaveVectors.shells(sheet, 1.0)


def test_errors_of_the_frames():
    x, v = wander(40)
    frames = frames_of(x, v, ELEMENTS)
    waves = WaveVectors.shells(frames[0], 1.5, 2)
    speed, scatter = VelocityAutocorrelation(15.0), DynamicStructureFactor(waves, 15.0)
    for compute in (speed.compute, scatter.compute):
        with pytest.raises(InvalidParameter, match="one run or more"):
            compute()
        with pytest.raises(InvalidParameter, match="sequence of frames"):
            compute(frames[0], frames[1])
        with pytest.raises(InvalidParameter, match="no frames"):
            compute([])
        with pytest.raises(InvalidParameter, match="one frame"):
            compute(frames[:1])
        with pytest.raises(InvalidParameter, match="a longer run"):
            compute(frames[:10])
        with pytest.raises(InvalidParameter, match="run 1 has 5 frames"):
            compute(frames, frames[:5])
        with pytest.raises(InvalidParameter, match="no time"):
            compute([f.with_info({}) for f in frames])
        with pytest.raises(InvalidParameter, match="not equally apart"):
            compute(frames[:20] + frames[21:])
        with pytest.raises(InvalidParameter, match="not equally apart"):
            compute([frames[0]] * 3)
        with pytest.raises(InvalidParameter, match="interval"):
            compute(frames, interval=0)
        with pytest.raises(InvalidParameter, match="run 1: frame 1 has 22 atoms"):
            compute(frames, [frames[0], frames[1].gather(np.arange(22))])
        with pytest.raises(InvalidParameter, match="not those of the first run"):
            compute(frames, [f.with_columns(element=["Al"] * 23) for f in frames])
        with pytest.raises(InvalidParameter, match="too far apart"):
            compute(frames, interval=1.0)
        empty = mdapy.System(np.zeros((0, 3)), BOX)
        with pytest.raises(InvalidParameter, match="no atoms"):
            compute([empty.with_columns(velocities=np.zeros((0, 3)))] * 3, interval=0.1)
        token = mdapy.CancelToken()
        token.cancel()
        with pytest.raises(Cancelled):
            compute(frames, cancel=token)
    for resolution in (0, -1.0, np.inf, "fine", None):
        with pytest.raises(InvalidParameter, match="resolution"):
            VelocityAutocorrelation(resolution)
    with pytest.raises(InvalidParameter, match="WaveVectors"):
        DynamicStructureFactor([1, 0, 0])
    larger = mdapy.Box(BOX.matrix * 1.001, origin=BOX.origin)
    with pytest.raises(InvalidParameter, match="does not change"):
        scatter.compute([frames[0], frames[1].with_box(larger)])
    with pytest.raises(InvalidParameter, match="not that of the wave"):
        scatter.compute([f.with_box(larger) for f in frames])
    slab = mdapy.Box(BOX.matrix, origin=BOX.origin, pbc=(True, True, False))
    with pytest.raises(InvalidParameter, match="periodic"):
        scatter.compute([f.with_box(slab) for f in frames])
    still = [f.drop("velocities") for f in frames]
    with pytest.raises(MissingProperty, match="velocities"):
        speed.compute(still)
    with pytest.raises(MissingProperty, match="velocities"):
        DynamicStructureFactor(waves, 15.0, currents=True).compute(still)
    with pytest.raises(MissingProperty, match="mass"):
        speed.compute([f.drop("element") for f in frames])
    with pytest.raises(InvalidParameter, match="no atom"):
        speed.compute(frames, atoms=np.zeros(23, dtype=bool))
    with pytest.raises(InvalidParameter, match="do not move"):
        speed.compute([f.with_columns(velocities=0 * v[0]) for f in frames])
    assert repr(speed) == "VelocityAutocorrelation(resolution=15.0)"
    assert "currents=False" in repr(scatter)


def test_masses_atoms_and_progress():
    x, v = wander(40)
    frames = frames_of(x, v, ELEMENTS)
    mask = np.arange(23) % 3 == 0
    seen = []
    some = VelocityAutocorrelation(15.0).compute(
        frames, atoms=mask, progress=lambda done, total: seen.append((done, total))
    )
    assert seen[-1] == (40, 40)
    np.testing.assert_allclose(
        some.correlation, lagged(v[:, mask], v[:, mask], 10) / mask.sum(), rtol=1e-11
    )
    chosen = [f.gather(np.flatnonzero(mask)) for f in frames]
    np.testing.assert_allclose(
        VelocityAutocorrelation(15.0).compute(chosen).dos, some.dos, atol=1e-11
    )
    # masses of the frames, without elements: no parts
    mass = np.linspace(1.0, 30.0, 23)
    heavy = [f.drop("element").with_columns(mass=mass) for f in frames]
    seen.clear()
    result = VelocityAutocorrelation(15.0).compute(
        iter(heavy), progress=lambda done, total: seen.append((done, total))
    )
    assert seen[-1] == (40, 0) and result.partial_dos == {}
    weighted = lagged(v, v * mass[:, None], 10)
    np.testing.assert_allclose(
        result.dos, 6 / weighted[0] * cosine(weighted, 15.0)[1], atol=1e-11
    )


def test_dynasor(tmp_path):
    """The same functions as dynasor's, whose pairs of two elements count
    both orders."""
    dynasor = pytest.importorskip("dynasor")
    ase = pytest.importorskip("ase")
    from ase.io import write

    x, v = wander(60)
    kinds = sorted(set(ELEMENTS))
    frames = frames_of(x, v, ELEMENTS)
    atoms = []
    for frame in frames:
        one = ase.Atoms(ELEMENTS, frame["positions"], cell=BOX.matrix, pbc=True)
        one.set_velocities(frame["velocities"])
        atoms.append(one)
    write(tmp_path / "run.traj", atoms)
    unit = atoms[0].get_velocities()[0, 0] / frames[0]["velocities"][0, 0]
    trajectory = dynasor.Trajectory(
        str(tmp_path / "run.traj"),
        trajectory_format="ase",
        atomic_indices={e: np.flatnonzero(np.array(ELEMENTS) == e) for e in kinds},
    )
    waves = WaveVectors.points(
        frames[0],
        np.array([[1, 0, 0], [1, 2, 0], [3, -1, 2]])
        @ (2 * np.pi * np.linalg.inv(BOX.matrix).T),
    )
    result = DynamicStructureFactor(
        waves, 1.5 / (20 * DT), currents=True, incoherent=True
    ).compute(frames)
    theirs = dynasor.compute_dynamic_structure_factors(
        trajectory,
        waves.q,
        dt=1000 * DT,
        window_size=20,
        calculate_currents=True,
        calculate_incoherent=True,
    )
    np.testing.assert_allclose(result.f, theirs.Fqt_coh, atol=1e-11)
    np.testing.assert_allclose(result.incoherent_f, theirs.Fqt_incoh, atol=1e-11)
    for (a, b), part in result.partial_f.items():
        other = theirs[f"Fqt_coh_{min(a, b)}_{max(a, b)}"]
        np.testing.assert_allclose(part * (1 if a == b else 2), other, atol=1e-11)
    # its speeds are those of the file, Å per ASE's unit of time, in its own
    scale = theirs.Clqt[0, 0] / result.longitudinal_f[0, 0]
    assert unit > 0
    np.testing.assert_allclose(result.longitudinal_f * scale, theirs.Clqt, rtol=1e-9)
    np.testing.assert_allclose(result.transverse_f * scale, theirs.Ctqt, rtol=1e-9)
