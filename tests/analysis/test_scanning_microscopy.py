# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Scanning electron microscopy against formulas, against the exit waves of a
parallel beam by reciprocity, and against patterns of single probes."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis.microscopy import (
    ConvergentBeamDiffraction,
    Detector,
    Lens,
    ScanningMicroscopy,
    TransmissionMicroscopy,
    _scanning,
)
from mdapy.build import build_crystal
from mdapy.elements import electron_form_factors
from mdapy.errors import InvalidParameter, MissingProperty

WAVELENGTH = 0.0250793  # Å at 200 kV
GAMMA = 1.0 + 200.0 / 510.99895


@pytest.fixture
def rng():
    return np.random.default_rng(5)


def atoms(xyz, elements, size):
    return mp.System(positions=np.atleast_2d(xyz), box=size, elements=elements)


def glass(rng, size, count, elements=("Al", "Cu")):
    kinds = np.array(elements)[rng.integers(0, len(elements), count)]
    return atoms(rng.random((count, 3)) * size, kinds, size)


def test_probe_at_each_point_as_a_convergent_beam(rng):
    system = glass(rng, (14.0, 11.0, 9.0), 120)
    lens = Lens(aperture=20.0, defocus=50.0, aberrations={"C21": (300.0, 40.0)})
    options = {"k_max": 4.0, "precision": "double", "tilt": (4.0, 0.0)}
    ring = Detector(30.0, 90.0)
    scan = ScanningMicroscopy(
        lens, {"ring": ring}, patterns=60.0, depths=[4.0, 9.0], **options
    ).compute(system)
    assert scan.signals["ring"].shape == (2, len(scan.y), len(scan.x))
    for i, j in ((0, 0), (3, 7), (20, 11)):
        pattern = ConvergentBeamDiffraction(
            lens, 200, (scan.x[j], scan.y[i]), depths=[4.0, 9.0], **options
        ).compute(system)
        weights = ring._weights(pattern.kx, pattern.ky, WAVELENGTH)[0]
        expected = (pattern.intensity * weights).sum(axis=(1, 2))
        np.testing.assert_allclose(
            scan.signals["ring"][:, i, j], expected, rtol=2e-4, atol=1e-9
        )
        rows, columns = (
            np.isin(a, b) for a, b in ((pattern.ky, scan.ky), (pattern.kx, scan.kx))
        )
        assert rows.sum() == len(scan.ky) and columns.sum() == len(scan.kx)
        np.testing.assert_allclose(
            scan.patterns[:, i, j], pattern.intensity[:, rows][:, :, columns], atol=1e-8
        )
        mean = [
            (pattern.intensity * pattern.kx).sum(axis=(1, 2)),
            (pattern.intensity * pattern.ky[:, None]).sum(axis=(1, 2)),
        ]
        np.testing.assert_allclose(scan.center_of_mass[:, :, i, j].T, mean, atol=1e-10)


def test_reciprocity(rng):
    """The bright field of a detector on the axis is the image of a parallel beam
    through the sample turned over."""
    system = glass(rng, (12.0, 12.0, 20.0), 150)
    turned = np.array(system["positions"])
    turned[:, 2] = 20.0 - turned[:, 2]
    lens = Lens(aperture=18.0, defocus=60.0, spherical=1e6)
    options = {"k_max": 4.0, "precision": "double"}
    scan = ScanningMicroscopy(lens, {}, patterns=1.0, step=0.9, **options).compute(
        system
    )
    axis = scan.patterns[0, :, :, 0, 0]
    assert scan.patterns.shape[3:] == (1, 1)
    wave = TransmissionMicroscopy(200, **options).compute(
        atoms(turned, system["element"], (12.0, 12.0, 20.0))
    )
    image = wave.image(lens)
    # the phase of a probe at r runs against that of the image
    kx, ky = np.meshgrid(wave.kx, wave.ky)
    inside = np.hypot(kx, ky) <= 18e-3 / WAVELENGTH
    through = wave.amplitudes[0, 0] * inside * np.exp(-1j * lens.phase(kx, ky, 200))
    x, y = np.meshgrid(scan.x, scan.y)
    expected = [
        abs((through * np.exp(2j * np.pi * (kx * a + ky * b))).sum()) ** 2
        for a, b in zip(x.ravel(), y.ravel())
    ]
    expected = np.reshape(expected, x.shape) / inside.sum()
    assert np.ptp(expected) > 0.3 * expected.mean()
    assert image.intensity.mean() == pytest.approx(axis.mean() * inside.sum(), rel=5e-3)
    np.testing.assert_allclose(axis, expected, rtol=1e-6)


def test_deflection_is_the_gradient_of_the_phase(rng):
    """Behind one plane, however strong: the center of mass is the gradient of the
    phase over 2π, blurred by the intensity of the probe."""
    side = 9.0
    xy = rng.random((5, 2)) * side
    system = atoms(np.c_[xy, np.zeros(5)], ["Cu"] * 5, (side, side, 2.0))
    k_max = 8.0
    lens = Lens(aperture=25.0, defocus=20.0)
    scan = ScanningMicroscopy(
        lens, {}, k_max=k_max, slice_thickness=5.0, precision="double"
    ).compute(system)
    # the phase and the probe by their Fourier series
    q = np.arange(-int(2 * k_max * side), int(2 * k_max * side) + 1) / side
    qx, qy = np.meshgrid(q, q)
    k = np.hypot(qx, qy)
    f = electron_form_factors(["Cu"], 2 * np.pi * k.ravel(), parametrization="lobato")
    phase = f[0].reshape(k.shape) * GAMMA * WAVELENGTH / side**2 * (k <= 2 * k_max)
    phase = phase * np.exp(
        -2j * np.pi * (qx[..., None] * xy[:, 0] + qy[..., None] * xy[:, 1])
    ).sum(-1)
    n = 160
    points = np.arange(n) * side / n
    probe_waves = np.arange(-15, 16) / side
    px, py = np.meshgrid(probe_waves, probe_waves)
    # the beam comes from the top, 2 Å above the atoms, and its focus is 20 Å deep
    probe = np.exp(-1j * Lens(defocus=18.0).phase(px, py, 200)) * (
        np.hypot(px, py) <= 25e-3 / WAVELENGTH
    )
    wave = np.exp(2j * np.pi * np.outer(points, probe_waves))
    density = np.abs(wave @ probe @ wave.T) ** 2
    density = np.fft.fft2(density / density.sum())
    h = np.fft.fftfreq(n) * n
    small = np.abs(q * side) < 40
    index = np.rint(q[small] * side).astype(int)
    probed = np.conj(density[np.ix_(index, index)]) * phase[np.ix_(small, small)]
    assert np.abs(h).max() >= 40

    def at(waves):
        x = np.exp(2j * np.pi * np.outer(scan.x, q[small]))
        y = np.exp(2j * np.pi * np.outer(scan.y, q[small]))
        return (y @ waves @ x.T).real

    middle = small.sum() // 2
    zero = probed.copy()
    zero[middle, middle] = 0.0
    expected = at(zero)
    assert np.ptp(expected) > 0.15
    slope = at(1j * qx[np.ix_(small, small)] * probed)
    np.testing.assert_allclose(
        scan.center_of_mass[0, 0], slope, atol=3e-3 * np.ptp(slope)
    )
    np.testing.assert_allclose(
        scan.phase().intensity, expected, atol=4e-3 * np.ptp(expected)
    )


@pytest.mark.parametrize("element", ["C", "Si"])
def test_high_angle_cross_section(element):
    """One light atom: the electrons on a ring summed over the positions of the
    probe are the integral of the squared scattering factor."""
    side = 12.0
    system = atoms([[4.0, 5.0, 0.0]], [element], (side, side, 2.0))
    scan = ScanningMicroscopy(
        Lens(aperture=3.0), {"adf": (60, 150)}, slice_thickness=5.0, k_max=8.0
    ).compute(system)
    cross_section = scan.signals["adf"].mean() * side**2
    k = np.linspace(0.060, 0.150, 2000) / WAVELENGTH
    f = electron_form_factors([element], 2 * np.pi * k, parametrization="lobato")[0]
    born = np.trapezoid(2 * np.pi * k * (GAMMA * WAVELENGTH * f) ** 2, k)
    # the second Born term makes silicon scatter a little differently
    assert cross_section == pytest.approx(born, rel={"C": 0.003, "Si": 0.03}[element])


def test_contrast_of_atomic_number():
    """At high angles atoms scatter with nearly the square of the nuclear charge."""
    side = 16.0
    z = {"C": 6, "Si": 14, "Cu": 29, "Ag": 47}
    total = []
    for element in z:
        system = atoms([[8.0, 8.0, 1.0]], [element], (side, side, 2.0))
        scan = ScanningMicroscopy(
            Lens(aperture=10.0), {"haadf": (90, 190)}, slice_thickness=5.0
        ).compute(system)
        total.append(scan.signals["haadf"].mean())
    slope = np.polyfit(np.log(list(z.values())), np.log(total), 1)[0]
    assert 1.6 < slope < 2.0


@pytest.mark.parametrize("precision, tolerance", [("double", 1e-14), ("mixed", 3e-7)])
def test_probes_as_sums_of_beams(rng, precision, tolerance, monkeypatch):
    """Where the window is the whole sample, the beams of the aperture go through it
    once for all probes and foci; without room for them the probes go themselves."""
    system = glass(rng, (10.0, 9.0, 8.0), 60)
    scan = ScanningMicroscopy(
        Lens(aperture=16.0, defocus=20.0, focal_spread=25.0),
        {"adf": (40, 90), "parts": Detector(5, 30, 4, 45.0)},
        patterns=20.0, depths=[4.0, 8.0], vibrations=0.02, samples=2, k_max=4.0,
        precision=precision,
    )  # fmt: skip
    done = []
    beams = scan.compute(system, progress=lambda i, n: done.append((i, n)))
    assert done[-1][0] == done[-1][1] and done == sorted(done)
    taken = []
    monkeypatch.setattr(_scanning, "_KEPT", 1)
    probes = scan.compute(system, progress=lambda i, n: taken.append(n))
    assert taken[-1] == done[-1][1]
    for name in beams.signals:
        np.testing.assert_allclose(
            beams.signals[name], probes.signals[name], atol=tolerance
        )
    np.testing.assert_allclose(
        beams.center_of_mass, probes.center_of_mass, atol=10 * tolerance
    )
    np.testing.assert_allclose(beams.patterns, probes.patterns, rtol=1e-6, atol=2e-8)


def test_points_between_the_probes_are_exact(rng):
    system = glass(rng, (10.0, 9.0, 8.0), 60)
    detectors = {"bf": (0, 10), "adf": (40, 90), "parts": Detector(5, 30, 4, 45.0)}
    lens = Lens(aperture=16.0, defocus=20.0)
    options = {"k_max": 4.0, "precision": "double"}
    scan = ScanningMicroscopy(lens, detectors, **options).compute(system)
    fine = ScanningMicroscopy(lens, detectors, step=0.25, **options).compute(system)
    assert len(fine.x) == 40 > 1.3 * len(scan.x)
    for name in detectors:
        image = scan.image(name, pixel=0.5)
        np.testing.assert_allclose(image.x, 0.25 + 0.5 * np.arange(20))
        expected = fine.image(name).intensity[1::2, 1::2]
        np.testing.assert_allclose(image.intensity, expected, atol=1e-10)
        assert np.ptp(expected) > 1e-3
    np.testing.assert_allclose(
        scan.phase(pixel=0.5).intensity, fine.phase(pixel=0.5).intensity, atol=1e-9
    )
    # a region has the same values, and nearly so between its points
    region = ScanningMicroscopy(lens, detectors, region=(2, 3, 8, 7.5), **options)
    part = region.compute(system)
    assert not part.whole and part.x[0] > 2 and part.x[-1] < 8
    whole = scan.image("adf", pixel=0.5).intensity[6:15, 4:16]
    ours = part.image("adf", pixel=0.5)
    np.testing.assert_allclose(ours.x, 2.25 + 0.5 * np.arange(12))
    np.testing.assert_allclose(
        ours.intensity[2:-2, 2:-2], whole[2:-2, 2:-2], atol=0.02 * np.ptp(whole)
    )
    inner = part.phase(pixel=0.5).intensity[2:-2, 2:-2]
    other = scan.phase(pixel=0.5).intensity[6:15, 4:16][2:-2, 2:-2]
    inner, other = inner - inner.mean(), other - other.mean()
    assert np.corrcoef(inner.ravel(), other.ravel())[0, 1] > 0.97


def test_window(rng):
    """A probe in a window counts nearly as on the whole sample."""
    system = glass(rng, (30.0, 28.0, 20.0), 900)
    options = {"region": (12, 12, 15, 15), "vibrations": 0.02}
    results = [
        ScanningMicroscopy(
            Lens(aperture=20.0), {"adf": (60, 160), "bf": (0, 10)}, window=w, **options
        ).compute(system)
        for w in (12.0, 20.0, 100.0)
    ]
    for name, limits in (("adf", (0.05, 0.02)), ("bf", (0.06, 0.03))):
        *windows, whole = (r.signals[name] for r in results)
        for window, limit in zip(windows, limits):
            assert np.abs(window - whole).max() < limit * whole.max()


def test_all_electrons_are_counted(rng):
    system = glass(rng, (13.0, 13.0, 10.0), 90)
    detectors = {
        "all": (0, 195.0),
        "inner": (0, 10.0),
        "parts": Detector(10.0, 195.0, 6, 10.0),
        "halves": Detector(10.0, 195.0, 2, 90.0),
    }
    scan = ScanningMicroscopy(
        Lens(aperture=15.0), detectors, k_max=8.0, step=1.0
    ).compute(system)
    s = scan.signals
    assert s["parts"].shape == (1, 6, 13, 13)
    np.testing.assert_allclose(s["inner"] + s["parts"].sum(axis=1), s["all"])
    np.testing.assert_allclose(s["parts"].sum(axis=1), s["halves"].sum(axis=1))
    assert 0.985 < s["all"].min() and s["all"].max() < 1.0 + 1e-6


def test_segments_give_the_phase():
    """A weak phase by the parts of a detector: each of its waves as the overlaps of
    the shifted disks of the probe give it."""
    side, aperture = 7.0, 40.0
    system = build_crystal("sc", side, elements="H")
    detectors = {"quarters": Detector(5, 90, 4, 45), "fifths": Detector(20, 80, 5, 10)}
    scan = ScanningMicroscopy(
        # in focus on the atoms, which lie at the bottom
        Lens(aperture=aperture, defocus=side),
        detectors,
        slice_thickness=9,
    ).compute(system)
    mass = np.fft.fft2(scan.phase().intensity)
    # interference of the disk with itself, moved by the wave of the phase
    radius = 1e-3 * aperture / WAVELENGTH
    grid = np.arange(-20, 21) / side
    kx, ky = np.meshgrid(grid, grid)
    angle = np.degrees(np.arctan2(ky, kx))
    for name, ring in detectors.items():
        parts = np.fft.fft2(scan.phase(name).intensity)
        n, share = ring.segments, np.pi / ring.segments
        for wave in (1, 2, 4):
            left, right = (np.hypot(kx - o * wave / side, ky) for o in (1, -1))
            change = (np.hypot(kx, ky) <= radius) * (
                (left <= radius) * 1.0 - (right <= radius)
            )
            total = 0.0
            for part in range(n):
                middle = ring.rotation + 360.0 * part / n
                away = abs((angle - middle + 180) % 360 - 180) - 180.0 / n
                # points on the border belong half to either part
                within = 0.5 * (away < 1e-9) + 0.5 * (away < -1e-9)
                within *= np.hypot(kx, ky) >= 1e-3 * ring.inner / WAVELENGTH
                total += np.cos(np.radians(middle)) * (change * within).sum()
            scale = radius * share / np.sin(share)
            expected = scale * total / (kx * change).sum()
            ratio = parts[0, wave] / mass[0, wave]
            # borders of fifths share the waves on them
            limit = {"quarters": 1e-3, "fifths": 0.02}[name]
            assert ratio == pytest.approx(expected, rel=limit)


def test_partial_coherence_blur_and_dose(rng):
    system = glass(rng, (9.0, 9.0, 6.0), 40)
    options = {"k_max": 3.0, "precision": "double"}
    lens = Lens(aperture=20.0, focal_spread=60.0)
    scan = ScanningMicroscopy(lens, {"adf": (30, 70)}, **options).compute(system)
    nodes = lens._illumination(3.0, 200)
    assert len(nodes) > 3
    single = [
        w * ScanningMicroscopy(
            Lens(aperture=20.0, defocus=-shift), {"adf": (30, 70)}, **options
        ).compute(system).signals["adf"]
        for w, shift, _, _ in nodes
    ]  # fmt: skip
    np.testing.assert_allclose(scan.signals["adf"], sum(single), rtol=1e-9)

    plain = scan.image("adf")
    np.testing.assert_array_equal(plain.intensity, scan.signals["adf"][0])
    blurred = scan.image("adf", blur=0.5, pixel=0.3)
    assert blurred.intensity.mean() == pytest.approx(plain.intensity.mean())
    waves = np.fft.fft2(scan.image("adf", pixel=0.3).intensity)
    damped = np.fft.fft2(blurred.intensity)
    assert damped[0, 2] / waves[0, 2] == pytest.approx(
        np.exp(-2 * (np.pi * 0.5 * 2 / 9.0) ** 2)
    )
    noisy = scan.image("adf", pixel=0.3, dose=1e5, seed=3)
    counts = noisy.intensity * 1e5 * 0.09
    np.testing.assert_allclose(counts, np.rint(counts), atol=1e-6)
    np.testing.assert_array_equal(
        noisy.intensity, scan.image("adf", pixel=0.3, dose=1e5, seed=3).intensity
    )


def test_frames_batches_and_progress(rng, monkeypatch):
    frames = [glass(rng, (9.0, 8.0, 6.0), 40) for _ in range(2)]
    options = {"k_max": 3.0, "step": 1.0, "depths": [2.0, 6.0], "patterns": 20.0}
    stem = ScanningMicroscopy(Lens(aperture=20.0), {"adf": (30, 70)}, **options)
    done = []
    both = stem.compute(iter(frames), progress=lambda a, b: done.append((a, b)))
    assert done[-1] == (2 * 72, 2 * 72)
    each = [stem.compute(f) for f in frames]
    for name in ("center_of_mass", "patterns"):
        expected = sum(getattr(r, name) for r in each) / 2
        np.testing.assert_allclose(getattr(both, name), expected, atol=1e-8)
    monkeypatch.setattr(_scanning, "_memory", lambda grid: (5, 2 * grid.bytes_of_plane))
    few = stem.compute(iter(frames))
    np.testing.assert_allclose(few.signals["adf"], both.signals["adf"], rtol=1e-12)
    # planes where the scan is wanted alone
    np.testing.assert_allclose(both.thickness, [2.0, 6.0])


def test_errors(rng):
    lens = Lens(aperture=20.0)
    ring = {"adf": (40, 80)}
    for wrong in (Lens(), Lens(aperture=20.0, angular_spread=0.1), 3):
        with pytest.raises(InvalidParameter):
            ScanningMicroscopy(wrong, ring)
    for detectors in ({"a": 3}, {"a": (5, 2)}, {"a": (-1, 2)}, {"a": (1, 2, 3)}):
        with pytest.raises(InvalidParameter):
            ScanningMicroscopy(lens, detectors)
    for options in ({"segments": 0}, {"segments": True}, {"rotation": np.nan}):
        with pytest.raises(InvalidParameter):
            Detector(1, 2, **options)
    for options in (
        {"step": 0}, {"window": -1}, {"patterns": 0}, {"region": (0, 0, 1)},
        {"region": (2, 0, 1, 1)}, {"voltage": -1},
    ):  # fmt: skip
        with pytest.raises(InvalidParameter):
            ScanningMicroscopy(lens, ring, **options)
    with pytest.raises(InvalidParameter, match="reach 80 mrad"):
        ScanningMicroscopy(lens, ring, k_max=3.0)
    system = glass(rng, (8.0, 8.0, 3.0), 10)
    with pytest.raises(MissingProperty):
        ScanningMicroscopy(lens, ring).compute(system.drop("element"))
    detectors = {**ring, "two": Detector(5, 40, 2), "outside": Detector(30, 40, 4)}
    scan = ScanningMicroscopy(lens, detectors, step=2.0).compute(system)
    for call in (
        lambda: scan.image("bf"),
        lambda: scan.phase("bf"),
        lambda: scan.phase("two"),
        lambda: scan.phase("outside"),
        lambda: scan.image("adf", blur=-1),
        lambda: scan.image("adf", dose=0),
    ):
        with pytest.raises(InvalidParameter):
            call()
    with pytest.raises(InvalidParameter, match="without step"):
        scan.image("adf", pixel=0.1)
    token = mp.CancelToken()
    token.cancel()
    with pytest.raises(mp.errors.Cancelled):
        ScanningMicroscopy(lens, ring).compute(system, cancel=token)
