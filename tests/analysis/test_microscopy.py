# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Electron microscopy against formulas, a plain NumPy multislice and Bloch
waves."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis import ElectronDiffraction
from mdapy.analysis.microscopy import (
    ConvergentBeamDiffraction,
    Lens,
    TransmissionMicroscopy,
    specimen,
)
from mdapy.analysis.microscopy._lens import _nodes
from mdapy.analysis.microscopy._multislice import _Path
from mdapy.build import build_crystal
from mdapy.elements import electron_form_factors
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty

# CODATA 2018, for the references
PLANCK, ELECTRON, CHARGE, LIGHT = (
    6.62607015e-34,
    9.1093837015e-31,
    1.602176634e-19,
    299792458.0,
)


def beam(voltage):
    """The wavelength in Å and the interaction constant σ in rad/(V Å)."""
    energy = CHARGE * voltage * 1e3
    rest = ELECTRON * LIGHT**2
    momentum = np.sqrt(energy * (energy + 2 * rest)) / LIGHT
    wavelength = PLANCK / momentum
    mass = ELECTRON * (1 + energy / rest)
    sigma = 2 * np.pi * mass * CHARGE * wavelength / PLANCK**2
    return wavelength * 1e10, sigma * 1e-10


#: h² / (2π m0 e) in V Å², the projected potential of a scattering factor of 1 Å
POTENTIAL = PLANCK**2 / (2 * np.pi * ELECTRON * CHARGE) * 1e20


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def factor(element, k):
    q = 2 * np.pi * np.ravel(k)
    f = electron_form_factors([element], q, parametrization="lobato")[0]
    return f.reshape(np.shape(k))


def along(across, wavelength, start=0.0):
    """2π times the change of the wave along the beam in 1/Å of electrons with the
    squared wave across across it, from start."""
    return 2 * np.pi * (
        np.sqrt(wavelength**-2 - across) - np.sqrt(wavelength**-2 - start)
    )  # fmt: skip


def multislice(xy, plane, elements, size, shape, k_max, voltage, step, planes):
    """The spectrum behind the sample by discrete Fourier transforms and direct
    sums, its waves in the order of numpy.fft."""
    wavelength, sigma = beam(voltage)

    def waves(n):
        kx, ky = (np.fft.fftfreq(n * m) * n * m / s for m, s in zip(shape, size))
        return kx, ky, np.hypot(kx, ky[:, None])

    _, _, k = waves(1)
    fx, fy, fine = waves(2)
    disc = k <= k_max + 1e-12
    propagator = np.exp(1j * step * along(k**2, wavelength)) * disc
    psi = np.ones(k.shape, dtype=complex)
    for p in range(planes):
        volts = np.zeros(fine.shape, dtype=complex)
        for e in sorted(set(elements)):
            x, y = xy[(plane == p) & (elements == e)].T
            sums = np.exp(-2j * np.pi * np.outer(fy, y)) @ np.exp(
                -2j * np.pi * np.outer(x, fx)
            )
            volts += sums * np.where(
                fine <= 2.75 * k_max + 1e-12, factor(e, fine), 0.0
            ) * (POTENTIAL / size[0] / size[1])  # fmt: skip
        phase = sigma * np.fft.ifft2(volts, norm="forward").real
        t = np.zeros(k.shape, dtype=complex)
        t[disc] = np.fft.fft2(np.exp(1j * phase), norm="forward")[fine <= k_max + 1e-12]
        psi = np.fft.fft2(psi * np.fft.ifft2(t, norm="forward")) * disc
        if p < planes - 1:
            psi = psi * propagator
        psi = np.fft.ifft2(psi)
    return np.fft.fft2(psi, norm="forward")


def random_alloy(rng, size=(11.0, 13.0), layers=6, step=1.5, atoms=9):
    """Atoms at random on planes, and what the reference takes."""
    plane = np.repeat(np.arange(layers), atoms)
    xy = rng.random((len(plane), 2)) * size
    elements = np.array(["C", "Cu", "Au"])[rng.integers(0, 3, len(plane))]
    height = step * (layers - 1 - plane)
    system = mp.System(
        positions=np.c_[xy, height],
        box=mp.Box((*size, step * layers), pbc=(True, True, False)),
        elements=elements,
    )
    return system, xy, plane, elements


@pytest.mark.parametrize("precision, tolerance", [("double", 1e-9), ("mixed", 3e-6)])
def test_exit_wave_as_a_plain_multislice(rng, precision, tolerance):
    system, xy, plane, elements = random_alloy(rng)
    tem = TransmissionMicroscopy(
        200, k_max=3.0, slice_thickness=1.5, precision=precision
    )
    result = tem.compute(system)
    nx, ny = len(result.kx), len(result.ky)
    assert (nx, ny) == (2 * 33 + 1, 2 * 39 + 1)
    expected = np.fft.fftshift(
        multislice(xy, plane, elements, (11.0, 13.0), (100, 120), 3.0, 200, 1.5, 6)
    )
    middle = expected[60 - ny // 2 : 61 + ny // 2, 50 - nx // 2 : 51 + nx // 2]
    np.testing.assert_allclose(result.amplitudes[0, 0], middle, atol=tolerance)
    assert result.thickness == pytest.approx([7.5])
    # the wave at the points of the plane
    wave = result.wave()
    h, v = wave.shape
    sums = np.exp(2j * np.pi * np.outer(np.arange(h) / h * 13.0, result.ky))
    other = np.exp(2j * np.pi * np.outer(result.kx, np.arange(v) / v * 11.0))
    np.testing.assert_allclose(
        wave, sums @ result.amplitudes[0, 0] @ other, atol=100 * tolerance
    )


def test_depths_come_from_one_run(rng):
    system, xy, plane, elements = random_alloy(rng)
    tem = TransmissionMicroscopy(
        200, k_max=2.0, slice_thickness=1.5, precision="double", depths=[7.5, 0, 3.1]
    )
    result = tem.compute(system)
    assert result.thickness == pytest.approx([0.0, 3.0, 7.5])
    assert result.amplitudes.shape[:2] == (1, 3)
    ny, nx = result.amplitudes.shape[2:]
    start = np.zeros((ny, nx))
    start[ny // 2, nx // 2] = 1.0
    np.testing.assert_allclose(result.amplitudes[0, 0], start, atol=1e-14)
    # before the third plane: two planes and the way to the third
    args = (xy, plane, elements, (11.0, 13.0), (70, 80), 2.0, 200, 1.5)
    keep = plane < 2
    thin = multislice(xy[keep], plane[keep], elements[keep], *args[3:], 3)
    thin = np.fft.fftshift(thin)[
        40 - ny // 2 : 41 + ny // 2, 35 - nx // 2 : 36 + nx // 2
    ]
    np.testing.assert_allclose(result.amplitudes[0, 1], thin, atol=1e-9)
    # the atoms extend over 7.5 Å of a box of 9 Å
    whole = TransmissionMicroscopy(k_max=2.0, depths=[9.0]).compute(system)
    assert whole.thickness == pytest.approx([7.5])
    with pytest.raises(InvalidParameter, match="behind the box"):
        TransmissionMicroscopy(depths=[9.5]).compute(system)


def test_results_do_not_depend_on_the_threads(rng):
    system, *_ = random_alloy(rng)
    results = []
    before = mp.get_num_threads()
    try:
        for threads in (1, 3):
            mp.set_num_threads(threads)
            wave = TransmissionMicroscopy(k_max=3.0).compute(system)
            lens = Lens(defocus=100.0, focal_spread=20.0, aperture=20.0)
            results.append((wave.amplitudes, wave.image(lens).intensity))
    finally:
        mp.set_num_threads(before)
    for a, b in zip(*results):
        np.testing.assert_array_equal(a, b)


def test_a_gaussian_beam_spreads_in_free_space():
    # an empty box: |ψ|² of a waist w keeps its form, its width sqrt(1 + (z/z0)²)
    # times larger, z0 = π w² / λ
    waist, length = 1.2, 400.0
    box = mp.Box((40.0, 40.0, length))
    empty = mp.System(
        positions=np.zeros((0, 3)), box=box, elements=np.zeros(0, dtype=str)
    )
    path = _Path(
        100.0, 2.0, 50.0, (0, 0, 1), (0, 0), None, None, 1, 0, None, "cpu", "double"
    )

    def start(grid):
        k2 = grid.kx**2 + grid.ky[:, None] ** 2
        shift = np.exp(-2j * np.pi * 20.0 * (grid.kx + grid.ky[:, None]))
        return (np.exp(-((np.pi * waist) ** 2) * k2) * shift)[None]

    ((grid, spectra),) = path.waves(empty, start, None, None)
    k = np.fft.fftshift(grid.kx)
    x = np.linspace(0.0, 40.0, 81)
    phases = np.exp(2j * np.pi * np.outer(x, k))
    psi = phases @ np.fft.fftshift(spectra[0, 0]) @ np.exp(2j * np.pi * 20.0 * k)
    wavelength, _ = beam(100.0)
    width = waist * np.sqrt(1 + (length * wavelength / (np.pi * waist**2)) ** 2)
    assert width > 3 * waist
    expected = np.exp(-2 * (x - 20.0) ** 2 / width**2)
    # the formula is that of small angles
    np.testing.assert_allclose(np.abs(psi / psi[40]) ** 2, expected, atol=1e-4)


def test_thin_crystal_diffracts_as_the_kinematic_theory():
    # aluminium and carbon, one cell thick: I(k) = |λ γ F / A|²; the pattern of
    # ElectronDiffraction, |F_Peng|² / N, times the ratio of the factors
    cell = build_crystal("rocksalt", 4.4, elements=("Al", "C"))
    result = TransmissionMicroscopy(300, k_max=4.0, slice_thickness=2.2).compute(cell)
    pattern = result.diffraction()
    kinematic = ElectronDiffraction((0, 0, 1), 300, k_max=0.7, thickness=0.05)
    spots = kinematic.compute(cell)
    wavelength, sigma = beam(300)
    scale = (sigma * POTENTIAL / 4.4**2) ** 2 * len(cell)
    middle = len(pattern.kx) // 2
    compared = 0
    for (h, k, m), intensity in zip(spots.hkl, spots.intensity):
        if m or not (h or k) or intensity < 1e-6:
            continue
        ours = pattern.intensity[0, middle + k, middle + h]
        # the multiple scattering in 4.4 Å and the two fits differ by a few %
        assert ours == pytest.approx(scale * intensity, rel=0.06)
        compared += 1
    assert compared == 8


def test_electrons_are_conserved(rng):
    # those that leave the disc of the waves grow fewer as it grows
    system = build_crystal("fcc", 4.05, elements="Al", repeat=(2, 2, 10))
    lost = []
    for k_max in (3.0, 6.0, 12.0):
        tem = TransmissionMicroscopy(
            200, k_max=k_max, vibrations=0.02, precision="double"
        )
        lost.append(1.0 - tem.compute(system).diffraction().intensity.sum())
    assert lost[0] > 2 * lost[1] > 4 * lost[2] > 0
    assert lost[2] < 2e-3


def bloch(columns, k_max, voltage, tilt, thickness):
    """The waves behind a crystal whose potential does not change along the beam,
    of lattice a and c the distance of its atoms along it: exp(i t M)."""
    element, a, c = columns
    wavelength, sigma = beam(voltage)
    reach = int(k_max * a)
    h = np.array(
        [
            (i, j)
            for i in range(-reach, reach + 1)
            for j in range(-reach, reach + 1)
            if np.hypot(i, j) <= k_max * a
        ]
    )
    k = h / a
    between = np.linalg.norm(k[:, None] - k[None], axis=-1)
    matrix = sigma * POTENTIAL / (a * a * c) * factor(element, between)
    matrix = np.where(between <= k_max + 1e-9, matrix, 0.0)
    across = (k[:, 0] + tilt) ** 2 + k[:, 1] ** 2
    matrix = matrix + np.diag(along(across, wavelength, tilt**2))
    values, vectors = np.linalg.eigh(matrix)
    middle = np.flatnonzero((h == 0).all(axis=1))[0]
    waves = (vectors * np.exp(1j * values * thickness)) @ vectors[middle]
    return h, waves


@pytest.mark.parametrize("tilt", [0.0, 5.0])
@pytest.mark.parametrize("repeat, tolerance", [(400, 1e-3), (1200, 5e-3)])
def test_thick_crystal_diffracts_as_bloch_waves(tilt, repeat, tolerance):
    # columns of atoms so close that the beam sees no layers; the potentials keep
    # the waves up to k_max, so the matrix has no element between waves farther
    # apart. The electrons that leave the disc of the waves are lost, which the
    # matrix does not know: a part of the second order in c
    a, c = 3.0, 0.1
    crystal = mp.System(
        positions=np.c_[np.full((repeat, 2), 0.7), c * (np.arange(repeat) + 0.5)],
        box=mp.Box((a, a, c * repeat)),
        elements=np.full(repeat, "H"),
    )
    tem = TransmissionMicroscopy(
        100, k_max=3.0, slice_thickness=c, tilt=(tilt, 0), precision="double"
    )
    pattern = tem.compute(crystal).diffraction()
    wavelength, _ = beam(100)
    start = np.sin(1e-3 * tilt) / wavelength
    h, waves = bloch(("H", a, c), 3.0, 100, start, c * repeat)
    middle = len(pattern.kx) // 2
    ours = pattern.intensity[0][middle + h[:, 1], middle + h[:, 0]]
    np.testing.assert_allclose(ours, np.abs(waves) ** 2, atol=tolerance)
    assert np.sort(ours)[-2] > 0.05  # far from the kinematic limit


def test_two_beams_exchange_the_electrons():
    # at the Bragg angle of g, half of g off the axis, the intensity of g is
    # sin²(π t / ξ), ξ = π / (σ V_g)
    a, c, repeat = 1.0, 4.0, 800
    crystal = mp.System(
        positions=np.c_[np.zeros((repeat, 2)), c * np.arange(repeat)],
        box=mp.Box((a, a, c * repeat)),
        elements=np.full(repeat, "H"),
    )
    wavelength, sigma = beam(100)
    tilt = -1e3 * np.arcsin(0.5 * wavelength / a)
    extinction = np.pi / (sigma * POTENTIAL * factor("H", 1 / a) / (a * a * c))
    depths = np.linspace(0.0, 1.0, 9) * extinction
    assert depths[-1] < 3200
    tem = TransmissionMicroscopy(
        100, k_max=2.0, slice_thickness=c, tilt=(tilt, 0.0), depths=depths
    )
    pattern = tem.compute(crystal).diffraction()
    middle = len(pattern.kx) // 2
    direct, strong = pattern.intensity[:, middle, middle : middle + 2].T
    expected = np.sin(np.pi * pattern.thickness / extinction) ** 2
    # the other waves take a few percent
    np.testing.assert_allclose(strong, expected, atol=0.05)
    np.testing.assert_allclose(direct, 1 - expected, atol=0.05)


def test_a_tilted_beam_has_a_longer_path():
    # atoms closer than the waves tell apart: a slab of a constant potential, which
    # turns the phase in proportion to the path, the thickness over the cosine
    crystal = build_crystal("sc", 0.8, elements="Al", repeat=(15, 15, 50))
    sigma = beam(200)[1]
    straight = sigma * POTENTIAL * factor("Al", 0.0)[()] * 40.0 / 0.8**3
    for tilt in ((0.0, 0.0), (120.0, 0.0), (90.0, -110.0)):
        tem = TransmissionMicroscopy(200, k_max=0.4, tilt=tilt, precision="double")
        wave = tem.compute(crystal).amplitudes[0, 0]
        middle = wave[wave.shape[0] // 2, wave.shape[1] // 2]
        cosine = np.sqrt(1 - (np.sin(1e-3 * np.array(tilt)) ** 2).sum())
        assert abs(middle) == pytest.approx(1.0, abs=1e-9)
        difference = np.angle(middle * np.exp(-1j * straight / cosine))
        assert difference == pytest.approx(0.0, abs=1e-8)


def test_atoms_between_planes(rng):
    # light atoms at any depth: the waves of an image are right, and all the more
    # for thinner slices
    size = (6.0, 7.0, 24.0)
    system = mp.System(
        positions=rng.random((12, 3)) * size, box=size, elements=np.full(12, "Li")
    )
    waves = {}
    for n in (12, 24, 48, 1536):
        result = TransmissionMicroscopy(
            200, k_max=4.0, slice_thickness=24.0 / n, precision="double"
        ).compute(system)
        k = np.hypot(result.kx, result.ky[:, None])
        waves[n] = result.amplitudes[0, 0][(k > 0) & (k < 1.2)]
    error = [
        np.linalg.norm(waves[n] - waves[1536]) / np.linalg.norm(waves[1536])
        for n in (12, 24, 48)
    ]
    assert error[0] < 0.08 and error[1] < 0.02 and error[2] < 0.005


def test_an_atom_scatters_alike_at_any_depth():
    # shared by two planes as a whole, its two parts would be out of phase at high
    # angles and the intensity lower by up to all of it
    rings = []
    for z in (4.0, 4.2, 4.5, 4.9):
        system = mp.System(
            positions=[[3.0, 4.0, z]], box=(8.0, 8.0, 8.0), elements=["Cu"]
        )
        pattern = TransmissionMicroscopy(200, k_max=7.0).compute(system).diffraction()
        k = np.hypot(pattern.kx, pattern.ky[:, None])
        rings.append(
            [
                pattern.intensity[0][(k >= low) & (k < high)].sum()
                for low, high in ((0.1, 1.5), (1.5, 3.0), (3.0, 7.0))
            ]
        )
    np.testing.assert_allclose(rings, np.tile(rings[0], (4, 1)), rtol=0.06)


@pytest.mark.parametrize(
    "element, limits", [("Au", (0.02, 0.08)), ("Cu", (0.01, 0.04))]
)
def test_scattering_close_to_a_heavy_nucleus(element, limits):
    # the potential in full, on a grid of 0.008 Å
    side = 5.0
    n = 640
    system = mp.System(
        positions=[[0.0, 0.0, 1.0]],
        box=mp.Box((side, side, 2.0), pbc=(True, True, False)),
        elements=[element],
    )
    pattern = TransmissionMicroscopy(200, k_max=6.0).compute(system).diffraction()
    k = np.fft.fftfreq(n) * n / side
    k = np.hypot(k, k[:, None])
    volts = factor(element, k) * (k <= 60.0) * POTENTIAL / side**2
    phase = beam(200)[1] * np.fft.ifft2(volts, norm="forward").real
    expected = np.abs(np.fft.fft2(np.exp(1j * phase), norm="forward")) ** 2
    ours = np.hypot(pattern.kx, pattern.ky[:, None])
    for (low, high), limit in zip(((0.1, 3.0), (3.0, 6.0)), limits):
        share = pattern.intensity[0][(ours >= low) & (ours < high)].sum()
        assert share == pytest.approx(
            expected[(k >= low) & (k < high)].sum(), rel=limit
        )


def test_mixed_precision_of_a_thick_sample():
    gold = build_crystal("fcc", 4.08, elements="Au", repeat=(3, 3, 120))
    images = [
        TransmissionMicroscopy(300, precision=precision, vibrations=0.02)
        .compute(gold)
        .diffraction()
        .intensity
        for precision in ("double", "mixed")
    ]
    assert np.abs(images[1] - images[0]).max() < 1e-4 * images[0].max()


def weak_object():
    """A hydrogen atom in one plane, with the phase that it gives each wave."""
    size = (20.0, 24.0)
    system = mp.System(positions=[[5.0, 6.0, 0.0]], box=(*size, 3.0), elements=["H"])
    wavelength, sigma = beam(200)
    return system, size, sigma * POTENTIAL / (size[0] * size[1])


@pytest.mark.parametrize(
    "lens",
    [
        Lens(defocus=600.0, spherical=1.2e7, aperture=16.0),
        Lens(defocus="scherzer", spherical=1.0e7, aperture=12.0, focal_spread=60.0),
        Lens(defocus=300.0, aperture=14.0, angular_spread=0.3),
        Lens(defocus=50.0, aperture=20.0, aberrations={"C12": (80.0, 30.0), "C50": (2e7, 0), "C34": (3e5, 10)}),
    ],
)  # fmt: skip
def test_image_of_a_weak_object_follows_the_contrast_transfer(lens):
    system, size, scale = weak_object()
    result = TransmissionMicroscopy(200, k_max=3.0, precision="double").compute(system)
    image = result.image(lens).intensity
    assert image.mean() == pytest.approx(1.0, abs=1e-4)
    ny, nx = image.shape
    waves = np.fft.fft2(image, norm="forward")
    for h in (4, 7, 10, 12):
        k = h / size[0]
        expected = 2 * lens.contrast_transfer(k, 200) * scale * factor("H", k)
        expected = expected * np.exp(-2j * np.pi * k * 5.0)
        # the image is the object seen through the lens but for the square of it
        assert waves[0, h] == pytest.approx(
            expected, abs=3e-2 * 2 * scale * factor("H", k)
        )


def test_phase_of_the_lens():
    wavelength, _ = beam(200)
    lens = Lens(defocus=300.0, spherical=1e7, aberrations={"C23": (5e3, 20.0)})
    k, phi = 0.6, 0.7
    a = wavelength * k
    expected = (2 * np.pi / wavelength) * (
        -0.5 * 300.0 * a**2 + 0.25 * 1e7 * a**4
        + 5e3 / 3 * a**3 * np.cos(3 * (phi - np.radians(20.0)))
    )  # fmt: skip
    ours = lens.phase(k * np.cos(phi), k * np.sin(phi), 200)
    assert ours == pytest.approx(expected, rel=1e-9)
    scherzer = Lens(defocus="scherzer", spherical=1e7)
    same = Lens(defocus=1.2 * np.sqrt(1e7 * wavelength), spherical=1e7)
    assert scherzer.phase(k, 0, 200) == pytest.approx(same.phase(k, 0, 200))


def test_the_kernels_have_the_phase_of_the_lens(rng):
    # every aberration at any angle: one coherent image by NumPy
    system, *_ = random_alloy(rng)
    result = TransmissionMicroscopy(80, k_max=2.0, precision="double").compute(system)
    lens = Lens(
        defocus=-40.0, spherical=2e5, aperture=30.0,
        aberrations={"C12": (30.0, 40.0), "C21": (900.0, 100.0), "C23": (700.0, -20.0),
                     "C41": (5e4, 5.0), "C45": (4e4, 12.0), "C56": (3e5, 7.0)},
    )  # fmt: skip
    image = result.image(lens)
    kx, ky = np.meshgrid(result.kx, result.ky)
    inside = np.hypot(kx, ky) <= 0.030 / result.wavelength
    through = result.amplitudes[0, 0] * inside * np.exp(-1j * lens.phase(kx, ky, 80))
    wave = (
        np.exp(2j * np.pi * np.outer(image.y, result.ky))
        @ through
        @ np.exp(2j * np.pi * np.outer(result.kx, image.x))
    )
    np.testing.assert_allclose(image.intensity, np.abs(wave) ** 2, atol=1e-10)


def test_partial_coherence_is_converged(rng):
    # against a fine sum over the focus and the angle
    system, *_ = random_alloy(rng)
    result = TransmissionMicroscopy(200, k_max=2.0, precision="double").compute(system)
    lens = Lens(defocus=500.0, aperture=15.0, focal_spread=50.0, angular_spread=0.4)
    image = result.image(lens).intensity
    kx, ky = np.meshgrid(result.kx, result.ky)
    x = np.linspace(-5, 5, 41)
    weights = np.exp(-0.5 * x * x)
    weights /= weights.sum()
    spread = 0.4e-3 / result.wavelength
    total = np.zeros_like(image)
    ny, nx = image.shape
    pads = np.ix_(np.arange(len(result.ky)) - len(result.ky) // 2, np.arange(len(result.kx)) - len(result.kx) // 2)  # fmt: skip
    for df, w in zip(x[::2], weights[::2] / weights[::2].sum()):
        shifted = Lens(defocus=500.0 - 50.0 * df)
        for qx, wx in zip(x[::4], weights[::4] / weights[::4].sum()):
            for qy, wy in zip(x[::4], weights[::4] / weights[::4].sum()):
                kxq, kyq = kx + spread * qx, ky + spread * qy
                inside = np.hypot(kxq, kyq) <= 0.015 / result.wavelength
                psi = np.zeros((ny, nx), dtype=complex)
                psi[pads] = (
                    result.amplitudes[0, 0]
                    * inside
                    * np.exp(-1j * shifted.phase(kxq, kyq, 200))
                )
                total += w * wx * wy * np.abs(np.fft.ifft2(psi, norm="forward")) ** 2
    # the edge of the aperture moves over the waves with the angle: a sum over
    # points finds it to a few per mille
    assert np.abs(image - total).max() < 6e-3 * total.max()
    x, w = _nodes(30.0)
    phases = np.linspace(0, 30, 50)
    np.testing.assert_allclose(
        np.exp(1j * np.outer(phases, x)) @ w, np.exp(-0.5 * phases**2), atol=2e-3
    )


def test_pixels_blur_and_dose(rng):
    system, *_ = random_alloy(rng)
    result = TransmissionMicroscopy(200, k_max=2.0).compute(system)
    lens = Lens(defocus=200.0, aperture=20.0)
    fine = result.image(lens)
    coarse = result.image(lens, pixel=1.0)
    assert coarse.intensity.shape == (13, 11)
    np.testing.assert_allclose(coarse.x, np.arange(11) + 0.5)
    # the mean over the area of a pixel, by the Fourier series on a finer grid
    ny, nx = fine.intensity.shape
    waves = np.fft.fft2(fine.intensity, norm="forward")
    kx, ky = np.fft.fftfreq(nx) * nx / 11.0, np.fft.fftfreq(ny) * ny / 13.0
    s = (np.arange(80) + 0.5) / 80
    x, y = 3 + s, 7 + s  # the pixel (7, 3)
    values = (
        np.exp(2j * np.pi * np.outer(y, ky))
        @ waves
        @ np.exp(2j * np.pi * np.outer(kx, x))
    )
    assert coarse.intensity[7, 3] == pytest.approx(values.real.mean(), abs=1e-5)
    blurred = result.image(lens, blur=0.5).intensity
    damped = np.fft.fft2(blurred, norm="forward")[0, 2]
    assert damped == pytest.approx(
        waves[0, 2] * np.exp(-2 * (np.pi * 0.5 * 2 / 11.0) ** 2)
    )
    noisy = result.image(lens, pixel=1.0, dose=1000.0, seed=3).intensity
    np.testing.assert_array_equal(
        noisy, result.image(lens, pixel=1.0, dose=1000.0, seed=3).intensity
    )
    counts = noisy * 1000.0
    np.testing.assert_allclose(counts, np.rint(counts), atol=1e-6)
    z = (noisy - coarse.intensity) / np.sqrt(coarse.intensity / 1000.0)
    assert abs(z.mean()) < 4 / np.sqrt(z.size)
    assert 0.7 < z.var() < 1.4


def test_random_displacements_damp_the_spots():
    # a thin crystal: the coherent part falls by exp(-4π² k² u²), u² along a
    # direction, and the rest goes between the spots
    crystal = build_crystal("fcc", 4.05, elements="Al", repeat=(6, 6, 1))
    still = TransmissionMicroscopy(200, k_max=3.0).compute(crystal).diffraction()
    tem = TransmissionMicroscopy(200, k_max=3.0, vibrations={"Al": 0.06}, samples=12)
    moving = tem.compute(crystal).diffraction()
    middle = len(still.kx) // 2
    for h in (2, 4, 6):
        k = h / 4.05
        ratio = (
            moving.intensity[0, middle, middle + 6 * h]
            / still.intensity[0, middle, middle + 6 * h]
        )
        assert ratio == pytest.approx(np.exp(-4 * np.pi**2 * k**2 * 0.02), abs=0.05)
    assert moving.intensity[0, middle + 7, middle + 9] > 1e-7
    assert still.intensity[0, middle + 7, middle + 9] < 1e-12
    each = TransmissionMicroscopy(k_max=2.0, vibrations=np.zeros(len(crystal)))
    plain = TransmissionMicroscopy(k_max=2.0).compute(crystal)
    np.testing.assert_array_equal(each.compute(crystal).amplitudes, plain.amplitudes)


def test_frames_are_averaged(rng):
    crystal = build_crystal("fcc", 4.05, elements="Al", repeat=(2, 2, 2))
    frames = [
        crystal.with_columns(
            positions=crystal["positions"] + 0.1 * rng.standard_normal((32, 3))
        )
        for _ in range(3)
    ]
    tem = TransmissionMicroscopy(k_max=2.0, precision="double")
    lens = Lens(defocus=100.0, aperture=20.0)
    done = []
    together = tem.compute(iter(frames), progress=lambda a, b: done.append((a, b)))
    assert together.amplitudes.shape[0] == 3
    assert done[-1] == (30, 30)
    singles = [tem.compute(frame) for frame in frames]
    np.testing.assert_allclose(
        together.image(lens).intensity,
        np.mean([s.image(lens).intensity for s in singles], axis=0),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        together.diffraction().intensity,
        np.mean([s.diffraction().intensity for s in singles], axis=0),
        atol=1e-14,
    )


def test_every_axis_of_the_box_is_a_view(rng):
    # a system turned so that an axis lies along z is seen as from that axis
    size = np.array([6.0, 7.0, 8.0])
    x = rng.random((20, 3)) * size
    elements = np.array(["C", "Cu"])[rng.integers(0, 2, 20)]
    system = mp.System(positions=x, box=size, elements=elements)
    tem = {"k_max": 2.0, "slice_thickness": 1.0, "precision": "double"}
    lens = Lens(defocus=80.0)
    for zone, order in (((1, 0, 0), (1, 2, 0)), ((0, 0, 2), (0, 1, 2))):
        turned = mp.System(
            positions=x[:, order], box=size[list(order)], elements=elements
        )
        a = TransmissionMicroscopy(zone_axis=zone, **tem).compute(system)
        b = TransmissionMicroscopy(**tem).compute(turned)
        np.testing.assert_allclose(a.amplitudes, b.amplitudes, atol=1e-10)
        np.testing.assert_allclose(
            a.image(lens).intensity, b.image(lens).intensity, atol=1e-10
        )
        np.testing.assert_allclose(a.axes, np.eye(3)[list(order[:2])], atol=1e-14)
    # from the other side: x stays, y and the beam turn round
    back = TransmissionMicroscopy(zone_axis=(0, 0, -1), **tem).compute(system)
    other = mp.System(positions=[1, 0, 0] * size + [1, -1, -1] * x + [-1, 1, 1] * np.array([size[0], 0, 0]) * 0 - np.array([size[0], 0, 0]), box=size, elements=elements)  # fmt: skip
    front = TransmissionMicroscopy(**tem).compute(other)
    np.testing.assert_allclose(back.axes, [[1, 0, 0], [0, -1, 0]], atol=1e-14)
    np.testing.assert_allclose(
        np.abs(back.amplitudes), np.abs(front.amplitudes), atol=1e-10
    )


def test_an_oblique_vector_along_the_beam():
    # only the thickness of the third vector counts
    straight = build_crystal("sc", 3.0, elements="Fe", repeat=(2, 2, 3))
    oblique = straight.with_box(mp.Box([[6, 0, 0], [0, 6, 0], [1.5, -1, 9]]))
    tem = TransmissionMicroscopy(k_max=2.0)
    np.testing.assert_allclose(
        tem.compute(oblique).amplitudes, tem.compute(straight).amplitudes, atol=1e-6
    )
    with pytest.raises(InvalidParameter, match="specimen"):
        TransmissionMicroscopy(zone_axis=(1, 1, 0)).compute(straight)
    sheared = straight.with_box(mp.Box([[6, 0, 0], [1, 6, 0], [0, 0, 9]]))
    with pytest.raises(InvalidParameter, match="right angles"):
        tem.compute(sheared)


def test_specimen_turns_a_crystal():
    # fcc along [110], as built with that direction along z
    a = 4.0
    crystal = build_crystal("fcc", a, elements="Al", repeat=(3, 3, 3))
    wide = (a * 6, a * np.sqrt(0.5) * 8, a * np.sqrt(0.5) * 4)
    turned = (wide[1], wide[0], wide[2])  # x is [1 -1 0]
    block = specimen(crystal, (1, 1, 0), turned, center=(0.1, 0.2, 0.3))
    built = build_crystal(
        "fcc", a, elements="Al", orientation=((0, 0, 1), (1, -1, 0), (1, 1, 0)), repeat=(6, 8, 4)
    )  # fmt: skip
    assert len(block) == len(built)
    np.testing.assert_allclose(np.diag(block.box.matrix), turned)
    assert block.box.pbc.tolist() == [True, True, False]
    numbered = crystal.with_columns(
        id=np.arange(5, len(crystal) + 5),
        image=np.zeros((len(crystal), 3), dtype=np.int32),
    )
    again = specimen(numbered, (1, 1, 0), turned)
    np.testing.assert_array_equal(again["id"], np.arange(1, len(again) + 1))
    assert "image" not in again.table.columns
    tem = TransmissionMicroscopy(k_max=1.5, slice_thickness=1.0)
    ours = tem.compute(specimen(crystal, (1, 1, 0), turned))
    theirs = tem.compute(built)
    np.testing.assert_allclose(
        ours.diffraction().intensity[0].T, theirs.diffraction().intensity[0], atol=2e-3
    )
    particle = crystal.with_box(mp.Box(crystal.box.matrix, pbc=False))
    assert len(specimen(particle, (0, 0, 1), (100, 100, 100))) == len(crystal)
    for arguments in (
        ((0, 0, 0), wide),
        ((0, 0, 1), (1, 2)),
        ((0, 0, 1), (1, -2, 3)),
        ((0, 0, 1), wide, (1, 2)),
    ):
        zone, size, *center = arguments
        with pytest.raises(InvalidParameter):
            specimen(crystal, zone, size, center=center[0] if center else None)
    with pytest.raises(InvalidParameter, match="no atoms"):
        specimen(particle, (0, 0, 1), (1, 1, 1), center=(500, 0, 0))


def test_convergent_beam_of_nothing_is_the_aperture():
    empty = mp.System(
        positions=np.zeros((0, 3)),
        box=(30.0, 40.0, 20.0),
        elements=np.zeros(0, dtype=str),
    )
    cbed = ConvergentBeamDiffraction(Lens(aperture=10.0, defocus=50.0), 100, k_max=1.0)
    pattern = cbed.compute(empty)
    kx, ky = np.meshgrid(pattern.kx, pattern.ky)
    inside = np.hypot(kx, ky) <= 0.010 / pattern.wavelength
    np.testing.assert_allclose(pattern.intensity[0], inside / inside.sum(), atol=1e-7)
    assert pattern.thickness == pytest.approx([20.0])


def test_convergent_beam_of_a_thin_atom():
    # the interference of the direct and of the scattered wave at the probe
    size = (20.0, 24.0)
    system = mp.System(positions=[[5.0, 6.0, 0.0]], box=(*size, 3.0), elements=["H"])
    lens = Lens(aperture=12.0, defocus=80.0)
    options = {"k_max": 2.0, "precision": "double"}
    cbed = ConvergentBeamDiffraction(lens, 200, (6.0, 6.5), **options)
    pattern = cbed.compute(system)
    kx, ky = np.meshgrid(pattern.kx, pattern.ky)
    waves = np.c_[kx.ravel(), ky.ravel()]
    inside = np.hypot(*waves.T) <= 0.012 / pattern.wavelength
    probe = np.exp(
        -1j * lens.phase(*waves.T, 200) - 2j * np.pi * (waves @ [6.0, 6.5])
    ) * inside / np.sqrt(inside.sum())  # fmt: skip
    wavelength, sigma = beam(200)
    volts = POTENTIAL / (20.0 * 24.0)
    middle = len(waves) // 2
    for at in (middle, middle + 5, middle + 17, middle - 40):
        change = waves[at] - waves[inside]
        scattered = factor("H", np.hypot(*change.T)) * np.exp(
            -2j * np.pi * (change @ [5.0, 6.0])
        )
        # once, and twice in the same plane with 1/2
        wave = probe[at] + 1j * sigma * volts * scattered @ probe[inside]
        assert pattern.intensity[0].ravel()[at] == pytest.approx(
            abs(wave) ** 2, abs=2e-3 * np.abs(probe).max() ** 2
        )
    default = ConvergentBeamDiffraction(lens, 200, **options).compute(system)
    centered = ConvergentBeamDiffraction(lens, 200, (10.0, 12.0), **options)
    np.testing.assert_array_equal(default.intensity, centered.compute(system).intensity)


@pytest.mark.parametrize(
    "change",
    [
        {"voltage": 0},
        {"voltage": np.nan},
        {"k_max": -1},
        {"slice_thickness": 0},
        {"zone_axis": (0, 0, 0)},
        {"tilt": (1, 2, 3)},
        {"tilt": (300, 0)},
        {"voltage": 5, "k_max": 6},
        {"depths": [-1]},
        {"depths": []},
        {"vibrations": {"Cu": 1}},
        {"vibrations": -1.0},
        {"vibrations": [1, 2]},
        {"vibrations": 0.1, "samples": 0},
        {"samples": 1.5},
        {"device": "tpu"},
        {"precision": "half"},
    ],
)
def test_settings_out_of_range(change):
    system = build_crystal("sc", 3.0, elements="Fe")
    with pytest.raises(InvalidParameter):
        TransmissionMicroscopy(**change).compute(system)


@pytest.mark.parametrize(
    "change",
    [
        {"defocus": "gauss"},
        {"defocus": "scherzer"},
        {"defocus": np.inf},
        {"spherical": np.nan},
        {"aperture": 0},
        {"focal_spread": -1},
        {"angular_spread": "a"},
        {"aberrations": {"C10": (1, 0)}},
        {"aberrations": {"C22": (1, 0)}},
        {"aberrations": {"A1": (1, 0)}},
        {"aberrations": {"C12": 5}},
        {"aberrations": {"C12": (np.inf, 0)}},
    ],
)
def test_lenses_out_of_range(change):
    with pytest.raises(InvalidParameter):
        Lens(**change)


def test_errors(rng):
    system = build_crystal("sc", 3.0, elements="Fe")
    tem = TransmissionMicroscopy(k_max=1.0)
    with pytest.raises(MissingProperty):
        tem.compute(system.drop("element"))
    with pytest.raises(InvalidParameter, match="no frames"):
        tem.compute([])
    with pytest.raises(InvalidParameter, match="must be a System"):
        tem.compute([1])
    with pytest.raises(InvalidParameter, match="same box"):
        tem.compute([system, build_crystal("sc", 3.1, elements="Fe")])
    token = mp.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        tem.compute(system, cancel=token)
    with pytest.raises(Cancelled):
        tem.compute(system).image(Lens(), cancel=token)
    wave = tem.compute(system)
    done = []
    wave.image(Lens(), progress=lambda a, b: done.append((a, b)))
    assert done == [(1, 1)]
    for change in ({"pixel": 0}, {"dose": -1}, {"blur": -1}):
        with pytest.raises(InvalidParameter):
            wave.image(Lens(), **change)
    with pytest.raises(InvalidParameter, match="must be a Lens"):
        wave.image(5)
    with pytest.raises(InvalidParameter, match="smaller aperture"):
        TransmissionMicroscopy().compute(system).image(
            Lens(spherical=1e8, angular_spread=5.0)
        )
    for lens in (Lens(), Lens(aperture=5, focal_spread=1), Lens(aperture=500), 3):
        with pytest.raises(InvalidParameter):
            ConvergentBeamDiffraction(lens)
    with pytest.raises(InvalidParameter, match="position"):
        ConvergentBeamDiffraction(Lens(aperture=5), position=(1, 2, 3))
