# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Diffraction contrast against a plain NumPy implementation, the two-beam theory,
the multislice method with all beams and the contrast rules of dislocations."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis.microscopy import (
    DiffractionContrast,
    Lens,
    TransmissionMicroscopy,
)
from mdapy.build import build_crystal, insert_dislocation
from mdapy.elements import electron_form_factors
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty

IRON = build_crystal("bcc", 2.866, elements="Fe")
COPPER = build_crystal("fcc", 3.615, elements="Cu")
# x along [111], y along [11-2] and z along [-110]
TURNED = [(1, 1, 1), (1, 1, -2), (-1, 1, 0)]


@pytest.fixture
def rng():
    return np.random.default_rng(11)


def interaction(voltage):
    """γ λ in Å and λ in Å from CODATA 2018."""
    planck, mass, charge, light = (
        6.62607015e-34,
        9.1093837015e-31,
        1.602176634e-19,
        299792458.0,
    )
    energy, rest = charge * voltage * 1e3, mass * light**2
    wavelength = planck * light / np.sqrt(energy * (energy + 2 * rest)) * 1e10
    return (1 + energy / rest) * wavelength, wavelength


def factor(element, k):
    q = 2 * np.pi * np.ravel(k)
    f = electron_form_factors([element], q, parametrization="lobato")[0]
    return f.reshape(np.shape(k))


def lost(element, k, square, voltage, points=(1000, 64), farthest=60.0):
    """The absorptive factor at one wave: a plain polar sum around the middle."""
    b = 8 * np.pi**2 * square / 3
    r = (np.arange(points[0]) + 0.5) / points[0]
    weight = farthest * 3 * r**2 / points[0]
    r = farthest * r**3
    angle = 2 * np.pi * (np.arange(points[1]) + 0.5) / points[1]
    x, y = np.outer(r, np.cos(angle)), np.outer(r, np.sin(angle))
    product = factor(element, np.hypot(x + k / 2, y)) * factor(
        element, np.hypot(x - k / 2, y)
    )
    share = np.exp(-b * k * k / 4) - np.exp(-b * (k * k / 8 + r**2 / 2))
    total = (product.mean(axis=1) * share * r * weight).sum() * 2 * np.pi
    # beyond, both factors fall as the inverse square
    end = factor(element, np.array([farthest]))[0]
    total += np.pi * (farthest * end) ** 2 * np.exp(-b * k * k / 4)
    return 0.5 * interaction(voltage)[0] * total


def plain(system, contrast, g, slices, squares=None, thermal=False):
    """The beams (B, Y, X) behind a sample in an orthogonal box, seen along z, by sums
    over the atoms and discrete Fourier transforms, their waves in the order of
    numpy.fft; g the reflections (B, 3)."""
    over, wavelength = interaction(contrast.voltage)
    lx, ly, thickness = np.diag(system.box.matrix)
    size, step = np.array([lx, ly]), thickness / slices
    waves = np.rint(g[:, :2] * size)
    flat, k0 = waves / size, contrast.direction[:2] / wavelength
    reach = np.floor(contrast.k_max * size).astype(int)
    nx, ny = 10 * reach + 3  # the products take no wave back into a disc
    hx, hy = np.fft.fftfreq(nx) * nx, np.fft.fftfreq(ny) * ny
    q = np.stack(np.meshgrid(hx / lx, hy / ly), axis=-1)
    disc = np.hypot(*q.transpose(2, 0, 1)) <= contrast.k_max + 1e-12
    down = np.sqrt(wavelength**-2 - k0 @ k0)

    def along(k):
        return np.sqrt(wavelength**-2 - ((k0 + k) ** 2).sum(axis=-1)) - down

    half = np.where(disc, np.exp(1j * np.pi * step * along(flat[:, None, None] + q)), 0)
    cosine = wavelength * (down + along(flat))
    u = flat[1] / np.linalg.norm(flat[1])
    v = np.array([-u[1], u[0]])
    lean = (k0 @ v / down) * v - along(flat[1]) / np.linalg.norm(flat[1]) * u
    positions, symbols = system["positions"], system["element"]
    depth = thickness - positions[:, 2]
    slab = np.minimum((depth / step + 1e-9).astype(int), slices - 1)
    xy = positions[:, :2] + lean * ((slab + 0.5) * step - depth)[:, None]
    # an even function of the wave: a polynomial in the square
    table, absorbed = np.linspace(0, 2.4, 40), {}
    for element, square in (squares or {}).items():
        values = [lost(element, t, square, contrast.voltage) for t in table]
        absorbed[element] = np.polynomial.Chebyshev.fit(table**2, values, 20)
    psi = np.zeros((len(g), ny, nx), dtype=complex)
    psi[0, 0, 0] = 1

    def to_plane(a):
        return np.fft.ifft2(a, norm="forward")

    def cut(a):
        return to_plane(np.fft.fft2(a, norm="forward") * disc)

    for n in range(slices):
        psi = to_plane(psi * half)
        m = np.zeros((len(g), len(g), ny, nx), dtype=complex)
        for element in np.unique(symbols):
            r = xy[(slab == n) & (symbols == element)]
            square = 0.0 if squares is None else squares[element]
            for a in range(len(g)):
                for b in range(len(g)):
                    k = flat[a] - flat[b] + q
                    height = g[a, 2] - g[b, 2]
                    k = np.sqrt((k**2).sum(axis=-1) + height**2)
                    k[np.hypot(*q.transpose(2, 0, 1)) > 2 * contrast.k_max] = -1
                    f = np.zeros(k.shape, dtype=complex)
                    inside = k >= 0
                    f[inside] = factor(element, k[inside])
                    if squares is not None:
                        if not thermal:
                            f *= np.exp(-2 * np.pi**2 * square / 3 * k**2)
                        f[inside] += 1j * absorbed[element](k[inside] ** 2)
                    turn = np.exp(-2j * np.pi * (r @ (flat[a] - flat[b])))
                    ex = np.exp(-2j * np.pi * np.outer(r[:, 0], hx / lx))
                    ey = np.exp(-2j * np.pi * np.outer(hy / ly, r[:, 1]))
                    m[a, b] += to_plane(((ey * turn) @ ex) * f)
        m *= over / (lx * ly) / np.sqrt(cosine[:, None] * cosine)[:, :, None, None]
        first = term = cut(1j * np.einsum("abyx,byx->ayx", m, psi))
        higher = np.zeros_like(psi)
        for order in range(2, 12):
            term = 1j / order * np.einsum("abyx,byx->ayx", m, term)
            higher += term
        psi = np.fft.fft2(psi + first + cut(higher), norm="forward") * half
    return psi


def ordered(psi, shape):
    """Spectra in the order of numpy.fft as those of a ContrastWave."""
    y, x = (np.arange(n) - n // 2 for n in shape)
    return psi[:, y % psi.shape[1]][:, :, x % psi.shape[2]]


def cloud(rng, size=(23.0, 19.0, 16.0), atoms=60):
    positions = rng.random((atoms, 3)) * size
    elements = np.array(["Fe", "Al"])[rng.integers(0, 2, atoms)]
    return mp.System(positions, mp.Box(np.diag(size)), elements=elements.tolist())


@pytest.mark.parametrize("kind", ["rest", "vibrations", "thermal"])
def test_beams_as_a_plain_implementation(rng, kind):
    # atoms anywhere, a reflection with a part along the beam
    system = cloud(rng)
    squares = None if kind == "rest" else {"Fe": 0.03, "Al": 0.05}
    settings = dict(
        excitation_error=0.004,
        beams=(-1, 0, 1, 2),
        k_max=0.12,
        slice_thickness=4.0,
        vibrations=squares,
        thermal=kind == "thermal",
        orientation=[(12, 0, 1), (0, 1, 0), (-1, 0, 12)],
        roll=60.0,
    )
    contrast = DiffractionContrast(IRON, (2, 0, 0), precision="double", **settings)
    assert contrast.beams.tolist() == [[0, 0, 0], [2, 0, 0], [-2, 0, 0], [4, 0, 0]]
    g = np.array([0, 1, -1, 2])[:, None] * contrast.g
    assert contrast.g[2] == pytest.approx(-contrast.g[0] / 12)
    wave = contrast.compute(system)
    expected = ordered(
        plain(system, contrast, g, 4, squares, kind == "thermal"),
        wave.amplitudes.shape[3:],
    )
    tolerance = 1e-10 if kind == "rest" else 1e-8
    assert np.abs(wave.amplitudes[0, 0] - expected).max() < tolerance
    mixed = DiffractionContrast(IRON, (2, 0, 0), **settings).compute(system)
    assert mixed.amplitudes.dtype == np.complex64
    assert np.abs(mixed.amplitudes - wave.amplitudes).max() < 2e-6


def two_beams(contrast, errors, cell, shifts, thickness, square=0.0, element="Fe"):
    """The intensities of the two beams (2,) behind layers of a crystal, each of
    thickness and shifted so that the reflection changes by a phase, from the two
    coupled equations of a mean cell; square: that absorbs too."""
    over, wavelength = interaction(200)
    down = np.sqrt(wavelength**-2 - (contrast.direction[:2] / wavelength) ** 2 @ [1, 1])
    k = np.linalg.norm(contrast.g)
    behind = down + errors - contrast.g[2]
    volume = cell.box.volume / len(cell)
    f = factor(element, np.array([0.0, k])) * np.exp(
        -2 * np.pi**2 * square / 3 * np.array([0, k * k])
    )
    f = f.astype(complex)
    if square:
        f += 1j * np.array([lost(element, x, square, 200) for x in (0.0, k)])
    v = over / volume * f
    first, second = wavelength * down, wavelength * behind
    psi = np.array([1.0, 0.0], dtype=complex)
    for shift in shifts:
        mixed = v[1] / np.sqrt(first * second)
        matrix = np.array(
            [
                [v[0] / first, mixed * np.exp(2j * np.pi * shift)],
                [
                    mixed * np.exp(-2j * np.pi * shift),
                    v[0] / second + 2 * np.pi * errors,
                ],
            ]
        )
        values, vectors = np.linalg.eig(matrix)
        psi = vectors @ (
            np.exp(1j * values * thickness) * np.linalg.solve(vectors, psi)
        )
    return np.abs(psi) ** 2


@pytest.mark.parametrize("square", [None, 0.02])
def test_perfect_crystal_as_the_two_beam_theory(square):
    cell = 2.866
    crystal = build_crystal("bcc", cell, elements="Fe", repeat=(4, 4, 240))
    # every layer of atoms in the middle of a slab
    raised = crystal["positions"] + [0, 0, cell / 4]
    crystal = mp.System(raised, crystal.box, elements="Fe")
    depths = cell * np.arange(20, 241, 20)
    for error in (0.0, 0.003, -0.006):
        contrast = DiffractionContrast(
            IRON,
            (1, 1, 0),
            excitation_error=error,
            beams=(0, 1),
            depths=depths,
            slice_thickness=cell / 2,
            vibrations=square,
        )
        wave = contrast.compute(crystal)
        assert wave.thickness == pytest.approx(depths)
        expected = [
            two_beams(contrast, error, IRON, [0], t, square or 0.0) for t in depths
        ]
        np.testing.assert_allclose(wave.intensity(), expected, atol=2e-4)
        if square is None:
            # the formula of the books
            xi = contrast.extinction_distance
            deep = 1 + (error * xi) ** 2
            formula = np.sin(np.pi * depths * np.sqrt(deep) / xi) ** 2 / deep
            np.testing.assert_allclose(wave.intensity()[:, 1], formula, atol=2e-3)
            assert contrast.absorption_distance == np.inf
        # the images of a perfect crystal are flat
        image = wave.dark_field(depth=3)
        assert np.ptp(image.intensity) < 1e-5
        assert image.intensity.mean() == pytest.approx(wave.intensity()[3, 1])


def test_fault_between_two_halves():
    # the lower half shifted so that the phase of the reflection jumps by 120°
    crystal = build_crystal("bcc", 2.866, elements="Fe", repeat=(4, 4, 100))
    raised = crystal["positions"] + [0, 0, 2.866 / 4]
    for error in (0.0, 0.004):
        contrast = DiffractionContrast(
            IRON, (1, 1, 0), excitation_error=error, beams=(0, 1), slice_thickness=1.433
        )
        shift = contrast.g / (contrast.g @ contrast.g) / 3
        positions = raised.copy()
        positions[positions[:, 2] < 50 * 2.866] += shift
        faulted = mp.System(positions, crystal.box, elements="Fe")
        intensity = contrast.compute(faulted).intensity()[0]
        expected = two_beams(contrast, error, IRON, [0, 1 / 3], 50 * 2.866)
        np.testing.assert_allclose(intensity, expected, atol=2e-4)


def test_more_beams_approach_all_beams():
    # a crystal with a bump, against the multislice method with every wave
    crystal = build_crystal(
        "bcc", 2.866, elements="Fe", orientation=TURNED, repeat=(6, 3, 20)
    )
    x, y, z = crystal["positions"].T
    lx, ly, lz = np.diag(crystal.box.matrix)
    bump = np.exp(np.cos(2 * np.pi * x / lx) + np.cos(2 * np.pi * y / ly) - 2)
    moved = crystal["positions"] + np.outer(bump * np.sin(np.pi * z / lz), [0.6, 0, 0])
    sample = mp.System(moved, crystal.box, elements="Fe")
    settings = dict(orientation=TURNED, excitation_error=0.004, k_max=0.09)
    few = DiffractionContrast(IRON, (1, 1, 0), **settings)
    tilt = np.arcsin(few.direction[:2]) * 1e3
    every = TransmissionMicroscopy(200, k_max=4.0, tilt=tuple(tilt)).compute(sample)
    table = few.reflections()
    rows = table.select("h", "k", "l").to_numpy()
    # one of the reflections that differ only along the beam
    flat = [r for r in rows.tolist() if -r[0] + r[1] == 0][:40]
    errors = []
    for beams in ((0, 1), None, [(0, 0, 0), *flat]):
        wave = DiffractionContrast(IRON, (1, 1, 0), beams=beams, **settings).compute(
            sample
        )
        reach = np.array(wave.amplitudes.shape[3:]) // 2
        wanted = np.rint(few.g[:2] * [lx, ly]).astype(int)[::-1]
        middle = np.array(every.amplitudes.shape[2:]) // 2 + wanted
        rows_, columns = (slice(m - r, m + r + 1) for m, r in zip(middle, reach))
        part = every.amplitudes[0, 0][rows_, columns]
        inside = np.hypot(wave.kx, wave.ky[:, None]) <= few.k_max + 1e-9
        difference = (np.abs(wave.amplitudes[0, 0, 1]) - np.abs(part)) * inside
        errors.append(
            np.sqrt((difference**2).sum() / (np.abs(part * inside) ** 2).sum())
        )
    print(errors, len(flat))
    assert errors[2] < 0.05 and errors[2] < errors[1] < errors[0]


def shaken(crystal, square, rng):
    moves = rng.normal(0, np.sqrt(square / 3), (len(crystal), 3))
    return mp.System(crystal["positions"] + moves, crystal.box, elements="Cu")


def test_absorption_as_moving_atoms(rng):
    # the electrons that random displacements scatter between the beams
    square = 0.021
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(7, 7, 80))
    settings = dict(excitation_error=0.003, roll=100.0, vibrations=square, k_max=0.1)
    fixed = DiffractionContrast(COPPER, (2, 0, 0), **settings).compute(crystal)
    moving = DiffractionContrast(COPPER, (2, 0, 0), thermal=True, **settings).compute(
        [shaken(crystal, square, rng) for _ in range(6)]
    )
    assert moving.amplitudes.shape[0] == 6
    print(fixed.intensity(), moving.intensity())
    np.testing.assert_allclose(moving.intensity(), fixed.intensity(), atol=0.012)


def dislocation(burgers, line, normal, repeat=(24, 4, 30)):
    crystal = build_crystal(
        "bcc", 2.866, elements="Fe", orientation=TURNED, repeat=repeat
    )
    b = np.array(burgers) * 2.866 * np.sqrt(3) / 2
    center = np.diag(crystal.box.matrix) / 2 + 0.3
    return insert_dislocation(crystal, b, line=line, normal=normal, center=center)


def middle_contrast(system, reflection, error=0.004):
    """The contrast of the dark field away from the edges of the box, where the
    displacements of a single dislocation do not fit its periods."""
    contrast = DiffractionContrast(
        IRON, reflection, orientation=TURNED, excitation_error=error, beams=(0, 1)
    )
    m = contrast.compute(system).dark_field()
    keep = np.abs(m.x - m.x.mean()) < 0.25 * np.ptp(m.x)
    rows = np.abs(m.y - m.y.mean()) < 0.25 * np.ptp(m.y)
    image = m.intensity[np.ix_(rows, keep)]
    return image.std() / image.mean()


def test_invisible_dislocations():
    # a screw along x, its displacements along x too: only a reflection with a part
    # along x sees it
    screw = dislocation((1, 0, 0), "x", "z", (4, 24, 30))
    assert middle_contrast(screw, (1, 1, 0)) > 0.2
    assert middle_contrast(screw, (1, 1, -2)) < 1e-3
    # an edge along y does not move atoms along y
    edge = dislocation((1, 0, 0), "y", "z")
    assert middle_contrast(edge, (1, 1, 0)) > 0.2
    assert middle_contrast(edge, (1, 1, -2)) < 1e-2
    # an edge along the beam moves them across its plane too: g·b = 0 but not
    # g·(b x l) = 0, a weak contrast
    upright = dislocation((1, 0, 0), "z", "y", (24, 14, 30))
    seen, weak = (middle_contrast(upright, g) for g in ((1, 1, 0), (1, 1, -2)))
    print(seen, weak)
    assert 0.02 < weak < 0.8 * seen


def test_side_of_a_weak_beam_line():
    edge = dislocation((1, 0, 0), "y", "z", (40, 2, 40))
    sides = {}
    for g in (1, -1):
        for error in (0.02, -0.02):
            contrast = DiffractionContrast(
                IRON, (g, g, 0), orientation=TURNED, excitation_error=error
            )
            m = contrast.compute(edge).dark_field(Lens(aperture=3.0))
            line = m.intensity.mean(axis=0)
            near = np.abs(m.x - m.x.mean()) < 25
            # the image is projected along the beam from the middle of the sample
            lean = contrast.direction[0] / -contrast.direction[2]
            lean += contrast.g[0] * contrast.wavelength / 2
            core = np.diag(edge.box.matrix)[0] / 2 + 0.3
            core += lean * np.diag(edge.box.matrix)[2] / 2
            sides[g, error] = m.x[near][line[near].argmax()] - core
    print(sides)
    assert all(3.0 < abs(side) < 7.0 for side in sides.values())
    signs = {key: np.sign(side) for key, side in sides.items()}
    assert signs[1, 0.02] == signs[-1, -0.02] == -signs[1, -0.02] == -signs[-1, 0.02]


def loop_displacements(x, normal, radius, burgers, poisson=0.29, sides=24):
    """The displacements of isotropic elasticity (N, 3) around a prismatic loop at
    the origin: Burgers' formula, half of burgers just above the loop."""
    e = np.cross(normal, [1.0, 0.0, 0.3])
    e /= np.linalg.norm(e)
    angle = 2 * np.pi * np.arange(sides + 1) / sides
    corners = radius * (
        np.outer(np.cos(angle), e) + np.outer(np.sin(angle), np.cross(normal, e))
    )
    solid, line, gradient = np.zeros(len(x)), np.zeros_like(x), np.zeros_like(x)
    far = np.linalg.norm(x, axis=1)
    nodes, weights = np.polynomial.legendre.leggauss(3)
    for p, q in zip(corners[:-1], corners[1:]):
        a, b = p - x, q - x
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        over = -(x * np.cross(a, b)).sum(axis=1)
        under = far * la * lb - (x * a).sum(axis=1) * lb - (x * b).sum(axis=1) * la
        solid += 2 * np.arctan2(over, under + (a * b).sum(axis=1) * far)
        for node, weight in zip(nodes, weights):
            r = p + (node + 1) / 2 * (q - p) - x
            length = np.linalg.norm(r, axis=1)[:, None]
            m = np.cross(burgers, (q - p) * weight / 2)
            line += m / length
            gradient += m / length - r * (r @ m)[:, None] / length**3
    return -(np.outer(solid, burgers) - line + gradient / (2 - 2 * poisson)) / (
        4 * np.pi
    )


def test_inside_and_outside_contrast_of_loops():
    # platelets of 1/2[111] planes added or taken out, seen along [001]
    cells, radius, normal = 44, 26.0, np.ones(3) / np.sqrt(3)
    burgers = normal * 2.866 * np.sqrt(3) / 2
    crystal = build_crystal("bcc", 2.866, elements="Fe", repeat=(cells,) * 3)
    length = cells * 2.866
    center = np.full(3, length / 2) + [0.11, 0.07, 0.05]
    x = crystal["positions"] - center
    height = x @ normal
    flat = np.linalg.norm(x - np.outer(height, normal), axis=1) < radius
    layer = flat & (height >= 0) & (height < np.linalg.norm(burgers) - 1e-9)
    moves = loop_displacements(x, normal, radius, burgers)
    loops = {
        1: np.concatenate([x + moves, (x + moves - burgers)[layer]]),
        -1: (x - moves)[~layer],
    }
    box = mp.Box(crystal.box.matrix, pbc=(True, True, False))
    points = np.arange(-50.0, 51.0, 10.0)
    px, py = (a.ravel() for a in np.meshgrid(points, points))
    for kind, positions in loops.items():
        sample = mp.System(positions + center, box, elements="Fe")
        for g, error in ((1, 0.012), (1, -0.012), (-1, 0.012), (-1, -0.012)):
            contrast = DiffractionContrast(
                IRON, (g, g, 0), excitation_error=error, beams=(0, 1)
            )
            m = contrast.compute(sample).dark_field()
            lean = contrast.direction[:2] / -contrast.direction[2]
            lean = lean + contrast.g[:2] * contrast.wavelength / 2
            # the kinematic theory: a sum along each column with the displacements
            wave = 0
            for z in np.arange(-length / 2 + 0.7, length / 2, 3.0):
                along = lean * z
                at = np.column_stack([px - along[0], py - along[1], 0 * px + z])
                move = kind * loop_displacements(at, normal, radius, burgers)
                wave = wave + np.exp(-2j * np.pi * (move @ contrast.g - error * z))
            theory = np.abs(wave) ** 2
            shift = center[:2] + lean * length / 2
            columns = np.abs(m.x - (points + shift[0])[:, None]).argmin(axis=1)
            rows = np.abs(m.y - (points + shift[1])[:, None]).argmin(axis=1)
            seen = m.intensity[np.ix_(rows, columns)].ravel()
            agreement = np.corrcoef(theory, seen)[0, 1]
            # the distance of the bright line from the rim in the plane of the loop
            sx, sy = np.meshgrid(m.x - shift[0], m.y - shift[1])
            away = np.sqrt(sx**2 + sy**2 + (sx + sy) ** 2) - radius
            light = m.intensity - np.median(m.intensity)
            light = np.clip(light - 0.3 * light.max(), 0, None) * (np.abs(away) < 20)
            side = (light * away).sum() / light.sum()
            print(kind, g, error, agreement, side)
            assert agreement > 0.9
            assert np.sign(side) == np.sign(kind * g * error)


def test_grains_light_up_with_their_own_reflection():
    # two grains side by side, turned by 20 degrees about the beam
    wide = build_crystal("bcc", 2.866, elements="Fe", repeat=(60, 60, 40))
    x = wide["positions"] - [86.0, 86.0, 0.0]
    c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
    turned = x @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    keep = (np.abs(x[:, :2]) < 50).all(axis=1) & (x[:, 0] < 0)
    kept = (np.abs(turned[:, :2]) < 50).all(axis=1) & (turned[:, 0] >= 0)
    box = mp.Box(np.diag([100.0, 100.0, 40 * 2.866]))
    grains = mp.System(
        np.concatenate([x[keep], turned[kept]]) + [50.0, 50.0, 0.0],
        box,
        elements="Fe",
    )
    first = DiffractionContrast(IRON, (1, 1, 0), roll=100.0)
    # the turned cell names the reflection of the second grain
    cell = mp.System(
        IRON["positions"] @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]),
        IRON.box.matrix @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]),
        elements="Fe",
    )
    second = DiffractionContrast(cell, (1, 1, 0), roll=100.0)
    for contrast, bright in ((first, 0), (second, 1)):
        m = contrast.compute(grains).dark_field()
        lean = 114.6 * contrast.direction[0] / -contrast.direction[2]
        halves = [
            m.intensity[:, np.abs(m.x - at - lean / 2) < 12].mean() for at in (25, 75)
        ]
        assert halves[bright] > 50 * halves[1 - bright]


def test_orientation_names_the_crystal_of_the_sample():
    edge = dislocation((1, 0, 0), "y", "z", (12, 2, 14))
    named = DiffractionContrast(
        IRON, (1, 1, 0), orientation=TURNED, excitation_error=0.004
    )
    # the same planes in the cell that is turned itself
    cell = build_crystal("bcc", 2.866, elements="Fe", orientation=TURNED)
    lengths = np.diag(cell.box.matrix)
    indices = named.g * lengths
    assert indices == pytest.approx(np.rint(indices), abs=1e-9)
    direct = DiffractionContrast(
        cell, tuple(np.rint(indices).astype(int)), excitation_error=0.004
    )
    assert direct.roll == named.roll
    assert direct.extinction_distance == pytest.approx(named.extinction_distance)
    a, b = named.compute(edge), direct.compute(edge)
    np.testing.assert_allclose(a.amplitudes, b.amplitudes, atol=2e-6)
    # a sample whose axes are exchanged, seen along the same direction of the crystal
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 9, 10))
    rng = np.random.default_rng(5)
    positions = crystal["positions"] + rng.normal(0, 0.05, (len(crystal), 3))
    crystal = mp.System(positions, crystal.box, elements="Cu")
    order = [1, 2, 0]
    exchanged = mp.System(
        positions[:, order], crystal.box.matrix[np.ix_(order, order)], elements="Cu"
    )
    one = DiffractionContrast(COPPER, (0, 2, 0), zone_axis=(1, 0, 0)).compute(crystal)
    two = DiffractionContrast(
        COPPER, (0, 2, 0), orientation=[(0, 1, 0), (0, 0, 1), (1, 0, 0)]
    ).compute(exchanged)
    np.testing.assert_allclose(one.amplitudes, two.amplitudes, atol=2e-6)
    # four indices for a hexagonal crystal
    zinc = build_crystal("hcp", 2.66, c=4.95, elements="Zn")
    turned = DiffractionContrast(
        zinc,
        (0, 0, 2),
        orientation=[(0, 0, 0, 1), (2, -1, -1, 0), (0, 1, -1, 0)],
        roll=100.0,
    )
    np.testing.assert_allclose(turned.g, [2 / 4.95, 0, 0], atol=1e-12)


def test_image_of_a_repeated_and_a_moved_sample(rng):
    system = cloud(rng)
    contrast = DiffractionContrast(IRON, (2, 0, 0), roll=80.0, precision="double")
    # the waves of the beams are those of the box: a box in which the crystal fits
    fits = 3 * 2.866
    system = mp.System(
        system["positions"], np.diag([3 * fits, 2 * fits, 16.0]), elements="Fe"
    )
    wave = contrast.compute(system)
    beside = system["positions"] + [3 * fits, 0.0, 0.0]
    twofold = mp.System(
        np.concatenate([system["positions"], beside]),
        np.diag([6 * fits, 2 * fits, 16.0]),
        elements="Fe",
    )
    twice = contrast.compute(twofold)
    y, x = (np.array(wave.amplitudes.shape[3:]) - 1) // 2
    middle = twice.amplitudes.shape[4] // 2
    columns = middle + 2 * np.arange(-x, x + 1)
    np.testing.assert_allclose(
        twice.amplitudes[..., columns], wave.amplitudes, atol=1e-9
    )
    moved = mp.System(system["positions"] + [3.7, -5.1, 0.0], system.box, elements="Fe")
    np.testing.assert_allclose(
        np.abs(contrast.compute(moved).amplitudes), np.abs(wave.amplitudes), atol=2e-8
    )


def test_single_precision_in_a_wide_box(rng):
    wide = build_crystal("bcc", 2.866, elements="Fe", repeat=(500, 3, 20))
    positions = wide["positions"] + rng.normal(0, 0.08, (len(wide), 3))
    system = mp.System(positions, wide.box, elements="Fe")
    waves = [
        DiffractionContrast(
            IRON, (2, 0, 0), roll=80.0, precision=precision, vibrations=0.02
        ).compute(system)
        for precision in ("double", "mixed")
    ]
    assert waves[0].size[0] == pytest.approx(1433.0)
    difference = np.abs(waves[0].amplitudes - waves[1].amplitudes)
    assert difference.max() < 1e-6
    a, b = (w.dark_field().intensity for w in waves)
    np.testing.assert_allclose(a, b, atol=2e-6)


def test_results_do_not_depend_on_the_threads(rng):
    edge = dislocation((1, 0, 0), "y", "z", (12, 2, 14))
    results = []
    before = mp.get_num_threads()
    try:
        for threads in (1, 2, 5):
            mp.set_num_threads(threads)
            contrast = DiffractionContrast(
                IRON, (1, 1, 0), orientation=TURNED, vibrations=0.02
            )
            results.append(contrast.compute(edge).amplitudes)
    finally:
        mp.set_num_threads(before)
    for other in results[1:]:
        np.testing.assert_array_equal(results[0], other)


def test_reflections_and_the_angle_about_them():
    contrast = DiffractionContrast(COPPER, (2, 0, 0), excitation_error=0.002)
    assert contrast.g == pytest.approx([2 / 3.615, 0, 0])
    assert np.linalg.norm(contrast.direction) == pytest.approx(1.0)
    table = contrast.reflections()
    row = table.filter((table["h"] == 2) & (table["k"] == 0) & (table["l"] == 0))
    assert row["excitation_error"][0] == pytest.approx(0.002, abs=1e-9)
    assert row["extinction_distance"][0] == pytest.approx(contrast.extinction_distance)
    # each lies by its error from the sphere along the normal
    _, wavelength = interaction(200)
    k = contrast.direction / wavelength
    g = table.select("h", "k", "l").to_numpy() / 3.615
    ends = k + g + table["excitation_error"].to_numpy()[:, None] * [0, 0, -1.0]
    np.testing.assert_allclose(np.linalg.norm(ends, axis=1), 1 / wavelength, rtol=1e-12)
    shares = 1 / (
        1 + (table["excitation_error"] * table["extinction_distance"]).to_numpy() ** 2
    )
    np.testing.assert_allclose(table["share"], shares, rtol=1e-9)
    assert (np.diff(table["share"]) < 1e-8).all()

    # no other angle has the reflections outside the row weaker
    def others(contrast):
        t = contrast.reflections()
        return t.filter((t["k"] != 0) | (t["l"] != 0))["share"].sum()

    assert contrast.roll in np.arange(60, 171, 2)
    for roll in (60.0, 100.0, 140.0, 170.0):
        other = DiffractionContrast(
            COPPER, (2, 0, 0), excitation_error=0.002, roll=roll
        )
        assert others(contrast) <= others(other) + 1e-2
    # equal reflections of the crystal have equal angles
    assert {DiffractionContrast(COPPER, g).roll for g in ((0, 2, 0), (-2, 0, 0))} == {
        DiffractionContrast(COPPER, (2, 0, 0)).roll
    }
    # the rows of large errors stay short
    far = DiffractionContrast(COPPER, (2, 0, 0), excitation_error=0.05, roll=100.0)
    assert far.beams[:, 0].tolist() == [0, 2, -6, -4, -2, 4, 6, 8, 10, 12]


def test_images_of_the_beams():
    edge = dislocation((1, 0, 0), "y", "z", (12, 2, 14))
    contrast = DiffractionContrast(
        IRON, (1, 1, 0), orientation=TURNED, depths=[20.0, 50.0]
    )
    done = []
    wave = contrast.compute(edge, progress=lambda a, b: done.append((a, b)))
    slabs = done[-1][1]
    assert [d[0] for d in done] == sorted(d[0] for d in done)
    step = np.diag(edge.box.matrix)[2] / slabs
    assert done[-1][0] * step == pytest.approx(wave.thickness[1])
    assert np.abs(wave.thickness - [20.0, 50.0]).max() <= step / 2
    assert len(wave.thickness) == 2
    # Parseval: the mean of an image is the share of the beam
    share = wave.intensity()
    assert wave.bright_field(depth=0).intensity.mean() == pytest.approx(share[0, 0])
    assert wave.dark_field().intensity.mean() == pytest.approx(share[1, 1])
    double = wave.dark_field(beam=(2, 2, 0), depth=1).intensity.mean()
    assert double == pytest.approx(share[1, wave.beams.tolist().index([2, 2, 0])])
    # a smaller aperture keeps fewer waves
    small = wave.dark_field(Lens(aperture=1.0)).intensity
    assert small.mean() < share[1, 1] and np.ptp(small) < np.ptp(
        wave.dark_field().intensity
    )
    for beam in ((9, 9, 0), 3, (1, 1)):
        with pytest.raises(InvalidParameter, match="beam must be one of"):
            wave.dark_field(beam=beam)


@pytest.mark.parametrize(
    "change, match",
    [
        ({"excitation_error": 0.5}, "within 0.2"),
        ({"k_max": 0.0}, "k_max"),
        ({"k_max": 0.4}, "half of the distance"),
        ({"slice_thickness": np.nan}, "slice_thickness"),
        ({"depths": [-1.0]}, "depths"),
        ({"precision": "half"}, "precision"),
        ({"device": "tpu"}, "device"),
        ({"voltage": 0}, "voltage"),
        ({"thermal": True}, "vibrations too"),
        ({"vibrations": -1.0}, "mean square"),
        ({"vibrations": {"Fe": 0.1}}, "no value for"),
        ({"zone_axis": (1, 0, 0.1)}, "across the beam"),
        ({"reflection": (1, 0, 0)}, "no reflection"),
        ({"reflection": (0.5, 0, 0)}, "three integers"),
        ({"reflection": "abc"}, "three integers"),
        ({"reflection": (2000, 0, 0)}, "above 1000"),
        ({"roll": np.inf}, "roll"),
        ({"roll": 1500.0}, "at most 200"),
        ({"zone_axis": (0.35, 0, 1)}, "tilted by"),
        ({"beams": (0, 2)}, "transmitted beam and the reflection"),
        ({"beams": (0, 1, 1)}, "must differ"),
        ({"beams": (0.0, 1.0)}, "multiples"),
        ({"beams": range(-40, 40)}, "at most 64"),
        ({"orientation": [(1, 0, 0), (2, 0, 0), (0, 0, 1)]}, "must differ"),
        ({"orientation": [(1, 0, 0), (0, 1, 0), (0, 0, -1)]}, "right-handed"),
    ],
)
def test_settings_out_of_range(change, match):
    settings = {"reflection": (2, 0, 0), **change}
    with pytest.raises(InvalidParameter, match=match):
        DiffractionContrast(COPPER, settings.pop("reflection"), **settings)


def test_errors(rng):
    with pytest.raises(InvalidParameter, match="must be a System"):
        DiffractionContrast("Cu", (2, 0, 0))
    with pytest.raises(MissingProperty):
        DiffractionContrast(COPPER.drop("element"), (2, 0, 0))
    with pytest.raises(InvalidParameter, match="no atoms"):
        DiffractionContrast(COPPER.gather([]), (2, 0, 0))
    contrast = DiffractionContrast(COPPER, (2, 0, 0), roll=100.0, depths=[1e4])
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
    with pytest.raises(InvalidParameter, match="behind the sample"):
        contrast.compute(crystal)
    absorbing = DiffractionContrast(COPPER, (2, 0, 0), vibrations={"Cu": 0.02})
    with pytest.raises(InvalidParameter, match="no value for"):
        absorbing.compute(cloud(rng))
    token = mp.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        DiffractionContrast(COPPER, (2, 0, 0)).compute(crystal, cancel=token)
    # no atoms and one layer of them
    empty = crystal.gather([])
    wave = DiffractionContrast(COPPER, (2, 0, 0)).compute(empty)
    assert wave.intensity()[0] == pytest.approx([1.0] + [0.0] * (len(wave.beams) - 1))
    flat = mp.System(
        crystal["positions"][crystal["positions"][:, 2] < 0.1],
        mp.Box(crystal.box.matrix, pbc=(True, True, False)),
        elements="Cu",
    )
    layer = DiffractionContrast(COPPER, (2, 0, 0)).compute(flat)
    assert layer.intensity().sum() == pytest.approx(1.0, abs=1e-5)
