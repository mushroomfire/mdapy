# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The picture of a flat detector against sums written out in NumPy, the exact
coherence of pairs of atoms, Bragg's law and the intensity of a Bragg spot."""

import math

import numpy as np
import pytest

import mdapy
from mdapy import Box, System, _core
from mdapy.analysis import PowderDiffraction
from mdapy.analysis.xray import DetectorDiffraction, FlatDetector, XrayBeam
from mdapy.build import build_crystal
from mdapy.elements import xray_form_factors
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty

KEV_ANGSTROM = 12.398419843320026
SIGMA = 1 / (2 * math.sqrt(2 * math.log(2)))


def cluster(n=60, size=9.0, seed=0, elements=("Cu", "Au")):
    """Atoms at random in no box."""
    rng = np.random.default_rng(seed)
    x = rng.random((n, 3)) * size
    return System(
        x,
        Box(np.eye(3) * size, pbc=(False, False, False)),
        elements=rng.choice(elements, n).tolist(),
    )


def rotation(axis, degrees):
    """A rotation about an axis, right-handed (Rodrigues)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    cross = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return c * np.eye(3) + s * cross + (1 - c) * np.outer(axis, axis)


def towards(q, wavelength, pixel, shape, distance=100.0):
    """A beam for which q is on the Ewald sphere, and a detector whose middle it meets."""
    q = np.asarray(q, float)
    k, length = 2 * np.pi / wavelength, np.linalg.norm(q)
    sine = length / (2 * k)
    across = np.cross(q / length, [0.3, 0.2, 0.9])
    across /= np.linalg.norm(across)
    along = -sine * q / length + math.sqrt(1 - sine**2) * across
    ray = along + q / k
    side = ray - (ray @ along) * along
    beam = XrayBeam(
        wavelength=wavelength, direction=along, up=np.cross(side, along),
        polarization=None,
    )  # fmt: skip
    angle = math.degrees(math.acos(ray @ along))
    return beam, FlatDetector(distance, pixel, shape, tilt=(0, angle))


def amplitude(system, q, terms=None):
    """sum_j (f_j + f'_j + i f''_j) exp(+i q . r_j), the crystallographers' sign."""
    x = np.asarray(system["positions"])
    symbols = system["element"]
    total = 0
    for element in set(symbols.tolist()):
        f = xray_form_factors([element], np.linalg.norm(q, axis=-1).ravel())[0]
        f = f.reshape(q.shape[:-1]) + complex(*(terms or {}).get(element, (0, 0)))
        total = total + f * np.exp(1j * q @ x[symbols == element].T).sum(axis=-1)
    return total


def test_wave_vectors_from_the_geometry_by_hand():
    """Beam along z, up along y: x points to -z cross ... = right seen from the
    sample; the picture is the sum over the atoms at these wave vectors."""
    system = cluster()
    k = 2 * np.pi * 10 / KEV_ANGSTROM
    beam = XrayBeam(energy=10.0, polarization=None)
    # looking along +z with +y up, the right hand is -x
    np.testing.assert_allclose(beam.axes, [[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    detector = FlatDetector(50.0, (0.02, 0.03), (3, 5), center=(1.0, -20.0))
    at = np.empty((3, 5, 3))
    for row in range(3):
        for column in range(5):
            at[row, column] = [-(column - 1.0) * 0.02, (row + 20.0) * 0.03, 50.0]
    n = at / np.linalg.norm(at, axis=-1)[..., None]
    q = k * (n - [0, 0, 1])
    want = np.abs(amplitude(system, q)) ** 2 / len(system)
    # one node a pixel: the pixel is far narrower than a fringe of 9 Å
    image = DetectorDiffraction(beam, detector, tolerance=0.1, method="direct").compute(
        system
    )
    assert image.nodes == dict.fromkeys(image.nodes, 1)
    np.testing.assert_allclose(image.intensity, want, rtol=1e-10)
    np.testing.assert_allclose(image.q, np.linalg.norm(q, axis=-1), rtol=1e-12)
    np.testing.assert_allclose(
        np.cos(np.radians(image.two_theta)), n[..., 2], rtol=1e-12
    )
    np.testing.assert_allclose(
        np.tan(np.radians(image.azimuth[:, 2:])),
        at[:, 2:, 1] / -at[:, 2:, 0],
        rtol=1e-10,
    )
    np.testing.assert_allclose(image.x, (np.arange(5) - 1) * 0.02, atol=1e-15)
    np.testing.assert_allclose(image.y, (np.arange(3) + 20) * 0.03, atol=1e-15)
    assert image.atoms == 60 and image.method == "direct"


@pytest.mark.parametrize("direction", [(0, 0, 1), (1, -2, 0.5), (0, 1, 0)])
def test_tilt_rotation_and_direction(direction):
    """A detector turned in its plane, then up, then to the right, by rotations
    written out; the senses are those seen from the sample."""
    system = cluster(seed=1)
    beam = XrayBeam(wavelength=0.9, direction=direction, polarization=None)
    right, up, along = beam.axes
    np.testing.assert_allclose(beam.axes @ beam.axes.T, np.eye(3), atol=1e-14)
    # seen from the sample: the right hand is the direction of view times up
    np.testing.assert_allclose(np.cross(along, up), right, atol=1e-14)
    detector = FlatDetector(
        30.0, 0.05, (4, 6), center=(-60.0, 30.0), tilt=(25.0, 70.0), rotation=15.0
    )
    # from right towards up; up towards the beam's top; then towards the right
    turn = (
        rotation(np.cross(along, right), 70.0)
        @ rotation(np.cross(along, up), 25.0)
        @ rotation(np.cross(right, up), 15.0)
    )
    row, column = np.meshgrid(np.arange(4), np.arange(6), indexing="ij")
    at = (
        (column + 60.0)[..., None] * 0.05 * (turn @ right)
        + (row - 30.0)[..., None] * 0.05 * (turn @ up)
        + 30.0 * (turn @ along)
    )
    q = 2 * np.pi / 0.9 * (at / np.linalg.norm(at, axis=-1)[..., None] - along)
    image = DetectorDiffraction(beam, detector, tolerance=0.1).compute(system)
    np.testing.assert_allclose(
        image.intensity, np.abs(amplitude(system, q)) ** 2 / 60, rtol=1e-9
    )
    np.testing.assert_allclose(image.q, np.linalg.norm(q, axis=-1), rtol=1e-12)


def test_senses_of_the_angles():
    beam = XrayBeam(energy=8.0)
    plain = FlatDetector(100.0, 1.0, (3, 3)).angles(beam)
    assert plain.two_theta[1, 1] == 0
    # column 2 to the right, row 2 up
    np.testing.assert_allclose(plain.azimuth[1, 2], 0, atol=1e-12)
    np.testing.assert_allclose(plain.azimuth[2, 1], 90)
    np.testing.assert_allclose(plain.azimuth[2, 2], 45)
    np.testing.assert_allclose(plain.azimuth[0, 1], -90)
    one = (1, 1)
    up = FlatDetector(100.0, 1.0, one, tilt=(20, 0)).angles(beam)
    right = FlatDetector(100.0, 1.0, one, tilt=(0, 90)).angles(beam)
    np.testing.assert_allclose([up.two_theta[0, 0], up.azimuth[0, 0]], [20, 90])
    np.testing.assert_allclose(
        [right.two_theta[0, 0], right.azimuth[0, 0]], [90, 0], atol=1e-12
    )
    turned = FlatDetector(100.0, 1.0, (3, 3), rotation=30).angles(beam)
    np.testing.assert_allclose(turned.azimuth[1, 2], 30)


def test_solid_angle():
    """A cube of six detectors sees the whole sphere; a small pixel its area over the
    square of the distance times the obliquity."""
    beam = XrayBeam(energy=8.0)
    face = FlatDetector(50.0, (10.0, 5.0), (20, 10)).angles(beam).solid_angle
    assert face.sum() == pytest.approx(4 * np.pi / 6, rel=1e-12)
    far = FlatDetector(50.0, 0.01, (1, 1), center=(-3000, 1000))
    r = math.hypot(50.0, 30.0, 10.0)
    assert far.angles(beam).solid_angle[0, 0] == pytest.approx(
        1e-4 * 50 / r**3, rel=1e-6
    )


@pytest.mark.parametrize("band, far, error", [(0.0, 16, 1e-4), (0.02, 1, 1e-2)])
def test_average_against_the_coherence_of_pairs(band, far, error):
    """The mean over pixel, band and divergence is a sum over pairs of atoms with the
    product of the transforms of their densities: no nodes. That sum takes the wave
    vector linear in each. What it leaves out falls with the angles, so the sample is
    larger and the detector farther by the same factor; the product of band and place on
    the pixel stays, and is below 1 % for 2 %."""
    x = np.asarray(cluster(40, 200.0, seed=2)["positions"]) * far
    system = System(x, elements="Cu")
    energy, spread = 10.0, (1.5 / far, 3.0 / far)
    beam = XrayBeam(energy, bandwidth=band, divergence=spread, polarization=None)
    detector = FlatDetector(200.0 * far, 1.0, (1, 9), center=(-40.0, 25.0))
    image = DetectorDiffraction(
        beam, detector, weights={"Cu": 1.0}, tolerance=1e-6
    ).compute(system)
    k = 2 * np.pi * energy / KEV_ANGSTROM
    right, up, along = beam.axes
    d = (x[:, None] - x[None]).reshape(-1, 3)
    want, alone = np.empty(9), np.empty(9)
    for column in range(9):
        at = (column + 40) * right - 25 * up + 200 * far * along
        r = np.linalg.norm(at)
        n = at / r
        across = [k / r * (v - n * (n @ v)) for v in (right, up)]
        c = np.prod([np.sinc(d @ v / (2 * np.pi)) for v in across], axis=0)
        width = (band * SIGMA * k * (d @ (n - along))) ** 2
        for axis, s in zip((right, up), spread):
            width += (k * s * 1e-3 * SIGMA * (d @ axis)) ** 2
        c *= np.exp(-0.5 * width)
        want[column] = (c * np.cos(k * d @ (n - along))).sum() / 40
        alone[column] = np.abs(np.exp(1j * k * x @ (n - along)).sum()) ** 2 / 40
    np.testing.assert_allclose(image.intensity[0], want, rtol=error)
    # the average matters: one point of the pixel gives something else
    assert np.abs(alone / want - 1).max() > 0.5


def test_transform_equals_direct_sums():
    """One crystal with thermal motion, two elements, every kind of node: to the 1e-6
    of the transform relative to the scattering of atoms at random."""
    rng = np.random.default_rng(3)
    crystal = build_crystal("rocksalt", 5.64, elements=["Na", "Cl"], repeat=(4, 4, 4))
    moved = np.asarray(crystal["positions"]) + 0.1 * rng.normal(size=(len(crystal), 3))
    system = crystal.with_columns(positions=moved)
    beam = XrayBeam(
        12.0, bandwidth=0.05, divergence=20.0, direction=(0.1, 0.2, 1),
        polarization="linear",
    )  # fmt: skip
    detector = FlatDetector(60.0, 4.0, (12, 14), tilt=(10, 15))
    run = {"anomalous": {"Cl": (0.3, 0.7)}, "tolerance": 0.05}
    direct = DetectorDiffraction(beam, detector, method="direct", **run).compute(system)
    fast = DetectorDiffraction(beam, detector, method="transform", **run).compute(
        system
    )
    assert fast.method == "transform" and direct.nodes == fast.nodes
    assert min(direct.nodes.values()) >= 2
    np.testing.assert_allclose(fast.intensity, direct.intensity, rtol=3e-5, atol=1e-3)


def test_many_tiles_and_threads():
    """A sample that needs several tiles; the bits do not depend on the threads."""
    system = cluster(300, 150.0, seed=4, elements=("Cu",))
    beam = XrayBeam(energy=20.0, bandwidth=0.002)
    detector = FlatDetector(40.0, 1.0, (40, 30))
    images = []
    before = mdapy.get_num_threads()
    try:
        for threads in (1, 3):
            mdapy.set_num_threads(threads)
            images.append(
                DetectorDiffraction(beam, detector, method="transform").compute(system)
            )
    finally:
        mdapy.set_num_threads(before)
    np.testing.assert_array_equal(images[0].intensity, images[1].intensity)
    direct = DetectorDiffraction(beam, detector, method="direct").compute(system)
    np.testing.assert_allclose(images[0].intensity, direct.intensity, rtol=1e-4)


def test_laue_function_and_plain_sum():
    """taper=0: N_i cells along each axis give sin²(N h / 2) / sin²(h / 2)."""
    a, cells = 4.05, (5, 6, 7)
    system = build_crystal("sc", a, elements=["Al"], repeat=cells)
    beam = XrayBeam(energy=9.0, direction=(0.2, 0.1, 1.0), polarization=None)
    detector = FlatDetector(50.0, 0.001, (1, 9), center=(-5000.3, 3000.0))
    image = DetectorDiffraction(
        beam, detector, weights={"Al": 1.0}, taper=0.0, tolerance=0.1
    ).compute(system)
    right, up, along = beam.axes
    at = (np.arange(9) + 5000.3)[:, None] * 1e-3 * right - 3.0 * up + 50.0 * along
    n = at / np.linalg.norm(at, axis=1)[:, None]
    q = 2 * np.pi / beam.wavelength * (n - along)
    want = np.prod(
        [np.sin(c * q[:, i] * a / 2) ** 2 / np.sin(q[:, i] * a / 2) ** 2
         for i, c in enumerate(cells)], axis=0,
    )  # fmt: skip
    np.testing.assert_allclose(image.intensity[0], want / len(system), rtol=1e-8)


@pytest.mark.parametrize("turned", [(0.0, 0.0), (20.0, -12.0)])
def test_bragg_spot_place_and_integral(turned):
    """A (200) spot of a polychromatic beam. Its place and its sum over the solid angle
    follow from the integral over the wave vectors about the peak,
        ∫ d³q |A|² S(k) / (k² (1 - cos 2θ)),  k = -q² / (2 q . e),
    each at the point of the plane that its ray meets: no pixels in it."""
    a, rep = 3.6, 30
    energy, band, distance, pixel, n = 10.0, 0.1, 100.0, 0.5, 71
    k = 2 * np.pi * energy / KEV_ANGSTROM
    g = 2 * np.pi / a * 2
    theta = math.asin(g / 2 / k)
    # the crystal stays, and the beam comes so that (020) is in Bragg position
    along = np.array([0.0, -math.sin(theta), math.cos(theta)])
    beam = XrayBeam(energy, bandwidth=band, direction=along, polarization=None)
    peak = np.array([0.0, g, 0.0])
    ray = k * along + peak
    assert np.linalg.norm(ray) == pytest.approx(k)
    right, up, away = FlatDetector(distance, pixel, (n, n), tilt=turned)._frame(beam)
    hit = ray * distance / (ray @ away)
    center = tuple((n - 1) / 2 - round(float(hit @ v) / pixel) for v in (right, up))
    detector = FlatDetector(distance, pixel, (n, n), center=center, tilt=turned)
    # a Hann window along z and y, x of the box: weights sin²(π s)
    system = build_crystal("fcc", a, elements=["Cu"], repeat=rep)
    image = DetectorDiffraction(
        beam, detector, weights={"Cu": 1.0}, tolerance=3e-3
    ).compute(system)
    # by hand: the transform of a Hann window of length L about a peak, per atom
    length = a * rep
    edge = 2 * np.pi / length
    u = np.linspace(-6, 6, 121)
    with np.errstate(all="ignore"):
        window = np.sinc(u) / (1 - u * u) / 2
    window[np.isclose(np.abs(u), 1)] = 0.25
    w = window**2
    d = np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3) * edge
    w = (w[:, None, None] * w[:, None] * w).ravel()
    q = peak + d
    kq = -(q**2).sum(axis=1) / (2 * q @ along)
    way = q / kq[:, None] + along
    share = band * SIGMA * k
    spectrum = np.exp(-0.5 * ((kq - k) / share) ** 2) / (math.sqrt(2 * np.pi) * share)
    atoms = len(system)
    # |sum g|² of all atoms is atoms² times the window, over sum g² = atoms (3/8)³
    f = w * atoms**2 / (atoms * (3 / 8) ** 3) * spectrum
    f = f / (kq**2 * (1 - way @ along)) * ((u[1] - u[0]) * edge) ** 3
    place = way * (distance / (way @ away))[:, None]
    at = np.stack([place @ right, place @ up], 1)
    edges = [(-c - 0.5) * pixel for c in center]
    inside = (at > edges).all(axis=1) & (at < np.array(edges) + n * pixel).all(axis=1)
    f = f * inside
    sums = image.solid_angle * image.intensity
    assert sums.sum() == pytest.approx(f.sum(), rel=3e-3)
    x = (sums.sum(axis=0) @ image.x) / sums.sum()
    y = (sums.sum(axis=1) @ image.y) / sums.sum()
    middle = (f[:, None] * at).sum(axis=0) / f.sum()
    # within a twentieth of a pixel: half a pixel would show
    np.testing.assert_allclose([x, y], middle, atol=0.05 * pixel)


def test_friedel_pairs_of_zincblende():
    """f'' tells (111) from (-1-1-1): |f_Ga ± i f_As| with (f + f' + i f'')."""
    a = 5.653
    crystal = build_crystal("zincblende", a, elements=["Ga", "As"], repeat=3)
    terms = {"Ga": (-1.5, 3.9), "As": (-1.0, 0.6)}
    beam = XrayBeam(energy=10.5, direction=(0.3, 0.1, 1.0), polarization=None)
    g = 2 * np.pi / a * math.sqrt(3)
    detector = FlatDetector(40.0, 3.0, (9, 9), center=(4, 4))
    image = DetectorDiffraction(
        beam, detector, anomalous=terms, taper=0.0, tolerance=0.1, method="direct"
    ).compute(crystal)
    right, up, along = beam.axes
    row, column = np.meshgrid(np.arange(9) - 4, np.arange(9) - 4, indexing="ij")
    # the same sum over the atoms at the nodes, in the sign of the crystallographers
    nodes = image.nodes["pixel_x"], image.nodes["pixel_y"]
    u, wu = np.polynomial.legendre.leggauss(nodes[0])
    v, wv = np.polynomial.legendre.leggauss(nodes[1])
    total = weight = 0
    for i in range(nodes[0]):
        for j in range(nodes[1]):
            at = (
                (column + u[i] / 2)[..., None] * 3 * right
                + (row + v[j] / 2)[..., None] * 3 * up + 40 * along
            )  # fmt: skip
            r = np.linalg.norm(at, axis=-1)
            q = 2 * np.pi / beam.wavelength * (at / r[..., None] - along)
            share = wu[i] * wv[j] / r**3
            total = total + share * np.abs(amplitude(crystal, q, terms)) ** 2
            weight = weight + share
    np.testing.assert_allclose(
        image.intensity, total / weight / len(crystal), rtol=1e-8
    )
    # As at a (1, 1, 1) / 4 has the phase 2π 3/4 in (111): -i
    f = xray_form_factors(["Ga", "As"], g)
    ga, arsenic = f[0] + complex(*terms["Ga"]), f[1] + complex(*terms["As"])
    want = abs(ga - 1j * arsenic) ** 2, abs(ga + 1j * arsenic) ** 2
    assert abs(want[0] / want[1] - 1) > 0.2
    got = []
    for sign in (1, -1):
        q = sign * 2 * np.pi / a * np.ones(3)
        beam, detector = towards(q, 1.2, pixel=1e-4, shape=(1, 1))
        spot = DetectorDiffraction(beam, detector, anomalous=terms, taper=0.0)
        got.append(spot.compute(crystal).intensity[0, 0] / (len(crystal) / 4))
    np.testing.assert_allclose(got, want, rtol=1e-4)


def test_taper_removes_the_streaks_of_the_faces():
    """Independent random displacements of variance u² scatter f² (1 - exp(-q² u²)) per
    atom between the peaks, whatever the weights; the cut faces add streaks."""
    rng = np.random.default_rng(6)
    a, u = 3.6, 0.1
    crystal = build_crystal("fcc", a, elements=["Cu"], repeat=24)
    moved = np.asarray(crystal["positions"]) + u * rng.normal(size=(len(crystal), 3))
    system = crystal.with_columns(positions=moved)
    # a third of the way from (020) to (120), on the streak of the faces across x
    q = 2 * np.pi / a * np.array([1 / 3, 2, 0])
    beam, detector = towards(q, 1.2, pixel=1.0, shape=(40, 40))
    plain, smooth = (
        DetectorDiffraction(beam, detector, weights={"Cu": 1.0}, taper=t).compute(
            system
        )
        for t in (0.0, 1.0)
    )
    motion = 1 - np.exp(-(smooth.q**2) * u**2)
    # speckle: the mean of some hundred exponential variables
    assert (smooth.intensity / motion).mean() == pytest.approx(1, abs=0.15)
    middle = (slice(18, 22), slice(18, 22))
    assert (plain.intensity / motion)[middle].max() > 25
    assert (smooth.intensity / motion)[middle].max() < 8


def test_free_surfaces_keep_their_weight():
    """taper acts along periodic directions only, and moves atoms into the box."""
    free = cluster(seed=7)
    beam, detector = XrayBeam(energy=10.0), FlatDetector(50.0, 1.0, (4, 5))
    one, other = (
        DetectorDiffraction(beam, detector, taper=t).compute(free) for t in (0.0, 1.0)
    )
    np.testing.assert_array_equal(one.intensity, other.intensity)
    crystal = build_crystal("bcc", 3.2, elements=["W"], repeat=4)
    x = np.asarray(crystal["positions"]) + 0.7
    shifted = crystal.with_columns(positions=x + crystal.box.matrix[0])
    plain = crystal.with_columns(positions=x)
    run = DetectorDiffraction(beam, detector)
    np.testing.assert_allclose(
        run.compute(shifted).intensity, run.compute(plain).intensity, rtol=1e-9
    )


def test_half_taper_by_hand():
    crystal = build_crystal("bcc", 3.2, elements=["W"], repeat=(6, 1, 1))
    crystal = System(
        table=crystal.table,
        box=Box(crystal.box.matrix, pbc=(True, False, False)),
    )
    x = np.asarray(crystal["positions"])
    s = x[:, 0] / crystal.box.lengths[0]
    edge = np.minimum(s, 1 - s)
    g = np.where(edge < 0.25, np.sin(np.pi * edge / 0.5) ** 2, 1.0)
    beam = XrayBeam(energy=10.0, polarization=None)
    detector = FlatDetector(50.0, 0.001, (1, 1), center=(-9000, 2000))
    image = DetectorDiffraction(
        beam, detector, taper=0.5, weights={"W": 2.0}, tolerance=0.1
    ).compute(crystal)
    at = np.array([-9.0, -2.0, 50.0])
    q = 2 * np.pi / beam.wavelength * (at / np.linalg.norm(at) - [0, 0, 1])
    want = 4 * abs((g * np.exp(1j * x @ q)).sum()) ** 2 / (g**2).sum()
    assert image.intensity[0, 0] == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize(
    "polarization, angle", [("unpolarized", 0), ("circular", 0), ("linear", 30)]
)
def test_polarization(polarization, angle):
    atom = System([[0.0, 0.0, 0.0]], elements="Fe")
    detector = FlatDetector(20.0, 4.0, (8, 9), tilt=(0, 40))
    plain = DetectorDiffraction(
        XrayBeam(energy=10.0, polarization=None), detector
    ).compute(atom)
    beam = XrayBeam(energy=10.0, polarization=polarization, polarization_angle=angle)
    image = DetectorDiffraction(beam, detector, tolerance=1e-3).compute(atom)
    two, phi = np.radians(image.two_theta), np.radians(image.azimuth)
    want = (1 + np.cos(two) ** 2) / 2
    if polarization == "linear":
        want = 1 - (np.sin(two) * np.cos(phi - np.radians(angle))) ** 2
    # the factor and f² vary within a pixel of 4 mm at 20 mm
    fine = FlatDetector(20.0, 0.004, (1, 1), center=(-600.0, 300.0), tilt=(0, 40))
    np.testing.assert_allclose(image.intensity / plain.intensity, want, atol=0.02)
    one, two_ = (
        DetectorDiffraction(b, fine).compute(atom)
        for b in (beam, XrayBeam(energy=10.0, polarization=None))
    )
    t, p = math.radians(one.two_theta[0, 0]), math.radians(one.azimuth[0, 0])
    exact = (1 + math.cos(t) ** 2) / 2
    if polarization == "linear":
        exact = 1 - (math.sin(t) * math.cos(p - math.radians(angle))) ** 2
    assert one.intensity[0, 0] / two_.intensity[0, 0] == pytest.approx(exact, rel=1e-6)
    f = xray_form_factors(["Fe"], float(two_.q[0, 0]))[0]
    assert two_.intensity[0, 0] == pytest.approx(f**2, rel=1e-6)


def test_spectrum_table_equals_its_band():
    """A Gaussian given as a table is the Gaussian; two lines are their mean."""
    system = cluster(50, 15.0, seed=8)
    detector = FlatDetector(50.0, 2.0, (6, 7), center=(-8, 3))
    sigma = 10 * 0.03 * SIGMA
    e = np.linspace(10 - 7 * sigma, 10 + 7 * sigma, 400)
    table = XrayBeam(spectrum=(e, np.exp(-0.5 * ((e - 10) / sigma) ** 2)))
    plain = XrayBeam(energy=10.0, bandwidth=0.03)
    assert table.energy == pytest.approx(10.0, rel=1e-10)
    one, other = (
        DetectorDiffraction(b, detector, tolerance=1e-5).compute(system)
        for b in (table, plain)
    )
    np.testing.assert_allclose(one.intensity, other.intensity, rtol=2e-4)
    # lines of 1e-4 keV at 9 and 11 keV, three photons of the second for each of the first
    lines = XrayBeam(
        spectrum=([8.9999, 9, 9.0001, 10.9999, 11, 11.0001], [0, 1, 0, 0, 3, 0])
    )
    assert lines.energy == pytest.approx(10.5)
    image = DetectorDiffraction(lines, detector, tolerance=1e-5).compute(system)
    nine, eleven = (
        DetectorDiffraction(XrayBeam(energy=x), detector, tolerance=1e-5)
        .compute(system)
        .intensity
        for x in (9.0, 11.0)
    )
    np.testing.assert_allclose(image.intensity, (nine + 3 * eleven) / 4, rtol=2e-4)


def test_frames_photons_profile_and_ring():
    beam, detector = XrayBeam(energy=10.0), FlatDetector(50.0, 1.0, (30, 31))
    run = DetectorDiffraction(beam, detector)
    a, b = cluster(seed=9), cluster(seed=10)
    mean = run.compute(iter([a, b]))
    image = run.compute(a)
    np.testing.assert_allclose(
        mean.intensity, (image.intensity + run.compute(b).intensity) / 2
    )
    radius = 1.602176634e-19**2 / (
        4 * np.pi * 8.8541878128e-12 * 9.1093837015e-31 * 299792458.0**2
    )
    want = 1e6 * 60 * (radius * 1e10) ** 2 * image.solid_angle * image.intensity
    np.testing.assert_allclose(image.photons(1e6), want, rtol=1e-7)
    np.testing.assert_allclose(image.photons(1e6, atoms=600), 10 * want, rtol=1e-7)
    counts = image.photons(1e12, seed=1)
    np.testing.assert_array_equal(counts, np.rint(counts))
    np.testing.assert_array_equal(counts, image.photons(1e12, seed=1))
    want *= 1e6
    assert ((counts - want) ** 2 / want).mean() == pytest.approx(1, abs=0.2)
    angle, profile = image.profile(20)
    assert angle.shape == profile.shape == (20,)
    weight = image.solid_angle
    inside = (image.two_theta >= 5) & (image.two_theta < 9)
    _, one = image.profile(1, (5, 9))
    want = (weight * image.intensity)[inside].sum() / weight[inside].sum()
    assert one[0] == pytest.approx(want)
    azimuth, ring = image.ring((5, 9), 4)
    np.testing.assert_allclose(azimuth, [-135, -45, 45, 135])
    part = inside & (image.azimuth >= 0) & (image.azimuth < 90)
    want = (weight * image.intensity)[part].sum() / weight[part].sum()
    assert ring[2] == pytest.approx(want)
    assert np.isnan(image.ring((80, 90))[1]).all()
    assert FlatDetector(5.0, 1, (1, 1)).angles(beam).q.shape == (1, 1)
    single = DetectorDiffraction(beam, FlatDetector(5.0, 1, (1, 1))).compute(a)
    assert np.isfinite(single.profile(1)[1]).all()


def test_a_flat_spectrum_of_two_points_is_one_of_many():
    """And the picture is the mean over the energies, each of its own."""
    system = cluster(30, 60.0)
    detector = FlatDetector(40.0, 0.2, (9, 9), center=(-100, 40))
    energies = np.linspace(8, 24, 33)
    few, many = (
        DetectorDiffraction(
            XrayBeam(spectrum=(e, np.ones(len(e))), polarization=None),
            detector, tolerance=1e-5,
        ).compute(system)
        for e in (energies[[0, -1]], energies)
    )  # fmt: skip
    assert few.nodes["band"] > 64
    np.testing.assert_allclose(few.intensity, many.intensity, rtol=1e-4)
    t, w = np.polynomial.legendre.leggauss(400)
    alone = [
        DetectorDiffraction(
            XrayBeam(energy=16 + 8 * e, polarization=None), detector, tolerance=1e-5
        )
        .compute(system)
        .intensity
        for e in t
    ]
    np.testing.assert_allclose(few.intensity, np.tensordot(w / 2, alone, 1), rtol=1e-4)


def test_progress_and_cancel():
    system = cluster(200, 60.0)
    beam, detector = XrayBeam(energy=10.0), FlatDetector(50.0, 2.0, (20, 20))
    for method in ("direct", "transform"):
        seen = []
        run = DetectorDiffraction(beam, detector, method=method)
        run.compute([system, system], progress=lambda d, n: seen.append((d, n)))
        done = [d for d, _ in seen]
        assert done == sorted(done) and seen[-1] == (2000, 2000)
        token = mdapy.CancelToken()
        token.cancel()
        with pytest.raises(Cancelled):
            run.compute(system, cancel=token)


class Processor:
    """Stands for the GPU part: its calls by the kernels of the processor, so that what
    the Python side hands over is tested without a GPU."""

    def __init__(self):
        self.DetectorPictureSingle = self.DetectorPictureDouble = self.Picture

    @staticmethod
    def detector_direct(plan, x, s, first, intensity, single, progress):
        _core.analysis.detector_direct(plan, x, s, first, intensity, progress)

    class Picture:
        def __init__(self, plan, scale, low, inner, count, fractional, strength, first,
                     grid, half, factors, width, beta):  # fmt: skip
            self.plan = plan
            self.tiles = (np.array(scale), *map(np.array, (low, inner, count)))
            self.atoms = fractional, strength, first
            self.grid, self.half, self.kernel = grid, np.array(half), (width, beta)
            self.factors = factors
            self.sums = np.zeros(plan["nx"] * plan["ny"])

        def mark(self, marks, progress):
            _core.analysis.detector_mark(self.plan, *self.tiles, marks, progress)

        def add(self, tile, middle, progress):
            x, s, first = self.atoms
            cubes = []
            for a, b in zip(first[:-1], first[1:]):
                spread = _core.analysis.es_spread(
                    x[a:b], s[a:b], np.array(middle), np.array(self.grid), *self.kernel
                )
                cube = np.fft.fftn(spread.view(complex)[..., 0])
                for axis, (h, f) in enumerate(zip(self.half, self.factors)):
                    cube = cube.take(np.arange(-h, h + 1), axis=axis, mode="wrap")
                    cube *= f.reshape([-1 if i == axis else 1 for i in range(3)])
                cubes.append(cube)
            cubes = np.array(cubes)
            _core.analysis.detector_gather(
                self.plan, *self.tiles, np.array(tile),
                cubes.view(float).reshape(*cubes.shape, 2), np.array(middle) - self.half,
                *self.kernel, self.sums, progress,
            )  # fmt: skip

        def intensity(self, out):
            out += self.sums


@pytest.mark.parametrize("method", ["direct", "transform"])
def test_what_the_gpu_part_is_given(method, monkeypatch):
    part = Processor()
    monkeypatch.setattr("mdapy.calculators._gpu.cuda", lambda: part)
    system = cluster(300, 60.0)
    beam = XrayBeam(energy=12.0, bandwidth=0.01)
    detector = FlatDetector(50.0, 2.0, (30, 20))
    want = DetectorDiffraction(beam, detector, method=method).compute(system)
    run = DetectorDiffraction(beam, detector, method=method, device="cuda")
    seen = []
    got = run.compute(system, progress=lambda d, n: seen.append((d, n)))
    np.testing.assert_allclose(got.intensity, want.intensity, rtol=1e-9)
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)
    assert seen[-1] == (1000, 1000)
    token = mdapy.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        run.compute(system, cancel=token)

    def full(*arguments):
        raise MemoryError("the GPU has too little memory")

    part.detector_direct = part.DetectorPictureSingle = full
    with pytest.raises(MemoryError, match="300 atoms in mixed precision"):
        run.compute(system)


def test_refusals():
    beam, detector = XrayBeam(energy=10.0), FlatDetector(50.0, 1.0, (4, 4))
    good = cluster()
    for arguments in (
        {}, {"energy": 10, "wavelength": 1.0}, {"energy": 0}, {"wavelength": -1},
        {"energy": 10, "bandwidth": 0.5}, {"energy": 10, "bandwidth": -1},
        {"energy": 10, "divergence": -1}, {"energy": 10, "divergence": (1, 2, 3)},
        {"energy": 10, "divergence": "wide"}, {"energy": 10, "polarization": "round"},
        {"energy": 10, "polarization_angle": np.nan}, {"energy": 10, "up": (0, 0, 1)},
        {"energy": 10, "direction": (0, 0, 0)},
        {"spectrum": ([1, 2], [1, 1]), "bandwidth": 0.1}, {"spectrum": 3},
        {"spectrum": ([2, 1], [1, 1])}, {"spectrum": ([1, 2], [0, 0])},
        {"spectrum": ([1, 2], [1, -1])}, {"spectrum": ([1], [1])},
    ):  # fmt: skip
        with pytest.raises(InvalidParameter):
            XrayBeam(**arguments)
    for arguments in (
        (0, 1, (2, 2)), (10, 0, (2, 2)), (10, "a", (2, 2)), (10, 1, (2, 0)),
        (10, 1, (2, 2.5)), (10, 1, 4),
    ):  # fmt: skip
        with pytest.raises(InvalidParameter):
            FlatDetector(*arguments)
    for arguments in ({"center": 1}, {"tilt": (1, np.inf)}, {"rotation": None}):
        with pytest.raises(InvalidParameter):
            FlatDetector(10, 1, (2, 2), **arguments)
    for arguments in (
        {"taper": 2}, {"tolerance": 1}, {"method": "fast"}, {"weights": {"Cu": None}},
        {"weights": {"Cu": 1}, "anomalous": {"Cu": (1, 1)}}, {"device": "gpu"},
        {"precision": "single"},
    ):  # fmt: skip
        with pytest.raises(InvalidParameter):
            DetectorDiffraction(beam, detector, **arguments)
    for arguments in ((1, detector), (beam, 2)):
        with pytest.raises(InvalidParameter):
            DetectorDiffraction(*arguments)
    run = DetectorDiffraction(beam, detector)
    with pytest.raises(MissingProperty):
        run.compute(System([[0.0, 0.0, 0.0]]))
    for frames in ([], [good, 1], [good, cluster(20)]):
        with pytest.raises(InvalidParameter):
            run.compute(frames)
    with pytest.raises(InvalidParameter, match="atoms"):
        run.compute(good.filter(np.zeros(len(good), dtype=bool)))
    edge = System([[0.0, 0.0, 0.0]], np.eye(3) * 5, elements="Cu")
    with pytest.raises(InvalidParameter, match="taper=0"):
        run.compute(edge)
    heavy = System([[0.0, 0.0, 0.0]], elements="Og")
    with pytest.raises(InvalidParameter, match="Og"):
        run.compute(heavy)
    hard = DetectorDiffraction(
        XrayBeam(energy=200.0), FlatDetector(10.0, 1, (1, 1), tilt=(0, 90))
    )
    with pytest.raises(InvalidParameter, match="beyond"):
        hard.compute(good)
    far = System([[0.0, 0.0, 0.0], [1e5, 1e5, 9e4]], elements="Cu")
    wide = XrayBeam(energy=10.0, bandwidth=0.3, divergence=10.0)
    with pytest.raises(InvalidParameter, match="nodes"):
        DetectorDiffraction(wide, detector).compute(far)
    middle = System([[0.0, 0.0, 0.0], [400.0, 400.0, 400.0]], elements="Cu")
    with pytest.raises(InvalidParameter, match="points"):
        DetectorDiffraction(
            XrayBeam(energy=10.0, bandwidth=0.1, divergence=10.0), detector
        ).compute(middle)
    image = run.compute(good)
    for call in (
        lambda: image.photons(0), lambda: image.photons(1, atoms=-1),
        lambda: image.photons(1, seed=-1), lambda: image.profile(0),
        lambda: image.profile(5, (3, 2)), lambda: image.ring(4),
    ):  # fmt: skip
        with pytest.raises(InvalidParameter):
            call()


def test_powder_ring_equals_powder_diffraction():
    """The mean of a ring over all directions of a crystal is the powder pattern, which
    counts the waves of the box per bin: with the density of those waves, 4π q² dq V /
    (2π)³, and its factor (1 + cos² 2θ) / (sin² θ cos θ), the integrals agree."""
    a, rep = 3.6, 8
    crystal = build_crystal("fcc", a, elements=["Cu"], repeat=rep)
    wavelength = 1.2
    g = 2 * np.pi / a * math.sqrt(3)
    ring = 2 * math.degrees(math.asin(g * wavelength / 4 / np.pi))
    powder = PowderDiffraction(
        wavelength, (ring - 1, ring + 1), 1, lorentz=False, polarization=None
    ).compute(crystal)
    # sum over the waves of |A|² / N, at one length g: the integral over q of
    # mean |A|² / N times 4π q² V / (2π)³
    rng = np.random.default_rng(11)
    total = None
    # the pixels lie along a line through the ring; the 111 directions are drawn in a
    # cap about the one in Bragg position, with the share of the sphere it has
    distance = 100.0
    at = distance * math.tan(math.radians(ring))
    detector = FlatDetector(distance, (0.8, 0.02), (1, 81), center=(40 - at / 0.8, 0))
    unit = np.ones(3) / math.sqrt(3)
    cap, runs = math.radians(9), 1500
    for _ in range(runs):
        z = 1 - (1 - math.cos(cap)) * rng.random()
        phi, roll = rng.random(2) * 2 * np.pi
        # the crystal stays: draw the directions of the beam and of the ray about it
        e1 = np.cross(unit, [0.2, 0.5, 0.9])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(unit, e1)
        m = z * unit + math.sqrt(1 - z * z) * (math.cos(phi) * e1 + math.sin(phi) * e2)
        f1 = np.cross(m, [0.9, 0.1, 0.3])
        f1 /= np.linalg.norm(f1)
        across = math.cos(roll) * f1 + math.sin(roll) * np.cross(m, f1)
        half = math.radians(ring / 2)
        along = -math.sin(half) * m + math.cos(half) * across
        ray = along + 2 * math.sin(half) * m
        side = ray - (ray @ along) * along
        side /= np.linalg.norm(side)
        # x = along x up, so up = x x along
        beam = XrayBeam(
            wavelength=wavelength, direction=along, up=np.cross(side, along),
            polarization=None,
        )  # fmt: skip
        image = DetectorDiffraction(beam, detector, tolerance=0.1).compute(crystal)
        total = image.intensity[0] + (0 if total is None else total)
    share = (1 - math.cos(cap)) / 2 * 8 / runs
    q, mean = image.q[0], total * share
    volume = crystal.box.volume / (2 * np.pi) ** 3
    got = np.trapezoid(mean * 4 * np.pi * q**2 * volume, q)
    # of 1500 random directions; the tails beyond the line and the cap are below 1 %
    assert got == pytest.approx(powder.intensity[0], rel=0.05)


def test_stacking_faults_of_fcc():
    """Deformation faults at random between the (111) planes, each with probability p.
    The phase between planes m apart is z^m on average, z = (1 - p) w + p w*, w = exp(2πi /
    3), so the intensity along the streak through 11-1 and 200 is known exactly. The
    peaks move to -arg z: 111 to larger and 200 to smaller angles (Warren)."""
    rng = np.random.default_rng(12)
    near, cells, planes, p = 2.55, 5, 90, 0.12
    d = near * math.sqrt(2 / 3)
    a1, a2 = near * np.array([1, 0, 0]), near * np.array([0.5, math.sqrt(3) / 2, 0])
    box = Box(np.array([cells * a1, cells * a2, [0, 0, planes * d]]))
    i, j = np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij")
    sheet = i.ravel()[:, None] * a1 + j.ravel()[:, None] * a2
    # the wave along the sheets by which a step (a1 + a2) / 3 has the phase w
    flat = 2 * np.pi * np.linalg.inv(np.array([a1, a2, [0, 0, 1.0]]))[:, 0]
    assert flat @ (a1 + a2) / 3 == pytest.approx(2 * np.pi / 3)
    turns = np.concatenate([np.linspace(-0.41, -0.29, 13), np.linspace(0.59, 0.71, 13)])
    setups = [
        DetectorDiffraction(
            *towards(flat + [0, 0, 2 * np.pi * t / d], 0.9, 1e-4, (1, 1)),
            weights={"Cu": 1.0}, tolerance=0.1, method="direct",
        )
        for t in turns
    ]  # fmt: skip
    runs = 150
    got = np.empty((runs, len(turns)))
    for run in range(runs):
        steps = np.where(rng.random(planes) < p, 2, 1)
        where = np.cumsum(steps) % 3
        x = (
            sheet[None] + where[:, None, None] * (a1 + a2) / 3
            + np.arange(planes)[:, None, None] * [0, 0, d]
        ).reshape(-1, 3)  # fmt: skip
        system = System(x, box, elements="Cu")
        got[run] = [s.compute(system).intensity[0, 0] for s in setups]
    # planes weighted by sin²(π n / planes), and sheets by two Hann windows, whose sum
    # and sum of squares are 1/4 and (3/8)² of the atoms
    g = np.sin(np.pi * np.arange(planes) / planes) ** 2
    z = (1 - p) * np.exp(2j * np.pi / 3) + p * np.exp(-2j * np.pi / 3)
    pairs = np.correlate(g, g, "full")[planes - 1 :]
    powers = z ** np.arange(planes) * np.exp(
        2j * np.pi * np.outer(turns, np.arange(planes))
    )
    want = pairs[0] + 2 * (powers[:, 1:] @ pairs[1:]).real
    want *= (cells**2 / 4) ** 2 / (cells**2 * (3 / 8) ** 2) / pairs[0]
    mean, error = got.mean(axis=0), got.std(axis=0) / math.sqrt(runs)
    assert np.abs((mean - want) / error).max() < 4
    # centers of the two peaks: with the faults, and without
    shift = np.angle(z) / (2 * np.pi)
    assert shift > 1 / 3 + 0.02
    for part, perfect, place in (
        (slice(0, 13), -1 / 3, -shift), (slice(13, 26), 2 / 3, 1 - shift),
    ):  # fmt: skip
        top = np.average(turns[part], weights=mean[part] ** 3)
        assert top == pytest.approx(place, abs=0.006)
        assert abs(top - perfect) > 0.015


def test_ring_of_a_strained_powder():
    """The ring of grains strained alike by F, in a beam along z and with the sample
    turned by R: |F^T R q| = 2π / d0 (Higginbotham and McGonegle 2014, equation 7)."""
    rng = np.random.default_rng(13)
    a, wavelength, rep = 3.615, 1.24, 9
    strain = np.array([[0.97, 0.01, 0], [0, 1, 0.02], [0, 0, 0.90]])
    turn = rotation([0, 1, 0], -28.0)
    back = strain.T @ turn
    k, length = 2 * np.pi / wavelength, 2 * np.pi / a * math.sqrt(3)
    beam = XrayBeam(wavelength=wavelength, polarization=None)
    grain = np.asarray(build_crystal("fcc", a, repeat=(rep,) * 3)["positions"])
    grain = grain - grain.mean(axis=0)
    unit = np.ones(3) / math.sqrt(3)
    plain = 2 * math.degrees(math.asin(length / (2 * k)))
    shifts = []
    for azimuth in (0.0, 90.0, 180.0):
        c, s = math.cos(math.radians(azimuth)), math.sin(math.radians(azimuth))
        side = c * beam.axes[0] + s * beam.axes[1]

        def wave(two_theta, side=side):
            t = np.radians(two_theta)
            return k * (np.sin(t) * side + (np.cos(t) - 1) * beam.axes[2])

        low, high = 20.0, 60.0
        for _ in range(50):
            middle = (low + high) / 2
            if np.linalg.norm(back @ wave(middle)) > length:
                high = middle
            else:
                low = middle
        # a line of pixels across the ring, turned about the beam to its azimuth
        detector = FlatDetector(
            100.0, (0.35, 0.01), (1, 41), rotation=azimuth,
            center=(20 - 100 * math.tan(math.radians(middle)) / 0.35, 0),
        )  # fmt: skip
        toward = back @ wave(middle)
        toward /= np.linalg.norm(toward)
        total = 0
        for _ in range(250):
            # the (111) axis uniform in a cap about the one that diffracts
            cos = 1 - (1 - math.cos(0.14)) * rng.random()
            phi, roll = rng.random(2) * 360
            tip = rotation(
                np.cross(toward, [0.3, 0.5, 0.8]), math.degrees(math.acos(cos))
            )
            m = rotation(toward, phi) @ tip @ toward
            axis = np.cross(unit, m)
            q = rotation(m, roll) @ rotation(
                axis, math.degrees(math.acos(np.clip(unit @ m, -1, 1)))
            )
            x = grain @ q.T @ strain.T @ turn
            image = DetectorDiffraction(
                beam, detector, weights={"X": 1.0}, tolerance=0.1, method="direct"
            ).compute(System(x, elements="X"))
            total = total + image.intensity[0]
        angle = image.two_theta[0]
        top = total > 0.35 * total.max()
        fit = np.polyfit(angle[top] - middle, np.log(total[top]), 2)
        assert -fit[1] / (2 * fit[0]) == pytest.approx(0, abs=0.12)
        shifts.append(middle - plain)
    # the strain moves the ring by far more than that, and not alike everywhere
    assert max(shifts) - min(shifts) > 1.0
