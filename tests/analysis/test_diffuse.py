# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import itertools

import numpy as np
import pytest

import mdapy
from mdapy.analysis import DiffuseScattering, DiffuseScatteringResult
from mdapy.build import build_crystal
from mdapy.elements import neutron_scattering_lengths, xray_form_factors
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty

A = 3.2
SPIN = {"Mo": 1.0, "W": 1.0, "Nb": -1.0, "Ta": -1.0}


def alloy(repeat=(4, 5, 6), seed=0, shake=0.0, elements=("Mo", "Nb", "Ta", "W")):
    """A bcc crystal with its elements at random, its atoms moved at random
    by shake Å along each axis."""
    system = build_crystal("bcc", A, repeat=repeat)
    rng = np.random.default_rng(seed)
    system = system.with_columns(element=rng.choice(elements, len(system)).tolist())
    if shake:
        moved = system["positions"] + rng.normal(scale=shake, size=(len(system), 3))
        system = system.with_columns(positions=moved)
    return system


def spin(element, q):
    return np.full(q.shape, SPIN[element])


def neutron(element, q):
    return np.full(q.shape, neutron_scattering_lengths([element])[0])


def xray(element, q):
    return xray_form_factors([element], q.ravel())[0].reshape(q.shape)


def sum_over_atoms(system, points, weight, subtract_mean=True, laue=False):
    """The intensity by the sum over the atoms at each point (h, k, l) in
    reciprocal lattice units, I = |sum_j (w_j - <w>) exp(-i q.r_j)|^2 / N."""
    lengths = np.diag(system.box.matrix)
    cells = np.rint(lengths / A)
    q = 2 * np.pi * points * cells / lengths
    length = np.linalg.norm(q, axis=-1)
    r = system["positions"] - system.box.origin
    element = np.array(system.table["element"].to_list())
    names = sorted(set(element))
    w = {e: weight(e, length) for e in names}
    c = {e: np.mean(element == e) for e in names}
    mean = sum(c[e] * w[e] for e in names)
    amplitude = np.zeros(length.shape, dtype=complex)
    for e in names:
        phases = np.exp(-1j * q.reshape(-1, 3) @ r[element == e].T).sum(axis=1)
        factor = w[e] - mean if subtract_mean else w[e]
        amplitude += factor * phases.reshape(length.shape)
    intensity = np.abs(amplitude) ** 2 / len(element)
    if laue:
        intensity /= sum(c[e] * (w[e] - mean) ** 2 for e in names)
    return intensity


def cube_points(result):
    return np.stack(np.meshgrid(result.h, result.k, result.l, indexing="ij"), axis=-1)


RADIATIONS = [
    ({"weights": SPIN}, spin),
    ({"radiation": "neutron"}, neutron),
    ({"radiation": "xray"}, xray),
    ({"radiation": "xray", "weights": {"Mo": 5.0}}, None),
]


def mixed(element, q):
    return np.full(q.shape, 5.0) if element == "Mo" else xray(element, q)


@pytest.mark.parametrize("given, weight", RADIATIONS)
@pytest.mark.parametrize("subtract_mean, laue", [(True, False), (False, True)])
def test_on_the_sites_the_fft_is_the_sum_over_atoms(given, weight, subtract_mean, laue):
    system = alloy()
    analysis = DiffuseScattering(
        A,
        center=(1, 0.2, -0.5),
        half_width=0.4,
        subtract_mean=subtract_mean,
        laue=laue,
        **given,
    )
    result = analysis.compute(system)
    assert result.method == "fft"
    assert result.intensity.shape == (2 * 2 + 1, 2 * 2 + 1, 2 * 2 + 1)
    np.testing.assert_array_equal(result.cells, [4, 5, 6])
    np.testing.assert_allclose(result.center, [1, 0.2, -0.5])
    np.testing.assert_allclose(result.h, 1 + np.arange(-2, 3) / 4)
    np.testing.assert_allclose(result.l, -0.5 + np.arange(-2, 3) / 6)
    expected = sum_over_atoms(
        system, cube_points(result), weight or mixed, subtract_mean, laue
    )
    np.testing.assert_allclose(result.intensity, expected, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("given, weight", RADIATIONS[:3])
@pytest.mark.parametrize("tolerance", [1e-3, 1e-6, 1e-10])
def test_off_the_sites_the_nufft_is_the_sum_within_tolerance(given, weight, tolerance):
    system = alloy(shake=0.1, seed=1)
    analysis = DiffuseScattering(
        A, center=(1, 0, 0), half_width=0.5, tolerance=tolerance, **given
    )
    result = analysis.compute(system)
    assert result.method == "nufft"
    expected = sum_over_atoms(system, cube_points(result), weight)
    # the tolerance holds for the amplitudes, relative to the largest
    error = np.abs(np.sqrt(result.intensity) - np.sqrt(expected)).max()
    assert error <= 3 * tolerance * np.sqrt(expected.max())


def test_a_translation_moves_the_atoms_off_the_sites_and_changes_nothing():
    system = alloy(seed=2)
    analysis = DiffuseScattering(
        A, weights=SPIN, center=(1, 1, 0), half_width=1.0, tolerance=1e-10
    )
    on = analysis.compute(system)
    moved = system.with_columns(positions=system["positions"] + [0.31, -1.7, 2.9])
    off = analysis.compute(moved)
    assert (on.method, off.method) == ("fft", "nufft")
    np.testing.assert_allclose(off.intensity, on.intensity, atol=1e-8)


def test_perfect_b2_scatters_at_h_alone():
    system = build_crystal("cscl", A, elements=("Mo", "Ta"), repeat=(4, 4, 4))
    result = DiffuseScattering(
        A, weights={"Mo": 1.0, "Ta": -1.0}, center=(1, 0, 0), laue=True
    ).compute(system)
    expected = np.zeros(result.intensity.shape)
    expected[2, 2, 2] = len(system)
    np.testing.assert_allclose(result.intensity, expected, atol=1e-9)
    assert result.at(1, 0, 0) == pytest.approx(len(system))
    distance, shell = result.radial()
    np.testing.assert_allclose(distance, [0.125, 0.375])
    np.testing.assert_allclose(shell, [len(system), 0], atol=1e-9)


def test_without_the_mean_bcc_has_its_bragg_peaks():
    system = build_crystal("bcc", A, elements="Mo", repeat=(3, 3, 3))
    b = neutron_scattering_lengths(["Mo"])[0]
    analysis = DiffuseScattering(
        A, "neutron", center=(1, 1, 0), half_width=1.0, subtract_mean=False
    )
    result = analysis.compute(system)
    assert result.at(1, 1, 0) == pytest.approx(len(system) * b**2)
    # (1 0 0), (2 1 0) are forbidden for bcc, the others between are empty
    assert result.at(1, 0, 0) == pytest.approx(0, abs=1e-9)
    assert result.at(2, 1, 0) == pytest.approx(0, abs=1e-9)
    peaks = np.argwhere(result.intensity > 1)
    found = {tuple(np.round(cube_points(result)[tuple(p)], 9)) for p in peaks}
    assert found == {
        (x, y, z)
        for x, y, z in itertools.product((0, 1, 2), (0, 1, 2), (-1, 0, 1))
        if (x + y + z) % 2 == 0
    }
    with pytest.raises(InvalidParameter, match="Laue"):
        DiffuseScattering(A, "neutron", laue=True).compute(system)


@pytest.mark.parametrize("shake", [0.0, 0.1])
def test_cubic_symmetry_is_the_mean_over_the_48_images(shake):
    system = alloy(repeat=(3, 3, 3), seed=4, shake=shake)
    analysis = DiffuseScattering(
        A, "xray", center=(1, 1, 0), half_width=0.7, symmetrize="cubic"
    )
    result = analysis.compute(system)
    assert result.method == ("fft" if shake == 0 else "nufft")
    points = cube_points(result)
    expected = np.zeros(result.intensity.shape)
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            image = np.stack([s[i] * points[..., p[i]] for i in range(3)], axis=-1)
            expected += sum_over_atoms(system, image, xray)
    # (1 1 0) is a Bragg peak, empty without the mean
    np.testing.assert_allclose(result.intensity, expected / 48, rtol=1e-5, atol=1e-9)


def test_the_opposite_center_is_the_cube_turned_over():
    system = alloy(shake=0.1, seed=5)
    analysis = DiffuseScattering(A, weights=SPIN, center=(1, 0.4, 0.5))
    result = analysis.compute(system)
    opposite = DiffuseScattering(A, weights=SPIN, center=(-1, -0.4, -0.5))
    np.testing.assert_allclose(
        opposite.compute(system).intensity,
        result.intensity[::-1, ::-1, ::-1],
        rtol=1e-6,
        atol=1e-9,
    )


@pytest.mark.parametrize("shake", [0.0, 0.1])
def test_the_same_for_any_number_of_threads(shake):
    system = alloy(repeat=(6, 6, 6), seed=6, shake=shake)
    analysis = DiffuseScattering(A, "xray", center=(1, 0, 0), symmetrize="cubic")
    found = []
    for threads in (1, 4, 3):
        with mdapy.num_threads(threads):
            found.append(analysis.compute(system).intensity)
    for intensity in found[1:]:
        np.testing.assert_array_equal(intensity, found[0])


def synthetic(cells=(8, 8, 8), center=(1.0, 0.0, 0.0), reach=(4, 4, 4)):
    """A result whose intensity at each point is its distance from the
    center in reciprocal lattice units."""
    cells = np.array(cells)
    axes = [c + np.arange(-m, m + 1) / n for c, m, n in zip(center, reach, cells)]
    offsets = np.meshgrid(*(x - c for x, c in zip(axes, center)), indexing="ij")
    distance = np.sqrt(sum(o * o for o in offsets))
    return DiffuseScatteringResult(
        h=axes[0],
        k=axes[1],
        l=axes[2],
        intensity=distance,
        center=np.array(center),
        cells=cells,
        a=np.full(3, A),
        method="fft",
    )


def brute_force_profile(result, steps, directions=None, within=15.0):
    """The mean of the intensity in shells of whole numbers of steps, the
    points counted by exact integer distances, along the directions by
    their angle."""
    reach = (len(result.h) - 1) // 2
    sums, counts = {}, {}
    for i, j, k in itertools.product(range(-reach, reach + 1), repeat=3):
        squared = i * i + j * j + k * k
        shell = 0
        while ((shell + 1) * steps) ** 2 <= squared:
            shell += 1
        if shell * steps >= reach or (shell + 1) * steps > reach:
            continue
        if directions is not None:
            if squared == 0:
                continue
            v = np.array([i, j, k]) / np.sqrt(squared)
            angles = [
                np.degrees(np.arccos(min(1.0, abs(v @ d) / np.linalg.norm(d))))
                for d in np.atleast_2d(directions)
            ]
            if min(angles) >= within:
                continue
        value = result.intensity[i + reach, j + reach, k + reach]
        sums[shell] = sums.get(shell, 0.0) + value
        counts[shell] = counts.get(shell, 0) + 1
    bins = reach // steps
    return np.array(
        [sums[s] / counts[s] if s in counts else np.nan for s in range(bins)]
    )


@pytest.mark.parametrize("steps", [1, 2])
def test_radial_and_directional_profiles(steps):
    result = synthetic()
    width = None if steps == 1 else steps / 8
    distance, shell = result.radial(width)
    np.testing.assert_allclose(distance, (np.arange(4 // steps) + 0.5) * steps / 8)
    np.testing.assert_allclose(shell, brute_force_profile(result, steps))
    families = {
        "100": np.eye(3),
        "110": [[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]],
        "111": [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]],
    }
    for directions in families.values():
        _, along = result.directional(directions, width=width)
        np.testing.assert_allclose(
            along, brute_force_profile(result, steps, directions), equal_nan=True
        )
    _, one = result.directional([0, 0, 2], within=30.0, width=width)
    np.testing.assert_allclose(
        one, brute_force_profile(result, steps, [[0, 0, 1]], 30.0), equal_nan=True
    )


def test_points_and_sections():
    result = synthetic(cells=(8, 4, 8), reach=(4, 2, 3))
    assert result.at(1.25, 0.5, -0.125) == pytest.approx(
        np.sqrt(1 / 16 + 1 / 4 + 1 / 64)
    )
    plane = result.section("k", 0.25)
    np.testing.assert_array_equal(plane, result.intensity[:, 3, :])
    np.testing.assert_array_equal(result.section("h", 1.0), result.intensity[4])
    np.testing.assert_array_equal(result.section("l", 0.375), result.intensity[:, :, 6])
    for point in [(1.25, 0.5, 0.5), (1.3, 0, 0), (0.0, 0, 0)]:
        with pytest.raises(InvalidParameter, match="not on the grid"):
            result.at(*point)
    with pytest.raises(InvalidParameter, match="axis"):
        result.section("x", 0.0)
    with pytest.raises(InvalidParameter, match="not on the grid"):
        result.section("h", 1.1)
    for bad in [0, -0.1, np.inf, True, 0.6]:
        with pytest.raises(InvalidParameter, match="width"):
            result.radial(bad)
    for directions in [[1, 0], [[0, 0, 0]], [[np.nan, 1, 0]], np.zeros((0, 3))]:
        with pytest.raises(InvalidParameter, match="directions"):
            result.directional(directions)
    for within in [0, 91, np.nan]:
        with pytest.raises(InvalidParameter, match="within"):
            result.directional([1, 0, 0], within=within)
    with pytest.raises(ValueError):
        result.intensity[0, 0, 0] = 1.0


@pytest.mark.parametrize("shake", [0.0, 0.1])
def test_progress_and_cancel(shake):
    system = alloy(seed=7, shake=shake, repeat=(4, 4, 4))
    analysis = DiffuseScattering(A, weights=SPIN, center=(1, 0, 0), symmetrize="cubic")
    calls = []
    analysis.compute(system, progress=lambda done, total: calls.append((done, total)))
    done = [d for d, _ in calls]
    assert done == sorted(done)
    assert calls[-1][0] == calls[-1][1] == (1000 if shake == 0 else 3000)
    token = mdapy.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        analysis.compute(system, cancel=token)
    with pytest.raises(InvalidParameter, match="CancelToken"):
        analysis.compute(system, cancel="stop")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"a": 0}, "a must be"),
        ({"a": np.inf}, "a must be"),
        ({"a": True}, "a must be"),
        ({"radiation": "light"}, "radiation"),
        ({"weights": {"Mo": np.nan}}, "weight of 'Mo'"),
        ({"weights": {"Mo": "one"}}, "weight of 'Mo'"),
        ({"center": (1, 0)}, "center"),
        ({"center": (np.nan, 0, 0)}, "center"),
        ({"half_width": 0}, "half_width"),
        ({"half_width": np.inf}, "half_width"),
        ({"symmetrize": "hexagonal"}, "symmetrize"),
        ({"tolerance": 1e-15}, "tolerance"),
        ({"tolerance": 0.5}, "tolerance"),
    ],
)
def test_invalid_parameters(kwargs, match):
    given = {"a": A, "radiation": "neutron"} | kwargs
    with pytest.raises(InvalidParameter, match=match):
        DiffuseScattering(given.pop("a"), given.pop("radiation"), **given)


def test_systems_it_cannot_compute():
    analysis = DiffuseScattering(A, "neutron")
    system = alloy()
    with pytest.raises(InvalidParameter, match="no atoms"):
        analysis.compute(system.filter(np.zeros(len(system), dtype=bool)))
    with pytest.raises(MissingProperty, match="element"):
        analysis.compute(system.drop("element"))
    tilted = mdapy.Box([[4 * A, 0, 0], [A, 5 * A, 0], [0, 0, 6 * A]])
    with pytest.raises(InvalidParameter, match="edges"):
        analysis.compute(system.with_box(tilted))
    open_box = mdapy.Box(system.box.matrix, pbc=(True, False, True))
    with pytest.raises(InvalidParameter, match="periodic"):
        analysis.compute(system.with_box(open_box))
    with pytest.raises(InvalidParameter, match="no cubic cell"):
        DiffuseScattering(40.0, "neutron").compute(system)
    with pytest.raises(InvalidParameter, match="not on the grid"):
        DiffuseScattering(A, "neutron", center=(0, 0.1, 0)).compute(system)
    with pytest.raises(InvalidParameter, match="same number of cells"):
        DiffuseScattering(A, "neutron", symmetrize="cubic").compute(system)
    with pytest.raises(InvalidParameter, match="no weight for Nb"):
        DiffuseScattering(A, weights={"Mo": 1, "Ta": 1, "W": 1}).compute(system)
    assert repr(analysis) == "DiffuseScattering(3.2, 'neutron')"


@pytest.mark.parametrize("shake", [0.0, 1e-3])
def test_the_mean_over_a_period_is_one_laue_unit(shake):
    """Parseval: over a period of the grid of half cells, the mean of the
    intensity in Laue units is 1 for any order of the atoms on the sites."""
    system = build_crystal("cscl", A, elements=("Mo", "Ta"), repeat=(4, 4, 4))
    rng = np.random.default_rng(8)
    element = np.array(system.table["element"].to_list())
    element[rng.random(len(element)) < 0.3] = "W"
    system = system.with_columns(element=element.tolist())
    if shake:
        moved = system["positions"] + rng.normal(scale=shake, size=(len(system), 3))
        system = system.with_columns(positions=moved)
    analysis = DiffuseScattering(
        A,
        weights={"Mo": 1.0, "Ta": -1.0, "W": 0.5},
        center=(1, 1, 1),
        half_width=1.0,
        laue=True,
    )
    result = analysis.compute(system)
    period = result.intensity[:-1, :-1, :-1]  # h, k and l from 0 to 2 by 1/4
    if shake == 0:
        assert period.mean() == pytest.approx(1.0, rel=1e-12)
    else:
        assert period.mean() == pytest.approx(1.0, rel=1e-3)
