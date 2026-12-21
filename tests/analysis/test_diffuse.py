# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import dataclasses
import itertools
import math

import numpy as np
import pytest

import mdapy
from mdapy import _core
from mdapy.analysis import (
    DiffuseScattering,
    DiffuseScatteringResult,
    PowderDiffraction,
)
from mdapy.analysis._scattering import _broaden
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


# anomalous terms f' and f'' in electrons, of the size near an absorption edge
ANOMALOUS = {"Ta": (-4.0, 9.0), "W": (-3.0, 4.0)}


def complex_xray(element, q):
    f = xray(element, q).astype(complex)
    return f + complex(*ANOMALOUS[element]) if element in ANOMALOUS else f


def direct_sums(system, points, weight, subtract_mean=True, sign=1):
    """The intensity at each point (h, k, l) in reciprocal lattice units by
    the direct sums of mdapy's wave densities, sum_j exp(i q.r_j) for each
    element, I = |sum_j (w_j - <w>) exp(i sign q.r_j)|^2 / N."""
    lengths = np.diag(system.box.matrix)
    cells = np.rint(lengths / A).astype(int)
    shape = points.shape[:-1]
    hkl = np.rint(points.reshape(-1, 3) * cells).astype(np.int32)
    element = np.array(system.table["element"].to_list())
    names = sorted(set(element))
    index = np.searchsorted(names, element).astype(np.int32)
    real, imaginary = _core.analysis.wave_densities_at(
        np.ascontiguousarray(system["positions"]),
        np.ascontiguousarray(system.box.matrix),
        index,
        len(names),
        np.ascontiguousarray(hkl),
    )
    rho = (real + sign * 1j * imaginary).reshape(*shape, len(names))
    length = np.linalg.norm(2 * np.pi * points * cells / lengths, axis=-1)
    w = {e: weight(e, length) for e in names}
    c = {e: np.mean(element == e) for e in names}
    mean = sum(c[e] * w[e] for e in names)
    amplitude = sum(
        (w[e] - mean if subtract_mean else w[e]) * rho[..., t]
        for t, e in enumerate(names)
    )
    return np.abs(amplitude) ** 2 / len(element)


@pytest.mark.parametrize("shake", [0.0, 0.1])
def test_anomalous_terms_by_the_direct_sums(shake):
    system = alloy(seed=11, shake=shake)
    analysis = DiffuseScattering(
        A, "xray", anomalous=ANOMALOUS, center=(1, 0.2, -0.5), half_width=0.4,
        tolerance=1e-10,
    )  # fmt: skip
    result = analysis.compute(system)
    assert result.method == ("fft" if shake == 0 else "nufft")
    points = cube_points(result)
    expected = direct_sums(system, points, complex_xray)
    np.testing.assert_allclose(result.intensity, expected, rtol=1e-8, atol=1e-9)
    # the amplitude is that of exp(i q.r): exp(-i q.r) gives the cube at -q
    opposite = direct_sums(system, points, complex_xray, sign=-1)
    assert np.abs(opposite - expected).max() > 0.1 * expected.max()
    # without the anomalous terms the two signs agree
    plain = DiffuseScattering(
        A, "xray", center=(1, 0.2, -0.5), half_width=0.4, tolerance=1e-10
    ).compute(system)
    np.testing.assert_allclose(
        plain.intensity, direct_sums(system, points, xray, sign=-1), rtol=1e-8,
        atol=1e-9,
    )  # fmt: skip


def test_a_centrosymmetric_crystal_scatters_alike_at_q_and_minus_q():
    """Atoms at r and -r of the same element: the anomalous terms leave
    I(q) = I(-q); at random they do not."""
    system = build_crystal("bcc", A, repeat=(4, 4, 4))
    steps = np.rint(np.asarray(system["positions"]) / (A / 2)).astype(int) % 8
    key = steps @ [64, 8, 1]
    opposite = ((-steps) % 8) @ [64, 8, 1]
    partner = np.searchsorted(key, opposite, sorter=np.argsort(key))
    partner = np.argsort(key)[partner]
    rng = np.random.default_rng(12)
    chosen = rng.choice(["Mo", "Nb", "Ta", "W"], len(system))
    element = np.where(np.arange(len(system)) <= partner, chosen, chosen[partner])
    symmetric = system.with_columns(element=element.tolist())
    analysis = DiffuseScattering(
        A, "xray", anomalous=ANOMALOUS, half_width=1.0, subtract_mean=False
    )
    cube = analysis.compute(symmetric).intensity
    np.testing.assert_allclose(cube, cube[::-1, ::-1, ::-1], rtol=1e-10, atol=1e-9)
    random = analysis.compute(alloy(repeat=(4, 4, 4), seed=12)).intensity
    assert np.abs(random - random[::-1, ::-1, ::-1]).max() > 1.0


@pytest.mark.parametrize("shake", [0.0, 0.1])
def test_cubic_symmetry_of_anomalous_terms_averages_q_and_minus_q(shake):
    system = alloy(repeat=(3, 3, 3), seed=13, shake=shake)
    analysis = DiffuseScattering(
        A, "xray", anomalous=ANOMALOUS, center=(1, 1, 0), half_width=0.7,
        symmetrize="cubic", tolerance=1e-10,
    )  # fmt: skip
    result = analysis.compute(system)
    points = cube_points(result)
    expected = np.zeros(result.intensity.shape)
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            image = np.stack([s[i] * points[..., p[i]] for i in range(3)], axis=-1)
            expected += direct_sums(system, image, complex_xray)
    np.testing.assert_allclose(result.intensity, expected / 48, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("shake", [0.0, 0.1])
def test_laue_units_of_complex_weights(shake):
    """In Laue units the intensity is over sum_a x_a |f_a - <f>|^2, about 1
    for atoms of random kinds at each point."""
    system = alloy(repeat=(6, 6, 6), seed=14, shake=shake)
    given = {"center": (0.5, 0.5, 0.5), "half_width": 0.5, "tolerance": 1e-10}
    plain = DiffuseScattering(A, "xray", anomalous=ANOMALOUS, **given).compute(system)
    laue = DiffuseScattering(
        A, "xray", anomalous=ANOMALOUS, laue=True, **given
    ).compute(system)
    q = 2 * np.pi * np.linalg.norm(cube_points(plain) / plain.a, axis=-1)
    element = np.array(system.table["element"].to_list())
    f = {e: complex_xray(e, q) for e in sorted(set(element))}
    c = {e: np.mean(element == e) for e in f}
    mean = sum(c[e] * f[e] for e in f)
    variance = sum(c[e] * np.abs(f[e] - mean) ** 2 for e in f)
    np.testing.assert_allclose(laue.intensity * variance, plain.intensity, rtol=1e-12)
    if shake == 0:  # without displacements, random kinds scatter 1 on average
        assert laue.intensity.mean() == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("given", [{"radiation": "neutron"}, {"weights": SPIN}])
def test_partial_intensities_add_up_to_the_total(given):
    system = alloy(seed=15, shake=0.1)
    analysis = DiffuseScattering(
        A, half_width=1.0, subtract_mean=False, partials=True, tolerance=1e-10,
        **given,
    )  # fmt: skip
    result = analysis.compute(system)
    assert list(result.amplitudes) == ["Nb", "Mo", "Ta", "W"]
    weight = given.get("weights") or {
        e: neutron_scattering_lengths([e])[0] for e in SPIN
    }
    total = sum(
        weight[s] * weight[t] * result.partial(s, t)
        for s in result.amplitudes
        for t in result.amplitudes
    )
    np.testing.assert_allclose(total, result.intensity, rtol=1e-9, atol=1e-9)
    # the amplitudes over the square root of N, by the direct sums
    points = cube_points(result)
    for e in ("Mo", "W"):
        one = DiffuseScattering(
            A, weights={x: float(x == e) for x in SPIN}, half_width=1.0,
            subtract_mean=False, tolerance=1e-10,
        ).compute(system)  # fmt: skip
        np.testing.assert_allclose(
            result.partial(e, e), one.intensity, rtol=1e-9, atol=1e-9
        )
    single = direct_sums(
        system, points, lambda e, q: np.full(q.shape, e == "Ta"), False
    )
    np.testing.assert_allclose(result.partial("Ta", "Ta"), single, atol=1e-8)


def test_complex_weights_add_up_over_q_and_minus_q():
    """With complex weights sum_st Re(f_s f_t*) Re(A_s A_t*) is the mean of
    I(q) and I(-q): the imaginary parts cancel between them."""
    system = alloy(seed=16, shake=0.1)
    result = DiffuseScattering(
        A, "xray", anomalous=ANOMALOUS, half_width=1.0, subtract_mean=False,
        partials=True, tolerance=1e-10,
    ).compute(system)  # fmt: skip
    q = 2 * np.pi * np.linalg.norm(cube_points(result) / result.a, axis=-1)
    f = {e: complex_xray(e, q) for e in result.amplitudes}
    total = sum(
        np.real(f[s] * np.conj(f[t])) * result.partial(s, t) for s in f for t in f
    )
    friedel = (result.intensity + result.intensity[::-1, ::-1, ::-1]) / 2
    np.testing.assert_allclose(total, friedel, rtol=1e-9, atol=1e-8)
    assert np.abs(total - result.intensity).max() > 1.0


def powder_by_brute_force(result, steps):
    """The shells of whole numbers of steps without the Bragg peaks and the
    families of Bragg peaks, point by point in integers."""
    cells = int(result.cells[0])
    reach = (len(result.h) - 1) // 2
    bins = reach // steps
    sums, counts = np.zeros(bins), np.zeros(bins, int)
    families = {}
    for i, j, k in itertools.product(range(-reach, reach + 1), repeat=3):
        value = result.intensity[i + reach, j + reach, k + reach]
        squared = i * i + j * j + k * k
        if i % cells == 0 and j % cells == 0 and k % cells == 0:
            m = squared // cells**2
            if m > 0:
                total, number = families.get(m, (0.0, 0))
                families[m] = (total + value, number + 1)
            continue
        shell = math.isqrt(squared) // steps
        while (shell + 1) * steps * (shell + 1) * steps <= squared:
            shell += 1
        while shell * steps * shell * steps > squared:
            shell -= 1
        if shell < bins:
            sums[shell] += value
            counts[shell] += 1
    # the families up to the outer edge of the last shell, bins steps
    edge = bins * steps
    families = {m: v for m, v in families.items() if m * cells**2 <= edge**2}
    with np.errstate(invalid="ignore"):
        return sums / counts, counts, families


@pytest.mark.parametrize("steps", [1, 3])
def test_the_powder_average_point_by_point(steps):
    system = alloy(repeat=(4, 4, 4), seed=17, shake=0.05)
    result = DiffuseScattering(
        A, "neutron", half_width=2.6, subtract_mean=False, partials=True
    ).compute(system)
    profile = result.powder(None if steps == 1 else steps / 4)
    mean, counts, families = powder_by_brute_force(result, steps)
    np.testing.assert_allclose(profile.h, (np.arange(len(mean)) + 0.5) * steps / 4)
    np.testing.assert_array_equal(profile.counts, counts)
    np.testing.assert_allclose(profile.diffuse, mean, rtol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(profile.families, sorted(families))
    np.testing.assert_array_equal(
        profile.multiplicity, [families[m][1] for m in sorted(families)]
    )
    np.testing.assert_allclose(
        profile.bragg, [families[m][0] for m in sorted(families)], rtol=1e-12
    )
    # a cube of 10 steps of 1/4: the shells end at |h| = 2.5 for steps of
    # 1/4, the families up to m = 6, and at 2.25 for steps of 3/4, up to 5;
    # not (2 2 0) or (2 2 2), whose peaks lie in the cube too
    largest = 6 if steps == 1 else 5
    np.testing.assert_array_equal(profile.families, np.arange(1, largest + 1))
    np.testing.assert_array_equal(profile.multiplicity, [6, 12, 8, 6, 24, 24][:largest])
    np.testing.assert_array_equal(profile.cells, [4, 4, 4])
    assert profile.radiation == "neutron"
    # each pair reduced alike, and the pairs add up to the total
    b = {e: neutron_scattering_lengths([e])[0] for e in SPIN}
    for part, total in (("partial_diffuse", "diffuse"), ("partial_bragg", "bragg")):
        pairs = getattr(profile, part)
        assert list(pairs)[:4] == [
            ("Nb", "Nb"),
            ("Nb", "Mo"),
            ("Nb", "Ta"),
            ("Nb", "W"),
        ]
        added = sum(
            (1 if s == t else 2) * b[s] * b[t] * value
            for (s, t), value in pairs.items()
        )
        np.testing.assert_allclose(added, getattr(profile, total), rtol=1e-9)
    one = powder_by_brute_force(
        dataclasses.replace(result, intensity=result.partial("Mo", "W")), steps
    )
    np.testing.assert_allclose(
        profile.partial_diffuse["Mo", "W"], one[0], rtol=1e-12, atol=1e-14,
        equal_nan=True,
    )  # fmt: skip


@pytest.mark.parametrize("radiation", ["xray", "neutron"])
def test_the_bragg_peaks_of_a_perfect_crystal(radiation):
    """In bcc molybdenum every family of h + k + l even has all atoms in
    phase, m N w^2 per atom, those of h + k + l odd none, and nothing lies
    between them."""
    system = build_crystal("bcc", A, elements="Mo", repeat=(5, 5, 5))
    result = DiffuseScattering(
        A, radiation, half_width=3.2, subtract_mean=False
    ).compute(system)
    profile = result.powder()
    q = 2 * np.pi * np.sqrt(profile.families) / A
    if radiation == "xray":
        w = xray_form_factors(["Mo"], q)[0]
    else:
        w = neutron_scattering_lengths(["Mo"])[0] * np.ones(len(q))
    even = profile.families % 2 == 0
    np.testing.assert_allclose(
        profile.bragg[even],
        (profile.multiplicity * len(system) * w**2)[even],
        rtol=1e-10,
    )
    assert np.abs(profile.bragg[~even]).max() < 1e-10 * profile.bragg.max()
    assert np.nanmax(np.abs(profile.diffuse)) < 1e-10 * profile.bragg.max()


def test_the_pattern_of_the_powder_average():
    """In the units of PowderDiffraction: the Bragg peaks of a perfect crystal
    to rounding, the total of a crystal with its atoms moved within the
    count of points in the shells."""
    wavelength, angles, bins = 0.9, (15.0, 75.0), 1200
    perfect = build_crystal("bcc", A, elements="Mo", repeat=(5, 5, 5))
    profile = (
        DiffuseScattering(A, "xray", half_width=4.6, subtract_mean=False)
        .compute(perfect)
        .powder()
    )
    pattern = profile.pattern(wavelength, angles, bins)
    powder = PowderDiffraction(wavelength, angles, bins).compute(perfect)
    np.testing.assert_allclose(pattern.bragg, powder.intensity, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(pattern.intensity, pattern.diffuse + pattern.bragg)
    assert np.abs(pattern.diffuse).max() < 1e-10 * pattern.bragg.max()
    np.testing.assert_allclose(pattern.two_theta, powder.two_theta)
    assert (pattern.wavelength, pattern.radiation) == (wavelength, "xray")
    assert powder.diffuse is None and powder.bragg is None
    # a measured lattice constant moves the peaks, not their sums
    moved = profile.pattern(wavelength, angles, bins, lattice_constant=1.01 * A)
    first = np.argmax(pattern.bragg > 0), np.argmax(moved.bragg > 0)
    expected = 2 * np.degrees(np.arcsin(wavelength * np.sqrt(2) / (2 * 1.01 * A)))
    assert abs(moved.two_theta[first[1]] - expected) <= (angles[1] - angles[0]) / bins
    assert first[1] < first[0]
    # atoms moved at random scatter between the peaks: the total holds to
    # the count of points in the shells
    system = alloy(repeat=(8, 8, 8), seed=18, shake=0.1)
    profile = (
        DiffuseScattering(A, "xray", half_width=4.6, subtract_mean=False)
        .compute(system)
        .powder()
    )
    for lorentz, polarization in ((True, "unpolarized"), (False, None)):
        given = {"lorentz": lorentz, "polarization": polarization}
        pattern = profile.pattern(wavelength, angles, bins, **given)
        powder = PowderDiffraction(wavelength, angles, bins, **given).compute(system)
        assert pattern.intensity.sum() == pytest.approx(
            powder.intensity.sum(), rel=2e-3
        )
    # broadened, each family keeps its sum, and the part between the peaks
    # is spread as PowderDiffraction spreads its bins: the same instrument
    sharp = profile.pattern(wavelength, angles, bins)
    wide = profile.pattern(wavelength, angles, bins, broadening=0.3)
    step = (angles[1] - angles[0]) / bins
    np.testing.assert_allclose(
        wide.diffuse, _broaden(sharp.diffuse, step, 0.3), rtol=1e-12
    )
    assert np.abs(wide.diffuse - sharp.diffuse).max() > 1e-6 * sharp.diffuse.max()
    assert wide.bragg.sum() == pytest.approx(sharp.bragg.sum(), rel=1e-6)
    powder = PowderDiffraction(wavelength, angles, bins, broadening=0.3)
    assert wide.intensity.sum() == pytest.approx(
        powder.compute(system).intensity.sum(), rel=2e-3
    )
    near = np.abs(wide.two_theta - wide.two_theta[np.argmax(wide.bragg)]) < 1
    peak = wide.bragg * near
    half = wide.two_theta[peak > peak.max() / 2]
    assert half[-1] - half[0] == pytest.approx(
        0.3, abs=2 * (angles[1] - angles[0]) / bins
    )


def test_lorentz_and_polarization_of_the_pattern():
    system = alloy(repeat=(6, 6, 6), seed=19, shake=0.1)
    profile = (
        DiffuseScattering(A, "xray", half_width=4.0, subtract_mean=False)
        .compute(system)
        .powder()
    )
    wavelength, angles, bins = 1.0, (20.0, 70.0), 500
    plain = profile.pattern(wavelength, angles, bins, lorentz=False, polarization=None)

    def lorentz(theta):
        return 1 / (np.sin(theta) ** 2 * np.cos(theta))

    def polarization(theta):
        return 1 + np.cos(2 * theta) ** 2

    theta = np.radians(plain.two_theta) / 2
    # the peaks at their angles, each in its bin
    sine = np.sqrt(profile.families) * wavelength / (2 * A)
    peak = np.arcsin(sine[sine < 1])
    edges = np.linspace(*angles, bins + 1)
    which = np.searchsorted(edges, np.degrees(2 * peak)) - 1
    inside = (which >= 0) & (which < bins)
    peak, which = peak[inside], which[inside]
    for given, factor in (
        ({}, lambda t: lorentz(t) * polarization(t)),
        ({"polarization": None}, lorentz),
        ({"lorentz": False}, polarization),
    ):
        pattern = profile.pattern(wavelength, angles, bins, **given)
        np.testing.assert_allclose(
            pattern.diffuse, plain.diffuse * factor(theta), rtol=1e-12
        )
        np.testing.assert_allclose(
            pattern.bragg[which], plain.bragg[which] * factor(peak), rtol=1e-12
        )
    # the points of a bin on average: the density of points times 4π h² dh
    h = 2 * A * np.sin(theta) / wavelength
    dh = A / wavelength * np.cos(theta) * np.radians((angles[1] - angles[0]) / bins)
    points = 6**3 * 4 * np.pi * h**2 * dh
    full = profile.counts > 0
    middles = 2 * np.degrees(np.arcsin(profile.h * wavelength / (2 * A)))
    mean = np.interp(plain.two_theta, middles[full], profile.diffuse[full])
    np.testing.assert_allclose(plain.diffuse, mean * points, rtol=1e-12)
    # neutrons take no polarization
    neutron = (
        DiffuseScattering(A, "neutron", half_width=4.0, subtract_mean=False)
        .compute(system)
        .powder()
    )
    np.testing.assert_array_equal(
        neutron.pattern(wavelength, angles, bins).intensity,
        neutron.pattern(wavelength, angles, bins, polarization=None).intensity,
    )


def test_weighted_profiles_of_other_radiations():
    system = alloy(repeat=(6, 6, 6), seed=20, shake=0.1)
    raw = DiffuseScattering(
        A, weights={e: 1.0 for e in SPIN}, half_width=3.0, subtract_mean=False,
        partials=True,
    ).compute(system).powder(1 / 12)  # fmt: skip
    for radiation, given in (
        ("xray", {"anomalous": ANOMALOUS}),
        ("neutron", {}),
        ("xray", {"weights": {"Mo": 5.0}}),
        (None, {"weights": SPIN}),
    ):
        direct = (
            DiffuseScattering(
                A, radiation, half_width=3.0, subtract_mean=False, **given
            )
            .compute(system)
            .powder(1 / 12)
        )
        weighted = raw.weighted(radiation, **given)
        assert weighted.radiation == radiation
        # the families at their |q|, the shells at their middles
        np.testing.assert_allclose(weighted.bragg, direct.bragg, rtol=1e-9)
        # X-rays weigh each point of a shell by its own |q|, the weighted
        # profile at the middle of the shell
        np.testing.assert_allclose(
            weighted.diffuse, direct.diffuse, rtol=1e-2 if radiation == "xray" else 1e-9
        )
        np.testing.assert_array_equal(weighted.counts, direct.counts)
    again = raw.weighted("neutron").weighted("xray")
    np.testing.assert_allclose(again.bragg, raw.weighted("xray").bragg)
    # the partial profiles are the full intensity, whatever the cube was
    order = DiffuseScattering(
        A, weights=SPIN, half_width=3.0, laue=True, partials=True
    ).compute(system).powder(1 / 12)  # fmt: skip
    assert order.subtract_mean and order.laue
    full = order.weighted("neutron")
    assert not (full.subtract_mean or full.laue)
    for part in ("diffuse", "bragg"):
        np.testing.assert_allclose(
            getattr(full, part), getattr(raw.weighted("neutron"), part), rtol=1e-12
        )


def test_powder_errors():
    system = alloy(repeat=(4, 4, 4), seed=21)
    off = DiffuseScattering(A, "neutron", center=(1, 0, 0)).compute(system)
    with pytest.raises(InvalidParameter, match="around the origin"):
        off.powder()
    result = DiffuseScattering(
        A, "neutron", half_width=2.0, subtract_mean=False
    ).compute(system)
    with pytest.raises(InvalidParameter, match="amplitudes"):
        result.partial("Mo", "Mo")
    profile = result.powder()
    assert not (result.subtract_mean or result.laue)
    assert not (profile.subtract_mean or profile.laue)
    with pytest.raises(InvalidParameter, match="partial profiles"):
        profile.weighted("xray")
    with pytest.raises(InvalidParameter, match="width"):
        result.powder(3.0)
    for bad, match in (
        ({"wavelength": 0.0}, "wavelength"),
        ({"two_theta": (50, 20)}, "two_theta"),
        ({"bins": 0}, "bins"),
        ({"lattice_constant": -1.0}, "lattice_constant"),
        ({"polarization": "linear"}, "polarization"),
        ({"broadening": 0.0}, "broadening"),
        ({"two_theta": (10, 120)}, "beyond the shells"),
    ):
        with pytest.raises(InvalidParameter, match=match):
            profile.pattern(**({"wavelength": 1.5406, "two_theta": (10, 60)} | bad))
    with_parts = DiffuseScattering(A, "neutron", half_width=2.0, partials=True).compute(
        system
    )
    with pytest.raises(InvalidParameter, match="no element 'Cu'"):
        with_parts.partial("Mo", "Cu")
    profile = with_parts.powder()
    with pytest.raises(InvalidParameter, match="no weight for Nb"):
        profile.weighted(weights={"W": 1.0})
    with pytest.raises(InvalidParameter, match="X-rays"):
        profile.weighted("neutron", anomalous=ANOMALOUS)
    # without the mean or in Laue units: shells of the order, not a pattern
    for given in ({}, {"laue": True}, {"subtract_mean": False, "laue": True}):
        order = DiffuseScattering(A, "neutron", half_width=2.0, **given).compute(system)
        expected = (given.get("subtract_mean", True), given.get("laue", False))
        assert (order.subtract_mean, order.laue) == expected
        shells = order.powder()
        assert (shells.subtract_mean, shells.laue) == expected
        with pytest.raises(InvalidParameter, match="subtract_mean=False, laue=False"):
            shells.pattern(1.5406, (10, 60))
    assert profile.weighted("xray").pattern(1.5406, (10, 55)).intensity.sum() > 0


@pytest.mark.parametrize("stretch", [1.0005, 1.04])
def test_the_powder_average_of_cells_that_are_not_cubic(stretch):
    """One lattice constant for the shells and the families: cells stretched
    by more than 1e-3 go to PowderDiffraction, which takes any box."""
    system = alloy(repeat=(4, 4, 4), seed=23, shake=0.05)
    factor = np.array([1.0, 1.0, stretch])
    stretched = mdapy.System(
        positions=system["positions"] * factor,
        box=system.box.matrix * factor,
        elements=system["element"],
    )
    result = DiffuseScattering(
        A, "neutron", half_width=2.0, subtract_mean=False
    ).compute(stretched)
    np.testing.assert_array_equal(result.cells, [4, 4, 4])
    if stretch < 1.001:
        assert result.powder().families[0] == 1
    else:
        with pytest.raises(InvalidParameter, match="PowderDiffraction takes any box"):
            result.powder()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"radiation": "neutron", "anomalous": ANOMALOUS}, "X-rays"),
        ({"radiation": None, "weights": SPIN, "anomalous": ANOMALOUS}, "X-rays"),
        ({"anomalous": {"Ta": 3.0}}, "two numbers"),
        ({"anomalous": {"Ta": (1.0, 2.0, 3.0)}}, "two numbers"),
        ({"anomalous": {"Ta": (np.nan, 2.0)}}, "finite"),
        ({"anomalous": {"Ta": (1.0, 2)}, "weights": {"Ta": 3.0}}, "both"),
        ({"partials": True, "symmetrize": "cubic"}, "not both"),
    ],
)
def test_invalid_anomalous_terms_and_partials(kwargs, match):
    given = {"radiation": "xray"} | kwargs
    with pytest.raises(InvalidParameter, match=match):
        DiffuseScattering(A, given.pop("radiation"), **given)


def test_a_large_cube_in_tiles(monkeypatch):
    """The non-uniform transform of a cube larger than a tile, tile by tile,
    each point once, with the progress of every tile."""
    from mdapy.analysis import _fourier

    system = alloy(seed=22, shake=0.1)
    analysis = DiffuseScattering(
        A, "xray", center=(1, 0, 0), half_width=0.9, tolerance=1e-10
    )
    whole = analysis.compute(system)
    monkeypatch.setattr(_fourier, "_TILE", 4)
    calls = []
    tiled = analysis.compute(system, progress=lambda d, t: calls.append((d, t)))
    np.testing.assert_allclose(tiled.intensity, whole.intensity, rtol=1e-8, atol=1e-9)
    # four elements; 9, 9 and 11 modes along the axes, three tiles along each
    assert _fourier._tile_count(np.rint(0.9 * np.array([4, 5, 6]))) == 27
    done = [d for d, _ in calls]
    assert done == sorted(done) and calls[-1][0] == calls[-1][1] == 4 * 27 * 1000
