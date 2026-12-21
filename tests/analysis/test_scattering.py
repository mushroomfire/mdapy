# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The total scattering of X-rays and neutrons: the sum over the wave vectors
of the box in NumPy, the number functions when every element weighs the
same, and the transform of an analytic structure factor. Powder and electron
diffraction: the sums over the vectors in NumPy, the reflections of perfect
crystals, invariances."""

import numpy as np
import pytest

from mdapy.analysis import (
    ElectronDiffraction,
    PowderDiffraction,
    RadialDistributionFunction,
    StructureFactor,
    TotalScattering,
    TotalScatteringResult,
)
from mdapy.build import build_crystal, random_alloy
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.elements import (
    electron_form_factors,
    neutron_scattering_lengths,
    xray_form_factors,
)
from mdapy.errors import InvalidParameter, MissingProperty


def alloy(repeat=3, seed=1):
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(repeat,) * 3)
    system = random_alloy(crystal, {"Cu": 0.6, "Ni": 0.4}, seed=seed)
    shake = np.random.default_rng(seed).normal(0, 0.15, (len(system), 3))
    return system.with_columns(positions=system["positions"] + shake)


def brute_force(system, q_max, bins, weight):
    """S(q) of the Faber-Ziman definition from the sum over the wave vectors
    of the box, each atom weighted by weight(element, q at the bin center)."""
    x = system["positions"]
    reciprocal = 2 * np.pi * np.linalg.inv(system.box.matrix).T
    n_max = (q_max / np.linalg.norm(reciprocal, axis=1)).astype(int) + 1
    hkl = np.stack(
        np.meshgrid(*(np.arange(-n, n + 1) for n in n_max), indexing="ij"), -1
    ).reshape(-1, 3)
    vectors = hkl @ reciprocal
    size = np.linalg.norm(vectors, axis=1)
    edges = np.linspace(0, q_max, bins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    keep = (size > 0) & (size <= q_max)
    vectors, size = vectors[keep], size[keep]
    which = np.clip(np.searchsorted(edges, size, side="left") - 1, 0, bins - 1)
    symbols = system["element"]
    elements = sorted(set(symbols.tolist()))
    fractions = {e: np.mean(symbols == e) for e in elements}
    s = np.full(bins, np.nan)
    for k in range(bins):
        here = which == k
        if not here.any():
            continue
        w = {e: weight(e, centers[k]) for e in elements}
        amplitude = sum(
            w[e] * np.exp(1j * vectors[here] @ x[symbols == e].T).sum(axis=1)
            for e in elements
        )
        mean = sum(fractions[e] * w[e] for e in elements)
        square = sum(fractions[e] * w[e] ** 2 for e in elements)
        intensity = np.mean(np.abs(amplitude) ** 2) / len(system)
        s[k] = 1 + (intensity - square) / mean**2
    return s


@pytest.mark.parametrize("radiation", ["neutron", "xray"])
def test_the_sum_over_the_wave_vectors(radiation):
    system = alloy()

    def weight(element, q):
        if radiation == "neutron":
            return neutron_scattering_lengths([element])[0]
        return xray_form_factors([element], q)[0]

    result = TotalScattering(radiation, 5.0, 25, r_max=5.0).compute(system)
    reference = brute_force(system, 5.0, 25, weight)
    np.testing.assert_array_equal(np.isnan(result.s), np.isnan(reference))
    finite = np.isfinite(reference)
    np.testing.assert_allclose(result.s[finite], reference[finite], rtol=0, atol=1e-10)
    assert result.radiation == radiation


def test_equal_weights_give_the_number_functions():
    system = alloy(repeat=4)
    same = TotalScattering(
        "neutron", 8.0, 80, r_max=6.0, r_bins=120, weights={"Ni": 7.718}
    ).compute(system)
    assert same.weights == {"Cu": 7.718, "Ni": 7.718}
    number = StructureFactor(8.0, 80).compute(system)
    np.testing.assert_allclose(same.s, number.s, rtol=0, atol=1e-12, equal_nan=True)
    rdf = RadialDistributionFunction(6.0, 120).compute(system)
    np.testing.assert_allclose(same.g, rdf.g, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        same.pdf, 4 * np.pi * same.density * rdf.r * (rdf.g - 1), rtol=0, atol=1e-12
    )
    assert same.density == pytest.approx(len(system) / system.box.volume)


def test_the_parts_add_up():
    system = alloy(repeat=4)
    for radiation in ("xray", "neutron"):
        result = TotalScattering(radiation, 8.0, 80, method="debye").compute(system)
        assert set(result.partial) == {("Ni", "Ni"), ("Ni", "Cu"), ("Cu", "Cu")}
        np.testing.assert_allclose(
            sum(result.partial.values()), result.s - 1, atol=1e-12
        )
        x = {e: np.mean(system["element"] == e) for e in ("Cu", "Ni")}
        mean = sum(x[e] * np.asarray(result.weights[e]) for e in x)
        np.testing.assert_allclose(result.f, (result.s - 1) * mean**2, atol=1e-9)
    # X-rays weigh by the form factors at each q, and at q = 0 in real space
    xray = TotalScattering("xray", 8.0, 80).compute(system)
    np.testing.assert_allclose(xray.weights["Cu"], xray_form_factors(["Cu"], xray.q)[0])


def test_heavy_water_weights():
    """Deuterium for hydrogen changes the sign of its weight."""
    ice = build_crystal("fcc", 4.0, elements="O", repeat=(3, 3, 3))
    x = ice["positions"]
    hydrogens = np.concatenate([x + [0.96, 0, 0], x + [-0.24, 0.93, 0]])
    from mdapy.transform import combine

    first = ice.with_columns(positions=hydrogens[: len(x)], element=["H"] * len(x))
    second = ice.with_columns(positions=hydrogens[len(x) :], element=["H"] * len(x))
    water = combine(combine(ice, first), second)
    light = TotalScattering("neutron", 6.0, 30, r_max=4.0).compute(water)
    heavy = TotalScattering(
        "neutron", 6.0, 30, r_max=4.0, weights={"H": 6.6681}
    ).compute(water)
    assert light.weights["H"] < 0 < heavy.weights["H"]
    assert not np.allclose(light.g, heavy.g)


def test_the_transform_of_an_analytic_structure_factor():
    """S(q) - 1 = A sin(q r0)/(q r0): one shell at r0, whose transform peaks
    there, the ripples of the cut damped by the function of Lorch."""
    q = np.linspace(0.05, 30.0, 600)
    r0, a = 2.5, 0.8
    shell = TotalScatteringResult(
        q=q, s=1 + a * np.sin(q * r0) / (q * r0), f=q * 0, partial={},
        r=np.linspace(0.5, 5.0, 901), g=q * 0, pdf=q * 0, weights={},
        radiation="neutron", density=0.1,
    )  # fmt: skip
    plain = shell.transform()
    damped = shell.transform(lorch=True)
    r = shell.r
    assert r[np.argmax(plain)] == pytest.approx(r0, abs=0.01)
    assert r[np.argmax(damped)] == pytest.approx(r0, abs=0.01)
    away = np.abs(r - r0) > 0.6
    assert np.abs(damped[away]).max() < 0.3 * np.abs(plain[away]).max()
    # the area of the peak: (2/π) ∫ (a/r0) sin(q r0) sin(q r) dq up to Q is
    # (a/r0) sin(Q(r - r0)) / (π (r - r0)) near r0, whose integral over
    # |r - r0| < h is (a/r0)(2/π) Si(Q h)
    dr = r[1] - r[0]
    near = np.abs(r - r0) < 0.5
    t = np.linspace(1e-9, q[-1] * 0.5, 200001)
    si = np.trapezoid(np.sin(t) / t, t)
    assert plain[near].sum() * dr == pytest.approx(a / r0 * 2 / np.pi * si, rel=0.01)
    part = shell.transform(np.array([r0]), q_range=(1.0, 10.0))
    assert part.shape == (1,) and part[0] < plain[np.argmax(plain)]
    with pytest.raises(InvalidParameter, match="q_range"):
        shell.transform(q_range=(5.0, 2.0))
    with pytest.raises(InvalidParameter, match="q_range"):
        shell.transform(q_range=(0.0, 40.0))


def test_errors():
    system = alloy()
    with pytest.raises(InvalidParameter, match="radiation"):
        TotalScattering("electron", 5.0)
    with pytest.raises(InvalidParameter, match="75.40"):
        TotalScattering("xray", 80.0)
    with pytest.raises(InvalidParameter, match="method"):
        TotalScattering("xray", 5.0, method="fast")
    with pytest.raises(MissingProperty, match="element"):
        bare = System(table=system.table.drop("element"), box=system.box)
        TotalScattering("xray", 5.0).compute(bare)
    with pytest.raises(InvalidParameter, match="mean weight"):
        TotalScattering("neutron", 5.0, weights={"Cu": 0.0, "Ni": 0.0}).compute(system)
    technetium = system.with_columns(element=["Tc"] * len(system))
    with pytest.raises(InvalidParameter, match="Tc"):
        TotalScattering("neutron", 5.0).compute(technetium)
    flat = system.with_box(Box(system.box.matrix, pbc=(True, True, False)))
    with pytest.raises(InvalidParameter):
        TotalScattering("xray", 5.0).compute(flat)


def test_the_reflections_of_copper():
    """In fcc copper every allowed reflection has all atoms in phase: its
    intensity per atom is m N f(q)² Lp(θ), m the multiplicity."""
    a, n, wavelength = 3.615, 4, 1.5406
    copper = build_crystal("fcc", a, elements="Cu", repeat=(n, n, n))
    result = PowderDiffraction(wavelength, (30, 100), 1400).compute(copper)
    for hkl, multiplicity in (((1, 1, 1), 8), ((2, 0, 0), 6), ((2, 2, 0), 12),
                              ((3, 1, 1), 24), ((2, 2, 2), 8)):  # fmt: skip
        q = 2 * np.pi * np.sqrt(sum(h * h for h in hkl)) / a
        theta = np.arcsin(q * wavelength / (4 * np.pi))
        lp = (1 + np.cos(2 * theta) ** 2) / (np.sin(theta) ** 2 * np.cos(theta))
        expected = (
            multiplicity * len(copper) * xray_form_factors(["Cu"], q)[0] ** 2 * lp
        )
        k = np.searchsorted(np.linspace(30, 100, 1401), np.degrees(2 * theta)) - 1
        assert result.intensity[k] == pytest.approx(expected, rel=1e-10)
    # nothing between the reflections of a perfect crystal
    assert np.sort(result.intensity)[-6] < 1e-12 * result.intensity.max()


@pytest.mark.parametrize("radiation", ["xray", "neutron"])
@pytest.mark.parametrize("method", ["direct", "auto"])
def test_every_wave_vector_at_its_angle(radiation, method):
    system = alloy()
    wavelength, low, high, bins = 1.2, 20.0, 110.0, 300
    result = PowderDiffraction(wavelength, (low, high), bins, radiation=radiation,
                               debye_waller=0.4, method=method,
                               tolerance=1e-12).compute(system)  # fmt: skip
    # every vector of the box in NumPy, each sign
    reciprocal = 2 * np.pi * np.linalg.inv(system.box.matrix).T
    q_max = 4 * np.pi * np.sin(np.radians(high) / 2) / wavelength
    n_max = (q_max / np.linalg.norm(reciprocal, axis=1)).astype(int) + 1
    hkl = np.stack(
        np.meshgrid(*(np.arange(-m, m + 1) for m in n_max), indexing="ij"), -1
    ).reshape(-1, 3)
    vectors = hkl @ reciprocal
    size = np.linalg.norm(vectors, axis=1)
    keep = (size > 0) & (size <= q_max)
    vectors, size = vectors[keep], size[keep]
    symbols = system["element"]
    amplitude = 0
    for e in ("Cu", "Ni"):
        if radiation == "xray":
            w = xray_form_factors([e], size)[0]
        else:
            w = neutron_scattering_lengths([e])[0]
        amplitude = amplitude + w * np.exp(
            1j * vectors @ system["positions"][symbols == e].T
        ).sum(axis=1)
    theta = np.arcsin(size * wavelength / (4 * np.pi))
    lp = 1 / (np.sin(theta) ** 2 * np.cos(theta))
    if radiation == "xray":
        lp = lp * (1 + np.cos(2 * theta) ** 2)
    each = (
        np.abs(amplitude) ** 2
        / len(system)
        * lp
        * np.exp(-0.8 * (size / (4 * np.pi)) ** 2)
    )
    edges = np.linspace(low, high, bins + 1)
    which = np.searchsorted(edges, np.degrees(2 * theta), side="right") - 1
    inside = (which >= 0) & (which < bins)
    expected = np.bincount(which[inside], each[inside], bins)
    np.testing.assert_allclose(
        result.intensity, expected, rtol=1e-10, atol=1e-9 * expected.max()
    )
    assert result.radiation == radiation and result.wavelength == wavelength
    np.testing.assert_allclose(result.two_theta, 0.5 * (edges[1:] + edges[:-1]))


def test_broadening_keeps_the_intensity():
    copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
    sharp = PowderDiffraction(two_theta=(20, 120), bins=2000).compute(copper)
    wide = PowderDiffraction(two_theta=(20, 120), bins=2000, broadening=0.5).compute(
        copper
    )
    step = sharp.two_theta[1] - sharp.two_theta[0]
    assert wide.intensity.sum() * step == pytest.approx(
        sharp.intensity.sum() * step, rel=1e-6
    )
    # each peak a Gaussian of the width asked for
    k = np.argmax(wide.intensity)
    half = wide.two_theta[wide.intensity > wide.intensity[k] / 2]
    assert half[-1] - half[0] == pytest.approx(0.5, abs=2 * step)
    assert not np.any(
        PowderDiffraction(lorentz=False, polarization=None).compute(copper).intensity
        < 0
    )


def test_powder_errors():
    system = alloy()
    for bad in (
        {"wavelength": 0.0},
        {"two_theta": (90, 30)},
        {"two_theta": (10, 190)},
        {"bins": 0},
        {"radiation": "electron"},
        {"debye_waller": -1.0},
        {"broadening": 0.0},
        {"wavelength": 0.1, "two_theta": (10, 170)},  # beyond the form factors
        {"polarization": "linear"},
        {"method": "fast"},
        {"tolerance": 0.5},
        {"tolerance": 1e-15},
        {"radiation": "neutron", "anomalous": {"Cu": (1.0, 2.0)}},
        {"anomalous": {"Cu": (1.0,)}},
        {"anomalous": {"Cu": (1.0, np.inf)}},
        {"anomalous": {"Cu": (1.0, 2.0)}, "weights": {"Cu": 29.0}},
    ):
        with pytest.raises(InvalidParameter):
            PowderDiffraction(**bad)
    with pytest.raises(MissingProperty, match="element"):
        PowderDiffraction().compute(
            System(table=system.table.drop("element"), box=system.box)
        )
    flat = system.with_box(Box(system.box.matrix, pbc=(True, True, False)))
    with pytest.raises(InvalidParameter, match="periodic"):
        PowderDiffraction().compute(flat)


def electron_brute_force(system, pattern):
    """The indices and intensities of the vectors of the box on the shell of
    the Ewald sphere, from every vector within k_max, in NumPy."""
    matrix = system.box.matrix
    reciprocal = np.linalg.inv(matrix).T
    reach = np.ceil(pattern.k_max * np.linalg.norm(matrix, axis=1)).astype(int)
    hkl = np.stack(
        np.meshgrid(*(np.arange(-n, n + 1) for n in reach), indexing="ij"), -1
    ).reshape(-1, 3)
    k = hkl @ reciprocal
    radius = 1 / pattern.wavelength
    zone = np.array(pattern.zone_axis) / np.linalg.norm(pattern.zone_axis)
    r2 = np.sum((k - radius * zone) ** 2, axis=1)
    half = pattern.thickness / 2
    on = (np.sum(k * k, axis=1) < pattern.k_max**2) & (r2 > (radius - half) ** 2)
    on &= r2 < (radius + half) ** 2
    hkl, k = hkl[on], k[on]
    symbols = system["element"]
    amplitude = 0
    for e in sorted(set(symbols.tolist())):
        f = electron_form_factors([e], 2 * np.pi * np.linalg.norm(k, axis=1))[0]
        phases = np.exp(2j * np.pi * k @ system["positions"][symbols == e].T)
        amplitude = amplitude + f * phases.sum(axis=1)
    return hkl, np.abs(amplitude) ** 2 / len(system)


def sorted_pattern(hkl, intensity):
    order = np.lexsort(hkl.T[::-1])
    return hkl[order], intensity[order]


@pytest.mark.parametrize("zone", [(0, 0, 1), (1, 1, 0), (0.3, -0.5, 0.8)])
def test_the_electron_pattern_by_brute_force(zone):
    system = alloy(repeat=3)
    matrix = system.box.matrix.copy()
    matrix[1, 0] += 2.0
    matrix[2] += (1.5, -1.0, 0.0)
    fractional = system["positions"] @ np.linalg.inv(system.box.matrix)
    triclinic = System(
        positions=fractional @ matrix, box=matrix, elements=system["element"]
    )
    pattern = ElectronDiffraction(zone, voltage=200, k_max=1.7, thickness=0.02)
    result = pattern.compute(triclinic)
    hkl, intensity = sorted_pattern(result.hkl, result.intensity)
    hkl_b, intensity_b = sorted_pattern(*electron_brute_force(triclinic, pattern))
    assert len(hkl) > 200
    np.testing.assert_array_equal(hkl, hkl_b)
    np.testing.assert_allclose(intensity, intensity_b, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(result.k, result.hkl @ np.linalg.inv(matrix).T)
    np.testing.assert_allclose(result.plane, result.k @ result.axes.T)
    np.testing.assert_allclose(result.axes @ result.axes.T, np.eye(2), atol=1e-15)
    np.testing.assert_allclose(result.axes @ result.zone_axis, 0, atol=1e-15)
    assert result.hkl.dtype == np.int32


def test_the_spots_of_copper():
    """Along [001] of fcc copper only the reflections with h and k even and l
    zero lie on the sphere, each with all atoms in phase: N f(s)² per atom."""
    a, n = 3.615, 4
    copper = build_crystal("fcc", a, elements="Cu", repeat=(n, n, n))
    result = ElectronDiffraction((0, 0, 1), thickness=0.08).compute(copper)
    hkl = result.hkl / n  # of the cubic cell
    allowed = (
        (np.abs(hkl - np.round(hkl)).max(axis=1) < 1e-12)
        & (hkl[:, 2] == 0)
        & (np.round(hkl[:, 0]) % 2 == 0)
        & (np.round(hkl[:, 1]) % 2 == 0)
    )
    # the origin, 200, 220, 400, 420, 440 and 600, as far as 1.7 1/Å
    assert allowed.sum() == 1 + 4 + 4 + 4 + 8 + 4 + 4
    s = np.linalg.norm(result.k[allowed], axis=1) / 2
    expected = len(copper) * electron_form_factors(["Cu"], 4 * np.pi * s)[0] ** 2
    np.testing.assert_allclose(result.intensity[allowed], expected, rtol=1e-12)
    assert result.intensity[~allowed].max() < 1e-20 * result.intensity.max()
    # the sphere bends away from the plane of 600 within a thinner shell
    thin = ElectronDiffraction((0, 0, 1), thickness=0.01).compute(copper)
    assert np.linalg.norm(thin.k[thin.intensity > 1], axis=1).max() < 0.6


def test_the_electron_pattern_turns_and_moves_with_the_system():
    system = alloy(repeat=3)
    rng = np.random.default_rng(3)
    turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    zone = np.array([0.2, 0.5, 1.0])
    moved = System(
        positions=(system["positions"] + (0.3, -1.2, 2.0)) @ turn.T,
        box=system.box.matrix @ turn.T,
        elements=system["element"],
    )
    one = ElectronDiffraction(zone, thickness=0.03).compute(system)
    two = ElectronDiffraction(turn @ zone, thickness=0.03).compute(moved)
    np.testing.assert_array_equal(one.hkl, two.hkl)
    np.testing.assert_allclose(two.intensity, one.intensity, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(two.plane, one.plane, atol=1e-12)
    np.testing.assert_allclose(two.k, one.k @ turn.T, atol=1e-12)


def test_the_shell_and_the_wavelength():
    system = alloy(repeat=3)
    thin = ElectronDiffraction((1, 1, 1), thickness=0.01).compute(system)
    thick = ElectronDiffraction((1, 1, 1), thickness=0.03).compute(system)
    inner = {tuple(v) for v in thin.hkl}
    assert inner < {tuple(v) for v in thick.hkl}
    # the relativistic wavelength, 12.2643 / sqrt(V (1 + 0.97848e-6 V)) Å
    for kv in (100.0, 200.0, 300.0):
        volts = kv * 1e3
        expected = 12.2643 / np.sqrt(volts * (1 + 0.97848e-6 * volts))
        assert ElectronDiffraction(voltage=kv).wavelength == pytest.approx(
            expected, rel=1e-5
        )
    # along the first box vector, the axes take the second
    along = ElectronDiffraction(system.box.matrix[0]).compute(system)
    np.testing.assert_allclose(
        along.axes[0], system.box.matrix[1] / np.linalg.norm(system.box.matrix[1])
    )


def test_electron_errors():
    system = alloy()
    for bad in (
        {"zone_axis": (0, 0, 0)},
        {"zone_axis": (0, 1)},
        {"zone_axis": (0, np.nan, 1)},
        {"voltage": 0.0},
        {"k_max": 0.0},
        {"k_max": 4.5},
        {"thickness": 0.0},
    ):
        with pytest.raises(InvalidParameter):
            ElectronDiffraction(**bad)
    with pytest.raises(MissingProperty, match="element"):
        ElectronDiffraction().compute(
            System(table=system.table.drop("element"), box=system.box)
        )
    flat = system.with_box(Box(system.box.matrix, pbc=(True, True, False)))
    with pytest.raises(InvalidParameter, match="periodic"):
        ElectronDiffraction().compute(flat)


def shaken(system, scale, seed):
    moved = np.random.default_rng(seed).normal(0, scale, (len(system), 3))
    return system.with_columns(positions=system["positions"] + moved)


def triclinic(system):
    """The atoms of a system in a box sheared off x, y and z, at the same
    fractional coordinates."""
    matrix = system.box.matrix.copy()
    matrix[1, 0] += 2.0
    matrix[2] += (1.5, -1.0, 0.0)
    fractional = system["positions"] @ np.linalg.inv(system.box.matrix)
    return System(positions=fractional @ matrix, box=matrix, elements=system["element"])


def alloy_on_sites(repeat=4, seed=2):
    crystal = build_crystal("bcc", 3.2, elements="Mo", repeat=(repeat,) * 3)
    return random_alloy(crystal, {"Mo": 0.3, "Nb": 0.2, "Ta": 0.3, "W": 0.2}, seed=seed)


@pytest.mark.parametrize("box", ["orthogonal", "triclinic"])
@pytest.mark.parametrize("radiation", ["xray", "neutron"])
def test_the_transforms_are_the_direct_sums(box, radiation):
    """On the sites the fast Fourier transform is the direct sum to rounding;
    off them the non-uniform one is within its tolerance of the scattering of
    atoms at random, the level between the Bragg peaks."""
    on = alloy_on_sites()
    if box == "triclinic":
        on = triclinic(on)
    given = {"wavelength": 1.0, "two_theta": (10, 100), "bins": 700,
             "radiation": radiation}  # fmt: skip
    direct = PowderDiffraction(**given, method="direct").compute(on)
    fft = PowderDiffraction(**given).compute(on)
    np.testing.assert_allclose(
        fft.intensity, direct.intensity, rtol=1e-10, atol=1e-12 * direct.intensity.max()
    )
    off = shaken(on, 0.1, 3)
    direct = PowderDiffraction(**given, method="direct").compute(off).intensity
    # the amplitudes within tolerance √N of the sums: twice the tolerance of
    # the level between the peaks, of each peak over √N
    for tolerance in (1e-3, 1e-6, 1e-9):
        nufft = PowderDiffraction(**given, tolerance=tolerance).compute(off).intensity
        bound = within(direct, tolerance, len(off))
        assert (np.abs(nufft - direct) <= bound).all()
    # forced on the sites too, and the sites moved together off the grid
    reference = PowderDiffraction(**given, method="direct").compute(on).intensity
    forced = PowderDiffraction(**given, method="nufft").compute(on).intensity
    assert (np.abs(forced - reference) <= within(reference, 1e-6, len(on))).all()
    moved = on.with_columns(positions=on["positions"] + [0.31, -1.7, 2.9])
    fft = PowderDiffraction(**given).compute(moved)
    np.testing.assert_allclose(
        fft.intensity, reference, rtol=1e-10, atol=1e-12 * reference.max()
    )


def within(direct, tolerance, atoms):
    """The bound of the error of a pattern of the non-uniform transform:
    twice the tolerance of the level between the peaks, the median of the
    bins, and of each bin over √N."""
    level = np.median(direct[direct > 0])
    return 2 * tolerance * (level + direct / np.sqrt(atoms))


def test_wave_vectors_of_complex_weights():
    """With f' and f'' each vector and its opposite scatter differently; the
    bin holds both."""
    system = alloy()
    anomalous = {"Cu": (-2.0, 0.5), "Ni": (-3.0, 3.5)}
    wavelength, low, high, bins = 1.2, 20.0, 110.0, 300
    result = PowderDiffraction(wavelength, (low, high), bins, anomalous=anomalous,
                               method="direct").compute(system)  # fmt: skip
    reciprocal = 2 * np.pi * np.linalg.inv(system.box.matrix).T
    q_max = 4 * np.pi * np.sin(np.radians(high) / 2) / wavelength
    n_max = (q_max / np.linalg.norm(reciprocal, axis=1)).astype(int) + 1
    hkl = np.stack(
        np.meshgrid(*(np.arange(-m, m + 1) for m in n_max), indexing="ij"), -1
    ).reshape(-1, 3)
    vectors = hkl @ reciprocal
    size = np.linalg.norm(vectors, axis=1)
    keep = (size > 0) & (size <= q_max)
    vectors, size = vectors[keep], size[keep]
    symbols = system["element"]
    amplitude = 0
    for e in ("Cu", "Ni"):
        w = xray_form_factors([e], size)[0] + complex(*anomalous[e])
        amplitude = amplitude + w * np.exp(
            1j * vectors @ system["positions"][symbols == e].T
        ).sum(axis=1)
    theta = np.arcsin(size * wavelength / (4 * np.pi))
    lp = (1 + np.cos(2 * theta) ** 2) / (np.sin(theta) ** 2 * np.cos(theta))
    each = np.abs(amplitude) ** 2 / len(system) * lp
    edges = np.linspace(low, high, bins + 1)
    which = np.searchsorted(edges, np.degrees(2 * theta), side="right") - 1
    inside = (which >= 0) & (which < bins)
    expected = np.bincount(which[inside], each[inside], bins)
    np.testing.assert_allclose(
        result.intensity, expected, rtol=1e-10, atol=1e-9 * expected.max()
    )
    # the transforms take them alike
    fast = PowderDiffraction(wavelength, (low, high), bins, anomalous=anomalous,
                             tolerance=1e-12).compute(system)  # fmt: skip
    np.testing.assert_allclose(
        fast.intensity, expected, rtol=1e-9, atol=1e-9 * expected.max()
    )
    # f' alone leaves the weights real
    real = {"Cu": (-2.0, 0.0)}
    one = PowderDiffraction(wavelength, (low, high), bins, anomalous=real,
                            method="direct").compute(system)  # fmt: skip
    two = PowderDiffraction(wavelength, (low, high), bins, method="direct",
                            weights={"Ni": 0.0}).compute(system)  # fmt: skip
    assert not np.allclose(one.intensity, two.intensity)


def test_lorentz_and_polarization_factors():
    """At the reflections of copper the factors are those of their angles."""
    a, wavelength = 3.615, 1.5406
    copper = build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))
    plain = PowderDiffraction(two_theta=(30, 100), bins=1400, lorentz=False,
                              polarization=None).compute(copper)  # fmt: skip
    peaks = plain.intensity > 1e-6 * plain.intensity.max()
    for hkl in ((1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (2, 2, 2)):
        q = 2 * np.pi * np.linalg.norm(hkl) / a
        theta = np.arcsin(q * wavelength / (4 * np.pi))
        k = np.searchsorted(np.linspace(30, 100, 1401), np.degrees(2 * theta)) - 1
        assert peaks[k]
        lorentz = 1 / (np.sin(theta) ** 2 * np.cos(theta))
        polarization = 1 + np.cos(2 * theta) ** 2
        for given, factor in (
            ({}, lorentz * polarization),
            ({"polarization": None}, lorentz),
            ({"lorentz": False}, polarization),
        ):
            result = PowderDiffraction(two_theta=(30, 100), bins=1400, **given)
            ratio = result.compute(copper).intensity[k] / plain.intensity[k]
            assert ratio == pytest.approx(factor, rel=1e-12)
    # neutrons take no polarization
    one = PowderDiffraction(radiation="neutron").compute(copper)
    two = PowderDiffraction(radiation="neutron", polarization=None).compute(copper)
    np.testing.assert_array_equal(one.intensity, two.intensity)


def test_lorentz_polarization_is_deprecated():
    copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(2, 2, 2))
    for value, given in (
        (True, {}),
        (False, {"lorentz": False, "polarization": None}),
    ):
        with pytest.warns(DeprecationWarning, match="lorentz and polarization"):
            old = PowderDiffraction(lorentz_polarization=value)
        assert (old.lorentz, old.polarization) == (
            given.get("lorentz", True),
            given.get("polarization", "unpolarized"),
        )
        new = PowderDiffraction(**given)
        np.testing.assert_array_equal(
            old.compute(copper).intensity, new.compute(copper).intensity
        )
    # with lorentz or polarization of their own it would override them
    for value, given in (
        (True, {"lorentz": False}),
        (True, {"polarization": None}),
        (False, {"lorentz": False, "polarization": None}),
    ):
        with pytest.raises(InvalidParameter, match="without it"):
            PowderDiffraction(lorentz_polarization=value, **given)
    with pytest.warns(DeprecationWarning):
        PowderDiffraction(lorentz_polarization=False, lorentz=True)


def test_the_banded_gaussian_is_the_dense_kernel():
    system = alloy()
    for fwhm in (0.05, 0.5, 30.0):
        result = PowderDiffraction(two_theta=(20, 120), bins=1000, broadening=fwhm)
        sharp = PowderDiffraction(two_theta=(20, 120), bins=1000).compute(system)
        centers, step = sharp.two_theta, sharp.two_theta[1] - sharp.two_theta[0]
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        kernel = np.exp(-0.5 * ((centers[:, None] - centers[None, :]) / sigma) ** 2)
        dense = kernel / (sigma * np.sqrt(2 * np.pi)) @ sharp.intensity * step
        np.testing.assert_allclose(
            result.compute(system).intensity, dense, rtol=1e-12,
            atol=1e-15 * dense.max(),
        )  # fmt: skip


def test_the_grid_of_the_atoms():
    from mdapy.analysis._fourier import _grid_steps

    rng = np.random.default_rng(4)
    # sixths along x, quarters along y, halves along z, with neighbors
    on = rng.integers(0, 12, (60, 3)) / [6, 4, 2] % 1
    on[:2] = [[0, 0, 0], [1 / 6, 1 / 4, 1 / 2]]
    np.testing.assert_array_equal(_grid_steps(on + 1e-13), [6, 4, 2])
    # one plane along an axis: one point
    flat = on.copy()
    flat[:, 2] = 0.0
    np.testing.assert_array_equal(_grid_steps(flat), [6, 4, 1])
    # a grid too fine for a transform, atoms off any grid
    fine = np.repeat(np.arange(50)[:, None] / 512, 3, axis=1)
    assert _grid_steps(fine) is None
    assert _grid_steps(rng.random((50, 3))) is None


def test_powder_progress_and_cancel():
    import mdapy

    system = shaken(alloy_on_sites(), 0.1, 5)
    calls = []
    PowderDiffraction(1.0, (10, 100), 300).compute(
        system, progress=lambda done, total: calls.append((done, total))
    )
    done = [d for d, _ in calls]
    assert done == sorted(done) and calls[-1][0] == calls[-1][1]
    token = mdapy.CancelToken()
    token.cancel()
    for method in ("auto", "direct"):
        with pytest.raises(mdapy.errors.Cancelled):
            PowderDiffraction(1.0, (10, 100), 300, method=method).compute(
                system, cancel=token
            )
    with pytest.raises(mdapy.errors.Cancelled):
        PowderDiffraction(1.0, (10, 100), 300).compute(alloy_on_sites(), cancel=token)


@pytest.mark.parametrize("box", ["orthogonal", "triclinic"])
def test_tiles_of_the_transforms(box, monkeypatch):
    """Tiles of a few modes, of uneven lengths, each mode in one of them."""
    from mdapy.analysis import _fourier

    on = alloy_on_sites(repeat=3)
    if box == "triclinic":
        on = triclinic(on)
    given = {"wavelength": 1.0, "two_theta": (10, 100), "bins": 500}
    reference = {
        "on": PowderDiffraction(**given, method="direct").compute(on).intensity,
        "off": PowderDiffraction(**given, method="direct")
        .compute(shaken(on, 0.1, 6))
        .intensity,
    }
    monkeypatch.setattr(_fourier, "_TILE", 6)
    for name, system in (("on", on), ("off", shaken(on, 0.1, 6))):
        tiled = PowderDiffraction(**given, tolerance=1e-9).compute(system).intensity
        assert (
            np.abs(tiled - reference[name]) <= within(reference[name], 1e-9, len(on))
        ).all()
