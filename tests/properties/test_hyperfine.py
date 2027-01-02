# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Hyperfine tensors from given fields, without a GPU: the plane waves on
Gaussian spin densities, whose density and dipolar field are known; the spheres
of a PAW dataset against integrals over directions; the coupling of hydrogen;
rotations, shifts and the spin reversed; isotopes and refusals. The core in
tests/dft/test_core_spin.py, fields of the DFT in tests/dft/test_hyperfine.py."""

import dataclasses
import math

import numpy as np
import pytest

import mdapy.properties._hyperfine as hyperfine
from mdapy.calculators._dft import angular, paw
from mdapy.calculators._dft.core_spin import contact_weights
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import InvalidParameter
from mdapy.properties import _nuclei

from dft import public, upf_files

BOHR = 0.529177210544
CELL = np.array([[14.0, 0.0, 0.0], [1.0, 13.0, 0.0], [0.0, 1.5, 15.0]])  # bohr
GRID = (72, 72, 80)


def gaussian(center, width, cell=CELL, grid=GRID):
    """A periodic Gaussian of unit integral, exp(-(r - center)^2 / (2 width^2))
    of a fractional center, by its Fourier sum."""
    m = np.meshgrid(*[np.fft.fftfreq(n, 1 / n) for n in grid], indexing="ij")
    m = np.stack(m, -1)
    g = 2 * math.pi * m @ np.linalg.inv(cell).T
    wave = np.exp(
        -0.5 * width**2 * (g**2).sum(-1) - 2j * math.pi * m @ np.asarray(center)
    )
    return np.fft.ifftn(wave).real * np.prod(grid) / abs(np.linalg.det(cell))


def field_of(distance, width):
    """The integral with (3 r_a r_b - delta r^2) / r^5 at a point off a Gaussian
    of unit integral: along the line to it (2 of 3 r r - 1) times this."""
    x = distance / (math.sqrt(2) * width)
    inside = math.erf(x) - 2 / math.sqrt(math.pi) * x * math.exp(-x * x) * (
        1 + 2 * x * x / 3
    )
    return inside / distance**3


def turn(seed=3):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_plane_waves():
    # a Gaussian of 0.7 bohr, 3 bohr away; the images by the same sum without
    # it: the difference of two wide apart widths at the same place has none
    centre = np.array([0.31, 0.52, 0.47])
    offset = np.array([1.2, -2.0, 1.7])
    points = np.array([centre, centre + offset @ np.linalg.inv(CELL)])
    narrow, wide = 0.7, 1.3
    density = gaussian(centre, narrow) - gaussian(centre, wide)
    value, tensor = _nuclei.plane_waves(density, CELL, points)
    r = np.linalg.norm(offset)
    height = [(2 * math.pi * w * w) ** -1.5 for w in (narrow, wide)]
    assert value[0] == pytest.approx(height[0] - height[1], rel=1e-6)
    here = [h * math.exp(-(r**2) / (2 * w * w)) for h, w in zip(height, (narrow, wide))]
    assert value[1] == pytest.approx(here[0] - here[1], abs=1e-6)
    expected = 3 * np.outer(offset, offset) / r**2 - np.eye(3)
    expected *= field_of(r, narrow) - field_of(r, wide)
    np.testing.assert_allclose(tensor[1], expected, atol=2e-5)
    np.testing.assert_allclose(tensor[0], 0, atol=1e-6)
    np.testing.assert_allclose(np.trace(tensor, axis1=1, axis2=2), 0, atol=1e-12)


def test_coupling_of_hydrogen():
    # 8 pi / 3 K g / pi a0^3 of a 1s electron: 1422.8 MHz, the measured 1420.4
    # with the reduced mass and the anomalous terms (Fermi 1930)
    g = 5.585694680
    value = 8 * math.pi / 3 * hyperfine._COUPLING / BOHR**3 * g / math.pi
    assert value == pytest.approx(1422.8, abs=0.3)
    # two electron spins 1 Å apart as proton and electron: 2 mu_0 / 4 pi g mu_B
    # g_n mu_N / h = 158.1 MHz along the line
    assert 2 * hyperfine._COUPLING * g == pytest.approx(158.1, abs=0.2)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """The PAW dataset of upf_files as one of silicon with four projector
    functions of s, s, p, d and an empty core."""
    path = tmp_path_factory.mktemp("upf") / "X.upf"
    pp = read_upf(upf_files.write(path, "PAW"))
    return dataclasses.replace(pp, element="F")  # 9 electrons: no core


def state(
    pp,
    elements=1,
    spin=1.0,
    moment=1.0,
    positions=((0.3, 0.4, 0.5),),
    seed=0,
    turn_=None,
):
    """A field with a Gaussian spin density of the moment and random
    occupations of the projector functions."""
    cell = CELL if turn_ is None else CELL @ turn_.T
    up = gaussian((0.35, 0.45, 0.5), 0.8, cell) * moment
    base = 9.0 * len(positions) / abs(np.linalg.det(CELL))
    size = sum(2 * p.angular + 1 for p in pp.projectors)
    count = size * (size + 1) // 2
    rng = np.random.default_rng(seed)
    becsum = rng.normal(size=(2, len(positions) * count)) * 0.05
    return {
        "spins": 2, "density": np.stack([base + up, base * np.ones(GRID)]), "cell": cell,
        "positions": np.asarray(positions, dtype=float), "kinds": [0] * len(positions),
        "pseudos": [pp], "becsum": becsum, "hubbard": {},
    }  # fmt: skip


def test_spheres_are_integrals_over_directions(dataset):
    pp = dataset
    data = paw.onecenter(pp, False)
    contact = contact_weights(data["r"], data["rab"], 9, True)
    value = hyperfine._contact_spheres(data, contact)
    tensor = _nuclei.dipolar_spheres(data)
    functions = [(p, b.angular, m) for p, b in enumerate(pp.projectors)
                 for m in range(-b.angular, b.angular + 1)]  # fmt: skip
    pairs = [(a, b) for i, a in enumerate(functions) for b in functions[i:]]
    # Gauss in cos(theta), equal steps in phi
    x, w = np.polynomial.legendre.leggauss(12)
    phi = 2 * math.pi * np.arange(24) / 24
    n = np.stack([
        np.outer(np.sqrt(1 - x * x), np.cos(phi)).ravel(),
        np.outer(np.sqrt(1 - x * x), np.sin(phi)).ravel(), np.repeat(x, 24),
    ], 1)  # fmt: skip
    w = np.repeat(w, 24) * 2 * math.pi / 24
    y = angular.real_harmonics(2, n).T
    kernel = 3 * n[:, :, None] * n[:, None, :] - np.eye(3)
    full = angular.real_harmonics(4, n).T
    r, step = data["r"], data["rab"]
    for k, ((p, lp, mp), (q, lq, mq)) in enumerate(pairs):
        product = y[:, angular.index(lp, mp)] * y[:, angular.index(lq, mq)]
        ae = pp.paw.ae_waves[p] * pp.paw.ae_waves[q]
        smooth = pp.paw.ps_waves[p] * pp.paw.ps_waves[q]
        tail = np.zeros((3, 3))
        for big in range(0, 5):
            charge = pp.augmentation.get((min(p, q), max(p, q), big))
            part = smooth + (charge if charge is not None else 0.0)
            block = full[:, big * big : (big + 1) ** 2]
            project = block @ (block.T @ (w * product))  # the harmonics of L
            radial = ((ae - part) * step / r**3)[:-1].sum()
            tail += radial * np.einsum("d,d,dab->ab", w, project, kernel)
        np.testing.assert_allclose(
            tensor[k], tail, atol=3e-4 * max(1, np.abs(tail).max())
        )
        same = lp == lq and mp == mq
        if not same:
            assert abs(value[k]) < 1e-12
    np.testing.assert_allclose(np.trace(tensor, axis1=1, axis2=2), 0, atol=1e-12)


def test_tensors_of_a_field(dataset):
    fixed = state(dataset)
    r = hyperfine._hyperfine(fixed, ["F"], "pbe")
    assert r.isotopes == ("19F",) and r.spin == pytest.approx(0.5)
    np.testing.assert_allclose(
        r.tensor, r.isotropic[:, None, None] * np.eye(3) + r.dipolar
    )
    assert np.trace(r.dipolar[0]) == pytest.approx(0, abs=1e-9)
    np.testing.assert_array_equal(r.core, 0.0)
    for axis, value in zip(r.axes[0], r.principal[0]):
        np.testing.assert_allclose(r.tensor[0] @ axis, value * axis, atol=1e-8)
    away = np.abs(r.principal[0] - r.isotropic[0])
    assert away[0] <= away[1] <= away[2] and np.linalg.det(r.axes[0]) == pytest.approx(
        1
    )
    columns = r.columns()
    np.testing.assert_array_equal(columns["hyperfine_iso"], r.isotropic)
    np.testing.assert_array_equal(columns["hyperfine_z"], r.principal[:, 2])
    # the spin down: the tensor of an electron is the same
    other = dict(fixed, density=fixed["density"][::-1], becsum=fixed["becsum"][::-1])
    np.testing.assert_allclose(
        hyperfine._hyperfine(other, ["F"], "pbe").tensor, r.tensor
    )
    # another g factor scales it
    twice = hyperfine._hyperfine(fixed, ["F"], "pbe", {"F": 2 * r.g_factors[0]})
    np.testing.assert_allclose(twice.tensor, 2 * r.tensor)
    assert twice.isotopes == ("F",)


def test_turned_and_shifted(dataset):
    q = turn()
    fixed = state(dataset)
    fixed["becsum"][:] = 0.0  # turned below only what turns by itself
    r = hyperfine._hyperfine(fixed, ["F"], "pbe")
    turned = hyperfine._hyperfine(
        dict(state(dataset, turn_=q), becsum=fixed["becsum"]), ["F"], "pbe"
    )
    np.testing.assert_allclose(turned.tensor[0], q @ r.tensor[0] @ q.T, atol=1e-6)
    # the grid shifted by whole points with the atom
    shift = np.array([5, -7, 11])
    moved = dict(
        fixed, density=np.roll(fixed["density"], shift, axis=(1, 2, 3)),
        positions=fixed["positions"] + shift / GRID,
    )  # fmt: skip
    np.testing.assert_allclose(
        hyperfine._hyperfine(moved, ["F"], "pbe").tensor, r.tensor, atol=1e-7
    )


def test_occupations_with_hubbard(dataset):
    # the rows of a d orbital first: 5 (18 or so + 5) - 10 of them before the pairs
    size = sum(2 * p.angular + 1 for p in dataset.projectors)
    whole = size + 5
    count, pairs = size * (size + 1) // 2, whole * (whole + 1) // 2
    index = {}
    for i in range(whole):
        for j in range(i, whole):
            index[i, j] = len(index)
    becsum = np.arange(2 * (pairs + count), dtype=float).reshape(2, -1)
    fixed = {"becsum": becsum, "kinds": [0, 1], "pseudos": [dataset, dataset],
             "hubbard": {0: ("3d", 0.1)}}  # fmt: skip
    first, second = _nuclei.occupations(fixed)
    expected = [index[i, j] for i in range(5, whole) for j in range(i, whole)]
    np.testing.assert_array_equal(first, becsum[:, expected])
    np.testing.assert_array_equal(second, becsum[:, pairs:])


def test_core_adds_to_the_contact():
    # the core term is that of CoreSpin and part of the isotropic value: two
    # nitrogen atoms with three and one unpaired electrons in 2p
    pp = read_upf(public.path("N.pbe-n-kjpaw_psl.1.0.0.UPF"))
    ells = [
        (p, b.angular)
        for p, b in enumerate(pp.projectors)
        for _ in range(2 * b.angular + 1)
    ]
    pairs = [(i, j) for i in range(len(ells)) for j in range(i, len(ells))]
    becsum = np.zeros((2, 2, len(pairs)))  # spins, atoms
    for i, (p, ell) in enumerate(ells):
        if pp.paw.occupations[p] > 0:
            up = ((1.0, 1.0), (1.0, 2 / 3))[ell]
            down = ((1.0, 1.0), (0.0, 1 / 3))[ell]
            becsum[0, :, pairs.index((i, i))] = up
            becsum[1, :, pairs.index((i, i))] = down
    fixed = state(pp, positions=((0.3, 0.4, 0.5), (0.8, 0.1, 0.2)))
    fixed["becsum"] = becsum.reshape(2, -1)
    r = hyperfine._hyperfine(fixed, ["N", "N"], "pbe")
    assert r.isotopes == ("14N", "14N")
    assert r.core[0] < 0 and r.core[1] / r.core[0] == pytest.approx(1 / 3, rel=0.05)
    hybrid = hyperfine._hyperfine(fixed, ["N", "N"], "hse")
    np.testing.assert_allclose(hybrid.isotropic - hybrid.core, r.isotropic - r.core)
    assert np.all(hybrid.core < r.core)


def test_isotopes():
    names, g = hyperfine._nuclei(["C", "N", "C"], {"N": "15N"})
    assert names == ("13C", "15N", "13C")
    np.testing.assert_allclose(g, [1.4048, -0.5664, 1.4048], rtol=1e-3)
    assert hyperfine._nuclei(["C"], {"C": 1.5}) == (("C",), np.array([1.5]))
    for element, name, value in (
        ("H", "1H", 5.5857), ("N", "14N", 0.4038), ("O", "17O", -0.7575),
        ("Si", "29Si", -1.1106), ("P", "31P", 2.2632), ("Fe", "57Fe", 0.1809),
    ):  # fmt: skip
        names, g = hyperfine._nuclei([element], None)
        assert names == (name,) and g[0] == pytest.approx(value, rel=5e-3)
    for isotopes, message in (
        ({"X": 1.0}, "no such atoms"),
        ({"C": "14C"}, "must be one of 13C or a g factor"),
        ({"C": math.nan}, "must be finite"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            hyperfine._nuclei(["C"], isotopes)
    with pytest.raises(InvalidParameter, match="no isotope of Ar with a spin is known"):
        hyperfine._nuclei(["Ar"], None)


def test_refusals(dataset, tmp_path):
    fixed = state(dataset)
    with pytest.raises(InvalidParameter, match="collinear spins"):
        hyperfine._hyperfine(dict(fixed, spins=1), ["F"], "pbe")
    with pytest.raises(InvalidParameter, match="need a spin of 1/2"):
        hyperfine._hyperfine(state(dataset, moment=0.2), ["F"], "pbe")
    norm = dataclasses.replace(
        read_upf(upf_files.write(tmp_path / "N.upf", "NC")), element="N"
    )
    with pytest.raises(InvalidParameter, match="pseudopotential of N is none"):
        hyperfine._hyperfine(dict(fixed, pseudos=[norm]), ["N"], "pbe")
    odd = dataclasses.replace(dataset, element="Mg")  # a core of 3 electrons
    with pytest.raises(InvalidParameter, match="Mg: 3 electrons are no core"):
        hyperfine._hyperfine(dict(fixed, pseudos=[odd]), ["Mg"], "pbe")


def test_relativistic_flag(dataset, tmp_path):
    assert dataset.paw.relativistic
    path = upf_files.write(tmp_path / "X.upf", "PAW")
    text = path.read_text().replace('has_so="F"', 'has_so="F" relativistic="no"', 1)
    path.write_text(text)
    assert not read_upf(path).paw.relativistic
