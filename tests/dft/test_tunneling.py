# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The images of the scanning tunneling microscope without a GPU, on states
made up here: a plane wave behind a constant barrier decays as exp(-kappa z)
exactly, behind one that changes with the height as the fine integration of
its equation; the three waves of graphene at K have a corrugation of 3/4; the
waves added up one by one at the points; the image of irreducible k-points
made symmetric is that of the whole mesh, its magnetization an axial vector;
and what the tip of a constant current follows in an exponential."""

import itertools
import math

import numpy as np
import pytest

from mdapy.calculators._dft import symmetry as symmetries
from mdapy.errors import InvalidParameter
from mdapy.properties import _tunneling as tunneling
from mdapy.properties.electronic import TunnelingScan

BOHR = 0.529177210903
HARTREE = 27.211386245988


def scan_of(density, vectors=((3.0, 0.0, 0.0), (1.5, 2.6, 0.0)), bias=-1.0):
    density = np.asarray(density, dtype=float)
    heights = 1.5 + 0.1 * np.arange(density.shape[1])
    return TunnelingScan(
        density=density, heights=heights, vectors=np.array(vectors), bias=bias,
        side="upper", sigma=0.1, mesh=np.array([4, 4, 1], dtype=np.int32),
        work_function=4.0,
    )  # fmt: skip


def test_the_decay_behind_a_constant_barrier():
    square, energies = np.array([0.0, 0.3, 4.0]), np.array([-0.2, -0.05, 0.1])
    kept = np.array([0, 2, 5, 40])
    found = tunneling._decay(square, energies, np.full(40, 0.25), 0.1, kept)
    kappa = np.sqrt(square[None] + 2 * (0.25 - energies[:, None]))
    np.testing.assert_allclose(found, kappa * (0.1 * kept)[:, None, None], atol=1e-12)


def test_the_decay_behind_a_barrier_that_changes():
    """a = exp(-z) (1 + c exp(-b z)) solves a'' = K a for the K it gives."""
    b, c = 0.7, 0.4
    z = np.linspace(0.0, 12.0, 241)
    middle = 0.5 * (z[1:] + z[:-1])
    fall = c * np.exp(-b * middle)
    barrier = (1 + (1 + b) ** 2 * fall) / (1 + fall)  # q^2 + 2 (U - E)
    found = tunneling._decay(
        np.zeros(1), np.zeros(1), barrier / 2, z[1], np.arange(len(z))
    )[:, 0, 0]
    expected = z - np.log((1 + c * np.exp(-b * z)) / (1 + c))
    np.testing.assert_allclose(found, expected, atol=2e-4)
    # where a state is above the potential near the surface it turns, and decays
    # beyond: of a well of depth 1/2 k^2 before a step, its logarithmic slope
    well = np.r_[np.full(10, -0.5), np.full(200, 0.5)]
    found = tunneling._decay(np.zeros(1), np.zeros(1), well, 0.05, np.array([0, 10]))
    expected = -math.log(1 / (math.cos(0.5) + math.sin(0.5)))
    assert found[1, 0, 0] == pytest.approx(expected, abs=1e-12)


def planes_of(cell, axis, level, count=60):
    return np.full((1, count), level)


def made(cell, axis, side, seed=0, spinor=False, top=0.3):
    """A surface, and random waves of a k-point on it."""
    rng = np.random.default_rng(seed)
    fractions = np.full((2, 3), 0.2)
    fractions[1, axis] = top
    surface = tunneling._side(cell, fractions, axis, side, 0.1)
    miller = np.array(list(itertools.product(range(-2, 3), repeat=3)), dtype=np.int32)
    miller = miller[rng.permutation(len(miller))]
    k = np.array([0.25, 0.4, 0.1])
    shape = (3, 2, len(miller)) if spinor else (3, len(miller))
    bands = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return surface, fractions, miller, k, bands


@pytest.mark.parametrize("axis, side", [(2, "upper"), (2, "lower"), (0, "upper")])
def test_the_waves_at_the_points(axis, side):
    """Up to the plane the density is that of the plane waves at the points,
    added up one by one in an oblique cell; above it each wave along the surface
    decays with its own constant."""
    cell = np.array([[6.0, 0.5, 0.0], [-2.0, 7.0, 0.4], [1.0, 0.3, 30.0]])
    if axis == 0:
        cell = cell[[2, 0, 1]]
    surface, fractions, miller, k, bands = made(cell, axis, side)
    heights = tunneling._heights(0.0)
    along = list(surface.along)
    shape = tunneling._points(cell[along] * BOHR, np.array([2, 2]))
    e, f = np.array([-0.2, -0.1, -0.15]), np.array([0.3, 0.2, 0.5])
    out, means = np.zeros((1, len(heights), *shape)), np.zeros(2)
    fields, turn = tunneling._fields(surface, planes_of(cell, axis, 0.1), 15.0)
    assert turn is None and len(fields) == 1
    vacuum = tunneling._Vacuum(surface, heights, shape, means)
    vacuum.add(bands, miller, k, e, f, fields[0], None, out)
    atom = 1 if side == "upper" else 0
    assert surface.top == pytest.approx(fractions[atom] @ cell @ surface.normal)
    waves = (miller + k) @ (2 * math.pi * np.linalg.inv(cell).T)
    volume = abs(np.linalg.det(cell))
    for i, j, z in ((0, 0, 0), (3, 5, 4), (7, 1, 10)):
        spot = i / shape[0] * cell[along[0]] + j / shape[1] * cell[along[1]]
        far = surface.top + surface.outward * heights[z] / BOHR
        # the points are columns along the normal from the plane of the origin
        r = spot + far * surface.normal
        values = bands @ np.exp(1j * waves @ r)
        expected = f @ np.abs(values) ** 2 / volume
        assert out[0, z, i, j] == pytest.approx(expected, rel=1e-10)
    # above: the components along the surface, each with its decay
    plane = surface.top + surface.outward * 2.5 / BOHR
    across = waves @ surface.normal
    lateral = waves - across[:, None] * surface.normal
    grown = 5.0 / BOHR - 2.5 / BOHR
    i, j, z = 4, 2, int(np.argmin(np.abs(heights - 5.0)))
    spot = i / shape[0] * cell[along[0]] + j / shape[1] * cell[along[1]]
    expected = 0.0
    for b in range(3):
        kappa = np.sqrt((lateral**2).sum(axis=1) + 2 * (0.1 - e[b]))
        value = bands[b] @ np.exp(
            1j * (across * plane + lateral @ spot) - kappa * grown
        )
        expected += f[b] * abs(value) ** 2 / volume
    assert out[0, z, i, j] == pytest.approx(expected, rel=1e-9)
    # the means that are compared
    third = int(np.argmin(np.abs(heights - 3.0)))
    assert means[1] == pytest.approx(out[0, third].mean(), rel=1e-9)


def test_blocks_and_threads_change_nothing(monkeypatch):
    cell = np.diag([6.0, 7.0, 30.0])
    found = []
    for memory in (1.0, 1e9):
        monkeypatch.setattr(tunneling, "_MEMORY", memory)
        surface, _, miller, k, bands = made(cell, 2, "upper", spinor=True)
        heights = tunneling._heights(1.75)
        assert heights[0] == pytest.approx(1.8)
        out = np.zeros((4, len(heights), 20, 24))
        planes = np.array([[0.1], [0.01], [0.02], [-0.02]]) * np.ones((1, 60))
        fields, turn = tunneling._fields(surface, planes, 15.0)
        vacuum = tunneling._Vacuum(surface, heights, (20, 24), np.zeros(2))
        vacuum.add(bands, miller, k, np.full(3, -0.1), np.ones(3), fields[0], turn, out)
        found.append(out)
    np.testing.assert_allclose(found[0], found[1], rtol=1e-12, atol=1e-16)


def test_spinors_along_a_field():
    """Spinors along and against a field decay as the two spins of collinear
    ones, whatever its direction, and the magnetization turns with it."""
    cell = np.diag([6.0, 7.0, 30.0])
    surface, _, miller, k, bands = made(cell, 2, "upper")
    heights = tunneling._heights(0.0)
    shape, e, f = (20, 24), np.array([-0.2, -0.1, -0.15]), np.ones(3)
    level, size = 0.1, 0.06
    planes = np.array([level + size, level - size])[:, None] * np.ones((1, 60))
    fields, _ = tunneling._fields(surface, planes, 1e9)
    spins = np.zeros((2, len(heights), *shape))
    for s in range(2):
        vacuum = tunneling._Vacuum(surface, heights, shape, np.zeros(2))
        vacuum.add(bands, miller, k, e, f, fields[s], None, spins[s : s + 1])
    for unit in ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.48, 0.6, -0.64]):
        unit = np.array(unit)
        sigma = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
        vectors = np.linalg.eigh(np.tensordot(unit, sigma, 1))[1][:, ::-1]
        field = np.r_[level, size * unit][:, None] * np.ones((1, 60))
        both, turn = tunneling._fields(surface, field, 1e9)
        out = np.zeros((4, len(heights), *shape))
        for s in range(2):
            vacuum = tunneling._Vacuum(surface, heights, shape, np.zeros(2))
            spinors = vectors[:, s][None, :, None] * bands[:, None]
            vacuum.add(spinors, miller, k, e, f, both[0], turn, out)
        np.testing.assert_allclose(out[0], spins.sum(axis=0), rtol=1e-9)
        m = spins[0] - spins[1]
        expected = unit[:, None, None, None] * m
        np.testing.assert_allclose(out[1:], expected, atol=1e-9 * np.abs(m).max())


def test_graphene_at_K():
    """The two states of the Dirac point, each of three waves of equal length,
    have three quarters of corrugation: 9 on the atoms, 0 in the hollow and 6 in
    the mean."""
    a = 2.467 / BOHR
    cell = np.array([[a, 0, 0], [a / 2, a * math.sqrt(3) / 2, 0], [0, 0, 30.0]])
    atoms = np.array([[0, 0, 0], [1 / 3, 1 / 3, 0]])
    surface = tunneling._side(cell, atoms, 2, "upper", 0.15)
    k = np.array([2 / 3, 1 / 3, 0.0])
    b = 2 * math.pi * np.linalg.inv(cell).T
    miller = np.array([m for m in itertools.product((-1, 0, 1), (-1, 0, 1), (0,))])
    sizes = np.linalg.norm((miller + k) @ b, axis=1)
    miller = miller[np.isclose(sizes, sizes.min())]
    assert len(miller) == 3
    bands = np.exp(-2j * math.pi * atoms @ (miller + k).T)
    heights = tunneling._heights(0.0)
    out = np.zeros((1, len(heights), 24, 24))
    vacuum = tunneling._Vacuum(surface, heights, (24, 24), np.zeros(2))
    fields, _ = tunneling._fields(surface, planes_of(cell, 2, 0.15), 15.0)
    vacuum.add(bands, miller, k, np.zeros(2), np.ones(2), fields[0], None, out)
    mean = out[0].mean(axis=(1, 2))
    np.testing.assert_allclose(
        np.ptp(out[0], axis=(1, 2)) / (2 * mean), 0.75, rtol=1e-9
    )
    np.testing.assert_allclose(out[0, :, 0, 0] / mean, 1.5, rtol=1e-9)
    np.testing.assert_allclose(out[0, :, 8, 8] / mean, 1.5, rtol=1e-9)
    slope = np.log(mean[-2] / mean[-1]) / (0.1 / BOHR)
    assert slope == pytest.approx(2 * math.sqrt(sizes.min() ** 2 + 0.3), rel=1e-9)


@pytest.mark.parametrize("doubled", [0, 1, -1])
@pytest.mark.parametrize("moments", [None, "vectors"])
def test_the_symmetric_image(moments, doubled):
    """A density of random waves on the irreducible k-points, made symmetric, is
    the mean over the operations of the density of the points they come from:
    with a glide, for spinors with the magnetization turned, and of a cell
    doubled, whose translation keeps the moments or turns them over."""
    cell = np.diag([8.0, 8.0, 30.0])
    fractions = np.array(
        [[0.1, 0.15, 0.1], [0.9, 0.85, 0.1], [0.4, 0.65, 0.1], [0.6, 0.35, 0.1]]
    )
    vectors = None
    if moments is not None:
        vectors = np.array(
            [[1.0, 0.5, 0.2], [-1.0, -0.5, 0.2], [1.0, -0.5, -0.2], [-1, 0.5, -0.2]]
        )
    if doubled:
        cell = cell * [[2], [1], [1]]
        fractions = fractions * [0.5, 1, 1]
        fractions = np.vstack([fractions, fractions + [0.5, 0, 0]])
        if vectors is not None:
            vectors = np.vstack([vectors, doubled * vectors])
    kinds = np.zeros(len(fractions), dtype=int)
    group = symmetries.operations(cell, fractions, kinds, vectors)
    group = symmetries.part(group, tunneling._keeping(group, 2, np.array([0, 0, 1.0])))
    assert len(group) >= 4
    lasting = np.abs(group.rotations - np.eye(3)).max(axis=(1, 2)) < 0.5
    assert lasting.sum() == (2 if doubled else 1)
    assert np.abs(group.translations).max() > 0.4
    rng = np.random.default_rng(3)
    components, n = (4 if moments else 1), 24
    index = np.array(list(itertools.product(range(-3, 4), repeat=2)))
    waves = rng.normal(size=(components, 2, len(index), 2)) @ np.array([1, 1j])

    def at(u):  # u (P, 2) fractions: (components, 2, P) real waves
        return (waves @ np.exp(2j * math.pi * index @ u.T)).real

    points = np.stack(
        np.meshgrid(np.arange(n) / n, np.arange(n) / n, indexing="ij"), -1
    )
    points = points.reshape(-1, 2)
    density = at(points).reshape(components, 2, n, n)
    expected = np.zeros_like(density)
    for r, t, c, tau in zip(
        group.rotations, group.translations, group.cartesian, group.reversals
    ):
        back = (points - t[:2]) @ np.linalg.inv(r[:2, :2]).T
        image = at(back)
        if moments:
            image[1:] = tau * np.linalg.det(c) * np.einsum("ij,jzp->izp", c, image[1:])
        expected += image.reshape(density.shape) / len(group)
    tunneling._symmetric(density, group, (0, 1))
    np.testing.assert_allclose(density, expected, atol=1e-10)
    still = density.copy()
    tunneling._symmetric(density, symmetries.identity(len(kinds)), (0, 1))
    np.testing.assert_array_equal(density, still)


def test_images_of_an_exponential():
    """Of a density exp(-2 kappa (z - s(x))) a constant current follows s, and a
    constant height shows exp(2 kappa s)."""
    kappa, heights = 1.1, 1.5 + 0.1 * np.arange(86)
    x = np.arange(20) / 20
    s = 0.2 * np.cos(2 * math.pi * x)[:, None] * np.ones((1, 24))
    density = 3.0 * np.exp(-2 * kappa * (heights[:, None, None] - s))
    scan = scan_of(density[None], bias=0.5)
    flat = scan.constant_height(5.234)
    np.testing.assert_allclose(
        flat.values, 3 * np.exp(-2 * kappa * (5.234 - s)), rtol=1e-12
    )
    assert flat.unit == "e/Å^3" and flat.level == pytest.approx(flat.values.mean())
    assert flat.height == 5.234 and flat.bias == 0.5
    image = scan.constant_current(5.234)
    assert image.level == pytest.approx(flat.level) and image.unit == "Å"
    np.testing.assert_allclose(image.values - image.values.mean(), s, atol=1e-10)
    again = scan.constant_current(density=image.level)
    np.testing.assert_allclose(again.values, image.values, atol=1e-10)
    assert math.isnan(again.height)
    # the ends of the scan
    np.testing.assert_allclose(scan.constant_height(1.5).values, density[0])
    np.testing.assert_allclose(scan.constant_height(10.0).values, density[-1])
    # a hole that the tip would fall into
    holed = density.copy()
    holed[:, 3, 4] = 1e-30
    values = scan_of(holed[None]).constant_current(5.0).values
    assert np.isnan(values).sum() == 1 and np.isnan(values[3, 4])


def test_a_magnetic_tip():
    rng = np.random.default_rng(1)
    fall = np.exp(-np.arange(86) * 0.2)[:, None, None]
    up, down = (rng.uniform(0.5, 1.0, size=(6, 8)) * fall for _ in range(2))
    scan = scan_of([up + down, up - down])
    spin = scan.constant_height(3.0, polarization=1.0).values
    np.testing.assert_allclose(spin, 2 * up[15])
    spin = scan.constant_height(3.0, polarization=-1.0).values
    np.testing.assert_allclose(spin, 2 * down[15])
    partly = scan.constant_height(3.0, polarization=0.4).values
    np.testing.assert_allclose(partly, 1.4 * up[15] + 0.6 * down[15])
    vectors = scan_of([up + down, 0.6 * (up - down), 0 * up, 0.8 * (up - down)])
    spin = vectors.constant_height(3.0, polarization=(0.6, 0.0, 0.8)).values
    np.testing.assert_allclose(spin, 2 * up[15])
    with pytest.raises(InvalidParameter, match="a number"):
        scan.constant_height(3.0, polarization=(0, 0, 1))
    with pytest.raises(InvalidParameter, match="a vector"):
        vectors.constant_current(3.0, polarization=1.0)
    with pytest.raises(InvalidParameter, match="at most 1"):
        scan.constant_height(3.0, polarization=1.5)
    with pytest.raises(InvalidParameter, match="no magnetization"):
        scan_of([up]).constant_height(3.0, polarization=1.0)


def test_what_an_image_refuses():
    density = np.exp(-np.arange(86) * 0.2)[None, :, None, None] * np.ones((1, 1, 4, 4))
    scan = scan_of(density)
    for height in (1.4, 10.1, math.nan):
        with pytest.raises(InvalidParameter, match="height must be"):
            scan.constant_height(height)
    with pytest.raises(InvalidParameter, match="a height or a density"):
        scan.constant_current()
    with pytest.raises(InvalidParameter, match="a height or a density"):
        scan.constant_current(5.0, density=1.0)
    with pytest.raises(InvalidParameter, match="must be positive"):
        scan.constant_current(density=-1.0)
    with pytest.raises(InvalidParameter, match="above 10.0 Å"):
        scan.constant_current(density=1e-12)
    with pytest.raises(InvalidParameter, match="no height"):
        scan.constant_current(density=10.0)


def test_the_noise_is_told():
    tunneling._check(np.array([1.1, 1.0]))
    with pytest.warns(UserWarning, match="1.30 times"):
        tunneling._check(np.array([1.3, 1.0]))


def test_the_plot():
    from mdapy.visualization import plot

    values = np.ones((1, 86, 6, 8)) * np.exp(-np.arange(86) * 0.2)[None, :, None, None]
    image = scan_of(values).constant_height(4.0)
    ax = plot.stm(image, repeat=(2, 1))
    corners = ax.dataLim
    assert corners.width == pytest.approx(2 * 3.0 + 1.5)
    assert corners.height == pytest.approx(2.6)
    assert ax.get_xlabel() == "x (Å)"
