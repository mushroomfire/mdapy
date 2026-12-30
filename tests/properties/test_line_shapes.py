# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Line widths, shifts and shapes of phonons: against the definition summed
over every pair of wave vectors in NumPy, the widths of
``thermal_conductivity`` on the mesh, the integral of the spectral function,
which is one, and what symmetry, the choice of the vectors of degenerate modes
and the temperature must do. phono3py is in test_line_shapes_phono3py.py."""

import dataclasses

import matplotlib
import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.core.threads import CancelToken
from mdapy.elements import atomic_masses
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.properties._line_shapes import _transformed
from mdapy.properties._phonons import _supercell
from mdapy.properties.phonons import (
    ForceConstants,
    Phonons,
    displaced_supercells,
    force_constants,
    line_shapes,
)
from mdapy.properties.transport import thermal_conductivity
from mdapy.simulation import minimize
from mdapy.visualization import plot

from .test_conductivity import copper, slanted  # noqa: F401 (fixtures)
from calculators.eam_files import write_setfl

matplotlib.use("Agg")

# not on any mesh of these tests
AWAY = np.array([0.31, 0.12, -0.23])
HBAR = units.PLANCK_SI / (2 * np.pi)
THZ = 2 * np.pi * 1e12  # rad/s


def self_energy_by_definition(constants, temperature, mesh, q, z, sigma):
    """(3n, M) the self energy in THz of the modes of q at complex frequencies
    z, by the definition in the documentation, over every pair of wave vectors
    of the mesh, with Gaussians of width sigma: the mean of the poles over
    them. Modes of one frequency are not averaged."""
    cell = constants.cell
    n = len(cell)
    masses = atomic_masses(cell.table["element"].cast(str).to_list())
    masses = np.array(masses) * units.ATOMIC_MASS_UNIT_SI
    phonons = constants.phonons()
    big = _supercell(cell, constants.supercell)
    a, j, k = np.nonzero((constants.third != 0).any(axis=(3, 4, 5)))
    values = constants.third[a, j, k] * units.ELEMENTARY_CHARGE * 1e30
    values = values / np.sqrt(masses[a] * masses[j % n] * masses[k % n])[
        :, None, None, None
    ]  # fmt: skip
    to_b = big.box.minimum_image(big["positions"][j] - big["positions"][a])
    to_c = big.box.minimum_image(big["positions"][k] - big["positions"][a])
    reciprocal = 2 * np.pi * np.linalg.inv(cell.box.matrix).T
    own, e = phonons.modes(q)
    # the mean over a Gaussian by the rule of Gauss and Hermite
    nodes, parts = np.polynomial.hermite_e.hermegauss(60)
    shifted = z[:, None] - sigma * nodes
    parts = parts / parts.sum()
    out = np.zeros((3 * n, len(z)), dtype=complex)
    counts = np.array(mesh)
    grid = np.stack(np.meshgrid(*map(np.arange, mesh), indexing="ij"), -1)
    for q1 in grid.reshape(-1, 3) / counts:
        q2 = q - q1
        w1, e1 = phonons.modes(q1)
        w2, e2 = phonons.modes(q2)
        phase = np.exp(1j * (to_b @ (q1 @ reciprocal) + to_c @ (q2 @ reciprocal)))
        phi = np.einsum(
            "tabc,t,lta,mtb,ktc->lmk", values, phase, e.conj()[:, a],
            e1[:, j % n], e2[:, k % n], optimize=True,
        )  # fmt: skip
        for m, k2 in np.ndindex(3 * n, 3 * n):
            if w1[m] < 1e-4 or w2[k2] < 1e-4:
                continue
            x1, x2 = HBAR * THZ * np.array([w1[m], w2[k2]]) / (
                units.BOLTZMANN_SI * temperature
            )  # fmt: skip
            n1, n2 = 1 / np.expm1(x1), 1 / np.expm1(x2)
            total, apart = w1[m] + w2[k2], w2[k2] - w1[m]
            poles = (n1 + n2 + 1) * (1 / (shifted - total) - 1 / (shifted + total))
            poles += (n1 - n2) * (1 / (shifted - apart) - 1 / (shifted + apart))
            strength = np.abs(phi[:, m, k2]) ** 2 / (own * w1[m] * w2[k2] * THZ**3)
            out += strength[:, None] * (poles @ parts)
    # 18 / ħ² of the strength over (3!)² with the mean squares of the modes,
    # from 1/THz to seconds and from rad/s to THz
    scale = 18 / HBAR**2 / 36 * HBAR**3 / 8 / len(grid.reshape(-1, 3)) / THZ**2
    return out * scale


def spectral_of(own, energy, z):
    """The spectral function by its definition."""
    return -2 / np.pi * (z / (z**2 - own**2 - 2 * own * energy)).imag


@pytest.mark.parametrize(
    "crystal, mesh, q",
    [
        ("copper", (4, 4, 4), AWAY),
        ("copper", (4, 4, 4), np.array([0.25, 0.5, 0.0])),
        ("slanted", (3, 2, 2), AWAY),
        ("slanted", (3, 2, 2), np.array([1 / 3, 0.5, 0.0])),
    ],
)
def test_against_the_definition(request, crystal, mesh, q):
    """The self energy above the real axis, where that of the grid is smoothed
    as that of the definition is, Γ and Δ, and the spectral function broadened
    by as much; on the mesh and off it. The transform has no other error than
    that of the straight lines, small with small steps."""
    constants = request.getfixturevalue(crystal)
    # narrow, as the kernel leaves out the Gaussians around -(w' + w''), which
    # reach positive frequencies for soft modes
    sigma, wide = 0.15, 0.4
    ours = line_shapes(constants, [200.0], mesh=mesh, q=q, sigma=sigma, step=0.01)
    own = ours.frequencies[0]
    live = own > 1e-4  # the layers have a mode of imaginary frequency
    assert np.diff(own).min() > 1e-3  # modes one by one
    x = np.linspace(0.0, 1.1 * own.max(), 23)
    z = x + 1j * wide
    expected = self_energy_by_definition(constants, 200.0, mesh, q, z, sigma)[live]
    found = _transformed(ours.grid, -ours.self_energy.imag, z)[0, 0, live]
    size = np.abs(expected).max(axis=1, keepdims=True)
    np.testing.assert_allclose(found.real / size, expected.real / size, atol=1e-4)
    np.testing.assert_allclose(found.imag / size, expected.imag / size, atol=1e-4)
    if crystal == "copper":
        np.testing.assert_allclose(
            ours.spectral(x, broadening=wide)[0, 0],
            spectral_of(own[:, None], expected, z),
            atol=1e-5,
        )


@pytest.mark.parametrize("sigma", [0.2, None])
@pytest.mark.parametrize(
    "crystal, mesh", [("copper", 6), ("copper", (4, 4, 6)), ("slanted", (4, 3, 2))]
)
def test_the_widths_of_the_conductivity(request, crystal, mesh, sigma):
    """At the wave vectors of the mesh, in any cell of the reciprocal lattice,
    Γ is that of the thermal conductivity."""
    constants = request.getfixturevalue(crystal)
    kappa = thermal_conductivity(constants, [50.0, 300.0], mesh=mesh, sigma=sigma)
    moved = kappa.q + np.array([1, -2, 0])
    ours = line_shapes(constants, [50.0, 300.0], mesh=mesh, q=moved, sigma=sigma)
    np.testing.assert_allclose(ours.frequencies, kappa.frequencies, atol=1e-5)
    np.testing.assert_allclose(ours.gamma, kappa.gamma, atol=1e-9 * kappa.gamma.max())


def test_beside_the_mesh_and_on_it(copper):  # noqa: F811
    """The pairs of a wave vector on the mesh, reduced by the exchange of the
    two others too, and those of one beside it, by other steps."""
    q = np.array([1 / 6, 2 / 6, 0.0])
    on, beside = (
        line_shapes(copper, [300.0], mesh=6, q=q + off, sigma=0.3)
        for off in (0.0, 1e-7)
    )
    np.testing.assert_allclose(on.gamma, beside.gamma, atol=1e-6)
    np.testing.assert_allclose(on.self_energy, beside.self_energy, atol=1e-6)


@pytest.mark.parametrize("sigma", [0.2, None])
@pytest.mark.parametrize("crystal", ["copper", "slanted"])
def test_the_integral_of_the_spectral_function(request, crystal, sigma):
    """It is one from zero to infinity, for every mode at every temperature:
    up to a frequency X, less the tail, which goes as the first terms of 1/z
    of the Green's function."""
    constants = request.getfixturevalue(crystal)
    if crystal == "slanted":  # whose soft modes the whole bubble makes unstable
        constants = ForceConstants(
            constants.cell,
            constants.supercell,
            constants.second,
            0.03 * constants.third,
        )
    ours = line_shapes(
        constants,
        [0.0, 300.0, 1000.0],
        mesh=3,
        q=[AWAY, [0, 1 / 3, 1 / 3]],
        sigma=sigma,
    )
    live = ours.frequencies > 1e-4
    wide, top = 0.1, 60.0
    x = np.linspace(0.0, top, 2401)
    values = ours.spectral(x, broadening=wide)
    assert values.min() >= 0
    found = np.trapezoid(values, x, axis=-1)
    tail = 2 / np.pi * np.arctan2(wide, top)
    tail = tail - ours.frequencies**2 / np.pi * (1 / (top + 1j * wide) ** 2).imag
    np.testing.assert_allclose((found + tail)[:, live], 1.0, atol=1e-6)
    assert (values[:, ~live] == 0).all()


def test_the_integral_without_broadening(copper):  # noqa: F811
    """Where every mode is wide enough to be seen on a fine grid."""
    ours = line_shapes(copper, [900.0], mesh=5, q=[AWAY, [0.2, 0.4, 0.0]])
    assert ours.gamma.min() > 0.02
    x = np.arange(0.0, 20.0, 0.001)
    found = np.trapezoid(ours.spectral(x), x, axis=-1)
    np.testing.assert_allclose(found, 1.0, atol=1e-5)
    # and the maximum of each is near the shifted frequency, half as high
    # at half of the width away
    peak = x[np.argmax(ours.spectral(x), axis=-1)]
    np.testing.assert_allclose(peak, ours.frequencies + ours.shift_bubble, atol=0.05)


def test_the_step_keeps_the_integral_of_the_width(slanted):  # noqa: F811
    """With tetrahedra the grid holds the integral of Γ and of ω Γ whatever its
    step, so that narrow peaks are not missed; the shift hardly changes."""
    fine, coarse = (
        line_shapes(slanted, [300.0], mesh=(3, 3, 2), q=AWAY, step=step)
        for step in (0.02, 0.17)
    )
    assert len(fine.grid) > 8 * len(coarse.grid)
    for power in (0, 1):
        one, two = (
            -(r.self_energy.imag * r.grid**power).sum(axis=-1) * r.grid[1]
            for r in (fine, coarse)
        )
        # the triangle at zero frequency holds a part of what is near it
        np.testing.assert_allclose(two, one, rtol=1e-9 if power else 1e-3)
    np.testing.assert_allclose(coarse.shift_bubble, fine.shift_bubble, rtol=0.2)
    np.testing.assert_array_equal(coarse.gamma, fine.gamma)
    # the last frequency is above all at which modes scatter
    for end in (0, -1):
        np.testing.assert_allclose(coarse.self_energy.imag[..., end], 0, atol=1e-9)


def to_cell(constants, k):
    """Wave vectors along x, y and z in 1/Å, without 2π, in units of the
    reciprocal lattice vectors of the cell."""
    return np.array(k) @ constants.cell.box.matrix.T


@pytest.mark.parametrize("sigma", [0.2, None])
def test_wave_vectors_of_one_star(copper, sigma):  # noqa: F811
    """A rotation of the crystal, time reversal and a vector of the reciprocal
    lattice change nothing."""
    k = np.array([0.31, 0.12, -0.23])  # along x, y and z, 1/Å
    q = to_cell(copper, [k, k[[1, 2, 0]], k[[1, 0, 2]], -k, k * [1, -1, 1], k])
    q[-1] += [1, 0, -2]
    ours = line_shapes(copper, [300.0], mesh=5, q=q, sigma=sigma)
    for values in (ours.gamma, ours.shift_bubble, ours.self_energy):
        np.testing.assert_allclose(
            values, np.broadcast_to(values[:, :1], values.shape), atol=1e-9
        )


def test_the_pairs_that_symmetry_leaves(copper):  # noqa: F811
    """What the pairs reduced by the rotations that keep q give is what all of
    them give: along [100] and [110], in no
    special direction and on the mesh."""
    q = [*to_cell(copper, [[0.07, 0, 0], [0.1, 0.1, 0]]), AWAY, [0.2, 0.4, 0]]
    few, every = (
        line_shapes(copper, [300.0], mesh=5, q=q, sigma=0.2, symmetry=symmetry)
        for symmetry in (None, False)
    )
    np.testing.assert_allclose(few.gamma, every.gamma, atol=1e-10)
    np.testing.assert_allclose(few.self_energy, every.self_energy, atol=1e-10)


@pytest.mark.parametrize("sigma", [0.2, None])
def test_the_vectors_of_degenerate_modes_do_not_matter(
    copper,  # noqa: F811
    monkeypatch,
    sigma,
):
    """The eigensolver may return any mixture of modes of one frequency."""
    # along [100], on the mesh and off it: two transverse modes
    corner = to_cell(copper, [[1.0 / copper.cell.box.matrix.max() / 2, 0, 0]])[0]
    q = [corner * 0.4, corner * 0.23]
    before = line_shapes(copper, [300.0], mesh=5, q=q, sigma=sigma)
    assert (np.diff(before.frequencies)[:, 0] < 1e-6).all()
    modes = Phonons.modes
    rng = np.random.default_rng(3)
    mixed = []

    def turned(self, q, **options):
        frequencies, vectors = modes(self, q, **options)
        rows, vectors = np.atleast_2d(frequencies), vectors.copy()
        view = vectors.reshape(len(rows), len(rows[0]), -1)
        for f, v in zip(rows, view):
            for m in range(len(f) - 1):
                if abs(f[m + 1] - f[m]) < 1e-6:
                    random = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
                    v[m : m + 2] = np.linalg.qr(random)[0] @ v[m : m + 2]
                    mixed.append(m)
        return frequencies, vectors

    monkeypatch.setattr(Phonons, "modes", turned)
    after = line_shapes(copper, [300.0], mesh=5, q=q, sigma=sigma)
    assert len(mixed) > 10
    np.testing.assert_allclose(after.gamma, before.gamma, atol=1e-10)
    np.testing.assert_allclose(after.self_energy, before.self_energy, atol=1e-10)


def test_temperatures(copper):  # noqa: F811
    """The self energy goes as the temperature where it is high, and has a
    limit at zero, where the zero-point motion remains."""
    ours = line_shapes(
        copper, [0.0, 2.0, 3000.0, 6000.0], mesh=5, q=[AWAY, [0.4, 0.4, 0.0]]
    )
    np.testing.assert_allclose(ours.gamma[3], 2 * ours.gamma[2], rtol=1e-3)
    np.testing.assert_allclose(
        ours.shift_bubble[3], 2 * ours.shift_bubble[2], rtol=1e-3
    )
    np.testing.assert_allclose(ours.self_energy[0], ours.self_energy[1], atol=1e-6)
    assert (ours.shift_bubble < 0).all() and (ours.shift_bubble[0] < -1e-3).all()
    # at zero temperature a mode only falls apart into two lower ones
    assert ours.gamma[0, 0, -1] > 0


def test_the_square_of_the_third_order(copper):  # noqa: F811
    doubled = ForceConstants(
        copper.cell, copper.supercell, copper.second, 2 * copper.third
    )
    one, two = (line_shapes(c, 300.0, mesh=4, q=AWAY) for c in (copper, doubled))
    np.testing.assert_allclose(two.self_energy, 4 * one.self_energy, rtol=1e-9)


def test_modes_that_stand_still(copper):  # noqa: F811
    """The acoustic modes at Γ have no line."""
    ours = line_shapes(copper, 300.0, mesh=4, q=[0.0, 0.0, 0.0])
    for values in (ours.gamma, ours.shift_bubble, ours.self_energy, ours.spectral()):
        assert np.isfinite(values).all() and (values == 0).all()


def test_a_shift_too_large(copper):  # noqa: F811
    """A bubble that makes modes unstable at zero frequency."""
    strong = ForceConstants(
        copper.cell, copper.supercell, copper.second, 6 * copper.third
    )
    ours = line_shapes(strong, 900.0, mesh=4, q=AWAY)
    assert (ours.frequencies + 2 * ours.self_energy[0, ..., 0].real < 0).any()
    with pytest.warns(UserWarning, match="makes them unstable"):
        ours.spectral()


def test_a_path(slanted):  # noqa: F811
    """The wave vectors, distances and labels of the band structure; a wave
    vector at the end of two lines computed once."""
    path = [[("X", (0.5, 0, 0)), ("Γ", (0, 0, 0)), ("Y", (0, 0.5, 0))]]
    ours = line_shapes(slanted, [300.0], mesh=(3, 2, 2), path=path, points=4, sigma=0.3)
    bands = slanted.phonons().band_structure(path, points=4)
    np.testing.assert_allclose(ours.frequencies, bands.frequencies, atol=1e-5)
    np.testing.assert_allclose(ours.distances, bands.distances)
    np.testing.assert_allclose(ours.q, bands.q)
    assert ours.labels == bands.labels
    np.testing.assert_array_equal(ours.gamma[:, 3], ours.gamma[:, 4])


@pytest.fixture(scope="module")
def polar(tmp_path_factory):
    """L1_2 Cu3Ni with the charges of a polar crystal, for the test alone."""
    potential = EAM(write_setfl(tmp_path_factory.mktemp("eam") / "CuNi.eam.alloy"))
    cell = minimize(
        build_crystal("l1_2", 3.29, elements=("Cu", "Ni")),
        potential,
        cell="full",
        max_force=1e-10,
        max_stress=1e-8,
        max_steps=10000,
    ).system
    frames = displaced_supercells(
        cell, supercell=2, method="random", displacement=0.01, count=4, seed=3
    )
    frames = [
        f.with_columns(forces=potential.compute(f, ("forces",)).forces) for f in frames
    ]
    constants = force_constants(cell, frames, cutoff_third=2.8)
    names = cell.table["element"].cast(str).to_list()
    charges = np.where(np.array(names) == "Ni", 1.5, -0.5)
    born = charges[:, None, None] * np.eye(3)
    return constants, constants.phonons().with_dielectric(4.0 * np.eye(3), born)


@pytest.mark.parametrize("sigma", [0.3, None])
def test_a_path_of_a_polar_crystal(polar, sigma):
    """At Γ the longitudinal modes of the direction from which the path
    reaches it, with their own vectors, by the pairs that the rotations which
    keep the direction leave: as all pairs."""
    constants, phonons = polar
    path = [[("X", (0.5, 0, 0)), ("Γ", (0, 0, 0)), ("R", (0.5, 0.5, 0.5))]]
    options = {"mesh": 3, "sigma": sigma, "phonons": phonons}
    ours, every = (
        line_shapes(constants, 300.0, path=path, points=3, symmetry=s, **options)
        for s in (None, False)
    )
    bands = phonons.band_structure(path, points=3)
    np.testing.assert_allclose(ours.frequencies, bands.frequencies, atol=1e-5)
    transverse = phonons.frequencies([0, 0, 0])
    assert np.abs(ours.frequencies[2] - transverse).max() > 0.1
    if sigma is not None:  # the tetrahedra of all rotations, or of none
        # the sum of the dipoles is periodic in q to 1e-7 THz
        np.testing.assert_allclose(every.gamma, ours.gamma, atol=1e-6)
        np.testing.assert_allclose(every.self_energy, ours.self_energy, atol=1e-6)


def test_at_the_zone_centre_and_beside_it(polar):
    """Beside Γ of a polar crystal the self energy is that at Γ along the same
    direction, but for the one pair of q' = 0 and q'' = q, whose longitudinal
    modes at Γ itself have no direction: one of N, 8 times less on a mesh
    twice as fine."""
    constants, phonons = polar
    path = [[("Γ", (0, 0, 0)), ("R", (0.5, 0.5, 0.5))]]
    apart = []
    for mesh in (3, 6):
        at, beside = (
            line_shapes(constants, 300.0, mesh=mesh, sigma=0.3, phonons=phonons, **q)
            for q in ({"path": path, "points": 2}, {"q": [1e-4, 1e-4, 1e-4]})
        )
        np.testing.assert_allclose(at.frequencies[0], beside.frequencies[0], atol=0.01)
        apart.append(np.abs(at.gamma[0, 0, 3:] - beside.gamma[0, 0, 3:]).max())
    assert apart[0] / apart[1] == pytest.approx(8, rel=0.03)


def test_the_same_for_any_number_of_threads(slanted):  # noqa: F811
    before = mdapy.get_num_threads()
    try:
        results = []
        for threads in (1, 4):
            mdapy.set_num_threads(threads)
            results.append(line_shapes(slanted, [300.0], mesh=3, q=AWAY))
    finally:
        mdapy.set_num_threads(before)
    np.testing.assert_array_equal(results[0].self_energy, results[1].self_energy)


def test_progress_and_cancel(copper):  # noqa: F811
    seen = []
    q = [AWAY, 2 * AWAY, AWAY]
    ours = line_shapes(
        copper, 300.0, mesh=4, q=q, progress=lambda *done: seen.append(done)
    )
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)]
    np.testing.assert_array_equal(ours.gamma[:, 0], ours.gamma[:, 2])
    token = CancelToken()

    def stop(done, total):
        if done == 1:
            token.cancel()

    with pytest.raises(Cancelled, match="line shapes were cancelled"):
        line_shapes(copper, 300.0, mesh=4, q=q, cancel=token, progress=stop)


def test_the_results_cannot_change(copper):  # noqa: F811
    ours = line_shapes(copper, 300.0, mesh=3, q=AWAY)
    assert repr(ours) == "PhononLineShapes(1 temperatures, 1 wave vectors)"
    assert ours.distances is None and ours.labels == ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        ours.gamma = None
    with pytest.raises(ValueError):
        ours.self_energy[0] = 0


def test_plots(copper):  # noqa: F811
    path = [[("Γ", (0, 0, 0)), ("X", (0, 0.5, 0.5))]]
    ours = line_shapes(copper, [100.0, 500.0], mesh=3, path=path, points=5)
    ax = plot.phonon_spectral_function(ours)
    assert ax.collections[0].get_array().shape == (501, 5)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Γ", "X"]
    y = np.linspace(0, 9, 31)
    ax = plot.phonon_spectral_function(
        ours, temperature=500.0, frequencies=y, broadening=0.2, vmax=2.0
    )
    np.testing.assert_allclose(
        ax.collections[0].get_array(),
        ours.spectral(y, broadening=0.2)[1].sum(axis=1).T,
    )
    with pytest.raises(InvalidParameter, match="temperature must be one of"):
        plot.phonon_spectral_function(ours, temperature=300.0)
    ax = plot.phonon_line_shape(ours, 2, 1)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["100 K", "500 K"]
    ax = plot.phonon_line_shape(ours, 2, 1, frequencies=y, broadening=0.1)
    np.testing.assert_allclose(
        ax.lines[1].get_ydata(), ours.spectral(y, broadening=0.1)[1, 2, 1]
    )
    points = line_shapes(copper, 300.0, mesh=3, q=AWAY)
    with pytest.raises(InvalidParameter, match="along a path"):
        plot.phonon_spectral_function(points)


def test_errors(copper):  # noqa: F811
    second = ForceConstants(copper.cell, copper.supercell, copper.second)
    with pytest.raises(InvalidParameter, match="third order"):
        line_shapes(second, 300.0, mesh=4, q=AWAY)
    for options, match in [
        ({"q": AWAY, "temperatures": -1.0}, "temperatures"),
        ({"q": AWAY, "mesh": 0}, "mesh"),
        ({"q": AWAY, "sigma": 0.0}, "sigma must be positive"),
        ({"q": AWAY, "step": -0.1}, "step must be positive"),
        ({}, "either q or path"),
        ({"q": AWAY, "path": "fcc"}, "either q or path"),
        ({"q": [0.1, 0.2]}, "q must be"),
        ({"q": [0.1, 0.2, np.nan]}, "q must be"),
        ({"path": "fcc", "points": 1}, "points"),
        ({"q": AWAY, "phonons": "other"}, "phonons must be those"),
    ]:
        options = {"temperatures": 300.0, "mesh": 3, **options}
        if options.get("phonons") == "other":
            other = copper.cell.box.matrix * 1.1
            options["phonons"] = ForceConstants(
                mdapy.System(np.zeros((1, 3)), mdapy.Box(other), elements=["Cu"]),
                copper.supercell,
                copper.second,
            ).phonons()
        with pytest.raises(InvalidParameter, match=match):
            line_shapes(copper, options.pop("temperatures"), **options)
    ours = line_shapes(copper, 300.0, mesh=3, q=AWAY)
    with pytest.raises(InvalidParameter, match="list of numbers"):
        ours.spectral([[1.0]])
    with pytest.raises(InvalidParameter, match="broadening"):
        ours.spectral(broadening=-0.1)
