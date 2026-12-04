# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The bands of a supercell unfolded onto the path of a primitive cell.
Without a GPU: the plane waves of a state go to the wave vectors of the
primitive cell they belong to, and the weights of a state over the wave
vectors that fold onto its own add up to 1; the spectral function; the plot.
With a GPU: the cubic cell of silicon, a supercell of its primitive cell of
four, unfolds onto the bands of the primitive cell, its spectral function that
of the primitive bands; over the four wave vectors that fold onto one, each
state's weights add up to 1; the errors."""

import numpy as np
import pytest

from mdapy.errors import InvalidParameter
from mdapy.properties._electronic import _unfolded

from dft import gpu


def test_plane_waves_go_to_their_wave_vectors():
    # a supercell twice the primitive cell along a
    inverse = np.linalg.inv(np.diag([2.0, 1.0, 1.0]))
    miller = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [-1, 0, 1]])
    rng = np.random.default_rng(0)
    psi = rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))
    squared = np.abs(psi) ** 2
    at_gamma = _unfolded(psi, miller, np.zeros(3), np.zeros(3), inverse)
    at_half = _unfolded(psi, miller, np.zeros(3), np.array([0.5, 0.0, 0.0]), inverse)
    np.testing.assert_allclose(at_gamma, squared[:, [0, 2, 3]].sum(1) / squared.sum(1))
    np.testing.assert_allclose(at_half, squared[:, [1, 4]].sum(1) / squared.sum(1))
    np.testing.assert_allclose(at_gamma + at_half, 1.0)


def test_the_spectral_function_and_its_plot():
    from mdapy.properties.electronic import UnfoldedBandStructure
    from mdapy.visualization import plot

    k = np.zeros((3, 3))
    energies = np.array([[[-1.0, 0.5], [-0.8, 0.4], [-0.6, 0.3]]])
    weights = np.array([[[1.0, 0.0], [0.5, 0.25], [0.0, 1.0]]])
    result = UnfoldedBandStructure(k, np.array([0.0, 0.5, 1.0]), energies, weights, 3.0,
                                   ((0.0, "Γ"), (1.0, "X")))  # fmt: skip
    grid = np.linspace(-3.0, 3.0, 6001)
    a = result.spectral(grid, sigma=0.05)
    assert a.shape == (1, 3, len(grid))
    np.testing.assert_allclose(
        a.sum(axis=2) * (grid[1] - grid[0]), weights.sum(axis=2), rtol=1e-6
    )
    with pytest.raises(InvalidParameter, match="sigma must be positive"):
        result.spectral(grid, sigma=0.0)
    ax = plot.unfolded_bands(result)
    # the states of a weight above 1 % alone
    assert len(ax.collections[0].get_offsets()) == 4
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Γ", "X"]
    two = UnfoldedBandStructure(k, np.array([0.0, 0.5, 1.0]), np.concatenate([energies] * 2),
                                np.concatenate([weights] * 2), 3.0, ((0.0, "Γ"), (1.0, "X")))  # fmt: skip
    assert plot.unfolded_bands(two).get_legend() is not None


def test_the_cubic_cell_of_silicon_unfolds_onto_its_primitive_cell():
    gpu.device()
    from mdapy.build import build_crystal
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import UnfoldedBandStructure, electronic_structure
    from mdapy.properties.phonons import primitive_cell

    from dft import espresso

    espresso.pseudo("Si_std.upf")
    cubic = build_crystal("diamond", 5.431, elements="Si")
    primitive = primitive_cell(cubic)
    options = dict(smearing="fixed", tolerance=1e-10, symmetry=False)
    supercell = electronic_structure(cubic, DFT(300.0, kpoints=(3, 3, 3), **options))
    small = electronic_structure(primitive, DFT(300.0, kpoints=(5, 5, 5), **options))
    unfolded = supercell.unfold(primitive, "fcc", points=5, bands=20)
    assert isinstance(unfolded, UnfoldedBandStructure)
    assert unfolded.energies.shape == unfolded.weights.shape == (1, len(unfolded.k), 20)
    assert ((unfolded.weights > -1e-12) & (unfolded.weights < 1 + 1e-12)).all()
    bands = small.band_structure("fcc", points=5, bands=8)
    np.testing.assert_allclose(unfolded.k, bands.k)
    # a perfect crystal: each degenerate set of the cubic cell weighs a whole
    # number of states of the primitive cell, and those of weight are its
    # bands (to the k-points of the two fields, which differ)
    worst = 0.0
    for j in range(len(unfolded.k)):
        e, w = unfolded.energies[0, j], unfolded.weights[0, j]
        starts = np.flatnonzero(np.concatenate([[True], np.diff(e) > 1e-5]))
        ends = np.append(starts[1:], len(e))
        states = []
        # not the last set, which the 20 bands may cut
        for first, last in zip(starts[:-1], ends[:-1]):
            total = w[first:last].sum()
            assert total == pytest.approx(round(total), abs=1e-6)
            states += [e[first] + unfolded.fermi] * int(round(total))
        theirs = np.sort(bands.energies[0, j] + bands.fermi)[: len(states)]
        assert len(states) >= 4
        worst = max(worst, float(np.abs(np.array(states) - theirs).max()))
    print(f"\nmax |e - e_primitive| = {worst:.1e} eV")
    assert worst < 0.05
    # the four wave vectors of the primitive cell that fold onto Γ of the cubic
    # cell, the reciprocal vectors of the cubic cell in those of the primitive:
    # each state's weights over them add up to 1
    matrix = np.round(cubic.box.matrix @ np.linalg.inv(primitive.box.matrix))
    grid = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(
        -1, 3
    )
    folded = np.round((grid @ np.linalg.inv(matrix).T) % 1.0, 9) % 1.0
    four = [tuple(q) for q in np.unique(folded, axis=0)]
    assert len(four) == 4
    at = supercell.unfold(primitive, [[("A", four[0]), ("B", four[1])],
                                      [("C", four[2]), ("D", four[3])]], points=2, bands=20)  # fmt: skip
    np.testing.assert_allclose(at.k, four)
    np.testing.assert_allclose(at.energies[0], at.energies[0][[0, 0, 0, 0]], atol=1e-6)
    # but the last degenerate set, which the 20 bands may cut: the bands of
    # each wave vector span another part of it
    e = at.energies[0, 0]
    last = np.flatnonzero(np.concatenate([[True], np.diff(e) > 1e-5]))[-1]
    np.testing.assert_allclose(at.weights[0].sum(axis=0)[:last], 1.0, atol=1e-6)
    # errors
    with pytest.raises(InvalidParameter, match="not a supercell"):
        supercell.unfold(build_crystal("diamond", 5.0, elements="Si"), "fcc")
    with pytest.raises(InvalidParameter, match="bands must be at least 1"):
        supercell.unfold(primitive, "fcc", bands=0)
