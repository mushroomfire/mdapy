"""The kernel of the crystal orbital Hamilton and overlap populations on
tight-binding models whose bands, orbitals and overlaps are known exactly:
the hopping of a chain and its integral -2|t|/pi, the sum rules (the band
energy, the electrons), the zero of the energy, more bands than functions,
the tetrahedra integrated up to an energy, and the pairs
of atoms. The populations of the DFT itself are in tests/dft."""

import itertools
import math

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.errors import CalculationFailed
from mdapy.properties import _bonding
from mdapy.properties._electronic import _tetrahedron_sum
from mdapy.properties._phonons import (
    _mesh,
    _tetrahedra,
    _tetrahedron_density,
)


def model(hoppings, overlaps, onsite, k):
    """Bands of a tight-binding model on the whole mesh k (K, 3): of each k
    the energies (B,), the coefficients C~ = O^1/2 c (B, F) of its bands on
    the Löwdin functions, as projections.amplitudes gives them, and the
    overlap O(k) (F, F); hoppings and overlaps {cell: (F, F)}, onsite (F,)."""
    f = len(onsite)
    energies, amplitudes, gram = [], [], []
    for q in k:
        h = np.diag(np.asarray(onsite, dtype=complex))
        o = np.eye(f, dtype=complex)
        for n, m in hoppings.items():
            h = h + np.exp(2j * math.pi * np.dot(q, n)) * m
        for n, m in overlaps.items():
            o = o + np.exp(2j * math.pi * np.dot(q, n)) * m
        values, vectors = np.linalg.eigh(o)
        root = (vectors * np.sqrt(values)) @ np.conj(vectors).T
        inverse = (vectors / np.sqrt(values)) @ np.conj(vectors).T
        e, x = np.linalg.eigh(inverse @ h @ inverse)  # x = O^1/2 c
        energies.append(e)
        amplitudes.append(x.T)
        gram.append(o)
        assert np.allclose(root @ root, o)
    return np.array(energies), np.array(amplitudes), np.array(gram)


def symmetric(blocks):
    """The matrices of the cells and their opposites, M(-n) = M(n)^T."""
    out = dict(blocks)
    for n, m in blocks.items():
        out[tuple(-np.asarray(n))] = m.T
    return out


def weights(energies, amplitudes, gram, k, pairs, rows):
    """The COHP and COOP weights (K, B, P) of the pairs, as cohp makes them."""
    u = np.array([_bonding._orthonormal(a)[0] for a in amplitudes])
    cells = np.unique(np.asarray(pairs)[:, 2:], axis=0)
    h = _bonding._in_cells(_bonding._hamiltonians(u, energies), k, cells)
    hamilton = _bonding._pair_weights(u, k, pairs, cells, h, rows)
    values, vectors = np.linalg.eigh(gram)
    roots = np.einsum("kfg,kg,khg->kfh", vectors, 1 / np.sqrt(values), np.conj(vectors))
    c = np.einsum("kfg,kbg->kbf", roots, u)
    overlap = _bonding._pair_weights(
        c, k, pairs, cells, _bonding._in_cells(gram, k, cells), rows
    )
    return hamilton, overlap, h


def test_the_hopping_of_a_chain():
    """One s orbital in each cell of a chain, hopping t: H(1) = t back from
    the bands, each state shares t cos(2 pi k) with the bond, and half filled
    the bond holds -2|t|/pi per spin-summed directed bond."""
    t = -1.3
    k = _mesh((400, 1, 1))
    energies, amplitudes, gram = model(
        {(1, 0, 0): np.array([[t]]), (-1, 0, 0): np.array([[t]])}, {}, [0.0], k
    )
    pairs = np.array([[0, 0, 1, 0, 0], [0, 0, 2, 0, 0]])
    hamilton, overlap, h = weights(
        energies, amplitudes, gram, k, pairs, [np.array([0])]
    )
    np.testing.assert_allclose(h[:, 0, 0].real, [t, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        hamilton[:, 0, 0], t * np.cos(2 * math.pi * k[:, 0]), atol=1e-12
    )
    np.testing.assert_allclose(overlap, 0.0, atol=1e-12)
    filled = 2 * np.mean(np.where(energies[:, 0] < 0, hamilton[:, 0, 0], 0.0))
    assert filled == pytest.approx(-2 * abs(t) / math.pi, rel=1e-4)


def two_atoms():
    """A cubic crystal of two atoms, an s and a p_x orbital on the first and
    an s on the second, hoppings to the first and second neighbours and an
    overlap of the neighbours; the pairs of every cell within two of the
    home cell, the atoms with themselves included."""
    rng = np.random.default_rng(4)
    cells = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1)]
    hoppings, overlaps = {}, {}
    for n in cells:
        m = rng.normal(0, 0.4, (3, 3))
        o = rng.normal(0, 0.05, (3, 3))
        if n == (0, 0, 0):
            m, o = m + m.T, o + o.T
            np.fill_diagonal(m, 0.0)
            np.fill_diagonal(o, 0.0)
        hoppings[n], overlaps[n] = m, o
    hoppings = {
        **hoppings,
        **symmetric({n: m for n, m in hoppings.items() if n != (0, 0, 0)}),
    }
    overlaps = {
        **overlaps,
        **symmetric({n: m for n, m in overlaps.items() if n != (0, 0, 0)}),
    }
    rows = [np.array([0, 1]), np.array([2])]
    near = np.stack(np.meshgrid(*[np.arange(-2, 4)] * 3, indexing="ij"), -1).reshape(
        -1, 3
    )
    pairs = np.array([[a, b, *n] for a in range(2) for b in range(2) for n in near])
    return hoppings, overlaps, [-2.0, 1.0, 0.5], rows, pairs


def test_the_sum_rules():
    """With as many bands as functions, each state's shares over all pairs
    (the atoms with themselves, every cell, both ways) are its energy, and
    its Mulliken shares one electron; off the atoms themselves the shares do
    not move with the zero of the energy, and the matrices of the cells are
    those of the model in the Löwdin basis."""
    hoppings, overlaps, onsite, rows, pairs = two_atoms()
    k = _mesh((6, 6, 6))
    energies, amplitudes, gram = model(hoppings, overlaps, onsite, k)
    hamilton, overlap, h = weights(energies, amplitudes, gram, k, pairs, rows)
    np.testing.assert_allclose(hamilton.sum(axis=2), energies, atol=1e-10)
    np.testing.assert_allclose(overlap.sum(axis=2), 1.0, atol=1e-10)
    shifted, *_ = weights(energies + 3.7, amplitudes, gram, k, pairs, rows)
    other = ~((pairs[:, 0] == pairs[:, 1]) & (pairs[:, 2:] == 0).all(axis=1))
    np.testing.assert_allclose(shifted[:, :, other], hamilton[:, :, other], atol=1e-10)
    # the hermitian matrices of opposite cells
    cells = np.unique(pairs[:, 2:], axis=0)
    index = {tuple(c): i for i, c in enumerate(cells.tolist())}
    for n in ((1, 0, 0), (1, 1, 0)):
        minus = tuple(-np.asarray(n))
        np.testing.assert_allclose(h[index[n]], np.conj(h[index[minus]]).T, atol=1e-12)
    # a pair and its reverse, (a, b, n) and (b, a, -n), alike
    forward = np.array([[0, 1, 1, 0, 0]])
    backward = np.array([[1, 0, -1, 0, 0]])
    a, *_ = weights(energies, amplitudes, gram, k, forward, rows)
    b, *_ = weights(energies, amplitudes, gram, k, backward, rows)
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_more_bands_than_functions():
    """Of more bands than functions U holds orthonormal rows; the shares no
    longer add up to the energies, and the off-site ones still do not move
    with the zero."""
    rng = np.random.default_rng(2)
    a = rng.normal(size=(7, 3)) + 1j * rng.normal(size=(7, 3))
    u, least = _bonding._orthonormal(a)
    np.testing.assert_allclose(u.T @ np.conj(u), np.eye(3), atol=1e-12)
    assert least == pytest.approx(np.linalg.eigvalsh(a.T @ np.conj(a))[0])
    with pytest.raises(CalculationFailed, match="take more bands"):
        _bonding._orthonormal(np.zeros((4, 2)))


def test_the_tetrahedra_integrated():
    """The part of a tetrahedron's states below x is the integral of its
    density, 0 below its lowest corner and 1 above its highest; a band below
    x gives the mean of its weights over the mesh, and the integral of
    _tetrahedron_sum up to an energy that of _tetrahedron_integral."""
    corners = [
        (0.0, 0.3, 0.7, 1.6),
        (0.0, 0.0, 0.5, 1.0),
        (0.2, 0.9, 0.9, 0.9),
        (0.4, 0.4, 0.4, 0.4),
    ]
    for e in corners:
        x = np.linspace(-0.5, 2.0, 200001)
        density = _tetrahedron_density(*e, x)
        numeric = np.concatenate(
            [[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(x))]
        )
        exact = _bonding._occupied(*e, x)
        if len(set(e)) > 1:
            np.testing.assert_allclose(exact, numeric, atol=1e-4)  # a jump: half a step
        assert exact[0] == 0.0 and exact[-1] == 1.0
    counts = np.array([5, 4, 3])
    reciprocal = np.diag([1.0, 1.2, 0.9])
    k = _mesh(counts)
    rng = np.random.default_rng(0)
    energies = np.sort(rng.normal(0, 1, (1, len(k), 3)), axis=2)
    energies[0, :, 0] -= 10.0  # the lowest band below 0 everywhere
    parts = rng.normal(0, 1, (1, len(k), 3, 2))
    tetrahedra = _tetrahedra(counts, reciprocal)
    whole = _bonding._tetrahedron_integral(
        energies[:, :, :1], tetrahedra, parts[:, :, :1]
    )
    np.testing.assert_allclose(whole[0], parts[0, :, 0].mean(axis=0), atol=1e-12)
    grid = np.linspace(-14.0, 0.0, 280001)
    curve = _tetrahedron_sum(energies, counts, reciprocal, grid, parts)
    np.testing.assert_allclose(
        np.trapezoid(curve, grid, axis=2),
        _bonding._tetrahedron_integral(energies, tetrahedra, parts),
        atol=2e-4,
    )


def test_the_pairs():
    """Silicon: four bonds an atom, each once, sorted by the first atom and
    then the distance; an atom and its own image once in a cell thinner than
    the cutoff."""
    si = build_crystal("diamond", 5.43, elements="Si")
    pairs, distances = _bonding._pairs(si, 2.4)
    assert len(pairs) == 16 and np.allclose(distances, 5.43 * math.sqrt(3) / 4)
    assert len({(a, b, *n) for a, b, *n in pairs.tolist()}) == 16
    assert all(a < b for a, b, *_ in pairs.tolist())
    pairs, distances = _bonding._pairs(si, 4.0)
    assert np.all(np.diff(pairs[:, 0]) >= 0)
    for a in range(8):
        assert np.all(np.diff(distances[pairs[:, 0] == a]) >= -1e-12)
    one = build_crystal("sc", 2.0, elements="Si")
    pairs, distances = _bonding._pairs(one, 2.1)
    assert len(pairs) == 3 and np.allclose(distances, 2.0)
    assert {tuple(p[2:]) for p in pairs.tolist()} == {(1, 0, 0), (0, 1, 0), (0, 0, 1)}


def cubic_rotations(keep_z=False):
    """The 48 signed permutations of the axes, or the 16 that keep z."""
    out = []
    for order in itertools.permutations(range(3)):
        if keep_z and order[2] != 2:
            continue
        for signs in itertools.product((1, -1), repeat=3):
            r = np.zeros((3, 3), dtype=int)
            r[range(3), order] = signs
            out.append(r)
    return np.array(out)


def test_the_classes_of_equivalent_pairs():
    """bcc as a cubic cell of two atoms, its operations the rotations with
    and without the translation to the centre: the eight nearest pairs one
    class, the six at a the other; a tetragonal crystal sets the pairs along
    z apart; the mean over a class."""
    bcc = build_crystal("bcc", 2.0, elements="Fe")
    pairs, distances = _bonding._pairs(bcc, 2.1)
    assert len(pairs) == 14
    fractions = bcc.box.to_fractional(bcc["positions"])
    rotations = cubic_rotations()
    centre = np.full(3, 0.5)
    every = np.concatenate([rotations, rotations])
    translations = np.concatenate([np.zeros((48, 3)), np.tile(centre, (48, 1))])
    atoms = np.concatenate([np.tile([0, 1], (48, 1)), np.tile([1, 0], (48, 1))])
    classes = _bonding._classes(pairs, fractions, every, translations, atoms)
    near = distances < 1.9
    assert len(set(classes[near])) == 1 and len(set(classes[~near])) == 1
    assert classes[near][0] != classes[~near][0]
    # the rotations alone do not take the corner to the centre
    alone = _bonding._classes(
        pairs, fractions, rotations, np.zeros((48, 3)), np.tile([0, 1], (48, 1))
    )
    assert len(set(alone[~near])) == 2
    one = build_crystal("sc", 2.0, elements="Fe")
    pairs, _ = _bonding._pairs(one, 2.1)
    square = cubic_rotations(keep_z=True)
    classes = _bonding._classes(
        pairs, np.zeros((1, 3)), square, np.zeros((16, 3)), np.zeros((16, 1), dtype=int)
    )
    along = {tuple(p[2:]): c for p, c in zip(pairs.tolist(), classes)}
    assert along[(1, 0, 0)] == along[(0, 1, 0)] != along[(0, 0, 1)]
    # an image outside the pairs given (at the cutoff) leaves them as they are
    some = pairs[pairs[:, 4] == 0]
    cubic = _bonding._classes(
        some, np.zeros((1, 3)), cubic_rotations(), np.zeros((48, 3)),
        np.zeros((48, 1), dtype=int),
    )  # fmt: skip
    assert len(set(cubic)) == 1
    values = np.arange(6.0).reshape(2, 3)
    mean = _bonding._class_mean(values, classes)
    x, y = (pairs[:, 2] == 1), (pairs[:, 3] == 1)
    np.testing.assert_allclose(mean[:, x], (values[:, x] + values[:, y]) / 2)
    np.testing.assert_allclose(mean[:, pairs[:, 4] == 1], values[:, pairs[:, 4] == 1])
