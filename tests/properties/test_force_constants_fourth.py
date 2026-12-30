# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Fourth order force constants. Energies of fourth degree in the displacements
of four atoms, made of random linear forms and summed over every operation of
the crystal by brute force, give their force constants back from the forces;
a Morse potential between nearest neighbors, whose derivatives are known in
closed form, gives those of three orders at once; finite differences of the
forces of an EAM give them for a potential of many bodies."""

import itertools

import numpy as np
import pytest
import spglib

from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.core.system import System
from mdapy.properties._phonons import (
    _cell_of,
    _lattice_points,
    _supercell,
    _supercell_matrix,
)
from mdapy.properties.phonons import (
    FourthOrder,
    displaced_supercells,
    force_constants,
    primitive_cell,
)

D, ALPHA, R0, REACH = 0.4, 1.6, 2.45, 3.0  # eV, 1/Å, Å, Å

# structure, lattice constant in Å, elements, supercell, cutoff in Å
CRYSTALS = {
    "fcc": ("fcc", 3.6, "Cu", 3, 3.0),
    "fcc, two shells": ("fcc", 3.6, "Cu", 3, 3.7),
    "hcp": ("hcp", 2.55, "Mg", (3, 3, 2), 3.0),
    "diamond, two shells": ("diamond", 5.43, "Si", 3, 3.9),
    "L1_2": ("l1_2", 3.6, ["Cu", "Ni"], 2, 2.8),
}


def crystal(name):
    structure, a, elements, supercell, cutoff = CRYSTALS[name]
    cell = build_crystal(structure, a, elements=elements)
    if structure in ("fcc", "diamond"):
        cell = primitive_cell(cell)
    return cell, supercell, cutoff


def moved(cell, supercell, sizes=(0.05, 0.1), count=2):
    return [
        frame
        for k, size in enumerate(sizes)
        for frame in displaced_supercells(
            cell,
            supercell=supercell,
            method="random",
            displacement=size,
            count=count,
            seed=k,
        )
    ]


def with_forces(cell, supercell, frames, forces):
    """The frames with the forces of their displacements."""
    big = _supercell(cell, _supercell_matrix(supercell))
    return [
        f.with_columns(forces=forces(big, f["positions"] - big["positions"]))
        for f in frames
    ]


def sites(fourth, supercell):
    """(Q, 4) the atoms of the supercell of each set of atoms."""
    n = len(fourth.cell)
    cells = _cell_of(fourth.cells, _supercell_matrix(supercell))
    return np.column_stack([fourth.atoms[:, 0], cells * n + fourth.atoms[:, 1:]])


def quartic(fourth, supercell):
    """The forces of fourth order force constants, one set after the other in
    every cell of the supercell."""
    matrix = _supercell_matrix(supercell)
    n = len(fourth.cell)
    points = _lattice_points(matrix)
    of_cells = [
        _cell_of(fourth.cells + point, matrix) * n + fourth.atoms[:, 1:]
        for point in points
    ]

    def forces(big, u):
        out = np.zeros_like(u)
        for k, others in enumerate(of_cells):
            b, c, d = (u[others[:, m]] for m in range(3))
            pull = np.einsum(
                "qabcd,qb,qc,qd->qa", fourth.values, b, c, d, optimize=True
            )
            np.add.at(out, fourth.atoms[:, 0] + n * k, -pull / 6)
        return out

    return forces


def invariant(cell, cutoff, seed, clusters=6):
    """A random fourth order that every operation of the crystal keeps: for
    some sets of four atoms within the cutoff, the product of four random
    linear forms in the differences of their displacements, summed over the
    operations, the orders of the axes and the translations, set by set."""
    generator = np.random.default_rng(seed)
    n, box, positions = len(cell), cell.box.matrix, cell["positions"]
    fractional = positions @ np.linalg.inv(box)
    _, kinds = np.unique(cell["element"].tolist(), return_inverse=True)
    found = spglib.get_symmetry((box, fractional, kinds + 1), symprec=1e-5)
    grid = np.array(list(itertools.product(range(-2, 3), repeat=3)))
    atoms = [(b, *g) for b in range(n) for g in grid.tolist()]
    places = {a: positions[a[0]] + np.array(a[1:]) @ box for a in atoms}
    total = {}
    made = 0
    while made < clusters:
        # atoms within the cutoff of each other, repeats allowed
        chosen = [(int(generator.integers(n)), 0, 0, 0)]
        while len(chosen) < 4:
            near = [
                a
                for a in atoms
                if all(
                    np.linalg.norm(places[a] - places[c]) < cutoff + 1e-6
                    for c in chosen
                )
            ]
            chosen.append(near[generator.integers(len(near))])
        if len(set(chosen)) == 1:
            continue
        made += 1
        # each form: a random vector times the difference of two of the atoms
        forms = np.zeros((4, 4, 3))
        for k in range(4):
            i, j = generator.choice(4, 2, replace=False)
            vector = generator.normal(size=3)
            forms[k, i] += vector
            forms[k, j] -= vector
        # the derivatives of the product by the displacements of four of the
        # atoms: the sum over which form each comes from
        tensor = sum(
            np.einsum("ia,jb,kc,ld->iajbkcld", *(forms[k] for k in p))
            for p in itertools.permutations(range(4))
        )
        for rotation, translation in zip(found["rotations"], found["translations"]):
            turn = box.T @ rotation @ np.linalg.inv(box.T)
            images = []
            for atom in chosen:
                f = rotation @ (fractional[atom[0]] + atom[1:]) + translation
                apart = f - fractional
                off = np.abs(apart - np.round(apart)).max(axis=1)
                b = int(np.argmin(np.where(kinds == kinds[atom[0]], off, 1.0)))
                images.append((b, *np.round(apart[b]).astype(int).tolist()))
            turned = np.einsum(
                "ap,bq,cr,ds,ipjqkrls->ijklabcd",
                *(turn,) * 4,
                tensor,
                optimize=True,
            )
            for i, j, k, m in itertools.product(range(4), repeat=4):
                start = np.array(images[i][1:])
                key = tuple(
                    [images[x][0] for x in (i, j, k, m)]
                    + [
                        int(v)
                        for x in (j, k, m)
                        for v in np.array(images[x][1:]) - start
                    ]
                )
                total[key] = total.get(key, 0) + turned[i, j, k, m]
    keys = np.array(list(total))
    values = np.array(list(total.values()))
    values /= np.abs(values).max()
    return FourthOrder(cell, keys[:, :4], keys[:, 4:].reshape(-1, 3, 3), values)


def as_dict(fourth):
    keys = np.column_stack([fourth.atoms, fourth.cells.reshape(-1, 9)]).tolist()
    return {tuple(k): v for k, v in zip(keys, fourth.values)}


def assert_same(found, reference, atol):
    """The same force constants, sets that one leaves out being zero."""
    found, reference = as_dict(found), as_dict(reference)
    zero = np.zeros((3, 3, 3, 3))
    assert set(found) >= {k for k, v in reference.items() if np.abs(v).max() > atol}
    for key, value in found.items():
        np.testing.assert_allclose(value, reference.get(key, zero), rtol=0, atol=atol)


@pytest.mark.parametrize("name", CRYSTALS)
def test_an_invariant_of_fourth_order_comes_back(name):
    cell, supercell, cutoff = crystal(name)
    reference = invariant(cell, cutoff, seed=3)
    frames = with_forces(
        cell, supercell, moved(cell, supercell), quartic(reference, supercell)
    )
    fit = force_constants(cell, frames, cutoff_third=2.8, cutoff_fourth=cutoff)
    assert fit.cutoff_fourth == cutoff and fit.parameters_fourth > 0
    assert fit.error < 1e-10
    assert np.abs(fit.second).max() < 1e-10
    assert np.abs(fit.third).max() < 1e-9
    assert_same(fit.fourth, reference, 1e-9)


def test_symmetry_of_a_fit_to_noise():
    """Random forces give a generic element of the force constants that the
    relations leave: it does not depend on the order of the atoms, sums to
    zero over each, and comes back from its own forces."""
    cell, supercell, cutoff = crystal("hcp")
    generator = np.random.default_rng(1)
    frames = moved(cell, supercell)
    fit = force_constants(
        cell,
        [f.with_columns(forces=generator.normal(size=(len(f), 3))) for f in frames],
        cutoff_third=2.8,
        cutoff_fourth=cutoff,
    )
    known = as_dict(fit.fourth)
    size = np.abs(fit.fourth.values).max()
    assert len(known) == len(fit.fourth) > 100 and size > 0
    sums = {}
    for key, value in known.items():
        atoms = key[:4]
        cells = np.vstack([np.zeros((1, 3), dtype=int), np.reshape(key[4:], (3, 3))])
        for order in ((1, 0, 2, 3), (0, 2, 3, 1), (3, 1, 0, 2)):
            back = cells[list(order)] - cells[order[0]]
            other = (*(atoms[m] for m in order), *back[1:].reshape(-1).tolist())
            np.testing.assert_allclose(
                known[other], value.transpose(order), rtol=0, atol=1e-12 * size
            )
        start = (*atoms[:3], *key[4:10])
        sums[start] = sums.get(start, 0) + value
    assert np.abs(list(sums.values())).max() < 1e-11 * size
    # its own forces
    again = force_constants(
        cell,
        with_forces(cell, supercell, frames, quartic(fit.fourth, supercell)),
        cutoff_third=2.8,
        cutoff_fourth=cutoff,
    )
    np.testing.assert_allclose(
        again.fourth.values, fit.fourth.values, rtol=0, atol=1e-10 * size
    )


def morse(vectors):
    """The first four derivatives of the energy of pairs by their vectors,
    from those of a function of the squared length."""
    square = (vectors**2).sum(axis=1)
    r = np.sqrt(square)
    e = np.exp(-ALPHA * (r - R0))
    d1, d2, d3, d4 = (D * (-ALPHA) ** k * (2**k * e * e - 2 * e) for k in range(1, 5))
    f1 = d1 / (2 * r)
    f2 = (d2 - d1 / r) / (4 * square)
    f3 = (d3 - 3 * d2 / r + 3 * d1 / square) / (8 * r**3)
    f4 = (d4 - 6 * d3 / r + 15 * d2 / square - 15 * d1 / r**3) / (16 * square**2)
    x, one = vectors, np.eye(3)
    first = 2 * f1[:, None] * x
    second = 4 * np.einsum("m,ma,mb->mab", f2, x, x) + 2 * np.einsum(
        "m,ab->mab", f1, one
    )
    third = 8 * np.einsum("m,ma,mb,mc->mabc", f3, x, x, x)
    fourth = 16 * np.einsum("m,ma,mb,mc,md->mabcd", f4, x, x, x, x)
    for a, b, c in ("abc", "acb", "bca"):
        third += 4 * np.einsum(f"m,{a}{b},m{c}->mabc", f2, one, x)
    for p in ("abcd", "acbd", "adbc", "bcad", "bdac", "cdab"):
        fourth += 8 * np.einsum(f"m,{p[:2]},m{p[2]},m{p[3]}->mabcd", f3, one, x, x)
    for p in ("abcd", "acbd", "adbc"):
        fourth += 4 * np.einsum(f"m,{p[:2]},{p[2:]}->mabcd", f2, one, one)
    return first, second, third, fourth


def bonds(big):
    positions = big["positions"]
    n = len(big)
    vectors = big.box.minimum_image(
        (positions[None] - positions[:, None]).reshape(-1, 3)
    ).reshape(n, n, 3)
    lengths = np.linalg.norm(vectors, axis=2)
    i, j = np.nonzero((lengths > 1e-9) & (lengths < REACH))
    return i, j, vectors[i, j]


def morse_forces(big, u):
    i, j, vectors = bonds(big)
    out = np.zeros_like(u)
    np.add.at(out, i, morse(vectors + u[j] - u[i])[0])
    return out


def morse_expansion(big, u):
    """The forces of the expansion of the energy to fourth order."""
    i, j, vectors = bonds(big)
    first, second, third, fourth = morse(vectors)
    s = u[j] - u[i]
    pull = (
        first
        + np.einsum("mab,mb->ma", second, s)
        + np.einsum("mabc,mb,mc->ma", third, s, s) / 2
        + np.einsum("mabcd,mb,mc,md->ma", fourth, s, s, s) / 6
    )
    out = np.zeros_like(u)
    np.add.at(out, i, pull)
    return out


def morse_fourth(cell, supercell, found):
    """The fourth order force constants of the potential, on the sets of
    another result."""
    big = _supercell(cell, _supercell_matrix(supercell))
    i, j, vectors = bonds(big)
    tensors = morse(vectors)[3]
    of_bond = {(a, b): t for a, b, t in zip(i.tolist(), j.tolist(), tensors)}
    values = np.zeros_like(found.values)
    for row, atoms in enumerate(sites(found, supercell).tolist()):
        others = set(atoms) - {atoms[0]}
        if not others:
            values[row] = tensors[i == atoms[0]].sum(axis=0)
        elif len(others) == 1:
            other = others.pop()
            if (atoms[0], other) in of_bond:
                sign = (-1) ** atoms.count(other)
                values[row] = sign * of_bond[atoms[0], other]
    return FourthOrder(cell, found.atoms, found.cells, values)


@pytest.mark.parametrize("name", ["fcc", "hcp", "diamond, two shells"])
def test_pair_springs_of_three_orders(name):
    cell, supercell, cutoff = crystal(name)
    frames = with_forces(cell, supercell, moved(cell, supercell), morse_expansion)
    fit = force_constants(
        cell, frames, cutoff=cutoff, cutoff_third=REACH, cutoff_fourth=cutoff
    )
    assert fit.error < 1e-10
    reference = morse_fourth(cell, supercell, fit.fourth)
    size = np.abs(reference.values).max()
    assert size > 10  # eV/Å⁴
    np.testing.assert_allclose(
        fit.fourth.values, reference.values, rtol=0, atol=1e-10 * size
    )
    # the lower orders are those of the potential too
    big = _supercell(cell, _supercell_matrix(supercell))
    i, j, vectors = bonds(big)
    _, second, third, _ = morse(vectors)
    here = i < len(cell)
    np.testing.assert_allclose(
        fit.second[i[here], j[here]], -second[here], rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(
        fit.third[i[here], j[here], j[here]], -third[here], rtol=0, atol=1e-8
    )


def test_the_error_falls_with_the_square_of_the_displacement():
    cell, supercell, cutoff = crystal("fcc")
    errors = []
    for scale in (1.0, 0.5):
        frames = with_forces(
            cell,
            supercell,
            moved(cell, supercell, (0.02 * scale, 0.04 * scale)),
            morse_forces,
        )
        fit = force_constants(cell, frames, cutoff_third=REACH, cutoff_fourth=cutoff)
        reference = morse_fourth(cell, supercell, fit.fourth).values
        errors.append(
            np.linalg.norm(fit.fourth.values - reference) / np.linalg.norm(reference)
        )
    assert 3.5 < errors[0] / errors[1] < 4.5
    assert errors[1] < 5e-3


def rotated(system, turn):
    out = System(
        box=system.box.matrix @ turn.T,
        positions=system["positions"] @ turn.T,
        elements=system["element"].tolist(),
    )
    if "forces" in system.table.columns:
        out = out.with_columns(forces=system["forces"] @ turn.T)
    return out


def test_a_rotated_crystal():
    cell, supercell, cutoff = crystal("hcp")
    frames = with_forces(cell, supercell, moved(cell, supercell), morse_forces)
    fit = force_constants(cell, frames, cutoff_third=REACH, cutoff_fourth=cutoff)
    turn, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    turn *= np.sign(np.linalg.det(turn))
    other = force_constants(
        rotated(cell, turn),
        [rotated(f, turn) for f in frames],
        cutoff_third=REACH,
        cutoff_fourth=cutoff,
    )
    expected = np.einsum(
        "ap,bq,cr,ds,npqrs->nabcd", *(turn,) * 4, fit.fourth.values, optimize=True
    )
    size = np.abs(expected).max()
    assert_same(
        other.fourth,
        FourthOrder(cell, fit.fourth.atoms, fit.fourth.cells, expected),
        1e-8 * size,
    )


def short_eam(path, reach=3.0, points=20000):
    """An EAM of nearest neighbors of diamond, with a square root embedding:
    fourth order force constants of up to four atoms around each."""
    r = np.arange(points) * reach / points
    rho = np.arange(points) * 4.0 / points
    near = 1 - r / reach
    tables = [-3.0 * np.sqrt(rho), 8.0 * near**5]
    pair = 60.0 * near**6 * r
    lines = ["short", "ranged", "EAM", "1 Si"]
    lines.append(f"{points} {4.0 / points:.16e} {points} {reach / points:.16e} {reach}")
    lines.append("14 28.085 5.0 diamond")
    lines += [f"{x:.16e}" for x in np.concatenate([*tables, pair])]
    path.write_text("\n".join(lines) + "\n")
    return EAM(path)


def test_finite_differences_of_an_eam(tmp_path):
    potential = short_eam(tmp_path / "short.eam.alloy")
    cell = primitive_cell(build_crystal("diamond", 5.0, elements="Si"))
    coarse, fine = (
        force_constants(
            cell,
            [
                f.with_columns(forces=potential.compute(f, ("forces",)).forces)
                for f in moved(cell, 3, (size, 2 * size), count=3)
            ],
            cutoff_third=3.6,
            cutoff_fourth=3.6,
        ).fourth
        for size in (0.01, 0.005)
    )
    # the errors of the square of the displacements, taken away with half of them
    values = (4 * fine.values - coarse.values) / 3
    found = sites(fine, 3)
    # sets of one to four different atoms, the largest of each kind
    kinds = np.array([len(set(s)) for s in found.tolist()])
    size = np.abs(values).reshape(len(kinds), -1).max(axis=1)
    big = _supercell(cell, _supercell_matrix(3))
    generator = np.random.default_rng(0)

    def difference(atoms, axes, step):
        out = 0.0
        for signs in itertools.product((1, -1), repeat=3):
            u = np.zeros((len(big), 3))
            for atom, axis, sign in zip(atoms[1:], axes[1:], signs):
                u[atom, axis] += sign * step
            forces = potential.compute(
                big.with_columns(positions=big["positions"] + u), ("forces",)
            ).forces
            out -= np.prod(signs) * forces[atoms[0], axes[0]]
        return out / (2 * step) ** 3

    for kind in range(1, 5):
        chosen = np.flatnonzero(kinds == kind)
        row = chosen[np.argmax(size[chosen])]
        assert size[row] > 0.05 * size.max() / 10**kind
        tensor = values[row]
        axes = [np.unravel_index(np.argmax(np.abs(tensor)), tensor.shape)]
        axes.append(tuple(generator.integers(3, size=4)))
        for axis in axes:
            coarse, fine = (difference(found[row], axis, h) for h in (0.02, 0.01))
            expected = (4 * fine - coarse) / 3
            assert abs(tensor[axis] - expected) < 3e-4 * size[row]
