# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""HSE06 on the irreducible k-points of the symmetry on the GPU: the exchange
sums over the whole mesh, the bands of each wave vector the image of those
of its irreducible one (rotated, moved by the fractional translation of the
operation, conjugated by time reversal). Against the whole mesh without
symmetry: silicon in the diamond structure, whose operations hold
fractional translations, the energy, the levels and the strain derivative;
silicon with an atom moved along [111], the forces; a crystal of triplet O2,
with spin. On the processor, the images of the mesh."""

from types import SimpleNamespace

import numpy as np
import pytest

from mdapy.calculators._dft import scf, symmetry
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

BOHR = 0.529177210903
DIAMOND = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])


def silicon():
    a = 5.431 / BOHR
    return 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])


def test_the_images_of_the_mesh():
    """Each wave vector of the mesh is s R^T k + G0 of its irreducible k."""
    full = np.stack(np.meshgrid(*[np.arange(3) / 3] * 3, indexing="ij"), -1).reshape(
        -1, 3
    )
    arguments = dict(symmetry=True, basis_cell=None, magmoms=None, spin_orbit=False, cell=silicon(),
                     positions=DIAMOND, kinds=[0, 0], cutoff=10.0, density_cutoff=40.0, grid=(16, 16, 16),
                     smooth_grid=None)  # fmt: skip
    mesh = scf._exchange_mesh(arguments, full)
    first = np.unique(mesh["owner_index"])
    k = full[first][mesh["owner"]]
    r = mesh["rotation"].reshape(-1, 3, 3)
    image = mesh["sign"][:, None] * np.einsum("qji,qj->qi", r, k) + mesh["shift"]
    np.testing.assert_allclose(image, full, atol=1e-12)
    assert len(first) < len(full) and np.abs(mesh["translation"]).max() > 0.1
    # each irreducible k-point is its own image by the identity
    assert (mesh["sign"][first] == 1).all() and not mesh["shift"][first].any()
    assert scf._exchange_mesh(dict(arguments, symmetry=False), full) is None
    # spinors take the whole mesh: their images are not those of bands of one component
    assert scf._exchange_mesh(dict(arguments, spin_orbit=True), full) is None
    assert (
        scf._exchange_mesh(dict(arguments, magmoms=[[0.0, 0.0, 1.0]] * 2), full) is None
    )


class Comm:
    """Two processes that work in turn: what one gives, the other gets."""

    def __init__(self, rank, owned):
        self.rank, self.owned, self.at = rank, owned, -1

    def Get_size(self):
        return 2

    def allgather(self, mine):
        self.at += 1
        owners = [self.at in o for o in self.owned]
        assert owners[self.rank] == mine
        return owners

    def bcast(self, pair, root):
        return pair if root == self.rank else ("from", root)


def test_the_bands_held_of_each_process():
    """The occupied bands of every spin and k-point, from the process that
    solved them; none where no process has them whole."""
    f = np.array([[[1.0, 0.5, 0.0], [1.0, 0.0, 0.0]], [[0.0] * 3, [1.0, 1.0, 1.0]]])
    miller = np.zeros((5, 3), dtype=np.int64)

    def state(mine):
        def bands(s, k):
            if (s, k) not in mine:
                raise ValueError("the bands of this k-point are another pool's")
            return miller, np.arange(15.0).reshape(3, 5) + 0j

        return SimpleNamespace(bands=bands)

    r = {"kpoints": np.zeros((2, 3)), "weights": [0.25, 0.75], "spins": 2, "occupations": f}  # fmt: skip
    every = [(0, 0), (0, 1), (1, 0), (1, 1)]
    held = scf._held_exchange({"state": state(every), "comm": None, "exchange_mesh": None}, r)  # fmt: skip
    assert held["mesh"] is None and held["spinors"] is False
    counts = [[2, 1], [0, 3]]
    assert [[len(x) for x in each] for each in held["occupations"]] == counts
    assert [[c.shape for _, c in each] for each in held["bands"]] == [
        [(n, 5) for n in each] for each in counts
    ]
    assert held["bands"][0][0][0].dtype == np.int32
    # the pairs 0 and 2 of the first process, the others of the second
    arguments = {"state": state(every[::2]), "comm": Comm(0, ({0, 2}, {1, 3})), "exchange_mesh": None}  # fmt: skip
    held = scf._held_exchange(arguments, r)
    assert held["bands"][0][1] == held["bands"][1][1] == ("from", 1)
    assert held["bands"][1][0][1].shape == (0, 5)
    arguments.update(state=state([]), comm=Comm(0, (set(), set())))
    assert scf._held_exchange(arguments, r) is None


def with_and_without(*args, **options):
    gpu.device()
    a, b = (
        scf.run(*args, functional="hse", symmetry=s, **options) for s in (True, False)
    )
    assert a["converged"] and b["converged"]
    assert a["operations"] > 1 and b["operations"] == 1
    assert len(a["kpoints"]) < len(b["kpoints"])
    return a, b


def test_silicon():
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    # the strain derivative is of first order in the bands, off by some 1e-8
    # at a residual of 1e-15, by 1e-11 where both runs are at 1e-16
    a, b = with_and_without(silicon(), DIAMOND, [0, 0], [pp], 10.0, kgrid=(3, 3, 3), stress=True,
                            energy_tolerance=1e-12, density_tolerance=1e-15)  # fmt: skip
    print(f"\nSi: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} k-points, "
          f"E {a['energy'] - b['energy']:.1e} Ha, exchange {a['exchange_energy'] - b['exchange_energy']:.1e}, "
          f"strain derivative {np.abs(a['strain_derivative'] - b['strain_derivative']).max():.1e}")  # fmt: skip
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-10)
    # the exact exchange is not stationary in the bands: first order in their
    # convergence, 1e-10 apart on one GPU, 2e-10 on another
    assert a["exchange_energy"] == pytest.approx(b["exchange_energy"], abs=1e-9)
    np.testing.assert_allclose(
        a["strain_derivative"], b["strain_derivative"], atol=1e-8
    )
    # the levels of every k-point of the mesh: those of its irreducible one
    full = np.asarray(b["kpoints"])
    mesh = scf._exchange_mesh(dict(symmetry=True, basis_cell=None, magmoms=None, spin_orbit=False, cell=silicon(),
                                   positions=DIAMOND, kinds=[0, 0], cutoff=10.0, density_cutoff=40.0,
                                   grid=a["grid"], smooth_grid=a["smooth_grid"]), full)  # fmt: skip
    ours = np.asarray(a["eigenvalues"]).reshape(len(a["kpoints"]), -1)[mesh["owner"]]
    whole = np.asarray(b["eigenvalues"]).reshape(len(full), -1)
    np.testing.assert_allclose(ours[:, :4], whole[:, :4], atol=1e-8)


def test_silicon_moved_along_111():
    """An atom moved along [111]: the operations of C3v, the forces along it."""
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    positions = DIAMOND + [0.01, 0.01, 0.01]
    positions[0] = 0.0
    a, b = with_and_without(silicon(), positions, [0, 0], [pp], 10.0, kgrid=(3, 3, 3), stress=False,
                            energy_tolerance=1e-12, density_tolerance=1e-14)  # fmt: skip
    print(f"\nSi moved: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} "
          f"k-points, E {a['energy'] - b['energy']:.1e} Ha, forces "
          f"{np.abs(a['forces'] - b['forces']).max():.1e} of {np.abs(b['forces']).max():.1e}")  # fmt: skip
    assert np.abs(b["forces"]).max() > 1e-3
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-10)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=1e-8)


def test_the_operations_on_the_grid():
    """Of silicon every operation, with its translations of a quarter; with an
    atom off its site those that keep the points of the grid."""
    every = symmetry.operations(silicon(), DIAMOND, [0, 0])
    kept = symmetry.on_grid(every, (16, 16, 16))
    assert len(kept) == len(every) == 48
    np.testing.assert_allclose(kept.translations, every.translations, atol=1e-7)
    assert len(symmetry.on_grid(every, (18, 18, 18))) == 24  # no quarters
    moved = DIAMOND + [[0.0, 0.0, 0.0], [0.011, -0.011, 0.0]]
    all_ = symmetry.operations(silicon(), moved, [0, 0])
    some = symmetry.on_grid(all_, (16, 16, 16))
    assert 1 < len(some) < len(all_)
    assert np.array_equal(some.translations, np.zeros((len(some), 3)))


CELLS = {
    "fcc": silicon(),
    "hexagonal": np.array([[6.0, 0, 0], [-3.0, 27**0.5, 0], [0, 0, 10.0]]),
    "tetragonal": np.diag([7.0, 7.0, 10.0]),
    "centred": np.array([[6.0, 0, 0], [3.0, 7.3, 0], [0, 0, 8.0]]),
    "body-centred": np.array([[7.0, 0, 0], [0, 7.0, 0], [3.5, 3.5, 6.0]]),
    "square, askew": np.array([[7.0, 0, 0], [7.0, 7.0, 0], [0, 0, 8.0]]),
}


@pytest.mark.parametrize("name", CELLS)
def test_random_crystals_on_random_grids(name):
    """The operations kept are those that take every point of the grid to a
    point, of any three sizes; they are a group, and every wave vector of a
    mesh is the image of its first, itself the image of no other."""
    cell, rng = CELLS[name], np.random.default_rng(3)
    mesh = np.stack(np.meshgrid(*[np.arange(3) / 3] * 3, indexing="ij"), -1)
    mesh = mesh.reshape(-1, 3)
    dropped = mixed = 0
    for _ in range(150):
        extra = rng.choice([0.0, 0.5, 0.25, 1 / 3, 0.13], (rng.integers(1, 4), 3))
        atoms = np.unique(np.vstack([np.zeros(3), extra]), axis=0)
        every = symmetry.operations(cell, atoms, [0] * len(atoms))
        n = rng.choice([4, 6, 8, 9, 12], 3)
        x = np.stack(np.meshgrid(*[np.arange(m) for m in n], indexing="ij"), -1)
        x = x.reshape(-1, 3) / n
        good = []
        for r, t in zip(every.rotations, every.translations):
            y = (x @ r.T + t) * n
            good.append(np.abs(y - np.round(y)).max() < 1e-3)
        kept = symmetry.on_grid(every, n)
        assert np.array_equal(kept.rotations, every.rotations[good])
        np.testing.assert_allclose(
            kept.translations, every.translations[good], atol=1e-5
        )
        dropped += len(kept) < len(every)
        mixed += len(kept) > 1 and len(set(n)) > 1

        def key(r, t):
            return (*np.ravel(r), *(np.round(t * n).astype(int) % n))

        held = {key(r, t) for r, t in zip(kept.rotations, kept.translations)}
        for r, t in zip(kept.rotations, kept.translations):
            for q, u in zip(kept.rotations, kept.translations):
                assert key(r @ q, r @ u + t) in held
        owner, operation, signs = symmetry.star_operations(mesh, kept.rotations, True)
        assert np.array_equal(owner[owner], owner)
        image = np.einsum("qji,qj->qi", kept.rotations[operation], mesh[owner])
        off = mesh - signs[:, None] * image
        np.testing.assert_allclose(off, np.round(off), atol=1e-9)
        arguments = dict(symmetry=True, basis_cell=None, magmoms=None, spin_orbit=False, cell=cell, positions=atoms,
                         kinds=[0] * len(atoms), cutoff=1.0, density_cutoff=4.0, grid=tuple(n),
                         smooth_grid=None)  # fmt: skip
        images = scf._exchange_mesh(arguments, mesh)
        assert (images is None) == (len(kept) == 1)
        if images is not None:
            assert np.array_equal(images["owner_index"], owner)
    assert dropped > 5 and mixed > 5


def test_silicon_moved_off_the_grid():
    """An atom moved along [1, -1, 0]: the operations left have translations
    off the grid, whose images of the bands the grid does not hold."""
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    moved = DIAMOND + [[0.0, 0.0, 0.0], [0.011, -0.011, 0.0]]
    a, b = with_and_without(silicon(), moved, [0, 0], [pp], 10.0, kgrid=(3, 3, 3), stress=False,
                            energy_tolerance=1e-12, density_tolerance=1e-14)  # fmt: skip
    assert len(a["kpoints"]) < len(b["kpoints"])
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-10)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=1e-8)


def test_a_cell_of_mixed_vectors():
    """A hydrogen molecule in a centred cell, (a, 0) and (a / 2, b / 2), whose
    mirror takes the second vector to the first less the second: grids of 27
    and 30 points along them do not hold it, though it has no translation."""
    cell = np.array([[6.0, 0.0, 0.0], [3.0, 5.5, 0.0], [0.0, 0.0, 7.0]])
    positions = np.array([[-0.7 / 6, 0.0, 0.0], [0.7 / 6, 0.0, 0.0]])
    pp = read_upf(espresso.pseudo("H_std.upf"))
    a, b = with_and_without(cell, positions, [0, 0], [pp], 25.0, kgrid=(3, 3, 1), stress=False,
                            energy_tolerance=1e-12, density_tolerance=1e-14)  # fmt: skip
    assert a["smooth_grid"][0] != a["smooth_grid"][1]
    assert 1 < a["operations"] < 8 and len(a["kpoints"]) < len(b["kpoints"])
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-10)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=1e-8)


def test_oxygen_with_spin():
    """Triplet O2 in an orthorhombic cell, the molecule along x: the mirror
    planes of the cell and time reversal reduce the mesh of three along x;
    each spin's exchange with itself."""
    cell = np.diag([6.5, 7.0, 7.5])
    positions = np.array([[0.4, 0.5, 0.5], [0.4 + 2.28 / 6.5, 0.5, 0.5]])
    pp = read_upf(espresso.pseudo("O_std.upf"))
    a, b = with_and_without(cell, positions, [0, 0], [pp], 30.0, kgrid=(3, 1, 1), magmoms=[1.0, 1.0],
                            smearing="gaussian", sigma=0.005, stress=False, energy_tolerance=1e-11,
                            density_tolerance=1e-14)  # fmt: skip
    print(f"\nO2: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} k-points, "
          f"E {a['energy'] - b['energy']:.1e} Ha, M {a['magnetization'] - b['magnetization']:.1e}")  # fmt: skip
    assert abs(b["magnetization"]) > 1.0
    # the outer loop of the hybrid ends at 1e-11 a step: 1e-10 apart
    assert a["energy"] == pytest.approx(b["energy"], abs=5e-10)
    assert a["magnetization"] == pytest.approx(b["magnetization"], abs=1e-8)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=1e-8)
