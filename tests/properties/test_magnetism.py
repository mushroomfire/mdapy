# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Exchange interactions from the energies of flat spirals, without the DFT:
classical Heisenberg models of known J give the energies of the spirals,
dE(q) = sum_R J(R) (1 - cos q . R), and the Fourier sum, the stars, the
Curie temperatures and the stiffness must return what went in: the shells
that fit the mesh exactly, the aliased sum of those that do not, the Watson
integrals of nearest neighbours, the stiffness 4 J a^2 / m of bcc, and the
1414 K of Pajda et al. (2001) from their shells of iron."""

import itertools
import warnings

import numpy as np
import polars as pl
import pytest

from mdapy import Box, System, units
from mdapy.errors import InvalidParameter
from mdapy.properties import _dynamical, _magnetism
from mdapy.properties.magnetism import exchange, spiral_energies

MRY = 13.605693123  # meV
# Pajda et al., Phys. Rev. B 64, 174402 (2001), Table I: bcc iron, mRy, by
# the square of the distance in units of a
PAJDA = {0.75: 1.432, 1.0: 0.815, 2.0: -0.016, 2.75: -0.126, 3.0: -0.146, 4.0: 0.062,
         4.75: 0.001, 5.0: 0.015, 6.0: -0.032, 6.75: 0.187}  # fmt: skip


def _cell(kind: str, a: float) -> np.ndarray:
    rows = {
        "sc": np.eye(3),
        "bcc": 0.5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1.0]]),
        "fcc": 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]]),
    }
    return a * rows[kind]


def _system(cell: np.ndarray) -> System:
    return System(np.zeros((1, 3)), Box(cell), elements=["Fe"])


def _group(cell):
    return _magnetism._point_group(_system(cell), np.array([2.0]))


def _model(cell, couplings):
    """The lattice vectors within reach and their J: couplings maps the square
    of the distance (rounded to 1e-6) to J; a callable takes the vectors."""
    g = np.array(list(itertools.product(range(-6, 7), repeat=3)))
    r = g @ cell
    d2 = np.round((r * r).sum(axis=1), 6)
    j = np.array([couplings.get(x, 0.0) for x in d2])
    keep = j != 0
    return g[keep].astype(float), j[keep]


def _energies(waves, vectors, j):
    return _magnetism._interpolate(np.atleast_2d(waves), vectors, j)


def _run(cell, counts, vectors, j, moment=2.0, stiffness=False):
    rotations, cartesian = _group(cell)
    counts = np.asarray(counts)
    points = _dynamical.mesh_points(counts)
    full = _energies(points, vectors, j)
    directions, steps, small = [], np.zeros(0), np.zeros((0, 0))
    if stiffness:
        reciprocal = 2 * np.pi * np.linalg.inv(cell).T
        directions, steps = _magnetism._stiffness_waves(reciprocal, cartesian)
        small = np.array(
            [_energies(np.outer(steps, u) @ np.linalg.inv(reciprocal), vectors, j)
             for u in directions]
        )  # fmt: skip
    return _magnetism._exchange_of(
        cell, counts, rotations, cartesian, full, moment, directions, steps, small
    )


def test_stars_of_bcc_and_fcc():
    for kind, counts in (("bcc", [8, 6, 12, 24, 8, 6]), ("fcc", [12, 6, 24, 12, 24])):
        cell = _cell(kind, 1.0)
        out = _run(
            cell, (8, 8, 8), *_model(cell, {0.75 if kind == "bcc" else 0.5: 1.0})
        )
        assert out["shells"]["count"].to_list()[: len(counts)] == counts
        # the distance of each star grows; the vectors of a star are as long
        d = out["shells"]["distance"].to_numpy()
        assert (np.diff(d) > -1e-12).all()


def test_shells_that_fit_the_mesh_come_back():
    cell = _cell("bcc", 2.87)
    a2 = {0.75: 1.0, 1.0: 2.0}  # in units of a^2
    vectors, j = _model(cell / 2.87, {0.75: 19.5, 1.0: 11.1, 2.0: -0.2})
    out = _run(cell, (6, 6, 6), vectors, j)
    shells = out["shells"]
    np.testing.assert_allclose(
        shells["J"][:3].to_numpy(), [19.5, 11.1, -0.2], atol=1e-12
    )
    np.testing.assert_allclose(shells["J"][3:].to_numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        shells["pair_energy"].to_numpy(), 2 * shells["J"].to_numpy()
    )
    assert shells["inside"][:3].all()
    assert a2  # the stars are those of the distances: 8, 6, 12
    assert shells["count"][:3].to_list() == [8, 6, 12]
    # the representative is the vector with the largest coordinates
    np.testing.assert_allclose(shells.row(0)[3:6], [2.87 / 2] * 3)
    # the sum of all J is the mean of the spirals: J(0)
    np.testing.assert_allclose(out["couplings"].sum(), 8 * 19.5 + 6 * 11.1 - 12 * 0.2)
    # energy() interpolates exactly between the points of the mesh
    q = np.array([[0.1, 0.23, -0.31], [0.5, 0.5, 0.5]])
    result = _magnetism.Exchange(
        spirals=None, moment=2.0, moment_change=0.0, mesh=np.array([6, 6, 6]),
        cell=cell, **out,
    )  # fmt: skip
    np.testing.assert_allclose(result.energy(q), _energies(q, vectors, j), atol=1e-10)
    np.testing.assert_allclose(
        result.magnons(q), 2 * _energies(q, vectors, j), atol=1e-10
    )
    with pytest.raises(InvalidParameter, match="waves"):
        result.energy([0.1, 0.2])


def test_aliasing_folds_the_far_shells_onto_the_near_ones():
    """On a mesh too coarse for the model the inversion gives J~(R) = sum_T J(R
    + T) over the translations T of the supercell of the mesh, and the sum of
    all J stays J(0)."""
    cell = _cell("bcc", 1.0)
    vectors, j = _model(cell, {round(k, 6): v * MRY for k, v in PAJDA.items()})
    # (3/2, 3/2, 3/2) and (5/2, 1/2, 1/2) share a distance: Pajda's J is the
    # first only
    j[np.isclose(np.abs(vectors @ cell).max(axis=1), 2.5)] = 0.0
    out = _run(cell, (4, 4, 4), vectors, j)
    counts = np.array([4, 4, 4])
    supercell = np.array(list(itertools.product(range(-4, 5), repeat=3))) * counts
    first = out["shells"].row(0)
    r = np.array(first[:3], dtype=float)
    folded = sum(
        jv for v, jv in zip(vectors, j) if any(np.allclose(v, r + t) for t in supercell)
    )
    assert first[8] == pytest.approx(folded, rel=1e-12)
    assert first[8] != pytest.approx(1.432 * MRY, rel=1e-3)
    np.testing.assert_allclose(out["couplings"].sum(), j.sum(), rtol=1e-12)


def test_pajda_iron_gives_their_curie_temperature():
    cell = _cell("bcc", 1.0)
    vectors, j = _model(cell, {round(k, 6): v * MRY for k, v in PAJDA.items()})
    j[np.isclose(np.abs(vectors @ cell).max(axis=1), 2.5)] = 0.0
    out = _run(cell, (8, 8, 8), vectors, j)
    # the mean field Curie temperature is 2/3 J(0) on any mesh
    assert out["curie_mean_field"] == pytest.approx(
        2 / 3 * j.sum() * 1e-3 / units.BOLTZMANN, rel=1e-12
    )
    assert out["curie_mean_field"] == pytest.approx(1414, abs=2)


@pytest.mark.parametrize(
    "kind, d2, watson",
    [("sc", 1.0, 1.516386), ("bcc", 0.75, 1.393204), ("fcc", 0.5, 1.344661)],
)
def test_nearest_neighbours_give_the_watson_integrals(kind, d2, watson):
    cell = _cell(kind, 1.0)
    out = _run(cell, (4, 4, 4), *_model(cell, {d2: 10.0}))
    assert out["curie_mean_field"] / out["curie_rpa"] == pytest.approx(watson, rel=1e-5)


def test_stiffness_of_nearest_neighbours():
    """bcc of nearest neighbours: D = 4 J a^2 / m, the same along every
    direction; the tensor is diagonal."""
    a, j1, m = 2.87, 15.0, 2.2
    cell = _cell("bcc", a)
    out = _run(cell, (4, 4, 4), *_model(cell / a, {0.75: j1}), moment=m, stiffness=True)
    d = 4 * j1 * a**2 / m
    np.testing.assert_allclose(out["stiffness"], d * np.eye(3), rtol=1e-5, atol=1e-9)
    assert out["stiffness_error"] < 1e-3 * 4 * j1 * a**2 / m
    assert out["stiffness_error"] > 1e-5 * 4 * j1 * a**2 / m  # the fits do differ


def test_stiffness_tensor_of_a_tetragonal_lattice():
    """D = (2 / m) sum_R J(R) R R of neighbours along a and c with different
    J, and of an oblique one that gives the tensor a part off its diagonal."""
    m = 2.0
    cell = np.diag([1.0, 1.0, 1.5])
    vectors, j = _model(cell, {1.0: 3.0, 2.25: 5.0})
    out = _run(cell, (4, 4, 4), vectors, j, moment=m, stiffness=True)
    expected = np.diag([2 * 3.0, 2 * 3.0, 2 * 5.0 * 2.25]) * 2 / m
    np.testing.assert_allclose(out["stiffness"], expected, rtol=1e-4, atol=1e-6)
    oblique = np.array([[1.0, 0, 0], [0.3, 1.1, 0], [0, 0, 1.4]])
    vectors, j = _model(oblique, {1.0: 3.0, 1.3: 2.0, 1.96: 1.0})
    out = _run(oblique, (4, 4, 4), vectors, j, moment=m, stiffness=True)
    r = vectors @ oblique
    expected = 2 / m * np.einsum("v,va,vb->ab", j, r, r)
    assert abs(expected[0, 1]) > 0.5
    np.testing.assert_allclose(out["stiffness"], expected, rtol=1e-3, atol=1e-3)


def test_stiffness_directions_follow_the_symmetry():
    cell = _cell("bcc", 1.0)
    _, cartesian = _group(cell)
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    directions, steps = _magnetism._stiffness_waves(reciprocal, cartesian)
    # cubic: [100] and [110], the others their images
    assert len(directions) == 2
    np.testing.assert_allclose(steps[-1], 0.15 * np.linalg.norm(reciprocal[0]))
    hexagonal = np.array([[1.0, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, 1.6]])
    _, cartesian = _group(hexagonal)
    directions, _ = _magnetism._stiffness_waves(
        2 * np.pi * np.linalg.inv(hexagonal).T, cartesian
    )
    assert len(directions) > 2


def test_a_spiral_below_the_ferromagnet_has_no_rpa():
    cell = _cell("bcc", 1.0)
    rotations, cartesian = _group(cell)
    counts = np.array([4, 4, 4])
    full = _energies(_dynamical.mesh_points(counts), *_model(cell, {0.75: -1.0}))
    with pytest.warns(UserWarning, match="below the ferromagnet"):
        out = _magnetism._exchange_of(
            cell,
            counts,
            rotations,
            cartesian,
            full,
            2.0,
            [],
            np.zeros(0),
            np.zeros((0, 0)),
        )
    assert out["curie_rpa"] is None
    assert out["curie_mean_field"] < 0


def test_the_irreducible_spirals_unfold_onto_the_mesh():
    cell = _cell("bcc", 1.0)
    rotations, _ = _group(cell)
    counts = np.array([6, 6, 6])
    owner = _magnetism._owners(counts, rotations)
    points = _dynamical.mesh_points(counts)
    vectors, j = _model(cell, {0.75: 1.0, 1.0: 0.4, 2.75: 0.1})
    e = _energies(points, vectors, j)
    np.testing.assert_allclose(e[owner], e, atol=1e-12)
    assert len(np.unique(owner)) < len(points) / 10
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    short = _magnetism._shortest(points, reciprocal)
    assert (np.linalg.norm(short @ reciprocal, axis=1)
            <= np.linalg.norm((points - np.round(points)) @ reciprocal, axis=1) + 1e-12).all()  # fmt: skip
    np.testing.assert_allclose(_energies(short, vectors, j), e, atol=1e-12)


def test_a_dip_between_the_points_of_the_mesh_has_no_rpa():
    """Spirals between the points of the mesh below the ferromagnet: no mean
    of 1 / dE."""
    vectors = np.array([[1, 0, 0], [-1, 0, 0], [2, 0, 0], [-2, 0, 0]], dtype=float)
    assert _magnetism._curie_rpa(vectors, np.array([1.0, 1.0, -1.0, -1.0])) is None
    assert _magnetism._curie_rpa(vectors, np.array([1.0, 1.0, 0.1, 0.1])) > 0
    # a simple cubic model whose energy is positive on a mesh of four and
    # negative near Γ: the result has no Curie temperature of the RPA and says so
    cell = np.eye(3)
    model = _model(cell, {1.0: 1.0, 4.0: -0.3})
    assert (
        _energies(_dynamical.mesh_points(np.array([4, 4, 4])), *model)[1:] > 0
    ).all()
    assert _energies([0.05, 0.0, 0.0], *model)[0] < 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = _run(cell, (4, 4, 4), *model)
    told = [w for w in caught if "between the spirals of the mesh" in str(w.message)]
    assert len(told) == 1 and told[0].category is UserWarning
    assert out["curie_rpa"] is None and out["curie_mean_field"] > 0


class _NotDFT:
    pass


class _Heisenberg:
    """A calculator of flat spirals from a classical Heisenberg model, with
    what spiral_energies asks of the DFT: the energy of the cell (eV), the
    moments and the steps of each spiral. The moment falls by shrink times
    the energy of the spiral (meV)."""

    def __init__(self, vectors, j, moment=2.2, kpoints=(8, 8, 8), shrink=0.0):
        self.vectors, self.j, self.moment = vectors, j, moment
        self.kpoints, self.shrink = kpoints, shrink
        self.centred = None

    def _moment_sizes(self, system):
        return np.array([self.moment] + [0.0] * (len(system) - 1))

    def _kpoint_mesh(self, system):
        return self.kpoints

    def _spirals(self, system, waves, on_each=None, centred=None):
        self.centred = np.array(centred)
        rows = []
        for i, q in enumerate(waves):
            energy = float(_energies(q, self.vectors, self.j)[0])
            size = self.moment * (1.0 - self.shrink * energy)
            moments = np.zeros((len(system), 3))
            moments[0, 0] = size
            rows.append({"energy": -8.0 + 1e-3 * energy, "magnetization": np.array([0.0, 0.0, size]),
                         "moments": moments, "sizes": self._moment_sizes(system),
                         "iterations": 7})  # fmt: skip
            if on_each is not None:
                on_each(i, rows[-1])
        return rows


def test_exchange_of_a_model_calculator(tmp_path):
    """exchange with a calculator of a Heisenberg model: the spirals of the
    mesh and of the stiffness run once each after the ferromagnet, those
    whose q / 2 is no k-point with both spins on the plane waves of k, and
    J, D and the Curie temperatures are those of the model."""
    a, m = 2.87, 2.2
    cell = _cell("bcc", a)
    vectors, j = _model(cell / a, {0.75: 15.0, 1.0: 6.0})
    calculator = _Heisenberg(vectors, j, moment=m)
    log = tmp_path / "spirals.log"
    result = exchange(_system(cell), calculator, mesh=4, log=log)
    np.testing.assert_allclose(
        result.shells["J"][:2].to_numpy(), [15.0, 6.0], atol=1e-9
    )
    np.testing.assert_allclose(result.shells["J"][2:].to_numpy(), 0.0, atol=1e-9)
    # D = (2 / 3 m) sum_R J R^2
    d = 2 / (3 * m) * (8 * 15.0 * 0.75 + 6 * 6.0) * a**2
    np.testing.assert_allclose(
        result.stiffness, d * np.eye(3), rtol=1e-4, atol=1e-4 * d
    )
    assert result.stiffness_error < 2e-3 * d
    mean = 8 * 15.0 + 6 * 6.0
    assert result.curie_mean_field == pytest.approx(
        2 / 3 * mean * 1e-3 / units.BOLTZMANN, rel=1e-12
    )
    assert 0.6 < result.curie_rpa / result.curie_mean_field < 0.8
    assert result.moment == pytest.approx(m) and result.moment_change == 0.0
    assert result.mesh.dtype == np.int32 and result.mesh.tolist() == [4, 4, 4]
    np.testing.assert_allclose(result.cell, cell)
    spirals = result.spirals
    on_mesh = spirals.filter(spirals["weight"] > 0)
    # 4 x 4 x 4 of bcc: 7 stars besides Γ; 6 spirals along [100] and [110] each
    assert len(spirals) == len(on_mesh) + 12
    assert on_mesh["weight"].sum() == pytest.approx(1 - 1 / 64)
    assert spirals["iterations"].dtype == pl.Int32
    assert spirals["iterations"].to_list() == [7] * len(spirals)
    waves = spirals.select("q1", "q2", "q3").to_numpy()
    np.testing.assert_allclose(
        spirals["energy"].to_numpy(), _energies(waves, vectors, j), atol=1e-9
    )
    np.testing.assert_allclose(
        result.energy(waves), spirals["energy"].to_numpy(), atol=1e-9
    )
    np.testing.assert_allclose(
        spirals.select("qx", "qy", "qz").to_numpy(),
        waves @ (2 * np.pi * np.linalg.inv(cell).T),
    )
    # the ferromagnet and the spirals of the mesh on their own plane waves,
    # those of the stiffness on the plane waves of k
    assert calculator.centred.tolist() == [False] * (1 + len(on_mesh)) + [True] * 12
    lines = [x.split() for x in log.read_text().splitlines() if not x.startswith("#")]
    assert len(lines) == 1 + len(spirals)
    assert [int(x[0]) for x in lines] == list(range(len(lines)))
    assert float(lines[0][4]) == 0.0 and float(lines[0][5]) == pytest.approx(m)
    np.testing.assert_allclose(
        [float(x[4]) for x in lines[1:]], spirals["energy"].to_numpy(), atol=1e-6
    )
    # without the stiffness the spirals of the mesh alone
    result = exchange(_system(cell), calculator, mesh=(4, 4, 4), stiffness=False)
    assert result.stiffness is None and result.stiffness_error is None
    assert len(result.spirals) == len(on_mesh)


def test_spiral_energies_of_a_model_calculator():
    cell = _cell("bcc", 2.87)
    vectors, j = _model(cell / 2.87, {0.75: 15.0})
    calculator = _Heisenberg(vectors, j, kpoints=(4, 4, 4))
    q = np.array([[0.5, 0.0, 0.0], [0.25, 0.0, 0.0], [0.01, 0.0, 0.0]])
    result = spiral_energies(_system(cell), calculator, q)
    np.testing.assert_allclose(result.energies, _energies(q, vectors, j), atol=1e-9)
    np.testing.assert_allclose(result.waves, q)
    np.testing.assert_allclose(
        result.cartesian, q @ (2 * np.pi * np.linalg.inv(cell).T)
    )
    assert result.moments.shape == (3, 1) and result.ferromagnet.tolist() == [2.2]
    assert result.magnetization == pytest.approx(2.2)
    assert result.magnetic.tolist() == [True]
    assert result.iterations.dtype == np.int32
    # q / 2 = (1/4, 0, 0) is a k-point of the mesh of 4, the others are not
    assert calculator.centred.tolist() == [False, False, True, True]
    one = spiral_energies(_system(cell), calculator, [0.5, 0.0, 0.0])
    assert one.energies.shape == (1,)


def test_a_moment_that_changes_warns():
    cell = _cell("bcc", 2.87)
    vectors, j = _model(cell / 2.87, {0.75: 15.0})
    calculator = _Heisenberg(vectors, j, shrink=1e-3)
    # pytest.warns gives back the warnings it does not match, past the filters
    # of pyproject.toml, so spglib's about its error handling is dropped here
    with pytest.warns(UserWarning, match="moment of the magnetic atom changes by 24 %"):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "Set OLD_ERROR_HANDLING", DeprecationWarning
            )
            result = exchange(_system(cell), calculator, mesh=2, stiffness=False)
    # at H every neighbour is antiparallel: dE = 2 * 8 J
    assert result.moment_change == pytest.approx(1e-3 * 2 * 8 * 15.0)


def test_refusals_without_the_dft():
    iron = _system(_cell("bcc", 2.87))
    with pytest.raises(InvalidParameter, match="DFT calculator"):
        spiral_energies(iron, _NotDFT(), [0.1, 0, 0])
    with pytest.raises(InvalidParameter, match="DFT calculator"):
        exchange(iron, _NotDFT(), mesh=4)
    with pytest.raises(InvalidParameter, match="waves"):
        spiral_energies(iron, _NotDFT(), [0.1, 0])
    model = _Heisenberg(*_model(_cell("bcc", 1.0), {0.75: 1.0}))
    for mesh in (1, 2.0, (2, 0, 2), (1, 1, 1)):
        with pytest.raises(InvalidParameter, match="mesh is"):
            exchange(iron, model, mesh=mesh)
    with pytest.raises(InvalidParameter, match="even multiple"):
        exchange(iron, model, mesh=3)
    model.moment = 0.0
    with pytest.raises(
        InvalidParameter, match="one magnetic atom per primitive cell, not 0"
    ):
        exchange(iron, model, mesh=4)
    slab = System(
        np.zeros((1, 3)),
        Box(_cell("bcc", 2.87), pbc=[True, True, False]),
        elements=["Fe"],
    )
    with pytest.raises(InvalidParameter, match="periodic"):
        spiral_energies(slab, model, [0.1, 0, 0])
