# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The extrapolation grades of MIRAP models against those of mirap, on models and
frames that grade_files/make_files.py made. Without a GPU the session of the
processor stands in for that of the GPU."""

import itertools
import shutil
from pathlib import Path

import numpy as np
import pytest

import mdapy
from mdapy import _core
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP, NEP, _gpu
from mdapy.core._frames import Frames
from mdapy.errors import InvalidParameter
from mdapy.mlip import ActiveSet, _active_set, _trainer

from calculators.mirap_files_of_any_size import write_mirap
from calculators.nep_files import write_nep
from mlip.test_trainer import gpu

FILES = Path(__file__).with_name("grade_files")
MODELS = Path(__file__).parent.parent / "calculators" / "mirap_files"
KINDS = ("experts", "one_message", "no_linear")


def read(name):
    with np.load(FILES / f"{name}.npz") as file:
        return [
            mdapy.System(x, mdapy.Box(cell), elements=elements.tolist())
            for elements, x, cell in zip(
                file["elements"], file["positions"], file["cells"]
            )
        ]


@pytest.fixture(scope="module")
def train():
    return read("train")


@pytest.fixture(scope="module")
def new():
    return read("new")


@pytest.fixture
def stand_in(monkeypatch):
    """Models as if on the GPU, whose session is that of the processor."""
    monkeypatch.setattr(_trainer, "module", lambda: _core.testing)

    def make(path, precision="double"):
        model = MIRAP(path)
        model.device, model.precision = "cuda", precision
        return model

    return make


def compare(name, model, train, new, tolerance):
    """The active environments of mirap, its grades and its choice."""
    active = ActiveSet.build(train, model)
    assert active.converged and active.elements == ("Cr", "Co", "Ni")
    found = active.grades(new)
    with np.load(FILES / f"{name}.npz") as expected:
        for element, of in active._ActiveSet__of.items():
            assert set(map(tuple, of.source.tolist())) == set(
                map(tuple, expected[element].tolist())
            )
        for key in ("inside", "outside", "frames"):
            np.testing.assert_allclose(
                getattr(found, key), expected[key], rtol=tolerance, atol=tolerance
            )
        assert active.choose(new, 8) == expected["chosen"].tolist()
        assert expected["outside"].any() == (name == "one_message")
    np.testing.assert_array_equal(found.atoms, np.maximum(found.inside, found.outside))
    np.testing.assert_array_equal(
        found.frames, found.atoms.reshape(len(new), -1).max(axis=1)
    )
    return active


@pytest.mark.parametrize("name", KINDS)
def test_as_mirap(stand_in, train, new, name):
    compare(name, stand_in(FILES / f"{name}.txt"), train, new, 1e-6)


@pytest.mark.parametrize("name", KINDS)
def test_on_the_gpu(train, new, name):
    gpu()
    path = FILES / f"{name}.txt"
    active = compare(
        name, MIRAP(path, device="cuda", precision="double"), train, new, 1e-6
    )
    single = ActiveSet.build(train, MIRAP(path, device="cuda"))
    a, b = single.grades(new).frames, active.grades(new).frames
    assert np.abs(a / b - 1).max() < 0.2  # another set may be chosen by rounding


def test_batches_and_memory(stand_in, train, new, monkeypatch):
    """The grades do not depend on the batches, nor the set on what stays in
    memory."""
    model = stand_in(FILES / "experts.txt")
    active = ActiveSet.build(train, model)
    grades = active.grades(new)
    monkeypatch.setattr(_active_set, "_ATOMS", 70)
    np.testing.assert_allclose(active.grades(new).atoms, grades.atoms, rtol=1e-9)
    kept = ActiveSet.build(train, model)
    monkeypatch.setattr(_active_set, "_KEPT", 0)
    again = ActiveSet.build(train, model)
    np.testing.assert_array_equal(again.grades(new).atoms, kept.grades(new).atoms)


def test_frames_of_all_sizes(stand_in, train, new):
    """Frames without atoms, one of another size among them, in their order."""
    active = ActiveSet.build(train, stand_in(FILES / "experts.txt"))
    large = build_crystal("fcc", 3.55, elements="Ni", repeat=(3, 3, 2))
    empty = mdapy.System(np.zeros((0, 3)), mdapy.Box(8.0), elements=[])
    frames = [new[0], empty, large, new[2]]
    found = active.grades(frames)
    alone = [active.grades([frame]) for frame in frames]
    assert found.frames[1] == 0
    np.testing.assert_allclose(
        found.frames, [one.frames[0] for one in alone], rtol=1e-9
    )
    np.testing.assert_allclose(
        found.atoms, np.concatenate([one.atoms for one in alone]), rtol=1e-9
    )
    assert active.grades([empty]).frames.tolist() == [0]


def test_a_random_start(stand_in, train, monkeypatch):
    """An element with more atoms than it begins from draws them: each seed gives
    a set in which every training atom has a grade of about 1 at most."""
    monkeypatch.setattr(_active_set, "_FIRST", 10)
    model = stand_in(FILES / "no_linear.txt")
    sets = [ActiveSet.build(train, model, seed=seed) for seed in (0, 0, 1)]
    sources = [
        [of.source.tolist() for of in one._ActiveSet__of.values()] for one in sets
    ]
    assert sources[0] == sources[1] != sources[2]
    for one in sets:
        assert one.converged and one.grades(train).frames.max() <= 1.01 + 1e-9


def test_a_set_that_did_not_converge(stand_in, train, monkeypatch, tmp_path):
    """It says so, and its file too; the grades of the training atoms tell why."""
    monkeypatch.setattr(_active_set, "_PASSES", 0)
    # no exchanges after the first rows
    monkeypatch.setattr(_active_set._Element, "exchange_above", lambda *_: None)
    model = stand_in(FILES / "no_linear.txt")
    active = ActiveSet.build(train, model)
    largest = active.grades(train).frames.max()
    assert not active.converged and largest > 1.01
    assert active._largest == pytest.approx(largest, rel=1e-9)
    active.save(tmp_path / "active-set.npz")
    assert not ActiveSet.load(tmp_path / "active-set.npz", model).converged


def test_an_element_without_training_atoms(stand_in, train, new):
    """Its grades are infinite, and its frames chosen first."""
    nickel = [f.with_columns(element=["Ni"] * len(f)) for f in train]
    active = ActiveSet.build(nickel, stand_in(FILES / "experts.txt"))
    assert active.elements == ("Ni",) and list(active.ranks) == ["Ni"]
    grades = active.grades([nickel[0], new[0]])
    assert grades.frames[0] <= 1.01 + 1e-9 and np.isinf(grades.frames[1])
    is_nickel = np.asarray(new[0]["element"]) == "Ni"
    np.testing.assert_array_equal(np.isfinite(grades.atoms[32:]), is_nickel)
    assert active.choose([nickel[0], new[0]], 5) == [1]


def test_the_choice(stand_in, train, new):
    active = ActiveSet.build(train, stand_in(FILES / "experts.txt"))
    before = active.grades(new).atoms
    assert active.choose(new, 0) == [] and active.choose(train, 3) == []
    chosen = active.choose(new, len(new))
    assert active.choose(new, 3) == chosen[:3]
    # the last two frames are copies of others: each pair is there once
    assert len({1, 16} & set(chosen)) <= 1 and len({3, 17} & set(chosen)) <= 1
    np.testing.assert_array_equal(active.grades(new).atoms, before)


def test_the_file(stand_in, train, new, tmp_path):
    path = shutil.copy(FILES / "experts.txt", tmp_path / "mirap.txt")
    model = stand_in(path)
    active = ActiveSet.build(train, model)
    active.save(tmp_path / "active-set.npz")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["active-set.npz", "mirap.txt"]
    again = ActiveSet.load(tmp_path / "active-set.npz", model)
    np.testing.assert_array_equal(again.grades(new).atoms, active.grades(new).atoms)
    assert again.ranks == active.ranks and again.converged
    assert again.tolerance == active.tolerance == 1.01
    assert "experts" not in repr(again) and "'Ni': " in repr(again)
    other = stand_in(FILES / "one_message.txt")
    with pytest.raises(InvalidParameter, match="for another model file"):
        ActiveSet.load(tmp_path / "active-set.npz", other)
    with pytest.raises(InvalidParameter, match="is no active set"):
        ActiveSet.load(FILES / "new.npz", model)


def test_what_has_no_grades(stand_in, train, tmp_path):
    with pytest.raises(InvalidParameter, match='device="cuda"'):
        ActiveSet.build(train, MIRAP(FILES / "experts.txt"))
    with pytest.raises(InvalidParameter, match="magnetic model.*mirap extrapolation"):
        ActiveSet.build(train, stand_in(MODELS / "magnetic.txt"))
    with pytest.raises(InvalidParameter, match="trains no models of this kind"):
        ActiveSet.build(train, stand_in(MODELS / "two_messages.txt"))
    nep = NEP(write_nep(tmp_path / "nep.txt", ("Cu", "Ni"), zbl="typewise"))
    with pytest.raises(InvalidParameter, match="of a MIRAP model"):
        ActiveSet.build(train, nep)
    model = stand_in(FILES / "experts.txt")
    with pytest.raises(InvalidParameter, match="there are no frames"):
        ActiveSet.build([], model)
    empty = mdapy.System(np.zeros((0, 3)), mdapy.Box(8.0), elements=[])
    with pytest.raises(InvalidParameter, match="no atoms"):
        ActiveSet.build([empty], model)


def test_mirap_x_has_no_grades(train, tmp_path, monkeypatch):
    """Nor does a session take it for a model without its equivariant layers."""
    path = write_mirap(tmp_path / "x.txt", [8, 6, 4], [3, 2], [16], equivariant={})
    monkeypatch.setattr(_gpu, "cuda", lambda: None)  # it computes nothing here
    model = MIRAP(path, device="cuda")
    with pytest.raises(InvalidParameter, match="MIRAP-X model.*mirap extrapolation"):
        ActiveSet.build(train, model)
    assert model._file_model.equivariant
    assert _core.training.session_model(model._file_model, [0]) is None


def test_the_rows_give_the_energy(train):
    """[h, x] times the last parameters of the element, and its reference."""
    model = MIRAP(MODELS / "tier_s.txt")
    frames = [f.with_columns(element=["Ni"] * len(f)) for f in train[:3]]
    a, numbers = _core.training.session_model(
        model._file_model, [model.elements.index("Ni")]
    )
    shapes = _core.testing.mirap_parameters(a)
    p, at = {}, 0
    for name, shape in shapes:
        size = int(np.prod(shape))
        p[name] = numbers[0][at : at + size].reshape(shape)
        at += size
    slopes = np.concatenate([p["w_out"][0].ravel(), p["lin_w"][0]])
    packed = Frames(frames)
    session = _active_set._mirap_frames.ModelSession
    original = _trainer.module
    _trainer.module = lambda: _core.testing
    try:
        of = session(model, packed)
        for chosen, batch in of.batches([np.arange(3)]):
            rows = of.session.rows().reshape(len(batch["species"]), -1)
            again = of.session.rows().reshape(rows.shape)
    finally:
        _trainer.module = original
    np.testing.assert_array_equal(rows, again)
    energies = np.add.reduceat(rows @ slopes + numbers[1][0], batch["frames"][:-1])
    expected = [model.compute(frames[k]).energy for k in chosen]
    np.testing.assert_allclose(energies, expected, rtol=1e-9)


@pytest.mark.parametrize("shape", [(5, 5), (40, 9), (300, 150)])
def test_elimination(shape):
    """The rows of partial pivoting, one column at a time."""
    a = np.random.default_rng(1).normal(size=shape)
    order, sizes = _active_set._pivots(a)
    rest, left = a.copy(), np.arange(shape[0])
    for k in range(shape[1]):
        p = int(np.argmax(np.abs(rest[:, k])))
        assert order[k] == left[p] and sizes[k] == pytest.approx(abs(rest[p, k]))
        row = rest[p].copy()
        # the row of the pivot leaves, and the first one takes its place
        rest[p], left[p] = rest[0], left[0]
        rest, left = rest[1:], left[1:]
        rest = rest - np.outer(rest[:, k] / row[k], row)


def test_directions_without_rows():
    """What the first rows do not span leaves the subspace; no direction at all is
    an error."""
    of = _active_set._Element("Ni")
    of.basis, of.scale = np.eye(4)[:, :3], np.ones(3)
    x = np.random.default_rng(2).normal(size=(9, 3))
    x[:, 1] = 2 * x[:, 0]
    source = np.stack([np.arange(9), np.arange(9)], axis=1)
    assert of.begin(x, source).sum() == 2 and of.rank == 2
    with pytest.raises(InvalidParameter, match="Ni span no direction"):
        of.begin(np.zeros((9, 2)), source)
    with pytest.raises(InvalidParameter, match="Ni span no direction"):
        _active_set._begin(of, np.zeros((4, 4)), 9, np.zeros((9, 4)), source)


def test_many_exchanges(monkeypatch):
    """The largest volume of many random rows: no coefficient above the tolerance,
    and the inverse and the origins still those of the active rows."""

    def volume(a):  # its logarithm
        return np.log(np.abs(np.diagonal(np.linalg.qr(a)[1]))).sum()

    rng = np.random.default_rng(5)
    rows = rng.normal(size=(4000, 200))
    source = np.stack([np.arange(4000)] * 2, axis=1)
    of = _active_set._Element("Ni")
    of.basis, of.scale = np.eye(200), np.ones(200)
    of.begin(rows[:200], source[:200])
    before = volume(of.active)
    monkeypatch.setattr(_active_set, "_FRESH", 16)
    of.exchange_above(rows.copy(), source.copy(), 1.01)
    assert of.exchanges > 40
    assert volume(of.active) > before
    np.testing.assert_array_equal(rows[of.source[:, 0]], of.active)
    np.testing.assert_allclose(of.active @ of.inverse, np.eye(200), atol=1e-9)
    assert np.abs(rows @ of.inverse).max() <= 1.01 + 1e-9


def rows_of(model, frames):
    """The rows of the atoms of an element, by its name, with their frames and atoms."""
    rows = _active_set._Rows(model, Frames(frames))
    species, b, source = (np.concatenate(x) for x in zip(*rows))
    return {
        str(name): (b[species == t], source[species == t])
        for t, name in enumerate(rows.names)
    }


def volume_of(a):
    """The logarithm of the volume of one or more square matrices. Accelerate of
    macOS sets the flags of a division by zero and others for regular ones, too."""
    with np.errstate(all="ignore"):
        return np.linalg.slogdet(a)[1]


@pytest.mark.parametrize("name", KINDS)
def test_by_brute_force(stand_in, train, new, name):
    """The grade from determinants: the largest factor by which an atom, put in the
    place of one of the active ones, changes the volume that they span; or the part
    of it outside the training atoms, by least squares."""
    model = stand_in(FILES / f"{name}.txt")
    active = ActiveSet.build(train, model)
    found = active.grades(new)
    known, unseen = rows_of(model, train), rows_of(model, new)
    starts = Frames(new).starts
    for element, rank in active.ranks.items():
        b, source = known[element]
        _, sizes, directions = np.linalg.svd(b, full_matrices=False)
        assert rank == (sizes > 1e-4 * sizes[0]).sum()
        directions = directions[:rank] / sizes[:rank, None]
        chosen = {tuple(x) for x in active._ActiveSet__of[element].source.tolist()}
        a = b[[tuple(x) in chosen for x in source.tolist()]] @ directions.T
        assert a.shape == (rank, rank)
        whole = volume_of(a)
        assert np.isfinite(whole)

        def factors(x):  # of the volume, one place after the other
            swapped = np.repeat(a[None], rank, axis=0)
            swapped[np.arange(rank), np.arange(rank)] = x
            return np.exp(volume_of(swapped) - whole)

        def outside(rows):
            fitted = np.linalg.lstsq(directions.T, rows.T, rcond=None)[0]
            return np.linalg.norm(rows - fitted.T @ directions, axis=1)

        # no exchange with a training atom makes the volume much larger
        assert max(factors(x).max() for x in b @ directions.T) <= 1.01 + 1e-6
        rows, places = unseen[element]
        at = starts[places[:, 0]] + places[:, 1]
        largest = [factors(x).max() for x in rows @ directions.T]
        np.testing.assert_allclose(found.inside[at], largest, rtol=1e-6)
        if rank < b.shape[1]:
            # at least a millionth of the size of a row, where nothing is left out
            beyond = max(outside(b).max(), 1e-6 * sizes[0] / len(b) ** 0.5)
            np.testing.assert_allclose(
                found.outside[at], outside(rows) / beyond, rtol=1e-5, atol=1e-6
            )


def test_the_volume_of_every_choice():
    """Of all choices of 3 rows among 14, the one of MaxVol has at least the part of
    the largest volume that its tolerance ensures."""
    rng = np.random.default_rng(3)
    source = np.stack([np.arange(14)] * 2, axis=1)
    for _ in range(20):
        rows = rng.normal(size=(14, 3))
        of = _active_set._Element("Ni")
        of.basis, of.scale = np.eye(3), np.ones(3)
        of.begin(rows, source)
        of.exchange_above(rows.copy(), source.copy(), 1.01)
        volumes = {
            k: abs(np.linalg.det(rows[list(k)]))
            for k in itertools.combinations(range(14), 3)
        }
        chosen = tuple(sorted(of.source[:, 0].tolist()))
        others = [
            volumes[k] for k in volumes if len(set(k) & set(chosen)) == 2
        ]  # one exchange away
        assert max(others) <= 1.01 * volumes[chosen] * (1 + 1e-9)
        # Hadamard: rows of coefficients of at most 1.01
        assert max(volumes.values()) <= (1.01 * 3**0.5) ** 3 * volumes[chosen]
