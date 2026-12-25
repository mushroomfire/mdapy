# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Many frames at once of a MIRAP model: the same as frame by frame. Without a GPU
the session of the processor stands in for that of the GPU."""

from pathlib import Path

import numpy as np
import pytest

import mdapy
from mdapy import _core
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.mlip import _mirap_files, _mirap_frames, _trainer, committee, predict

from mlip.test_frames import Alone
from mlip.test_trainer import Model, gpu

FILES = Path(__file__).parent.parent / "calculators" / "mirap_files"
SMALL = ("plain", "experts", "one_message", "tier_s", "zbl_takeover")
REFUSED = ("two_messages", "per_type_cutoffs")
ELEMENTS = ("Cr", "Co", "Ni")


@pytest.fixture(scope="module")
def frames():
    """Frames of several compositions and sizes with labels: shaken crystals, one
    of a box smaller than the cutoff, one of two elements, one squeezed until its
    atoms feel the ZBL, a slab, a cluster, an atom alone, no atom."""
    rng = np.random.default_rng(6)
    found = []
    for repeat, a, elements in (
        ((2, 2, 2), 3.6, ELEMENTS),
        ((1, 1, 1), 3.5, ELEMENTS),
        ((3, 3, 2), 3.55, ELEMENTS),
        ((2, 2, 1), 3.6, ("Ni", "Cr")),
        ((2, 2, 2), 2.7, ELEMENTS),
        ((2, 2, 2), 3.6, ("Co",)),
    ):
        cell = build_crystal("fcc", a, elements="Ni", repeat=repeat)
        found.append(
            cell.with_columns(
                positions=cell["positions"] + rng.normal(0, 0.07, (len(cell), 3)),
                element=rng.choice(elements, len(cell)),
            )
        )
    first = found[0]
    for pbc in ((True, True, False), (False, False, False)):
        found.append(first.with_box(mdapy.Box(np.eye(3) * 30.0, pbc=pbc)))
    found.append(mdapy.System([[0.0, 0, 0]], mdapy.Box(12.0), elements=["Ni"]))
    labeled = [
        f.with_columns(forces=rng.normal(size=(len(f), 3))).with_info(
            energy=float(rng.normal()), virial=rng.normal(size=(3, 3))
        )
        for f in found
    ]
    return [*labeled, mdapy.System(np.zeros((0, 3)), mdapy.Box(8.0), elements=[])]


def on_the_gpu(monkeypatch, path):
    """The model as if on the GPU, whose session is that of the processor; and
    the number of frames that it computes alone."""
    model = MIRAP(path)
    model.device = "cuda"
    monkeypatch.setattr(_trainer, "module", lambda: _core.testing)
    alone, compute = [], model.compute

    def one(system, *arguments, **options):
        alone.append(len(system))
        return compute(system, *arguments, **options)

    monkeypatch.setattr(model, "compute", one)
    return model, alone


def write_tier(path, tier, elements=ELEMENTS):
    """The file of a tier with random parameters, as the training writes it."""
    model = Model(tier, len(elements))
    of = _trainer._TIERS[tier.rstrip("0")]
    if tier.endswith("0"):
        of = {**of, "experts": 0}
    p = model.split(model.parameters)
    scaling = model.e_ref, model.q_mean, model.q_inv_std
    _mirap_files.write_model(path, elements, of, model.architecture, p, *scaling)
    return path


def same(found, expected, tolerance):
    for name in ("energy", "forces", "virial"):
        a, b = getattr(found, name)[:, 1], getattr(expected, name)[:, 1]
        np.testing.assert_allclose(
            a, b, rtol=0, atol=tolerance * np.nanmax(np.abs(b)), err_msg=name
        )
        np.testing.assert_array_equal(
            getattr(found, name)[:, 0], getattr(expected, name)[:, 0]
        )


@pytest.mark.parametrize("name", [*SMALL, "S", "M0", "L", "XL", "XL0"])
@pytest.mark.parametrize("atoms, largest", [(40, 512), (40, 40), (4096, 512)])
def test_as_frame_by_frame(monkeypatch, tmp_path, frames, name, atoms, largest):
    """In one batch and in several; large frames, and those without atoms, are
    computed alone."""
    path = FILES / f"{name}.txt"
    if name not in SMALL:
        path = write_tier(tmp_path / "mirap.txt", name)
    monkeypatch.setattr(_mirap_frames, "_ATOMS", atoms)
    monkeypatch.setattr(_mirap_frames, "_LARGEST", largest)
    model, alone = on_the_gpu(monkeypatch, path)
    found = predict(frames, model)
    assert alone == [len(f) for f in frames if not 0 < len(f) <= largest]
    same(found, predict(frames, Alone(MIRAP(path))), 1e-10)


def test_one_element_of_many(monkeypatch, tmp_path, frames):
    """The session is of the elements of the frames alone."""
    path = write_tier(tmp_path / "mirap.txt", "S", ("Al", "Ni", "Cr", "Fe", "Co"))
    model, alone = on_the_gpu(monkeypatch, path)
    for some in ([frames[3]] * 2, [frames[5]] * 2, frames[:-1]):
        same(predict(some, model), predict(some, Alone(MIRAP(path))), 1e-10)
    assert alone == []


def test_committee(monkeypatch, tmp_path, frames):
    models = [FILES / "plain.txt", write_tier(tmp_path / "mirap.txt", "S")]
    expected = committee(frames, [MIRAP(path) for path in models])
    found = committee(frames, [on_the_gpu(monkeypatch, path)[0] for path in models])
    np.testing.assert_allclose(found.forces, expected.forces, rtol=1e-8)
    np.testing.assert_allclose(found.energy, expected.energy, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("name", REFUSED)
def test_what_no_session_computes(monkeypatch, frames, name):
    path = FILES / f"{name}.txt"
    model, alone = on_the_gpu(monkeypatch, path)
    assert _core.training.session_model(model._file_model, [0, 1, 2]) is None
    same(predict(frames, model), predict(frames, Alone(MIRAP(path))), 1e-10)
    assert len(alone) == len(frames)


def test_windows_of_the_center(monkeypatch, frames, tmp_path):
    """Takeover windows of a-b other than those of b-a, which mirap never writes."""
    lines = (FILES / "zbl_takeover.txt").read_text().splitlines()
    k = next(k for k, line in enumerate(lines) if line.startswith("takeover "))
    words = lines[k].split()
    words[4] = repr(float(words[4]) + 0.1)  # r_out of the first element with the second
    lines[k] = " ".join(words)
    path = tmp_path / "mirap.txt"
    path.write_text("\n".join(lines) + "\n")
    model, alone = on_the_gpu(monkeypatch, path)
    same(predict(frames, model), predict(frames, Alone(MIRAP(path))), 1e-10)
    assert len(alone) == len(frames)


def test_other_ways_alone(monkeypatch, frames):
    """Frame by frame: on the processor, one frame, without the training part, and
    with a model too large for its kernels."""
    path = FILES / "plain.txt"
    count = len(frames)
    assert _mirap_frames.mirap_results(frames, MIRAP(path)) == [None] * count
    model, _ = on_the_gpu(monkeypatch, path)
    assert _mirap_frames.mirap_results(frames[:1], model) == [None]
    magnetic, _ = on_the_gpu(monkeypatch, FILES / "magnetic.txt")
    assert _mirap_frames.mirap_results(frames, magnetic) == [None] * count

    def missing():
        raise InvalidParameter("built without the training")

    def large(architecture, single):
        raise ValueError("its readout needs 66 KiB")

    monkeypatch.setattr(_trainer, "module", missing)
    assert _mirap_frames.mirap_results(frames, model) == [None] * count
    session = type("Module", (), {"mirap_session": staticmethod(large)})
    monkeypatch.setattr(_trainer, "module", lambda: session)
    assert _mirap_frames.mirap_results(frames, model) == [None] * count


def test_a_full_gpu(monkeypatch, frames):
    """The frames after the batch that finds no memory are computed alone."""
    path = FILES / "plain.txt"
    model, alone = on_the_gpu(monkeypatch, path)
    monkeypatch.setattr(_mirap_frames, "_ATOMS", 40)
    make = _core.testing.mirap_session

    class Full:
        def __init__(self, *arguments):
            self.session, self.loaded = make(*arguments), 0

        def load(self, batch):
            self.loaded += 1
            if self.loaded == 2:
                raise MemoryError("the GPU ran out of memory")
            self.session.load(batch)

        def __getattr__(self, name):
            return getattr(self.session, name)

    module = type("Module", (), {"mirap_session": Full})
    monkeypatch.setattr(_trainer, "module", lambda: module)
    same(predict(frames, model), predict(frames, Alone(MIRAP(path))), 1e-10)
    assert 1 < len(alone) < len(frames)


def test_errors(monkeypatch, frames):
    model, _ = on_the_gpu(monkeypatch, FILES / "plain.txt")
    copper = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 2, 2))
    with pytest.raises(InvalidParameter, match=r"no parameters for \['Cu'\]"):
        predict([frames[0], copper], model)
    bare = mdapy.System([[0.0, 0, 0], [2, 0, 0]], mdapy.Box(12.0))
    with pytest.raises(MissingProperty, match="element column"):
        predict([frames[0], bare], model)


@pytest.mark.parametrize("precision, tolerance", [("mixed", 2e-5), ("double", 1e-10)])
@pytest.mark.parametrize("name", [*SMALL, "S", "M", "L", "XL"])
def test_on_the_gpu(tmp_path, frames, name, precision, tolerance):
    gpu()
    path = FILES / f"{name}.txt"
    if name not in SMALL:
        path = write_tier(tmp_path / "mirap.txt", name)
    model = MIRAP(path, device="cuda", precision=precision)
    found = _mirap_frames.mirap_results(frames, model)
    assert [k for k, one in enumerate(found) if one is None] == [len(frames) - 1]
    same(predict(frames, model), predict(frames, Alone(model)), tolerance)
