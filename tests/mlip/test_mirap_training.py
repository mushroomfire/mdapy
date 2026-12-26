# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The training of MIRAP models: its pieces and a whole training against mirap where
it is installed, the folder, and going on. On the processor in double precision;
with a GPU, on it too."""

import json
import os
import re
import sys
import threading
import time
import tomllib
from types import SimpleNamespace

import numpy as np
import pytest

import mdapy
from mdapy import _core
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.mlip import MIRAPTraining, _ahead, predict, train_mirap
from mdapy.mlip import _mirap_data as data
from mdapy.mlip import _mirap_files as files
from mdapy.mlip import _mirap_settings as settings
from mdapy.mlip import _mirap_training as training

from mlip.test_trainer import gpu, mirap_model

SMALL = {
    "widths": [6, 4, 3],
    "probe_ranks": [2, 2],
    "gram_degrees": [1],
    "diag_degrees": [2],
    "diag_triples": [[2, 2, 2]],
    "neurons": [12, 12],
    "mole_experts": 3,
}
CUTOFFS = {"cutoff_radial": 4.5, "cutoff_angular": 3.8}
MESSAGES = {
    "channels": 6,
    "l_max": 2,
    "widths": [6, 5, 3],
    "probe_ranks": [2, 2],
    "gram_degrees": [1],
    "diag_degrees": [2],
    "diag_triples": [[2, 2, 2]],
    "n_basis": 5,
    "hidden": 8,
}
# MIRAP-X in the one size of its kernels, with fewer and shorter layers
EQUIVARIANT = {
    "l_max": 4,
    "layers": 2,
    "radial_hidden": 16,
    "ffn_mult": 1,
    "cutoff": 3.1,
}


def labeled(count, seed=0):
    """Shaken crystals of Al, Ni and both, with labels at random about pairwise
    ones: enough to compare trainings, no physics."""
    rng = np.random.default_rng(seed)
    kinds = (("fcc", 4.05, "Al"), ("fcc", 3.52, "Ni"), ("l1_2", 3.57, ("Ni", "Al")))
    frames = []
    for k in range(count):
        name, a, elements = kinds[k % 3]
        cell = build_crystal(name, a, elements=elements, repeat=(2, 1, 1 + k % 2))
        box = mdapy.Box(cell.box.matrix @ (np.eye(3) + rng.normal(0, 0.02, (3, 3))))
        cell = cell.with_box(box, scale_positions=True)
        n = len(cell)
        cell = cell.with_columns(
            positions=cell["positions"] + rng.normal(0, 0.05, (n, 3)),
            forces=rng.normal(0, 0.3, (n, 3)),
        )
        nickel = (cell["element"].astype(str) == "Ni").sum()
        virial = rng.normal(0, 1, (3, 3))
        frames.append(
            cell.with_info(
                energy=-3.7 * n - 2.0 * nickel + rng.normal(0, 0.1),
                virial=virial + virial.T,
            )
        )
    return frames


def in_single_precision(frames):
    """The frames with numbers that single precision holds too, as mirap keeps
    them: multiples of 1/256."""

    def coarse(x):
        return np.round(np.asarray(x) * 256) / 256

    found = []
    for frame in frames:
        frame = frame.with_box(mdapy.Box(coarse(frame.box.matrix)))
        frame = frame.with_columns(
            positions=coarse(frame["positions"]), forces=coarse(frame["forces"])
        )
        found.append(frame.with_info(virial=coarse(frame.info["virial"])))
    return found


@pytest.fixture(scope="module")
def frames():
    return labeled(72)


@pytest.fixture(params=["processor", "gpu"])
def compute(request, monkeypatch):
    """train_mirap in double precision on either."""
    module = _core.testing if request.param == "processor" else gpu()
    monkeypatch.setattr(training, "_backend", lambda: (module, False, "a test"))
    return module


def train(folder, frames, valid=0.1, **options):
    given = options.pop("settings", {})
    given = {
        "model": {**SMALL, **given.get("model", {})},
        "train": given.get("train", {}),
    }
    options = {"epochs": 2, "batch_size": 7, **CUTOFFS, "log": False, **options}
    return train_mirap(folder, frames, valid, settings=given, **options)


def test_split_as_mirap():
    pytest.importorskip("mirap")
    from mirap.common.data import stratified_split_indices

    frames = labeled(90) + [
        build_crystal("bcc", 2.87, elements="Fe") for _ in range(30)
    ]
    metas = [(len(f), f["element"].astype(str).tolist()) for f in frames]
    for seed in (0, 5):
        for share, part in ((0.1, 120), (0.3, 120), (0.1, 30), (0.4, 12)):
            train, valid, _ = stratified_split_indices(metas[-part:], share, seed)
            found = data.split(data.FrameSet(frames[-part:], "train"), share, seed)
            assert found[0].tolist() == train and found[1].tolist() == valid
    with pytest.raises(InvalidParameter, match="leaves none"):
        data.split(data.FrameSet(frames[:1], "train"), 0.5, 0)


def test_batches_as_mirap(frames):
    pytest.importorskip("mirap")
    from mirap.arraydata import ArrayStore

    of = data.FrameSet(frames, "train")
    store = SimpleNamespace(natoms_all=of.sizes)
    order = np.random.default_rng(1).permutation(of.count)
    for size, atoms in ((7, 0), (8, 50), (8, 333), (8, 10**6)):
        found = of.batches(order, size, atoms)
        expected = ArrayStore._cut(store, order, atoms, 0 if atoms else size)
        assert [f.tolist() for f in found] == [e.tolist() for e in expected]


def test_pairs_of_frames(frames):
    """Against the neighbor lists of the frames, and the batch of some of them."""
    of = data.FrameSet(frames[:8], "train")
    of.find_neighbors(["Al", "Ni"], 4.5, 3.8, False)

    def rows(j, vectors):
        return sorted(map(tuple, np.column_stack([j, np.round(vectors, 9)])))

    for k, frame in enumerate(frames[:8]):
        near = mdapy.NeighborList.build(frame, 4.5)
        for i in range(len(frame)):
            at = of.frames[k] + i
            mine = slice(of.offsets[at], of.offsets[at + 1])
            j = near.j[near.offsets[i] : near.offsets[i + 1]]
            d = near.vectors[near.offsets[i] : near.offsets[i + 1]]
            assert rows(of.neighbors[mine], of.vectors[mine]) == rows(j, d)
    chosen, batch = of.batch(np.array([6, 1, 0, 3]))
    kinds = of.composition[chosen]
    assert (np.diff(kinds) != 0).sum() == len(set(kinds)) - 1  # none apart
    assert sorted(chosen) == [0, 1, 3, 6]
    np.testing.assert_array_equal(batch["energy"], of.energy[chosen])
    np.testing.assert_array_equal(batch["forces"], of.forces[batch["atoms"]])
    r = np.linalg.norm(batch["vectors"], axis=1)
    slots = batch["slots"]
    for i, first in enumerate(batch["first"][:-1:slots]):
        for s in range(slots):
            at = i * slots + s
            first, near, last = (
                batch["first"][at],
                batch["near"][at],
                batch["first"][at + 1],
            )
            assert (r[first:near] < 3.8).all() and (r[near:last] >= 3.8).all()
            assert len(set(batch["species"][batch["neighbors"][first:last]])) <= 1


def test_labels(frames):
    """What a frame lacks, the stress for the virial, the weight, and what is no
    label."""
    a, b, c = frames[:3]
    stress = -b.info["virial"] / b.box.volume * mdapy.units.EV_PER_A3_TO_GPA
    b = mdapy.System(table=b.table, box=b.box, info={"stress": stress, "weight": 2.5})
    c = c.drop("forces")
    of = data.FrameSet([a, b, c], "train")
    np.testing.assert_allclose(
        of.virial[1], frames[1].info["virial"].ravel(), rtol=1e-12
    )
    assert of.weight.tolist() == [1.0, 2.5, 1.0]
    assert of.has_energy.tolist() == [1, 0, 1] and of.has_virial.all()
    assert np.add.reduceat(of.has_forces, of.frames[:-1]).tolist() == [
        len(a),
        len(b),
        0,
    ]
    for name, value in (
        ("weight", 0.0),
        ("energy", np.nan),
        ("virial", np.ones(6)),
        ("virial", "none"),
        ("energy", np.ones(1)),
    ):
        with pytest.raises(InvalidParameter, match=f"train frame 1: .*{name}"):
            data.FrameSet([a, b.with_info(**{name: value})], "train")
    for wrong, match in ((3, "not int"), ([], "no frames"), ([1], "not int")):
        with pytest.raises(InvalidParameter, match=match):
            data.read_frames(wrong, "train")
    with pytest.raises(InvalidParameter, match="no atoms or no elements"):
        data.read_frames([a.drop("element")], "train")


def test_file_as_systems(frames, tmp_path):
    """A set from files is that of their Systems, and so are some of its frames."""
    mdapy.io.write(tmp_path / "part.1.xyz", frames[:5])
    mdapy.io.write(tmp_path / "part.2.xyz.gz", frames[5:9])
    mdapy.io.write(tmp_path / "part.1.mdapy", frames[:5])
    for name in ("part.1.xyz", "part.*.xyz*", "part.1.mdapy"):
        systems = list(mdapy.io.read_trajectory(tmp_path / name))
        of = data.FrameSet(tmp_path / name, "train")
        assert of.count == len(systems)
        assert of.fingerprint() == data.FrameSet(systems, "train").fingerprint()
    of = data.FrameSet(frames, "train")
    chosen = np.array([7, 2, 30])
    expected = data.FrameSet([frames[k] for k in chosen], "train")
    assert of.take(chosen).fingerprint() == expected.fingerprint()
    assert of.take(chosen[:0]).count == 0
    (tmp_path / "none.xyz").write_text("")
    with pytest.raises(InvalidParameter, match="train has no frames"):
        data.FrameSet(tmp_path / "none.xyz", "train")


def test_energy_references(frames):
    """Shifts of the energies of the elements are found again."""
    of = data.FrameSet(frames, "train")
    of.find_neighbors(["Al", "Ni"], 4.5, 3.8, True)
    true = np.array([1.5, -0.25])
    of.energy = of.counts @ true
    np.testing.assert_allclose(data.energy_references(of), true, rtol=1e-4)
    wrong = of.energy + of.counts @ np.array([0.3, 0.1])
    shift = data.EnergyShift(of)
    for chosen in of.batches(np.arange(of.count), 7, 0):
        shift.add(chosen, wrong[chosen])
    np.testing.assert_allclose(shift.solve(), [0.3, 0.1], rtol=1e-6)
    wrong[3] += 100.0  # which the least absolute error leaves alone
    np.testing.assert_allclose(data.last_shift(of, wrong), [0.3, 0.1], atol=2e-4)
    of.has_energy[:] = 0
    for none in (data.energy_references(of), data.EnergyShift(of).solve()):
        assert not none.any()
    assert not data.last_shift(of, wrong).any()


@pytest.mark.filterwarnings("ignore")  # files that mirap leaves open
@pytest.mark.parametrize(
    "batch_atoms, stage2, layers",
    [
        (0, 0.0, None),
        (0, 0.6, None),
        (60, 0.0, None),
        (60, 0.6, None),
        (0, 0.6, {"mp": MESSAGES}),
        (60, 0.0, {"mp": MESSAGES}),
        (0, 0.6, {"xnet": EQUIVARIANT}),
        (0, 0.0, {"mp": MESSAGES, "zbl_takeover": "auto"}),
        (0, 0.0, {"zbl_takeover": [1.0, 1.3]}),
    ],
)
def test_training_as_mirap(
    compute, frames, tmp_path, monkeypatch, batch_atoms, stage2, layers
):
    """A whole training from the same first parameters: the model, the errors of
    each epoch and those of the end."""
    pytest.importorskip("mirap")
    if "xnet" in (layers or {}) and compute is _core.testing:
        pytest.skip("X runs on the GPU alone")
    import mirap.model
    import mirap.train
    import torch
    from mirap.export import export_mirap
    from mirap.model import MIRAPConfig, MIRAPModel
    from mirap.train import TrainConfig
    from mirap.train import train as their_train

    def write(final, folder):
        """The model as a file of X too, where mirap writes another kind."""
        export_mirap(
            mirap.train.load_model(final, dtype=torch.float64), f"{folder}/mirap.txt"
        )
        return "mirap.txt", []

    if "xnet" in (layers or {}):
        monkeypatch.setattr(mirap.train, "write_lammps_model", write)
    mdapy.io.write(tmp_path / "train.xyz", in_single_precision(frames))
    # what both read: the file holds fewer digits
    frames = list(mdapy.io.read_trajectory(tmp_path / "train.xyz"))
    mdapy.io.write(tmp_path / "test.xyz", frames[:5])
    monkeypatch.setattr(torch.Tensor, "float", torch.Tensor.double)
    # the messages are scaled by a part of the frames, the same in both
    monkeypatch.setattr(mirap.model, "MP_CALIB_ATOMS", 100)
    monkeypatch.setattr(training, "_MESSAGE_ATOMS", 100)
    recipe = {"epochs": 3, "stage2_start": stage2, "warmup_epochs": 0.5}
    start = {}
    draw = MIRAPModel.__init__

    def keep(self, *args, **kwargs):
        draw(self, *args, **kwargs)
        for name, scale in self.named_buffers():
            if "gram_scale" in name:
                scale[scale > 1] = 2**0.5

    # of the model that is trained: mirap makes others before
    def calibrate(self, batches):
        for name, p in self.named_parameters():
            start[name] = p.detach().numpy().copy()
        measure(self, batches)

    measure = MIRAPModel.calibrate
    monkeypatch.setattr(MIRAPModel, "calibrate", calibrate)
    monkeypatch.setattr(MIRAPModel, "__init__", keep)
    their_train(
        MIRAPConfig.from_dict(
            {
                "type_names": ["Al", "Ni"],
                **CUTOFFS,
                "preset": "S",
                **SMALL,
                **(layers or {}),
            }
        ),
        TrainConfig(
            train_xyz=str(tmp_path / "train.xyz"),
            test_xyz=str(tmp_path / "test.xyz"),
            valid_ratio=0.2,
            batch_size=7,
            batch_atoms=batch_atoms or None,
            dtype="float64",
            device="cpu",
            out_dir=str(tmp_path / "theirs"),
            md_envelope=False,
            **recipe,
        ),
        log=lambda *_: None,
    )
    monkeypatch.setattr(
        training,
        "_start_values",
        lambda shapes, seed: np.concatenate(
            [start[name].ravel() for name, _ in shapes]
        ),
    )
    epochs = recipe.pop("epochs")
    found = train(
        tmp_path / "ours",
        tmp_path / "train.xyz",
        0.2,
        test=tmp_path / "test.xyz",
        preset="S",
        epochs=epochs,
        batch_atoms=batch_atoms or None,
        settings={"train": recipe, "model": dict(layers or {})},
    )
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    a = json.loads((ours / "result.json").read_text())
    b = json.loads((theirs / "result.json").read_text())
    for key in ("finished", "epoch", "epochs", "stopped", "frames", "atoms", "units"):
        assert a[key] == b[key], key
    for name, errors in b["errors"].items():
        assert a["errors"][name] == pytest.approx(errors, rel=1e-7), name
    assert found.errors["valid"]["energy_mae"] == pytest.approx(
        1e-3 * b["errors"]["valid"]["E_mae"], rel=1e-7
    )
    rows = [np.loadtxt(folder / "loss.out")[:, :-1] for folder in (ours, theirs)]
    np.testing.assert_allclose(*rows, rtol=1e-4)
    texts = [(folder / "mirap.txt").read_text().split() for folder in (ours, theirs)]
    assert len(texts[0]) == len(texts[1])
    numbers = []
    for x, y in zip(*texts):
        try:
            numbers.append((float(x), float(y)))
        except ValueError:
            assert x == y
    x, y = np.array(numbers).T
    np.testing.assert_allclose(x, y, rtol=1e-7, atol=1e-9)


def test_references_without_energies(monkeypatch, tmp_path, capsys):
    """Forces and virials alone train, and leave the energy references."""
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    frames = [f.with_info(energy=None) for f in labeled(12)]
    train(tmp_path, frames, 0.2, epochs=1, log=True)
    assert "references unchanged: no training frame" in capsys.readouterr().out


@pytest.mark.parametrize("mp", [None, MESSAGES])
def test_model_file_and_folder(compute, frames, tmp_path, capsys, mp):
    """The model computes what the training told of it, and the input is one of
    mirap and of the same training."""
    given = {"test": frames[:4], "log": True, "settings": {"model": {"mp": mp}}}
    found = train(tmp_path / "a", frames, **given)
    assert isinstance(found, MIRAPTraining) and found.finished
    assert found.elements == ("Al", "Ni")
    assert sum(found.frames[k] for k in ("train", "valid")) == len(frames)
    r = predict(frames[:4], MIRAP(found.model))
    energy = np.abs(r.energy[:, 1] - r.energy[:, 0]).mean()
    assert energy == pytest.approx(found.errors["test"]["energy_mae"], rel=1e-6)
    assert r.rmse()["forces"] == pytest.approx(
        found.errors["test"]["forces_rmse"], rel=1e-6
    )
    assert {type(x) for x in found.errors["test"].values()} == {float}
    assert found.table["epoch"].to_list() == [1, 2]
    assert found.table["valid_stress_mae"].is_finite().all()
    printed = capsys.readouterr().out
    assert printed == (tmp_path / "a" / "train.log").read_text(encoding="utf-8")
    assert "valid_F" in printed and found.model in printed
    count = found.frames["train"]
    assert f"refit (L1) on all {count:,} training frames" in printed
    assert re.search(
        r"change: median \d+\.\d\d meV, largest \d+\.\d meV \((Al|Ni), in \d+ frames\)",
        printed,
    )
    assert ("a message layer · widths [6, 5, 3]" in printed) == (mp is not None)
    again = train(tmp_path / "a", frames, **given)
    assert "has ended" in capsys.readouterr().out
    assert again.table.equals(found.table)
    for name, errors in found.errors.items():
        assert again.errors[name] == pytest.approx(errors, rel=1e-12)

    with open(tmp_path / "a" / "input.toml", "rb") as file:
        tables = tomllib.load(file)
    if compute is _core.testing:
        same = train_mirap(tmp_path / "b", frames, settings={
            "model": tables["model"],
            "train": {k: v for k, v in tables["train"].items() if k != "valid_ratio"},
        }, log=False)  # fmt: skip
        assert same.errors["valid"] == found.errors["valid"]
    mirap = pytest.importorskip("mirap.model")
    mirap.MIRAPConfig.from_dict(tables["model"]).validate()
    from mirap.train import TrainConfig

    assert TrainConfig.from_dict(tables["train"]).epochs == 2


def test_numbers_of_numpy(compute, frames, tmp_path):
    """They train, are written and go on as those of Python: in the checkpoint, in
    input.toml, and where one call has them and the next has not."""

    def options(real, single, whole, **others):
        return {
            "valid": real(0.125),
            "epochs": whole(3),
            "batch_size": whole(7),
            "lr": real(3e-3),
            "lr_min": single(0.0),
            "seed": whole(1),
            "elements": ["Al", "Ni"],
            "cutoff_radial": single(4.5),
            "cutoff_angular": real(3.75),
            "settings": {
                "model": {
                    "widths": [whole(w) for w in SMALL["widths"]],
                    "mole_experts": whole(3),
                    "zbl": whole(2),
                    "zbl_typewise_factor": real(0.7),
                    "zbl_pairs": {"Al-Ni": [real(0.5), whole(1)]},
                },
                "train": {
                    "accumulate": whole(2),
                    "lambda_e": single(20.0),
                    "warmup_epochs": whole(1),
                    "checkpoint_every": whole(1),
                    "valid_max_frames": whole(0),
                },
            },
            **others,
        }

    numpy = np.float64, np.float32, np.int64
    python = float, float, int
    whole = train(tmp_path / "whole", frames, **options(*python))
    folder = tmp_path / "parts"
    part = train(folder, frames, **options(*numpy, max_hours=np.float32(1e-9)))
    assert not part.finished and part.table.height == 1
    tables = [
        tomllib.loads((tmp_path / name / "input.toml").read_text(encoding="utf-8"))
        for name in ("parts", "whole")
    ]
    assert tables[0]["train"].pop("max_hours") == float(np.float32(1e-9))
    for table in tables:
        table["train"].pop("max_hours", None)
        table["train"].pop("out_dir")
    assert tables[0] == tables[1]
    assert tables[0]["model"]["zbl"] == 2
    assert tables[0]["model"]["zbl_pairs"] == {"Al-Ni": [0.5, 1]}
    assert tables[0]["train"]["accumulate"] == 2
    # one epoch more with the numbers of numpy, the last with those of Python
    part = train(folder, frames, **options(*numpy, max_hours=np.float64(1e-9)))
    assert not part.finished and part.table.height == 2
    end = train(folder, frames, **options(*python))
    assert end.finished and end.table.height == 3
    limit = 0 if compute is _core.testing else 1e-6
    for name, errors in whole.errors.items():
        assert end.errors[name] == pytest.approx(errors, rel=limit, abs=0)


def test_messages_go_on(compute, frames, tmp_path):
    """A model with messages goes on with their scaling."""
    given = {"epochs": 2, "settings": {"model": {"mp": MESSAGES}}}
    whole = train(tmp_path / "whole", frames, **given)
    part = train(tmp_path / "parts", frames, max_hours=1e-9, **given)
    assert not part.finished
    end = train(tmp_path / "parts", frames, **given)
    limit = 0 if compute is _core.testing else 1e-6
    for name, errors in whole.errors.items():
        assert end.errors[name] == pytest.approx(errors, rel=limit, abs=0)


@pytest.mark.parametrize(
    "keys",
    [
        {"preset": "X", "xnet": {"cutoff": 3.5}},
        {"preset": "XL"},
        {"preset": "S", "zbl_pairs": {"Ni-Al": [0.5, 1.1]}},
    ],
)
def test_input_written_and_read(tmp_path, keys):
    """The settings of a training, tables within tables too, are an input again."""
    model = {"type_names": ["Al", "Ni"], **CUTOFFS, **keys}
    full, table, _ = settings.resolve({}, {}, {"model": model})
    path = tmp_path / "input.toml"
    files.write_input(path, {"model": full, "train": table})
    read = tomllib.loads(path.read_text(encoding="utf-8"))
    assert settings.resolve({}, {}, read)[:2] == (full, table)
    mirap = pytest.importorskip("mirap.model")
    mirap.MIRAPConfig.from_dict(read["model"]).validate()


@pytest.mark.parametrize("tier", ["S", "XL", "X"])
def test_file_as_mirap(tmp_path, tier):
    """The file of a model, without a GPU for MIRAP-X too: that of mirap's export
    of the same parameters."""
    model, theirs, _ = mirap_model(tier, 3)
    from mirap.export import export_mirap

    export_mirap(theirs, str(tmp_path / "theirs.txt"))
    files.write_model(
        tmp_path / "ours.txt",
        ["Al", "Ni", "Zr"],
        training._trainer._TIERS[tier],
        model.architecture,
        model.split(model.parameters),
        *(model.e_ref, model.q_mean, model.q_inv_std),
    )
    found, expected = (
        (tmp_path / name).read_text(encoding="utf-8").splitlines()
        for name in ("ours.txt", "theirs.txt")
    )
    assert len(found) == len(expected)
    for line, their in zip(found, expected):
        assert numbers_and_words(line) == pytest.approx(
            numbers_and_words(their), rel=1e-10, abs=1e-14
        )


def numbers_and_words(line):
    """The numbers of a line, by their place; a word is the key of its place."""
    held = {}
    for place, word in enumerate(line.split()):
        try:
            held[place] = float(word)
        except ValueError:
            held[f"{place} {word}"] = 0.0
    return held


def test_equivariant_model(frames, tmp_path, monkeypatch, capsys):
    """A MIRAP-X that was stopped and went on: its file computes what the training
    told of it."""
    monkeypatch.setattr(training, "_backend", lambda: (gpu(), False, "a test"))
    given = {
        "settings": {"model": {"xnet": EQUIVARIANT}},
        "test": frames[:4],
        "epochs": 2,
    }
    whole = train(tmp_path / "whole", frames, log=True, **given)
    assert "MIRAP-X: 2 layers of 64 channels to degree 4" in capsys.readouterr().out
    token = mdapy.CancelToken()
    with pytest.raises(Cancelled):
        train(
            tmp_path / "parts",
            frames,
            progress=lambda done, _: token.cancel() if done == 13 else None,
            cancel=token,
            **given,
        )
    found = train(tmp_path / "parts", frames, **given)
    for name, errors in whole.errors.items():
        assert found.errors[name] == pytest.approx(errors, rel=1e-6)
    with open(found.model, "rb") as file:
        assert file.readline() == b"mirap 6\n"
    r = predict(frames[:4], MIRAP(found.model, device="cuda", precision="double"))
    energy = np.abs(r.energy[:, 1] - r.energy[:, 0]).mean()
    assert energy == pytest.approx(found.errors["test"]["energy_mae"], rel=1e-6)
    assert r.rmse()["forces"] == pytest.approx(
        found.errors["test"]["forces_rmse"], rel=1e-6
    )


def test_goes_on(compute, frames, tmp_path):
    """A training that was cancelled goes on to the same end; one that max_hours
    ended says so."""
    whole = train(tmp_path / "whole", frames, epochs=3, max_hours=10)
    token = mdapy.CancelToken()

    def stop(done, total):
        assert 0 < done <= total == 3 * 10
        if done == 14:
            token.cancel()

    with pytest.raises(Cancelled):
        train(tmp_path / "parts", frames, epochs=3, progress=stop, cancel=token)
    assert not (tmp_path / "parts" / "result.json").exists()
    part = train(tmp_path / "parts", frames, epochs=3, max_hours=1e-9)
    assert not part.finished and part.table.height == 2
    assert "same call goes on" in (tmp_path / "parts" / "train.log").read_text("utf-8")
    end = train(tmp_path / "parts", frames, epochs=3)
    limit = 0 if compute is _core.testing else 1e-6
    assert end.finished and end.table.height == 3
    for name, errors in whole.errors.items():
        assert end.errors[name] == pytest.approx(errors, rel=limit, abs=0)
    # ended, but without its result
    (tmp_path / "parts" / "result.json").unlink()
    end = train(tmp_path / "parts", frames, epochs=3)
    assert end.errors["valid"] == pytest.approx(whole.errors["valid"], rel=1e-6)

    for options, match in (
        ({"epochs": 4}, "epochs = 3, not 4 .*cosine"),
        ({"epochs": 3, "lr": 1e-3}, "lr = 0.004, not 0.001"),
        ({"epochs": 3, "cutoff_radial": 5.0}, "cutoff_radial = 4.5, not 5.0"),
        ({"epochs": 3, "test": frames[:1]}, "other test frames"),
    ):
        with pytest.raises(InvalidParameter, match=match):
            train(tmp_path / "parts", frames, **options)
    with pytest.raises(InvalidParameter, match="other train frames"):
        train(tmp_path / "parts", frames[1:], epochs=3)


def test_a_folder_with_a_part_of_its_files(compute, frames, tmp_path, monkeypatch):
    """What a training that is killed leaves goes on or starts again; one without
    its checkpoint is left alone."""
    limit = 0 if compute is _core.testing else 1e-6
    models = {}

    def watch(done, total):  # the model after the checkpoint of epoch 1
        if done == 20:
            path, end = tmp_path / "whole" / "mirap.txt", time.monotonic() + 30
            while not path.exists() and time.monotonic() < end:
                time.sleep(0.01)  # another thread writes it
            models["whole"] = path.read_text()

    whole = train(tmp_path / "whole", frames, progress=watch)
    folder = tmp_path / "killed"

    def killed(*_):
        raise KeyboardInterrupt

    def go_on(limit):
        end = train(folder, frames)
        assert end.finished
        for name, errors in whole.errors.items():
            assert end.errors[name] == pytest.approx(errors, rel=limit, abs=0)

    def names():
        return {path.name for path in folder.iterdir()}

    # in the first epoch, then between its errors and its checkpoint
    with pytest.raises(KeyboardInterrupt):
        train(folder, frames, progress=killed)
    assert names() == {"input.toml", "train.log", "loss.out"}
    with monkeypatch.context() as patch:
        patch.setattr(training._Training, "_Training__save", killed)
        with pytest.raises(KeyboardInterrupt):
            train(folder, frames)
    assert names() == {"input.toml", "train.log", "loss.out"}
    assert len(np.loadtxt(folder / "loss.out", ndmin=2)) == 1
    # between the checkpoint and the model, which is missing, then an older one
    with monkeypatch.context() as patch:
        patch.setattr(training._files, "write_model", killed)
        with pytest.raises(KeyboardInterrupt):
            train(folder, frames)
    assert "training.npz" in names() and "mirap.txt" not in names()

    for left in (None, "older"):
        if left:
            (folder / "mirap.txt").write_text(left)

        def look(done, total):
            models["killed"] = (folder / "mirap.txt").read_text()
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            train(folder, frames, progress=look)
        assert models["killed"].startswith("mirap 4")
        if compute is _core.testing:
            assert models["killed"] == models["whole"]
    go_on(limit)

    # ended: the model lost, the result lost, the checkpoint lost; the end done
    # again computes energies that it shifted before
    last = (folder / "mirap.txt").read_text()
    for name in ("mirap.txt", "result.json"):
        (folder / name).unlink()
        go_on(limit or 1e-12)
        if compute is _core.testing:
            assert (folder / "mirap.txt").read_text() == last
    (folder / "training.npz").unlink()
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    with pytest.raises(
        InvalidParameter, match="mirap.txt, but training.npz is missing"
    ):
        train(folder, frames)
    assert before == {path.name: path.read_bytes() for path in folder.iterdir()}
    (folder / "mirap.txt").unlink()
    with pytest.raises(InvalidParameter, match="result.json, but training.npz is miss"):
        train(folder, frames)


def test_checkpoints_one_after_the_other(compute, frames, tmp_path, monkeypatch):
    """The training goes on while its checkpoint is written, never two at once; one
    that cannot be written ends the training."""
    write, busy, seen = training.np.savez, threading.Lock(), []

    def slow(file, **arrays):
        assert busy.acquire(blocking=False)
        seen.append(json.loads(str(arrays["state"]))["epoch"])
        time.sleep(0.2)
        write(file, **arrays)
        busy.release()

    monkeypatch.setattr(training.np, "savez", slow)
    train(tmp_path / "a", frames[:20], epochs=4)
    # the last again, with the final references of the energy
    assert seen == [1, 2, 3, 4, 4]
    with np.load(tmp_path / "a" / "training.npz") as last:
        assert json.loads(str(last["state"]))["epoch"] == 4

    def full(*_, **__):
        raise OSError("no space left")

    monkeypatch.setattr(training.np, "savez", full)
    with pytest.raises(OSError, match="no space left"):
        train(tmp_path / "b", frames[:20], epochs=4)
    assert not (tmp_path / "b" / "training.npz").exists()


def test_single_precision_on_the_gpu(frames, tmp_path, monkeypatch):
    """As a user calls it, against double precision on the processor."""
    gpu()
    found = train(tmp_path / "gpu", frames)
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    exact = train(tmp_path / "processor", frames)
    for name, errors in exact.errors.items():
        assert found.errors[name] == pytest.approx(errors, rel=1e-3), name
    assert "float32" in (tmp_path / "gpu" / "train.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("messages", [False, True])
def test_equal_trainings_on_the_gpu(frames, tmp_path, messages):
    """As a user calls it: a second training of the same input, and one stopped
    after each epoch, end with the same bits."""
    gpu()
    given = {"epochs": 4, "batch_size": 5}
    if messages:
        given["settings"] = {"model": {"mp": MESSAGES}}
    for name in ("one", "two"):
        train(tmp_path / name, frames, **given)
    for _ in range(3):
        part = train(tmp_path / "parts", frames, max_hours=1e-9, **given)
        assert not part.finished
    assert train(tmp_path / "parts", frames, **given).finished

    def end(name):
        with np.load(tmp_path / name / "training.npz") as file:
            arrays = {key: file[key] for key in file.files if key != "state"}
        seconds = training._COLUMNS.index("seconds")
        arrays["history"] = np.delete(arrays["history"], seconds, axis=1)
        return arrays, (tmp_path / name / "mirap.txt").read_bytes()

    expected, model = end("one")
    for name in ("two", "parts"):
        arrays, text = end(name)
        assert arrays.keys() == expected.keys()
        for key, values in arrays.items():
            np.testing.assert_array_equal(values, expected[key], err_msg=key)
        assert text == model, name


def test_rare_settings(compute, frames, tmp_path, monkeypatch):
    """Errors and checkpoints not after each epoch, a sample of the frames for the
    errors, lines within an epoch, and a net without experts and ZBL."""
    found = train(
        tmp_path, frames[:40], frames[40:], epochs=3,
        settings={
            "model": {"mole_experts": False, "zbl": False},
            "train": {"eval_every": 2, "checkpoint_every": 2, "valid_max_frames": 9,
                      "log_every": 4, "device": "cpu", "compile": True},
        },
    )  # fmt: skip
    assert found.table["epoch"].to_list() == [2, 3]
    log = (tmp_path / "train.log").read_text(encoding="utf-8")
    assert log.count("atoms/s") == 18 // 4 and "ZBL off" in log
    text = (tmp_path / "mirap.txt").read_text()
    assert "\nzbl" not in text and "\ngate" not in text
    errors = predict(frames[40:], MIRAP(found.model)).rmse()
    sample = np.random.default_rng(0).choice(np.arange(32), 9, replace=False)
    some = predict([frames[40 + k] for k in sorted(sample)], MIRAP(found.model)).rmse()
    assert found.errors["valid"]["forces_rmse"] == pytest.approx(
        some["forces"], rel=1e-6
    )
    assert some["forces"] != errors["forces"]


def test_not_finite(compute, frames, tmp_path, monkeypatch):
    """The error names the last checkpoint where there is one."""
    rate = training._trainer.learning_rate
    for epoch in (1, 2):
        begin = 10 * (epoch - 1)
        monkeypatch.setattr(
            training._trainer,
            "learning_rate",
            lambda step, *a, begin=begin: 1e300 if step >= begin else rate(step, *a),
        )
        with pytest.raises(
            CalculationFailed, match=f"finite in epoch {epoch}"
        ) as error:
            train(tmp_path / str(epoch), frames, epochs=3)
        assert ("last checkpoint" in str(error.value)) == (epoch == 2)
        assert (tmp_path / str(epoch) / "training.npz").exists() == (epoch == 2)


@pytest.mark.parametrize(
    "said, advice",
    [
        ("the GPU ran out of memory: 9.0 MiB were asked for", True),
        ("Unable to allocate 9 MiB", False),
    ],
)
def test_memory_of_the_gpu_gets_advice(frames, tmp_path, monkeypatch, said, advice):
    def full(_):
        raise MemoryError(said)

    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    monkeypatch.setattr(training._Training, "run", full)
    with pytest.raises(MemoryError) as caught:
        train(tmp_path, frames[:20])
    more = ". Steps of fewer atoms take less: a smaller batch_size or batch_atoms"
    assert str(caught.value) == said + more * advice


def test_max_hours_from_the_call(frames, tmp_path, monkeypatch):
    """The time before the first epoch counts."""
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    late, find = [0.0], data.FrameSet.find_neighbors

    def slow(self, *args):
        late[0] = 7200.0
        find(self, *args)

    monkeypatch.setattr(data.FrameSet, "find_neighbors", slow)
    clock = SimpleNamespace(
        strftime=time.strftime,
        monotonic=lambda: time.monotonic() + late[0],
        perf_counter=time.perf_counter,
    )
    monkeypatch.setattr(training, "time", clock)
    found = train(tmp_path / "a", frames[:20], epochs=3, max_hours=1.9)
    assert not found.finished and found.table.height == 1
    late[0] = 0.0
    assert train(tmp_path / "b", frames[:20], epochs=3, max_hours=2.1).finished


def test_start_values():
    shapes = [("w_rad", (9, 400)), ("w_hidden.0", (3, 50, 200)), ("gamma_rad", (2, 4)),
              ("readout.probe.1", (6, 3)), ("u_ang", (3, 90, 4)), ("mole_w1", (16, 300)),
              ("type_emb", (40, 32)), ("mp.w_h1", (25, 200)), ("mp.w_h2", (64, 99)),
              ("mp.type_emb_h", (40, 64)), ("mp.w_mp", (4, 900)),
              ("mp.readout.probe.1", (6, 3)), ("mp.readout.mix.1", (6, 6)),
              ]  # fmt: skip
    flat, at, p = training._start_values(shapes, 0), 0, {}
    for name, shape in shapes:
        p[name] = flat[at : at + np.prod(shape)].reshape(shape)
        at += np.prod(shape)
    assert at == len(flat)
    assert not p["gamma_rad"].any() and not p["mp.readout.mix.1"].any()
    for probe in (p["readout.probe.1"], p["mp.readout.probe.1"]):
        np.testing.assert_allclose(probe.T @ probe, np.eye(3), atol=1e-14)
    np.testing.assert_array_equal(p["w_hidden.0"][0], p["w_hidden.0"][2])
    for name, scale in (("w_rad", 1 / 3), ("w_hidden.0", 50**-0.5), ("u_ang", 0.1),
                        ("mole_w1", 0.25), ("type_emb", 1.0), ("mp.w_h1", 0.2),
                        ("mp.w_h2", 0.125), ("mp.type_emb_h", 0.5),
                        ("mp.w_mp", 0.5)):  # fmt: skip
        assert p[name].std() == pytest.approx(scale, rel=0.05)
    assert (training._start_values(shapes, 1) != flat).any()


def test_start_values_of_x():
    """Which numbers mirap draws, their spread, and which are 0 or 1."""
    model = {"preset": "X", "type_names": ["Al", "Ni", "Zr"], **CUTOFFS}
    model["xnet"] = {"cutoff": 3.1}
    full, _, tier = settings.resolve({}, {}, {"model": model})
    architecture = training._trainer.architecture(tier, 3, 4.5, 3.8, None)
    shapes = _core.testing.mirap_parameters(architecture)
    flat, at, ours = training._start_values(shapes, 0), 0, {}
    for name, shape in shapes:
        ours[name] = flat[at : at + np.prod(shape)].reshape(shape)
        at += np.prod(shape)
    assert at == len(flat)
    pytest.importorskip("mirap")
    from mirap.model import MIRAPConfig, MIRAPModel

    theirs = dict(MIRAPModel(MIRAPConfig.from_dict(full)).named_parameters())
    for name, value in ours.items():
        if not name.startswith("xnet."):
            continue
        their = theirs[name].detach().numpy()
        assert value.shape == their.shape
        if their.size < 1000 or np.ptp(their) == 0:  # too few for their spread
            assert (np.ptp(value) == 0) == (np.ptp(their) == 0), name
            if np.ptp(their) == 0:
                assert value.flat[0] == their.flat[0], name
        else:
            assert value.std() == pytest.approx(their.std(), rel=0.1), name
            assert np.abs(value).max() == pytest.approx(np.abs(their).max(), rel=0.1), (
                name
            )


def test_zbl_as_mirap():
    pytest.importorskip("mirap")
    from mirap.model import MIRAPConfig, _zbl_tables

    elements = {"type_names": ["Al", "Ni", "Zr"], **CUTOFFS}
    for keys in (
        {"preset": "S"},
        {"preset": "S", "zbl_typewise_factor": False, "zbl": 1.8},
        {"preset": "S", "zbl_pairs": {"Zr-Al": [0.5, 1.1]}},
        {"preset": "S", "zbl": False, "zbl_pairs": {"Ni-Ni": [0.5, 1.1]}},
    ):
        theirs = _zbl_tables(MIRAPConfig.from_dict({**elements, **keys}))
        ours, _, _ = settings.resolve({}, {}, {"model": {**elements, **keys}})
        names = ("zizj", "a_inv", "rc_inner", "rc_outer")
        theirs = np.stack([theirs[f"zbl_{n}_pair"].numpy() for n in names], -1)
        np.testing.assert_allclose(settings.zbl_table(ours), theirs, rtol=1e-14)


def test_tiers_as_mirap():
    """The keys and defaults of mirap's own input."""
    pytest.importorskip("mirap")
    import dataclasses

    from mirap.model import MIRAPConfig, MIRAPModel, resolve_config
    from mirap.train import TrainConfig

    ours = settings._TRAIN | {"batch_atoms": None}
    theirs = dataclasses.asdict(TrainConfig())
    # the losses of models with spins or charges, which mirap alone trains
    for key in ("lambda_m", "lambda_host"):
        theirs.pop(key, None)
    assert ours == theirs
    assert list(ours) == list(theirs)
    for keys in (
        *({"preset": tier} for tier in ("S", "M", "L", "XL")),
        {"preset": "X", "xnet": {"cutoff": 3.1}},
        {"preset": "S", "xnet": {"cutoff": 3.1, "m_max": 1}},
        {"preset": "XL", "mp": {"n_basis": 6, "hidden": 32}},
        {"preset": "XL", "mp": None},
        {"preset": "S", "mp": MESSAGES},
        {"preset": "S", "mp": {"channels": 16, "l_max": 3}},
        {"preset": "S", "mp": {"l_max": 4, "gram_degrees": [1, 3], "widths": None}},
    ):
        given = {"type_names": ["Al"], **CUTOFFS, **keys}
        full, _, _ = settings.resolve({}, {}, {"model": given})
        theirs = dataclasses.asdict(resolve_config(MIRAPConfig.from_dict(given)))
        for key in ("spin", "charge"):  # no such model here
            assert theirs.pop(key, None) is None
        assert full == theirs | {"preset": None}
        assert list(full) == list(theirs)
        MIRAPModel(MIRAPConfig.from_dict(full))


@pytest.mark.parametrize("tier", ["S", "M", "L"])
def test_input_that_mirap_writes(tmp_path, tier):
    """The file with every key that mirap leaves beside its model."""
    pytest.importorskip("mirap")
    import dataclasses

    from mirap import inputs
    from mirap.model import MIRAPConfig, resolve_config
    from mirap.train import TrainConfig

    model = {"type_names": ["Al", "Ni"], **CUTOFFS, "preset": tier}
    full = dataclasses.asdict(resolve_config(MIRAPConfig.from_dict(model)))
    table = dataclasses.asdict(TrainConfig(train_xyz="a.xyz", valid_ratio=0.1))
    path = tmp_path / "input_full.toml"
    inputs.write(
        str(path), {"model": {**full, "preset": None}, "train": table}, unset=True
    )
    keywords = {"preset": settings.Default("M"), "cutoff_radial": settings.Default(6.0)}
    found = settings.resolve(keywords, {"lr": settings.Default(4e-3)}, path)
    expected = settings.resolve(
        {}, {}, {"model": model, "train": {"train_xyz": "a.xyz", "valid_ratio": 0.1}}
    )
    assert found[:2] == expected[:2]


def test_losses_of_other_models():
    """The weights of the losses of spins and charges are in mirap's inputs."""
    given = {"model": {"preset": "S", **CUTOFFS}}
    table = {"lambda_m": 20.0, "lambda_host": 1.0}
    found = settings.resolve({}, {}, {**given, "train": table})
    assert found == settings.resolve({}, {}, given)


@pytest.mark.parametrize(
    "model, table, match",
    [
        ({"preset": "XXL"}, {}, "mirap trains the others"),
        ({"neurons": [8]}, {}, "needs a preset, or widths"),
        ({"preset": "S", "depth": 3}, {}, r"no keys \['depth'\]"),
        ({"preset": "S", "mp": {"channels": 8}}, {}, "mp.l_max = 0 .* with mirap"),
        ({"preset": "XL", "mp": 3}, {}, "mp must be a table"),
        ({"preset": "XL", "mp": {"depth": 3}}, {}, r"mp has no keys \['depth'\]"),
        ({"preset": "XL", "mp": {"layers": [{}, {}]}}, {}, "mp.layers = .* mirap"),
        ({"preset": "XL", "mp": {"channels": 0}}, {}, "mp.channels must be an int"),
        ({"preset": "XL", "mp": {"channels": 32}}, {}, "none above mp.channels"),
        ({"preset": "XL", "mp": {"channels": 80}}, {}, "mp.widths = .* with mirap"),
        ({"preset": "XL", "mp": {"l_max": 2}}, {}, "mp.widths must hold a number"),
        ({"preset": "XL", "mp": {"hidden": 0}}, {}, "mp.hidden = 0 .* with mirap"),
        ({"preset": "XL", "mp": {"n_basis": 17}}, {}, "mp.n_basis = 17 .* mirap"),
        ({"preset": "XL", "mp": {"cutoff": 3.0}}, {}, "mp.cutoff = 3.0 .* mirap"),
        ({"preset": "XL", "mp": {"triples": []}}, {}, r"mp.triples = \[\]"),
        ({"preset": "XL", "mp": {"probe_ranks": [2]}}, {}, "mp.probe_ranks must hold"),
        ({"preset": "XL", "mp": {"gram_degrees": 1}}, {}, "mp.gram_degrees must be"),
        ({"preset": "S", "spin": {"l_max": 1}}, {}, "spin = .* train with mirap"),
        ({"preset": "S", "charge": {"channels": 8}}, {}, "charge = .* with mirap"),
        ({"preset": "S", "triples": [[1, 1, 2]]}, {}, "triples = "),
        ({"preset": "X", "mp": {"l_max": 2}}, {}, "either mp or xnet"),
        ({"preset": "X", "xnet": 3}, {}, "xnet must be a table"),
        ({"preset": "X", "xnet": {"depth": 3}}, {}, r"xnet has no keys \['depth'\]"),
        ({"preset": "X", "xnet": {"products": False}}, {}, "products = False .* mirap"),
        ({"preset": "X", "xnet": {"layers": 0}}, {}, "xnet.layers must be an integer"),
        ({"preset": "X", "cutoff_angular": 4.0}, {}, "xnet.cutoff must be .* at most"),
        ({"preset": "S", "widths": [4, 2]}, {}, "widths must hold 3 to 7"),
        ({"preset": "S", "widths": [4, 2, 0, 1]}, {}, "integers from 1"),
        ({"preset": "S", "probe_ranks": [2, 2]}, {}, "probe_ranks must hold"),
        ({"preset": "S", "diag_degrees": [2]}, {}, "a degree is twice"),
        ({"preset": "S", "diag_triples": [[1, 1, 3]]}, {}, "does not couple"),
        ({"preset": "S", "diag_triples": 3}, {}, "diag_triples must be a list"),
        ({"preset": "S", "neurons": [8] * 5}, {}, "neurons must hold"),
        ({"preset": "S", "mole_experts": 1}, {}, "from 2, not 1"),
        ({"preset": "S", "cutoff_radial": -1}, {}, "cutoff_radial must be"),
        ({"preset": "S", "cutoff_angular": 7}, {}, "at most cutoff_radial"),
        ({"preset": "S", "zbl": -1}, {}, "zbl must be above 0"),
        ({"preset": "S", "zbl": False, "zbl_typewise_factor": 1.0}, {}, "needs zbl"),
        ({"preset": "S", "zbl_pairs": 1}, {}, "zbl_pairs must be like"),
        ({}, {"epoch": 3}, r"no keys \['epoch'\]"),
        ({}, {"predict": True}, "mdapy.mlip.predict"),
        ({}, {"energy_loss": "squared"}, "train with mirap"),
        ({}, {"dtype": "float64"}, "train with mirap"),
        ({}, {"checkpoint_every": 0}, "can always go on"),
        ({}, {"epochs": 1.5}, "epochs must be an integer from 1"),
        ({}, {"lr": 0}, "lr must be above 0"),
        ({}, {"lambda_e": -1}, "lambda_e must be at least 0"),
        ({}, {"stage2_start": 1.0}, "must be below 1"),
    ],
)
def test_rejects_settings(model, table, match):
    keywords = {"preset": settings.Default("M"), "cutoff_radial": settings.Default(6.0),
                "cutoff_angular": settings.Default(5.0)}  # fmt: skip
    with pytest.raises(InvalidParameter, match=match):
        settings.resolve(keywords, {}, {"model": model, "train": table})


@pytest.mark.parametrize(
    "pairs, match",
    [
        ({"Al": [0.5, 1]}, "not two elements"),
        ({"Al-Ni": [1, 0.5]}, "a larger outer radius"),
        ({"Al-Ni": [0.5, 1], "Ni-Al": [0.5, 1]}, "given twice"),
        ({"Al-Ni": [0.5, 9]}, "beyond cutoff_angular"),
    ],
)
def test_rejects_zbl_pairs(pairs, match):
    given = {"preset": "S", "type_names": ["Al", "Ni"], **CUTOFFS, "zbl_pairs": pairs}
    model, _, _ = settings.resolve({}, {}, {"model": given})
    with pytest.raises(InvalidParameter, match=match):
        settings.zbl_table(model)


def test_rejects_arguments(frames, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    (tmp_path / "bad.toml").write_text("[model\n")
    for options, match in (
        ({"start": __file__}, "start: no training can start"),
        ({"settings": tmp_path / "bad.toml"}, "bad.toml"),
        ({"settings": {"trian": {}}}, "settings must be"),
        ({"settings": {"train": {"lr": 1e-3}}, "lr": 1e-3}, "lr is given as a keyword"),
        ({"settings": {"train": {"valid_ratio": 0.1}}, "valid": 0.1}, "valid is given"),
        ({"settings": {"train": {"valid_ratio": 0.1, "valid_xyz": "a"}}}, "not both"),
        ({"valid": 1.0}, "a share above 0"),
        ({"valid": None}, "valid must be"),
        ({"train": None}, "is missing"),
        ({"elements": ["Al"]}, r"the frames have \['Ni'\]"),
        ({"elements": ["Al", "Al"]}, "each once"),
        ({"elements": ["Al", "Q"]}, r"\['Q'\] are not symbols"),
        (
            {"train": [build_crystal("fcc", 4.0, elements="Al")] * 4},
            "no energy, forces",
        ),
        ({"cancel": 3}, "cancel must be"),
    ):
        with pytest.raises(InvalidParameter, match=match):
            train_mirap(tmp_path / "x", **{"train": frames, "log": False, **options})
    assert not (tmp_path / "x").exists()
    monkeypatch.undo()
    if training._gpu.module() is None:
        with pytest.raises(InvalidParameter, match=r"GPU part.*cuda12.*rocm6"):
            train_mirap(tmp_path / "x", frames)
    radii = settings.COVALENT_RADII
    model = {"type_names": ["Al", "Lr"], "zbl": 2.5, "zbl_typewise_factor": 0.7,
             "zbl_pairs": None, "cutoff_angular": 5.0}  # fmt: skip
    assert len(radii) < 103
    with pytest.raises(InvalidParameter, match="the radii of H to Pu"):
        settings.zbl_table(model)


@pytest.mark.parametrize(
    "allowed, moves", [({2, 5, 7}, [{2, 7}, {2, 5, 7}]), ({5}, []), ({2, 7}, [])]
)
def test_step_aside(monkeypatch, tmp_path, allowed, moves):
    """Off the processor of the other thread, here 5, then free as before."""
    made = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(_ahead, "_THREADS", tmp_path)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(allowed), raising=False)
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda _, to: made.append(to), raising=False
    )
    _ahead._step_aside(41)  # no such thread
    assert made == []
    (tmp_path / "41").mkdir()
    fields = ["R", *map(str, range(4, 39)), "5", "0"]
    (tmp_path / "41" / "stat").write_text(f"41 (a (b) c) {' '.join(fields)}\n")
    _ahead._step_aside(41)
    assert made == moves


@pytest.mark.skipif(sys.platform != "linux", reason="moves threads on Linux alone")
def test_step_aside_leaves_the_processors():
    before = os.sched_getaffinity(0)
    _ahead._step_aside(threading.get_native_id())
    assert os.sched_getaffinity(0) == before


def test_console_without_angstrom(tmp_path, monkeypatch):
    lines = []

    def narrow(line, flush):
        line.encode("ascii")
        lines.append(line)

    monkeypatch.setattr("builtins.print", narrow)
    training._files.Log(tmp_path / "train.log", True)("5 Å")
    assert lines == ["5 ?"]
    assert (tmp_path / "train.log").read_text(encoding="utf-8") == "5 Å\n"
