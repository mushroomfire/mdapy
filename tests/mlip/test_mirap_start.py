# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The training of a MIRAP model from another one: what it takes from that, the
elements of its model file, going on, and what it refuses."""

import json
import math
import re
import tomllib

import numpy as np
import pytest

import mdapy
from mdapy import _core
from mdapy.calculators import MIRAP
from mdapy.errors import InvalidParameter
from mdapy.mlip import _mirap_start as starts
from mdapy.mlip import _mirap_training as training
from mdapy.mlip import predict, train_mirap

from mlip.test_mirap_training import (  # noqa: F401
    CUTOFFS,
    EQUIVARIANT,
    MESSAGES,
    SMALL,
    compute,
    in_single_precision,
    labeled,
    train,
)
from mlip.test_trainer import gpu


class Recorder:
    """The sessions of a module, with the arguments of set_model kept."""

    def __init__(self, module):
        self.module, self.models = module, []

    def __getattr__(self, name):
        return getattr(self.module, name)

    def mirap_session(self, *args):
        session, models = self.module.mirap_session(*args), self.models

        class Session:
            def __getattr__(self, name):
                return getattr(session, name)

            def set_model(self, *values):
                models.append([np.array(v, dtype=np.float64) for v in values])
                session.set_model(*values)

        return Session()


def with_copper(count, seed=5):
    """Frames of Al, Ni and both, a third of them with Cu in the place of Al."""
    frames = labeled(count, seed)
    for k in range(0, count, 3):
        names = np.where(frames[k]["element"].astype(str) == "Al", "Cu", "Ni")
        frames[k] = frames[k].with_columns(element=names)
    return frames


def tables(folder):
    with np.load(folder / "training.npz") as file:
        return dict(file)


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    """Folders of trained models of Al, Ni and Cu, without and with messages."""
    folder = tmp_path_factory.mktemp("first")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
        for name, mp in (("plain", None), ("messages", MESSAGES)):
            train(
                folder / name, with_copper(36), settings={"model": {"mp": mp}}, epochs=1
            )
    return folder


def described(arrays):
    """Of a checkpoint: [model], the tier, the architecture, and the parameters by
    their names."""
    model = json.loads(str(arrays["state"]))["identity"]["model"]
    tier = training._settings.resolve({}, {}, {"model": {**model, "type_names": None}})[
        2
    ]
    of = training._trainer.architecture(
        tier, len(model["type_names"]), model["cutoff_radial"], model["cutoff_angular"],
        training._settings.zbl_table(model),
    )  # fmt: skip
    found, at = {}, 0
    for name, shape in _core.testing.mirap_parameters(of):
        found[name] = arrays["parameters"][at : at + math.prod(shape)].reshape(shape)
        at += math.prod(shape)
    return model, tier, of, found


def by_names(folder, path, **header):
    """A training as mirap export --training writes a model."""
    arrays = tables(folder)
    model, _, of, found = described(arrays)
    found = {"e_ref": arrays["e_ref_final"], **found}
    local = of["features"] - (of["messages"]["features"] if of["messages"] else 0)
    for name, layer in (("q_mean", "mp.m_mean"), ("q_inv_std", "mp.m_inv_std")):
        found[name] = arrays[name][:local]
        if of["messages"]:
            found[layer] = arrays[name][local:]
    header = {"format": "mirap training", "version": 1, "mirap": "1.2", "model": model,
              **header}  # fmt: skip
    np.savez(path, header=np.array(json.dumps(header)), **found)
    return found


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("preset", ["S", "M", "L", "XL"])
def test_model_of_the_start(tmp_path, monkeypatch, preset, single):
    """Before its first step a training has the numbers of the model that it starts
    from, bit for bit, and then its energies less a shift for each element."""
    recorder = Recorder(_core.testing)
    monkeypatch.setattr(training, "_backend", lambda: (recorder, single, "a test"))
    options = {"log": False, "epochs": 1, "batch_size": 3, "preset": preset}
    frames = labeled(3)
    cutoffs = {"cutoff_radial": 3.6, "cutoff_angular": 3.0}
    train_mirap(tmp_path / "a", frames, frames[:1], **options, **cutoffs)
    end = tables(tmp_path / "a")
    recorder.models.clear()
    seen = []

    def keep(of, energies, *args):
        seen.append(energies.copy())
        return fit(of, energies, *args)

    fit = training.last_shift
    monkeypatch.setattr(training, "last_shift", keep)
    options.pop("preset")
    found = train_mirap(
        tmp_path / "b",
        frames,
        frames[:1],
        start=tmp_path / "a" / "training.npz",
        **options,
    )
    names = ("parameters", "e_ref_final", "q_mean", "q_inv_std")
    for name, given in zip(names, recorder.models[0], strict=True):
        np.testing.assert_array_equal(given, end[name])
    energies = [
        MIRAP(tmp_path / "a" / "mirap.txt").compute(f, ("energy",)).energy
        for f in frames
    ]
    # the file of the model has ten decimals
    np.testing.assert_allclose(seen[0], energies, rtol=1e-5 if single else 1e-7)
    assert found.finished and found.elements == ("Al", "Ni")


@pytest.mark.parametrize("name", ["plain", "messages"])
def test_from_both_files(compute, first, tmp_path, name):  # noqa: F811
    """The checkpoint of a training and the arrays by their names are the same start."""
    by_names(first / name, tmp_path / "named.npz")
    frames = with_copper(24, seed=9)
    given = {"log": False, "epochs": 2, "batch_size": 7}
    a = train_mirap(
        tmp_path / "a", frames, start=first / name / "training.npz", **given
    )
    b = train_mirap(tmp_path / "b", frames, start=tmp_path / "named.npz", **given)
    limit = 0 if compute is _core.testing else 1e-6
    for part, errors in a.errors.items():
        assert b.errors[part] == pytest.approx(errors, rel=limit, abs=0)
    log = (tmp_path / "a" / "train.log").read_text(encoding="utf-8")
    assert "lr 3.0e-04 (default with start) → 2.0e-06" in log
    digest = starts.read_start(first / name / "training.npz").digest
    assert (
        f"training.npz · sha256 {digest[:16]} · 3 elements, 3 of them in mirap" in log
    )
    text = (tmp_path / "a" / "input.toml").read_text(encoding="utf-8")
    assert "# It started from " in text and "lr = 0.0003\n" in text


def test_start_of_equivariant_layers(tmp_path, monkeypatch):
    """A MIRAP-X from another one: its numbers before the first step, bit for bit, its
    energies, and a file of fewer elements that computes what one of all does."""
    recorder = Recorder(gpu())
    monkeypatch.setattr(training, "_backend", lambda: (recorder, False, "a test"))
    train(
        tmp_path / "a",
        with_copper(24),
        settings={"model": {"xnet": EQUIVARIANT}},
        epochs=1,
    )
    end, seen, fit = tables(tmp_path / "a"), [], training.last_shift
    recorder.models.clear()

    def keep(of, energies, *args):
        seen.append(energies.copy())
        return fit(of, energies, *args)

    monkeypatch.setattr(training, "last_shift", keep)
    frames = labeled(12, seed=3)
    given = {"start": tmp_path / "a" / "training.npz", "log": False, "epochs": 1}
    found = train_mirap(tmp_path / "b", frames, frames[:2], batch_size=7, **given)
    names = ("parameters", "e_ref_final", "q_mean", "q_inv_std")
    for name, values in zip(names, recorder.models[0], strict=True):
        np.testing.assert_array_equal(values, end[name])

    def model(path):
        return MIRAP(path, device="cuda", precision="double")

    old = model(tmp_path / "a" / "mirap.txt")
    energies = [old.compute(f, ("energy",)).energy for f in frames]
    np.testing.assert_allclose(seen[0], energies, rtol=1e-9)

    assert found.finished and found.elements == ("Al", "Ni")
    arrays = tables(tmp_path / "b")
    settings, tier, of, p = described(arrays)
    training._files.write_model(
        tmp_path / "all.txt", settings["type_names"], tier, of, p,
        *(arrays[name] for name in names[1:]),
    )  # fmt: skip
    some, every = model(found.model), model(tmp_path / "all.txt")
    for frame in frames[:3]:
        x, y = (m.compute(frame, ("energy", "forces", "virial")) for m in (some, every))
        assert x.energy == pytest.approx(y.energy, rel=1e-12)
        np.testing.assert_allclose(x.forces, y.forces, atol=1e-10)
        np.testing.assert_allclose(x.virial, y.virial, atol=1e-9)
    copper = with_copper(1)[0]
    every.compute(copper, ("energy",))
    with pytest.raises(mdapy.errors.MdapyError, match="Cu"):
        some.compute(copper, ("energy",))
    for options, match in (
        ({"preset": "S"}, "start has .*, not .*come from start"),
        ({"settings": {"model": {"xnet": {"layers": 3}}}}, "start has xnet = "),
    ):
        with pytest.raises(InvalidParameter, match=match):
            train_mirap(tmp_path / "c", frames, **given, **options)


def test_references_are_fitted(first, tmp_path, monkeypatch, capsys):
    """Another energy zero of each element is gone before the first step."""
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    frames, zero = with_copper(36), {"Al": 3.0, "Ni": -7.0, "Cu": 0.5}
    moved = [
        f.with_info(
            energy=f.info["energy"] + sum(zero[e] for e in f["element"].astype(str))
        )
        for f in frames
    ]
    given = {"start": first / "plain" / "training.npz", "epochs": 1, "lr": 1e-12}
    given |= {"lr_min": 0.0, "settings": {"train": {"weight_decay": 0.0}}}
    a = train_mirap(tmp_path / "a", frames, **given)
    printed = capsys.readouterr().out
    b = train_mirap(tmp_path / "b", moved, **given)
    assert "lr 1.0e-12 →" in printed and "refit (L1) on 3" in printed
    for part in ("train", "valid"):
        for error, value in a.errors[part].items():
            assert b.errors[part][error] == pytest.approx(value, rel=1e-4)
    references = [
        json.loads((tmp_path / name / "result.json").read_text())["energy_references"]
        for name in "ab"
    ]
    for element, shift in zero.items():
        change = references[1][element] - references[0][element]
        assert change == pytest.approx(shift, abs=1e-3)


def test_what_the_log_says_of_the_references(first, tmp_path, monkeypatch):
    """Elements in few frames, one composition, and no energies."""
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    given = {"start": first / "plain" / "training.npz", "epochs": 1, "log": False}

    def log(name, frames):
        train_mirap(tmp_path / name, frames, frames[:2], **given)
        return (tmp_path / name / "train.log").read_text(encoding="utf-8")

    alloy = labeled(36)[2::3]
    one = log("one", alloy)
    assert "do not determine the references of the elements one by one" in one
    assert "warning" not in one and "(12)" in one
    few = log("few", [*alloy, *labeled(6)[:1]])
    assert "do not determine" not in few and "warning" not in few
    few = log("fewer", labeled(12))
    assert "warning fewer than 10 frames have Al Ni" in few
    none = log("none", [f.with_info(energy=None) for f in alloy])
    assert "unchanged: no training frame has an energy" in none


@pytest.mark.parametrize("name", ["plain", "messages"])
def test_elements_of_the_model_file(first, tmp_path, monkeypatch, name):
    """The file has the elements trained on, and gives for them the numbers of the
    one with all; the checkpoint keeps all."""
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    frames = labeled(24, seed=3)
    given = {"start": first / name / "training.npz", "epochs": 1, "log": False}
    some = train_mirap(tmp_path / "some", frames, **given)
    assert some.elements == ("Al", "Ni")
    with pytest.warns(UserWarning, match="keeps Cu, which no train frame has"):
        every = train_mirap(
            tmp_path / "all", frames, elements=["Al", "Ni", "Cu"], **given
        )
    assert every.elements == ("Al", "Ni", "Cu")
    a, b = tables(tmp_path / "some"), tables(tmp_path / "all")
    for key in ("parameters", "e_ref_final"):
        np.testing.assert_array_equal(a[key], b[key])
    a, b = (MIRAP(found.model) for found in (some, every))
    for frame in frames[:6]:
        x, y = (m.compute(frame, ("energy", "forces", "virial")) for m in (a, b))
        assert x.energy == y.energy
        np.testing.assert_array_equal(x.forces, y.forces)
        np.testing.assert_array_equal(x.virial, y.virial)
    copper = with_copper(1)[0]
    b.compute(copper, ("energy",))
    with pytest.raises(mdapy.errors.MdapyError, match="Cu"):
        a.compute(copper, ("energy",))
    with open(tmp_path / "some" / "input.toml", "rb") as file:
        assert tomllib.load(file)["model"]["type_names"] == ["Al", "Ni"]
    found = json.loads((tmp_path / "some" / "result.json").read_text())
    assert list(found["energy_references"]) == ["Al", "Ni"]
    # and from there on, the element left out again
    again = train_mirap(
        tmp_path / "again", with_copper(24), epochs=1, log=False,
        start=tmp_path / "some" / "training.npz",
    )  # fmt: skip
    assert set(again.elements) == {"Al", "Ni", "Cu"}
    errors = predict(frames[:4], b).rmse()
    assert np.isfinite(errors["forces"])


def test_goes_on_from_the_start(compute, first, tmp_path):  # noqa: F811
    """The same call goes on, without another fit of the references; a call with
    another start or without is refused."""
    frames = with_copper(24, seed=9)
    given = {"start": first / "plain" / "training.npz", "epochs": 3, "log": False}
    whole = train_mirap(tmp_path / "whole", frames, **given)
    folder = tmp_path / "parts"
    part = train_mirap(folder, frames, max_hours=1e-9, **given)
    assert not part.finished
    end = train_mirap(folder, frames, **given)
    assert end.finished
    log = (folder / "train.log").read_text(encoding="utf-8")
    assert log.count("start   energy references refit") == 1
    limit = 0 if compute is _core.testing else 1e-6
    for name, errors in whole.errors.items():
        assert end.errors[name] == pytest.approx(errors, rel=limit, abs=0)
    other = {**given, "start": tmp_path / "whole" / "training.npz"}
    with pytest.raises(InvalidParameter, match="has start = 'sha256 .*, not 'sha256"):
        train_mirap(folder, frames, **other)
    with pytest.raises(InvalidParameter, match="has start = 'sha256 .*, not None"):
        train(folder, frames, epochs=3)
    with pytest.raises(InvalidParameter, match="has elements = "):
        train_mirap(folder, frames, elements=["Cu", "Ni", "Al"], **given)
    with pytest.raises(InvalidParameter, match="start is the checkpoint of"):
        train_mirap(folder, frames, **{**given, "start": folder / "training.npz"})


def test_settings_that_agree(first, tmp_path, monkeypatch):
    """The settings of the model may be given again, as input.toml has them."""
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    with open(first / "plain" / "input.toml", "rb") as file:
        model = tomllib.load(file)["model"]
    found = train_mirap(
        tmp_path, with_copper(12), start=first / "plain" / "training.npz", epochs=1,
        log=False, settings={"model": model, "train": {"lr": 1e-3}},
    )  # fmt: skip
    assert found.finished
    assert "lr 1.0e-03 →" in (tmp_path / "train.log").read_text(encoding="utf-8")


def test_rejects_other_settings(first, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    start, frames = first / "plain" / "training.npz", with_copper(12)
    iron = labeled(12)
    names = np.full(len(iron[0]), "Fe")
    iron[0] = iron[0].with_columns(element=names)
    for options, match in (
        ({"preset": "M"}, r"start has widths = \[6, 4, 3\], not .*come from start"),
        ({"cutoff_radial": 5.0}, "start has cutoff_radial = 4.5, not 5.0"),
        ({"settings": {"model": {"neurons": [8]}}}, r"neurons = \[12, 12\], not \[8\]"),
        (
            {"settings": {"train": {"init_from": "a.pt"}}},
            "as start, converted with `mirap",
        ),
        ({"train": iron}, r"\['Fe'\], which the model of start does not know"),
        ({"train": labeled(12), "valid": frames}, r"no train frame has \['Cu'\]"),
        ({"elements": ["Al", "Ni", "Cu", "Fe"]}, r"does not know \['Fe'\]"),
        ({"elements": ["Al", "Ni"]}, r"the frames have \['Cu'\]"),
        ({"start": first / "plain" / "mirap.txt"}, "cannot be recovered"),
    ):
        given = {"train": frames, "start": start, "log": False, **options}
        with pytest.raises(InvalidParameter, match=match):
            train_mirap(tmp_path / "x", **given)
    assert not (tmp_path / "x").exists()


def test_rejects_files(first, tmp_path, monkeypatch):
    """Files of other kinds, of other versions, damaged, and of models that are not
    trained here."""
    path = tmp_path / "a.npz"

    def refused(match):
        with pytest.raises(InvalidParameter, match=match):
            starts.read_start(path)

    path.write_bytes(b"\x80\x02}q\x00.")
    refused("no training can start from .*convert the .pt of mirap")
    np.savez(path, a=np.ones(2))
    refused("no training can start from")
    whole = (first / "plain" / "training.npz").read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    refused("is damaged")
    for header, match in (
        ({"format": "other"}, "no training can start from"),
        ({"version": 2}, "version 2 of its format, written by mirap 1.2"),
    ):
        by_names(first / "plain", path, **header)
        refused(match)
    by_names(first / "plain", path)
    model = starts.read_start(path).model
    for change in (
        {"spin": {"l_max": 1}},
        {"charge": {"channels": 8}},
        {"xnet": {"products": False}},
        {"mp": {**MESSAGES, "layers": [{}, {}]}},
    ):
        by_names(first / "plain", path, model={**model, **change})
        refused("train with mirap for it")
    by_names(first / "plain", path, model={**model, "zbl": 2.0, "zbl_takeover": "auto"})
    refused('zbl_takeover is "auto", not the windows')
    with pytest.raises(FileNotFoundError):
        starts.read_start(tmp_path / "none.npz")

    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    arrays = by_names(first / "plain", path)
    header = np.load(path)["header"]
    wrong = {**arrays, "w_out": arrays["w_out"][:-1]}
    del wrong["type_emb"]
    not_finite = {**arrays, "lin_w": np.full_like(arrays["lin_w"], np.nan)}
    for k, (values, match) in enumerate(
        ((wrong, r"model in \['type_emb', 'w_out'\]"), (not_finite, "not finite"))
    ):
        np.savez(path, header=header, **values)
        with pytest.raises(InvalidParameter, match=match):
            train_mirap(tmp_path / str(k), with_copper(12), start=path, log=False)


@pytest.mark.filterwarnings("ignore")  # files that mirap leaves open
@pytest.mark.parametrize("mp", [None, MESSAGES])
def test_fine_tuning_as_mirap(compute, tmp_path, monkeypatch, mp):  # noqa: F811
    """A model of mirap with experts, converted by it, trained further by both on
    frames without one of its elements: the errors before the first step, those of
    each epoch and of the end, and the model."""
    pytest.importorskip("mirap")
    import torch
    from mirap import export
    from mirap.model import MIRAPConfig, MIRAPModel
    from mirap.train import TrainConfig
    from mirap.train import train as their_train

    if not hasattr(export, "export_training"):
        pytest.skip("this mirap does not convert models")
    monkeypatch.setattr(torch.Tensor, "float", torch.Tensor.double)
    draw = MIRAPModel.__init__

    def exact(self, *args, **kwargs):
        draw(self, *args, **kwargs)
        for name, scale in self.named_buffers():
            if "gram_scale" in name:
                scale[scale > 1] = 2**0.5

    monkeypatch.setattr(MIRAPModel, "__init__", exact)
    said = []

    def theirs(folder, config, name, **options):
        their_train(
            config,
            TrainConfig(
                train_xyz=str(tmp_path / f"{name}.xyz"),
                valid_xyz=str(tmp_path / f"{name}_valid.xyz"),
                batch_size=7,
                dtype="float64",
                device="cpu",
                out_dir=str(tmp_path / folder),
                md_envelope=False,
                **options,
            ),
            log=said.append,
        )
        return tmp_path / folder

    sets = {"old": with_copper(36), "new": labeled(50, seed=3)}
    for name, frames in sets.items():
        frames = in_single_precision(frames)
        mdapy.io.write(tmp_path / f"{name}.xyz", frames[6:])
        mdapy.io.write(tmp_path / f"{name}_valid.xyz", frames[:6])
    names = ["Al", "Ni", "Cu"]
    model = {"type_names": names, **CUTOFFS, "preset": "S", **SMALL, "mp": mp}
    old = theirs("old", MIRAPConfig.from_dict(model), "old", epochs=1)
    export.export_training(str(old / "mirap_final.pt"), str(tmp_path / "start.npz"))
    said.clear()
    given = {"epochs": 3, "lr": 3e-4}
    b = theirs("b", None, "new", init_from=str(old / "mirap_final.pt"), **given)
    a = tmp_path / "a"
    with pytest.warns(UserWarning, match="keeps Cu"):  # to compare all numbers
        train_mirap(
            a, tmp_path / "new.xyz", tmp_path / "new_valid.xyz", epochs=3, batch_size=7,
            start=tmp_path / "start.npz", elements=names, log=False,
        )  # fmt: skip

    log = (a / "train.log").read_text(encoding="utf-8")
    (line,) = [line for line in said if line.startswith("start   valid")]
    assert line.removeprefix("start   ") in log
    (line,) = [line for line in said if "element references refit" in line]
    found = dict(re.findall(r"(Al|Ni) ([+-]\d+\.\d+) \(", log))
    for element, change in re.findall(r"(Al|Ni) ([+-]\d+\.\d+)", line):
        assert float(found[element]) == pytest.approx(float(change), abs=6e-4)
    ours, others = (json.loads((f / "result.json").read_text()) for f in (a, b))
    for name, errors in others["errors"].items():
        assert ours["errors"][name] == pytest.approx(errors, rel=1e-7), name
    rows = [np.loadtxt(folder / "loss.out")[:, :-1] for folder in (a, b)]
    np.testing.assert_allclose(*rows, rtol=1e-4)
    texts = [(folder / "mirap.txt").read_text().split() for folder in (a, b)]
    assert len(texts[0]) == len(texts[1])
    numbers = []
    for x, y in zip(*texts):
        try:
            numbers.append((float(x), float(y)))
        except ValueError:
            assert x == y
    x, y = np.array(numbers).T
    np.testing.assert_allclose(x, y, rtol=1e-7, atol=1e-9)


def test_single_precision_on_the_gpu(first, tmp_path, monkeypatch):
    """As a user calls it, against double precision on the processor."""
    gpu()
    frames = with_copper(36)
    given = {"start": first / "messages" / "training.npz", "epochs": 1, "log": False}
    found = train_mirap(tmp_path / "gpu", frames, **given)
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    exact = train_mirap(tmp_path / "processor", frames, **given)
    for name, errors in exact.errors.items():
        assert found.errors[name] == pytest.approx(errors, rel=1e-3), name


def test_cutoffs_come_from_the_start(first):
    assert {k: starts.read_start(first / "plain" / "training.npz").model[k] for k in CUTOFFS} == CUTOFFS  # fmt: skip
    assert starts.read_start(first / "plain" / "training.npz").model["neurons"] == SMALL["neurons"]  # fmt: skip
