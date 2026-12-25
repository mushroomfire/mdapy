# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The ZBL takeover in the training of MIRAP models: its gradient and forces, the
windows of "auto", and trainings with it."""

import json
import tomllib

import numpy as np
import pytest

import mdapy
from mdapy import _core
from mdapy.calculators import MIRAP
from mdapy.calculators._nep import COVALENT_RADII
from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter
from mdapy.mlip import _mirap_data as data
from mdapy.mlip import _mirap_settings as settings
from mdapy.mlip import _mirap_takeover as takeover
from mdapy.mlip import _mirap_training as training
from mdapy.mlip import predict, train_mirap

from mlip.test_mirap_training import CUTOFFS, compute, labeled, train  # noqa: F401
from mlip.test_trainer import (
    ANGULAR,
    RADIAL,
    Model,
    check_gradient,
    forces_by_differences,
    make_batch,
    mirap_model,
    on_gpu_as_processor,
)

# Å, of the pairs of three elements: around their first neighbors, wide, seen across
# the angular cutoff of 4 Å, all beyond it, and a pair that never is that close
WINDOWS = {
    "Al-Al": [1.0, 3.0],
    "Al-Ni": [0.5, 4.9],
    "Al-Zr": [2.4, 4.6],
    "Ni-Ni": [3.8, 4.8],
    "Ni-Zr": [2.0, 2.4],
    "Zr-Zr": [0.1, 0.5],
}
ZBL = {"zbl": 2.0, "zbl_typewise_factor": 0.7}


def with_windows(model, windows=WINDOWS, elements=("Al", "Ni", "Zr")):
    of = {"zbl_takeover": [0.5, 0.6], "zbl_takeover_pairs": windows}
    table = takeover.table({**of, "type_names": list(elements)})
    model.architecture["takeover"] = table.ravel().tolist()
    return model


@pytest.fixture
def session(compute):  # noqa: F811
    return compute.mirap_session


@pytest.mark.parametrize("tier", ["S", "XL"])
def test_central_differences(session, tier):
    """All groups of parameters move together; test_gradient compares each of them."""
    batch, model = make_batch(3), with_windows(Model(tier, 3))
    forces_by_differences(session, batch, model)
    gradient = model.run(session, batch)[4]
    along = np.random.default_rng(3).normal(size=gradient.shape)
    slope = 0.0
    parts, steps = model.split(gradient), model.split(along)
    for name, g in parts.items():  # as far in each group
        step = steps[name]
        step[...] = g / np.linalg.norm(g) + step / np.linalg.norm(step)
        slope += (g * step).sum()
    h = 5e-5
    loss = [
        model.run(session, batch, model.parameters + s * h * along)[0]
        for s in (1, -1, 2, -2)
    ]
    found = (8 * (loss[0] - loss[1]) - (loss[2] - loss[3])) / (12 * h)
    assert found == pytest.approx(slope, rel=1e-6)


@pytest.mark.parametrize("tier", ["S", "M", "L", "XL"])
def test_gpu(tier):
    on_gpu_as_processor(make_batch(3), with_windows(Model(tier, 3)))


@pytest.mark.parametrize("tier", ["S", "M", "L", "XL"])
def test_gradient(session, tier):
    of = {"zbl_takeover": [0.5, 0.6], "zbl_takeover_pairs": WINDOWS}
    model = mirap_model(tier, 3, **of)[0]
    ours = with_windows(Model(tier, 3)).architecture["takeover"]
    np.testing.assert_allclose(ours, model.architecture["takeover"], rtol=1e-14)
    check_gradient(session, tier, 3, **of)


def triangles(distances):
    """A batch of three atoms each, the first two at each of the distances."""
    neighbors, vectors, offsets = [], [], [0]
    for k, r in enumerate(distances):
        x = np.array([[0, 0, 0], [r, 0, 0], [0.4, 2.6, 0.3]])
        for i in range(3):
            for j in range(3):
                if i != j and np.linalg.norm(x[j] - x[i]) < RADIAL:
                    neighbors.append(3 * k + j)
                    vectors.append(x[j] - x[i])
            offsets.append(len(neighbors))
    count = len(distances)
    return {
        "species": np.zeros(3 * count, dtype=np.int32),
        "frames": 3 * np.arange(count + 1),
        "offsets": np.array(offsets),
        "neighbors": np.array(neighbors),
        "vectors": np.array(vectors),
        "energy": np.zeros(count),
        "forces": np.zeros((3 * count, 3)),
        "virial": np.zeros((count, 9)),
        "weight": np.ones(count),
        **{f"has_{x}": np.ones(count, dtype=np.uint8) for x in ("energy", "virial")},
        "has_forces": np.ones(3 * count, dtype=np.uint8),
    }


@pytest.mark.parametrize("tier", ["S", "XL"])
def test_through_the_window(session, tier):
    """The force along a pair against differences of the energy: beyond r_out, at it,
    inside, at r_out - w and below, where only ZBL depends on the distance."""
    model = with_windows(Model(tier, 1), {"Al-Al": [1.2, 2.4]}, ["Al"])
    h, centers = 1e-4, np.array([0.7, 1.3, 1.79, 1.8, 1.81, 2.0, 2.3, 2.4, 2.41, 2.9])
    steps = (0, 1, -1, 2, -2)
    found = model.run(
        session, triangles(np.concatenate([centers + s * h for s in steps]))
    )
    energies = found[1].reshape(5, -1)
    forces = found[2].reshape(-1, 3, 3)[: len(centers), 1, 0]
    slope = 8 * (energies[1] - energies[2]) - (energies[3] - energies[4])
    np.testing.assert_allclose(-slope / (12 * h), forces, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("tier", ["S", "XL"])
def test_beyond_the_angular_cutoff(session, tier):
    """Pairs that see a distance beyond the angular cutoff have no angular terms,
    closer than that cutoff or not."""
    model = with_windows(Model(tier, 1), {"Al-Al": [3.8, 4.8]}, ["Al"])
    batch = triangles([2.0, 3.0, ANGULAR - 1e-9, ANGULAR + 1e-9, 4.3])
    r = np.linalg.norm(batch["vectors"], axis=1)
    assert (r < ANGULAR).any() and (r > ANGULAR).any()
    first = model.run(session, batch)
    np.testing.assert_allclose(first[1][2], first[1][3], rtol=1e-7)
    gradient = model.split(first[4])
    others = model.parameters.copy()
    names = [f"{x}_ang" for x in ("w", "v", "u", "gamma", "beta")]
    for name in names + (["mp.w_mp"] if tier == "XL" else []):
        assert not gradient[name].any(), name
        model.split(others)[name][...] += 1.0
    second = model.run(session, batch, others)
    for a, b in zip(first[1:4], second[1:4]):
        np.testing.assert_array_equal(a, b)
    # while the radial terms do depend on their parameters
    assert gradient["w_rad"].any()


def test_same_bits_without_close_pairs():
    """Windows below all distances change no bit."""
    batch, model = make_batch(3), Model("XL", 3)
    expected = model.run(_core.testing.mirap_session, batch)
    close = with_windows(model, dict.fromkeys(WINDOWS, [0.1, 1.4]))
    for a, b in zip(close.run(_core.testing.mirap_session, batch), expected):
        np.testing.assert_array_equal(a, b)


def test_rejects_windows():
    model = Model("S", 2)
    for windows in (
        [1.0, 2.0],
        [1.0, 2.0, 1.0, 2.0, 1.0, 2.1, 1.0, 2.0],
        [2.0, 1.0] * 4,
    ):
        model.architecture["takeover"] = windows
        with pytest.raises(ValueError, match="of the ZBL takeover"):
            _core.testing.mirap_session(model.architecture)


def model_of(elements, **keys):
    return {
        "type_names": list(elements),
        "cutoff_radial": 6.0,
        **dict.fromkeys(takeover.KEYS),
        **keys,
    }


def pairs_at(pairs, elements):
    """Frames of a pair of atoms each."""
    frames = [
        mdapy.System([[1.0, 1, 1], [1.0 + r, 1, 1]], mdapy.Box(30.0), elements=[a, b])
        for a, b, r in pairs
    ]
    of = data.FrameSet(frames, "train")
    of.find_neighbors(elements, 6.0, 5.0, True)
    return of


def test_windows_of_the_frames(monkeypatch):
    """A window ends where ten pairs are closer: at bonds, at the cap, at the least
    end, at contacts, and at the cutoff for a pair that the frames hardly have."""
    elements = ["H", "O", "Al", "Ni"]
    radius = {e: COVALENT_RADII[SYMBOLS.index(e)] for e in elements}

    def at(a, b, x, count=10):
        s = radius[a] + radius[b]
        return [(a, b, (x + 0.005 - 0.001 * k) * s) for k in range(4)] + [
            (b, a, (x + 0.005) * s)
        ] * (count - 4)

    frames = pairs_at(
        [
            *at("H", "O", 0.93),
            *at("H", "H", 0.12),
            *at("Al", "Ni", 1.4),
            *at("Al", "Al", 0.6),
            *at("Ni", "Ni", 0.9, 9),
        ],
        elements,
    )
    monkeypatch.setattr(takeover, "_PAIRS", 7)
    model = model_of(elements, zbl_takeover_pairs={"O-O": [0.3, 0.9]})
    found = takeover.resolve(model, frames)
    windows = found["zbl_takeover_pairs"]
    assert found["zbl_takeover"] == [0.5, 0.6] and found["zbl_takeover_cap"] == 1.0
    assert "Al-Al" not in windows and windows["O-O"] == [0.3, 0.9]

    def window(a, b, x, outer=None):
        s = radius[a] + radius[b]
        outer = x * s if outer is None else outer
        return pytest.approx([outer - 0.1 * s, outer], abs=1e-4)

    assert windows["H-O"] == window("H", "O", 0.93)
    assert windows["H-H"] == window("H", "H", 0.3)
    assert windows["Al-Ni"] == window("Al", "Ni", 1.4)
    for pair in ("Ni-Ni", "H-Al"):
        assert windows[pair] == window(*pair.split("-"), None, 6.0)
    model["zbl_takeover_cap"] = 0.7
    lower = takeover.resolve(model, frames)["zbl_takeover_pairs"]
    assert lower["H-O"] == window("H", "O", 0.7)
    assert lower["Al-Ni"] == windows["Al-Ni"]

    counts = takeover.inside({**model, **found}, frames)
    assert counts[3, 3] == 9 and counts[0, 0] == 10
    assert counts[0, 1] < takeover.ENOUGH and counts[1, 1] == 0
    alone = data.FrameSet(
        [mdapy.System([[0.0, 0, 0]], mdapy.Box(20.0), elements=["Al"])], "x"
    )
    alone.find_neighbors(["Al"], 6.0, 5.0, True)
    assert takeover.resolve(model_of(["Al"]), alone)["zbl_takeover_pairs"] is None
    many = model_of(SYMBOLS[1:22])
    assert takeover.cap_of(many) == 0.6
    with pytest.raises(InvalidParameter, match="radii of H to Pu"):
        takeover.table(model_of(["Lr"], zbl_takeover=[0.5, 0.6]))


def test_windows_as_mirap():
    pytest.importorskip("mirap")
    import torch
    from mirap import takeover as theirs
    from mirap.model import MIRAPConfig

    rng = np.random.default_rng(8)
    names = ["H", "O", "Al", "Ni", "Zr"]
    frames = []
    for k in range(60):
        n, some = 12, rng.choice(names[: 3 + k % 2], 12)
        x, box = rng.uniform(0, 7.0, (n, 3)), mdapy.Box(7.0)
        frames.append(mdapy.System(x, box, elements=some))
    of = data.FrameSet(frames, "train")
    of.find_neighbors(names, 6.0, 5.0, True)
    count = np.diff(of.offsets)
    first = np.repeat(np.repeat(of.frames[:-1], of.sizes), count)
    batch = {
        "rij_rad": torch.from_numpy(of.vectors),
        "atom_types": torch.from_numpy(of.species).long(),
        "pair_i_rad": torch.from_numpy(np.repeat(np.arange(len(count)), count)),
        "pair_j_rad": torch.from_numpy(of.neighbors + first).long(),
    }
    counts = theirs.histogram([batch], names)
    for keys in (
        {},
        {"zbl_takeover_cap": 0.45},
        {"zbl_takeover_pairs": {"O-H": [0.4, 0.8]}},
    ):
        keys = {"zbl_takeover": "auto", "type_names": names, **keys}
        cutoffs = {"cutoff_radial": 6.0, "cutoff_angular": 5.0}
        config = MIRAPConfig.from_dict({**keys, **cutoffs, "preset": "S"})
        expected = theirs.resolve(config, counts)
        found = takeover.resolve(model_of(names, **keys), of)
        assert found == {key: getattr(expected, key) for key in takeover.KEYS}


@pytest.fixture(scope="module")
def frames():
    return labeled(36)


def test_training(compute, frames, tmp_path, monkeypatch, capsys):  # noqa: F811
    """With "auto": the model, going on, and what the folder tells of the windows."""
    model = {**ZBL, "zbl_takeover": "auto"}
    folder = tmp_path / "a"
    options = {"settings": {"model": model}, "log": True}
    part = train(folder, frames, max_hours=1e-9, **options)
    assert not part.finished
    printed = capsys.readouterr().out
    assert "ZBL takes over below the distances r_out of 3 pairs" in printed
    assert "Al-Ni" in printed and "warning" not in printed
    with open(folder / "input.toml", "rb") as file:
        table = tomllib.load(file)["model"]
    assert table["zbl_takeover"] == [0.5, 0.6] and table["zbl_takeover_cap"] == 1.0
    windows = table["zbl_takeover_pairs"]
    assert set(windows) == {"Al-Al", "Al-Ni", "Ni-Ni"}

    # other windows from the same frames, as another version might find
    with monkeypatch.context() as patch:
        patch.setattr(takeover, "ENOUGH", 40)
        with pytest.raises(InvalidParameter, match='"auto" gives other windows for'):
            train(folder, frames, **options)
    for change in (
        {"zbl_takeover_cap": 0.6},
        {"zbl_takeover_pairs": {"Al-Al": [0.5, 1.0]}},
        {"zbl_takeover": [0.4, 0.6]},
        {"zbl_takeover": None},
    ):
        with pytest.raises(InvalidParameter, match="has zbl_takeover"):
            train(folder, frames, settings={"model": {**model, **change}})
    found = train(folder, frames, **options)
    assert found.finished
    capsys.readouterr()
    assert train(folder, frames, **options).table.equals(found.table)
    assert "has ended" in capsys.readouterr().out

    # the windows by themselves are the same training
    given = {"settings": {"model": table}, "log": True}
    del table["type_names"]
    for key in CUTOFFS:
        del table[key]
    same = train_mirap(
        tmp_path / "b", frames, epochs=2, batch_size=7, **CUTOFFS, **given
    )
    for name, errors in found.errors.items():
        assert same.errors[name] == pytest.approx(errors, rel=1e-9)
    # and the model file has them
    assert "\ntakeover " in (folder / "mirap.txt").read_text()
    state = json.loads(str(np.load(folder / "training.npz")["state"]))
    assert state["identity"]["model"]["zbl_takeover_pairs"] == windows
    test = train(
        folder.with_name("c"), frames, test=frames[:4], settings={"model": model}
    )
    r = predict(frames[:4], MIRAP(test.model))
    error = np.abs(r.energy[:, 1] - r.energy[:, 0]).mean()
    assert error == pytest.approx(test.errors["test"]["energy_mae"], rel=1e-6)
    assert r.rmse()["forces"] == pytest.approx(
        test.errors["test"]["forces_rmse"], rel=1e-6
    )


def test_pairs_inside_given_windows(frames, tmp_path, monkeypatch, capsys):
    """The log tells of many pairs below r_out, and of each window only where there
    are few."""
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    model = {**ZBL, "zbl_takeover": [1.0, 1.3]}
    train(tmp_path / "a", frames, epochs=1, log=True, settings={"model": model})
    printed = capsys.readouterr().out
    assert (
        "warning 3 pairs of elements have 10 or more training pairs closer" in printed
    )
    assert "the network cannot correct ZBL there" in printed
    monkeypatch.setattr(training, "_LISTED", 2)
    train(tmp_path / "b", frames, epochs=1, log=True, settings={"model": model})
    assert "their windows: zbl_takeover and its pairs" in capsys.readouterr().out


def test_start(frames, tmp_path, monkeypatch):
    """A training from a model with a takeover keeps its windows, also with other
    frames; none can be added, changed or left out."""
    monkeypatch.setattr(training, "_backend", lambda: (_core.testing, False, "a test"))
    options = {"epochs": 1, "batch_size": 7, "log": False}
    for name, keys in (("with", {"zbl_takeover": "auto"}), ("without", {})):
        train_mirap(tmp_path / name, frames, preset="S", **options, settings={
            "model": {"mole_experts": False, "neurons": [8], **keys}, "train": {},
        }, cutoff_radial=4.5, cutoff_angular=3.8)  # fmt: skip
    first = tmp_path / "with" / "training.npz"
    was = json.loads(str(np.load(first)["state"]))["identity"]["model"]
    same = {key: was[key] for key in takeover.KEYS}
    of = {"preset": "S", "mole_experts": False, "neurons": [8]}
    for k, model in enumerate(({}, of, same, {**of, "zbl_takeover": [0.5, 0.6]})):
        folder = tmp_path / str(k)
        train_mirap(
            folder,
            labeled(6, 3),
            0.3,
            start=first,
            settings={"model": model},
            **options,
        )
        now = json.loads(str(np.load(folder / "training.npz")["state"]))
        assert {key: now["identity"]["model"][key] for key in takeover.KEYS} == same
        text = [(tmp_path / x / "mirap.txt").read_text() for x in ("with", str(k))]
        assert len({t[t.index("\ntakeover") :] for t in text}) == 1
    without = tmp_path / "without" / "training.npz"
    for start, value in (
        (first, "auto"),
        (first, [0.4, 0.6]),
        (first, False),
        (without, "auto"),
        (without, [0.5, 0.6]),
    ):
        with pytest.raises(InvalidParameter, match="start has zbl_takeover"):
            train_mirap(tmp_path / "x", frames, start=start, log=False,
                        settings={"model": {**of, "zbl_takeover": value}})  # fmt: skip
    train_mirap(tmp_path / "y", frames, start=without, **options,
                settings={"model": {"zbl_takeover": False}})  # fmt: skip


@pytest.mark.parametrize(
    "keys, match",
    [
        ({"zbl_takeover_cap": 0.8}, "cap needs zbl_takeover"),
        ({"zbl_takeover_pairs": {"Al-Ni": [1, 2]}}, "pairs needs zbl_takeover"),
        ({"zbl_takeover": "auto", "zbl": False}, "needs zbl, which alone"),
        ({"zbl_takeover": "on"}, 'must be "auto", false, or'),
        ({"zbl_takeover": 1.0}, 'must be "auto", false, or'),
        ({"zbl_takeover": [0.6, 0.5]}, 'must be "auto", false, or'),
        ({"zbl_takeover": "auto", "zbl_takeover_cap": 1.6}, "at most 1.5"),
        ({"zbl_takeover": "auto", "zbl_takeover_pairs": [1]}, "must be like"),
        ({"zbl_takeover": [0.5, 0.6], "xnet": {}}, "zbl_takeover with xnet"),
    ],
)
def test_rejects_settings(keys, match):
    with pytest.raises(InvalidParameter, match=match):
        settings.resolve({"preset": "S", **CUTOFFS}, {}, {"model": keys})


def test_rejects_x():
    """The kernels, too, whose equivariant layers see the true distances."""
    x = {"preset": "X", "cutoff_radial": 6.0, "cutoff_angular": 5.0}
    settings.resolve(x, {}, {"model": {"zbl_takeover": False}})
    with pytest.raises(InvalidParameter, match="zbl_takeover with xnet.*MIRAP-X"):
        settings.resolve(x, {}, {"model": {"zbl_takeover": "auto"}})
    with pytest.raises(ValueError, match="a ZBL takeover of MIRAP-X"):
        _core.testing.mirap_session(with_windows(Model("X", 3)).architecture)


def test_rejects_pairs():
    for pairs, match in (
        ({"Al-Fe": [1.0, 2.0]}, "'Al-Fe' is not two elements"),
        ({"Al-Ni": [2.0, 1.0]}, "a larger outer radius"),
        ({"Al-Ni": [1.0, 2.0], "Ni-Al": [1.0, 2.0]}, "given twice"),
    ):
        keys = {"zbl_takeover": [0.5, 0.6], "zbl_takeover_pairs": pairs}
        with pytest.raises(InvalidParameter, match=f"zbl_takeover_pairs: .*{match}"):
            takeover.table(model_of(["Al", "Ni"], **keys))
