# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The training of MIRAP models on the GPU, with the recipe of mirap."""

import functools
import json
import math
import os
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mdapy.calculators import _gpu
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import CancelToken, _native_token
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.io._files import open_output
from mdapy.mlip import _mirap_files as _files
from mdapy.mlip import _mirap_settings as _settings
from mdapy.mlip import _mirap_takeover as _takeover
from mdapy.mlip import _trainer
from mdapy.mlip._ahead import made_ahead
from mdapy.mlip._mirap_data import (
    EnergyShift,
    FrameSet,
    Measured,
    energy_references,
    last_shift,
    split,
)
from mdapy.mlip._mirap_settings import Default
from mdapy.mlip._mirap_start import Start, read_start

# the training errors of a larger set are those of so many frames
_SAMPLE = 50_000
# the scaling of the messages is that over so many atoms, or a few more
_MESSAGE_ATOMS = 300_000
# the learning rate from another model, where none is given
_START_LR = 3e-4
# the log has the takeover windows of so many pairs of elements
_LISTED = 15
# an element in fewer frames has a reference that may fit only these
_FEW = 10
_ERRORS = tuple(
    f"{name}_{kind}"
    for name in ("energy", "forces", "stress")
    for kind in ("rmse", "mae")
)
_COLUMNS = (
    *("epoch", "lr", "loss", "seconds"),
    *(f"{part}_{error}" for part in ("train", "valid") for error in _ERRORS),
)
_MODEL, _STATE, _RESULT = "mirap.txt", "training.npz", "result.json"


@dataclass(frozen=True)
class MIRAPTraining(Result):
    """A training of ``train_mirap``.

    Attributes
    ----------
    model : str
        The path of the file of the model, for ``mdapy.calculators.MIRAP`` and, but
        for MIRAP-X, the ``pair_style mirap/kk`` of LAMMPS.
    finished : bool
        Whether the last epoch was reached; False when ``max_hours`` ended the
        training before, and the same call goes on.
    errors : dict
        Of ``"train"``, ``"valid"`` and, where given, ``"test"`` the errors of the
        model: ``energy_rmse`` and ``energy_mae`` in eV per atom, ``forces_rmse``
        and ``forces_mae`` in eV/Å over the components, ``stress_rmse`` and
        ``stress_mae`` in GPa over the six components; NaN without labels.
    table : polars.DataFrame
        A row for each epoch with its errors: ``epoch``, the learning rate ``lr``
        at its end, the mean ``loss`` of its steps, and the errors by their names
        in ``errors`` after ``train_`` and ``valid_``.
    elements : tuple of str
        The elements of the model.
    frames : dict of int32
        The number of frames of each set.
    """

    model: str
    finished: bool
    errors: dict[str, dict[str, float]]
    table: pl.DataFrame
    elements: tuple[str, ...]
    frames: dict[str, int]


def _backend() -> tuple[Any, bool, str]:
    """The module of the sessions, whether they compute in single precision, and the
    name of the device."""
    part = _gpu.cuda()  # there is a GPU, or an error that says what is missing
    return _trainer.module(), True, part.device_name()


# parameters whose spread is one by the root of their first dimension
_BY_INPUTS = (
    *("w_rad", "w_ang", "v_rad", "v_ang", "mole_w1", "mole_w2"),
    *("mp.w_h1", "mp.w_h2", "mp.w_mp"),
)


def _start_values(shapes: Any, seed: int) -> np.ndarray:
    """The parameters before the training, drawn as mirap draws them but from
    numpy's generator."""
    # another stream than that of the order of the batches
    random = np.random.default_rng([seed, 1])
    values, inputs = [], {n: s[-1] for n, s in shapes if n.endswith(".weight")}
    for name, shape in shapes:
        value = np.zeros(shape)
        if name.startswith("xnet."):
            part = name.removeprefix("xnet.").split(".")
            if name == "xnet.type_emb":
                value = random.normal(size=shape)
            elif part[-1].startswith("xs_"):  # the scales; the weights of products 0
                value[...] = part[-1] != "xs_prodw"
            elif len(part) < 3 or part[2] not in ("mix", "ffn2", "vec"):
                # a layer starts as the identity: what it adds is 0
                limit = 1 / math.sqrt(
                    inputs[name.removesuffix("bias") + "weight"]
                    if name.endswith(".bias")
                    else shape[-1]
                )
                value = random.uniform(-limit, limit, shape)
        elif name.startswith("w_hidden"):  # the experts start equal
            value[...] = random.normal(size=shape[-2:]) / math.sqrt(shape[-2])
        elif "readout.probe" in name:
            q, r = np.linalg.qr(random.normal(size=shape))
            value = q * np.sign(np.diag(r))
        elif name in ("type_emb", "mole_emb"):
            value = random.normal(size=shape)
        elif name.startswith("u_"):
            value = 0.1 * random.normal(size=shape)
        elif name == "mp.type_emb_h":
            value = 0.5 * random.normal(size=shape)
        elif name in _BY_INPUTS:
            value = random.normal(size=shape) / math.sqrt(shape[0])
        values.append(value.ravel())
    return np.concatenate(values)


class _Training:
    """A training in its folder: from the start or from its last checkpoint, epoch
    by epoch, to the model and its errors."""

    def __init__(
        self,
        folder: Path,
        model: dict[str, Any],
        train: dict[str, Any],
        tier: dict[str, Any],
        sets: dict[str, FrameSet],
        backend: tuple[Any, bool, str],
        screen: bool,
        progress: Callable[[int, int], Any] | None,
        cancel: CancelToken | None,
        begin: float,
        start: Start | None = None,
        kept: Sequence[str] | None = None,
        lowered: bool = False,
    ):
        self.folder, self.model, self.train, self.tier = folder, model, train, tier
        self.sets, self.progress, self.cancel = sets, progress, cancel
        self.elements = tuple(model["type_names"])
        # the model to start from, the elements that the model file has, and whether
        # the learning rate is the default with start
        self.start, self.lowered = start, lowered
        self.kept = self.elements if kept is None else tuple(kept)
        # whether the takeover windows come from the frames, once these have their
        # neighbors
        self.auto = model["zbl_takeover"] == _takeover.AUTO
        if self.auto:
            model["zbl_takeover_cap"] = _takeover.cap_of(model)
        self.architecture = _trainer.architecture(
            tier,
            len(self.elements),
            model["cutoff_radial"],
            model["cutoff_angular"],
            _settings.zbl_table(model),
            None if self.auto else _takeover.table(model),
        )
        self.backend, self.screen = backend, screen
        self.begin = begin  # of the call, from which max_hours counts
        self.epoch = 0
        self.history: list[dict[str, float]] = []
        self.measured: dict[str, Measured] = {}
        self.saving: Future[None] | None = None  # the last checkpoint

    # -- the folder ----------------------------------------------------------

    @functools.cached_property
    def __identity(self) -> dict[str, Any]:
        """What a training that goes on must have as the one in the folder."""
        paths = ("train_xyz", "valid_xyz", "test_xyz")
        apart = {*_settings.IGNORED, *paths, "max_hours", "log_every"}
        train = {k: v for k, v in self.train.items() if k not in apart}
        frames = {name: of.fingerprint() for name, of in self.sets.items()}
        start = {}
        if self.start is not None:
            digest = f"sha256 {self.start.digest[:16]}"
            start = {"start": digest, "elements": list(self.kept)}
        return {"start": start, "model": self.model, "train": train, "frames": frames}

    def __read(self) -> dict[str, Any] | None:
        """The last checkpoint, checked to be of this training; None before the
        first one, also where a training ended before it."""
        path = self.folder / _STATE
        if not path.exists():
            # both come after the first checkpoint, unlike loss.out
            for name in (_MODEL, _RESULT):
                if (self.folder / name).exists():
                    raise InvalidParameter(
                        f"{self.folder} holds {name}, but {_STATE} is missing: put it back "
                        "to go on, or train in another folder"
                    )
            return None
        with np.load(path, allow_pickle=False) as file:
            found = dict(file)
        found.update(json.loads(str(found.pop("state"))))
        now = json.loads(json.dumps(self.__identity))
        was = {"start": {}, **found["identity"]}
        if self.auto and was["model"]["zbl_takeover"] == list(_takeover.DEFAULT):
            # the windows of the frames are compared when they are known
            windows = was["model"]["zbl_takeover_pairs"] or {}
            now["model"]["zbl_takeover"] = was["model"]["zbl_takeover"]
            if (now["model"]["zbl_takeover_pairs"] or {}).items() <= windows.items():
                now["model"]["zbl_takeover_pairs"] = windows or None
        for table in ("start", "model", "train"):
            for key in {**was[table], **now[table]}:
                a, b = was[table].get(key), now[table].get(key)
                if a != b:
                    reason = " (it sets the length of the cosine schedule)"
                    raise InvalidParameter(
                        f"the training in {self.folder} has {key} = {a!r}, not {b!r}"
                        f"{reason if key == 'epochs' else ''}: train in another folder"
                    )
        for name in {**was["frames"], **now["frames"]}:
            if was["frames"].get(name) != now["frames"].get(name):
                raise InvalidParameter(
                    f"the training in {self.folder} has other {name} frames: train in "
                    "another folder"
                )
        return found

    def __save(self) -> None:
        """Copies the state of the training for another thread that writes it while
        the training goes on, once the one before is written."""
        self.__saved()
        first, second, highest, steps = self.session.optimizer_state()
        state = {
            "identity": self.__identity,
            "epoch": self.epoch,
            "step": steps,
            "random": self.random.bit_generator.state,
        }
        history = [[row[c] for c in _COLUMNS] for row in self.history]
        arrays = {
            "parameters": self.session.parameters(),
            "e_ref": self.e_ref,
            "q_mean": self.q_mean,
            "q_inv_std": self.q_inv_std,
            "first": first,
            "second": second,
            "highest": highest,
            "history": np.array(history).reshape(-1, len(_COLUMNS)),
            "state": np.array(json.dumps(state)),
        }
        self.saving = self.writer.submit(self.__write, arrays)

    def __saved(self) -> None:
        """Waits until the last checkpoint is written, and raises what stopped it."""
        if self.saving is not None:
            self.saving.result()

    def __write(self, arrays: dict[str, np.ndarray]) -> None:
        """Writes a checkpoint, then the model: a training stopped between them
        writes the model when it goes on."""
        with open_output(self.folder / _STATE) as file:
            np.savez(file, **arrays)
        self.__write_model(arrays["parameters"], arrays["e_ref"])

    def __write_model(self, flat: np.ndarray, e_ref: np.ndarray) -> None:
        p, at = {}, 0
        for name, shape in self.shapes:
            size = math.prod(shape)
            p[name] = flat[at : at + size].reshape(shape)
            at += size
        _files.write_model(
            self.folder / _MODEL,
            self.elements,
            self.tier,
            self.architecture,
            p,
            e_ref,
            self.q_mean,
            self.q_inv_std,
            self.kept,
        )

    # -- batches -------------------------------------------------------------

    def __prepared(
        self, frames: FrameSet, lists: list[np.ndarray], weights: Callable[[int], Any]
    ) -> Iterator[tuple[np.ndarray, dict[str, Any], Any]]:
        """The frames of each list, their arrays and the batch of the session, made
        ahead by another thread."""

        def make(k: int) -> tuple[np.ndarray, dict[str, Any], Any]:
            chosen, batch = frames.batch(lists[k])
            return chosen, batch, self.session.prepare(batch, weights(k))

        return made_ahead(make, len(lists), self.cancel, "the training was cancelled")

    def __lists(self, frames: FrameSet, order: np.ndarray) -> list[np.ndarray]:
        return frames.batches(
            order, self.train["batch_size"], self.train["batch_atoms"]
        )

    def __measure(self, name: str, chosen: np.ndarray) -> dict[str, float]:
        """The errors of the model on some frames of a set; each frame is computed
        once for the same parameters."""
        frames = self.sets[name]
        measured = self.measured.setdefault(name, Measured(frames))
        lists = self.__lists(frames, chosen[~measured.known[chosen]])
        weights = [self.train[f"lambda_{x}"] for x in "efv"]
        with closing(self.__prepared(frames, lists, lambda _: weights)) as batches:
            for of, batch, prepared in batches:
                self.session.load(prepared)
                self.session.evaluate()
                _, energies, forces, virials, _ = self.session.outcome()
                measured.add(of, batch, energies, forces, virials)
        return measured.errors(chosen)

    def __sample(self, name: str) -> np.ndarray:
        """The frames of a set whose errors are told, as mirap draws them."""
        count, most = self.sets[name].count, self.train["valid_max_frames"]
        seed = self.train["seed"]
        if name == "train":
            most, seed = most or _SAMPLE, seed + 2
        if name == "test" or not 0 < most < count:
            return np.arange(count)
        random = np.random.default_rng(seed)
        return np.sort(random.choice(np.arange(count), most, replace=False))

    def __shift(self, change: np.ndarray) -> None:
        """Takes a change from the energy references."""
        self.e_ref = self.e_ref - change
        self.session.set_references(self.e_ref)
        for measured in self.measured.values():
            measured.energy -= measured.of.counts @ change

    # -- the training --------------------------------------------------------

    def __calibrate(self) -> None:
        """The mean of each feature over the atoms of the training, and the inverse
        of its range; then those of the messages, which the scaled features make,
        over the first of the batches."""
        frames = self.sets["train"]
        size = self.architecture["features"]
        self.q_mean, self.q_inv_std = np.zeros(size), np.ones(size)
        # in an order at random, for the first to be a sample
        random = np.random.default_rng(self.train["seed"] + 1)
        lists = self.__lists(frames, random.permutation(np.arange(frames.count)))
        messages, x = self.architecture["messages"], self.architecture["equivariant"]
        # those of the equivariant layers have norms of their own and stay as they are
        local = size - (messages["features"] if messages else x["channels"] if x else 0)
        self.__scale(slice(0, local), lists)
        if messages:
            atoms = np.cumsum([frames.sizes[chosen].sum() for chosen in lists])
            first = np.searchsorted(atoms, _MESSAGE_ATOMS) + 1
            self.__scale(slice(local, size), lists[:first])

    def __scale(self, part: slice, lists: list[np.ndarray]) -> None:
        """Sets the mean and the inverse of the range of some features to those over
        the frames of the lists."""
        self.session.set_model(self.parameters, self.e_ref, self.q_mean, self.q_inv_std)
        total, least, most, atoms = 0.0, np.inf, -np.inf, 0
        prepared = self.__prepared(self.sets["train"], lists, lambda _: [1.0] * 3)
        with closing(prepared) as batches:
            for _, batch, one in batches:
                self.session.load(one)
                mean, low, high = (x[part] for x in self.session.feature_ranges())
                total = total + len(batch["species"]) * mean
                atoms += len(batch["species"])
                least, most = np.minimum(least, low), np.maximum(most, high)
        scale = most - least
        scale[scale <= 1e-8 * max(scale.max(), 1e-30)] = 1.0
        self.q_mean[part], self.q_inv_std[part] = total / atoms, 1.0 / scale

    def __begin(self, state: dict[str, Any] | None) -> None:
        """The session, from the start or from a checkpoint."""
        module, single, _ = self.backend
        try:
            self.shapes = module.mirap_parameters(self.architecture)
            self.session = module.mirap_session(self.architecture, single)
        except ValueError as error:
            raise InvalidParameter(f"the model: {error}") from None
        self.random = np.random.default_rng(self.train["seed"])
        for name in ("train", "valid"):  # those of the test at the end
            self.__find_neighbors(self.sets[name])
        self.__takeover_lines()
        if state is None and self.start is not None:
            messages = self.architecture["messages"]
            layer = messages["features"] if messages else 0
            local = self.architecture["features"] - layer
            found = self.start.values(self.shapes, local, layer)
            self.parameters, self.e_ref, self.q_mean, self.q_inv_std = found
        elif state is None:
            self.e_ref = energy_references(self.sets["train"])
            self.parameters = _start_values(self.shapes, self.train["seed"])
            self.__calibrate()
        else:
            self.parameters, self.e_ref = state["parameters"], state["e_ref"]
            self.q_mean, self.q_inv_std = state["q_mean"], state["q_inv_std"]
            self.random.bit_generator.state = state["random"]
        self.session.set_model(self.parameters, self.e_ref, self.q_mean, self.q_inv_std)
        if state is not None:
            self.session.set_optimizer_state(
                state["first"], state["second"], state["highest"], state["step"]
            )
        elif self.start is not None:
            self.__refit_start()

    def __refit_start(self) -> None:
        """Fits the energy references of the model to start from to the frames: labels
        of other settings differ mostly by an energy for each element."""
        frames, log = self.sets["train"], self.log
        self.__measure("train", np.arange(frames.count))
        shift = last_shift(frames, self.measured["train"].energy)
        self.__shift(shift)
        counts = frames.counts[frames.has_energy != 0]
        held = (counts > 0).sum(axis=0)
        there = np.flatnonzero(held)
        if not len(there):
            log("start   energy references unchanged: no training frame has an energy")
        else:
            log(
                f"start   energy references refit (L1) on {len(counts):,} training frames, "
                "their change in eV (frames):"
            )
            changes = [
                f"{self.elements[t]} {-shift[t]:+.4f} ({held[t]:,})" for t in there
            ]
            for k in range(0, len(changes), 5):
                log(f"        {' · '.join(changes[k : k + 5])}")
            few = [self.elements[t] for t in there if held[t] < _FEW]
            if few:
                log(
                    f"warning fewer than {_FEW} frames have {' '.join(few)}: the energies of "
                    "these elements may fit only these frames"
                )
            if np.linalg.matrix_rank(counts[:, there]) < len(there):
                log(
                    "        the compositions of the frames do not determine the references "
                    "of the elements one by one"
                )
        for name in ("train", "valid"):
            errors = self.__measure(name, self.__sample(name))
            log(f"        {name:5} {_files.errors_line(errors)}")

    def __find_neighbors(self, frames: FrameSet) -> None:
        if not hasattr(frames, "vectors"):
            frames.find_neighbors(
                self.elements,
                self.model["cutoff_radial"],
                self.model["cutoff_angular"],
                self.backend[1],
                self.cancel,
            )

    def __one_epoch(self, step: int, steps: int) -> tuple[float, int, float]:
        """The steps of an epoch, from the number of the first and the steps of an
        epoch: the sum of the losses, the next step, and the last rate."""
        of, frames = self.train, self.sets["train"]
        epochs, first = of["epochs"], step
        lists = self.__lists(frames, self.random.permutation(np.arange(frames.count)))
        start = of["stage2_start"]
        second_stage = math.ceil(start * epochs * steps) if start > 0 else math.inf

        def weights(k: int) -> list[float]:
            factor = of["stage2_energy_factor"] if first + k >= second_stage else 1.0
            return [factor * of["lambda_e"], of["lambda_f"], of["lambda_v"]]

        shift, total, rate, every = EnergyShift(frames), 0.0, 0.0, of["log_every"]
        begin, atoms, recent = time.perf_counter(), 0, 0.0
        with closing(self.__prepared(frames, lists, weights)) as batches:
            for chosen, _, prepared in batches:
                rate = _trainer.learning_rate(
                    step, steps, epochs, of["lr"], of["lr_min"], of["warmup_epochs"]
                )
                self.session.load(prepared)
                loss = self.session.step()
                if not math.isfinite(loss):
                    kept = self.saving is not None or (self.folder / _STATE).exists()
                    raise CalculationFailed(
                        f"the loss is not finite in epoch {self.epoch + 1}: look for "
                        "wrong labels with mdapy.mlip.check_frames, or lower lr"
                        + (f"; the last checkpoint is in {self.folder}" if kept else "")
                    )
                shift.add(chosen, self.session.energies())
                self.session.update(rate, of["weight_decay"])
                total += loss
                step += 1
                atoms, recent = atoms + int(frames.sizes[chosen].sum()), recent + loss
                if every and step % every == 0:
                    done, spent = step - first, time.perf_counter() - begin
                    self.log(
                        f"  epoch {self.epoch + 1}/{epochs} · step {done:,}/{len(lists):,}"
                        f" · loss {recent / min(done, every):.4g}"
                        f" · {atoms / spent:,.0f} atoms/s"
                        f" · left {_files.clock(spent / done * (epochs * steps - step))}"
                    )
                    recent = 0.0
                if self.progress is not None:
                    self.progress(min(step, epochs * steps), epochs * steps)
        self.measured = {}
        self.__shift(shift.solve())
        return total, step, rate

    def run(self) -> MIRAPTraining:
        state = self.__read()
        ended = self.folder / _RESULT
        if state is not None:
            self.epoch = state["epoch"]
            self.history = [
                dict(zip(_COLUMNS, row)) for row in state["history"].tolist()
            ]
            if ended.exists():
                found = json.loads(ended.read_text(encoding="utf-8"))
                if found["finished"] and (self.folder / _MODEL).exists():
                    errors = {
                        k: _files.from_mirap(e) for k, e in found["errors"].items()
                    }
                    if self.screen:
                        print(f"the training in {self.folder} has ended", flush=True)
                    return self.__result(errors)
        begin = time.monotonic()
        if self.auto:
            self.__find_windows(state)
        ended.unlink(missing_ok=True)
        self.log = _files.Log(self.folder / "train.log", self.screen)
        _files.write_input(
            self.folder / "input.toml",
            {
                "model": {**self.model, "type_names": list(self.kept)},
                "train": self.train,
            },
            None if self.start is None else str(self.start.path),
        )
        _files.write_loss(self.folder / "loss.out", self.history)
        self.__head()
        self.__begin(state)
        if state is not None:
            # missing or older after a stop in __write
            self.__write_model(self.parameters, state["e_ref"])
        self.log(f"        neighbors and start in {time.monotonic() - begin:.1f} s")
        with ThreadPoolExecutor(1) as self.writer:
            self.__epochs(0 if state is None else state["step"])
            self.__saved()
        return self.__end(time.monotonic() - self.begin)

    def __find_windows(self, state: dict[str, Any] | None) -> None:
        """Puts the takeover windows of the training frames in the place of "auto";
        they must be those of the checkpoint."""
        frames = self.sets["train"]
        self.__find_neighbors(frames)
        found = _takeover.resolve(self.model, frames)
        if state is not None:
            was = state["identity"]["model"]["zbl_takeover_pairs"] or {}
            now = found["zbl_takeover_pairs"] or {}
            others = [key for key in {**was, **now} if was.get(key) != now.get(key)]
            if others:
                key = others[0]
                raise InvalidParameter(
                    f'zbl_takeover = "auto" gives other windows for {others} than the '
                    f"training in {self.folder} has, for {key} {now.get(key)}, not "
                    f"{was.get(key)}: train in another folder, or give the windows of its "
                    "input.toml"
                )
        # also in the identity, which holds this dict
        self.model.update(found)
        self.architecture["takeover"] = _takeover.table(self.model).ravel().tolist()

    def __takeover_lines(self) -> None:
        """What the log tells of the takeover windows and of the pairs in them."""
        windows = _takeover.table(self.model)
        if windows is None:
            return
        counts = _takeover.inside(self.model, self.sets["train"])
        names = {(a, b): f"{self.elements[a]}-{self.elements[b]}" for a, b in counts}
        self.log(
            f"        ZBL takes over below the distances r_out of {len(counts)} pairs of "
            f"elements · {sum(counts.values()):,} training pairs are closer"
        )
        if len(counts) <= _LISTED:
            for (a, b), count in counts.items():
                inner, outer = windows[a, b]
                self.log(
                    f"        {names[a, b]:5} {inner:.4f} to {outer:.4f} Å · {count:,} pairs"
                )
        else:
            self.log("        their windows: zbl_takeover and its pairs in input.toml")
        many = [pair for pair in counts if counts[pair] >= _takeover.ENOUGH]
        if many and not self.auto:
            most = max(many, key=counts.get)
            self.log(
                f"warning {len(many)} pairs of elements have {_takeover.ENOUGH} or more "
                f"training pairs closer than r_out, {names[most]} the most "
                f"({counts[most]:,}): the network cannot correct ZBL there"
            )

    def __head(self) -> None:
        """The first lines of the log."""
        import mdapy

        of, model, log = self.train, self.model, self.log
        single, device = self.backend[1:]
        log(
            f"system  MDAPY {mdapy.__version__} · {device} · "
            f"{'float32' if single else 'float64'} · seed {of['seed']} · "
            f"{time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        log(f"output  {self.folder}")
        sets = (
            f"{name} {s.count:,} frames ({s.frames[-1]:,} atoms)"
            for name, s in self.sets.items()
        )
        log(f"data    {' · '.join(sets)}")
        names = self.kept if len(self.kept) <= 12 else (f"{len(self.kept)} elements",)
        log(
            f"model   {' '.join(names)} · rc {model['cutoff_radial']:g} / "
            f"{model['cutoff_angular']:g} Å · widths {model['widths']}"
        )
        experts, mp, x = model["mole_experts"], model["mp"], model["xnet"]
        if mp:
            log(f"        a message layer · widths {mp['widths']}")
        if x:
            log(
                f"        MIRAP-X: {x['layers']} layers of {x['channels']} channels to degree "
                f"{x['l_max']} · rc {x['cutoff']:g} Å"
            )
        log(
            f"        fitting net {model['neurons']}"
            f"{f' · MoLE {experts} experts' if experts else ''}"
            f" · ZBL {'on' if self.architecture['zbl'] else 'off'}"
        )
        if self.start is not None:
            log(
                f"start   {self.start.path} · sha256 {self.start.digest[:16]} · "
                f"{len(self.elements)} elements, {len(self.kept)} of them in {_MODEL}"
            )

    def __epochs(self, step: int) -> None:
        of, frames = self.train, self.sets["train"]
        epochs, limit = of["epochs"], 3600 * of["max_hours"]
        steps = len(self.__lists(frames, np.arange(frames.count)))
        size, atoms = of["batch_size"], of["batch_atoms"]
        self.log(f"        {len(self.parameters):,} parameters")
        self.log(
            f"train   {epochs} epochs × {steps:,} steps of "
            f"{f'{atoms:,} atoms' if atoms else f'{size} frames'} · lr {of['lr']:.1e}"
            f"{' (default with start)' if self.lowered else ''} → "
            f"{of['lr_min']:.1e} · λ E/F/V {of['lambda_e']:g}/{of['lambda_f']:g}/"
            f"{of['lambda_v']:g}"
        )
        self.log(
            "        energy references: least squares on the epoch's residuals after "
            "each epoch; the final model's: an L1 refit on every training frame"
        )
        if self.epoch:
            self.log(f"resume  after epoch {self.epoch} of {epochs}")
        for line in ("", *_files.TABLE_HEAD):
            self.log(line)
        while self.epoch < epochs:
            start = time.monotonic()
            total, step, rate = self.__one_epoch(step, steps)
            self.epoch += 1
            now = time.monotonic()
            last = self.epoch == epochs
            stop = not last and 0 < limit < (now - self.begin) + (now - start)
            if last or stop or self.epoch % of["eval_every"] == 0:
                errors = {
                    f"{name}_{error}": value
                    for name in ("train", "valid")
                    for error, value in self.__measure(
                        name, self.__sample(name)
                    ).items()
                }
                row = {"epoch": self.epoch, "lr": rate, "loss": total / steps}
                seconds = time.monotonic() - start
                self.history.append({**row, "seconds": seconds, **errors})
                _files.write_loss(self.folder / "loss.out", self.history)
                self.log(_files.table_row(self.history[-1]))
            if last or stop or self.epoch % of["checkpoint_every"] == 0:
                self.__save()
            if stop:
                return

    def __end(self, seconds: float) -> MIRAPTraining:
        """The last change of the energy references, on all frames of the training,
        the model and its errors."""
        frames = self.sets["train"]
        start = time.monotonic()
        self.__measure("train", np.arange(frames.count))
        shift = last_shift(frames, self.measured["train"].energy)
        self.__shift(shift)
        refit = self.__refit_lines(frames, shift, time.monotonic() - start)
        # for a training that starts from this one; to go on needs those before
        with np.load(self.folder / _STATE, allow_pickle=False) as file:
            arrays = {**file, "e_ref_final": self.e_ref}
        with open_output(self.folder / _STATE) as file:
            np.savez(file, **arrays)
        self.__write_model(self.session.parameters(), self.e_ref)
        errors = {}
        for name, of in self.sets.items():
            self.__find_neighbors(of)
            errors[name] = self.__measure(name, self.__sample(name))
        self.__write_result(errors)
        epochs, log = self.train["epochs"], self.log
        log("")
        log(f"done    {self.epoch} of {epochs} epochs in {_files.clock(seconds)}")
        if self.epoch < epochs:
            log(
                f"stop    the next epoch would not fit in {self.train['max_hours']:g} h: "
                "the same call goes on"
            )
        for line in refit:
            log(line)
        for name, e in errors.items():
            log(f"        {name:5} {_files.errors_line(e)}")
        log(f"model   {self.folder / _MODEL}")
        return self.__result(errors)

    def __refit_lines(self, frames, shift: np.ndarray, seconds: float) -> list[str]:
        """What the log tells of the last change of the energy references."""
        has = frames.has_energy != 0
        start = f"final   epoch {self.epoch} · energy references "
        if not has.any():
            return [start + "unchanged: no training frame has an energy"]
        change = 1000 * np.abs(shift)
        held = (frames.counts[has] > 0).sum(axis=0)
        big = int(change.argmax())
        return [
            f"{start}refit (L1) on all {has.sum():,} training frames in {seconds:.1f} s",
            f"        their change: median {np.median(change[held > 0]):.2f} meV, largest "
            f"{change[big]:.1f} meV ({self.elements[big]}, in {held[big]:,} frames)",
        ]

    def __write_result(self, errors: dict[str, dict[str, float]]) -> None:
        import mdapy

        finished = self.epoch == self.train["epochs"]
        found = {
            "finished": finished,
            "epoch": self.epoch,
            "epochs": self.train["epochs"],
            "stopped": None if finished else "max_hours",
            "files": [_MODEL, "input.toml", "loss.out", "train.log", _STATE],
            "lammps_error": None,
            "frames": {name: of.count for name, of in self.sets.items()},
            "atoms": {name: int(of.frames[-1]) for name, of in self.sets.items()},
            "errors": {name: _files.to_mirap(e) for name, e in errors.items()},
            "units": {"E": "meV/atom", "F": "meV/Å", "S": "GPa"},
            "energy_references": {
                element: float(self.e_ref[self.elements.index(element)])
                for element in self.kept
            },
            "seed": self.train["seed"],
            "mdapy": mdapy.__version__,
        }
        text = json.dumps(found, indent=1, ensure_ascii=False, allow_nan=False)
        with open_output(self.folder / _RESULT) as file:
            file.write(text.encode() + b"\n")

    def __result(self, errors: dict[str, dict[str, float]]) -> MIRAPTraining:
        columns = [c for c in _COLUMNS if c != "seconds"]
        table = pl.DataFrame(
            {c: [row[c] for row in self.history] for c in columns},
            schema={c: pl.Int64 if c == "epoch" else pl.Float64 for c in columns},
            strict=False,
        )
        return MIRAPTraining(
            model=str(self.folder / _MODEL),
            finished=self.epoch == self.train["epochs"],
            errors=errors,
            table=table,
            elements=self.kept,
            frames={name: of.count for name, of in self.sets.items()},
        )


def _sources(
    given: dict[str, Any], table: dict[str, Any]
) -> tuple[Any, Any, float | None, Any]:
    """The frames of the training, those of the validation or the share held out,
    and those of the test: from the keywords or from [train], where they are put."""
    paths = {"train": "train_xyz", "valid": "valid_xyz", "test": "test_xyz"}
    share = None
    for name, key in paths.items():
        value = given[name]
        keys = (key, "valid_ratio") if name == "valid" else (key,)
        others = [k for k in keys if table[k]]
        if value is None or isinstance(value, Default):
            if len(others) > 1:
                raise InvalidParameter("give valid_xyz or valid_ratio, not both")
            if others:
                given[name] = table[others[0]]
            elif value is not None:
                given[name] = value.value
        elif others:
            raise InvalidParameter(
                f"{name} is given as an argument and {others[0]} in settings: give it once"
            )
        value = given[name]
        if name == "valid" and isinstance(value, (int, float, np.number)):
            share = float(value)
            if not 0 < share < 1:
                raise InvalidParameter(
                    f"valid must be frames or a share above 0 and below 1, not {value!r}"
                )
            table["valid_ratio"] = share
        elif isinstance(value, (str, os.PathLike)):
            table[key] = os.fspath(value)
    if given["train"] is None:
        raise InvalidParameter("train, the frames of the training, is missing")
    if share is None and given["valid"] is None:
        raise InvalidParameter("valid must be frames or the share of train held out")
    return given["train"], given["valid"], share, given["test"]


def _elements_from(start: Start, given: Any, sets: dict[str, FrameSet]) -> list[str]:
    """The elements that the model file has of a training from another model: those
    given, or those trained on. The energies of the others are not those of the new
    labels."""
    known, trained = start.model["type_names"], sets["train"].elements
    present = set().union(*(of.elements for of in sets.values()))
    unknown = sorted(present - set(known))
    if unknown:
        raise InvalidParameter(
            f"the frames have {unknown}, which the model of start does not know: train "
            "from scratch, without start"
        )
    if given is None and present > trained:
        raise InvalidParameter(
            f"no train frame has {sorted(present - trained)}, but those of valid or test "
            "do: leave these frames out, or give elements to keep them in the model"
        )
    kept = _settings.elements_of(given, present)
    unknown = [element for element in kept if element not in known]
    if unknown:
        raise InvalidParameter(f"elements: the model of start does not know {unknown}")
    return kept


def train_mirap(
    folder: str | os.PathLike,
    train: Sequence[System] | str | os.PathLike | None = None,
    valid: Any = Default(0.1),
    *,
    test: Sequence[System] | str | os.PathLike | None = None,
    preset: Any = Default("M"),
    elements: Sequence[str] | None = None,
    cutoff_radial: Any = Default(6.0),
    cutoff_angular: Any = Default(5.0),
    epochs: Any = Default(100),
    batch_size: Any = Default(8),
    batch_atoms: int | None = None,
    lr: Any = Default(4e-3),
    lr_min: Any = Default(2e-6),
    start: str | os.PathLike | None = None,
    max_hours: float | None = None,
    seed: Any = Default(0),
    settings: str | os.PathLike | dict[str, Any] | None = None,
    log: bool = True,
    progress: Callable[[int, int], Any] | None = None,
    cancel: CancelToken | None = None,
) -> MIRAPTraining:
    """Trains a MIRAP model on a GPU, with the recipe of the program mirap.

    The same call goes on from the last checkpoint in the folder, and returns at
    once when the training has ended.

    Parameters
    ----------
    folder : str or os.PathLike
        Where the training is, made if it is not there: the model ``mirap.txt``, the
        checkpoint ``training.npz``, the errors of each epoch in ``loss.out``, the
        lines printed in ``train.log``, the end in ``result.json``, and in
        ``input.toml`` every key of ``mirap train``.
    train : sequence of System, str or os.PathLike, optional
        The frames, or their extended XYZ file. Their labels are the info
        ``energy`` (eV), the column ``forces`` (eV/Å) and the info ``virial`` (eV)
        or else ``stress`` (GPa); a frame may lack any of them. The info ``weight``
        is that of a frame in the loss, 1 by default. May be missing only where
        ``settings`` has it.
    valid : sequence of System, str, os.PathLike or float64, optional
        The frames that only the errors are computed on, or the share of ``train``
        held out for them: of each set of elements and size, but none of frames of
        at most 4 atoms nor of kinds of fewer than 20 frames. Default 0.1.
    test : sequence of System, str or os.PathLike, optional
        Frames for the errors of the final model. Default none.
    preset : str, optional
        The size of the model, ``"S"``, ``"M"``, ``"L"`` or ``"XL"``, the last with a
        message layer, or ``"X"`` for MIRAP-X, with equivariant layers. Default ``"M"``.
    elements : sequence of str, optional
        The elements of the model, by default those of the frames by atomic number.
        With ``start``, those of its elements that ``mirap.txt`` has, by default the
        ones of ``train``.
    cutoff_radial, cutoff_angular : float64, optional
        The cutoffs in Å of the distances and of the angles. Default 6 and 5.
    epochs : int32, optional
        How often each frame is used. Default 100.
    batch_size : int32, optional
        The frames of a step. Default 8.
    batch_atoms : int32, optional
        About how many atoms a step has, instead of ``batch_size``. Default none.
    lr, lr_min : float64, optional
        The learning rate after the first epoch, and at the end. Default 4e-3, or
        3e-4 with ``start``, and 2e-6.
    start : str or os.PathLike, optional
        The model that the training starts from, for a fine-tuning: ``training.npz``
        of another folder, or a model of mirap converted by ``mirap export MODEL.pt
        --training MODEL.npz``. It has the settings of the model, and those given must
        agree. Its energy references are fitted to the frames before the first step.
        Default none: from new parameters.
    max_hours : float64, optional
        Ends the training before the epoch that would not fit in so many hours from
        the call; one epoch is always done. The last change of the energy references
        and the final errors come after: leave them time. Default none.
    seed : int32, optional
        Of the split, the first parameters and the order of the frames. Default 0.
    settings : str, os.PathLike or dict, optional
        The TOML file of a ``mirap train``, or a dict of its tables ``"model"`` and
        ``"train"``, for the keys that are no parameters here; a key given twice is
        an error. Keys that concern only how mirap runs are ignored: compile,
        device, accumulate and the like.
    log : bool, optional
        Whether to print what the training does, a line for each epoch; the file
        ``train.log`` has it either way. Default True.
    progress : callable, optional
        Called as ``progress(done, total)`` with the steps.
    cancel : CancelToken, optional
        Stops the training, which raises ``mdapy.errors.Cancelled``; the same call
        goes on from its last checkpoint.

    Returns
    -------
    MIRAPTraining
        The model and its errors.

    Raises
    ------
    InvalidParameter
        Without a GPU; for a setting that only mirap has; if the folder holds a
        training of other frames or settings; if no training can start from
        ``start``, or its model has other settings or not the elements.
    CalculationFailed
        If the loss is not finite.
    Cancelled
        If ``cancel`` was set.
    MemoryError
        If a step does not fit in the memory of the GPU.
    """
    begin = time.monotonic()
    backend = _backend()
    _native_token(cancel)
    folder = Path(folder)
    origin, lowered = None, False
    tables = dict(zip(("model", "train"), _settings.read(settings)))
    if start is not None:
        own = folder / _STATE
        if own.exists() and Path(start).exists() and own.samefile(start):
            raise InvalidParameter(
                f"start is the checkpoint of {folder} itself: train in another folder, or "
                "give the call of that training to go on with it"
            )
        origin = read_start(start)
        lowered = isinstance(lr, Default) and "lr" not in tables["train"]
        lr = Default(_START_LR) if lowered else lr
    model_keys = {
        "preset": preset,
        "type_names": elements,
        "cutoff_radial": cutoff_radial,
        "cutoff_angular": cutoff_angular,
    }
    train_keys = {
        "epochs": epochs,
        "batch_size": batch_size,
        "batch_atoms": batch_atoms,
        "lr": lr,
        "lr_min": lr_min,
        "max_hours": max_hours,
        "seed": seed,
    }
    model, table, tier = _settings.resolve(
        model_keys, train_keys, tables, None if origin is None else origin.model
    )
    given = {"train": train, "valid": valid, "test": test}
    train, valid, share, test = _sources(given, table)
    table["out_dir"] = str(folder)
    sets = {"train": FrameSet(train, "train")}
    if share is not None:
        whole = sets["train"]
        kept, held = split(whole, share, table["seed"])
        sets = {"train": whole.take(kept), "valid": whole.take(held)}
    else:
        sets["valid"] = FrameSet(valid, "valid")
    if test is not None:
        sets["test"] = FrameSet(test, "test")
    labels = sets["train"]
    if not any(
        has.any() for has in (labels.has_energy, labels.has_forces, labels.has_virial)
    ):
        raise InvalidParameter(
            "the train frames have no energy, forces, virial or stress"
        )
    if origin is None:
        present = set().union(*(of.elements for of in sets.values()))
        kept = _settings.elements_of(model["type_names"], present)
        model["type_names"] = kept
    else:
        kept = _elements_from(origin, model["type_names"], sets)
        model["type_names"] = origin.model["type_names"]
        others = [element for element in kept if element not in labels.elements]
        if others:
            warnings.warn(
                f"the model keeps {' '.join(others)}, which no train frame has: their "
                "energies stay in the convention of start, and their forces change without "
                "a label",
                stacklevel=2,
            )
    folder.mkdir(parents=True, exist_ok=True)
    training = _Training(
        folder,
        model,
        table,
        tier,
        sets,
        backend,
        bool(log),
        progress,
        cancel,
        begin,
        origin,
        kept,
        lowered,
    )
    try:
        return training.run()
    except MemoryError as error:
        if not str(error).startswith("the GPU ran out of memory"):
            raise  # of the host
        raise MemoryError(
            f"{error}. Steps of fewer atoms take less: a smaller batch_size or batch_atoms"
        ) from None
