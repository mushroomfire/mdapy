# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The gradient of the loss of the training of MIRAP models: against central
differences of the loss, against mirap where it is installed, and the GPU
against the processor."""

import itertools
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy import _core
from mdapy.errors import InvalidParameter
from mdapy.mlip import _trainer

RADIAL, ANGULAR = 5.0, 4.0
TIERS = ("S", "M", "L", "XL")
PLAIN = ("S0", "M0", "L0", "XL0")  # without experts
WEIGHTS = (20.0, 20.0, 5.0)  # of the energies, forces and virials


def gpu():
    """The module _train with a GPU to run on, or the test skipped."""
    try:
        found = _trainer.module()
    except InvalidParameter as error:
        pytest.skip(str(error))
    if found.device_count() == 0:
        pytest.skip("no GPU")
    return found


@pytest.fixture(params=["processor", "gpu"])
def compute(request):
    return (_core.testing if request.param == "processor" else gpu()).mirap_session


def zbl_table(types):
    """Constants of ZBL like those of light metals, the pairs of the first
    element with an inner radius."""
    zbl = np.empty((types, types, 4))
    zbl[...] = [2000.0, 8.0, 0.0, 2.2]
    zbl[0, :, 2] = zbl[:, 0, 2] = 1.0
    return zbl


def frame(rng, species, length):
    """Atoms at random in a periodic cube, none closer than 1.5 Å, with all
    neighbors within the radial cutoff, images too. No pair is near a cutoff,
    where the second derivative of the envelope jumps: central differences
    must not take a pair across."""
    while True:
        counts, neighbors, vectors = any_frame(rng, species, length)
        r = np.linalg.norm(np.reshape(vectors, (-1, 3)), axis=1)
        if all((np.abs(r - c) > 0.002).all() for c in (RADIAL, ANGULAR, 2.2)):
            return counts, neighbors, vectors


def any_frame(rng, species, length):
    images = np.array(list(itertools.product((-1, 0, 1), repeat=3))) * length
    positions = []
    while len(positions) < len(species):
        x = rng.uniform(0, length, 3)
        if all(np.linalg.norm(x - p + images, axis=1).min() > 1.5 for p in positions):
            positions.append(x)
    positions = np.array(positions)
    reach = range(-int(np.ceil(RADIAL / length)), int(np.ceil(RADIAL / length)) + 1)
    counts, neighbors, vectors = [], [], []
    for i in range(len(species)):
        first = len(neighbors)
        for j in range(len(species)):
            for shift in itertools.product(reach, repeat=3):
                d = positions[j] + np.array(shift) * length - positions[i]
                if (j != i or any(shift)) and np.linalg.norm(d) < RADIAL:
                    neighbors.append(j)
                    vectors.append(d)
        counts.append(len(neighbors) - first)
    return counts, neighbors, vectors


def make_batch(types, seed=1):
    """Six frames: two of one composition, one of fewer elements without
    forces, one with nothing but forces, an atom alone, and a cell so small that
    atoms are their own neighbors within both cutoffs."""
    rng = np.random.default_rng(seed)
    last = types - 1
    species = [
        [0, last // 2, last, last, 0, last // 2, 0],
        [last, 0, last // 2, last, 0, 0, last // 2],
        [0, last, 0, 0, last],
        [last, last // 2, 0, last // 2],
        [last],
        [0, last],
    ]
    counts, neighbors, vectors, first = [], [], [], 0
    for s, length in zip(species, (5.2, 5.6, 4.7, 4.4, 30.0, 3.4)):
        c, n, v = frame(rng, s, length)
        counts += c
        neighbors += [first + j for j in n]
        vectors += v
        first += len(s)
    sizes = [len(s) for s in species]
    n, count = sum(sizes), len(sizes)
    has_forces = np.repeat([1, 1, 0, 1, 1, 1], sizes)
    return {
        "species": np.concatenate(species).astype(np.int32),
        "frames": np.cumsum([0, *sizes]),
        "offsets": np.cumsum([0, *counts]),
        "neighbors": np.array(neighbors),
        "vectors": np.array(vectors),
        "energy": rng.normal(size=count),
        "forces": rng.normal(size=(n, 3)),
        "virial": rng.normal(size=(count, 9)),
        "weight": rng.uniform(0.5, 2.0, count),
        "has_energy": np.array([1, 1, 1, 0, 1, 1], dtype=np.uint8),
        "has_forces": has_forces.astype(np.uint8),
        "has_virial": np.array([1, 0, 1, 0, 0, 1], dtype=np.uint8),
    }


def ordered(batch, types, single=False, chosen=None):
    """The frames of a batch, or those chosen, as a session takes them."""
    of = np.repeat(np.arange(len(batch["weight"])), np.diff(batch["frames"]))
    of = np.repeat(of, np.diff(batch["offsets"]))
    chosen = list(range(len(batch["weight"]))) if chosen is None else chosen
    out = _core.training.frame_batch(
        batch["frames"],
        batch["species"],
        batch["offsets"],
        (batch["neighbors"] - batch["frames"][of]).astype(np.int32),
        batch["vectors"].astype(np.float32 if single else np.float64),
        chosen,
        types,
        ANGULAR,
    )
    for name in ("energy", "virial", "weight", "has_energy", "has_virial"):
        out[name] = batch[name].reshape(len(batch["weight"]), -1)[chosen].ravel()
    for name in ("forces", "has_forces"):
        out[name] = batch[name].reshape(len(batch["species"]), -1)[out["atoms"]]
    return out


class Model:
    """A tier with random parameters; a 0 after its name: without experts."""

    def __init__(self, tier, types, zbl=True, seed=2):
        rng = np.random.default_rng(seed)
        table = zbl_table(types) if zbl else None
        of = _trainer._TIERS[tier.rstrip("0")]
        if tier.endswith("0"):
            of = {**of, "experts": 0}
        self.architecture = _trainer.architecture(of, types, RADIAL, ANGULAR, table)
        self.shapes = dict(_core.testing.mirap_parameters(self.architecture))
        values = []
        for name, shape in self.shapes.items():
            scale = 0.1
            if name.startswith(("w_hidden", "mp.w_h")):
                scale = shape[-2] ** -0.5
            elif name.startswith(
                (
                    "w_rad",
                    "w_ang",
                    "v_",
                    "mole",
                    "readout.probe",
                    "mp.w_mp",
                    "mp.readout.p",
                )
            ):
                scale = 0.4
            values.append(rng.normal(0, scale, shape))
        self.parameters = np.concatenate([v.ravel() for v in values])
        features = self.architecture["features"]
        self.e_ref = rng.normal(size=types)
        self.q_mean = rng.normal(0, 0.3, features)
        self.q_inv_std = rng.uniform(0.2, 0.6, features)

    def split(self, flat):
        out, first = {}, 0
        for name, shape in self.shapes.items():
            size = int(np.prod(shape))
            out[name] = flat[first : first + size].reshape(shape)
            first += size
        assert first == len(flat)
        return out

    def run(self, compute, batch, parameters=None):
        session = self.session(compute, parameters)
        self.load(session, batch)
        session.step()
        return session.outcome()

    def load(self, session, batch, **options):
        batch = ordered(batch, self.architecture["types"], **options)
        session.load(session.prepare(batch, WEIGHTS))

    def session(self, compute, parameters=None, single=False):
        session = compute(self.architecture, single)
        p = self.parameters if parameters is None else parameters
        session.set_model(p, self.e_ref, self.q_mean, self.q_inv_std)
        return session


def difference(found, expected):
    """The largest error relative to the largest number expected."""
    return np.abs(found - expected).max() / np.abs(expected).max()


@pytest.mark.parametrize(
    "tier, types, zbl",
    [
        ("S", 1, True),
        ("S", 3, True),
        ("S", 3, False),
        ("M", 3, True),
        ("L", 3, True),
        ("XL", 3, True),
        *((tier, 3, True) for tier in PLAIN),
    ],
)
def test_gradient_central_differences(compute, tier, types, zbl):
    batch, model = make_batch(types), Model(tier, types, zbl)
    gradient = model.split(model.run(compute, batch)[4])
    rng = np.random.default_rng(3)
    for name, g in gradient.items():
        # along the gradient of the group and at random, for errors across it
        along = rng.normal(size=g.shape)
        along = g / np.linalg.norm(g) + along / np.linalg.norm(along)

        def loss(step):
            p = model.parameters.copy()
            model.split(p)[name][...] += step * along  # noqa: B023
            return model.run(compute, batch, p)[0]

        h = 2e-4
        slope = 8 * (loss(h) - loss(-h)) - (loss(2 * h) - loss(-2 * h))
        assert slope / (12 * h) == pytest.approx((g * along).sum(), rel=1e-6), name


@pytest.mark.parametrize("tier, types", [("M", 1), ("M", 3), ("XL", 1), ("XL", 3)])
def test_forces_central_differences(compute, tier, types):
    """The forces and the virial against the energy of moved atoms."""
    batch, model = make_batch(types), Model(tier, types)
    _, _, forces, virials, _ = model.run(compute, batch)
    rng = np.random.default_rng(4)
    n, h = len(batch["species"]), 2e-5
    centers = np.repeat(np.arange(n), np.diff(batch["offsets"]))
    of = np.repeat(np.arange(6), np.diff(batch["frames"]))
    move, strain = rng.normal(size=(n, 3)), rng.normal(size=(3, 3))

    def energies(step):
        d = batch["vectors"] + step * (move[batch["neighbors"]] - move[centers])
        moved = model.run(compute, batch | {"vectors": d})[1]
        strained = batch["vectors"] @ (np.eye(3) + step * strain)
        return moved, model.run(compute, batch | {"vectors": strained})[1]

    values = [energies(s * h) for s in (1, -1, 2, -2)]
    moved, strained = (
        (8 * (a - b) - (c - d)) / (12 * h) for a, b, c, d in zip(*values)
    )
    work = -np.bincount(of, (forces.reshape(n, 3) * move).sum(1))
    np.testing.assert_allclose(moved, work, rtol=1e-7, atol=1e-7)
    expected = -(virials.reshape(6, 3, 3) * strain).sum((1, 2))
    np.testing.assert_allclose(strained, expected, rtol=1e-7, atol=1e-7)


def test_zero_errors_have_no_slope(compute):
    batch, model = make_batch(3), Model("S", 3)
    _, energies, forces, virials, _ = model.run(compute, batch)
    exact = batch | {"energy": energies, "forces": forces, "virial": virials}
    loss, *_, gradient = model.run(compute, exact)
    # forces summed in another order on a GPU differ in their last digits
    assert loss < 1e-10
    if compute is _core.testing.mirap_session:
        assert loss == 0
        assert not gradient.any()


@pytest.mark.parametrize("tier", [*TIERS, *PLAIN])
def test_gpu_as_processor(tier):
    batch, model = make_batch(3), Model(tier, 3)
    expected = model.run(_core.testing.mirap_session, batch)
    found = model.run(gpu().mirap_session, batch)
    assert found[0] == pytest.approx(expected[0], rel=1e-12)
    for a, b in zip(found[1:4], expected[1:4]):
        assert difference(a, b) < 1e-10
    expected = model.split(expected[4])
    for name, g in model.split(found[4]).items():
        assert difference(g, expected[name]) < 1e-10, name


def mirap_model(tier, types, zbl=True):
    """A tier with random parameters, and the same model in mirap."""
    pytest.importorskip("mirap")
    import torch
    from mirap.model import MIRAPConfig, MIRAPModel

    settings = {
        "type_names": ["Al", "Ni", "Zr"][:types],
        "cutoff_radial": RADIAL,
        "cutoff_angular": ANGULAR,
        "preset": tier.rstrip("0"),
    }
    if tier.endswith("0"):
        settings["mole_experts"] = False
    if not zbl:
        settings["zbl"] = False
    theirs = MIRAPModel(MIRAPConfig.from_dict(settings), dtype=torch.float64)
    model = Model(tier, types, False)
    if zbl:
        tables = ("zizj", "a_inv", "rc_inner", "rc_outer")
        table = torch.stack([getattr(theirs, f"zbl_{t}_pair") for t in tables], -1)
        model.architecture["zbl"] = table.ravel().tolist()
    trained = {k: p for k, p in theirs.named_parameters() if p.requires_grad}
    assert {k: list(p.shape) for k, p in trained.items()} == model.shapes
    with torch.no_grad():
        for name, value in model.split(model.parameters).items():
            trained[name].copy_(torch.from_numpy(value))
        theirs.e_ref.copy_(torch.from_numpy(model.e_ref))
        local = len(theirs.q_mean)
        for name in ("mean", "inv_std"):
            values = torch.from_numpy(getattr(model, f"q_{name}"))
            getattr(theirs, f"q_{name}").copy_(values[:local])
            if tier.startswith("XL"):
                getattr(theirs.mp, f"m_{name}").copy_(values[local:])
        # mirap 1.1 holds the root of 2 of its Gram matrices in single precision
        # in a model of double precision too
        for name, scale in theirs.named_buffers():
            if "gram_scale" in name:
                scale[scale > 1] = 2**0.5
    return model, theirs, trained


def mirap_loss(theirs, batch):
    """The loss of mirap, and the energies, forces and virials."""
    import torch
    from mirap.model import energy_forces_virial, frame_composition
    from mirap.train import batch_terms, loss_from_terms

    t = {k: torch.from_numpy(np.asarray(v)) for k, v in batch.items()}
    species = t["species"].long()
    natoms = torch.diff(t["frames"])
    index = torch.repeat_interleave(torch.arange(6), natoms)
    i = torch.repeat_interleave(torch.arange(len(species)), torch.diff(t["offsets"]))
    j, vectors = t["neighbors"], t["vectors"]
    near = vectors.norm(dim=1) < ANGULAR
    pairs = (vectors, vectors[near], i, j, i[near], j[near], species)
    share = frame_composition(species, index, 6, theirs.num_types, torch.float64)
    e, f, w = energy_forces_virial(
        theirs, lambda a, b: theirs(a, b, *pairs[2:], comp=share), *pairs, True
    )
    labels = {
        "num_structures": 6,
        "struct_idx": index,
        "natoms": natoms.double(),
        "weight": t["weight"],
        "energy": t["energy"],
        "forces": t["forces"],
        "virial": t["virial"],
        "energy_mask": t["has_energy"].bool(),
        "force_mask": t["has_forces"].bool(),
        "virial_mask": t["has_virial"].bool(),
        "volumes": torch.ones(6, dtype=torch.float64),
    }
    loss = loss_from_terms(batch_terms(e, f, w, labels), WEIGHTS)
    energies = torch.zeros(6, dtype=torch.float64).index_add(0, index, e.detach())
    virials = torch.zeros(6, 9, dtype=torch.float64).index_add(0, index, w.detach())
    return loss, (energies, f.detach(), virials)


@pytest.mark.parametrize(
    "tier, types, zbl",
    [
        (tier, types, zbl)
        for tier in (*TIERS, *PLAIN)
        for types in (1, 3)
        for zbl in (True, False)
    ],
)
def test_gradient_as_mirap(compute, tier, types, zbl):
    model, theirs, trained = mirap_model(tier, types, zbl)
    import torch

    batch = make_batch(types)
    loss, values = mirap_loss(theirs, batch)
    gradient = torch.autograd.grad(loss, list(trained.values()))
    found = model.run(compute, batch)
    assert found[0] == pytest.approx(loss.item(), rel=1e-12)
    for ours, their in zip(found[1:4], values):
        assert difference(ours, their.numpy().ravel()) < 1e-10
    ours = model.split(found[4])
    for name, g in zip(trained, gradient):
        assert difference(ours[name], g.numpy()) < 1e-10, name


@pytest.mark.parametrize(
    "tier, types, steps",
    [(t, n, 1) for t in (*TIERS, *PLAIN) for n in (1, 3)] + [("S", 3, 20)],
)
def test_optimizer_as_mirap(compute, monkeypatch, tier, types, steps):
    """The optimizer and the schedule of mirap, its orthogonalization in double
    as the rest, over two batches in turn."""
    model, theirs, trained = mirap_model(tier, types)
    import torch
    from mirap.optim import HybridMuon

    monkeypatch.setattr(torch.Tensor, "float", torch.Tensor.double)
    named = [
        (n + ".bias" if n.startswith("b_hidden.") else n, p)
        for n, p in theirs.named_parameters()
    ]
    keep = ("gamma_", "beta_", "u_", "type_emb", "mole_", "bias", "xs_", "lin_w")
    optimizer = HybridMuon(named, 4e-3, 1e-3, adam_names=keep)
    batches = [make_batch(types), make_batch(types, seed=7)]
    session = model.session(compute)
    for step in range(steps):
        rate = _trainer.learning_rate(step, 4, 5, 4e-3, 2e-6, 1.0)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad()
        loss, _ = mirap_loss(theirs, batches[step % 2])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(theirs.parameters(), 10.0)
        assert norm > 10
        optimizer.step()
        model.load(session, batches[step % 2])
        assert session.step() == pytest.approx(loss.item(), rel=1e-7)
        assert session.update(rate, 1e-3) == pytest.approx(float(norm), rel=1e-6)
    found = model.split(session.parameters())
    start = model.split(model.parameters)
    for name, p in trained.items():
        change = p.detach().numpy() - start[name]
        # rounding grows from step to step, in mirap as here
        limit = 1e-9 if steps == 1 else 1e-5
        assert difference(found[name] - start[name], change) < limit, name


def test_schedule():
    rates = [_trainer.learning_rate(s, 10, 5, 4e-3, 2e-6, 1.0) for s in range(51)]
    assert rates[0] == pytest.approx(4e-4)
    assert max(rates) == rates[10] == pytest.approx(4e-3)
    assert rates[30] == pytest.approx((4e-3 + 2e-6) / 2)
    assert rates[50] == pytest.approx(2e-6)


@pytest.mark.parametrize("single", [False, True])
def test_optimizer_state(compute, single):
    """A session that goes on from the state of another takes the same steps."""
    batch, model = make_batch(3), Model("S", 3)

    def steps(session, count):
        for _ in range(count):
            model.load(session, batch, single=single)
            session.step()
            session.update(1e-3, 1e-3)

    whole = model.session(compute, single=single)
    steps(whole, 3)
    state = whole.optimizer_state()
    assert state[3] == 3
    other = model.session(compute, whole.parameters(), single)
    other.set_optimizer_state(*state)
    np.testing.assert_array_equal(other.parameters(), whole.parameters())
    steps(whole, 2)
    steps(other, 2)
    # in double precision the forces of a GPU depend on the order of its threads
    limit = 0 if single or compute is _core.testing.mirap_session else 1e-9
    assert difference(other.parameters(), whole.parameters()) <= limit
    with pytest.raises(ValueError, match="an update without a gradient"):
        whole.update(1e-3, 1e-3)
    with pytest.raises(ValueError, match="the size of the state"):
        whole.set_optimizer_state(state[0][1:], state[1], state[2], 1)


def test_evaluate_and_references(compute):
    batch, model = make_batch(3), Model("S", 3)
    session = model.session(compute)
    model.load(session, batch)
    loss = session.step()
    expected = session.outcome()
    assert session.evaluate() == pytest.approx(loss, rel=1e-13)
    found = session.outcome()
    assert len(found[4]) == 0
    np.testing.assert_allclose(found[2], expected[2], rtol=1e-9, atol=1e-12)
    session.set_references(model.e_ref + 1.0)
    session.evaluate()
    sizes = np.diff(batch["frames"])
    np.testing.assert_allclose(session.outcome()[1], expected[1] + sizes, rtol=1e-12)


@pytest.mark.parametrize("tier", ["S", "XL"])
def test_feature_ranges(compute, tier):
    """Against mirap, the standardization of the session undone."""
    model, theirs, _ = mirap_model(tier, 3)
    import torch

    batch = make_batch(3)
    session = model.session(compute)
    model.load(session, batch)
    vectors = torch.from_numpy(batch["vectors"])
    i = torch.from_numpy(
        np.repeat(np.arange(len(batch["species"])), np.diff(batch["offsets"]))
    )
    j, near = torch.from_numpy(batch["neighbors"]), vectors.norm(dim=1) < ANGULAR
    species = torch.from_numpy(batch["species"]).long()
    with torch.no_grad():
        pairs = (vectors, vectors[near], i, j, i[near], j[near])
        q = theirs.descriptor(*pairs, species)
        if tier == "XL":
            scaled = (q - theirs.q_mean) * theirs.q_inv_std
            q = torch.cat([q, theirs.mp.raw(scaled, species, *pairs)[0]], 1)
        q = q.numpy()
    for found, expected in zip(
        session.feature_ranges(), (q.mean(0), q.min(0), q.max(0))
    ):
        np.testing.assert_allclose(found, expected, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("tier", [*TIERS, *PLAIN])
def test_single_precision(compute, tier):
    batch, model = make_batch(3), Model(tier, 3)
    expected = model.run(_core.testing.mirap_session, batch)
    session = model.session(compute, single=True)
    model.load(session, batch, single=True)
    assert session.step() == pytest.approx(expected[0], rel=1e-5)
    found = session.outcome()
    for a, b in zip(found[1:4], expected[1:4]):
        assert 0 < difference(a, b) < 1e-5
    expected = model.split(expected[4])
    for name, g in model.split(found[4]).items():
        assert difference(g, expected[name]) < 1e-4, name


@pytest.mark.parametrize("tier", ["S", "XL"])
def test_the_same_bits(tier):
    """In single precision the order of the threads of a GPU changes nothing, nor
    does another batch in between."""
    batch, other, model = make_batch(3), make_batch(3, seed=7), Model(tier, 3)
    session = model.session(gpu().mirap_session, single=True)
    found = []
    for k in range(30):
        if k % 5 == 0:
            model.load(session, other, single=True)
            session.step()
            model.load(session, batch, single=True)
        session.step()
        found.append(session.outcome())
    for one in found[1:]:
        for name, a, b in zip(
            ("loss", "energies", "forces", "virials", "gradient"), found[0], one
        ):
            assert np.array_equal(a, b), name


@pytest.mark.parametrize("tier", ["S", "XL"])
def test_forces_of_any_size(compute, tier):
    """In single precision, through the size from which a force is no longer a sum
    of integers: none wraps. One that is not finite is seen in the loss."""
    batch, sizes = make_batch(3), []
    model = Model(tier, 3, zbl=False)
    start = model.parameters.copy()
    for scale in np.geomspace(1.0, 1e10, 31):
        model.parameters[:] = start
        for name in ("w_out", "lin_w"):
            model.split(model.parameters)[name][...] *= scale
        expected = model.run(_core.testing.mirap_session, batch)
        session = model.session(compute, single=True)
        model.load(session, batch, single=True)
        assert session.step() == pytest.approx(expected[0], rel=1e-5)
        assert difference(session.outcome()[2], expected[2]) < 1e-5
        sizes.append(np.abs(expected[2]).max())
    # an integer sum holds 1.3e8 eV/A
    assert sizes[0] < 1e2 and sizes[-1] > 1e9
    model.split(model.parameters)["w_out"][...] = 1e38
    session = model.session(compute, single=True)
    model.load(session, batch, single=True)
    assert not np.isfinite(session.step())


@pytest.mark.parametrize("size", [1.0, 1e-3])
def test_rounding_of_forces(size):
    """The sums of integers are as close to double precision as those of
    floating-point numbers, for small forces too."""
    found = []
    for seed in range(4):
        batch, model = make_batch(3, seed=seed), Model("S", 3, zbl=False)
        forces = model.run(_core.testing.mirap_session, batch)[2]
        for name in ("w_out", "lin_w"):
            model.split(model.parameters)[name][...] *= size / forces.std()
        exact = model.run(_core.testing.mirap_session, batch)[2]
        assert exact.std() == pytest.approx(size)
        for compute in (gpu().mirap_session, _core.testing.mirap_session):
            session = model.session(compute, single=True)
            model.load(session, batch, single=True)
            session.step()
            found.append(np.sqrt(np.mean((session.outcome()[2] - exact) ** 2)))
    integers, plain = np.sqrt(np.mean(np.reshape(found, (-1, 2)) ** 2, axis=0))
    print(f"{size:g} eV/Å: error {integers:.2e} with integers, {plain:.2e} without")
    assert integers <= 1.1 * plain  # the terms themselves are rounded otherwise


def test_session_of_many_steps(compute):
    """Batches of other sizes and other parameters leave nothing behind."""
    big, model = make_batch(3), Model("S", 3)
    small = make_batch(1, seed=5)
    session = model.session(compute)
    for batch, scale in ((big, 1.0), (small, 1.0), (big, 1.1), (big, 1.1), (big, 1.0)):
        p = scale * model.parameters
        session.set_model(p, model.e_ref, model.q_mean, model.q_inv_std)
        model.load(session, batch)
        for _ in range(2):
            session.step()
        for a, b in zip(session.outcome(), model.run(compute, batch, p)):
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-13)


def test_order_of_frames(compute):
    """The order of the frames changes nothing but the order of the results."""
    batch, model = make_batch(3), Model("S", 3)
    expected = model.run(compute, batch)
    session, order = model.session(compute), [3, 0, 4, 5, 2, 1]
    model.load(session, batch, chosen=order)
    session.step()
    found = session.outcome()
    assert found[0] == pytest.approx(expected[0], rel=1e-13)
    np.testing.assert_allclose(found[1], expected[1][order], rtol=1e-12)
    np.testing.assert_array_equal(session.energies(), found[1])
    assert difference(found[4], expected[4]) < 1e-12


def test_prepared_ahead(compute):
    """Batches prepared by another thread while the session takes steps."""
    model = Model("S", 3)
    batches = [make_batch(3, seed) for seed in (1, 7)] * 3
    session = model.session(compute)
    with ThreadPoolExecutor(1) as ahead:
        ready = [
            ahead.submit(lambda b: session.prepare(ordered(b, 3), WEIGHTS), batch)
            for batch in batches
        ]
        found = []
        for prepared in ready:
            session.load(prepared.result())
            found.append(session.step())
    expected = [model.run(compute, batch)[0] for batch in batches[:2]] * 3
    np.testing.assert_allclose(found, expected, rtol=1e-12)
    with pytest.raises(ValueError, match="a batch is loaded once"):
        session.load(prepared.result())


def test_rejects_what_does_not_fit():
    batch, model = make_batch(1), Model("S", 1)
    compute = _core.testing.mirap_session
    with pytest.raises(ValueError, match="the size of parameters"):
        model.run(compute, batch, model.parameters[1:])
    with pytest.raises(ValueError, match="an element the model does not have"):
        model.run(compute, batch | {"species": batch["species"] + 1})
    with pytest.raises(ValueError, match="another frame"):
        model.run(compute, batch | {"neighbors": batch["neighbors"] + 9})
    session = model.session(compute)
    for chosen, message in ([6], "the set does not have"), ([], "without atoms"):
        with pytest.raises(ValueError, match=message):
            model.load(session, batch, chosen=chosen)
    with pytest.raises(ValueError, match="the precision of the vectors"):
        model.load(session, batch, single=True)
    for call in (session.step, session.outcome):
        with pytest.raises(ValueError, match="needs a model and a batch"):
            call()


def test_readout_beyond_the_shared_memory():
    """Refused before the first step, on the GPU alone; the sizes of mirap fit."""

    def sessions(compute, tier, single):
        return compute(_trainer.architecture(tier, 2, RADIAL, ANGULAR, None), single)

    # 38 KiB in single precision, 77 in double precision
    wide = {**_trainer._TIERS["L"], "widths": (64, 64, 32, 16, 8)}
    wider = {**wide, "widths": (128, 128, 32, 16, 8)}
    sessions(_core.testing.mirap_session, wide, False)
    compute = gpu().mirap_session
    sessions(compute, wide, True)
    # 66 KiB in single precision, of the messages alone
    xl = _trainer._TIERS["XL"]
    messages = {**xl["messages"], "widths": (192, 32, 16, 16)}
    many = {**xl, "messages": messages}
    sessions(_core.testing.mirap_session, many, True)
    for tier, single in ((wide, False), (wider, True), (many, True)):
        with pytest.raises(ValueError, match="KiB of the shared memory of the GPU"):
            sessions(compute, tier, single)
    for tier in TIERS:
        for single in (True, False):
            sessions(compute, _trainer._TIERS[tier], single)


def test_too_little_memory():
    """What the pool of the GPU refuses is told in numbers; it then goes on."""
    compute = gpu().mirap_session
    many = _trainer.architecture("S", 10**7, RADIAL, ANGULAR, None)
    said = r"the GPU ran out of memory: .* MiB were asked for, and .* MiB are free"
    with pytest.raises(MemoryError, match=said):
        compute(many, False)
    Model("S", 1).run(compute, make_batch(1))


@pytest.mark.parametrize("built", [False, True])
def test_module_missing(monkeypatch, built):
    part = SimpleNamespace(__name__="mdapy._cuda") if built else None
    monkeypatch.setattr(_trainer._gpu, "module", lambda: part)
    monkeypatch.setitem(sys.modules, "mdapy._train", None)
    with pytest.raises(InvalidParameter, match="without the training|not installed"):
        _trainer.module()
