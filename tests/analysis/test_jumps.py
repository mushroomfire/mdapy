# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Jumps between sites against walks whose every jump is known (the kinetic
Monte Carlo of a vacancy and walks built here), exact correlation factors, a
NumPy reference of all atom-site distances, and OVITO's Wigner-Seitz cells."""

import math

import numpy as np
import pytest

import mdapy
from mdapy.analysis import AtomicJumps
from mdapy.build import add_vacancies, build_crystal
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.simulation.monte_carlo import VacancyJumpModel, vacancy_monte_carlo

A = 3.6
DT = 0.1


def fcc(repeat=(3, 3, 3), element="Cu"):
    return build_crystal("fcc", A, elements=element, repeat=repeat)


def frames_of(sites, occupied, reference, elements, *, noise=0.0, seed=0, time=True):
    """Systems with atom k on site occupied[t][k] in frame t, plus noise."""
    rng = np.random.default_rng(seed)
    result = []
    for t, where in enumerate(occupied):
        x = sites[where] + rng.normal(scale=noise, size=(len(where), 3))
        frame = mdapy.System(x, reference.box, elements=elements)
        result.append(frame.with_info({"time": t * DT}) if time else frame)
    return result


def neighbors_of(reference, count=None):
    """For each site, the other sites at the nearest distance, by brute force."""
    box = reference.box
    x = reference["positions"]
    d = x[None] - x[:, None]
    f = d @ np.linalg.inv(box.matrix)
    f -= np.round(f)
    r = np.linalg.norm(f @ box.matrix, axis=2)
    np.fill_diagonal(r, np.inf)
    return [np.flatnonzero(row < row.min() * 1.01) for row in r]


def vacancy_walk(near, atoms_sites, vacancy, steps, rng):
    """The occupied sites of each frame of a random walk of one vacancy, one
    jump a frame, and its jumps (frame, atom, from, to)."""
    where = np.array(atoms_sites)
    on = {int(s): k for k, s in enumerate(where)}
    occupied, jumps = [where.copy()], []
    for t in range(1, steps + 1):
        source = int(rng.choice(near[vacancy]))
        atom = on.pop(source)
        where[atom], on[vacancy] = vacancy, atom
        jumps.append((t, atom, source, vacancy))
        vacancy = source
        occupied.append(where.copy())
    return occupied, jumps


def listed(result, run=0):
    table = result.jumps
    table = table.filter(table["run"] == run)
    return sorted(zip(*(table[c].to_list() for c in ("frame", "atom", "from", "to"))))


def brute(frames, reference, radius, drift):
    """The sites of the atoms in every frame from all atom-site distances."""
    box = reference.box.matrix
    inverse = np.linalg.inv(box)
    sites = reference["positions"]
    d = sites[None] - sites[:, None]
    d = d - np.round(d @ inverse) @ box
    spacing = np.linalg.norm(d, axis=2)
    np.fill_diagonal(spacing, np.inf)
    spacing = spacing.min(axis=1)

    def apart(x):
        v = x[:, None] - sites[None]
        v = v - np.round(v @ inverse) @ box
        return v, np.linalg.norm(v, axis=2)

    offset = np.zeros(3)
    history, plain, outside = [], [], 0
    for t, frame in enumerate(frames):
        x = (frame["positions"] - frame.box.origin) @ np.linalg.inv(frame.box.matrix)
        x = x @ box + reference.box.origin
        for _ in range(3 if t == 0 and drift else 1):
            v, r = apart(x - offset)
            near = r.argmin(axis=1)
            mine = v[np.arange(len(x)), near]
            if t and radius is not None:
                far = r[np.arange(len(x)), near] >= radius * spacing[near]
                mine = np.where(
                    (far & (near != history[-1]))[:, None],
                    v[np.arange(len(x)), history[-1]],
                    mine,
                )
            if drift:
                delta = mine.mean(axis=0)
                offset = offset + delta
        v, r = apart(x - offset)
        near = r.argmin(axis=1)
        inside = r[np.arange(len(x)), near] < (radius or 0.5) * spacing[near]
        outside += int((~inside).sum())
        new = near if t == 0 or radius is None else np.where(inside, near, history[-1])
        history.append(new)
        plain.append(near)
    return np.array(history), np.array(plain), outside


# the walk of the kinetic Monte Carlo


def model(barriers):
    elements = list(barriers)
    zero = [0.0]
    return VacancyJumpModel(
        "fcc",
        elements,
        pairs={(a, b): zero for i, a in enumerate(elements) for b in elements[i:]},
        vacancy_pairs={e: zero for e in elements},
        barriers=barriers,
    )


def kmc(system, barriers, jumps, seed, temperature=1200.0):
    return vacancy_monte_carlo(
        system,
        model(barriers),
        temperature=temperature,
        jumps=jumps,
        vacancy_concentration=1 / (len(system) + 1),
        save_every=1,
        record_every=1,
        seed=seed,
    )


def walk_jumps(reference, start, states):
    """The jumps of the walk from the displacements of its states."""
    find = mdapy.analysis.WignerSeitz(reference)
    before, moved = find.compute(start).site, np.zeros((len(start), 3))
    jumps = []
    for t, state in enumerate(states, 1):
        changed = np.flatnonzero(
            np.abs(state["displacements"] - moved).max(axis=1) > 0.1
        )
        site = find.compute(state).site
        jumps += [(t, int(k), int(before[k]), int(site[k])) for k in changed]
        before, moved = site, state["displacements"]
    return sorted(jumps)


def alloy(reference, seed):
    rng = np.random.default_rng(seed)
    names = np.array(["Cu", "Ni"])[rng.permutation(len(reference)) % 2]
    return add_vacancies(reference.with_columns(element=names), 1, seed=1)


@pytest.mark.parametrize("two", [False, True])
def test_the_jumps_are_those_of_the_walk_and_its_rates_those_of_the_model(two):
    reference = fcc((4, 4, 4))
    barriers = {"Cu": 0.45, "Ni": 0.55} if two else {"Cu": 0.5}
    start = alloy(reference, 0) if two else add_vacancies(reference, 1, seed=1)
    temperature, count = 1200.0, 1200
    run = kmc(start, barriers, count, seed=5)
    found = AtomicJumps(reference).compute([start, *run.states], interval=1.0)
    truth = walk_jumps(reference, start, run.states)
    assert listed(found) == truth
    assert len(truth) == count
    last = run.records.row(-1, named=True)
    for element, part in zip(found.rates["element"], found.rates["count"]):
        assert part == last[f"jumps_{element}"]
    assert found.jumps["mechanism"].unique().to_list() == ["vacancy"]
    assert (found.vacancies == 1).all() and (found.interstitials == 0).all()
    assert found.multiple == 0 and found.crossings == count
    assert found.recrossing == 0
    assert found.returns == pytest.approx(1 / 12, abs=4 * math.sqrt(11 / 144 / count))
    # the vacancy sites form one path from the vacancy of the start
    path = found.vacancy_sites
    assert path["from"][1:].to_list() == path["to"][:-1].to_list()
    assert found.sites_at(0).tolist() == found.initial_sites[0].tolist()
    final = mdapy.analysis.WignerSeitz(reference).compute(run.system).site
    assert found.sites_at(count).tolist() == final.tolist()

    # the frames on a regular grid of the time of the walk, which is random
    time = run.records["time_s"].to_numpy() * 1e12
    step = time[-1] / (10 * count)
    at = np.searchsorted(time, np.arange(0, time[-1], step), side="right") - 1
    states = [start, *run.states]
    timed = AtomicJumps(reference).compute([states[k] for k in at], interval=step)
    assert len(timed.jumps) > 0.96 * count  # two jumps in one frame may undo
    for row in timed.rates.iter_rows(named=True):
        exact = 10.0 * math.exp(
            -barriers[row["element"]] / (8.617333262e-5 * temperature)
        )
        assert row["rate"] == pytest.approx(exact, abs=3 * row["error"])
        assert row["error"] == pytest.approx(math.sqrt(row["count"]) / row["time"])
        assert row["block_error"] == pytest.approx(row["error"], rel=0.9)
    if not two:
        row = timed.rates.row(0, named=True)
        assert row["per_atom"] == pytest.approx(12 * row["rate"] / len(start))
        assert row["per_vacancy"] == pytest.approx(12 * row["rate"])


# correlation factors


def box_walk(kind, repeat, jumps, seeds):
    """Runs of a random walk of a vacancy on sc or diamond."""
    reference = build_crystal(kind, A, elements="Si", repeat=repeat)
    near = neighbors_of(reference)
    runs = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        occupied, _ = vacancy_walk(near, range(1, len(reference)), 0, jumps, rng)
        runs.append(
            frames_of(reference["positions"], occupied, reference, "Si", time=False)
        )
    return reference, runs


@pytest.mark.parametrize(
    "kind, value",
    # the exact factor of an infinite lattice plus the shift of the box, from
    # windows of 400 jumps of a plain walk in the same box
    [("fcc", 0.787), ("bcc", 0.735), ("sc", 0.658), ("diamond", 0.504)],
)
def test_correlation_factors(kind, value):
    seeds, jumps = 14, 400
    if kind in ("fcc", "bcc"):
        lattice = {"fcc": 4, "bcc": 6}[kind]
        reference = build_crystal(kind, A, elements="Cu", repeat=(lattice,) * 3)
        start = add_vacancies(reference, 1, seed=1)
        runs = []
        for seed in range(seeds):
            result = vacancy_monte_carlo(
                start,
                VacancyJumpModel(
                    kind,
                    ["Cu"],
                    pairs={("Cu", "Cu"): [0.0]},
                    vacancy_pairs={"Cu": [0.0]},
                    barriers={"Cu": 0.3},
                ),
                temperature=1200,
                jumps=jumps,
                vacancy_concentration=1e-3,
                save_every=1,
                seed=seed,
            )
            runs.append([start, *result.states])
    else:
        repeat = {"sc": (8, 8, 8), "diamond": (4, 4, 4)}[kind]
        reference, runs = box_walk(kind, repeat, jumps, seeds)
    found = AtomicJumps(reference).compute(*runs, interval=1.0)
    assert len(found.jumps) == seeds * jumps
    # one window of 400 jumps scatters by 0.05 about the mean
    sigma = 0.05 / math.sqrt(seeds)
    assert found.correlation_factor == pytest.approx(value, abs=3 * sigma)
    assert found.correlation_factor_error == pytest.approx(sigma, rel=0.5)
    # the vacancy walks at random: 1, one window scatters by 0.8
    assert found.collective_factor == pytest.approx(1, abs=3 * 0.8 / math.sqrt(seeds))
    name = reference["element"][0]
    assert found.partial_correlation_factor == {name: found.correlation_factor}


def test_split_runs_and_too_few_for_an_error():
    reference = fcc()
    near = neighbors_of(reference)
    rng = np.random.default_rng(1)
    occupied, jumps = vacancy_walk(near, range(1, len(reference)), 0, 100, rng)
    frames = frames_of(reference["positions"], occupied, reference, "Cu")
    whole = AtomicJumps(reference).compute(frames)
    halves = AtomicJumps(reference).compute(frames[:51], frames[50:])
    assert whole.rates["count"].to_list() == halves.rates["count"].to_list() == [100]
    assert whole.rates["time"][0] == pytest.approx(halves.rates["time"][0])
    assert whole.time == pytest.approx(100 * DT) and halves.time == whole.time
    assert halves.num_frames == 102 and halves.run_frames.tolist() == [51, 51]
    assert listed(halves, 1) == sorted(
        (t - 50, k, a, b) for t, k, a, b in jumps if t > 50
    )
    short = AtomicJumps(reference).compute(frames[:4])
    assert math.isnan(short.correlation_factor_error)
    assert math.isnan(short.rates["block_error"][0])
    still = AtomicJumps(reference).compute([frames[0]] * 3, interval=1.0)
    assert len(still.jumps) == 0 and still.rates["count"].to_list() == [0]
    assert still.rates["rate"][0] == 0 and math.isnan(still.rates["error"][0])
    for value in (
        still.correlation_factor,
        still.collective_factor,
        still.recrossing,
        still.returns,
        still.multiple,
    ):
        assert math.isnan(value)


# positions that are not on the sites


def noisy_walk(reference, frames=60, noise=0.35, seed=3):
    """Frames of a vacancy walk, a jump every third frame, with noise, drift and
    a box that changes."""
    rng = np.random.default_rng(seed)
    near = neighbors_of(reference)
    occupied, _ = vacancy_walk(
        near, range(1, len(reference)), 0, frames // 3, np.random.default_rng(seed)
    )
    sites = reference["positions"]
    result = []
    for t in range(frames):
        x = sites[occupied[t // 3]] + rng.normal(scale=noise, size=(len(sites) - 1, 3))
        x = x + [0.02 * t, -0.015 * t, 0.01 * t]
        strain = np.eye(3) + 0.04 * math.sin(t / 7) * np.array(
            [[1, 0.3, 0], [0, -0.5, 0.2], [0, 0, 0.4]]
        )
        box = mdapy.Box(reference.box.matrix @ strain)
        x = box.wrap(x @ strain)[0]
        result.append(mdapy.System(x, box, elements="Cu").with_info({"time": t * DT}))
    return result


@pytest.mark.filterwarnings("ignore:.*in no core")
@pytest.mark.parametrize("radius, drift", [(0.4, True), (0.25, False), (None, True)])
def test_against_all_distances(radius, drift):
    reference = fcc()
    frames = noisy_walk(reference, noise=0.3)
    found = AtomicJumps(reference, radius=radius, remove_drift=drift).compute(frames)
    sites, plain, outside = brute(frames, reference, radius, drift)
    for t in range(len(frames)):
        assert found.sites_at(t).tolist() == sites[t].tolist(), t
    changed = int((sites[1:] != sites[:-1]).sum())
    assert len(found.jumps) == changed > 0
    assert found.crossings == int((plain[1:] != plain[:-1]).sum())
    assert found.outside == pytest.approx(outside / sites.size)
    assert found.recrossing == pytest.approx(1 - changed / found.crossings)


def test_what_changes_nothing():
    reference = fcc()
    frames = noisy_walk(reference, noise=0.15)
    analysis = AtomicJumps(reference)
    first = analysis.compute(frames)
    assert len(first.jumps) == 19
    rng = np.random.default_rng(0)
    order = rng.permutation(len(frames[0]))
    ids = np.arange(len(frames[0]))
    shuffled = [
        frames[0].with_columns(id=ids),
        *(f.with_columns(id=ids).gather(rng.permutation(len(f))) for f in frames[1:]),
    ]
    assert listed(analysis.compute(shuffled)) == listed(first)
    turned = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])
    scale = np.array([[1.03, 0, 0], [0.08, 0.96, 0], [-0.05, 0.02, 1.01]])

    def changed(system, move):
        box = mdapy.Box(system.box.matrix @ move)
        out = mdapy.System(system["positions"] @ move, box, elements="Cu")
        return out.with_info(system.info)

    for move, also_reference in ((scale, False), (turned, True)):
        new = [changed(f, move) for f in frames]
        r = changed(reference, move) if also_reference else reference
        assert listed(AtomicJumps(r).compute(new)) == listed(first)
    shifted = [
        f.with_columns(positions=f["positions"] + [0.4, -0.3, 0.2]) for f in frames
    ]
    assert listed(analysis.compute(shifted)) == listed(first)
    images = [
        f.with_columns(
            positions=f["positions"] + rng.integers(-2, 3, (len(f), 3)) @ f.box.matrix
        )
        for f in frames
    ]
    assert listed(analysis.compute(images)) == listed(first)
    assert listed(analysis.compute(iter(frames), interval=DT)) == listed(first)
    # a mask of all atoms, and indices
    assert listed(analysis.compute(frames, atoms=ids >= 0)) == listed(first)
    assert listed(analysis.compute(frames, atoms=order)) == listed(first)
    with mdapy.num_threads(3):
        assert listed(analysis.compute(frames)) == listed(first)


def test_without_affine_and_in_a_slab():
    reference = fcc()
    frames = noisy_walk(reference, noise=0.15)
    grown = [
        f.with_box(mdapy.Box(f.box.matrix * 1.15)).with_columns(
            positions=f["positions"] * 1.15
        )
        for f in frames
    ]
    assert listed(AtomicJumps(reference).compute(grown)) == listed(
        AtomicJumps(reference).compute(frames)
    )
    with pytest.raises(InvalidParameter, match="outside every core"):
        AtomicJumps(reference, affine=False).compute(grown)
    # open along z
    box = mdapy.Box(reference.box.matrix, pbc=(True, True, False))
    slab = mdapy.System(reference["positions"], box, elements="Cu")
    occupied = [np.arange(len(slab) - 1)] * 3
    still = frames_of(slab["positions"], occupied, slab, "Cu", noise=0.1)
    assert len(AtomicJumps(slab).compute(still).jumps) == 0


# events, several vacancies, sublattices


def built(reference, moves, elements="Cu", empty=(0,)):
    """Frames from a list of {atom: new site} for each step after the first."""
    n = len(reference)
    where = np.setdiff1d(np.arange(n), empty)
    occupied = [where.copy()]
    for step in moves:
        where = where.copy()
        for atom, site in step.items():
            where[atom] = site
        occupied.append(where)
    return frames_of(reference["positions"], occupied, reference, elements)


def test_mechanisms():
    reference = fcc()
    near = neighbors_of(reference)
    # atom k starts on site k + 1; site 0 is empty
    b = int(near[0][0])
    c = int(next(s for s in near[b] if s not in (0, b)))
    chain = [{b - 1: 0, c - 1: b}]  # two atoms in a row into the vacancy
    with pytest.warns(UserWarning, match="two atoms or more"):
        result = AtomicJumps(reference).compute(built(reference, chain))
    assert result.jumps["mechanism"].to_list() == ["vacancy"] * 2
    assert result.jumps["atoms"].to_list() == [2, 2]
    assert result.jumps["event"].to_list() == [0, 0]
    assert result.vacancy_sites.select("from", "to").rows() == [(0, c)]
    assert result.multiple == 1
    # a swap of two neighbors, then a ring of three
    p = 40
    q = int(near[p][0])
    r = int(np.intersect1d(near[p], near[q])[0])
    moves = [{p - 1: q, q - 1: p}, {p - 1: r, q - 1: q, r - 1: p}]
    with pytest.warns(UserWarning, match="two atoms or more"):
        result = AtomicJumps(reference).compute(built(reference, moves))
    assert result.jumps["mechanism"].to_list() == ["exchange"] * 5
    assert result.jumps["atoms"].to_list() == [2, 2, 3, 3, 3]
    assert result.vacancy_sites.is_empty()
    # a jump to a second neighbor: no neighbor step at one shell, one of two
    far = int(
        next(
            s
            for s in range(len(reference))
            if np.linalg.norm(reference["positions"][s] - reference["positions"][0])
            == pytest.approx(A)
        )
    )
    step = [{far - 1: 0}]
    one = AtomicJumps(reference).compute(built(reference, step))
    assert one.jumps.select("shell", "mechanism").row(0) == (0, "unknown")
    assert one.rates["count"].to_list() == [0]
    two = AtomicJumps(reference, shells=2).compute(built(reference, step))
    assert two.jumps.select("shell", "mechanism").row(0) == (2, "vacancy")
    assert two.rates["count"].to_list() == [0, 1]
    # 6 second neighbors of the vacancy, all occupied
    assert two.rates["time"][1] == pytest.approx(6 * DT)
    vector = two.jumps.select("x", "y", "z").to_numpy()[0]
    assert np.sort(np.abs(vector)) == pytest.approx([0, 0, A])


def test_a_frenkel_pair_is_counted_and_unknown():
    reference = fcc()
    near = neighbors_of(reference)
    a = 10
    b = int(near[a][0])
    frames = built(reference, [{a: b + 0}, {a: a}], empty=())
    result = AtomicJumps(reference).compute(frames)
    assert result.vacancies.tolist() == [0, 1, 0]
    assert result.interstitials.tolist() == [0, 1, 0]
    assert result.jumps["mechanism"].to_list() == ["unknown", "unknown"]
    assert result.vacancy_sites.is_empty()
    assert result.returns == 1


def test_two_vacancies():
    reference = fcc((4, 4, 4))
    near = neighbors_of(reference)
    rng = np.random.default_rng(7)
    empty = [0, 130]
    where = np.setdiff1d(np.arange(len(reference)), empty)
    on = {int(s): k for k, s in enumerate(where)}
    occupied, jumps = [where.copy()], []
    for t in range(1, 301):
        which = int(rng.integers(2))
        # a neighbor of one vacancy that has an atom
        source = int(rng.choice([s for s in near[empty[which]] if int(s) in on]))
        atom = on.pop(source)
        where[atom], on[empty[which]] = empty[which], atom
        jumps.append((t, atom, source, empty[which]))
        empty[which] = source
        occupied.append(where.copy())
    frames = frames_of(reference["positions"], occupied, reference, "Cu")
    result = AtomicJumps(reference).compute(frames)
    assert listed(result) == sorted(jumps)
    assert (result.vacancies == 2).all()
    row = result.rates.row(0, named=True)
    assert row["per_vacancy"] == pytest.approx(300 / (2 * 300 * DT))
    # one pair fewer where the two vacancies are neighbors
    pairs = [
        24 - 2 * int(np.isin(b, near[a]))
        for a, b in (np.setdiff1d(np.arange(len(reference)), w) for w in occupied[:-1])
    ]
    assert row["time"] == pytest.approx(sum(pairs) * DT)


def octahedral_sites(a, repeat):
    half = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    cells = np.indices((repeat,) * 3).reshape(3, -1).T
    x = (cells[:, None] + half[None] / 2).reshape(-1, 3) * a
    return mdapy.System(x, mdapy.Box(a * repeat), elements="C")


def test_a_lone_interstitial_on_its_sublattice():
    a, repeat = 2.87, 4
    iron = build_crystal("bcc", a, elements="Fe", repeat=(repeat,) * 3)
    sites = octahedral_sites(a, repeat)
    near = neighbors_of(sites)
    assert {len(k) for k in near} == {4}
    rng = np.random.default_rng(2)
    here, path = 5, [5]
    for _ in range(200):
        here = int(rng.choice(near[here]))
        path.append(here)
    frames = []
    for t, s in enumerate(path):
        drift = np.array([0.012, -0.01, 0.007]) * t  # more than a site apart
        x = np.vstack([iron["positions"], sites["positions"][s]])
        x = x + drift + rng.normal(scale=0.05, size=x.shape)
        names = ["Fe"] * len(iron) + ["C"]
        frames.append(
            mdapy.System(iron.box.wrap(x)[0], iron.box, elements=names).with_info(
                {"time": t * DT}
            )
        )
    carbon = np.array(frames[0]["element"]) == "C"
    result = AtomicJumps(sites).compute(frames, atoms=carbon)
    assert result.atoms.tolist() == [len(iron)]
    assert result.jumps["to"].to_list() == path[1:]
    assert result.jumps["element"].unique().to_list() == ["C"]
    assert result.jumps["mechanism"].unique().to_list() == ["vacancy"]
    assert result.vacancy_sites.is_empty()  # the sites are mostly empty
    row = result.rates.row(0, named=True)
    assert row["time"] == pytest.approx(4 * 200 * DT)  # its four neighbors
    assert row["rate"] == pytest.approx(200 / (4 * 200 * DT))
    assert row["per_atom"] == pytest.approx(200 / (200 * DT))
    assert math.isnan(row["per_vacancy"])
    assert result.returns == pytest.approx(0.25, abs=3 * math.sqrt(3 / 16 / 200))
    assert (result.vacancies == len(sites) - 1).all()
    # the drift of the iron is what is removed
    with pytest.warns(UserWarning, match="in no core"):
        stays = AtomicJumps(sites, remove_drift=False).compute(frames, atoms=carbon)
    assert stays.jumps["to"].to_list() != path[1:]


def test_elements_of_each_run():
    reference = fcc()
    near = neighbors_of(reference)
    runs = []
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        occupied, _ = vacancy_walk(near, range(1, len(reference)), 0, 40, rng)
        names = np.array(["Cu", "Ni"])[rng.permutation(len(reference) - 1) % 2]
        runs.append(
            (frames_of(reference["positions"], occupied, reference, names), names)
        )
    result = AtomicJumps(reference).compute(*(f for f, _ in runs))
    for k, (_, names) in enumerate(runs):
        mine = result.jumps.filter(result.jumps["run"] == k)
        assert mine["element"].to_list() == [names[i] for i in mine["atom"]]
    counts = {e: int((result.jumps["element"] == e).sum()) for e in ("Cu", "Ni")}
    assert dict(zip(result.rates["element"], result.rates["count"])) == counts
    assert set(result.partial_correlation_factor) == {"Cu", "Ni"}
    plain = [mdapy.System(f["positions"], f.box).with_info(f.info) for f in runs[0][0]]
    unnamed = AtomicJumps(reference).compute(plain)
    assert unnamed.jumps["element"].unique().to_list() == [""]
    assert unnamed.partial_correlation_factor == {}


@pytest.mark.filterwarnings("ignore:.*in no core", "ignore:.*two atoms or more")
@pytest.mark.parametrize("affine", [False, True])
def test_plain_cells_are_those_of_ovito(affine):
    pytest.importorskip("ovito")
    from ovito.modifiers import WignerSeitzAnalysisModifier
    from ovito.pipeline import ReferenceConfigurationModifier

    from ovito_reference import ovito_compute, ovito_source

    reference = fcc()
    frames = noisy_walk(reference, frames=30, noise=0.5)
    result = AtomicJumps(
        reference, radius=None, affine=affine, remove_drift=False
    ).compute(frames)
    mapping = ReferenceConfigurationModifier.AffineMapping
    modifier = WignerSeitzAnalysisModifier(
        affine_mapping=mapping.ToReference if affine else mapping.Off
    )
    modifier.reference = ovito_source(reference)
    for t, frame in enumerate(frames):
        data = ovito_compute(frame, modifier)
        mine = np.bincount(result.sites_at(t), minlength=len(reference))
        np.testing.assert_array_equal(mine, data.particles["Occupancy"], str(t))
        assert result.vacancies[t] == data.attributes["WignerSeitz.vacancy_count"]
        assert (
            result.interstitials[t] == data.attributes["WignerSeitz.interstitial_count"]
        )
    assert result.vacancies.max() > 1  # noise enough for false Frenkel pairs


# refusals


def test_a_box_thinner_than_the_sites_are_apart():
    box = mdapy.Box([1.0, 1.0, 20.0])
    sites = mdapy.System(np.array([[0, 0, 0], [0, 0, 10.0]]), box, elements="H")
    frames = [
        mdapy.System(np.array([[0, 0, z]]), box, elements="H") for z in (0.5, 9.8)
    ]
    result = AtomicJumps(sites).compute(frames, interval=1.0)
    assert result.jumps.select("from", "to", "shell").rows() == [(0, 1, 1)]
    assert result.jumps["mechanism"].to_list() == ["vacancy"]


def test_refusals():
    reference = fcc()
    frames = built(reference, [{}] * 3)
    for radius in (0.0, 0.6, -1, "x"):
        with pytest.raises(InvalidParameter, match="radius"):
            AtomicJumps(reference, radius=radius)
    for shells in (0, 1.5):
        with pytest.raises(InvalidParameter, match="shells"):
            AtomicJumps(reference, shells=shells)
    one = mdapy.System(np.zeros((1, 3)), mdapy.Box(3.0), elements="Cu")
    with pytest.raises(InvalidParameter, match="two sites or more"):
        AtomicJumps(one)
    twice = mdapy.System(np.zeros((2, 3)), mdapy.Box(3.0), elements="Cu")
    with pytest.raises(InvalidParameter, match="one place"):
        AtomicJumps(twice)
    analysis = AtomicJumps(reference)
    assert repr(analysis) == (
        "AtomicJumps(sites=108, radius=0.4, shells=1, affine=True, remove_drift=True)"
    )
    with pytest.raises(InvalidParameter, match="no frames"):
        analysis.compute()
    with pytest.raises(InvalidParameter, match="two or more"):
        analysis.compute(frames[:1], interval=1.0)
    with pytest.raises(InvalidParameter, match="has 0 frames"):
        analysis.compute([], interval=1.0)
    with pytest.raises(InvalidParameter, match="selects no atom"):
        analysis.compute(frames, atoms=np.zeros(len(frames[0]), dtype=bool))
    open_box = mdapy.Box(reference.box.matrix, pbc=False)
    with pytest.raises(InvalidParameter, match="periodicity"):
        analysis.compute([f.with_box(open_box) for f in frames])
    uneven = [f.with_info({"time": t}) for f, t in zip(frames, (0, 1, 3, 4))]
    with pytest.raises(InvalidParameter, match="equally apart"):
        analysis.compute(uneven)
    fewer = [*frames[:2], frames[2].gather(np.arange(100))]
    with pytest.raises(InvalidParameter, match="100 atoms"):
        analysis.compute(fewer)
    crowded = mdapy.System(
        np.vstack([reference["positions"], [[0.9, 0.9, 0.9]]]),
        reference.box,
        elements="Cu",
    )
    with pytest.raises(InvalidParameter, match="WignerSeitz"):
        analysis.compute([crowded] * 2, interval=1.0)
    between = reference.with_columns(positions=reference["positions"] + A / 4)
    with pytest.raises(InvalidParameter, match="outside every core"):
        AtomicJumps(reference, remove_drift=False).compute([between] * 2, interval=1.0)


def test_melting_progress_and_cancel():
    reference = fcc()
    frames = built(reference, [{}] * 5)
    hot = [frames[0], *noisy_walk(reference, frames=9, noise=0.6)[1:]]
    with pytest.warns(UserWarning, match="in no core"):
        AtomicJumps(reference).compute(hot, interval=1.0)
    seen = []
    AtomicJumps(reference).compute(
        frames, progress=lambda done, total: seen.append((done, total))
    )
    assert seen[-1] == (6, 6)
    token = mdapy.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        AtomicJumps(reference).compute(frames, cancel=token)
    result = AtomicJumps(reference).compute(frames)
    for run, frame in ((1, 0), (0, 6), (0, -1), (-1, 0)):
        with pytest.raises(InvalidParameter, match="no "):
            result.sites_at(frame, run)
