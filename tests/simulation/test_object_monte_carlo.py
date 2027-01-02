# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Object kinetic Monte Carlo: against exact laws of diffusion and reaction, the law of
mass action and cluster dynamics. Every case has a fixed seed, and a tolerance of 4 to 5
standard errors, so that other last digits do not fail it."""

import io
import itertools
import math
import threading

import numpy as np
import pytest

import mdapy
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.simulation.monte_carlo import DamageEvents, object_monte_carlo
from mdapy.simulation.rate_theory import (
    DefectClusters,
    Stage,
    capillary_law,
    cluster_dynamics,
)

VOLUME = 11.8
KT = mdapy.units.BOLTZMANN
SPHERE = (3 * VOLUME / (4 * np.pi)) ** (1 / 3)
STILL = DefectClusters([1.0], [], [])
WALKER = DefectClusters([1.0], 1.0, [0.0])  # 1e12 Å²/s, and two do not react
PS = 1e-12


def run(vacancies, interstitials, stages, box, **options):
    sides = (box,) * (2 if "thickness" in options else 3)
    options.setdefault("volume", VOLUME)
    return object_monte_carlo(vacancies, interstitials, stages, box=sides, **options)


def within(values, exact, errors=5):
    """Whether the mean of the runs, along the first axis, is the exact one."""
    values = np.asarray(values, float)
    error = values.std(axis=0, ddof=1) / math.sqrt(len(values))
    return np.all(np.abs(values.mean(axis=0) - exact) < errors * error)


@pytest.mark.parametrize("apart", [6.0, 10.0, 25.0])
def test_a_pair_meets_with_the_chance_of_the_exact_solution(apart):
    reach, square = 5.0, [10.0, 100.0]  # Dt
    pair = ([[0, 0, 0], [0, apart, 0]], [-1, 1])
    out = run(
        STILL,
        WALKER,
        Stage(square[1] * PS, 300.0),
        3000.0,
        recombination_distance=reach,
        initial=pair,
        times=[square[0] * PS],
        runs=20000,
    )
    chance = [
        reach / apart * math.erfc((apart - reach) / math.sqrt(4 * s)) for s in square
    ]
    error = np.sqrt(np.multiply(chance, np.subtract(1, chance)) / 20000)
    # two react a thousandth of the distance before they touch
    close = np.abs(out.recombined[:, 1:].mean(axis=0) - chance) < 5 * error + 1e-3
    assert close.all()


@pytest.mark.parametrize(
    "box, square", [(1000.0, 60.0), (1000.0, 2000.0), (300.0, 2000.0)]
)
def test_a_free_walk_is_gaussian(box, square):
    # spheres of an eighth of the box: interrupted early, later, and left several times
    start = np.full((1, 3), 150.0)
    out = run(
        None,
        WALKER,
        Stage(square * PS, 300.0),
        box,
        initial=(start, [1]),
        times=[],
        runs=20000,
    )
    moved = np.array([t["x", "y", "z"].to_numpy()[0] for t in out.final]) - start
    moved -= box * np.rint(moved / box)
    for wave in (1, 2, 4):
        mean = np.exp(-4 * np.pi**2 * wave**2 * square / box**2)
        assert within(np.cos(2 * np.pi * wave * moved / box), mean)
    assert within(moved, 0.0)
    if box == 1000:
        r2 = (moved**2).sum(axis=1)
        assert within(r2, 6 * square)
        assert within(r2**2, 60 * square**2)


def targets(vacancies, size, capacity, constant, walkers, box, square, **options):
    """The chance that none of so many walkers at random places has reached a target."""
    atoms = box**3 / VOLUME
    runs = options.pop("runs", 2000)
    out = run(
        vacancies,
        WALKER,
        Stage(square[-1] * PS, 300.0),
        box,
        initial={-size: 1 / atoms, 1: walkers / atoms},
        times=np.array(square[:-1]) * PS,
        runs=runs,
        **options,
    )
    square = np.array(square)
    swept = 4 * np.pi * capacity * square + 8 * capacity**2 * np.sqrt(np.pi * square)
    chance = (1 - (swept + constant) / box**3) ** walkers
    found = (out.recombined[:, 1:] == 0).mean(axis=0)
    return found, chance, np.sqrt(chance * (1 - chance) / runs)


@pytest.mark.parametrize("walkers", [20, 300])
def test_still_targets_in_a_gas_of_walkers(walkers):
    reach = 8.0
    square = np.array([1.0, 4.0, 10.0]) * (60.0 if walkers == 20 else 1.5)
    found, chance, error = targets(
        STILL,
        1,
        reach,
        4 / 3 * np.pi * reach**3,
        walkers,
        130.0,
        square,
        recombination_distance=reach,
    )
    assert 0.02 < chance[-1] < 0.5
    assert np.all(np.abs(found - chance) < 4.5 * error)


@pytest.mark.parametrize("efficiency", [1.0, 1.3])
def test_a_loop_absorbs_as_a_ring(efficiency):
    burgers, size, contact = 2.5, 300, 2.0
    loops = DefectClusters(
        np.ones(size),
        [],
        [],
        shape="loop",
        burgers=burgers,
        efficiency=(1.0, efficiency),
    )
    ring, tube = math.sqrt(size * VOLUME / (np.pi * burgers)), SPHERE + contact
    # the capacity of a torus by its series in toroidal functions, as quadratures
    capacity = efficiency * torus(ring, tube)
    square = [1500.0, 5000.0, 12000.0]
    found, chance, error = targets(
        loops, size, capacity, 0.0, 20, 400.0, square, contact=contact, runs=4000
    )
    constant = 4 / 3 * np.pi * (efficiency * ring) ** 3 / 400.0**3 * 20  # at most
    assert np.all(np.abs(found - chance) < 4.5 * error + 0.5 * constant * chance)


def torus(ring, tube):
    """The capacity of a torus, by charges on rings around its surface."""
    n = 40
    angle = 2 * np.pi * (np.arange(n) + 0.5) / n
    rho, z = ring + tube * np.cos(angle), tube * np.sin(angle)
    inner = 0.9  # the charges inside, where the potential on the surface is smooth
    a, b = ring + inner * tube * np.cos(angle), inner * tube * np.sin(angle)
    turn = 2 * np.pi * (np.arange(4000) + 0.5) / 4000
    potential = np.array(
        [
            [
                np.mean(
                    1 / np.sqrt(r * r + s * s - 2 * r * s * np.cos(turn) + (h - g) ** 2)
                )
                for s, g in zip(a, b)
            ]
            for r, h in zip(rho, z)
        ]
    )
    return np.linalg.lstsq(potential, np.ones(n))[0].sum()


def test_the_faces_of_a_film_and_dislocations_take_walkers():
    thickness, density, walkers = 100.0, 4e-4, 2000
    square = np.array([100.0, 500.0, 1500.0])
    out = run(
        None,
        WALKER,
        Stage(square[-1] * PS, 300.0),
        400.0,
        thickness=thickness,
        dislocation_density=density,
        dislocation_efficiency=(9.0, 1.5),
        initial={1: walkers * VOLUME / (400.0**2 * thickness)},
        times=square[:-1] * PS,
        runs=10,
    )
    odd = np.arange(1, 200, 2)[:, None]
    left = (
        8 / (np.pi * odd) ** 2 * np.exp(-((odd * np.pi / thickness) ** 2) * square)
    ).sum(axis=0) * np.exp(-1.5 * density * square)
    found = out.counts[:, 1:, 0].sum(axis=0) / (10 * walkers)
    error = np.sqrt(left * (1 - left) / (10 * walkers))
    assert np.all(np.abs(found - left) < 4.5 * error)
    assert np.array_equal(
        out.counts[:, :, 0] + out.absorbed[:, :, 0], [[walkers] * 4] * 10
    )
    assert not out.box.pbc[2] and out.box.pbc[0]
    assert out.objects[1]["z"].is_between(0, thickness).all()


def test_a_change_of_temperature_has_the_integral_of_the_diffusion():
    barrier, thickness, walkers = 0.5, 100.0, 4000
    walker = DefectClusters([1.0], 1e-12 * 1e12, [barrier])
    ends, duration = (200.0, 320.0), 1.0
    time = (np.arange(200000) + 0.5) / 200000
    rate = 1e12 * np.exp(-barrier / (KT * (ends[0] + 120.0 * time)))
    points = np.array([0.7, 0.85, 1.0])
    square = np.array([rate[time < p].sum() / 200000 for p in points])
    out = run(
        None,
        walker,
        Stage(duration, ends),
        400.0,
        thickness=thickness,
        initial={1: walkers * VOLUME / (400.0**2 * thickness)},
        times=points[:-1],
        runs=4,
    )
    assert np.allclose(out.temperatures, [200, 284, 302, 320])
    odd = np.arange(1, 200, 2)[:, None]
    left = (
        8 / (np.pi * odd) ** 2 * np.exp(-((odd * np.pi / thickness) ** 2) * square)
    ).sum(axis=0)
    assert 0.05 < left[-1] < left[0] < 0.995
    found = out.counts[:, 1:, 0].sum(axis=0) / (4 * walkers)
    error = np.sqrt(left * (1 - left) / (4 * walkers))
    assert np.all(np.abs(found - left) < 4.5 * error)


@pytest.mark.parametrize("shape", ["sphere", "loop"])
def test_capture_and_emission_keep_the_law_of_mass_action(shape):
    temperature, number, box, runs = 600.0, 40, 300.0, 16
    binding = np.array([0.0, 0.55, 0.60, 0.65])
    clusters = DefectClusters(
        np.arange(1, 5) * 1.5 - np.cumsum(binding),
        [1.0, 0.5, 0.2, 0.1],
        [0.0, 0.0, 0.0, 0.0],
        shape=shape,
        burgers=2.5 if shape == "loop" else None,
        efficiency=(1.0, 1.0) if shape == "sphere" else (1.4, 1.0),
    )
    # the sums over the states of a closed box: weight[k] of a cluster of k + 1
    sites = box**3 / VOLUME
    weight = (
        sites
        * np.exp(np.cumsum(binding) / (KT * temperature))
        / sites ** np.arange(1, 5)
    )
    states = [1.0]
    for n in range(1, number + 1):
        states.append(
            sum(k * weight[k - 1] * states[n - k] for k in range(1, min(n, 4) + 1)) / n
        )
    exact = [weight[k - 1] * states[number - k] / states[number] for k in range(1, 5)]
    out = run(
        clusters,
        None,
        Stage(1e-6, temperature),
        box,
        contact=2.7,
        initial={-1: number / sites},
        times=np.linspace(1e-7, 1e-6, 46)[:-1],
        runs=runs,
    )
    assert (out.counts @ -out.sizes == number).all()
    found = np.zeros((runs, 4))
    found[:, -out.sizes - 1] = out.counts[:, 1:].mean(axis=1)
    # two objects cannot be closer than they react, a percent of the box
    error = found.std(axis=0, ddof=1) / math.sqrt(runs)
    assert min(exact) > 0.5
    assert np.all(
        np.abs(found.mean(axis=0) - exact) < 5 * error + 0.01 * np.array(exact)
    )


def test_steps_of_a_femtosecond_after_an_hour():
    # A cluster of 3 that lives for 2000 s emits a single defect, whose steps take 1e-17 s;
    # what is left, 2, falls apart within 1e-13 s unless the first one comes back before.
    # If times keep both, a slow and a fast first emission give the same history with the
    # same random numbers. Times in double precision mix up the order of the later ones.
    temperature, contact, fast = 600.0, 2.7, 1e14  # Å²/s
    reach = 2 * SPHERE + contact
    first = KT * temperature * math.log(4 * np.pi * reach * fast / VOLUME)
    found = []
    for life in (2000.0, 2e-6):
        energies = np.array([2.0, 4.0, 6.0])
        energies[1:] -= first - KT * temperature * math.log(3e12)
        energies[2] -= first - KT * temperature * math.log(1 / life)
        clusters = DefectClusters(energies, fast * 1e-12, [0.0])
        out = run(
            clusters,
            None,
            Stage(2.5 * life, temperature),
            500.0,
            contact=contact,
            dislocation_density=1e-3,
            initial=([[1.0, 2.0, 3.0]], [-3]),
            times=np.array([0.2, 0.5, 1.0]) * life,
            runs=4000,
        )
        found.append(out.counts[:, :, out.sizes == -3][:, :, 0])
    same = (found[0] == found[1]).mean(axis=0)
    assert np.all(same > 0.995)
    assert 0.05 < found[0][:, 3].mean() < 0.3


def iron(production=(1.0,), largest=300, shape="sphere"):
    """Vacancies and interstitials of iron, without loops of their own energies."""
    made = {"production": production, "largest": largest}
    vacancies = DefectClusters(
        [2.07, 3.84, 5.54, 6.99],
        82.0,
        [0.67, 0.62, 0.35, 0.48],
        law=capillary_law(2.0, VOLUME),
        **made,
    )
    loop = {"shape": "loop", "burgers": 2.48} if shape == "loop" else {}
    interstitials = DefectClusters(
        [3.77, 6.74, 9.59, 11.72],
        82.0,
        [0.34, 0.42, 0.43],
        law=capillary_law(3.4, VOLUME),
        **made,
        **loop,
    )
    return vacancies, interstitials


REACTIONS = {
    "volume": VOLUME,
    "contact": 3.7,
    "recombination_distance": 6.5,
    "dislocation_density": 1e-6,
    "dislocation_efficiency": (1.0, 1.05),
}


def test_defects_made_apart_follow_cluster_dynamics():
    stage, times = Stage(100.0, 350.0, dose_rate=1e-6), [3.0, 20.0]
    field = cluster_dynamics(*iron(), stage, times=times, **REACTIONS)
    out = run(*iron(), stage, 1000.0, times=times, runs=8, **REACTIONS)
    assert np.allclose(out.doses, field.doses) and np.allclose(out.times, field.times)
    for kind, minimum in (("vacancies", 1), ("vacancies", 2)):
        exact = field.density(kind, minimum)[1:]
        error = out.density_error(kind, minimum)[1:]
        assert np.all(
            np.abs(out.density(kind, minimum)[1:] - exact) < 5 * error + 0.1 * exact
        )
    assert out.density("interstitials")[-1] * 1e9 < 1
    assert out.swelling()[-1] == pytest.approx(field.swelling()[-1], rel=0.2)
    radius = out.mean_radius("vacancies")[-1]
    assert radius == pytest.approx(field.mean_radius("vacancies")[-1], rel=0.1)


def cascades(count=5, pairs=20):
    """Clouds of vacancies inside clouds of interstitials."""
    random = np.random.default_rng(1)
    return [
        (
            np.concatenate([random.normal(size=(pairs, 3)) * w for w in (10.0, 25.0)]),
            np.repeat([-1, 1], pairs),
        )
        for _ in range(count)
    ]


def irradiate(stages, **options):
    return run(
        *iron(shape="loop"),
        stages,
        500.0,
        source=DamageEvents(cascades(), 20.0),
        **REACTIONS,
        **options,
    )


def same_objects(a, b):
    return all(x.equals(y) for x, y in zip(a.final, b.final, strict=True))


def test_defects_are_accounted_for_and_threads_change_nothing():
    stage = Stage(8.0, (330.0, 400.0), dose_rate=1e-5)
    with mdapy.num_threads(1):
        out = irradiate(stage, thickness=500.0, runs=3, times=[2.0, 5.0])
    with mdapy.num_threads(3):
        other = irradiate(stage, thickness=500.0, runs=3, times=[2.0, 5.0])
    assert same_objects(out, other)
    for name in ("counts", "absorbed", "recombined", "produced", "events", "draws"):
        assert np.array_equal(getattr(out, name), getattr(other, name))
    assert not out.final[0].equals(out.final[1])
    held = out.counts + out.absorbed
    for k, sign in enumerate((-1, 1)):
        here = out.sizes * sign > 0
        content = held[:, :, here] @ (out.sizes[here] * sign)
        assert np.array_equal(content + out.recombined, out.produced[:, :, k])
    assert out.recombined[:, -1].min() > 50 and out.absorbed[:, -1].sum() > 50
    # the events come at random, as many as the dose asks for
    atoms = 500.0**3 / VOLUME
    made = out.produced[:, -1, 0].sum() / 20 / 3
    assert abs(made - atoms * 8e-5 / 20) < 5 * math.sqrt(made / 3)
    assert out.objects[-1].equals(out.final[0])
    normal = out.final[0]["normal_x", "normal_y", "normal_z"].to_numpy()
    loops = out.final[0]["size"].to_numpy() > 1
    assert loops.any() and np.allclose((normal**2).sum(axis=1), loops)
    rings = out.loops()
    assert len(rings) == loops.sum()
    place = out.final[0]["x", "y", "z"].to_numpy()[loops]
    size = out.final[0]["size"].to_numpy()[loops]
    for ring, center, way, n in zip(rings, place, normal[loops], size):
        assert np.allclose((ring - center) @ way, 0)
        radius = np.linalg.norm(ring - center, axis=1)
        assert np.allclose(radius, math.sqrt(n * VOLUME / (np.pi * 2.48)))
        assert np.allclose(ring[0], ring[-1])


@pytest.mark.parametrize("source", ["events", "production"])
def test_a_run_that_goes_on_is_the_one_that_was_not_stopped(source):
    def go(stages, **options):
        if source == "events":
            return irradiate(stages, runs=2, **options)
        made = iron((0.3, 0.1, 0.05), shape="loop")
        return run(*made, stages, 500.0, runs=2, **REACTIONS, **options)

    half, whole = Stage(4.0, 350.0, 1e-5), Stage(8.0, 350.0, 1e-5)
    full = go(whole, times=[4.0], seed=7)
    first = go(half, times=[], seed=7)
    second = go(half, times=[], seed=7, initial=first)
    assert len(full.final[0]) > 10
    assert same_objects(full, second)
    assert np.array_equal(full.draws, second.draws)
    assert np.array_equal(
        full.recombined[:, -1], first.recombined[:, -1] + second.recombined[:, -1]
    )
    assert not same_objects(second, go(half, times=[], seed=8, initial=first))
    with pytest.raises(InvalidParameter, match="give the same runs and box"):
        irradiate(half, initial=first)


def test_production_is_what_one_displaced_atom_leaves():
    out = run(
        *iron((0.3, 0.1, 0.05)),
        Stage(10.0, 50.0, dose_rate=1e-5),
        300.0,
        runs=2,
        **REACTIONS,
    )
    # nothing moves at 50 K; objects that touch react
    atoms = 300.0**3 / VOLUME * 1e-4
    made = out.produced[:, -1]
    assert np.all(np.abs(made - 0.65 * atoms) < 5 * np.sqrt(atoms) + 6)
    assert np.all(np.abs(made[:, 0] - made[:, 1]) <= 6)
    assert set(out.sizes) >= {-3, -2, -1, 1, 2, 3}


def test_what_an_event_leaves_goes_to_cluster_dynamics():
    vacancies, interstitials = iron()
    event = cascades(1)[0]
    out = run(
        vacancies,
        interstitials,
        Stage(10.0, 350.0),
        800.0,
        initial=(event[0] + 400.0, event[1]),
        times=[1e-3],
        runs=40,
        **(REACTIONS | {"dislocation_density": 1e-4}),
    )
    made = out.production(20.0)
    content = [p @ np.arange(1, p.size + 1) for p in made]
    lost = out.recombined[:, -1].mean() / 20
    assert content == pytest.approx([1 - lost, 1 - lost])
    assert 0.2 < lost < 0.9 and made[0].size > 2
    assert out.counts[:, 0].sum() == 40 * 40  # they start as they were given
    first = out.objects[0]["x", "y", "z"].to_numpy()
    assert np.allclose(first, event[0] + 400.0)
    DefectClusters([1.0] * 50, 1.0, [0.5], production=made[0])


def test_the_numbers_of_a_result():
    places = np.array([[10.0, 10, 10], [60, 10, 10], [10, 60, 10], [60, 60, 60]])
    out = run(
        *iron(),
        Stage(1.0, 50.0),
        200.0,
        initial=(places, [-1, -8, -27, 5]),
        times=[],
        runs=2,
        volume=VOLUME,
    )
    assert out.sizes.tolist() == [-27, -8, -1, 5]
    space = 200.0**3
    assert out.density("vacancies") * space == pytest.approx([3, 3])
    assert out.density("vacancies", 9) * space == pytest.approx([1, 1])
    assert out.density_error("vacancies").tolist() == [0, 0]
    assert out.swelling() == pytest.approx([35 * VOLUME / space] * 2)
    assert out.mean_radius("vacancies") == pytest.approx([2.5 * SPHERE] * 2)
    assert np.isnan(out.mean_radius("interstitials", 6)).all()
    radii, density = out.distribution("vacancies", bins=7)
    assert np.sum(density) * (radii[1] - radii[0]) * space == pytest.approx(2)
    assert out.distribution("interstitials", 0, bins=3)[1].max() > 0
    system = out.system()
    assert out.loops() == ()
    assert system["type"].tolist() == [1, 1, 1, 2]
    assert system["size"].tolist() == [1, 8, 27, 5]
    assert system["radius"][1] == pytest.approx(2 * SPHERE)
    assert system.box.pbc.all() and np.allclose(system["positions"], places)
    with pytest.raises(ValueError, match="read-only"):
        out.counts[0] = 1
    with pytest.raises(InvalidParameter, match="kind must be"):
        out.density("voids")
    single = run(None, WALKER, Stage(1e-12, 300.0), 200.0, initial={1: 1e-5}, runs=1)
    assert np.isnan(single.density_error("interstitials")).all()
    with pytest.raises(InvalidParameter, match="had no vacancies"):
        single.density("vacancies")


def test_log_progress_and_cancel(tmp_path):
    seen = []
    options = {"runs": 3, "times": [1.0, 2.0]}
    stage = Stage(3.0, 350.0, 1e-5)
    path = tmp_path / "log.txt"
    out = irradiate(stage, log=path, progress=lambda *a: seen.append(a), **options)
    rows = np.loadtxt(path)
    assert rows.shape == (4, 10)
    assert np.allclose(rows[:, 0], out.times)
    found = out.counts[:, :, out.sizes < -1].sum(axis=2).mean(axis=0)
    assert np.allclose(rows[:, 4], found, atol=0.06)
    assert seen[-1] == (9, 9) and seen == sorted(seen)
    stream = io.StringIO()
    irradiate(stage, log=stream, thickness=500.0, **options)
    assert "a film" in stream.getvalue()

    token = mdapy.CancelToken()
    timer = threading.Timer(0.3, token.cancel)
    timer.start()
    with pytest.raises(Cancelled):
        irradiate(Stage(1e9, 350.0, 1e-5), times=[], cancel=token)
    timer.join()

    def stop(done, total):
        raise RuntimeError("enough")

    for threads in (1, 2):
        with mdapy.num_threads(threads), pytest.raises(RuntimeError, match="enough"):
            irradiate(Stage(1e9, 350.0, 1e-5), times=[], progress=stop, runs=2)


def test_efficiency_of_zero_and_touching_clusters():
    # voids that take no interstitials; two still ones that touch become one
    voids = DefectClusters(np.ones(40), [], [], efficiency=(1.0, 0.0))
    at = np.array([[50.0, 50, 50], [55.0, 50, 50], [120.0, 50, 50]])
    out = run(
        voids,
        WALKER,
        Stage(1e-9, 300.0),
        200.0,
        initial=(at, [-10, -20, 1]),
        times=[],
    )
    assert out.sizes.tolist() == [-30, -20, -10, 1]
    assert (out.counts[:, -1] == [1, 0, 0, 1]).all()
    assert np.allclose(out.final[0].filter(size=-30)["x"], 55.0)


def test_what_is_refused():
    vacancies, interstitials = iron()
    stage = Stage(1.0, 300.0, 1e-6)
    source = DamageEvents(cascades(1), 20.0)

    def bad(match, *, kinds=(vacancies, interstitials), stages=stage, **options):
        options = {"box": (500.0,) * 3, "volume": VOLUME} | options
        with pytest.raises(InvalidParameter, match=match):
            object_monte_carlo(*kinds, stages, **options)

    bad("must be a DefectClusters", kinds=(1.0, None))
    bad("stages must be", stages=[])
    bad("as many vacancies as interstitials", kinds=(vacancies, None))
    bad("no cluster is mobile", kinds=(STILL, None), stages=Stage(1.0, 300.0))
    bad("box must be the 3 sides", box=(500.0, 500.0))
    bad("box must be the 3 sides", box=500.0)
    bad("box must be the 2 sides", thickness=100.0)
    bad("periodic sides must be at least", box=(15.0,) * 3)
    bad("must be a positive number", box=(20.0, 20.0, -1.0))
    bad("source must be", source=cascades(1)[0])
    bad("needs a Stage with a dose_rate", source=source, stages=Stage(1.0, 300.0))
    bad("wide, more than the box", source=source, box=(60.0,) * 3)
    bad(
        "source has a cluster of 50 interstitials",
        source=source_of(50),
        box=(40.0,) * 3,
    )
    bad(
        "initial has a cluster of 1 interstitials",
        kinds=(WALKER, None),
        stages=Stage(1.0, 300.0),
        initial={1: 1e-6},
    )
    bad("sizes of initial", initial={0: 1.0})
    bad("places \\(K, 3\\)", initial=3.0)
    bad("finite places", initial=([1.0, 2.0], [1]))
    bad("whole numbers", initial=([[1.0, 2.0, 3.0]], [0.5]))
    bad(
        "z of initial",
        initial=([[1.0, 2.0, 300.0]], [1]),
        box=(500.0,) * 2,
        thickness=200.0,
    )
    bad("seed", seed=2**64)
    bad("runs", runs=0)
    bad("times must rise", times=[2.0])
    with pytest.raises(InvalidParameter, match="one event at least"):
        DamageEvents([], 1.0)
    with pytest.raises(InvalidParameter, match="displacements"):
        DamageEvents(cascades(1), 0.0)


def source_of(size):
    return DamageEvents([([[0, 0, 0], [5, 0, 0]], [size, -1])], 1.0)


def test_clusters_that_outgrow_and_boxes_that_are_empty():
    with pytest.raises(CalculationFailed, match="outgrew the largest size, 12 vac"):
        run(
            DefectClusters(
                [2.0], 1.0, [0.5], law=capillary_law(2.0, VOLUME), largest=12
            ),
            None,
            Stage(1e4, 400.0),
            200.0,
            initial={-1: 5e-4},
        )
    with pytest.warns(UserWarning, match="objects on average"):
        run(*iron(), Stage(0.1, 300.0, 1e-7), 300.0)


def test_events_are_turned_and_centered():
    event = DamageEvents([([[10.0, 0, 0], [40.0, 0, 2.0]], [-1, 1])], 1)
    assert np.allclose(event.events[0][0], [[-15, 0, -1], [15, 0, 1]])
    out = run(
        STILL,
        WALKER,
        Stage(1e-20, 300.0, dose_rate=6.5e13),
        3000.0,
        source=event,
        runs=1,
        times=[],
    )
    table = out.final[0]
    places = table["x", "y", "z"].to_numpy()
    size = table["size"].to_numpy()
    assert len(size) > 1000
    d = places[size == 1][:, None] - places[size == -1][None]
    d -= 3000 * np.rint(d / 3000)
    near = np.abs((d**2).sum(axis=2) - 904.0) < 1e-3
    turned = np.rint(d[near]).astype(int)
    ways, count = np.unique(turned, axis=0, return_counts=True)
    expected = {
        tuple(np.array(s) * np.array(p))
        for p in itertools.permutations((30, 0, 2))
        for s in itertools.product((1, -1), repeat=3)
    }
    assert {tuple(w) for w in ways} == expected and len(expected) == 24
    assert np.all(np.abs(count - count.mean()) < 5 * np.sqrt(count.mean()))
