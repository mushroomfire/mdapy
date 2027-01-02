# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Cluster dynamics against the reactions written out one by one, closed forms of
coagulation, growth and coarsening, and diffusion to surfaces solved on a grid."""

import math
import warnings

import numpy as np
import pytest

from mdapy.core.threads import CancelToken
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.simulation import _rate_theory
from mdapy.simulation.rate_theory import (
    DefectClusters,
    RateTheoryResult,
    Stage,
    capillary_law,
    cluster_dynamics,
    loop_law,
)

KB = 8.617333262e-5  # eV/K
OMEGA = 11.8

# The alloy of the explicit reference: 3 mobile vacancy clusters, 2 mobile
# interstitial clusters that are loops, every reaction and every sink at once.
NV, NI = 18, 14
CONTACT, DISTANCE, DENSITY, FOIL, BURGERS = 1.0, 6.0, 1e-6, 3000.0, 2.5
LINE = {-1: 1.0, 1: 1.1}  # efficiency of the dislocations
BIAS = {-1: 1.0, 1: 1.2}  # of the loops
MADE = {-1: 0.6, -3: 0.05, -5: 0.05, 1: 0.7, 2: 0.15}
MOVE = {
    -1: (10.0, 0.7),
    -2: (5.0, 0.6),
    -3: (1.0, 0.6),
    1: (1.0, 0.1),
    2: (1.0, 0.15),
}


def table(single, binding, surface, count):
    """Energies from binding energies, then a surface term joined to them."""
    out = [single]
    for energy in binding:
        out.append(out[-1] + single - energy)
    known = len(out)
    for n in range(known + 1, count + 1):
        out.append(out[known - 1] + surface * (n ** (2 / 3) - known ** (2 / 3)))
    return np.array(out)


VACANCY = table(1.3, (0.2, 0.35, 0.5), 2.1, NV)
INTERSTITIAL = table(3.5, (0.8, 0.9), 4.0, NI)


def reference_clusters():
    """The same as input, with the surface term as a law."""
    vacancies = DefectClusters(
        VACANCY[:4],
        [10.0, 5.0, 1.0],
        [0.7, 0.6, 0.6],
        lambda n: 2.1 * n ** (2 / 3),
        production=[0.6, 0, 0.05, 0, 0.05],
        largest=NV,
    )
    interstitials = DefectClusters(
        INTERSTITIAL[:3],
        1.0,
        [0.1, 0.15],
        lambda n: 4.0 * n ** (2 / 3),
        production=[0.7, 0.15],
        shape="loop",
        burgers=BURGERS,
        efficiency=(1.0, 1.2),
        largest=NI,
    )
    return vacancies, interstitials


SETTINGS = {
    "volume": OMEGA,
    "contact": CONTACT,
    "recombination_distance": DISTANCE,
    "dislocation_density": DENSITY,
    "dislocation_efficiency": (1.0, 1.1),
    "thickness": FOIL,
}


def sphere(n):
    return (3 * n * OMEGA / (4 * math.pi)) ** (1 / 3)


def ring_capacity(radius, tube):
    """The fit of the library, which test_capacity_of_a_loop checks by itself."""
    return float(_rate_theory._torus_capacity(np.array([radius]), tube)[0])


class Explicit:
    """Every reaction of every two sizes in a list, as the page writes them."""

    def __init__(self):
        sizes = [x for x in range(-NV, NI + 1) if x != 0]
        self.sizes = np.array(sizes)
        place = {x: i for i, x in enumerate(sizes)}
        place[0] = len(sizes)  # the perfect crystal, concentration 1
        rows = []
        for i, a in enumerate(sizes):
            for b in sizes[i:]:
                if a not in MOVE and b not in MOVE:
                    continue
                out = not -NV <= a + b <= NI
                rows.append(
                    (
                        place[a],
                        place[b],
                        place[0] if out else place[a + b],
                        out,
                        a + b,
                        2.0 if a == b else 1.0,
                        self.absorption(b, a) if a in MOVE else 0.0,
                        self.absorption(a, b) if b in MOVE else 0.0,
                        0.0
                        if out
                        else self.energy(a) + self.energy(b) - self.energy(a + b),
                    )
                )
        columns = [np.array(column) for column in zip(*rows)]
        self.a, self.b, self.p, self.out, self.sum = columns[:5]
        self.twice, self.to_a, self.to_b, self.released = columns[5:]
        self.made = np.array([MADE.get(x, 0.0) for x in sizes])
        self.formation = np.array([self.energy(x) for x in sizes])
        self.line = np.array([DENSITY * LINE[1 if x > 0 else -1] for x in sizes])

    @staticmethod
    def energy(x):
        return 0.0 if x == 0 else VACANCY[-x - 1] if x < 0 else INTERSTITIAL[x - 1]

    @staticmethod
    def absorption(x, m):
        """4 pi C / Omega of the cluster x for the mobile cluster m."""
        gap = sphere(abs(m)) + CONTACT
        if x >= 2:
            out = ring_capacity(math.sqrt(x * OMEGA / (math.pi * BURGERS)), gap)
        else:
            out = sphere(abs(x)) + gap
        if x * m < 0:
            out = max(out, DISTANCE)
        bias = BIAS[1 if m > 0 else -1] if x >= 2 else 1.0
        return 4 * math.pi * out * bias / OMEGA

    def change(self, c, temperature, dose_rate):
        """Change of each concentration in a second, and the six accounts."""
        kt = KB * temperature
        move = np.array(
            [
                1e12 * MOVE[x][0] * math.exp(-MOVE[x][1] / kt) if x in MOVE else 0.0
                for x in self.sizes
            ]
        )
        full = np.append(c, 1.0)
        rate = move[self.a] * self.to_a + move[self.b] * self.to_b
        back = np.where(self.out, 0.0, full[self.p]) * np.exp(-self.released / kt)
        net = rate * (full[self.a] * full[self.b] - back) / self.twice
        count = len(full)
        f = -np.bincount(self.a, net, count) - np.bincount(self.b, net, count)
        f += np.bincount(self.p, net, count)
        f = f[:-1] + self.made * dose_rate
        loss = np.bincount(self.a, rate * full[self.b] * (move[self.a] > 0), count)
        other = (move[self.b] > 0) & (self.a != self.b)
        loss += np.bincount(self.b, rate * full[self.a] * other, count)
        absorbed = np.zeros(len(c))
        for i in np.flatnonzero(move):
            inside = self.line[i] + loss[i] / move[i]
            u = math.sqrt(inside) * FOIL / 2
            part = math.tanh(u) / u
            sink = self.line[i] + inside * part / (1 - part)
            absorbed[i] = move[i] * sink * (c[i] - math.exp(-self.formation[i] / kt))
        f -= absorbed
        size = np.abs(self.sizes)
        kinds = (self.sizes < 0, self.sizes > 0)
        made = [dose_rate * (self.made * size)[k].sum() for k in kinds]
        lost = [(absorbed * size)[k].sum() for k in kinds]
        gone = [
            (net * np.abs(self.sum))[self.out & (self.sum * s > 0)].sum()
            for s in (-1, 1)
        ]
        return f, np.array(made + lost + gone)


@pytest.fixture(scope="module")
def explicit():
    return Explicit()


def plain_model(vacancies, interstitials, group_width=0.03, **settings):
    defaults = {
        "contact": 0.0,
        "recombination_distance": 0.0,
        "dislocation_density": 0.0,
        "dislocation_efficiency": (1.0, 1.0),
        "grain_size": None,
        "thickness": None,
    }
    return _rate_theory._Model(
        vacancies, interstitials, group_width=group_width, **{**defaults, **settings}
    )


def test_every_reaction(explicit):
    """The change of random concentrations, sizes 1 to 18, against the list."""
    model = plain_model(*reference_clusters(), **SETTINGS)
    assert np.array_equal(model.low, explicit.sizes)
    rng = np.random.default_rng(1)
    for temperature in (450.0, 700.0, 1100.0):
        c = 10 ** rng.uniform(-9, -4, len(model.low))
        state = np.stack([c, np.zeros_like(c)], axis=1)
        got, accounts = model.kernel.change(state, temperature, 1e-3)
        want, sums = explicit.change(c, temperature, 1e-3)
        scale = np.abs(want).max()
        np.testing.assert_allclose(got[:, 0], want, rtol=2e-11, atol=1e-15 * scale)
        np.testing.assert_allclose(accounts, sums, rtol=2e-11)
        # a repulsive start of the emission, without irradiation
        got, _ = model.kernel.change(0 * state, temperature, 0.0)
        want, _ = explicit.change(0 * c, temperature, 0.0)
        np.testing.assert_allclose(got[:, 0], want, rtol=2e-11, atol=1e-300)


# Radau IIA of order 5 with Newton's method, an integrator of another kind
ROOT = math.sqrt(6)
STAGES = np.array(
    [
        [(88 - 7 * ROOT) / 360, (296 - 169 * ROOT) / 1800, (-2 + 3 * ROOT) / 225],
        [(296 + 169 * ROOT) / 1800, (88 + 7 * ROOT) / 360, (-2 - 3 * ROOT) / 225],
        [(16 - ROOT) / 36, (16 + ROOT) / 36, 1 / 9],
    ]
)


def radau(change, c, times, temperature, dose_rate):
    n = len(c)
    nodes = STAGES.sum(axis=1)
    for start, end in zip(times[:-1], times[1:]):
        h = end - start
        jacobian = np.empty((n, n))
        for i in range(n):
            e = max(abs(c[i]) * 1e-6, 1e-22)
            up, down = c.copy(), c.copy()
            up[i] += e
            down[i] -= e
            hot = temperature(end)
            jacobian[:, i] = (
                change(up, hot, dose_rate)[0] - change(down, hot, dose_rate)[0]
            )
            jacobian[:, i] /= 2 * e
        inverse = np.linalg.inv(np.eye(3 * n) - h * np.kron(STAGES, jacobian))
        z = np.zeros((3, n))
        for _ in range(40):
            k = np.array(
                [
                    change(c + z[i], temperature(start + nodes[i] * h), dose_rate)[0]
                    for i in range(3)
                ]
            )
            step = (inverse @ (h * STAGES @ k - z).ravel()).reshape(3, n)
            z += step
            if np.abs(step).max() < 1e-13 * np.abs(c + z[2]).max():
                break
        c = c + z[2]
    return c


def test_time_with_a_ramp(explicit, monkeypatch):
    """Irradiation at 600 K, then heating to 700 K, against another integrator."""
    monkeypatch.setattr(_rate_theory, "_LOST", np.inf)  # the reference loses them too
    stages = [Stage(1.0, 600.0, 1e-3), Stage(100.0, (600.0, 700.0))]
    run = cluster_dynamics(
        *reference_clusters(), stages, **SETTINGS, times=[1e-6, 1e-2], tolerance=1e-7
    )
    np.testing.assert_allclose(run.times, [0, 1e-6, 1e-2, 1, 101])
    np.testing.assert_allclose(run.doses, [0, 1e-9, 1e-5, 1e-3, 1e-3])
    np.testing.assert_allclose(run.temperatures, [600, 600, 600, 600, 700])
    grid = np.concatenate([[0], np.geomspace(1e-10, 1.0, 101)])
    c = np.zeros(NV + NI)
    for k, (first, last) in enumerate(zip((0, 41, 81), (41, 81, 101))):
        c = radau(explicit.change, c, grid[first : last + 1], lambda t: 600.0, 1e-3)
        for least, rtol in ((1e-22, 3e-3), (1e-7 * c.max(), 3e-5)):
            seen = c > least
            assert seen.sum() > 5
            np.testing.assert_allclose(run.numbers[k + 1][seen], c[seen], rtol=rtol)
    grid = np.concatenate(
        [[0], np.geomspace(1e-7, 4.0, 40), np.linspace(4, 100, 100)[1:]]
    )
    c = radau(explicit.change, c, grid, lambda t: 600 + t, 0.0)
    seen = c > 1e-22
    assert seen.sum() > 15
    np.testing.assert_allclose(run.numbers[-1][seen], c[seen], rtol=3e-4)


def test_thermal_equilibrium():
    """With dislocations and surfaces every cluster goes to exp(-F/kT), whatever the
    rates and the biases, from a supersaturated start."""
    rng = np.random.default_rng(3)
    fv = np.cumsum(1.3 - np.append(0, rng.uniform(0.1, 0.6, 11)))
    fi = np.cumsum(1.9 - np.append(0, rng.uniform(0.2, 0.9, 11)))
    fv[-3:] += 4  # nothing leaves at the end
    fi[-3:] += 4
    run = cluster_dynamics(
        DefectClusters(fv, [10.0, 5.0, 1.0], [0.7, 0.6, 0.6]),
        DefectClusters(
            fi, 1.0, [0.1, 0.15], shape="loop", burgers=2.5, efficiency=(1, 1.3)
        ),
        Stage(1e14, 900.0),
        volume=OMEGA,
        contact=1.0,
        recombination_distance=6.0,
        dislocation_density=1e-6,
        dislocation_efficiency=(1.0, 1.2),
        thickness=2000.0,
        initial={-1: 3e-4, 1: 1e-4},
    )
    want = np.exp(-np.concatenate([fv[::-1], fi]) / (KB * 900))
    assert want.max() / want.min() > 1e40
    np.testing.assert_allclose(run.numbers[-1], want, rtol=1e-6)


def test_recombination_alone_keeps_the_balance():
    """Without sinks c = exp((mu x - F)/kT), with mu from the conserved difference."""
    fv = np.cumsum(1.3 - np.append(0, np.full(7, 0.3)))
    fi = np.cumsum(1.5 - np.append(0, np.full(7, 0.4)))
    fv[-3:] += 6
    fi[-3:] += 6
    run = cluster_dynamics(
        DefectClusters(fv, 10.0, [0.5, 0.6]),
        DefectClusters(fi, 1.0, [0.1, 0.15]),
        Stage(1e10, 900.0),
        volume=OMEGA,
        initial={-1: 3e-4, 1: 1e-4},
        tolerance=1e-6,
    )
    x = run.smallest.astype(float)
    energy = np.concatenate([fv[::-1], fi])
    low, high = -3.0, 3.0
    for _ in range(100):
        mu = (low + high) / 2
        want = np.exp((mu * x - energy) / (KB * 900))
        low, high = (low, mu) if want @ x > -2e-4 else (mu, high)
    # except for the largest two, which single defects can carry out of the sizes
    np.testing.assert_allclose(run.numbers[-1][2:-2], want[2:-2], rtol=1e-5)
    assert run.absorbed[-1].tolist() == [0, 0]


def test_point_defects():
    """The steady state of defects that never cluster, at sinks and recombining."""
    still = {"production": [1.0], "largest": 1}
    dv, di = (1e13 * math.exp(-e / (KB * 600)) for e in (1.0, 0.3))
    for density in (1e-4, 1e-9):
        run = cluster_dynamics(
            DefectClusters([50.0], 10.0, [1.0], **still),
            DefectClusters([50.0], 10.0, [0.3], **still),
            Stage(1e9, 600.0, 1e-3),
            volume=OMEGA,
            contact=2.0,
            dislocation_density=density,
            dislocation_efficiency=(1.0, 1.2),
        )
        both = 4 * math.pi * (2 * sphere(1) + 2) * (dv + di) / OMEGA
        k = di * dv * 1.2 * density**2 / both
        lost = k / 2 * (math.sqrt(1 + 4e-3 / k) - 1)
        want = [lost / dv / density, lost / di / 1.2 / density]
        np.testing.assert_allclose(run.numbers[-1], want, rtol=1e-8)


def constant_rates(monkeypatch, pair=1.0):
    """Every cluster absorbs alike, with the factor `pair` for two single defects."""

    def absorption(self, sizes, m):
        return np.where(sizes * m < 0, 0.0, np.where(np.abs(sizes) < 1.5, pair, 1.0))

    monkeypatch.setattr(_rate_theory._Model, "absorption", absorption)


def bound(n):
    """Energies of clusters that nothing leaves again."""
    return 1e4 * n - 10.0 * n**2


def test_coagulation(monkeypatch):
    """Smoluchowski's solution for clusters that all move and meet at one rate."""
    constant_rates(monkeypatch)
    count = 24
    run = cluster_dynamics(
        DefectClusters(bound(np.arange(1, 61)), 1e-12, np.zeros(count)),
        None,
        Stage(1.0, 600.0),
        volume=1.0,
        initial={-1: 1.0},
        tolerance=1e-7,
    )
    k = np.arange(1, 21)
    want = 1.0 / 2.0 ** (k + 1)  # t^(k-1) / (1 + t)^(k+1) at t = 1
    np.testing.assert_allclose(run.numbers[-1][::-1][:20], want, rtol=1e-6)


def koiwa(sizes, pair):
    """Clusters per initial vacancy long after a quench, which grow by single vacancies
    only: the sum over their birth, with the scaled time up to the end of them all."""
    w = math.sqrt(pair - pair**2)
    end = math.atan2(w, pair) / w
    s = (np.arange(20000) + 0.5) * end / 20000
    single = np.exp(-pair * s) * (np.cos(w * s) - pair / w * np.sin(w * s))
    left = end - s
    factorial = np.append(0, np.cumsum(np.log(np.arange(1, sizes.max() + 1))))
    terms = [
        single * np.exp((n - 2) * np.log(left) - left - factorial[n - 2]) for n in sizes
    ]
    return pair * np.sum(terms, axis=1) * end / 20000


@pytest.mark.parametrize(
    ("width", "rtol", "errors"),
    [(1e-3, 1e-6, (1e-4, 1e-5, 1e-4)), (0.1, 1e-4, (0.04, 1e-3, 2e-3))],
)
def test_quenched_vacancies(monkeypatch, width, rtol, errors):
    """The narrow distribution of the clusters after a quench, by single sizes and by
    classes up to 15 sizes wide."""
    constant_rates(monkeypatch, 1e-4)
    run = cluster_dynamics(
        DefectClusters([bound(1)], 1e-12, [0.0], bound, largest=600),
        None,
        Stage(1e14, 600.0),
        volume=1.0,
        initial={-1: 1e-8},
        tolerance=rtol,
        group_width=width,
    )
    n = np.arange(2, 401)
    want = 1e-8 * koiwa(n, 1e-4)
    found = [run.density("vacancies", k)[-1] for k in range(2, 402)]
    got = -np.diff(found)
    assert np.abs(got - want).max() < errors[0] * want.max()
    assert abs(found[0] / want.sum() - 1) < errors[1]
    spread = [(f * (n - 157.0) ** 2).sum() for f in (got, want)]
    assert abs(spread[0] / spread[1] - 1) < 10 * errors[2]
    assert abs(run.contents[-1].sum() / 1e-8 - 1) < 1e-10


def coarsening(monkeypatch, shape):
    """Voids or loops of 391 vacancies left alone at 600 K: large ones grow at the
    expense of small ones."""

    def absorption(self, sizes, m):
        radius = _rate_theory._radius(self.kinds[-1], np.abs(sizes) + 1e-9, self.volume)
        return 4 * np.pi * radius / self.volume * (sizes * m > 0)

    monkeypatch.setattr(_rate_theory._Model, "absorption", absorption)
    omega, b, kt = 16.48, 2.857, KB * 600
    span = 30.0 if shape == "loop" else 170.0
    if shape == "loop":
        line = 0.1 * 26.5 / 160.2176634 * b * b

        def law(n):
            return 2 * np.pi * np.sqrt(n * omega / np.pi / b) * line

    else:
        per_area = 0.47 / (2 ** (2 / 3) - 1)

        def law(n):
            return per_area * n ** (2 / 3)

    run = cluster_dynamics(
        DefectClusters(
            [0.67, 1.14],
            1180.0,
            [0.61],
            law,
            shape=shape,
            burgers=b if shape == "loop" else None,
            largest=5 * 10**7,
        ),
        None,
        Stage(span, 600.0),
        volume=omega,
        initial={-391: 1e23 * omega * 1e-30},
        times=[span / 2],
    )
    flow = 1.18e15 * math.exp(-(0.61 + 0.67) / kt)
    radii = run.mean_radius("vacancies", 20)
    if shape == "loop":
        power, rate = 2, flow * line * omega / b**2 / kt
    else:
        first = per_area * (2 / 3) * (3 * omega / 4 / np.pi) ** (1 / 3)
        power, rate = 3, 4 / 9 * flow * first / kt
    speed = np.diff(radii[1:] ** power) / (span / 2) / rate
    radius, density = run.distribution("vacancies")
    large = radius > _rate_theory._radius(run.vacancies, np.array(19.5), omega)
    return run, radii[-1], speed[-1], radius, density * large


@pytest.mark.parametrize("shape", ["sphere", "loop"])
def test_coarsening(monkeypatch, shape):
    """The growth law and the shape of Lifshitz, Slyozov and Wagner for voids, of Kirchner
    and of Burton and Speight for loops, whose radii grow with the root of the time."""
    run, mean, speed, radius, density = coarsening(monkeypatch, shape)
    assert 0.98 < speed < 1.06
    kept = run.contents.sum(axis=1) + run.outgrown.sum(axis=1)
    np.testing.assert_allclose(kept, kept[0], rtol=1e-12)
    edges = np.linspace(0, 2.4, 13)
    limit = 2.0 if shape == "loop" else 1.5
    q = (np.arange(200000) + 0.5) / 200000 * limit
    if shape == "loop":
        want = q * (2 - q) ** -4.0 * np.exp(-4 / (2 - q))
    else:
        want = (
            q**2 * (3 + q) ** (-7 / 3) * (1.5 - q) ** (-11 / 3) * np.exp(-q / (1.5 - q))
        )
    want = np.histogram(q, edges, weights=want / want.sum())[0]
    counts = density * np.gradient(radius)
    got = np.histogram(radius / mean, edges, weights=counts / counts.sum())[0]
    assert np.abs(got - want).max() < 0.03


def damaged_metal(largest=3000, **changes):
    """Voids and loops with two mobile sizes of each kind."""
    vacancies = DefectClusters(
        [1.7, 3.1],
        [10.0, 1.0],
        [0.7, 0.9],
        capillary_law(1.7, OMEGA),
        production=[0.8, 0.1],
        largest=largest,
    )
    interstitials = DefectClusters(
        [3.6, 5.6],
        [10.0, 5.0],
        [0.3, 0.4],
        loop_law(80.0, 0.3, 2.5, OMEGA, 2.0),
        production=[0.5, 0.25],
        shape="loop",
        burgers=2.5,
        efficiency=(1.0, 1.1),
        largest=largest,
    )
    settings = {
        "volume": OMEGA,
        "contact": 2.0,
        "dislocation_density": 1e-6,
        "dislocation_efficiency": (1.0, 1.1),
        "grain_size": 1e5,
    }
    settings.update(changes)
    return vacancies, interstitials, settings


def test_classes_against_single_sizes():
    """Grouped sizes give what every size on its own gives, with all reactions on."""
    vacancies, interstitials, settings = damaged_metal(4000)
    stages = Stage(50.0, 700.0, 1e-3)
    whole = cluster_dynamics(
        vacancies, interstitials, stages, **settings, group_width=2e-4, times=[3.0]
    )
    assert whole.smallest.size == 8000
    classes = cluster_dynamics(
        vacancies, interstitials, stages, **settings, times=[3.0]
    )
    assert classes.smallest.size < 700
    for kind in ("vacancies", "interstitials"):
        for minimum in (2, 10, 77):
            for what in ("density", "mean_radius"):
                want = getattr(whole, what)(kind, minimum)[1:]
                got = getattr(classes, what)(kind, minimum)[1:]
                np.testing.assert_allclose(got, want, rtol=5e-3, atol=1e-16)
    np.testing.assert_allclose(classes.swelling()[1:], whole.swelling()[1:], rtol=1e-3)
    np.testing.assert_allclose(classes.absorbed[1:], whole.absorbed[1:], rtol=1e-3)


def test_balance_of_defects():
    """Made = kept + absorbed + outgrown + recombined, equally for both kinds, through a
    ramp, and a run in two parts is one run."""
    vacancies, interstitials, settings = damaged_metal()
    stages = [Stage(100.0, 650.0, 1e-3), Stage(1000.0, (650.0, 900.0))]
    run = cluster_dynamics(vacancies, interstitials, stages, **settings)
    side = np.sign(run.smallest)
    kept = np.stack([(run.contents * (side == s)).sum(axis=1) for s in (-1, 1)], axis=1)
    recombined = run.produced - kept - run.absorbed - run.outgrown
    np.testing.assert_allclose(
        recombined[:, 0], recombined[:, 1], atol=1e-12 * run.produced[-1, 0]
    )
    np.testing.assert_allclose(
        run.produced, np.stack([run.doses] * 2, axis=1), atol=1e-15
    )
    assert recombined[-1, 0] > 0.1 * run.produced[-1, 0]
    first = cluster_dynamics(vacancies, interstitials, stages[0], **settings)
    second = cluster_dynamics(
        vacancies, interstitials, stages[1], **settings, initial=first
    )
    np.testing.assert_allclose(
        second.contents[-1].sum(), run.contents[-1].sum(), rtol=1e-3
    )
    np.testing.assert_allclose(second.contents[0], first.contents[-1], rtol=1e-12)


def grid_absorption(loss, size, sphere_shape, cells=4000):
    """k^2 of a foil or a grain of defects made evenly and lost at loss * D inside, from
    the steady profile on a grid: made / (D mean) - loss."""
    length = size / 2
    h = length / cells
    faces = np.arange(cells + 1) * h
    area = faces**2 if sphere_shape else np.ones(cells + 1)
    volume = np.diff(faces**3) / 3 if sphere_shape else np.full(cells, h)
    flow = area / h
    flow[0] = 0.0
    flow[-1] *= 2  # the edge is half a cell away
    diagonal = flow[1:] + flow[:-1] + loss * volume
    right = volume.copy()
    for i in range(1, cells):  # elimination of the tridiagonal equations
        factor = flow[i] / diagonal[i - 1]
        diagonal[i] -= factor * flow[i]
        right[i] += factor * right[i - 1]
    c = np.empty(cells)
    c[-1] = right[-1] / diagonal[-1]
    for i in range(cells - 2, -1, -1):
        c[i] = (right[i] + flow[i + 1] * c[i + 1]) / diagonal[i]
    return volume.sum() / (volume @ c) - loss


@pytest.mark.parametrize("name", ["thickness", "grain_size"])
def test_surfaces(name):
    """Absorption by the surfaces of a foil and of a grain, alone and beside others."""
    size = 1000.0
    for loss in (0.0, 1e-7, 1e-5, 1e-3):
        model = plain_model(
            DefectClusters([50.0], 1e-12, [0.0]),
            None,
            volume=OMEGA,
            dislocation_density=loss,
            **{name: size},
        )
        change, accounts = model.kernel.change(np.array([[1e-9, 0.0]]), 600.0, 0.0)
        want = loss + grid_absorption(loss, size, name == "grain_size")
        np.testing.assert_allclose(-change[0, 0] / 1e-9, want, rtol=1e-5)
        np.testing.assert_allclose(accounts[2], -change[0, 0])
    alone = 60 / size**2 if name == "grain_size" else 12 / size**2
    assert grid_absorption(0.0, size, name == "grain_size") == pytest.approx(
        alone, 1e-5
    )


def test_capacity_of_a_loop():
    """The fit for a torus against its series in toroidal functions, and its limits."""
    angle = (np.arange(4000) + 0.5) * np.pi / 4000
    far = (np.arange(40000) + 0.5) * 40.0 / 40000
    for ratio in (1.2, 1.5, 2.0, 3.0, 6.0, 20.0, 100.0):
        sinh = math.sqrt(ratio**2 - 1)
        total = 0.0
        for n in range(60):
            p = ((ratio + sinh * np.cos(angle)) ** (n - 0.5)).mean()
            q = ((ratio + sinh * np.cosh(far)) ** (-n - 0.5)).sum() * 1e-3
            total += (1 if n == 0 else 2) * q / p
        want = 2 * sinh / math.pi * total
        got = float(_rate_theory._torus_capacity(np.array([ratio]), 1.0)[0])
        assert got == pytest.approx(want, rel=1e-3)
    assert _rate_theory._torus_capacity(np.array([1e-6]), 1.0)[0] == pytest.approx(
        1, 1e-5
    )
    thin = math.pi * 1e6 / math.log(8e6)
    assert _rate_theory._torus_capacity(np.array([1e6]), 1.0)[0] == pytest.approx(
        thin, 1e-3
    )


def test_laws():
    """The energies of a sphere and of a loop from their formulas in SI units."""
    n = np.array([10.0, 500.0])
    radius = (3 * n * 11.8e-30 / (4 * np.pi)) ** (1 / 3)
    want = 4 * np.pi * radius**2 * 2.0 / 1.602176634e-19
    np.testing.assert_allclose(capillary_law(2.0, 11.8)(n), want, rtol=1e-9)
    radius = np.sqrt(n * 11.8e-30 / (np.pi * 2.5e-10))
    line = 80e9 * 2.5e-10**2 / (4 * np.pi * 0.7) * (np.log(4 * radius / 2e-10) - 1)
    want = (2 * np.pi * radius * line + np.pi * radius**2 * 0.05) / 1.602176634e-19
    law = loop_law(80.0, 0.3, 2.5, 11.8, 2.0, fault_energy=0.05)
    np.testing.assert_allclose(law(n), want, rtol=1e-9)
    with pytest.raises(InvalidParameter, match="poisson_ratio"):
        loop_law(80.0, 0.5, 2.5, 11.8, 2.0)
    with pytest.raises(InvalidParameter, match="surface_energy"):
        capillary_law(0.0, 11.8)


def test_few_calls_of_the_law():
    """A law is asked for the sizes needed only, and the result keeps them apart."""
    asked = []

    def law(sizes):
        asked.append(sizes.size)
        assert sizes.dtype == np.float64 and sizes.ndim == 1
        return 2.0 * sizes ** (2 / 3)

    cluster_dynamics(
        DefectClusters([1.7], 10.0, [0.7], law, largest=10**7),
        None,
        Stage(1.0, 600.0),
        volume=OMEGA,
        initial={-1: 1e-6},
    )
    assert sum(asked) < 20000


def test_result():
    """Radii, densities and distributions of clusters that are known."""
    run = cluster_dynamics(
        DefectClusters([50.0], 1e-30, [3.0], lambda n: 1.0 * n, largest=5000),
        DefectClusters(
            [50.0, 60.0], 1e-30, [3.0], shape="loop", burgers=2.5, production=[]
        ),
        Stage(1e-9, 300.0),
        volume=OMEGA,
        initial={-1: 1e-3, -7: 1e-5, -3000: 2e-6, 2: 4e-6},
    )
    assert isinstance(run, RateTheoryResult)
    assert run.smallest.dtype == run.largest.dtype == np.int64
    for name in ("times", "numbers", "contents", "absorbed", "negative_share"):
        assert getattr(run, name).dtype == np.float64
        assert not getattr(run, name).flags.writeable
    assert run.times.size == 61
    assert run.numbers.shape == (61, run.smallest.size)
    assert run.density("vacancies")[-1] == pytest.approx(1.012e-3 / OMEGA)
    assert run.density("vacancies", 2)[-1] == pytest.approx(1.2e-5 / OMEGA)
    assert run.density("vacancies", 8)[-1] == pytest.approx(2e-6 / OMEGA)
    assert run.density("vacancies", 5001)[-1] == 0
    assert run.swelling()[-1] == pytest.approx(7e-5 + 6e-3)
    loop = math.sqrt(2 * OMEGA / math.pi / 2.5)
    assert run.mean_radius("interstitials")[-1] == pytest.approx(loop)
    assert np.isnan(run.mean_radius("interstitials", 3)).all()
    mean = (10 * sphere(7) + 2 * sphere(3000)) / 12
    assert run.mean_radius("vacancies")[-1] == pytest.approx(mean, rel=1e-3)
    radii, density = run.distribution("vacancies")
    edges = [sphere(n) for n in (6.5, 7.5)]
    assert radii[5] == pytest.approx(sphere(7))
    assert density[5] == pytest.approx(1e-5 / OMEGA / (edges[1] - edges[0]))
    radii, density = run.distribution("interstitials", 0)
    assert radii.tolist() == pytest.approx([loop])
    assert density[0] > 0
    for bad in ("voids", "vacancy"):
        with pytest.raises(InvalidParameter, match="kind"):
            run.density(bad)
    with pytest.raises(InvalidParameter, match="minimum"):
        run.swelling(0)


def test_part_of_a_class():
    """A smallest size inside a class cuts it along the line of its concentrations."""
    run = cluster_dynamics(
        DefectClusters([50.0], 1e-30, [3.0], lambda n: 1.0 * n, largest=5000),
        None,
        Stage(1e-9, 300.0),
        volume=1.0,
        initial={-n: 1e-9 for n in range(3000, 3200)},
    )
    k = int(np.flatnonzero((run.smallest <= -3100) & (run.largest >= -3100))[0])
    low, high = -run.largest[k], -run.smallest[k]
    assert high - low > 50
    got = run.density("vacancies", 3100)[-1]
    assert got == pytest.approx(100e-9, rel=1e-6)
    assert run.swelling(3100)[-1] == pytest.approx(
        1e-9 * np.arange(3100, 3200).sum(), rel=1e-6
    )
    only = cluster_dynamics(
        None, DefectClusters([5.0], 1.0, [0.1]), Stage(1.0, 300.0), volume=1.0
    )
    with pytest.raises(InvalidParameter, match="no vacancies"):
        only.density("vacancies")
    assert only.distribution("interstitials")[0].size == 0


def growing(largest, **settings):
    return cluster_dynamics(
        DefectClusters(
            [1.7],
            10.0,
            [0.7],
            capillary_law(1.7, OMEGA),
            production=[1],
            largest=largest,
        ),
        DefectClusters([50.0], 10.0, [0.3], production=[1.0]),
        Stage(1e4, 600.0, 1e-3),
        volume=OMEGA,
        dislocation_density=1e-6,
        dislocation_efficiency=(1.0, 1.1),
        **settings,
    )


def test_clusters_that_outgrow_the_largest():
    with pytest.raises(CalculationFailed, match="largest"):
        growing(100)


def test_too_many_steps(monkeypatch):
    monkeypatch.setattr(_rate_theory, "_MAX_STEPS", 20)
    with pytest.raises(CalculationFailed, match="more than 20 steps.*stopped at"):
        growing(10**5)


def test_steps_too_small():
    """A pair of vacancies that falls apart faster than any step can follow."""
    with pytest.raises(CalculationFailed, match="too small.*stage 1 stopped at"):
        cluster_dynamics(
            DefectClusters([1.0, 100.0], 10.0, [0.5]),
            None,
            Stage(1.0, 300.0),
            volume=OMEGA,
            initial={-1: 1e-5},
        )


def test_negative_numbers_warn(monkeypatch):
    with pytest.warns(UserWarning, match="group_width below"):
        monkeypatch.setattr(_rate_theory, "_NEGATIVE", -1.0)
        growing(10**7)


def test_progress_and_cancel():
    seen = []
    run = growing(10**7, progress=lambda done, total: seen.append((done, total)))
    assert run.times[-1] == 1e4
    assert seen == sorted(seen) and seen[-1] == (1000, 1000)
    token = CancelToken()
    with pytest.raises(Cancelled):
        growing(10**7, cancel=token, progress=lambda done, total: token.cancel())


def test_wrong_clusters():
    good = {"energies": [1.0, 1.5], "prefactors": 1.0, "barriers": [0.5]}
    for changes, match in [
        ({"energies": []}, "single defect"),
        ({"energies": [np.nan]}, "finite"),
        ({"energies": "iron"}, "finite"),
        ({"law": 3.0}, "law"),
        ({"largest": 3}, "largest"),
        ({"largest": 2.5}, "integer"),
        ({"barriers": [0.1, 0.1, 0.1]}, "barriers"),
        ({"barriers": [-0.1]}, "negative"),
        ({"prefactors": [1.0, 2.0]}, "prefactors"),
        ({"prefactors": 0.0}, "prefactors"),
        ({"production": [1, 1, 1]}, "production"),
        ({"production": [-1]}, "production"),
        ({"shape": "cube"}, "shape"),
        ({"shape": "loop"}, "burgers"),
        ({"burgers": 2.5}, "burgers"),
        ({"efficiency": 1.0}, "efficiency"),
        ({"efficiency": (1.0, -1.0)}, "efficiency"),
    ]:
        with pytest.raises(InvalidParameter, match=match):
            DefectClusters(**{**good, **changes})
    assert DefectClusters(**good).largest == 2
    assert DefectClusters(**good, law=lambda n: n).largest == 1_000_000
    for values in [(0, 300.0), (1, -5.0), (1, (300.0,)), (1, 300.0, -1)]:
        with pytest.raises(InvalidParameter):
            Stage(*values)


def test_wrong_runs():
    one = DefectClusters([1.0], 1.0, [0.5], production=[1.0])
    stage = Stage(1.0, 300.0)

    def run(vacancies=one, interstitials=None, stages=stage, volume=10.0, **more):
        cluster_dynamics(vacancies, interstitials, stages, volume=volume, **more)

    for changes, match in [
        ({"vacancies": 3}, "DefectClusters"),
        ({"vacancies": None}, "mobile"),
        ({"vacancies": DefectClusters([-1.0], 1.0, [0.5])}, "positive"),
        ({"stages": []}, "stages"),
        ({"stages": [300.0]}, "stages"),
        ({"stages": Stage(1.0, 300.0, 1e-3)}, "as many vacancies"),
        ({"volume": 0}, "volume"),
        ({"contact": -1}, "contact"),
        ({"grain_size": 0}, "grain_size"),
        ({"thickness": -3.0}, "thickness"),
        ({"tolerance": 1.0}, "tolerance"),
        ({"group_width": 2.0}, "group_width"),
        ({"times": [2.0]}, "times"),
        ({"times": [0.5, 0.2]}, "times"),
        ({"initial": [1.0]}, "initial"),
        ({"initial": {0: 1.0}}, "initial"),
        ({"initial": {-2: 1.0}}, "initial"),
        ({"initial": {1.5: 1.0}}, "initial"),
        ({"initial": {-1: -1.0}}, "initial"),
    ]:
        with pytest.raises(InvalidParameter, match=match):
            run(**changes)
    far = DefectClusters([1.0], 1.0, [0.5], lambda n: n, largest=10**7)
    with pytest.raises(InvalidParameter, match="classes"):
        run(far, group_width=1e-6)
    with pytest.raises(InvalidParameter, match="other classes"):
        small = cluster_dynamics(one, None, stage, volume=10.0)
        run(far, initial=small)
    made = DefectClusters([1.0], 1.0, [0.5], lambda n: n, production=np.ones(70))
    with pytest.raises(InvalidParameter, match="grouped"):
        run(made)
    for law in (lambda n: n[:1], lambda n: n * np.nan, lambda n: "a"):
        with pytest.raises(InvalidParameter, match="law"):
            run(DefectClusters([1.0], 1.0, [0.5], law))


def test_initial_without_warning():
    """Ordinary runs are silent."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        growing(10**7)
