# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electrons in real time on the GPU (src/dft/propagation) against what is
known without another program: the Chebyshev expansion against e^-izx and, of
a fixed Hamiltonian, against the exponential of its matrix in NumPy; the
ground state stays, with the energy and the forces of the self-consistent
field; atoms at rest keep the energy after a sudden displacement; a moving
atom backwards in time comes back; the error falls with the square of the time
step; the work of the moving atom is the energy gained; a hydrogen atom
carried along with its electron does not feel it (Galilei); two atoms pulled
apart slowly follow the energy of the ground state, the rest falling with the
square of the velocity; a run stopped and gone on is the run; both spins alike
are none."""

import math

import numpy as np
import pytest

from mdapy.calculators._dft import radial, scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu, hamiltonians

_dft = gpu.module()

CUTOFF = 12.0  # hartree
SIDE = 7.65  # bohr, aluminium
ATOMS = np.array(
    [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0], [0.5, 0.1, 0.23]]
)
KINDS = [0, 0, 0, 0, 1]
VELOCITY = np.array([0.3, 0.1, 0.9])


@pytest.mark.parametrize("z", [0.0, 0.3, 7.0, 250.0])
@pytest.mark.parametrize("tolerance", [1e-6, 1e-12])
def test_chebyshev_factors_are_those_of_the_exponential(z, tolerance):
    f = _dft.chebyshev_factors(z, tolerance)
    x = np.linspace(-1, 1, 201)
    terms = (-1j) ** np.arange(len(f)) * f
    value = np.polynomial.chebyshev.chebval(x, terms)
    assert np.abs(value - np.exp(-1j * z * x)).max() < max(tolerance, 1e-13 * (1 + z))


def ground(cell, atoms, kinds, pseudos, cutoff=CUTOFF, kpoints=((0, 0, 0),), **options):
    """The ground state on k-points of equal weights and its bands."""
    kpoints = np.array(kpoints, dtype=float)
    state = _dft.State()
    options = {
        "smearing": "gaussian",
        "sigma": 0.01,
        "energy_tolerance": 1e-12,
        "density_tolerance": 1e-15,
        **options,
    }
    r = scf.run(
        cell, atoms, kinds, pseudos, cutoff, density_cutoff=4 * cutoff, kpoints=kpoints,
        weights=np.full(len(kpoints), 1 / len(kpoints)), stress=False, symmetry=False,
        gamma=False, state=state, correct_forces=False, **options,
    )  # fmt: skip
    assert r["converged"]
    spins = 2 if options.get("magmoms") is not None else 1
    bands = [state.bands(s, k) for s in range(spins) for k in range(len(kpoints))]
    return r, bands


@pytest.fixture(scope="module")
def aluminium():
    """Four atoms of aluminium and one of hydrogen off the sites, their ground
    state, and a function that starts it with the hydrogen moving."""
    gpu.device()
    pseudos = [read_upf(espresso.pseudo(f"{e}_std.upf")) for e in ("Al", "H")]
    cell = SIDE * np.eye(3)
    r, bands = ground(cell, ATOMS, KINDS, pseudos, kpoints=((0, 0, 0), (0.5, 0.25, 0)))

    def start(velocity, shift=(0, 0, 0), coefficients=None):
        velocities = np.zeros((5, 3))
        velocities[4] = velocity
        atoms = ATOMS.copy()
        atoms[4] += shift
        chosen = [c for _, c in bands] if coefficients is None else coefficients
        return scf.propagation(
            cell, atoms, KINDS, pseudos, velocities, r, CUTOFF, 4 * CUTOFF, bands=chosen
        )

    return r, start


def difference(p, q):
    """The largest norm of the difference of a band of two runs."""
    return max(
        np.linalg.norm(p.bands(i) - q.bands(i), axis=1).max() for i in range(p.rows)
    )


def test_a_fixed_hamiltonian_against_the_exponential_of_its_matrix():
    gpu.device()
    k = [0.125, -0.25, 0.375]
    h, a, grid, table, dij, positions, _ = hamiltonians.setup(k)
    cutoff = 3.0
    dij = 0.01 * dij
    kinds = np.array([0, 0], dtype=np.int32)
    miller, *_ = _dft.sphere(a, [0.0, 0.0, 0.0], 4 * cutoff, grid)
    g = np.linalg.norm(miller @ (2 * math.pi * np.linalg.inv(a).T), axis=1)
    local = (-3.0 * np.exp(-0.1 * g * g))[None]
    phases = np.exp(-2j * math.pi * (miller @ positions.T)).sum(axis=1)
    h = _dft.Hamiltonian(a, grid, cutoff, [table], [hamiltonians.ANGULAR], [dij],
                         radial.DQ, positions, kinds)  # fmt: skip
    h.set_k(k)
    h.set_potential(scf.on_grid(local[0] * phases, miller, grid))
    n = len(h.miller)
    matrix = h.apply(np.eye(n, dtype=complex)).T
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-12)
    levels, vectors = np.linalg.eigh(matrix)
    rng = np.random.default_rng(0)
    psi = rng.normal(size=(5, n)) + 1j * rng.normal(size=(5, n))
    psi /= np.linalg.norm(psi, axis=1)[:, None]
    for dt in (0.1, 2.0, -0.7):
        # of a weight so small that its density has no potential: H is fixed
        p = _dft.Propagation(
            a, list(grid), cutoff, 4 * cutoff, [table], [hamiltonians.ANGULAR], [dij],
            radial.DQ, positions, kinds, np.ones(2), np.zeros((2, 3)), np.array([k]),
            np.array([1e-13]), local, None, "lda_pw", 1, [np.ones(5)], bands=[psi],
        )  # fmt: skip
        p.advance(dt)
        p.advance(dt)
        exact = (vectors * np.exp(-2j * levels * dt)) @ (vectors.conj().T @ psi.T)
        np.testing.assert_allclose(p.bands(0), exact.T, atol=1e-9)
        assert p.time == pytest.approx(2 * dt)


def test_the_ground_state_stays(aluminium):
    r, start = aluminium
    p = start((0, 0, 0))
    first = p.measure()
    assert first["electrons"] == pytest.approx(13, abs=1e-9)
    # the energy without the term of the smearing
    assert first["energy"] == pytest.approx(r["energy"] - r["entropy"], abs=1e-9)
    forces = first["forces"] - first["forces"].mean(axis=0)
    np.testing.assert_allclose(forces, r["forces"], atol=1e-7)
    density = p.density.copy()
    for _ in range(20):
        p.advance(0.2)
    last = p.measure()
    assert last["energy"] == pytest.approx(first["energy"], abs=1e-8)
    assert last["norm_error"] < 1e-8
    np.testing.assert_allclose(p.density, density, atol=1e-7 * density.max())


def test_atoms_at_rest_keep_the_energy(aluminium):
    r, start = aluminium
    p = start((0, 0, 0), shift=(0, 0.03, 0.02))
    first = p.measure()["energy"]
    assert first - (r["energy"] - r["entropy"]) > 0.01
    density = p.density.copy()
    off = []
    for i in range(50):
        p.advance(0.2, 1)
        if i % 5 == 4:
            now = p.measure()
            off.append(abs(now["energy"] - first))
    assert np.abs(p.density - density).max() > 1e-2 * density.max()  # it moves
    assert max(off) < 3e-5
    assert now["norm_error"] < 1e-8


def test_backwards_in_time(aluminium):
    _, start = aluminium
    p, still = start(VELOCITY), start(VELOCITY)
    first = p.measure()["energy"]
    for _ in range(10):
        p.advance(0.2, 5)
    assert p.measure()["energy"] - first > 0.05
    for _ in range(10):
        p.advance(-0.2, 5)
    assert p.time == pytest.approx(0, abs=1e-12)
    assert p.measure()["energy"] == pytest.approx(first, abs=1e-7)
    assert difference(p, still) < 1e-6


def test_the_order_of_the_step_and_the_work(aluminium):
    _, start = aluminium
    runs, work = {}, {}
    for steps in (12, 24, 192):
        dt = 2.4 / steps
        p = start(VELOCITY)
        power = []
        for i in range(steps + 1):
            if i:
                p.advance(dt)
            now = p.measure()
            power.append(-now["forces"][4] @ VELOCITY)
            if i == 0:
                first = now["energy"]
        runs[steps] = p
        # Simpson's rule
        work[steps] = dt / 3 * (power[0] + power[-1] + 4 * sum(power[1::2]) + 2 * sum(power[2:-1:2]))  # fmt: skip
        gain = now["energy"] - first
    coarse, fine = (difference(runs[n], runs[192]) for n in (12, 24))
    assert 3.3 < coarse / fine < 5.0
    assert gain > 0.05
    assert work[192] == pytest.approx(gain, rel=1e-3)
    assert abs(work[24] - gain) > 4 * abs(work[192] - gain)


def test_a_run_gone_on_is_the_run(aluminium):
    _, start = aluminium
    p = start(VELOCITY)
    for _ in range(4):
        p.advance(0.2)
    history, step = p.history
    assert history.shape[0] == 3 and step == 0.2
    q = start(VELOCITY, coefficients=[p.bands(i) for i in range(p.rows)])
    q.restore(p.time, step, history)
    assert q.measure()["energy"] == pytest.approx(p.measure()["energy"], abs=1e-11)
    for run in (p, q):
        for _ in range(4):
            run.advance(0.2)
    assert difference(p, q) < 1e-8


# atoms in vacuum, where the gradients of PBE keep a field from the last digits
LDA = {"functional": "lda_pw"}


@pytest.fixture(scope="module")
def hydrogen():
    gpu.device()
    return read_upf(espresso.pseudo("H_std.upf"))


def test_an_atom_does_not_feel_its_own_motion(hydrogen):
    """The atom of hydrogen with its electron of spin up at a velocity v:
    e^(iv.x) of the ground state, bands of the k-point v, has v^2 / 2 more
    energy, keeps it and moves rigidly, up to the plane waves that the cutoff
    takes from it; the projectors without the phase of the motion (carried)
    make it another atom."""
    side, cutoff = 9.0, 25.0
    cell = side * np.eye(3)
    atoms = np.array([[0.1, 0.2, 0.3]])
    r, [(miller, up), _] = ground(cell, atoms, [0], [hydrogen], cutoff,
                                  magmoms=np.array([1.0]), bands=2, **LDA)  # fmt: skip
    velocity = np.array([1.0, 0.0, 0.0])
    k = velocity * side / (2 * math.pi)
    grid = tuple(int(n) for n in r["grid"])
    shifted, *_ = _dft.sphere(cell, list(k), cutoff, grid)
    where = {tuple(m): i for i, m in enumerate(miller)}
    band = np.array([up[0, where[tuple(m)]] if tuple(m) in where else 0 for m in shifted])  # fmt: skip
    band = (band / np.linalg.norm(band))[None]
    moving = {"grid": grid, "kpoints": k[None], "weights": np.ones(1),
              "occupations": np.array([[[1.0]], [[0.0]]])}  # fmt: skip
    still = r["energy"] - r["entropy"] + velocity @ velocity / 2
    off = {}
    for carried in (True, False):
        p = scf.propagation(
            cell, atoms, [0], [hydrogen], velocity[None], moving, cutoff, 4 * cutoff,
            bands=[band, band], carried=carried, **LDA,
        )  # fmt: skip
        first = p.measure()
        assert first["electrons"] == pytest.approx(1)
        off[carried] = first["energy"] - still
        if not carried:
            break
        density = p.density[0].reshape(grid).copy()
        steps, dt = 40, 0.1
        for _ in range(steps):
            p.advance(dt)
        last = p.measure()
        assert last["energy"] == pytest.approx(first["energy"], abs=1.5e-3)
        assert abs(last["forces"][0] @ velocity) < 5e-4
        # the density has moved along with the atom, by 4 bohr
        waves = np.stack(np.meshgrid(*(np.fft.fftfreq(n, 1 / n) for n in grid), indexing="ij"), -1)  # fmt: skip
        phases = np.exp(-2j * math.pi * (waves @ (velocity * steps * dt / side)))
        carried_along = np.fft.ifftn(np.fft.fftn(density) * phases).real
        now = p.density[0].reshape(grid)
        assert np.abs(now - density).max() > 0.5 * now.max()
        assert np.abs(now - carried_along).max() < 0.01 * now.max()
    assert 0 < off[True] < 2.5e-4
    assert off[False] > 2 * off[True]


def test_slow_atoms_follow_the_ground_state(hydrogen):
    """Two atoms of hydrogen pulled from 1.6 to 2 bohr: the energy is that of
    the ground state where they are and a rest that falls as v^2."""
    side = 8.0
    cell = side * np.eye(3)
    options = {"smearing": "fixed", "sigma": 0.0, "bands": 4, **LDA}
    near, far = ([[0.4, 0.5, 0.5], [0.4 + d / side, 0.5, 0.5]] for d in (1.6, 2.0))
    r, bands = ground(cell, near, [0, 0], [hydrogen], **options)
    end, _ = ground(cell, far, [0, 0], [hydrogen], **options)
    assert end["energy"] - r["energy"] > 0.016
    for velocity in (0.08, 0.02):
        p = scf.propagation(
            cell, near, [0, 0], [hydrogen], [[0, 0, 0], [velocity, 0, 0]], r, CUTOFF,
            4 * CUTOFF, bands=[c for _, c in bands], **LDA,
        )  # fmt: skip
        for _ in range(round(0.4 / velocity / 0.2)):
            p.advance(0.2)
        rest = p.measure()["energy"] - end["energy"]
        assert 0.5 < rest / velocity**2 < 2.0


def test_both_spins_alike_are_none(hydrogen):
    cell = 8.0 * np.eye(3)
    atoms = np.array([[0.4, 0.5, 0.5], [0.58, 0.5, 0.5]])
    r, [(_, c)] = ground(cell, atoms, [0, 0], [hydrogen], bands=4, **LDA)
    split = {**r, "occupations": np.repeat(np.reshape(r["occupations"], (1, 1, -1)), 2, axis=0)}  # fmt: skip
    found = []
    for state, bands in ((r, [c]), (split, [c, c])):
        p = scf.propagation(cell, atoms, [0, 0], [hydrogen], [[0, 0, 0], [0.3, 0.2, 0]],
                            state, CUTOFF, 4 * CUTOFF, bands=bands, **LDA)  # fmt: skip
        for _ in range(10):
            p.advance(0.2)
        found.append(p.measure())
    assert found[1]["energy"] == pytest.approx(found[0]["energy"], abs=1e-9)
    np.testing.assert_allclose(found[1]["forces"], found[0]["forces"], atol=1e-8)


def test_what_it_refuses(aluminium):
    _, start = aluminium
    p = start((0, 0, 0))
    with pytest.raises(ValueError, match="a time step that is not zero"):
        p.advance(0.0)
    with pytest.raises(ValueError, match="corrections must be 0 or more"):
        p.advance(0.1, -1)
    with pytest.raises(ValueError, match="the potentials of one to three times"):
        p.restore(0.0, 0.1, np.zeros((1, 4)))
    with pytest.raises(ValueError, match="bands of other plane waves"):
        start((0, 0, 0), coefficients=[np.zeros((9, 7), complex)] * 2)
