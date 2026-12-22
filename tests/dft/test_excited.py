# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The parts of excited states (delta-SCF) on the processor, without a GPU: an
excitation as it is given, its orbitals counted from the electrons of each
spin, what is refused, and the fields one computation takes, with a run of
scripted results in place of the field: the ground state first, then the
excited one; from the state of the same excited state that one alone; the
ground state again where that does not converge or does not fit; and the
fields of a hybrid until its exchange is that of its bands."""

from types import SimpleNamespace

import numpy as np
import pytest

from mdapy.calculators._dft import excited, loader, scf

DOWN = {("down", 0): -1, ("down", 1): 1}


def test_an_excitation_as_given():
    rows = [(1, 0, -1.0), (1, 1, 1.0)]
    assert excited.normalized(DOWN) == rows
    # as the record of a computation holds it, and numbers of NumPy
    assert excited.normalized([["down", 0, -1.0], ("down", 1, 1)]) == rows
    given = {("up", np.int64(-2)): np.float64(-0.25), ("down", 3): 0.25}
    assert excited.normalized(given) == [(0, -2, -0.25), (1, 3, 0.25)]
    assert [type(x) for x in excited.normalized(given)[0]] == [int, int, float]


@pytest.mark.parametrize(
    ("given", "message"),
    [("down", "maps orbitals"), (1, "maps orbitals"), ({"down": 1}, "maps orbitals"),
     ([("down", 0)], "maps orbitals"), ([1, 2], "maps orbitals"),
     ({("left", 0): 0}, "maps orbitals"), ({(1, 0): 0}, "maps orbitals"),
     ({("down", 0.5): 0}, "maps orbitals"), ({("down", True): 0}, "maps orbitals"),
     ({("down", 0): "one"}, "maps orbitals"), ({("down", 0): True}, "maps orbitals"),
     ({("down", 0): float("nan")}, "maps orbitals"),
     ({}, "names no orbital"), ([], "names no orbital"),
     ([("down", 0, 1), ("down", 0, -1)], "an orbital twice"),
     ({("down", 0): -1}, "add up to -1 electrons, not zero"),
     ({("down", 0): -1, ("up", 1): 0.5}, "add up to -0.5 electrons")],
)  # fmt: skip
def test_what_is_no_excitation(given, message):
    with pytest.raises(ValueError, match=message):
        excited.normalized(given)


def test_the_orbitals_counted_from_the_electrons_of_each_spin():
    """The negatively charged vacancy of nitrogen in 63 atoms: 254 electrons,
    a moment of two, so 128 of spin up and 126 of spin down."""
    assert excited.orbitals([(1, 0, -1.0), (1, 1, 0.5), (1, 2, 0.5)], 254.0, 2.0) == [
        (1, 125, 0.0), (1, 126, 0.5), (1, 127, 0.5)]  # fmt: skip
    assert excited.orbitals([(0, 0, -0.25), (0, 1, 0.25)], 254.0, 2.0) == [
        (0, 127, 0.75), (0, 128, 0.25)]  # fmt: skip
    # a spin without electrons
    assert excited.orbitals([(0, 0, -1.0), (1, 1, 1.0)], 1.0, 1.0) == [(0, 0, 0.0), (1, 0, 1.0)]  # fmt: skip
    for row, message in (
        ((1, -3, 0.0), "no orbital -3 of spin down: the ground state has 3 full bands"),
        ((1, 0, 0.5), "holds 1 electrons in the ground state, and 1.5 after the change 0.5"),
        ((0, 1, -1.0), "the orbital 1 of spin up holds 0 electrons in the ground state, and -1"),
        ((0, 0, -1.25), "and -0.25 after"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            excited.orbitals([row], 8.0, 2.0)


def test_what_an_excited_state_does_not_take():
    excited.check("fixed", 0.0, (1, 1, 1), None)
    for arguments in (("gaussian", 2.0, (1, 1, 1), None), ("fixed", None, (1, 1, 1), None)):  # fmt: skip
        with pytest.raises(ValueError, match='takes smearing="fixed" and total_magnet'):
            excited.check(*arguments)
    with pytest.raises(ValueError, match="takes one k-point, .* not \\(2, 2, 1\\)"):
        excited.check("fixed", 2.0, (2, 2, 1), None)
    with pytest.raises(ValueError, match="takes no symmetry=True"):
        excited.check("fixed", 2.0, (1, 1, 1), True)


class State:
    """What a kept state shows."""

    def __init__(self):
        self.valid, self.followed = False, []

    def clear(self):
        self.__init__()


class Runs:
    """A field of scripted results: the options of every call, and the state
    left as the kernel leaves it."""

    def __init__(self, *changes):
        self.calls, self.changes = [], list(changes)

    def __call__(self, **options):
        self.calls.append(options)
        change = self.changes.pop(0) if self.changes else {}
        if isinstance(change, Exception):
            raise change
        options["on_start"]({"call": len(self.calls)})
        bands, followed = options["bands"], options.get("followed")
        r = dict(energy=-1.0 if followed is None else -0.75, converged=True, restarted=False,
                 bands=bands, eigenvalues=np.arange(2.0 * bands).reshape(2, 1, bands),
                 exchange_energy=0.0, exchange_ace=0.0, exchange_builds=5,
                 occupations=np.full((2, 1, bands), float(len(self.calls))))  # fmt: skip
        state = options["state"]
        state.valid, state.followed = True, []
        if followed is not None:
            r["followed_bands"] = [o[3] for o in followed]
            r["followed_overlaps"] = [1.0] * len(followed)
            state.followed = [tuple(o) for o in followed]
        r.update(change)
        return r


def arguments(**options):
    pseudo = SimpleNamespace(valence=4.0, ultrasoft=False)
    out = dict(excitation=DOWN, followed=None, total_magnetization=2.0, kpoints=None,
               kgrid=(1, 1, 1), smearing="fixed", symmetry=None, pseudos=[pseudo],
               kinds=[0, 0], charge=0.0, magmoms=None, spin_orbit=False, spin_spiral=None,
               constraint=None, dielectric=False, phonon=None, bands=None,
               functional="pbe", gamma=None, state=State(), on_start=None, stress=True,
               max_iterations=50, energy_tolerance=1e-8, start_density="kept",
               first_tolerance=1e-3)  # fmt: skip
    out.update(options)
    return out


def test_the_ground_state_then_the_excited_one():
    run, started = Runs(), []
    given = arguments(on_start=started.append)
    r = excited.field(run, given)
    ground, after = run.calls
    assert "followed" not in ground and ground["stress"] is False
    assert ground["start_density"] == "kept" and ground["symmetry"] is False
    # three of spin down: the hole in band 2, the electron in band 3
    assert after["followed"] == [(1, 2, 0.0, 2), (1, 3, 1.0, 3)]
    assert after["stress"] is True and after["start_density"] is None
    assert after["first_tolerance"] == 0.0
    # five of spin up and four more bands
    assert ground["bands"] == after["bands"] == 9
    assert (r["ground_energy"], r["energy"]) == (-1.0, -0.75)
    assert r["excitation"][0] == {"spin": "down", "orbital": 0, "change": -1.0, "occupation": 0.0,
                                  "band": 2, "energy": 11.0, "overlap": 1.0}  # fmt: skip
    assert started == [{"call": 1}]  # one computation
    # what was given is not changed
    assert given["excitation"] is DOWN and given["bands"] is None


def test_the_same_excited_state_goes_on_alone():
    state = State()
    excited.field(Runs(), arguments(state=state))
    run = Runs()
    r = excited.field(run, arguments(state=state))
    assert len(run.calls) == 1 and "ground_energy" not in r
    # one that does not converge: the ground state again, from the atoms
    run = Runs({"converged": False})
    r = excited.field(run, arguments(state=state))
    assert len(run.calls) == 3 and r["ground_energy"] == -1.0
    # other atoms, which the state does not start
    run = Runs(ValueError("an excited state follows the bands of a run before it"))
    assert "ground_energy" in excited.field(run, arguments(state=state))
    assert len(run.calls) == 3
    with pytest.raises(ValueError, match="something else"):
        excited.field(Runs(ValueError("something else")), arguments(state=state))
    # another excited state: from the ground state
    run = Runs()
    excited.field(run, arguments(state=state, excitation={("down", 0): -0.5, ("down", 1): 0.5}))  # fmt: skip
    assert len(run.calls) == 2


def test_the_second_run_after_a_restart_that_does_not_converge():
    """The calculator runs a field again that started from the last ground
    state and did not converge: then both states start anew, and the orbitals
    are those of that ground state."""

    class Kernel(Runs):
        def __call__(self, **options):
            started = options["state"].valid
            r = super().__call__(**options)
            options["state"].valid = r["converged"]  # as the kernel leaves it
            return dict(r, started=started)

    state = State()
    state.valid = True  # a ground state before
    run = Kernel({"restarted": True}, {"converged": False, "restarted": True})
    r = excited.field(run, arguments(state=state))
    assert r["restarted"] and not r["converged"] and "excitation" in r
    run = Kernel()
    r = excited.field(run, arguments(state=state))
    assert r["converged"] and not r["restarted"] and len(run.calls) == 2
    assert r["ground_energy"] == -1.0 and r["energy"] == -0.75
    assert run.calls[1]["followed"] == [(1, 2, 0.0, 2), (1, 3, 1.0, 3)]
    # from the last excited state, both anew within the one call
    run = Kernel({"converged": False}, {}, {"converged": False})
    r = excited.field(run, arguments(state=state))
    assert len(run.calls) == 3 and not r["converged"] and not r["restarted"]


def test_a_ground_state_that_does_not_converge_is_the_result(monkeypatch):
    monkeypatch.setattr(loader, "module", lambda: SimpleNamespace(State=State))
    run = Runs({"converged": False})
    r = excited.field(run, arguments(state=None))
    assert len(run.calls) == 1 and not r["converged"] and "excitation" not in r


def test_the_bands_and_the_k_point_of_a_field():
    run = Runs()
    excited.field(run, arguments(bands=6, kpoints=[[0.25, 0.0, 0.0]], kgrid=(4, 4, 4)))
    assert run.calls[0]["bands"] == 6
    with pytest.raises(ValueError, match="excitation needs 5 bands at least, not 4"):
        excited.field(run, arguments(bands=4))
    with pytest.raises(ValueError, match="takes one k-point"):
        excited.field(run, arguments(kpoints=np.zeros((2, 3))))
    with pytest.raises(ValueError, match="fills? whole bands"):
        excited.field(run, arguments(total_magnetization=1.0))


def test_the_field_of_a_hybrid():
    """The exchange made again from the bands of each step, with the
    occupations of the excited state, and few steps kept by the mixing."""
    run = Runs({}, {})
    r = excited.field(run, arguments(functional="hse", history=0))
    ground, field = run.calls
    assert ground["history"] == 0
    f = field["exchange_occupations"]
    assert np.array_equal(f[0, 0], np.arange(9) < 5)
    assert np.array_equal(f[1, 0], [1, 1, 0, 1, 0, 0, 0, 0, 0])
    assert field["exchange_each_step"] is True and field["max_iterations"] == 150
    assert r["hybrid_steps"] == 5 and r["converged"]
    assert ground["gamma"] is None
    for given, kept in ((0, 4), (3, 3), (16, 4)):
        run = Runs()
        excited.field(run, arguments(functional="hse", history=given))
        assert run.calls[1]["history"] == kept
    # with augmented bands no real orbitals
    run = Runs()
    pseudo = SimpleNamespace(valence=4.0, ultrasoft=True)
    excited.field(run, arguments(functional="hse", pseudos=[pseudo], history=0))
    assert run.calls[0]["gamma"] is False


def test_a_hybrid_that_does_not_settle():
    """No field of a fixed exchange after it: such fields can leave the excited
    state for the ground state."""
    for change in (
        {"exchange_energy": -0.5, "exchange_ace": -0.4},
        {"converged": False},
    ):
        run = Runs({}, change)
        r = excited.field(run, arguments(functional="hse", history=0))
        assert not r["converged"] and len(run.calls) == 2


def test_scf_passes_an_excitation_on(monkeypatch):
    seen = {}

    def field(run, given):
        seen.update(given, run=run)
        return {"energy": 0.0}

    monkeypatch.setattr(excited, "field", field)
    r = scf.run(np.eye(3), [[0, 0, 0]], [0], ["pseudo"], 10.0, excitation=DOWN, follow=False)  # fmt: skip
    assert r == {"energy": 0.0}
    assert seen["run"] is scf.run and seen["excitation"] is DOWN
    assert seen["follow"] is False and seen["cutoff"] == 10.0
