# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""DFT(rescue=True) without a GPU: scf.run and the GPU part stand in, so that
which fields run, in which order, with which settings, and what the result, the
log and the errors say of it are tested on any machine. The fields themselves
are in test_rescued_field.py."""

import types
import warnings

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.calculators import DFT
from mdapy.calculators._dft import loader, rescue, scf
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.io import read, write

from dft import upf_files

GRID = (12, 12, 12)
ELECTRONS = 2 * upf_files.VALENCE
H = 27.211386245988


class State:
    steps = 1


@pytest.fixture
def pseudo(tmp_path, monkeypatch):
    part = types.SimpleNamespace(
        api="CUDA", commit="0", State=State, device_name=lambda: "none",
        device_capability=lambda: (0, 0), device_count=lambda: 1, set_device=lambda gpu: None,
        noncollinear_constants=dict(terms=1, below=0.0, above=0.0, pairs=1),
    )  # fmt: skip
    monkeypatch.setattr(loader, "module", lambda: part)
    path = upf_files.write(tmp_path / "Fe.upf", "NC")
    text = path.read_text()
    assert text.count('element="X"') == 1
    path.write_text(text.replace('element="X"', 'element="Fe"'))
    return path


def cell():
    return System(
        [[0.0, 0, 0], [2.0, 2, 2]], Box(np.eye(3) * 4.0), elements=["Fe", "Fe"]
    )


class Fields:
    """scf.run by a plan: of each call a number of steps and "ok", "fail",
    "impossible" (converged with more magnetization than electrons), or an
    error to raise. The moments of the atoms end as given."""

    def __init__(
        self, monkeypatch, *plan, moments=(1.0, 1.0), energies=None, energy=-1.0
    ):
        self.calls, self.plan, self.moments = [], list(plan), moments
        self.energies, self.energy = energies, energy
        monkeypatch.setattr(scf, "run", self)

    def __call__(self, lattice, fractional, kinds, pseudos, cutoff, **options):
        on_start, on_step = options.pop("on_start", None), options.pop("on_step", None)
        self.calls.append(options)
        step = self.plan.pop(0) if self.plan else "ok"
        if isinstance(step, BaseException):
            raise step
        steps = 3 if step == "ok" else options["max_iterations"]
        spinors = options.get("spin_orbit") or np.ndim(options["magmoms"]) == 2
        spins = 1 if options["magmoms"] is None else 4 if spinors else 2
        if on_start is not None:
            on_start(dict(spins=spins, grid=GRID, bands=12, mixed=False, kernels="mdapy",
                          history=8, gamma=False, kpoints=1, operations=1, smooth_grid=GRID, noncollinear=spins == 4,
                          weights=np.ones(1)))  # fmt: skip
        for i in range(steps if on_step else 0):
            on_step(i + 1, self.energy, 1e-3, 0.0, 0.0, 0.0, 1, False, True, False)
        # the magnetization of each atom even over the half of the cell about it
        volume = abs(np.linalg.det(lattice))
        x = np.stack(np.meshgrid(*[np.arange(n) / n for n in GRID], indexing="ij"), -1)
        d = (x[..., None, :] - fractional + 0.5) % 1.0 - 0.5
        near = np.argmin((d**2).sum(-1), axis=-1)
        m = np.asarray(self.moments, dtype=float)[near] * 2 / volume
        n = np.full(GRID, ELECTRONS / volume)
        density = n
        if spins == 2:
            density = np.stack([(n + m) / 2, (n - m) / 2])
        elif spins == 4:
            density = np.stack([n, 0 * n, 0 * n, m])
        energies = self.energies or [self.energy] * steps
        r = dict(
            converged=step != "fail", restarted=options.get("state") is not None and len(self.calls) == 1,
            energies=np.array(energies), accuracy=np.full(len(energies), 1e-6), energy=self.energy,
            forces=np.zeros((2, 3)), net_force=np.zeros(3), density=density, iterations=steps, davidson=np.ones(steps),
            operations=1, fermi=0.0, electrons=ELECTRONS, entropy=0.0, xc_entropy=0.0, bands=12, top_occupation=0.0,
            electrons_above=0.0, energy_difference=0.0, energies_agree=True,
            grid=GRID, smooth_grid=GRID, spins=spins, kernels="mdapy", kpoints=np.zeros((1, 3)), weights=np.ones(1),
            memory=dict(in_use=[0], reserved=[0], device_used=[0]), eigenvalues=np.zeros((min(spins, 2), 1, 12)),
            occupations=np.zeros((min(spins, 2) if spins != 4 else 1, 1, 12)), held=np.zeros(steps),
            strain_derivative=np.zeros((3, 3)),
        )  # fmt: skip
        if spins != 1:
            r["magnetization"] = (
                float(np.sum(self.moments)) if spins == 2 else np.zeros(3)
            )
            r["absolute_magnetization"] = 99.0 if step == "impossible" else 2.0
        if "total_magnetization" in options:
            r["spin_fermi_levels"] = np.zeros(2)
        if "constraint" in options:
            t = np.asarray(options["constraint"]["targets"], dtype=float)
            r.update(constraint_moments=t, constraint_fields=np.zeros_like(t), constraint_energy=0.5,
                     constraint_radii=np.ones(2))  # fmt: skip
        return r


def dft(pseudo, **options):
    options = {"magmoms": {"Fe": 1.0}, "rescue": True, "max_iterations": 10} | options
    return DFT(400.0, kpoints=(1, 1, 1), pseudopotentials={"Fe": pseudo}, **options)


SETTINGS = ("beta", "magnetic_beta", "preconditioner", "max_iterations")


def taken(options):
    return tuple(options[name] for name in SETTINGS)


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    return isinstance(a, State) and isinstance(b, State) or a == b


@pytest.mark.parametrize("magmoms", [None, {"Fe": 1.0}, [[0.0, 0, 1], [0.0, 0, 1]]])
def test_a_field_that_converges_runs_as_without_rescue(pseudo, monkeypatch, magmoms):
    results = []
    for on in (False, True):
        fields = Fields(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            calculator = dft(pseudo, rescue=on, magmoms=magmoms)
            result = calculator.compute(cell())
        assert len(fields.calls) == 1 and "rescue" not in calculator.last
        results.append((fields.calls[0], result))
    assert same(results[0][0], results[1][0])
    assert results[0][1].energy == results[1][1].energy
    assert "rescue" not in results[0][1].info
    assert results[1][1].info["rescue"] == "none"


def test_the_remedies_one_after_another(pseudo, monkeypatch, tmp_path):
    # the relaxation: one held field at the solution, then the free one
    fields = Fields(
        monkeypatch, "fail", "fail", "fail", "ok", "ok", moments=(-1.0, 0.0)
    )
    log = tmp_path / "dft.log"
    calculator = dft(pseudo, log=log, tolerance=1e-7)
    with pytest.warns(
        UserWarning,
        match="only by a relaxation of the moments, after 10 [+] 20 [+] 10 [+] 6 steps",
    ):
        result = calculator.compute(cell())
    first, gentle, other, held, free = fields.calls
    assert taken(first) == (0.4, 1.0, "kerker", 10)
    assert taken(gentle) == (0.2, 1.0, "kerker", 20)
    assert taken(other) == (0.4, 1.0, "ldos", 10)
    assert taken(held) == taken(free) == taken(first)
    assert "constraint" in held and "constraint" not in free
    # all from the first moments, to the tolerance given
    for options in (gentle, other):
        assert "start_density" not in options
        assert np.array_equal(options["magmoms"], [1.0, 1.0])
    for options in (first, gentle, other, free):
        assert options["energy_tolerance"] == options["density_tolerance"] == 1e-7 / H
    record = calculator.last["rescue"]
    assert record == {
        "remedy": "moments", "tried": ["mixing", "preconditioner", "moments"], "steps": [10, 20, 10, 6],
        "settings": {}, "returned": "free", "above_first": 0.0, "turned": 1, "gone": 1,
    }  # fmt: skip
    assert calculator.last["moment_relaxation"]["returned"] == "free"
    text = log.read_text()
    assert (
        "not converged in 10 steps; attempt 2 of 4: mixing 0.2, max_iterations 20"
        in text
    )
    assert "not converged in 20 steps; attempt 3 of 4: preconditioner ldos" in text
    assert "attempt 4 of 4: a relaxation of the moments" in text
    assert "rescued by a relaxation of the moments" in text
    # with the label, through a file
    path = tmp_path / "labels.xyz"
    write(path, result.attach(cell()))
    info = read(path).info
    kept = {
        k: list(v) if isinstance(v, tuple) else v
        for k, v in info["dft"]["rescue"].items()
    }
    assert info["rescue"] == "moments" and kept == record
    assert info["dft"]["arguments"]["rescue"] is True


def test_the_settings_of_a_remedy(pseudo, monkeypatch):
    # what is below 0.2 stays, and the magnetic mixing given; from "ldos" back to "kerker"
    fields = Fields(monkeypatch, "fail", "fail")
    calculator = dft(pseudo, mixing=0.1, magnetic_mixing=0.25, preconditioner="ldos")
    with pytest.warns(UserWarning, match="only by the other preconditioner"):
        calculator.compute(cell())
    assert [taken(c) for c in fields.calls] == [
        (0.1, 0.25, "ldos", 10), (0.1, 0.25, "ldos", 20), (0.1, 0.25, "kerker", 10)]  # fmt: skip
    assert calculator.last["rescue"]["settings"] == {"preconditioner": "kerker"}


def test_without_spin(pseudo, monkeypatch):
    fields = Fields(monkeypatch, "fail")
    calculator = dft(pseudo, magmoms=None)
    with pytest.warns(UserWarning, match="only by a smaller mixing") as told:
        calculator.compute(cell())
    assert "moments" not in str(told[0].message)
    assert calculator.last["rescue"]["settings"] == {
        "mixing": 0.2,
        "max_iterations": 20,
    }
    fields = Fields(monkeypatch, "fail", "fail", "fail")
    with pytest.raises(CalculationFailed, match=r"Tried after it: a smaller mixing \(20 steps\), "
                       r"the other preconditioner \(10 steps\)$"):  # fmt: skip
        calculator.compute(cell())
    assert len(fields.calls) == 3


@pytest.mark.parametrize(
    ("options", "kept"),
    [({"total_magnetization": 1.0}, ("total_magnetization",)),
     ({"constrain_moments": "penalty"}, ("constraint",)), ({"constrain_moments": True}, ("constraint",)),
     ({"spin_orbit": True}, ("spin_orbit",)), ({"magmoms": [[0.0, 0, 1], [0.0, 0, 1]]}, ()),
     ({"spin_spiral": (0.1, 0, 0), "magmoms": [[0.0, 0, 1], [0.0, 0, 1]]}, ("spin_spiral",)),
     ({"magmoms": {"Fe": 0.0}}, ())],
)  # fmt: skip
def test_what_holds_the_state_stays_and_the_relaxation_is_left_out(
    pseudo, monkeypatch, options, kept
):
    fields = Fields(monkeypatch, "fail", "fail", "fail")
    with pytest.raises(CalculationFailed, match="the other preconditioner"):
        dft(pseudo, **options).compute(cell())
    assert len(fields.calls) == 3
    for call in fields.calls:
        for name in kept:
            assert same(call[name], fields.calls[0][name])


def test_a_charge_and_hubbard_stay_through_every_remedy(pseudo, monkeypatch):
    fields = Fields(monkeypatch, "fail", "fail", "fail")
    with pytest.warns(UserWarning, match="relaxation"):
        dft(pseudo, charge=1.0, hubbard={"Fe": ("3D", 4.0)}).compute(cell())
    assert len(fields.calls) == 5
    for call in fields.calls:
        assert call["charge"] == 1.0 and call["hubbard"] == {0: ("3D", 4.0 / H)}


def test_the_multipliers_go_on_with_the_remedy(pseudo, monkeypatch):
    fields = Fields(monkeypatch, "fail")
    run = fields.__call__

    def off(*args, **options):  # the moments off their targets once
        r = run(*args, **options)
        if len(fields.calls) == 2:
            r["constraint_moments"] = r["constraint_moments"] + 0.01
        return r

    monkeypatch.setattr(scf, "run", off)
    calculator = dft(pseudo, constrain_moments=True)
    with pytest.warns(UserWarning, match="a smaller mixing"):
        calculator.compute(cell())
    assert [c["beta"] for c in fields.calls] == [0.4, 0.2, 0.2]
    assert "multipliers" in fields.calls[2]["constraint"]
    assert calculator.last["constraint_steps"] == 2


def test_a_state_no_density_can_have(pseudo, monkeypatch, tmp_path):
    fields = Fields(monkeypatch, "impossible")
    with pytest.raises(CalculationFailed, match="no density can have.*rescue=True"):
        dft(pseudo, rescue=False).compute(cell())
    # rescued; and the relaxation starts from the first field that can be
    fields = Fields(monkeypatch, "impossible", "fail", "impossible")
    log = tmp_path / "dft.log"
    with pytest.warns(UserWarning, match="relaxation"):
        dft(pseudo, log=log).compute(cell())
    assert len(fields.calls) == 5
    assert "an impossible state in 10 steps; attempt 2 of 4" in log.read_text()
    fields = Fields(monkeypatch, *["impossible"] * 3, "ok", "impossible")
    with pytest.raises(
        CalculationFailed, match="no density can have.*a relaxation of the moments"
    ):
        dft(pseudo).compute(cell())


def test_a_remedy_without_memory_is_passed_over(pseudo, monkeypatch, tmp_path):
    fields = Fields(monkeypatch, "fail", "fail", MemoryError("full"))
    log = tmp_path / "dft.log"
    calculator = dft(pseudo, log=log)
    with pytest.warns(UserWarning, match="relaxation"):
        calculator.compute(cell())
    assert (
        calculator.last["rescue"]["steps"] == [10, 20, 0, 6] and len(fields.calls) == 5
    )
    assert "out of memory; attempt 4 of 4" in log.read_text()

    class Two:  # the ranks of a communicator cannot tell each other
        Get_size = staticmethod(lambda: 2)
        Get_rank = staticmethod(lambda: 0)
        Allreduce = None

    Two.Allreduce = staticmethod(lambda *a: None)
    fields = Fields(monkeypatch, "fail", MemoryError("full"))
    with pytest.raises(MemoryError):
        dft(pseudo, comm=Two(), gpu=0).compute(cell())


def test_a_held_field_and_a_high_state(pseudo, monkeypatch):
    # the free field after the held one fails: the held one, less 0.5 hartree
    fields = Fields(monkeypatch, "fail", "fail", "fail", "ok", "fail")
    calculator = dft(pseudo)
    with pytest.warns(UserWarning, match="small fields still hold the moments") as told:
        result = calculator.compute(cell())
    assert len(told) == 1 and len(fields.calls) == 5
    assert calculator.last["rescue"]["returned"] == "held"
    assert result.energy == pytest.approx(-1.5 * H)
    # a state above what the failed attempt had reached warns, and is kept
    fields = Fields(monkeypatch, "fail", energies=[-1.0, -1.1], energy=-1.0)
    with pytest.warns(UserWarning, match="lies 1361 meV per atom above"):
        calculator.compute(cell())
    assert calculator.last["rescue"]["above_first"] == pytest.approx(0.05 * H)


def test_the_steps_from_the_last_ground_state(pseudo, monkeypatch):
    """A field from the last state that fails runs once more from the free
    atoms, as without rescue; the remedies come after it."""
    fields = Fields(monkeypatch, "fail", "fail")
    calculator = dft(pseudo, restart=True)
    with pytest.warns(UserWarning, match="a smaller mixing"):
        calculator.compute(cell())
    assert [c["beta"] for c in fields.calls] == [0.4, 0.4, 0.2]
    assert all(c["state"] is fields.calls[0]["state"] for c in fields.calls)
    # a state that no density can have converged and is kept for the next field:
    # the remedies, and the computation after them, do not start from it
    fields = Fields(monkeypatch, "impossible", "impossible", "ok", "ok")
    calculator = dft(pseudo, restart=True)
    with pytest.warns(UserWarning):
        calculator.compute(cell())
    calculator.compute(cell())
    first, second, third, after = (c["state"] for c in fields.calls)
    assert first is not second and second is not third and first is not third
    assert after is third
    fields = Fields(monkeypatch, *["impossible"] * 5)
    calculator = dft(pseudo, restart=True)
    with pytest.raises(CalculationFailed):
        calculator.compute(cell())
    failed = [c["state"] for c in fields.calls]
    fields.plan = ["ok"]
    calculator.compute(cell())
    assert all(fields.calls[-1]["state"] is not state for state in failed)


def test_what_rescue_takes(pseudo, monkeypatch):
    for options, message in (
        ({"rescue": 1}, "rescue must be True or False"),
        ({"relax_moments": True}, "leave relax_moments out"),
        ({"excitation": {("down", 0): -1, ("down", 1): 1}, "smearing": "fixed", "total_magnetization": 2.0},
         "rescue takes no excitation"),
    ):  # fmt: skip
        with pytest.raises(InvalidParameter, match=message):
            dft(pseudo, **options)
    # off, the error names it
    Fields(monkeypatch, "fail")
    with pytest.raises(
        CalculationFailed, match="did not converge in 10 steps.*rescue=True tries"
    ):
        dft(pseudo, rescue=False).compute(cell())


def test_what_became_of_the_moments():
    assert rescue.changes([1.0, -1.0, 2.0, 0.0], [0.5, 0.5, 0.05, 1.0]) == {
        "turned": 1,
        "gone": 1,
    }
    # numbers along z against the vectors of spinors; a right angle is no turn
    assert rescue.changes([1.0, 1.0], [[0.0, 0, -1], [1.0, 0, 0]]) == {
        "turned": 1,
        "gone": 0,
    }
    assert rescue.changes([[1.0, 0, 0]], [[-0.2, 5, 0]]) == {"turned": 1, "gone": 0}
    assert rescue.above([-9.0, -2.0], [1.0, 1.0], -2.0, 4) is None
    assert rescue.above(
        [-9.0, -2.0, -1.0], [1.0, 1e-6, 1e-6], -1.5, 4
    ) == pytest.approx(0.125 * H)


def test_a_relaxation_stops_at_the_strongest_hold(pseudo, monkeypatch):
    """A held field that fails at the strongest hold would only run again the
    same: the free field follows at once, not after forty of them."""
    fields = Fields(monkeypatch, *["fail"] * 60)
    with pytest.raises(CalculationFailed):
        dft(pseudo, rescue=False, relax_moments=True).compute(cell())
    held = [c["constraint"]["strength"] * H for c in fields.calls if "constraint" in c]
    np.testing.assert_allclose(held, [1.0, 2.0, 4.0, 8.0])
    assert len(fields.calls) == 6 and "constraint" not in fields.calls[-1]


def test_a_field_continued_for_a_response_is_not_rescued(pseudo, monkeypatch):
    """The response belongs to the state of the field before: another remedy
    could end in another one."""
    fields = Fields(monkeypatch)
    calculator = dft(pseudo)
    calculator.compute(cell())
    fields.plan = ["fail", "ok"]
    ground = dict(density=np.ones((2, *GRID)), becsum=None)
    with pytest.raises(CalculationFailed):
        calculator._response_density(cell(), ground)
    assert len(fields.calls) == 2 and fields.plan == ["ok"]


def test_second_derivatives_take_no_relaxed_moments(pseudo, monkeypatch):
    fields = Fields(monkeypatch, "fail", "fail", "fail")
    with pytest.raises(
        CalculationFailed, match=r"the other preconditioner \(10 steps\)$"
    ):
        dft(pseudo, hessian=True, moment_radius=1.0).compute(cell())
    assert len(fields.calls) == 3
    assert all(c["density_tolerance"] <= 1e-12 / H for c in fields.calls)


@pytest.mark.filterwarnings("ignore:.*bands of an electron temperature")
def test_more_bands_after_a_rescue(pseudo, monkeypatch):
    """Of hot electrons: the field with more bands goes on from the density and
    the settings of the rescue, and is a free one, whatever that ended in."""
    for plan, moments in (
        (["fail", "ok"], False),
        (["fail"] * 3 + ["ok", "fail"], True),
    ):
        fields = Fields(monkeypatch, *plan)
        run, before = fields.__call__, len(plan)

        def few(
            *args, run=run, fields=fields, before=before, moments=moments, **options
        ):
            r = run(*args, **options)
            r["density"] = r["density"] + 1e-3 * len(fields.calls)
            fields.ended = [*getattr(fields, "ended", []), r["density"]]
            if len(fields.calls) <= before:
                r["top_occupation"] = 0.5
            return r

        monkeypatch.setattr(scf, "run", few)
        calculator = dft(pseudo, electron_temperature=20000.0)
        with pytest.warns(UserWarning, match="converged only by") as told:
            calculator.compute(cell())
        rescued, more = fields.calls[before - 1], fields.calls[before]
        assert len(fields.calls) == before + 1 and more["bands"] > rescued["bands"]
        # after the relaxation the density of the held field, the fourth
        assert np.array_equal(more["start_density"], fields.ended[3 if moments else 1])
        assert more["beta"] == (0.4 if moments else 0.2) and "constraint" not in more
        record = calculator.last["rescue"]
        assert record["remedy"] == ("moments" if moments else "mixing")
        assert record["returned"] == "free"
        assert not any("still hold the moments" in str(w.message) for w in told)
        if moments:
            assert calculator.last["moment_relaxation"]["returned"] == "free"


def short_of_bands(monkeypatch, plan, above):
    """The fields of plan, each with bands of above[i] electrons above them
    (NaN: not looked for, its highest band half full)."""
    fields = Fields(monkeypatch, *plan)
    run = fields.__call__

    def field(*args, **options):
        r = run(*args, **options)
        i = len(fields.calls) - 1
        r["electrons_above"] = above[min(i, len(above) - 1)]
        r["top_occupation"] = 0.5
        r["bands"] = options["bands"] or 12
        r["density"] = r["density"] + 1e-3 * i
        fields.ended = [*getattr(fields, "ended", []), r["density"]]
        return r

    monkeypatch.setattr(scf, "run", field)
    return fields


def test_more_bands_by_the_electrons_above(pseudo, monkeypatch):
    # none above: a highest band half full is no reason for more
    fields = short_of_bands(monkeypatch, ["ok"], [0.0])
    calculator = dft(pseudo)
    calculator.compute(cell())
    assert len(fields.calls) == 1 and calculator.last["electrons_above"] == 0.0
    # a tail: on from the density of the field; many: from the start again
    for above, on in ((1e-4, True), (0.5, False)):
        fields = short_of_bands(monkeypatch, ["ok", "ok"], [above, 0.0])
        calculator = dft(pseudo)
        calculator.compute(cell())
        first, more = fields.calls
        assert more["bands"] > 12 and first["bands"] is None
        assert (more.get("start_density") is not None) == on
        if on:
            assert np.array_equal(more["start_density"], fields.ended[0])
        # the next computation takes as many at once
        calculator.compute(cell())
        assert len(fields.calls) == 3 and fields.calls[2]["bands"] == more["bands"]


def test_two_energies_apart_are_a_warning_and_no_failure(pseudo, monkeypatch, tmp_path):
    """A field whose energies of the input and the output density stay apart by
    more than the tolerance is a result: no remedy, no more fields, a warning
    that names the difference, once for a calculator, as the steps of a dynamics
    each have their own; within the tolerance none."""
    log = tmp_path / "dft.log"
    for apart, agree in ((3e-7, False), (3e-9, False), (-3e-7, True)):
        fields = Fields(monkeypatch, "ok")

        def field(*args, fields=fields, apart=apart, agree=agree, **options):
            return fields(*args, **options) | dict(
                energy_difference=apart, energies_agree=agree
            )

        monkeypatch.setattr(scf, "run", field)
        calculator = dft(pseudo, log=log, tolerance=1e-6)
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            calculator.compute(cell())
            calculator.compute(cell())
        assert len(fields.calls) == 2 and "rescue" not in calculator.last
        assert calculator.last["energy_difference"] == apart * H
        said = [str(w.message) for w in told if "densities differ by" in str(w.message)]
        assert len(said) == (abs(apart * H) > 1e-6 and not agree)
        assert (
            not said
            or "differ by 8.2e-06 eV, more than the tolerance of 1e-06 eV" in said[0]
        )
        assert f"input density {apart * H:.1e} eV apart" in log.read_text()


def test_too_few_bands_before_the_rescue(pseudo, monkeypatch):
    """A field that does not converge with electrons that belong above its
    bands takes more before any remedy, and from the first moments; with none
    above, a few, or bands not looked for, whatever its highest holds, the
    remedies."""
    for above in (0.0, 1e-4, np.nan):
        fields = short_of_bands(monkeypatch, ["fail", "ok"], [above, 0.0])
        calculator = dft(pseudo)
        with pytest.warns(UserWarning, match="converged only by"):
            calculator.compute(cell())
        assert len(fields.calls) == 2 and fields.calls[1]["bands"] is None
        assert calculator.last["rescue"]["remedy"] == "mixing"
    fields = short_of_bands(monkeypatch, ["fail", "ok"], [0.5, 0.0])
    calculator = dft(pseudo)
    calculator.compute(cell())
    first, more = fields.calls
    assert more["bands"] > 12 and more.get("start_density") is None
    assert taken(more) == taken(first) and "rescue" not in calculator.last


def test_a_state_of_too_few_bands_is_not_kept(pseudo, monkeypatch):
    fields = short_of_bands(monkeypatch, ["ok", "ok"], [0.5, 0.0])
    dft(pseudo, restart=True).compute(cell())
    first, more = fields.calls
    assert first["state"] is not None and more["state"] is not first["state"]


def test_bands_that_never_reach_are_warned_of(pseudo, monkeypatch):
    fields = short_of_bands(monkeypatch, ["ok"] * 9, [0.5])
    with pytest.warns(UserWarning, match="too few: 0.5 electrons belong above"):
        dft(pseudo).compute(cell())
    counts = [c["bands"] for c in fields.calls[1:]]
    assert 1 <= len(counts) <= 5 and counts == sorted(set(counts))
    # not looked for, as of spinors: by the highest band, that may be enough
    fields = short_of_bands(monkeypatch, ["ok"], [np.nan])
    with pytest.warns(UserWarning, match="5.0e-01 of a full band.*may be those"):
        dft(pseudo, bands=12).compute(cell())
    assert len(fields.calls) == 1


def test_the_default_count_of_bands():
    count = scf.bands_by_default
    assert count(64, "gaussian") == 39 and count(3, "gaussian") == 6
    assert count(64, "fixed") == 36 and count(8, "fixed", np.array([2.0, 0.0])) == 8
    # the spin with more electrons, of four atoms of 3 Bohr magnetons, and four
    assert count(64, "gaussian", np.full(4, 3.0)) == 42
    assert count(64, "gaussian", np.full(4, -3.0)) == 42
    assert count(64, "gaussian", np.array([3.0, -3.0, 3.0, -3.0])) == 39
    # spinors: a vector of each atom, one electron in each band
    assert count(64, "gaussian", np.full((4, 3), 3.0)) == 39
