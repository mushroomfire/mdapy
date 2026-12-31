# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Dislocation cores relaxed with a flexible boundary against those of cells so
large that their boundary does not matter."""

import io
from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest

import mdapy
from mdapy.build import (
    DISLOCATIONS,
    build_crystal,
    dislocation_cylinder,
    dislocation_quadrupole,
)
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter
from mdapy.properties import _flexible_boundary as flexible
from mdapy.properties._line_lattice import SHIFTED
from mdapy.properties.defects import relax_dislocation
from mdapy.properties.phonons import phonons
from mdapy.simulation import minimize
from properties.line_crystals import crystal

SQRT3 = np.sqrt(3)

# --------------------------------------------------------------------- the cores


def cylinders(case, radius, fixed, **options):
    model = (case.name, case.a, case.elastic, radius)
    options = {"elements": case.element, "fixed": fixed} | options
    reference = dislocation_cylinder(
        *model, **{**options, "displaced": False, "force_constants": None}
    )
    return dislocation_cylinder(*model, **options), reference


def around(system, reference, middle=None):
    """The places of the reference around the line (Å), and the displacements."""
    x = reference["positions"].copy()
    box = reference.box
    x[:, :2] -= (
        middle if middle is not None else box.origin[:2] + box.matrix.sum(0)[:2] / 2
    )
    return x, system["positions"] - reference["positions"]


def differences(first, second, radius, period, burgers):
    """The largest difference in Å of two displacement fields around a line at
    the same sites, a uniform one apart."""
    (x, u), (y, v) = first, second
    near = np.flatnonzero(np.hypot(x[:, 0], x[:, 1]) < radius)
    d = x[near, None] - y[None]
    d[..., 2] -= np.round(d[..., 2] / period) * period
    apart = np.linalg.norm(d, axis=2)
    assert apart.min(axis=1).max() < 1e-3
    change = u[near] - v[apart.argmin(axis=1)]
    whole = (change - change[0]) @ burgers / (burgers @ burgers)
    change -= np.round(whole)[:, None] * burgers
    return np.linalg.norm(change - change.mean(axis=0), axis=1).max()


@cache
def iron():
    """The flexible core of the screw dislocation of iron, and its parts."""
    fe = crystal("bcc")
    system, reference = cylinders(fe, 12 + 11.2, 11.2)
    burgers = np.array([0, 0, fe.a * SQRT3 / 2])
    result = relax_dislocation(system, reference, fe.calculator, fe.constants)
    return fe, system, reference, burgers, result


def test_relaxed_core():
    fe, system, reference, burgers, result = iron()
    free = system["movable"][:, 0]
    assert result.converged and result.steps < 20
    assert result.surface_force < 1e-10
    assert len(result.max_forces) == result.steps + 1
    assert result.max_forces[-1] < 1e-3 < result.max_forces[-2]
    # the forces are those of the calculator, of the free atoms alone
    forces = fe.calculator.compute(result.system).forces
    np.testing.assert_allclose(result.forces[free], forces[free], atol=1e-9)
    assert np.isnan(result.forces[~free]).all()
    # the outer atoms moved too
    outer = (result.system["positions"] - system["positions"])[~free]
    assert np.linalg.norm(outer, axis=1).max() > 1e-3
    assert "energy" not in result.system.info and not hasattr(result, "energy")


def test_core_as_in_a_large_cylinder_and_better_than_fixed():
    fe, system, reference, burgers, _ = iron()
    core = relax_dislocation(
        system, reference, fe.calculator, fe.constants, max_force=1e-5
    ).system
    fixed = minimize(system, fe.calculator, max_force=1e-5).system
    large, perfect = cylinders(fe, 90.0, 12.0)
    large = around(minimize(large, fe.calculator, max_force=1e-5).system, perfect)
    period = fe.a * SQRT3 / 2
    off = [
        differences(around(x, reference), large, 8.0, period, burgers)
        for x in (core, fixed)
    ]
    assert off[0] < 1.5e-3
    assert off[1] > 2 * off[0]


def test_core_as_in_a_quadrupole():
    """Another geometry, periodic in every direction."""
    fe, _, reference, burgers, result = iron()
    counts = (24, 42, 1)
    model = ("bcc screw", fe.a, fe.elastic, counts)
    cell, perfect = (
        dislocation_quadrupole(*model, elements="Fe", displaced=d)
        for d in (True, False)
    )
    cell = minimize(cell, fe.calculator, max_force=1e-4).system
    # the cylinder places the line in the same way between the atoms
    size = fe.cell.box.matrix.diagonal()
    line = (
        np.array([size[0] / 6, size[1] / 6])
        + (counts[0] // 4, counts[1] // 4) * size[:2]
    )
    best = min(
        differences(
            around(result.system, reference), around(cell, perfect, line + shift), 8.0,
            fe.a * SQRT3 / 2, burgers,
        )
        for shift in quadrupole_shifts(reference, perfect, line)
    )  # fmt: skip
    assert best < 4e-3


def quadrupole_shifts(reference, perfect, near):
    """The offsets from near of places in the quadrupole around which the
    atoms lie as around the line of the cylinder, the closest first."""
    x, _ = around(reference, reference)
    first = x[np.argmin(np.hypot(x[:, 0], x[:, 1]))]
    y = perfect["positions"]
    same = np.abs((y[:, 2] - first[2]) / perfect.box.matrix[2, 2] % 1.0 - 0.5) > 0.499
    offsets = y[same, :2] - first[:2] - near
    order = np.argsort(np.linalg.norm(offsets, axis=1))
    inner = x[np.hypot(x[:, 0], x[:, 1]) < 5.0]
    found = []
    for offset in offsets[order[:20]]:
        d = inner[:, None] + [*(near + offset), 0.0] - y[None]
        period = perfect.box.matrix[2, 2]
        d[..., 2] -= np.round(d[..., 2] / period) * period
        if np.linalg.norm(d, axis=2).min(axis=1).max() < 1e-3:
            found.append(offset)
    return found[:1]


def test_thin_shell_and_the_forces_of_the_surface():
    """With a shell thinner than the potential reaches, the surface pulls on
    the free atoms; subtracting its forces on the perfect cylinder leaves
    little of that."""
    fe, _, reference, burgers, thick = iron()
    system, thin = cylinders(fe, 12 + 3.0, 3.0)
    result = relax_dislocation(system, thin, fe.calculator, fe.constants)
    assert result.converged and result.surface_force > 1e-2
    period, target = fe.a * SQRT3 / 2, around(thick.system, reference)
    off = differences(around(result.system, thin), target, 8.0, period, burgers)

    class Uncorrected(EAM):
        """The forces without those of the surface to subtract."""

        def compute(self, system, *arguments, **options):
            result = fe.calculator.compute(system, *arguments, **options)
            if np.array_equal(system["positions"], thin["positions"]):
                return SimpleNamespace(forces=np.zeros_like(result.forces))
            return result

    raw = relax_dislocation(system, thin, Uncorrected.zhou(["Fe"]), fe.constants).system
    worse = differences(around(raw, thin), target, 8.0, period, burgers)
    assert off < 2e-3 and worse > 5 * off


def test_dissociated_core_stays_in_a_large_cylinder():
    """A screw of aluminum, relaxed in a small cylinder and put into a large
    fixed one, is at rest there."""
    al = crystal("fcc")
    name = "fcc screw"
    axes = DISLOCATIONS[name].orientation
    cell = build_crystal("fcc", al.a, elements="Al", orientation=axes)
    constants = phonons(cell, al.calculator, supercell=(6, 4, 1))
    case = SimpleNamespace(**{**vars(al), "name": name})
    system, reference = cylinders(case, 24 + 11, 11.0, dissociation=20.0)
    result = relax_dislocation(system, reference, al.calculator, constants)
    assert result.converged
    large, perfect = cylinders(case, 90.0, 13.0, dissociation=20.0)
    x, u = around(result.system, reference)
    y, _ = around(perfect, perfect)
    d = np.linalg.norm(x[:, None, :2] - y[None, :, :2], axis=2)
    z = x[:, None, 2] - y[None, :, 2]
    d = np.hypot(d, z - np.round(z / cell.box.matrix[2, 2]) * cell.box.matrix[2, 2])
    j = d.argmin(axis=1)
    assert d.min(axis=1).max() < 1e-3
    start = large["positions"].copy()
    start[j] += (result.system["positions"] - system["positions"]) - (
        result.system["positions"] - system["positions"]
    ).mean(axis=0)
    done = minimize(
        large.with_columns(positions=start),
        al.calculator,
        max_force=1e-3,
        max_steps=5000,
    ).system
    burgers = np.array([0, 0, al.a / np.sqrt(2)])
    off = differences((x, u), around(done, perfect), 24.0, burgers[2], burgers)
    assert off < 0.05


def test_silicon_needs_the_shifts_of_its_sublattices():
    si = crystal("diamond")
    options = {"radius": 12 + 7.6, "fixed": 7.6}
    plain, reference = cylinders(si, **options)
    with pytest.raises(InvalidParameter, match="force_constants to disl"):
        relax_dislocation(plain, reference, si.calculator, si.constants)
    shifted, _ = cylinders(si, **options, force_constants=si.constants)
    same = dislocation_cylinder(
        si.name, si.a, si.elastic, options["radius"], elements="Si",
        fixed=options["fixed"], force_constants=si.constants, displaced=False,
    )  # fmt: skip
    np.testing.assert_array_equal(same["positions"], reference["positions"])
    large, perfect = cylinders(si, 90.0, 12.0)
    large = around(minimize(large, si.calculator, max_force=1e-5).system, perfect)
    burgers = np.array([0, 0, si.a / np.sqrt(2)])
    off = [
        differences(
            around(
                relax_dislocation(start, reference, si.calculator, si.constants).system,
                reference,
            ),
            large, 8.0, burgers[2], burgers,
        )
        for start in (shifted, plain.with_info(**{SHIFTED: True}))
    ]  # fmt: skip
    assert off[0] < 1.3e-2 and off[1] > 4 * off[0]


def test_solute_in_the_core():
    """The force constants are those of the pure crystal, the atoms are not."""
    fe, burgers = crystal("bcc"), np.array([0, 0, crystal("bcc").a * SQRT3 / 2])
    alloy = EAM.zhou(["Fe", "Mo"])

    def cylinder(radius, solute=True):
        system, reference = cylinders(fe, radius, 11.2)
        x, _ = around(system, reference)
        near = np.lexsort(
            (*np.round(x[:, ::-1].T, 3), np.hypot(x[:, 0], x[:, 1]).round(3))
        )
        elements = np.full(len(x), "Fe", dtype=object)
        elements[near[0]] = "Mo" if solute else "Fe"
        return system.with_columns(element=elements.tolist()), reference

    def relaxed(radius, solute=True):
        system, reference = cylinder(radius, solute)
        fixed = minimize(system, alloy, max_force=1e-4).system
        return around(fixed, reference)

    system, reference = cylinder(12 + 11.2)
    core = relax_dislocation(system, reference, alloy, fe.constants, max_force=1e-4)
    assert core.converged and core.system["element"].tolist().count("Mo") == 1
    large = relaxed(70.0)

    def off(field):
        return differences(field, large, 6.0, burgers[2], burgers)

    flexible = off(around(core.system, reference))
    fixed, pure = off(relaxed(12 + 11.2)), off(relaxed(12 + 11.2, solute=False))
    assert flexible < 0.3 * fixed and flexible < 0.1 * pure


def test_same_core_from_any_start():
    """The outer atoms are those that belong to the free ones: neither a core
    sheared at the start nor a finished one leaves a trace in them."""
    fe, system, reference, _, _ = iron()
    arguments = (system, reference, fe.calculator, fe.constants)
    result = relax_dislocation(*arguments, max_force=1e-6)
    x, _ = around(reference, reference)
    shear = 0.05 * np.exp(-(x[:, 0] ** 2 + x[:, 1] ** 2) / 100) * np.sign(x[:, 1])
    moved = system["positions"] + shear[:, None] * [1.0, 0.0, 1.0]
    moved[~system["movable"][:, 0]] += 1.0  # not used
    sheared = system.with_columns(positions=moved)
    other = relax_dislocation(*arguments, start=sheared, max_force=1e-6).system
    np.testing.assert_allclose(
        other["positions"], result.system["positions"], atol=3e-6
    )
    again = relax_dislocation(*arguments, start=result.system, max_force=1e-5)
    assert again.steps == 0 and again.converged
    np.testing.assert_allclose(
        again.system["positions"], result.system["positions"], atol=1e-9
    )
    # wrapped into the box, as a file may hold it
    height, places = fe.a * SQRT3 / 2, result.system["positions"].copy()
    places[:, 2] %= height
    assert np.abs(places - result.system["positions"]).max() > height / 2
    wrapped = system.with_columns(positions=places)
    again = relax_dislocation(*arguments, start=wrapped, max_force=1e-5)
    assert again.steps == 0
    with pytest.raises(InvalidParameter, match="start must have"):
        relax_dislocation(*arguments, start=sheared.filter(np.arange(len(x)) > 0))


# -------------------------------------------------------------- options and errors


def test_log_callback_and_steps(tmp_path):
    fe, system, reference, _, result = iron()
    arguments = (system, reference, fe.calculator, fe.constants)
    path, seen = tmp_path / "core.log", []
    logged = relax_dislocation(
        *arguments, log=path, callback=lambda *a: seen.append((a[0], a[2]))
    )
    rows = np.loadtxt(path)
    np.testing.assert_allclose(rows[:, 1], logged.max_forces, rtol=1e-5)
    assert [s for s, _ in seen] == list(range(1, logged.steps + 1))
    text = path.read_text()
    assert "flexible boundary" in text and "# converged after" in text
    stream = io.StringIO()
    stopped = relax_dislocation(*arguments, log=stream, callback=lambda *a: a[0] == 2)
    assert stopped.steps == 2 and not stopped.converged
    assert "stopped after 2" in stream.getvalue()
    with pytest.warns(UserWarning, match="max_steps=1"):
        short = relax_dislocation(*arguments, max_steps=1, max_step=0.05)
    moved = short.system["positions"] - system["positions"]
    assert np.linalg.norm(moved, axis=1).max() == pytest.approx(0.05)


def test_errors(monkeypatch):
    fe, system, reference, _, _ = iron()
    run = lambda *a, **k: relax_dislocation(*a, **k)  # noqa: E731
    rest = (fe.calculator, fe.constants)
    for options, message in (
        ({"max_force": 0.0}, "max_force"),
        ({"max_step": -1.0}, "max_step"),
        ({"max_steps": 1.5}, "max_steps"),
        ({"max_steps": -1}, "max_steps"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            run(system, reference, *rest, **options)
    for bad, other, message in (
        (system, reference.filter(np.arange(len(reference)) > 0), "displaced=False"),
        (system.with_box(mdapy.Box(system.box.matrix)), reference, "along z alone"),
        (
            system,
            reference.with_box(mdapy.Box(2 * reference.box.matrix, pbc=(0, 0, 1))),
            "same box",
        ),
        (system.drop("movable"), reference, "movable column"),
        (
            system.with_columns(movable=system["movable"] * [True, True, False]),
            reference,
            "the same along",
        ),
        (
            system.with_columns(movable=np.ones((len(system), 3), dtype=bool)),
            reference,
            "both free atoms and outer",
        ),
        (
            system,
            reference.with_columns(positions=reference["positions"] + [0.5, 0, 0]),
            "does not fit",
        ),
    ):
        with pytest.raises(InvalidParameter, match=message):
            run(bad, other, *rest)
    with pytest.raises(InvalidParameter, match="not dict"):
        run(system, reference, fe.calculator, {})
    along_x = build_crystal("bcc", fe.a, elements="Fe")
    with pytest.raises(InvalidParameter, match="same period"):
        run(
            system,
            reference,
            fe.calculator,
            phonons(along_x, fe.calculator, supercell=6),
        )
    monkeypatch.setattr(flexible, "memory_bytes", lambda: 1000)
    with pytest.raises(InvalidParameter, match="half of the memory"):
        run(system, reference, *rest)
    monkeypatch.setattr(type(fe.calculator), "implemented", frozenset({"energy"}))
    with pytest.raises(InvalidParameter, match="does not compute forces"):
        run(system, reference, *rest)
