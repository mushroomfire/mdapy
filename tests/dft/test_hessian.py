# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The labels of DFT(hessian=True): the second derivatives of the energy and
the change of the moments of a frame off equilibrium, written to a file and
read back, against the forces and moments of the same frame moved a little
both ways, with fields of their own; that a shift of all atoms changes nothing
in it; what the label says of itself; and that nothing else of the frame
changes."""

import contextlib
import warnings

import numpy as np
import pytest

import mdapy
from mdapy import io
from mdapy.calculators import DFT

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

HARTREE = 27.211386245988
STRAIN = np.eye(3) + np.array([[0.02, 0.01, 0.0], [0.0, -0.015, 0.008], [0.012, 0.0, 0.01]])  # fmt: skip


def frame(name):
    """A strained cell of two atoms, one off its site. An inversion
    between the two like atoms is all the symmetry left."""
    if name == "si":
        cell, place = 5.43 * 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), [0.26, 0.24, 0.255]  # fmt: skip
        return mdapy.System(np.array([[0.0] * 3, place]) @ cell @ STRAIN, mdapy.Box(cell @ STRAIN), elements=["Si"] * 2)  # fmt: skip
    cell = 2.87 * STRAIN
    return mdapy.System(np.array([[0.0] * 3, [0.52, 0.47, 0.51]]) @ cell, mdapy.Box(cell), elements=["Fe"] * 2)  # fmt: skip


SETTINGS = {
    "si": dict(encut=12 * HARTREE, kpoints=(3, 2, 2), smearing="fixed",
               pseudopotentials={"Si": "Si_std.upf"}),
    "fe": dict(encut=20 * HARTREE, kpoints=(2, 2, 3), smearing="gaussian", sigma=0.3, magmoms={"Fe": 3.0},
               moment_radius=0.8, pseudopotentials={"Fe": "pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"}),
}  # fmt: skip


def calculator(name, **more):
    settings = dict(SETTINGS[name], **more)
    files = {e: espresso.pseudo(f) for e, f in settings.pop("pseudopotentials").items()}
    return DFT(settings.pop("encut"), pseudopotentials=files, **settings)


@pytest.mark.parametrize("name", ["si", "fe"])
def test_a_label_predicts_the_frames_around_it(name, tmp_path):
    system, dft = frame(name), calculator(name, hessian=True)
    # the hard density of the PAW dataset of iron on the grid of this cutoff
    expected = (
        pytest.warns(UserWarning, match="shift of all atoms together changes a force")
        if name == "fe"
        else contextlib.nullcontext()
    )
    with expected:
        # pytest.warns gives back the warnings it does not match, past the filters
        warnings.filterwarnings("ignore", "Set OLD_ERROR_HANDLING", DeprecationWarning)
        result = dft.compute(system, ("energy", "forces", "virial"))
    file = tmp_path / "label.xyz"
    io.write(file, result.attach(system))
    read = io.read(file)
    hessian = np.asarray(read.info["hessian"], dtype=float)
    assert hessian.shape == (36,)
    hessian = hessian.reshape(6, 6)
    np.testing.assert_array_equal(hessian, dft.last["hessian"])
    np.testing.assert_array_equal(hessian, hessian.T)
    said = read.info["dft"]["hessian"]
    assert said["unit"] == "eV/Å²" and said["order"] == "1x 1y 1z 2x 2y 2z ..."
    assert said.get("moments") == ("relaxed" if name == "fe" else None)
    assert said.get("moment_response_of") == ("magmoms" if name == "fe" else None)
    assert said["method"] == "perturbation theory" and said["irreducible_displacements"] == 6  # fmt: skip
    assert list(said["kpoints"]) == list(SETTINGS[name]["kpoints"])
    assert said["sym_error"] < 1e-4
    assert read.info["hessian_projected"]
    np.testing.assert_allclose(hessian.reshape(2, 3, 2, 3).sum(axis=2), 0, atol=1e-12)
    assert said["density_crossing"] == 0
    assert said["asr_residual"] > 0.5 if name == "fe" else said["asr_residual"] < 1e-3
    assert read.info["dft"]["arguments"]["hessian"] is True
    assert read.info["dft"]["internal"]["density_tolerance"] <= 1.0001e-12

    # the frames moved both ways by two steps, their fields without a label:
    # the slopes at a step of zero. The mean position stays, as that of the
    # label, which leaves out what a shift changes on the grid
    move = np.random.default_rng(5).normal(size=(2, 3))
    move -= move.mean(axis=0)
    move /= np.abs(move).max()
    plain, slopes = calculator(name, tolerance=1e-11), []
    for step in (0.002, 0.001):
        ends = []
        for sign in (step, -step):
            moved = mdapy.System(system["positions"] + sign * move, system.box, elements=list(system["element"]))  # fmt: skip
            forces = np.asarray(plain.compute(moved).forces)
            ends.append((forces, smooth_moments(plain, moved) if name == "fe" else 0.0))
        slopes.append([(a - b) / (2 * step) for a, b in zip(*ends, strict=True)])
    change, moved = ((4 * b - a) / 3 for a, b in zip(*slopes, strict=True))
    predicted = -(hessian @ move.ravel()).reshape(2, 3)
    print(name, "forces", np.abs(change - predicted).max(), "of", np.abs(change).max(), said)  # fmt: skip
    np.testing.assert_allclose(change, predicted, atol=2e-3 * np.abs(change).max())
    if name == "si":
        assert (
            "moment_response" not in read.info and "magmoms" not in read.table.columns
        )
        return
    response = np.asarray(read.info["moment_response"], dtype=float)
    assert response.shape == (2, 6)
    print("moments", moved, "predicted", response @ move.ravel())
    np.testing.assert_allclose(response @ move.ravel(), moved, atol=1e-2 * np.abs(moved).max())  # fmt: skip
    # the moments of the frame are those that the response is the change of
    np.testing.assert_allclose(read["magmoms"], smooth_moments(dft, system), atol=1e-9)
    assert not np.asarray(read["mforces"]).any()
    assert read.info["dft"]["moments"]["magmoms"] == "constraint"
    assert said["radius"] == 0.8 and said["inner_radius"] == pytest.approx(0.8 / 1.2)
    assert read.info["dft"]["constraint_radii"]["Fe"] == pytest.approx(0.8)
    assert said["largest_moment_response"] == np.abs(response).max()
    np.testing.assert_allclose(response.reshape(2, 2, 3).sum(axis=1), 0, atol=1e-12)
    assert 0 < said["moment_mean_residual"] < 0.02


def test_the_long_tail_of_hot_electrons():
    """Fermi and Dirac's occupations fall as exp(-e / kT): at 3 eV the bands
    left out where they are under 7e-5 were 1e-3 of the label of aluminium."""
    hot = dict(smearing="fermi-dirac", sigma=3.0, bands=50, max_iterations=300)
    system = frame("si")
    result = calculator("si", hessian=True, **hot).compute(system)
    assert result.info["dft"]["hessian"]["asr_residual"] < 5e-4
    move = np.random.default_rng(5).normal(size=(2, 3))
    move -= move.mean(axis=0)
    plain, slopes = calculator("si", tolerance=1e-11, **hot), []
    for step in (0.01, 0.005):
        ends = [
            np.asarray(plain.compute(mdapy.System(system["positions"] + h * move, system.box, elements=["Si"] * 2)).forces)
            for h in (step, -step)
        ]  # fmt: skip
        slopes.append((ends[0] - ends[1]) / (2 * step))
    slope = (4 * slopes[1] - slopes[0]) / 3
    slope -= slope.mean(axis=0)
    hessian = np.reshape(result.info["hessian"], (6, 6))
    off = np.abs(slope + (hessian @ move.ravel()).reshape(2, 3)).max()
    print("hot", off, "of", np.abs(slope).max(), result.info["dft"]["hessian"])
    assert off < 1e-4 * np.abs(slope).max()


def smooth_moments(dft, system):
    """The moments of smooth spheres of 0.8 Å of the density of the last field."""
    from mdapy.calculators._dft import constraint

    fixed = dft._DFT__fixed
    radii = np.full(2, 0.8 / 1.2 / 0.529177210903)
    around = constraint.spheres(fixed["cell"], fixed["grid"], fixed["positions"], radii, "smooth")  # fmt: skip
    up, down = fixed["density"]
    return constraint.moments(around, up - down, abs(np.linalg.det(fixed["cell"])))


def test_the_frame_is_the_same_without_the_label():
    system = frame("si")
    plain, labelled = calculator("si", tolerance=1e-12), calculator("si", hessian=True)
    a, b = plain.compute(system), labelled.compute(system)
    assert a.energy == pytest.approx(b.energy, abs=1e-9)
    np.testing.assert_allclose(a.forces, b.forces, atol=1e-6)
    assert "hessian" not in plain.last and "hessian" not in a.info
