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
import mdapy.build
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


@pytest.mark.parametrize("name", ["perfect", "strained"])
def test_a_repeated_cell_through_its_wave_vectors(name):
    """The frame of two cells of iron from the wave vectors 0 and 1/2 of one,
    with the operations that keep them, against the label of the four atoms.
    That one takes no operations, and the grid of the density breaks the
    inversion that takes one atom of the strained cell to the other, by 0.06
    eV/Å² at this cutoff: against its mean over the inversion."""
    from mdapy.properties.electronic import electronic_structure

    settings = dict(pseudopotentials={"Fe": "Fe_std.upf"}, tolerance=1e-10)
    cell = mdapy.build.build_crystal("bcc", 2.87, elements="Fe")
    if name == "strained":
        cell = frame("fe")
    one = calculator("fe", kpoints=(2, 2, 2), **settings)
    found = electronic_structure(cell, one).hessian((2, 1, 1))
    assert not one.hessian  # as it was given
    two = mdapy.System(found["positions"], found.box, elements=["Fe"] * 4)
    whole = calculator("fe", kpoints=(1, 2, 2), hessian=True, **settings)
    other = whole.compute(two, ("energy", "forces", "virial")).attach(two)
    assert whole.last["grid"][0] == 2 * one.last["grid"][0]
    assert set(found.table.columns) == set(other.table.columns)
    assert set(found.info) == set(other.info)
    expected = {k: np.asarray(other.info[k]) for k in found.info if k != "dft"}
    if name == "strained":
        places = two["positions"] @ np.linalg.inv(two.box.matrix)
        apart = (places[1] - places)[:, None] - places
        apart -= np.rint(apart)
        to = np.abs(apart).sum(axis=2).argmin(axis=1)  # of the inversion
        assert np.abs(apart[np.arange(4), to]).max() < 1e-12
        matrix = expected["hessian"].reshape(4, 3, 4, 3)
        change = expected["moment_response"].reshape(4, 4, 3)
        # its own inverse; an odd number of directions changes its sign
        expected["hessian"] = 0.5 * (matrix + matrix[to][:, :, to]).ravel()
        expected["moment_response"] = 0.5 * (change - change[to][:, to]).reshape(4, 12)
    for key, off in (("hessian", 1e-3), ("moment_response", 1e-3), ("energy", 1e-5),
                     ("virial", 1e-3), ("magnetization", 1e-4)):  # fmt: skip
        a, b = np.asarray(found.info[key]), expected[key]
        print(name, key, np.abs(a - b).max(), "of", np.abs(b).max())
        np.testing.assert_allclose(a, b, atol=off, rtol=0)
    for key in ("forces", "magmoms", "mforces"):
        np.testing.assert_allclose(found[key], other[key], atol=1e-3)
    said = found.info["dft"]["hessian"]
    assert said["method"].endswith("unfolded from the wave vectors of the cell")
    assert said["unit"] == "eV/Å²" and said["order"] == "1x 1y 1z 2x 2y 2z ..."
    assert said["moments"] == "relaxed"
    cell = said["cell"]
    assert cell["atoms"] == 2 and list(cell["repeats"]) == [2, 1, 1]
    assert list(cell["kpoints"]) == [2, 2, 2] and list(said["kpoints"]) == [1, 2, 2]
    for settings in (found.info["dft"]["arguments"], other.info["dft"]["arguments"]):
        assert list(settings["kpoints"]) == [1, 2, 2]
    # the operations leave fewer displacements than the 2 x 6 of both, but not
    # an inversion about a place that is none of the grid
    solved = said["irreducible_displacements"]
    assert solved == 12 if name == "strained" else solved < 12
    assert set(other.info["dft"]["hessian"]) <= set(said)


def test_the_frame_is_the_same_without_the_label():
    system = frame("si")
    plain, labelled = calculator("si", tolerance=1e-12), calculator("si", hessian=True)
    a, b = plain.compute(system), labelled.compute(system)
    assert a.energy == pytest.approx(b.energy, abs=1e-9)
    np.testing.assert_allclose(a.forces, b.forces, atol=1e-6)
    assert "hessian" not in plain.last and "hessian" not in a.info


@pytest.mark.parametrize(
    "name, kind, cutoff, density, off",
    [("Fe", "std", 20.0, 4, 3e-3), ("SiC", "std", 14.0, 4, 2e-4), ("Si", "rrkjus", 12.5, 4, 5e-5),
     ("Si", "kjpaw", 12.5, 4, 5e-5), ("Fe", "kjpaw", 20.0, 8, 5e-3)],
)  # fmt: skip
def test_a_wave_vector_and_the_cell_that_repeats_it(name, kind, cutoff, density, off):
    """The matrix of q = (1/2, 0, 0) against the label of the two cells that
    hold it, at low cutoffs, with PBE, of each kind of pseudopotential, and of
    PAW iron with its moments and LDA (with PBE the grid of the density leaves
    0.9 eV/Å² of a shift of all atoms at this cutoff, and hessian warns): with
    the changes cut at |G|, not at |q + G|, 0.9 eV/Å² apart for iron with PBE,
    0.02 for SiC and 0.08 for silicon with augmentation."""
    from mdapy.properties.electronic import electronic_structure

    fcc = 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    symbols, positions, box = {
        "Fe": (["Fe", "Fe"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], 2.87 * np.eye(3)),
        "SiC": (["Si", "C"], [[0.0, 0.0, 0.0], [0.26, 0.23, 0.255]], 4.36 * fcc),
        "Si": (["Si", "Si"], [[0.0, 0.0, 0.0], [0.26, 0.24, 0.255]], 5.43 * fcc),
    }[name]
    files = {s: espresso.pseudo(f"{s}_std.upf") for s in symbols}
    if kind != "std":
        spin = "spn-" if name == "Fe" else "n-"
        files = {name: espresso.pseudo(f"pslibrary/{name}.pbe-{spin}{kind}_psl.1.0.0.UPF")}  # fmt: skip
    settings = dict(pseudopotentials=files, ecutrho=density * cutoff * HARTREE, tolerance=1e-11,
                    max_iterations=300)  # fmt: skip
    settings.update(dict(sigma=0.3) if name == "Fe" else dict(smearing="fixed"))
    if (name, kind) == ("Fe", "kjpaw"):
        settings.update(magmoms={"Fe": 2.0}, functional="lda_pw")
    cell = mdapy.System(np.array(positions) @ box, mdapy.Box(box), elements=symbols)
    one = DFT(cutoff * HARTREE, kpoints=(2, 2, 2), **settings)
    fixed = electronic_structure(cell, one)._ElectronicStructure__converge()
    found = one._dynamical(fixed, np.array([2, 2, 2]), np.array([0.5, 0.0, 0.0]))
    whole = np.concatenate([cell["positions"], cell["positions"] + box[0]])
    two = mdapy.System(whole, mdapy.Box(box * [[2], [1], [1]]), elements=symbols * 2)
    radius = dict(moment_radius=1.0) if "magmoms" in settings else {}
    dft = DFT(cutoff * HARTREE, kpoints=(1, 2, 2), hessian=True, **radius, **settings)
    blocks = np.reshape(dft.compute(two).info["hessian"], (2, 6, 2, 6))
    # exchange and correlation on the same points in both
    assert tuple(dft.last["grid"]) == (2 * one.last["grid"][0], *one.last["grid"][1:])
    if "magmoms" in settings:  # one magnetic state in both
        moments = one.last["magnetization"], dft.last["magnetization"] / 2
        print("moments of the cell", moments)
        assert moments[0] > 3.0 and moments[1] == pytest.approx(moments[0], abs=1e-4)
    # a displacement of the other sign in the second cell
    expected = blocks[0, :, 0] - blocks[0, :, 1]
    apart = np.abs(found - expected).max()
    print("q = 1/2 off", name, kind, apart, "of", np.abs(expected).max())
    assert apart < off
    # q and -q are one wave vector
    assert np.abs(found.imag).max() < 2e-5
    assert np.abs(expected).max() > 5  # that of iron with LDA is 6.1
