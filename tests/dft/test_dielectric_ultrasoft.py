# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""epsilon_inf and the Born effective charges with ultrasoft pseudopotentials
and PAW datasets: the charges against the change of the polarization of the
Berry phase as an atom moves (tests/dft/berry.py), the field solved again at
each place, which takes nothing of the response, without and with spin, with
the core charge and with the bands on a grid of their own; both against
Quantum ESPRESSO's ph.x 7.6 run live; turned with the cell; through the
calculator, on its own grids."""

import math

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import berry, espresso, gpu, public

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
TIGHT = dict(
    energy_tolerance=1e-12, density_tolerance=1e-14, stress=False, symmetry=False
)


def files(kind):
    if kind == "paw":
        return {"Si": espresso.pseudo("pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF"),
                "C": public.path("C.pbe-n-kjpaw_psl.1.0.0.UPF")}  # fmt: skip
    if kind == "molecule":
        return {"C": public.path("C.pbe-n-kjpaw_psl.1.0.0.UPF"), "H": public.path("H.pbe-kjpaw_psl.1.0.0.UPF")}  # fmt: skip
    if kind == "mixed":  # norm-conserving carbon
        return {"Si": espresso.pseudo("pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF"), "C": espresso.pseudo("C_std.upf")}  # fmt: skip
    return {"Si": espresso.pseudo("pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF")}


def crystal(name):
    """cell, positions, symbols: SiC and silicon off their sites, and CH2."""
    if name == "ch2":
        cell = np.diag([10.0, 9.5, 9.0])
        length = 1.08 / BOHR
        c = np.array([5.0, 4.6, 4.4])
        h = [[np.sin(1.17), np.cos(1.17), 0.05], [-np.sin(1.15), np.cos(1.15), -0.04]]
        return cell, np.array([c, *(c + length * np.array(h))]) / np.diag(cell), ["C", "H", "H"]  # fmt: skip
    a = (4.36 if name == "sic" else 5.2) / BOHR
    cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    positions = np.array([[0.0, 0.0, 0.0], [0.26, 0.23, 0.255]])
    if name == "si":
        positions[1] = [0.28, 0.24, 0.25]
    return cell, positions, ["Si", "C"] if name == "sic" else ["Si", "Si"]


def solve(name, kind, k, weights, cutoff, density, functional="pbe_pw", moved=None, dielectric=False,
          rotation=None):  # fmt: skip
    """scf.run and what berry takes of it."""
    cell, positions, symbols = crystal(name)
    if rotation is not None:
        cell = cell @ rotation.T
    if moved is not None:
        atom, vector = moved
        positions[atom] += np.asarray(vector) @ np.linalg.inv(cell)
    of = files(kind)
    species = list(of)
    pps = [read_upf(of[s]) for s in species]
    kinds = [species.index(s) for s in symbols]
    electrons = sum(pps[i].valence for i in kinds)
    options = {}
    occupied = [round(electrons / 2)]
    if name == "ch2":
        occupied = [4, 2]
        options = dict(smearing="gaussian", sigma=0.002, magmoms=[2.0, 0.0, 0.0])
    grids = {}
    r = scf.run(cell, positions, kinds, pps, cutoff, on_start=grids.update, kpoints=k, weights=weights, density_cutoff=density * cutoff,
                bands=max(occupied) + 4, functional=functional, dielectric=dielectric, **TIGHT, **options)  # fmt: skip
    assert r["converged"]
    r = {**grids, **r}
    if name == "ch2":
        assert r["magnetization"] == pytest.approx(2.0, abs=1e-6)
    return {"cell": cell, "positions": positions, "kinds": kinds, "pseudos": pps, "cutoff": cutoff,
            "functional": functional, "occupied": occupied, "symbols": symbols, "r": r}  # fmt: skip


def strings(axis, along, across):
    """A mesh along k-points along the reciprocal vector axis and across the
    others, off Gamma, the k-points at the start of its strings, and the
    weights of both."""
    counts = [across, across, across]
    counts[axis] = along
    index = np.indices(counts).reshape(3, -1).T
    k = (index + 0.5) / counts
    start = k[index[:, axis] == 0]
    start[:, axis] = 0.0
    return k, np.full(len(k), 1 / len(k)), start, np.full(len(start), 1 / len(start))


@pytest.mark.parametrize(
    ("name", "kind", "cutoff", "density", "functional", "mesh"),
    [
        ("sic", "paw", 44.0, 8.0, "pbe_pw", (24, 1)),
        ("sic", "paw", 44.0, 8.0, "lda_pw", (16, 2)),
        ("si", "us", 36.0, 8.0, "lda_pw", (48, 1)),
        ("ch2", "molecule", 32.0, 16.0, "lda_pw", (4, 1)),
        ("ch2", "molecule", 32.0, 16.0, "pbe_pw", (4, 1)),
    ],
)
def test_the_charges_are_those_of_the_polarization(name, kind, cutoff, density, functional, mesh):  # fmt: skip
    """The response is the derivative inside the set of plane waves of each
    k-point, the Berry phase goes through the sets of all: the edge of the
    sets parts the two, less with a larger cutoff and of either sign (SiC of
    PAW 2e-3 at 28 hartree; from 44 to 72 the response itself moves by 8e-5, the
    Berry phase by 2e-5). The other errors of the reference are smaller: its
    string, extrapolated, 1e-6, and the displacement, extrapolated from two
    steps, 1e-6."""
    axis, atom, step = 2, 1, 0.01
    k, w, start, share = strings(axis, *mesh)
    setting = (name, kind, k, w, cutoff, density, functional)
    here = solve(*setting, dielectric=True)
    assert here["r"]["dielectric_converged"]
    born = np.asarray(here["r"]["born_charges"])
    column = np.linalg.inv(here["cell"])[:, axis]
    for direction in (1, 2):
        found = []
        for h in (step, 2 * step):
            ahead, behind = (
                solve(*setting, moved=(atom, sign * h * np.eye(3)[direction]))
                for sign in (1, -1)
            )
            found.append(berry.charge(ahead, behind, atom, direction, h, axis, start, share, 4 * mesh[0]))  # fmt: skip
        (near, change), (far, _) = found
        reference = near + (near - far) / 3
        ours = column / np.linalg.norm(column) @ born[atom, :, direction]
        print(f"{name} {kind} density {density}: Z* {ours:.7f}, Berry phase {reference:.7f} "
              f"({change:.1e} by its string, {reference - near:.1e} by its step), {ours - reference:+.1e}")  # fmt: skip
        assert abs(ours - reference) < 1e-4


@pytest.mark.parametrize(
    ("name", "kind", "cutoff", "density", "functional"),
    [
        ("sic", "paw", 14.0, 4.0, "pbe_pw"),
        ("sic", "paw", 14.0, 8.0, "lda_pw"),
        ("sic", "mixed", 14.0, 8.0, "pbe_pw"),
        ("si", "us", 12.0, 8.0, "pbe_pw"),
        # 16 times: at 8 the density of the vacuum rings about zero, and epsilon
        # is 8e-4 off that of ph.x
        ("ch2", "molecule", 14.0, 16.0, "lda_pw"),
    ],
)
def test_against_ph(tmp_path, name, kind, cutoff, density, functional):
    """Off Gamma, where ph.x leaves out the slope of the projectors of l = 1."""
    k = (np.indices((2, 2, 2)).reshape(3, -1).T + 0.5) / 2
    if name == "ch2":
        k = np.array([[0.25, 0.25, 0.25], [-0.25, -0.25, -0.25]])
    w = np.full(len(k), 1 / len(k))
    ours = solve(name, kind, k, w, cutoff, density, functional, dielectric=True)
    r = ours["r"]
    assert r["dielectric_converged"]
    of = {}
    for element, path in files(kind).items():  # in one folder for pw.x
        of[element] = tmp_path / path.name
        of[element].symlink_to(path)
    extra = f"nbnd = {max(ours['occupied']) + 4}, ecutrho = {2 * density * cutoff:.10f}"
    grids = zip(("nr1", "nr2", "nr3", "nr1s", "nr2s", "nr3s"), [*r["grid"], *(r["smooth_grid"] or r["grid"])])  # fmt: skip
    extra += "".join(f", {key} = {int(n)}" for key, n in grids)
    if functional == "lda_pw":
        extra += ", input_dft = 'sla+pw'"
    options = {}
    if name == "ch2":
        extra += ", tot_magnetization = 2"
        options["magmoms"] = [2.0, 0.0, 0.0]
    qe = espresso.run(ours["cell"], ours["positions"], ours["symbols"], of, cutoff, k, w, conv_thr=1e-14, threads=6,
                      extra=extra, phonon="epsil = .true., trans = .false., tr2_ph = 1e-18", **options)  # fmt: skip
    for ours_, theirs, what in ((r["dielectric"], qe["dielectric"], "epsilon"), (r["born_charges"], qe["born"], "Z*")):  # fmt: skip
        print(f"{name} {kind} {functional} density {density}: {what} of {np.abs(ours_).max():.6f} within "
              f"{np.abs(ours_ - theirs).max():.1e} of ph.x")  # fmt: skip
    np.testing.assert_allclose(r["dielectric"], qe["dielectric"], atol=1e-4)
    np.testing.assert_allclose(r["born_charges"], qe["born"], atol=1e-4)


@pytest.mark.parametrize(("functional", "error"), [("lda_pw", 1e-6), ("pbe_pw", 1e-5)])
def test_turned_with_the_cell(functional, error):
    """The tensors turn with the cell and epsilon is symmetric; with PBE to the
    directions of the one-center terms of PAW, which stay as the crystal turns:
    6e-6 with any cutoff and grid, 1e-7 without PAW."""
    k, w, _, _ = strings(2, 2, 2)
    setting = ("sic", "paw", k, w, 12.0, 8.0, functional)
    r = solve(*setting, dielectric=True)["r"]
    c, s, c2, s2 = math.cos(0.4), math.sin(0.4), math.cos(0.3), math.sin(0.3)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c2, -s2], [0, s2, c2]])  # fmt: skip
    turned = solve(*setting, dielectric=True, rotation=rotation)["r"]
    for name in ("dielectric", "born_charges"):
        np.testing.assert_allclose(turned[name], rotation @ r[name] @ rotation.T, atol=error)  # fmt: skip
    np.testing.assert_allclose(r["dielectric"], r["dielectric"].T, atol=1e-6)


def test_through_the_calculator():
    """ElectronicStructure.dielectric with PAW: the field of a symmetric mesh,
    then the response on the whole mesh at its density, occupations of the
    projectors and grids, against one run of both without symmetry; the
    tensors of zincblende are alike along x, y and z."""
    import mdapy
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import electronic_structure

    cell = crystal("sic")[0]
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    system = mdapy.System(
        positions @ cell * BOHR, mdapy.Box(cell * BOHR), elements=["Si", "C"]
    )
    dft = DFT(14 * 27.211386245988, kpoints=(4, 4, 4), smearing="fixed", tolerance=1e-9,
              pseudopotentials=files("paw"))  # fmt: skip
    structure = electronic_structure(system, dft)
    response = structure.dielectric(4)
    epsilon, born = response.epsilon, response.born_charges
    ground = structure._ElectronicStructure__fixed
    r = scf.run(cell, positions, [0, 1], [read_upf(f) for f in files("paw").values()], 14.0, kgrid=(4, 4, 4),
                bands=8, density_cutoff=ground["density_cutoff"], grid=ground["grid"],
                smooth_grid=ground["smooth_grid"], functional=dft.functional, dielectric=True, **TIGHT)  # fmt: skip
    print("calculator: density cutoff", ground["density_cutoff"], "grids", ground["grid"], ground["smooth_grid"],
          "epsilon", epsilon[0, 0], "apart", np.abs(epsilon - r["dielectric"]).max(), "charges",
          np.abs(born - r["born_charges"]).max(), "from cubic", np.abs(epsilon - epsilon[0, 0] * np.eye(3)).max(),
          max(np.abs(z - z[0, 0] * np.eye(3)).max() for z in born))  # fmt: skip
    np.testing.assert_allclose(epsilon, r["dielectric"], atol=1e-5)
    np.testing.assert_allclose(born, r["born_charges"], atol=1e-5)
    np.testing.assert_allclose(epsilon, epsilon[0, 0] * np.eye(3), atol=1e-5)
    for z in born:
        np.testing.assert_allclose(z, z[0, 0] * np.eye(3), atol=1e-5)
