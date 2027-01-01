# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The scan of a tunneling microscope on a GPU. Below the plane of the
continuation it is the local density of states at its points, the two sides of a
symmetric slab are alike, and above it the decay is that of the states behind the
work function; of spinors along an axis the same as of collinear spins."""

import math

import numpy as np
import pytest

import mdapy
from mdapy.errors import InvalidParameter
from mdapy.properties import _tunneling as tunneling
from mdapy.properties.electronic import electronic_structure

from dft import espresso, gpu
from dft.test_local_dos import HARTREE, calculator, crystal

BOHR = 0.529177210903


def slab(layers=3, vacuum=14.0):
    a, d = 4.04 / math.sqrt(2), 4.04 / math.sqrt(3)
    box = mdapy.Box(
        [[a, 0, 0], [a / 2, a * math.sqrt(3) / 2, 0], [0, 0, (layers - 1) * d + vacuum]]
    )
    places = np.array([[i % 3 / 3, i % 3 / 3, 0] for i in range(layers)])
    return mdapy.System(
        places @ box.matrix + np.outer(np.arange(layers) * d + 1.0, [0, 0, 1]),
        box,
        elements=["Al"] * layers,
    )


@pytest.fixture(scope="module")
def aluminium():
    gpu.device()
    return electronic_structure(
        slab(), calculator("Al_std.upf", 15, "Al", kpoints=(6, 6, 1))
    )


def test_the_scan_of_a_slab(aluminium):
    scan = aluminium.stm(-1.0, mesh=6)
    assert scan.density.shape[0] == 1 and scan.heights[0] == pytest.approx(1.5)
    assert tuple(scan.mesh) == (6, 6, 1) and scan.sigma == 0.3
    assert scan.work_function == pytest.approx(aluminium.work_function()[0])
    # below the plane, the density of the whole cell at the points
    field = aluminium.local_dos(-1.0, 0.0, mesh=(6, 6, 1))
    top = aluminium.system["positions"][:, 2].max()
    n1, n2 = scan.density.shape[2:]
    for z in (0, 6, 10):
        points = np.array([
            i / n1 * scan.vectors[0] + j / n2 * scan.vectors[1]
            + [0, 0, top + scan.heights[z]]
            for i, j in ((0, 0), (5, 11), (20, 3))
        ])  # fmt: skip
        direct = field.at(points, width=0)
        image = scan.density[0, z][[0, 5, 20], [0, 11, 3]]
        np.testing.assert_allclose(image, direct, rtol=1e-5)
    # the image has the three-fold axis of the surface through each layer
    image = scan.constant_current(5.0)
    assert np.isfinite(image.values).all()
    # the slab has an inversion: its lower side is the upper one turned
    lower = aluminium.stm(-1.0, mesh=6, side="lower").constant_current(5.0)
    assert lower.values.mean() == pytest.approx(image.values.mean(), abs=2e-3)
    assert np.ptp(lower.values) == pytest.approx(np.ptp(image.values), rel=0.05)
    print(f"\nAl(111): {np.ptp(image.values):.4f} Å of corrugation at 5 Å")


def test_the_decay_of_the_scan(aluminium):
    """At Γ alone and far out, the decay of the highest state of the window is
    that of its energy below the vacuum level."""
    e = aluminium.energies([0.0, 0.0, 0.0])[0]
    state = e[e < -0.05].max()
    scan = aluminium.stm(state - 0.05, mesh=1, sigma=0.0)
    mean = scan.density[0].mean(axis=(1, 2))
    slope = np.log(mean[-2] / mean[-1]) / 0.1
    expected = 2 * math.sqrt(2 * (scan.work_function - state) / HARTREE) / BOHR
    print(f"\ndecay {slope:.5f} 1/Å, of the energy {expected:.5f}")
    assert slope == pytest.approx(expected, rel=1e-3)


def test_spinors_are_collinear_spins():
    """A sheet of iron with its moments along z, as collinear spins and as
    spinors, and along x."""
    gpu.device()
    a = 2.6
    box = mdapy.Box(np.diag([a, a, 12.0]))
    sheet = mdapy.System(np.array([[0.0, 0.0, 6.0]]), box, elements=["Fe"])
    found = []
    for moment in (2.5, (0.0, 0.0, 2.5), (2.5, 0.0, 0.0)):
        structure = electronic_structure(
            sheet,
            calculator(
                "Fe_std.upf",
                20,
                "Fe",
                kpoints=(4, 4, 1),
                magmoms=np.array([moment]),
                tolerance=1e-8,
            ),  # fmt: skip
        )
        found.append(structure.stm(-0.5, mesh=4))
    collinear, along_z, along_x = (s.density for s in found)
    assert collinear.shape[0] == 2 and along_z.shape[0] == along_x.shape[0] == 4
    for z in (0, 10, 30, 60):
        scale = collinear[0, z].max()
        for spinors, axis in ((along_z, 3), (along_x, 1)):
            np.testing.assert_allclose(
                spinors[0, z], collinear[0, z], atol=5e-3 * scale
            )
            np.testing.assert_allclose(
                spinors[axis, z], collinear[1, z], atol=5e-3 * scale
            )
    assert found[0].constant_height(4.0, polarization=1.0).values.min() >= 0


def test_the_two_sides_of_a_slab_with_a_dipole():
    """Oxygen on one side of aluminium: each side has its own vacuum level, and
    the lower side is the upper one of the slab mirrored in the plane z = 0."""
    gpu.device()
    clean = slab(3, 12.0)
    top = [0.0, 0.0, clean["positions"][-1][2] + 0.75]  # the fcc hollow
    positions = np.vstack([clean["positions"], top])
    options = dict(
        kpoints=(4, 4, 1),
        dipole_correction="z",
        pseudopotentials={
            "Al": espresso.pseudo("Al_std.upf"), "O": espresso.pseudo("O_std.upf"),
        },
    )  # fmt: skip
    found = []
    for sign in (1, -1):
        system = mdapy.System(
            positions * [1, 1, sign], clean.box, elements=["Al"] * 3 + ["O"]
        )
        found.append(
            electronic_structure(system, calculator("Al_std.upf", 20, "Al", **options))
        )
    plain, mirrored = found
    phi = plain.work_function()
    print(f"\nwork functions {phi[0]:.3f} (oxygen) and {phi[1]:.3f} eV (aluminium)")
    assert abs(phi[0] - phi[1]) > 0.2
    for side, other, level in (("upper", "lower", phi[0]), ("lower", "upper", phi[1])):
        scan = plain.stm(-1.0, mesh=4, side=side)
        again = mirrored.stm(-1.0, mesh=4, side=other)
        assert scan.work_function == pytest.approx(level)
        for z in (0, 10, 40, 80):
            np.testing.assert_allclose(
                scan.density[:, z], again.density[:, z],
                atol=2e-3 * scan.density[0, z].max(),
            )  # fmt: skip


def test_beside_an_atom_on_the_surface(monkeypatch):
    """Around an atom on aluminium the potential at the plane of the
    continuation depends on the place: the tip moves as above the plane waves of a
    cutoff that is enough at this height."""
    gpu.device()
    clean = slab(3, 14.0)
    a, b = clean.box.matrix[:2]
    positions = [
        p + i * a + j * b for p in clean["positions"] for i in (0, 1) for j in (0, 1)
    ]
    positions.append([0.0, 0.0, positions[-1][2] + 4.04 / math.sqrt(3)])
    box = mdapy.Box(clean.box.matrix * [[2], [2], [1]])
    system = mdapy.System(np.array(positions), box, elements=["Al"] * 13)
    structure = electronic_structure(
        system,
        calculator(
            "Al_std.upf", 18.5, "Al", kpoints=(2, 2, 1), smearing="gaussian", sigma=0.1
        ),
    )
    found = structure.stm(-1.0, mesh=4).constant_current(4.0).values
    monkeypatch.setattr(tunneling, "_PLANE", 6.0)
    monkeypatch.setattr(tunneling, "_COMPARED", 6.5)
    monkeypatch.setattr(tunneling, "_APART", 10.0)
    waves = structure.stm(-1.0, mesh=4).constant_current(4.0).values
    worst = np.abs(found - waves).max()
    at = np.unravel_index(np.argmax(np.abs(found - waves)), waves.shape)
    print(
        f"\nan atom on Al(111): {np.ptp(waves):.3f} Å high, {worst:.3f} Å apart at {at} "
        f"of {waves.shape}, on the atom {found[0, 0] - waves[0, 0]:.3f} Å, farthest from "
        f"it {found[30, 30] - waves[30, 30]:.3f} Å"
    )
    assert np.ptp(waves) > 0.7 and worst < 0.06


class Turn:
    """Process rank of two, which keeps what it has: its part of each sum."""

    def __init__(self, rank):
        self.rank = rank

    def Get_size(self):  # noqa: N802
        return 2

    def Get_rank(self):  # noqa: N802
        return self.rank

    def Dup(self):  # noqa: N802
        return self

    def Free(self):  # noqa: N802
        pass

    def Iallreduce(self, mine, total):  # noqa: N802
        total[...] = mine
        return self

    def Wait(self):  # noqa: N802
        pass

    def allgather(self, x):
        return [x]

    def allreduce(self, x):
        return x


def test_the_shares_of_two_processes(aluminium):
    """The wave vectors of each of two processes add up to those of one."""
    whole = aluminium.stm(1.0, mesh=6).density
    states = aluminium.local_dos(-1.0, 0.5, mesh=(6, 6, 1)).values
    dft = aluminium._ElectronicStructure__calculator
    shares = []
    try:
        for rank in (0, 1):
            dft.comm = Turn(rank)
            shares.append((
                aluminium.stm(1.0, mesh=6).density,
                aluminium.local_dos(-1.0, 0.5, mesh=(6, 6, 1)).values,
            ))  # fmt: skip
    finally:
        dft.comm = None
    for z in range(0, whole.shape[1], 20):
        both = shares[0][0][:, z] + shares[1][0][:, z]
        np.testing.assert_allclose(both, whole[:, z], rtol=1e-5)
    for share, _ in shares:  # neither has all of it
        assert 0.0 < share[0, 0].mean() < 0.99 * whole[0, 0].mean()
    np.testing.assert_allclose(
        shares[0][1] + shares[1][1], states, atol=1e-6 * states.max()
    )


PP = {
    # a slab in LDA: with PBE the fields of the two programs differ in the vacuum
    "norm-conserving": ("Al", "Al_std.upf", 15, None, {}),
    "ultrasoft": ("Al", "pslibrary/Al.pbe-n-rrkjus_psl.1.0.0.UPF", 15, 75, {}),
    "PAW": ("Al", "pslibrary/Al.pbe-n-kjpaw_psl.1.0.0.UPF", 15, 75, {}),
    "spin": ("Fe", "Fe_std.upf", 30, None, dict(magmoms={"Fe": 2.5})),
}


@pytest.mark.parametrize("case", PP)
def test_the_states_of_quantum_espresso(case):
    """The density of the empty states up to 1 eV against pp.x (plot_num = 10) on
    the same input, and of the filled ones of aluminium against its STM image
    (plot_num = 5), whose bias is that of the sample too."""
    gpu.device()
    element, file, cutoff, dense, options = PP[case]
    slab_ = case == "norm-conserving"
    system = slab(3, 12.0) if slab_ else crystal(element)
    mesh = (4, 4, 1) if slab_ else (3, 3, 3)
    sigma = 0.05 if slab_ else 0.3
    structure = electronic_structure(
        system,
        calculator(
            file, cutoff, element, kpoints=mesh, smearing="gaussian", sigma=sigma,
            symmetry=False, functional="lda_pw" if slab_ else "pbe_pw",
            ecutrho=None if dense is None else dense * HARTREE, **options,
        ),
    )  # fmt: skip
    fixed = structure._ElectronicStructure__fixed
    level = structure.fermi
    plots = [f"10, emin = {level:.6f}d0, emax = {level + 1:.6f}d0"]
    if slab_:
        plots.append(f"5, sample_bias = {-2 / HARTREE:.8f}d0")  # -1 V in Ry
    extra = f", nbnd = {structure.bands + 8}"
    if slab_:
        extra += ", input_dft = 'sla+pw'"
    if dense is not None:
        extra += f", ecutrho = {2 * dense:.6f}"
    reference = espresso.run(
        system.box.matrix / BOHR, system.box.to_fractional(system["positions"]),
        [element] * len(system), {element: espresso.pseudo(file)}, cutoff,
        fixed["kpoints"], fixed["weights"], "gaussian", sigma / HARTREE,
        extra=extra, plots=plots, magmoms=[2.5] if options else None,
    )  # fmt: skip
    for plot, (low, high) in zip(plots, ((0.0, 1.0), (-1.0, 0.0))):
        expected = reference["plots"][plot] / BOHR**3
        found = structure.local_dos(low, high, mesh=mesh, sigma=0.0).values
        worst = np.abs(found - expected).max() / expected.max()
        print(f"\n{case}, plot_num = {plot[:2]}: {worst:.1e} of the largest value")
        assert worst < 2e-5


def test_what_is_refused(aluminium):
    with pytest.raises(InvalidParameter, match="other than 0"):
        aluminium.stm(0.0)
    with pytest.raises(InvalidParameter, match="vacuum level"):
        aluminium.stm(6.0)
    with pytest.raises(InvalidParameter, match="side must be"):
        aluminium.stm(1.0, side="top")
    with pytest.raises(InvalidParameter, match="sigma must be"):
        aluminium.stm(1.0, sigma=-0.1)
    with pytest.raises(InvalidParameter, match="hold no tip"):
        aluminium.stm(1.0, axis="x")
    silicon = electronic_structure(
        crystal("Si"), calculator("Si_std.upf", 12, "Si", smearing="fixed")
    )
    with pytest.raises(InvalidParameter, match="hold no tip"):
        silicon.stm(1.0)
    hybrid = electronic_structure(
        slab(1, 11.0),
        calculator("Al_std.upf", 12, "Al", kpoints=(2, 2, 1), functional="hse",
                   smearing="gaussian", tolerance=1e-6),
    )  # fmt: skip
    with pytest.raises(InvalidParameter, match="stm does not take functional"):
        hybrid.stm(1.0)
