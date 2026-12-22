# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The first order of the spin-orbit coupling on flat spin spirals, the
Dzyaloshinskii-Moriya interaction: against the energies of the supercell of a
spiral with a small spin-orbit coupling of either sign, its moments turning
about each axis; odd in q and in the mirror image of the crystal, none with
inversion and none without moments; the pass at a fixed density against the
field; and spiralization with the DFT. The crystal is a cell of iron and
platinum at a low cutoff, platinum off the centre: a test crystal, no
material."""

import math

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.errors import InvalidParameter

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
HARTREE = 27.211386245988
CELL = np.diag([2.73, 2.73, 3.71])  # Å
CUTOFF = 16.0  # hartree
SMEARING = dict(smearing="fermi-dirac", sigma=0.02)


def _files():
    return {"Fe": espresso.pseudo("Fe_fr.upf"), "Pt": espresso.pseudo("Pt_fr.upf")}


def _crystal(second=(0.5, 0.5, 0.55)):
    x = np.array([[0.0, 0.0, 0.0], second])
    return System(x @ CELL, Box(CELL), elements=["Fe", "Pt"])


def _dft_of(**changes):
    from mdapy.calculators import DFT

    options = dict(kpoints=(6, 2, 2), smearing="fermi-dirac", sigma=0.02 * HARTREE, tolerance=1e-9,
                   magmoms={"Fe": 3.0}, functional="lda_pw", max_iterations=200, pseudopotentials=_files())  # fmt: skip
    options.update(changes)
    return DFT(CUTOFF * HARTREE, **options)


def test_first_order_is_the_slope_of_the_supercell(monkeypatch):
    """A spiral of q = b1 / 3 in a crystal without any symmetry: the free
    energy of the cell three times as long, its moments turned by hand about x,
    y or z of the crystal and its spin-orbit coupling scaled by plus and minus
    a small factor, has the slope that the first order gives on the bands of
    the spiral, both fields self-consistent."""
    from mdapy.calculators._dft import scf, spin_orbit
    from mdapy.calculators._dft.upf import read_upf, scalar_part

    files = [read_upf(f) for f in _files().values()]
    pseudos = [scalar_part(pp) for pp in files]
    couplings = [spin_orbit.couplings(pp) for pp in files]
    cell = CELL / BOHR
    x = np.array([[0.0, 0.0, 0.0], [0.46, 0.53, 0.55]])
    copies = 3
    q = np.array([1.0 / copies, 0.0, 0.0])
    options = dict(functional="lda_pw", cutoff=CUTOFF, beta=0.3, energy_tolerance=1e-12, density_tolerance=1e-12,
                   max_iterations=300, symmetry=False, stress=False, **SMEARING)  # fmt: skip
    # K + (j + 1/2) q of the k-points K of the supercell
    k = np.array([[(j + 0.5) / copies, b / 2, c / 2] for j in range(copies) for b in range(2) for c in range(2)])  # fmt: skip
    angle = 2 * np.pi * (x @ q)
    sizes = np.array([3.0, 0.0])
    m = sizes[:, None] * np.column_stack([np.cos(angle), np.sin(angle), 0 * angle])
    spiral = scf.run(cell, x, [0, 1], pseudos, kpoints=k, magmoms=m, spin_spiral=q,
                     spin_couplings=couplings, **options)  # fmt: skip
    assert spiral["converged"]
    of_bands = spiral["band_couplings"]
    assert of_bands.shape == (len(k), spiral["bands"], 2, 3)
    first = np.einsum("k,kb,kbai->ai", spiral["weights"], spiral["occupations"], of_bands)  # fmt: skip
    print(f"\nfirst order, hartree: Fe {first[0]}, Pt {first[1]}")
    big = np.diag([copies, 1, 1]) @ cell
    atoms = np.concatenate([(x + [c, 0, 0]) / [copies, 1, 1] for c in range(copies)])
    phase = 2 * np.pi * copies * q[0] * atoms[:, 0]
    grid = spiral["grid"]
    wave = np.linalg.norm(q @ (2 * math.pi * np.linalg.inv(cell).T))
    common = dict(
        options, grid=(copies * grid[0], grid[1], grid[2]), smooth_grid=(copies * grid[0], grid[1], grid[2]),
        density_cutoff=0.5 * (math.sqrt(8 * CUTOFF) + wave) ** 2,
        kpoints=np.array([[0.0, b / 2, c / 2] for b in range(2) for c in range(2)]),
    )  # fmt: skip
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    strengths = spin_orbit.strengths
    # the axis of the moments n and a direction normal to it, right-handed
    for a in range(3):
        n = np.eye(3)[a]
        u, v = np.eye(3)[(a + 1) % 3], np.eye(3)[(a + 2) % 3]
        moments = np.tile(sizes, copies)[:, None] * (np.cos(phase)[:, None] * u + np.sin(phase)[:, None] * v)  # fmt: skip
        energies = []
        for scale in (0.05, -0.05):

            def scaled(pp, scale=scale):
                one = [p is pp for p in pseudos].index(True)
                turned = sum(np.kron(s / 2, 1j * c) for s, c in zip(pauli, couplings[one]))  # fmt: skip
                return strengths(pp) + scale * turned

            monkeypatch.setattr(scf, "spin_orbit_strengths", scaled)
            r = scf.run(big, atoms, [0, 1] * copies, pseudos, magmoms=moments, spin_orbit=True, **common)  # fmt: skip
            assert r["converged"]
            energies.append(r["energy"] / copies)
        slope = (energies[0] - energies[1]) / 0.1
        print(f"moments about {'xyz'[a]}: slope {slope:.9f}, first order {n @ first.sum(axis=0):.9f};"
              f" mean less the spiral {np.mean(energies) - spiral['energy']:.2e} Ha")  # fmt: skip
        assert abs(slope) > 1e-6
        # what is left is of third order in the scale
        assert slope == pytest.approx(first[:, a].sum(), rel=2e-2, abs=1e-7)


def test_symmetry_of_the_first_order():
    """In 4mm the spiral along x costs energy with its moments about y alone;
    it is odd in q and in the mirror image, and none with inversion."""
    from mdapy.properties.magnetism import spiral_energies

    q = [[1 / 3, 0, 0], [-1 / 3, 0, 0]]
    result = spiral_energies(_crystal(), _dft_of(), q, spin_orbit=True)
    print(f"\ndmi, meV: {result.dmi.tolist()}")
    size = abs(result.dmi[0, 1])
    assert size > 0.1
    np.testing.assert_allclose(result.dmi[:, [0, 2]], 0.0, atol=1e-4 * size)
    np.testing.assert_allclose(result.dmi[1], -result.dmi[0], atol=1e-4 * size)
    np.testing.assert_allclose(result.dmi, result.dmi_atoms.sum(axis=1))
    assert result.energies[1] == pytest.approx(result.energies[0], abs=1e-4)
    mirrored = spiral_energies(_crystal((0.5, 0.5, 0.45)), _dft_of(), q[0], spin_orbit=True)  # fmt: skip
    np.testing.assert_allclose(mirrored.dmi[0], -result.dmi[0], atol=1e-4 * size)
    centred = spiral_energies(_crystal((0.5, 0.5, 0.5)), _dft_of(), q[0], spin_orbit=True)  # fmt: skip
    np.testing.assert_allclose(centred.dmi, 0.0, atol=1e-4 * size)


def test_no_first_order_without_moments():
    """Without moments the spins up on k - q / 2 and down on k + q / 2 give
    opposite sums where both are the one mesh, q / 2 a k-point; elsewhere
    they do not, an artefact of the mesh, and spiral_energies refuses."""
    from mdapy.calculators._dft import scf, spin_orbit
    from mdapy.calculators._dft.upf import read_upf, scalar_part
    from mdapy.properties.magnetism import spiral_energies

    files = [read_upf(f) for f in _files().values()]
    x = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.55]])
    found = []
    for q in (1 / 3, 1 / 6):
        r = scf.run(
            CELL / BOHR, x, [0, 1], [scalar_part(pp) for pp in files], cutoff=CUTOFF, functional="lda_pw",
            kgrid=(6, 2, 2), magmoms=np.zeros((2, 3)), spin_spiral=(q, 0, 0), stress=False,
            energy_tolerance=1e-9, density_tolerance=1e-9, spin_couplings=[spin_orbit.couplings(pp) for pp in files],
            **SMEARING,
        )  # fmt: skip
        first = np.einsum("k,kb,kbai->i", r["weights"], r["occupations"], r["band_couplings"])  # fmt: skip
        found.append(float(np.abs(first).max()))
    print(f"\nwithout moments, hartree: on the mesh {found[0]:.2e}, off it {found[1]:.2e}")  # fmt: skip
    assert found[0] < 1e-8 and found[1] > 100 * found[0]
    with pytest.raises(InvalidParameter, match="q / 2 of every spiral is a k-point"):
        spiral_energies(_crystal(), _dft_of(), [1 / 6, 0, 0], spin_orbit=True)


def test_the_pass_at_a_fixed_density():
    """On the k-points of the field, given one by one, the pass gives the first
    order of the field; on more k-points that of a pass in one piece."""
    from mdapy.calculators._dft import calculator

    crystal, dft = _crystal(), _dft_of()
    q = np.array([[1 / 3, 0, 0]])
    row = dft._spirals(crystal, q, spin_orbit=True, counts=(6, 4, 2))[0]
    of_field, dense = row["of_field"], row["first_order"]
    print(f"\nfirst order, eV: (6, 2, 2) {of_field.sum(axis=0)}, (6, 4, 2) {dense.sum(axis=0)}")  # fmt: skip
    assert np.abs(dense - of_field).max() > 1e-6
    # the spiral again, for the state that a pass takes
    size = np.abs(of_field).max()
    memory = calculator._FIRST_ORDER_MEMORY
    try:
        calculator._FIRST_ORDER_MEMORY = 1.0  # one k-point at a time
        row = dft._spirals(crystal, q, spin_orbit=True, counts=(6, 4, 2))[0]
    finally:
        calculator._FIRST_ORDER_MEMORY = memory
    np.testing.assert_allclose(row["first_order"], dense, atol=2e-5 * size)
    dft._first_order, dft.spin_spiral = True, tuple(q[0])
    same = dft._DFT__first_order_pass((6, 2, 2))
    np.testing.assert_allclose(same, of_field, atol=1e-4 * size)


def test_spiralization_of_the_dft(tmp_path):
    from mdapy.properties.magnetism import spiral_energies, spiralization

    log = tmp_path / "spirals.log"
    dft = _dft_of(kpoints=(12, 2, 2), tolerance=1e-7)
    result = spiralization(_crystal(), dft, mesh=(12, 4, 2), log=log)
    print(f"\n{result.tensor} +- {result.error} meV Å\n{result.spirals}")
    # 4mm: D_xy = -D_yx alone
    tensor = result.tensor
    assert tensor[1, 0] == pytest.approx(-tensor[0, 1]) and abs(tensor[1, 0]) > 1.0
    assert np.abs(np.delete(tensor.ravel(), [1, 3])).max() < 1e-9
    assert result.mesh.tolist() == [12, 4, 2] and result.field_mesh.tolist() == [12, 2, 2]  # fmt: skip
    assert len([x for x in log.read_text().splitlines() if not x.startswith("#")]) == 4
    # the calculator as it was
    assert dft._first_order is False and dft.spin_spiral is None
    assert dft.magmoms == {"Fe": 3.0}
    iron = System(np.zeros((1, 3)), Box(np.eye(3) * 2.4), elements=["Fe"])
    scalar = _dft_of(pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")})
    with pytest.raises(InvalidParameter, match="fully relativistic"):
        spiral_energies(iron, scalar, [1 / 3, 0, 0], spin_orbit=True)
