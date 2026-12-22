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
CELL = np.diag([3.1, 3.1, 4.2])  # Å, wide, so that iron keeps its moment
CUTOFF = 20.0  # hartree
# spinors, up to an empty one: a band cut out of a partly filled pair of spins
# leaves a first order of its own (8e-8 hartree with 42 bands, without moments)
BANDS = 56
MOMENT = 2.5  # Bohr magnetons per iron, less than every field here has
SMEARING = dict(smearing="fermi-dirac", sigma=0.02)


def _files():
    return {"Fe": espresso.pseudo("Fe_fr.upf"), "Pt": espresso.pseudo("Pt_fr.upf")}


def _crystal(second=(0.5, 0.5, 0.55)):
    x = np.array([[0.0, 0.0, 0.0], second])
    return System(x @ CELL, Box(CELL), elements=["Fe", "Pt"])


def _dft_of(**changes):
    from mdapy.calculators import DFT

    options = dict(kpoints=(6, 2, 2), bands=BANDS, smearing="fermi-dirac", sigma=0.02 * HARTREE, tolerance=1e-9,
                   magmoms={"Fe": 3.0}, functional="lda_pw", max_iterations=200, pseudopotentials=_files())  # fmt: skip
    options.update(changes)
    return DFT(CUTOFF * HARTREE, **options)


COPIES = 3
SITES = np.array([[0.0, 0.0, 0.0], [0.46, 0.53, 0.55]])  # no symmetry
SIZES = np.array([3.0, 0.0])
FIELD = dict(functional="lda_pw", cutoff=CUTOFF, beta=0.3, energy_tolerance=1e-12, density_tolerance=1e-12,
             max_iterations=300, symmetry=False, stress=False, **SMEARING)  # fmt: skip


def _split():
    from mdapy.calculators._dft import spin_orbit
    from mdapy.calculators._dft.upf import read_upf, scalar_part

    files = [read_upf(f) for f in _files().values()]
    return [scalar_part(pp) for pp in files], [spin_orbit.couplings(pp) for pp in files]


def spiral_of_the_supercell():
    """The spiral of q = b1 / 3 and its first order (N, 3), hartree."""
    from mdapy.calculators._dft import scf

    pseudos, couplings = _split()
    q = np.array([1.0 / COPIES, 0.0, 0.0])
    # K + (j + 1/2) q of the k-points K of the supercell
    k = np.array([[(j + 0.5) / COPIES, b / 2, c / 2] for j in range(COPIES) for b in range(2) for c in range(2)])  # fmt: skip
    angle = 2 * np.pi * (SITES @ q)
    m = SIZES[:, None] * np.column_stack([np.cos(angle), np.sin(angle), 0 * angle])
    r = scf.run(CELL / BOHR, SITES, [0, 1], pseudos, kpoints=k, magmoms=m, spin_spiral=q,
                spin_couplings=couplings, bands=BANDS, **FIELD)  # fmt: skip
    assert r["converged"] and r["absolute_magnetization"] > MOMENT
    assert r["band_couplings"].shape == (len(k), BANDS, 2, 3)
    first = np.einsum("k,kb,kbai->ai", r["weights"], r["occupations"], r["band_couplings"])  # fmt: skip
    return r, first


def supercell(spiral, axis: int, scale: float):
    """The self-consistent field of the cell three times as long, its moments
    turned by hand about x, y or z of the crystal, with scale times the whole
    spin-orbit coupling L.S, on the grid of the spiral."""
    from mdapy.calculators._dft import scf, spin_orbit

    pseudos, couplings = _split()
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])

    def scaled(pp):
        one = [p is pp for p in pseudos].index(True)
        turned = sum(np.kron(s / 2, 1j * x) for s, x in zip(pauli, couplings[one]))
        return spin_orbit.strengths(pp) + scale * turned

    # u, v and the axis right-handed
    u, v = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
    atoms = np.concatenate([(SITES + [c, 0, 0]) / [COPIES, 1, 1] for c in range(COPIES)])  # fmt: skip
    phase = 2 * np.pi * atoms[:, 0]
    moments = np.tile(SIZES, COPIES)[:, None] * (np.cos(phase)[:, None] * u + np.sin(phase)[:, None] * v)  # fmt: skip
    cell = CELL / BOHR
    wave = 2 * math.pi / cell[0, 0] / COPIES
    grid = tuple(int(n) * c for n, c in zip(spiral["grid"], (COPIES, 1, 1)))
    given = scf.spin_orbit_strengths
    try:
        scf.spin_orbit_strengths = scaled
        r = scf.run(
            np.diag([COPIES, 1, 1]) @ cell, atoms, [0, 1] * COPIES, pseudos, magmoms=moments, spin_orbit=True,
            grid=grid, smooth_grid=grid, density_cutoff=0.5 * (math.sqrt(8 * CUTOFF) + wave) ** 2,
            kpoints=np.array([[0.0, b / 2, c / 2] for b in range(2) for c in range(2)]), bands=COPIES * BANDS, **FIELD,
        )  # fmt: skip
    finally:
        scf.spin_orbit_strengths = given
    return r


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_first_order_is_the_slope_of_the_supercell(axis):
    """A spiral in a crystal without any symmetry: the free energy of its
    supercell, with a small part of the spin-orbit coupling of either sign, all
    of L.S and its own self-consistent field, has the slope of the first order
    on the bands of the spiral, in value and sign."""
    spiral, first = spiral_of_the_supercell()
    runs = [supercell(spiral, axis, scale) for scale in (0.05, -0.05)]
    for r in runs:
        assert r["converged"]
        assert r["absolute_magnetization"] / COPIES > MOMENT
    energies = np.array([r["energy"] for r in runs]) / COPIES
    slope = (energies[0] - energies[1]) / 0.1
    expected = first[:, axis].sum()
    print(f"\nmoments about {'xyz'[axis]}: supercell {slope:.6e}, first order {expected:.6e} Ha;"
          f" mean less the spiral {energies.mean() - spiral['energy']:.2e} Ha")  # fmt: skip
    # the supercell is the spiral but for the second order
    assert abs(energies.mean() - spiral["energy"]) < 1e-5
    assert abs(expected) > 1e-6
    assert slope == pytest.approx(expected, rel=1e-2)


def test_symmetry_of_the_first_order():
    """In 4mm the spiral along x costs energy with its moments about y alone;
    it is odd in q and in the mirror image, and none with inversion."""
    from mdapy.properties.magnetism import spiral_energies

    def of(crystal, waves):
        found = spiral_energies(crystal, _dft_of(), waves, spin_orbit=True)
        assert found.ferromagnet[0] > 2.0 and (found.moments[:, 0] > 2.0).all()
        return found

    q = [[1 / 3, 0, 0], [-1 / 3, 0, 0]]
    result = of(_crystal(), q)
    print(f"\ndmi, meV: {result.dmi.tolist()}")
    size = abs(result.dmi[0, 1])
    assert size > 0.1
    np.testing.assert_allclose(result.dmi[:, [0, 2]], 0.0, atol=1e-4 * size)
    np.testing.assert_allclose(result.dmi[1], -result.dmi[0], atol=1e-4 * size)
    np.testing.assert_allclose(result.dmi, result.dmi_atoms.sum(axis=1))
    assert result.energies[1] == pytest.approx(result.energies[0], abs=1e-4)
    mirrored = of(_crystal((0.5, 0.5, 0.45)), q[0])
    np.testing.assert_allclose(mirrored.dmi[0], -result.dmi[0], atol=1e-4 * size)
    centred = of(_crystal((0.5, 0.5, 0.5)), q[0])
    np.testing.assert_allclose(centred.dmi, 0.0, atol=1e-4 * size)


def test_no_first_order_without_moments():
    """Without moments the spins up on k - q / 2 and down on k + q / 2 give
    opposite sums where q is on the mesh, both then one set that k -> -k
    keeps; elsewhere they do not, an artefact of the mesh. spiral_energies
    asks for more, q / 2 on the mesh, that of the ferromagnet."""
    from mdapy.calculators._dft import scf, spin_orbit
    from mdapy.calculators._dft.upf import read_upf, scalar_part
    from mdapy.properties.magnetism import spiral_energies

    files = [read_upf(f) for f in _files().values()]
    x = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.55]])
    found = []
    for q in (1 / 3, 1 / 6, 0.1):
        r = scf.run(
            CELL / BOHR, x, [0, 1], [scalar_part(pp) for pp in files], cutoff=CUTOFF, functional="lda_pw", bands=BANDS,
            kgrid=(6, 2, 2), magmoms=np.zeros((2, 3)), spin_spiral=(q, 0, 0), stress=False,
            energy_tolerance=1e-9, density_tolerance=1e-9, spin_couplings=[spin_orbit.couplings(pp) for pp in files],
            **SMEARING,
        )  # fmt: skip
        first = np.einsum("k,kb,kbai->i", r["weights"], r["occupations"], r["band_couplings"])  # fmt: skip
        found.append(float(np.abs(first).max()))
    print(f"\nwithout moments, hartree: on the mesh {found[0]:.2e}, {found[1]:.2e}, off it {found[2]:.2e}")  # fmt: skip
    assert max(found[:2]) < 1e-9 and found[2] > 1e-6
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
    assert (result.spirals["moment"].to_numpy() > 2.0).all()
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
