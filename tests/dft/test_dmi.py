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


@pytest.fixture(scope="module")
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


def supercell(spiral, axis: int, scale: float, sense: int, **changes):
    """The self-consistent field of the cell three times as long, the moments
    turning about x, y or z of the crystal, counterclockwise or (sense -1)
    clockwise, with scale times the whole spin-orbit coupling L.S, from the
    density of the spiral turned back into the crystal."""
    from mdapy.calculators._dft import scf, spin_orbit

    pseudos, couplings = _split()
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])

    def scaled(pp):
        one = [p is pp for p in pseudos].index(True)
        turned = sum(np.kron(s / 2, 1j * x) for s, x in zip(pauli, couplings[one]))
        return spin_orbit.strengths(pp) + scale * turned

    # u, v and the axis right-handed; clockwise, v reversed: half a turn of the
    # spins about u
    u, v = (axis + 1) % 3, (axis + 2) % 3
    density = np.concatenate([np.asarray(spiral["density"])] * COPIES, axis=1)
    points = density.shape[1:]
    angle = 2 * np.pi * (np.arange(points[0]) / points[0])[:, None, None]
    start = np.zeros_like(density)
    start[0] = density[0]
    start[1 + u] = np.cos(angle) * density[1] - np.sin(angle) * density[2]
    start[1 + v] = sense * (np.sin(angle) * density[1] + np.cos(angle) * density[2])
    atoms = np.concatenate([(SITES + [c, 0, 0]) / [COPIES, 1, 1] for c in range(COPIES)])  # fmt: skip
    phase = 2 * np.pi * atoms[:, 0]
    moments = np.zeros((len(atoms), 3))
    moments[:, u] = np.tile(SIZES, COPIES) * np.cos(phase)
    moments[:, v] = np.tile(SIZES, COPIES) * np.sin(phase) * sense
    cell = CELL / BOHR
    wave = 2 * math.pi / cell[0, 0] / COPIES
    options = dict(FIELD, first_tolerance=1e-8, davidson_iterations=300) | changes
    given = scf.spin_orbit_strengths
    try:
        scf.spin_orbit_strengths = scaled
        r = scf.run(
            np.diag([COPIES, 1, 1]) @ cell, atoms, [0, 1] * COPIES, pseudos, magmoms=moments, spin_orbit=True,
            start_density=start, grid=points, smooth_grid=points,
            density_cutoff=0.5 * (math.sqrt(8 * CUTOFF) + wave) ** 2,
            kpoints=np.array([[0.0, b / 2, c / 2] for b in range(2) for c in range(2)]), bands=COPIES * BANDS, **options,
        )  # fmt: skip
    finally:
        scf.spin_orbit_strengths = given
    assert r["absolute_magnetization"] / COPIES > MOMENT
    return r


def chiral(spiral, axis: int, scale: float, **changes):
    """The first order of the supercell, (S,) hartree per cell at each step
    that its four fields have: a quarter of its energies, odd in the sense of
    the moments and in the coupling. The Dzyaloshinskii-Moriya energy is by
    definition the part odd in the sense. The part odd in the coupling alone
    has one more term, of third order: the spins leave of the product of three
    L.S the scalar i L.(L x L), as in the unequal splitting of the two j of a
    shell, without the moments, their axis or their sense."""
    runs = [
        (sense * sign, supercell(spiral, axis, sign * scale, sense, **changes))
        for sense in (1, -1)
        for sign in (1, -1)
    ]
    steps = min(len(r["energies"]) for _, r in runs)
    total = sum(sign * np.asarray(r["energies"][:steps]) for sign, r in runs)
    return total / (4 * scale * COPIES), [r for _, r in runs]


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_first_order_is_that_of_the_supercell(axis, spiral_of_the_supercell):
    """A spiral in a crystal without any symmetry: the part of the free energy
    of its supercell that is odd in the sense of the moments and in a small
    spin-orbit coupling, all of L.S, is the first order on the bands of the
    spiral, in value and sign; at the density of the spiral and in the
    self-consistent fields of the supercell."""
    spiral, first = spiral_of_the_supercell
    # the coupling turns the moments slowly off the spiral, which is then no
    # stationary state: the residual falls to 1e-10 hartree and stays there
    found, runs = chiral(spiral, axis, 0.05, energy_tolerance=1e-9, density_tolerance=1e-9)  # fmt: skip
    expected = first[:, axis].sum()
    print(f"\nmoments about {'xyz'[axis]}: first order {expected:.6e} Ha, supercell at the density of the"
          f" spiral {found[0]:.6e}, self-consistent {found[-1]:.6e}, steps {[len(r['energies']) for r in runs]}")  # fmt: skip
    assert all(r["converged"] for r in runs)
    assert abs(expected) > 3e-7
    assert found[0] == pytest.approx(expected, rel=5e-3)
    assert found[-1] == pytest.approx(expected, rel=5e-3)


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


def test_too_few_bands_warn():
    """42 bands leave 3e-3 of a full one in the highest, which the sum of the
    first order cuts off."""
    from mdapy.properties.magnetism import spiral_energies

    with (
        pytest.warns(UserWarning, match="left in the highest band of a spiral"),
        pytest.warns(UserWarning, match="the 42 bands are too few"),
    ):
        spiral_energies(_crystal(), _dft_of(bands=42), [1 / 3, 0, 0], spin_orbit=True)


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


def test_a_spiral_with_the_bands_on_the_host():
    """The energy, the moments and the first order, of the field and of a pass
    on more k-points, are those with the bands on the GPU."""
    q = np.array([[1 / 3, 0, 0]])
    device, host = (
        _dft_of(bands_on_host=on)._spirals(
            _crystal(), q, spin_orbit=True, counts=(6, 4, 2)
        )[0]
        for on in (False, True)
    )
    assert np.linalg.norm(host["moments"][0]) > 2.0
    assert host["iterations"] == device["iterations"]
    assert host["energy"] == device["energy"]
    for name in ("magnetization", "moments", "of_field", "first_order"):
        np.testing.assert_array_equal(host[name], device[name], err_msg=name)


def test_spiralization_of_the_dft(tmp_path):
    from mdapy.properties.magnetism import spiral_energies, spiralization

    log = tmp_path / "spirals.log"
    dft = _dft_of(kpoints=(12, 2, 2), tolerance=1e-7)
    result = spiralization(_crystal(), dft, mesh=(12, 4, 2), log=log)
    assert (result.spirals["moment"].to_numpy() > 2.0).all()
    print(f"\n{result.tensor} +- {result.error} meV Å\n{result.spirals}")
    # 4mm: D_xy = -D_yx alone
    tensor = result.tensor
    assert tensor[1, 0] == pytest.approx(-tensor[0, 1])
    assert abs(tensor[1, 0]) > 2 * result.error
    # sign and value from the first order of the spirals, odd in q
    q, first = result.spirals["qx"].to_numpy(), result.spirals["dmi_y"].to_numpy()
    assert np.sign(tensor[1, 0]) == np.sign(first[0])
    slope = np.linalg.solve(np.column_stack([q, q**3, q**5]), first)[0]
    assert tensor[1, 0] == pytest.approx(slope, rel=1e-6)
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
