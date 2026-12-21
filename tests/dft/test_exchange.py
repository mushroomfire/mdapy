# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Exchange interactions from the spirals of the DFT, bcc iron in its cell of
one atom: spirals that an operation of the crystal relates, and q and -q,
have one energy; a spiral of small q costs little against the ferromagnet on
its plane waves; the spirals of exchange are those of spiral_energies; the
exchange interactions give back the energies of the mesh; the calculator
keeps its settings; and what exchange refuses."""

import warnings

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.errors import InvalidParameter

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

HARTREE = 27.211386245988
A = 2.84


def _iron() -> System:
    cell = A / 2 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1.0]])
    return System(np.zeros((1, 3)), Box(cell), elements=["Fe"])


def _dft_of(**changes):
    from mdapy.calculators import DFT

    options = dict(kpoints=(4, 4, 4), smearing="gaussian", sigma=0.3, tolerance=1e-9,
                   magmoms={"Fe": 2.2}, max_iterations=200,
                   pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")})  # fmt: skip
    options.update(changes)
    return DFT(18.0 * HARTREE, **options)


def test_spirals_related_by_symmetry_have_one_energy():
    from mdapy.properties.magnetism import spiral_energies

    dft = _dft_of()
    q = np.array([0.25, 0.0, 0.0])
    # (1/4, 0, 0) and (0, 1/4, 0) are related by a rotation of bcc that keeps
    # the mesh of k-points; -q by time reversal; so are their references, the
    # ferromagnet on the k-points of the spiral, as q / 2 = 1/8 is not a k-point
    result = spiral_energies(_iron(), dft, [q, [0.0, 0.25, 0.0], -q, [0.5, 0.0, 0.0]])
    # 4 x 4 x 4 is far from converged: the ferromagnet on the k-points of q
    # lies 0.5 eV above that on the mesh, and the spiral just above it
    assert result.energies[0] > 0.0 and result.references[0] > 100.0  # meV
    np.testing.assert_allclose(result.energies[1:3], result.energies[0], atol=1e-6)
    np.testing.assert_allclose(result.references[1:3], result.references[0], atol=1e-6)
    # the moments to the convergence of the densities, linear in their error
    np.testing.assert_allclose(result.moments[:3, 0], result.moments[0, 0], atol=1e-4)
    assert result.magnetic.tolist() == [True]
    assert result.magnetization == pytest.approx(result.ferromagnet[0], rel=0.2)
    np.testing.assert_allclose(
        result.cartesian,
        result.waves @ (2 * np.pi * np.linalg.inv(_iron().box.matrix).T),
    )
    # q / 2 = 1/4 a point of the mesh: against the ferromagnet itself
    assert result.references[3] == 0.0 and result.energies[3] > result.energies[0]
    # the calculator keeps its settings
    assert dft.spin_spiral is None and dft.magmoms == {"Fe": 2.2}
    assert dft.ecutrho is None and dft.symmetry is None


def test_a_spiral_of_small_q_against_the_ferromagnet_on_its_plane_waves(tmp_path):
    """The plane waves |k + G| below the cutoff change with k: on the 4 x 4 x 4
    mesh moved by (0.0025, 0, 0) 28 of them fewer, by (0.005, 0, 0) 40, some
    hundreds of meV of the ferromagnet at 18 hartree. Against the ferromagnet
    on its k-points, the same spiral with the moments along z, a spiral of
    small q costs about a meV, what is left of the plane waves it loses."""
    from mdapy.properties.magnetism import spiral_energies

    log = tmp_path / "spirals.log"
    result = spiral_energies(_iron(), _dft_of(), [[0.005, 0, 0], [0.01, 0, 0]], log=log)
    assert (result.references > 100.0).all()  # meV
    assert (np.abs(result.energies) < 2.0).all()
    lines = [
        line.split()
        for line in log.read_text().splitlines()
        if not line.startswith("#")
    ]
    kinds = ["ferromagnet", "reference", "spiral", "reference", "spiral"]
    assert [line[4] for line in lines] == kinds
    assert float(lines[1][5]) == pytest.approx(result.references[0], abs=1e-4)
    assert float(lines[2][5]) == pytest.approx(result.energies[0], abs=1e-4)


def test_exchange_from_a_mesh_of_two(tmp_path):
    from mdapy.properties.magnetism import exchange, spiral_energies

    dft = _dft_of()
    log = tmp_path / "spirals.log"
    # at H the neighbours are antiparallel and the moment falls by about 40 %;
    # pytest.warns gives back the warnings it does not match, past the filters
    # of pyproject.toml, so spglib's about its error handling is dropped here
    with pytest.warns(UserWarning, match="moment of the magnetic atom changes"):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "Set OLD_ERROR_HANDLING", DeprecationWarning
            )
            result = exchange(_iron(), dft, mesh=2, log=log)
    spirals = result.spirals
    # 2 x 2 x 2 of bcc: Γ, then N (6) and H (1); and 6 spirals along [100]
    # and [110] each for the stiffness
    on_mesh = spirals.filter(spirals["weight"] > 0)
    assert len(on_mesh) == 2 and len(spirals) == 2 + 12
    assert sorted(on_mesh["weight"].to_list()) == [1 / 8, 6 / 8]
    assert spirals["iterations"].dtype.is_integer()
    # the spirals are those of spiral_energies, from cold
    waves = on_mesh.select("q1", "q2", "q3").to_numpy()
    again = spiral_energies(_iron(), dft, waves)
    np.testing.assert_allclose(again.energies, on_mesh["energy"].to_numpy(), atol=1e-6)
    # the exchange interactions give back the energies of the mesh exactly
    np.testing.assert_allclose(
        result.energy(waves), on_mesh["energy"].to_numpy(), atol=1e-9
    )
    np.testing.assert_allclose(
        result.magnons(waves), 4 * result.energy(waves) / result.moment
    )
    mean = float((on_mesh["energy"] * on_mesh["weight"]).sum())
    assert result.couplings.sum() == pytest.approx(mean, rel=1e-12)
    assert result.curie_mean_field == pytest.approx(
        2 / 3 * mean * 1e-3 / 8.617333262e-5, rel=1e-6
    )
    assert (
        result.curie_rpa is not None and 0 < result.curie_rpa < result.curie_mean_field
    )
    # cubic: one stiffness along every direction
    d = result.stiffness
    np.testing.assert_allclose(d, d[0, 0] * np.eye(3), atol=1e-9 * abs(d[0, 0]))
    assert d[0, 0] > 0 and result.stiffness_error >= 0
    assert result.mesh.tolist() == [2, 2, 2] and 0.1 < result.moment_change < 1
    assert result.shells["count"][0] == 8
    lines = [line for line in log.read_text().splitlines() if not line.startswith("#")]
    # the ferromagnet first; the spirals of the stiffness each with its reference
    assert len(lines) == 1 + 2 + 2 * 12
    assert dft.spin_spiral is None and dft.restart is False


def test_what_exchange_refuses():
    from mdapy.properties.magnetism import exchange, spiral_energies

    iron = _iron()
    with pytest.raises(InvalidParameter, match="even multiple"):
        exchange(iron, _dft_of(kpoints=(6, 6, 6)), mesh=2)
    with pytest.raises(InvalidParameter, match="mesh is"):
        exchange(iron, _dft_of(), mesh=1)
    with pytest.raises(InvalidParameter, match="mesh is"):
        exchange(iron, _dft_of(), mesh=2.0)
    cubic = System(np.array([[0.0, 0, 0], [A / 2, A / 2, A / 2]]), Box(np.eye(3) * A),
                   elements=["Fe", "Fe"])  # fmt: skip
    with pytest.raises(InvalidParameter, match="one magnetic atom"):
        exchange(cubic, _dft_of(kpoints=(4, 4, 4)), mesh=2)
    with pytest.raises(InvalidParameter, match="give magmoms"):
        spiral_energies(iron, _dft_of(magmoms=None), [0.1, 0, 0])
    with pytest.raises(InvalidParameter, match="spin_orbit"):
        spiral_energies(iron, _dft_of(spin_orbit=True, pseudopotentials={
            "Fe": espresso.pseudo("Fe_std.upf")}), [0.1, 0, 0])  # fmt: skip
    soft = _dft_of(
        pseudopotentials={
            "Fe": espresso.pseudo("pslibrary/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")
        }
    )
    with pytest.raises(InvalidParameter, match="norm-conserving"):
        spiral_energies(iron, soft, [0.1, 0, 0])
