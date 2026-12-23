# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Exchange interactions from the spirals of the DFT, bcc iron in its cell of
one atom: spirals that an operation of the crystal relates, and q and -q,
have one energy; the energy of a spiral of small q, both spins on the plane
waves of k, grows as q squared from the ferromagnet; the spirals of exchange
are those of spiral_energies; the exchange interactions give back the
energies of the mesh; the calculator keeps its settings; and what exchange
refuses."""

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
    # the mesh of k-points; -q by time reversal. q / 2 = 1/8 is not a k-point:
    # both spins on the plane waves of k
    result = spiral_energies(_iron(), dft, [q, [0.0, 0.25, 0.0], -q, [0.5, 0.0, 0.0]])
    assert result.energies[0] > 0.0  # meV
    np.testing.assert_allclose(result.energies[1:3], result.energies[0], atol=1e-6)
    # the moments to the convergence of the densities, linear in their error
    np.testing.assert_allclose(result.moments[:3, 0], result.moments[0, 0], atol=1e-4)
    assert result.magnetic.tolist() == [True]
    assert result.magnetization == pytest.approx(result.ferromagnet[0], rel=0.2)
    np.testing.assert_allclose(
        result.cartesian,
        result.waves @ (2 * np.pi * np.linalg.inv(_iron().box.matrix).T),
    )
    # q / 2 = 1/4 a point of the mesh: each spin on its own plane waves. At 18
    # hartree, far from converged, the spiral on the plane waves of k costs
    # several times too much
    assert 0.0 < result.energies[3] < result.energies[0]
    # the calculator keeps its settings
    assert dft.spin_spiral is None and dft.magmoms == {"Fe": 2.2}
    assert dft.ecutrho is None and dft.symmetry is None
    assert dft._spiral_centred is False


def test_a_spiral_of_small_q_grows_as_q_squared(tmp_path):
    """Both spins on the plane waves of k, a spiral has the plane waves and
    the k-points of the ferromagnet whatever its q, and its energy is smooth
    down to q = 0: about a meV at a hundredth of a reciprocal lattice vector
    (several times too much at 18 hartree), four times that of half the q. With each spin within the cutoff
    at k - q / 2 and k + q / 2 the plane waves change with q, tens of them
    on this mesh, and the energy jumps by some hundreds of meV at 18
    hartree."""
    from mdapy.properties.magnetism import spiral_energies

    log = tmp_path / "spirals.log"
    dft = _dft_of()
    waves = np.array([[0.005, 0, 0], [0.01, 0, 0]])
    result = spiral_energies(_iron(), dft, waves, log=log)
    assert (result.energies > 0.0).all() and (result.energies < 3.0).all()  # meV
    assert result.energies[1] / result.energies[0] == pytest.approx(4.0, rel=0.02)
    np.testing.assert_allclose(result.moments[:, 0], result.ferromagnet[0], rtol=1e-3)
    lines = [
        line.split()
        for line in log.read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [int(line[0]) for line in lines] == [0, 1, 2]
    assert float(lines[2][4]) == pytest.approx(result.energies[1], abs=1e-4)
    # each spin within the cutoff at its own wave vectors: other plane waves
    rows = dft._spirals(_iron(), np.vstack([np.zeros(3), waves[1]]))
    jump = 1e3 * (rows[1]["energy"] - rows[0]["energy"])
    assert abs(jump - result.energies[1]) > 10.0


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
    # the ferromagnet first, then one run per spiral
    assert len(lines) == 1 + 2 + 12
    assert dft.spin_spiral is None and dft.restart is False


def test_exchange_on_half_of_the_kpoints(monkeypatch):
    """The spirals, k and -k as one, give the exchange interactions of the
    whole mesh."""
    from mdapy.calculators._dft import scf
    from mdapy.properties.magnetism import exchange

    results, points = [], []
    run = scf.run

    def counted(*args, **options):
        out = run(*args, **options)
        points.append(len(out["kpoints"]))
        return out

    monkeypatch.setattr(scf, "run", counted)
    for half in (True, False):
        if not half:
            monkeypatch.setattr(scf, "_in_plane", lambda *_: False)
        dft = _dft_of()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the moment at H falls
            results.append(exchange(_iron(), dft, mesh=2, stiffness=False))
    # the ferromagnet and two spirals of each
    assert points == [64, 36, 36, 64, 64, 64]
    one, two = results
    de = np.abs(one.spirals["energy"].to_numpy() - two.spirals["energy"].to_numpy())
    print(f"\nexchange, half - whole mesh: {de.max():.2e} meV")
    # the tolerance of the field is 1e-6 meV per cell
    assert de.max() < 1e-5
    np.testing.assert_allclose(one.couplings, two.couplings, rtol=0, atol=1e-5)
    assert one.curie_mean_field == pytest.approx(two.curie_mean_field, abs=1e-3)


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
