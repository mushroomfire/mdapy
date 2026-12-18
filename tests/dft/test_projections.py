# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The projections of the bands on the pseudo-orbitals of the atoms. Without a
GPU, on public pseudopotentials: the Löwdin functions themselves taken as
bands project on one function each, wholly (norm-conserving, and ultrasoft with
its overlap), and so do those of spinors, on the orbitals with each spin (also
ultrasoft) and on the states |l j m_j> of orbitals of a fully relativistic species (made
from the public one by giving its orbitals j); a spinor along a direction has
its spin along it; a state outside their span projects on none; the labels
and the channels; the stars without time reversal. With a GPU, against projwfc.x 7.6 run live after pw.x on the same
input: the Löwdin charges of silicon and of PAW iron with spin (its
charges and polarizations by l) and the spilling, to the digits it prints; the
projected density of states of silicon with Gaussians against its files; the
symmetry of the field unfolding the projections of wurtzite SiC as every
k-point of the mesh gives them."""

import dataclasses
import math

import numpy as np
import pytest

from mdapy.calculators._dft import projections
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu, public

BOHR = 0.529177210903
HARTREE = 27.211386245988
RY = HARTREE / 2
CELL = np.array([[0.0, 3.8, 3.8], [3.8, 0.0, 3.8], [3.8, 3.8, 0.0]])  # bohr
FRACTIONS = np.array([[0.0, 0.0, 0.0], [0.26, 0.24, 0.25]])
KPOINT = np.array([0.13, 0.27, -0.41])


def plane_waves(cutoff=12.0):
    """The Miller indices of the plane waves of the k-point below a cutoff
    (hartree)."""
    reciprocal = 2 * math.pi * np.linalg.inv(CELL).T
    r = 8
    m = np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * 3, indexing="ij"), -1).reshape(
        -1, 3
    )
    q = (m + KPOINT) @ reciprocal
    return m[0.5 * np.square(q).sum(1) < cutoff]


def loewdin_bands(pp, miller, gram=False):
    """The pseudo-orbitals of the two atoms made orthonormal (with the
    overlap of the species) as rows of coefficients, built as projections
    builds them; with gram, and their overlap before."""
    reciprocal = 2 * math.pi * np.linalg.inv(CELL).T
    shifted = miller + KPOINT
    q = shifted @ reciprocal
    volume = abs(np.linalg.det(CELL))
    qmax = float(np.linalg.norm(q, axis=1).max()) + 1.0
    from mdapy.calculators._dft import radial

    phi, beta = [], []
    for f in FRACTIONS:
        phase = np.exp(-2j * math.pi * (shifted @ f))
        phi.append(projections._functions(radial.orbital_table(pp, qmax, volume),
                                          [o.angular for o in pp.orbitals], q, phase))  # fmt: skip
        if pp.q is not None:
            beta.append(projections._functions(radial.projector_table(pp, qmax, volume),
                                               [p.angular for p in pp.projectors], q, phase))  # fmt: skip
    phi = np.vstack(phi)
    overlap = np.conj(phi) @ phi.T
    if pp.q is not None:
        ells = [p.angular for p in pp.projectors]
        size = sum(2 * l + 1 for l in ells)  # noqa: E741
        starts = np.concatenate([[0], np.cumsum([2 * l + 1 for l in ells])])  # noqa: E741
        block = np.zeros((size, size))
        for i, li in enumerate(ells):
            for j, lj in enumerate(ells):
                if li == lj:
                    for m in range(2 * li + 1):
                        block[starts[i] + m, starts[j] + m] = pp.q[i, j]
        for b in beta:
            overlap += (np.conj(phi) @ b.T) @ block @ (np.conj(b) @ phi.T)
    values, vectors = np.linalg.eigh(overlap)
    inverse_root = (vectors / np.sqrt(values)) @ np.conj(vectors).T
    return (inverse_root.T @ phi, overlap) if gram else inverse_root.T @ phi


@pytest.mark.parametrize("name", ["Al.pz-vbc.UPF", "Al.pbe-n-rrkjus_psl.1.0.0.UPF"])
def test_the_loewdin_functions_project_on_themselves(name):
    pp = read_upf(public.path(name))
    assert pp.orbitals and (pp.q is not None) == ("rrkjus" in name)
    miller = plane_waves()
    bands = loewdin_bands(pp, miller)
    weights, totals = projections.weights(
        bands, miller, KPOINT, CELL, FRACTIONS, [0, 0], [pp]
    )
    functions = len(projections.labels([0, 0], [pp]))
    assert weights.shape == (functions, functions)
    np.testing.assert_allclose(weights, np.eye(functions), atol=1e-10)
    np.testing.assert_allclose(totals, 1.0, atol=1e-10)
    # with the overlap of the functions, which the populations of overlap take
    _, overlap = loewdin_bands(pp, miller, gram=True)
    amplitudes, gram = projections.amplitudes(
        bands, miller, KPOINT, CELL, FRACTIONS, [0, 0], [pp], overlap=True
    )
    np.testing.assert_allclose(gram, overlap, atol=1e-12)
    np.testing.assert_allclose(
        amplitudes,
        projections.amplitudes(bands, miller, KPOINT, CELL, FRACTIONS, [0, 0], [pp]),
        atol=1e-14,
    )


def test_a_state_outside_the_orbitals_projects_on_none():
    pp = read_upf(public.path("Al.pz-vbc.UPF"))
    miller = plane_waves()
    bands = loewdin_bands(pp, miller)
    rng = np.random.default_rng(0)
    state = rng.normal(size=len(miller)) + 1j * rng.normal(size=len(miller))
    # without what lies in the span of the orbitals (orthonormal, S = 1)
    state -= (np.conj(bands) @ state) @ bands
    state /= np.linalg.norm(state)
    _, totals = projections.weights(
        state[None], miller, KPOINT, CELL, FRACTIONS, [0, 0], [pp]
    )
    assert totals[0] == pytest.approx(0.0, abs=1e-12)


def test_labels_and_channels():
    from mdapy.properties._electronic import _channels

    pp = read_upf(public.path("Al.pz-vbc.UPF"))
    labels = projections.labels([0, 0], [pp])
    ells = [o.angular for o in pp.orbitals]
    assert len(labels) == 2 * sum(2 * l + 1 for l in ells)  # noqa: E741
    assert labels[0] == (0, 0, ells[0], -ells[0])
    channels, summed = _channels([0, 0], [pp])
    assert [c[0] for c in channels] == [0] * len(ells) + [1] * len(ells)
    assert [c[2] for c in channels] == ells * 2
    assert channels[0][1] == pp.orbitals[0].label
    # each function goes into one channel, 2l + 1 of them into each
    np.testing.assert_array_equal(summed.sum(axis=1), 1.0)
    np.testing.assert_array_equal(summed.sum(axis=0), [2 * l + 1 for l in ells] * 2)  # noqa: E741


@pytest.mark.parametrize("spin", [None, "collinear", "vectors"])
def test_the_populations_of_the_atoms_as_columns(spin):
    """The channels of each atom together, zero for an atom without orbitals,
    the last one here."""
    import mdapy
    from mdapy.properties.electronic import OrbitalPopulations

    channels = ((0, "3S", 0), (0, "3D", 2), (1, "4S", 0))
    electrons = np.array([2.0, 6.5, 0.5])
    moments = {
        None: None,
        "collinear": np.array([0.1, 2.0, -0.2]),
        "vectors": np.array([[0.1, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, -0.2]]),
    }[spin]
    found = OrbitalPopulations(channels, electrons, moments, 0.01, atoms=3)
    system = mdapy.System(np.zeros((3, 3)), elements=["Fe", "Na", "H"])
    labelled = system.with_columns(found)
    assert labelled["lowdin_electrons"].tolist() == [8.5, 0.5, 0.0]
    if spin is None:
        assert "lowdin_moment" not in labelled.table.columns
        return
    expected = {
        "collinear": [2.1, -0.2, 0.0],
        "vectors": [[2.1, 1.0, 0.0], [0.0, 0.0, -0.2], [0.0, 0.0, 0.0]],
    }[spin]
    np.testing.assert_allclose(labelled["lowdin_moment"], expected, atol=1e-15)


def test_a_species_without_orbitals_and_the_stars():
    # no pseudo-orbitals: no functions
    q = np.ones((5, 3))
    assert projections._functions(np.zeros((0, 10)), [], q, np.ones(5)).shape == (0, 5)
    # each k-point of a mesh is +-R^T of the first of its star, by the
    # operation and the sign given
    from mdapy.calculators._dft import symmetry
    from mdapy.properties._phonons import _mesh

    spglib = pytest.importorskip("spglib")
    del spglib
    ops = symmetry.operations(CELL, FRACTIONS, [0, 0])
    k = _mesh([4, 4, 4])
    owner, operation, sign = symmetry.star_operations(k, ops.rotations)
    assert len(np.unique(owner)) < len(k)
    for j in range(len(k)):
        image = sign[j] * (ops.rotations[operation[j]].T @ k[owner[j]]) - k[j]
        np.testing.assert_allclose(image - np.round(image), 0.0, atol=1e-9)
    np.testing.assert_array_equal(symmetry.stars(k, ops.rotations), owner)


def relativistic(pp):
    """pp with orbitals of j: l - 1/2 and l + 1/2 of each l > 0 (the same
    radial function), 1/2 of l = 0, as a fully relativistic file has them."""
    orbitals = []
    for o in pp.orbitals:
        for j in sorted({abs(o.angular - 0.5), o.angular + 0.5}):
            orbitals.append(dataclasses.replace(o, total_angular=j))
    return dataclasses.replace(pp, orbitals=tuple(orbitals))


def spinor_functions(pp, miller):
    """The functions of projections.labels of spinors on the two atoms made
    orthonormal, (F, 2, n)."""
    from mdapy.calculators._dft import radial

    reciprocal = 2 * math.pi * np.linalg.inv(CELL).T
    shifted = miller + KPOINT
    q = shifted @ reciprocal
    volume = abs(np.linalg.det(CELL))
    qmax = float(np.linalg.norm(q, axis=1).max()) + 1.0
    phi = []
    for f in FRACTIONS:
        phase = np.exp(-2j * math.pi * (shifted @ f))
        scalar = projections._functions(radial.orbital_table(pp, qmax, volume),
                                        [o.angular for o in pp.orbitals], q, phase)  # fmt: skip
        phi.append(projections._spinor_functions(scalar, pp.orbitals))
    phi = np.concatenate(phi)
    overlap = np.einsum("fsn,gsn->fg", np.conj(phi), phi)
    values, vectors = np.linalg.eigh(overlap)
    inverse_root = (vectors / np.sqrt(values)) @ np.conj(vectors).T
    return np.einsum("gf,gsn->fsn", inverse_root, phi)


@pytest.mark.parametrize("fully", [False, True])
def test_spinors_of_the_loewdin_functions_project_on_themselves(fully):
    pp = read_upf(public.path("Al.pz-vbc.UPF"))
    if fully:
        pp = relativistic(pp)
    miller = plane_waves()
    bands = spinor_functions(pp, miller)
    labels = projections.labels([0, 0], [pp], spinors=True)
    # each orbital twice with spin, or 2j + 1 states of each j: 2 (2l + 1) of
    # each l either way
    assert len(labels) == len(bands) == 2 * 2 * sum(2 * l + 1 for l in (0, 1))  # noqa: E741
    weights, totals = projections.weights(
        bands, miller, KPOINT, CELL, FRACTIONS, [0, 0], [pp]
    )
    np.testing.assert_allclose(weights, np.eye(len(labels)), atol=1e-10)
    np.testing.assert_allclose(totals, 1.0, atol=1e-10)
    if fully:
        # a p orbital with spin up lies in the span of p 1/2 and p 3/2 alone
        scalar = read_upf(public.path("Al.pz-vbc.UPF"))
        plain = loewdin_bands(scalar, miller)
        up = np.zeros((1, 2, len(miller)), dtype=complex)
        up[0, 0] = plain[1]  # the first p function of the first atom
        w, total = projections.weights(
            up, miller, KPOINT, CELL, FRACTIONS, [0, 0], [pp]
        )
        assert total[0] == pytest.approx(1.0, abs=1e-10)
        shares = [w[0, [i for i, x in enumerate(labels) if x[:2] == (0, o)]].sum()
                  for o in range(len(pp.orbitals))]  # fmt: skip
        assert shares[0] == pytest.approx(0.0, abs=1e-10)
        assert shares[1] > 0.1 and shares[2] > 0.1
        assert shares[1] + shares[2] == pytest.approx(1.0, abs=1e-10)


def test_the_spin_of_a_spinor():
    pp = read_upf(public.path("Al.pz-vbc.UPF"))
    miller = plane_waves()
    plain = loewdin_bands(pp, miller)
    # (cos t/2, e^ip sin t/2) of a p function: its spin along (t, p), in the
    # channel of that orbital alone
    t, p = 0.7, 2.1
    band = np.zeros((1, 2, len(miller)), dtype=complex)
    band[0, 0] = np.cos(t / 2) * plain[2]
    band[0, 1] = np.exp(1j * p) * np.sin(t / 2) * plain[2]
    a = projections.amplitudes(band, miller, KPOINT, CELL, FRACTIONS, [0, 0], [pp])
    spin = projections.moments(a, [0, 0], [pp])
    assert spin.shape == (1, 4, 3)
    direction = [np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)]
    np.testing.assert_allclose(spin[0, 1], direction, atol=1e-10)
    np.testing.assert_allclose(np.delete(spin[0], 1, axis=0), 0.0, atol=1e-10)


def test_spinors_of_ultrasoft_loewdin_functions():
    """The Löwdin functions of an ultrasoft species (with S) up and down as
    spinors project on one function each, of that spin; not those of a
    fully relativistic ultrasoft file."""
    pp = read_upf(public.path("Al.pbe-n-rrkjus_psl.1.0.0.UPF"))
    miller = plane_waves()
    plain = loewdin_bands(pp, miller)
    rows = []  # of each orbital of each atom, its 2l + 1 up, then down
    first = 0
    for _ in range(2):
        for o in pp.orbitals:
            width = 2 * o.angular + 1
            for c in (0, 1):
                block = np.zeros((width, 2, len(miller)), dtype=complex)
                block[:, c] = plain[first : first + width]
                rows.append(block)
            first += width
    bands = np.concatenate(rows)
    weights, totals = projections.weights(
        bands, miller, KPOINT, CELL, FRACTIONS, [0, 0], [pp]
    )
    labels = projections.labels([0, 0], [pp], spinors=True)
    assert len(labels) == len(bands)
    np.testing.assert_allclose(weights, np.eye(len(labels)), atol=1e-10)
    np.testing.assert_allclose(totals, 1.0, atol=1e-10)
    fully = dataclasses.replace(pp, projectors=tuple(dataclasses.replace(b, total_angular=b.angular + 0.5)
                                                     for b in pp.projectors))  # fmt: skip
    with pytest.raises(ValueError, match="scalar-relativistic"):
        projections.amplitudes(
            bands[:1], miller, KPOINT, CELL, FRACTIONS, [0, 0], [fully]
        )


def test_the_channels_of_spinors():
    from mdapy.properties._electronic import _channels

    pp = relativistic(read_upf(public.path("Al.pz-vbc.UPF")))
    channels, summed = _channels([0, 0], [pp], spinors=True)
    assert [c[1] for c in channels[:3]] == ["3S1/2", "3P1/2", "3P3/2"]
    assert [c[2] for c in channels[:3]] == [0, 1, 1]
    np.testing.assert_array_equal(summed.sum(axis=0), [2, 2, 4] * 2)
    # the stars without time reversal: k and -k apart
    from mdapy.calculators._dft import symmetry

    k = np.array([[0.25, 0.0, 0.0], [-0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])
    identity = np.eye(3, dtype=np.int32)[None]
    np.testing.assert_array_equal(symmetry.stars(k, identity), [0, 0, 2])
    np.testing.assert_array_equal(
        symmetry.stars(k, identity, reversal=False), [0, 1, 2]
    )


# with a GPU, against projwfc.x


def silicon(symmetry=False):
    import mdapy
    from mdapy.calculators import DFT

    file = espresso.pseudo("Si_std.upf")
    h = 5.431 / 2
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    fractions = np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])
    system = mdapy.System(fractions @ cell, mdapy.Box(cell), elements=["Si", "Si"])
    dft = DFT(encut=12 * HARTREE, kpoints=(4, 4, 4), smearing="fixed", functional="pbe_pw",
              tolerance=1e-10, pseudopotentials={"Si": file}, symmetry=symmetry)  # fmt: skip
    return system, dft, cell, fractions, file


def test_silicon_against_projwfc():
    _dft = gpu.device()
    from mdapy.properties.electronic import OrbitalPopulations, electronic_structure

    system, dft, cell, fractions, file = silicon()
    structure = electronic_structure(system, dft)
    populations = structure.populations()
    assert isinstance(populations, OrbitalPopulations) and populations.moments is None
    kpoints, weights = _dft.monkhorst_pack([4, 4, 4], [0.0, 0.0, 0.0], True)
    qe = espresso.run(cell / BOHR, fractions, ["Si", "Si"], {"Si": file}, 12.0, kpoints,
                      weights, conv_thr=1e-14, projwfc="degauss = 0.01, DeltaE = 0.01")  # fmt: skip
    lowdin = qe["lowdin"]
    by_l = {}
    for (atom, _, l), value in zip(populations.channels, populations.populations):  # noqa: E741
        by_l[atom, "spdf"[l]] = by_l.get((atom, "spdf"[l]), 0.0) + value
    for atom in range(2):
        for label in ("s", "p"):
            assert by_l[atom, label] == pytest.approx(
                lowdin["charge"][atom][label], abs=1e-4
            )
        assert populations.of_atoms()[atom] == pytest.approx(
            lowdin["charge"][atom]["total"], abs=1e-4
        )
    assert populations.spilling == pytest.approx(lowdin["spilling"], abs=1e-4)
    assert not populations.populations.flags.writeable


def test_paw_iron_with_spin_against_projwfc():
    # the overlap S of PAW, and two spins
    _dft = gpu.device()
    import mdapy
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import electronic_structure

    file = espresso.pseudo("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF")
    h = 2.87 / 2
    cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]])
    system = mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])
    dft = DFT(encut=20 * HARTREE, kpoints=(4, 4, 4), smearing="gaussian",
              sigma=0.01 * HARTREE, functional="pbe_pw", tolerance=1e-10,
              pseudopotentials={"Fe": file}, magmoms={"Fe": 2.5}, symmetry=False)  # fmt: skip
    populations = electronic_structure(system, dft).populations()
    kpoints, weights = _dft.monkhorst_pack([4, 4, 4], [0.0, 0.0, 0.0], True)
    qe = espresso.run(cell / BOHR, [[0.0, 0.0, 0.0]], ["Fe"], {"Fe": file}, 20.0, kpoints,
                      weights, "gaussian", 0.01, conv_thr=1e-12, magmoms=[2.5], beta=0.3,
                      maxstep=300, extra=f", ecutrho = {16 * 20.0:.10f}",
                      projwfc="degauss = 0.01, DeltaE = 0.01")  # fmt: skip
    lowdin = qe["lowdin"]
    charge, polarization = {}, {}
    rows = zip(populations.channels, populations.populations, populations.moments)
    for (_, _, ell), n, m in rows:
        charge["spdf"[ell]] = charge.get("spdf"[ell], 0.0) + n
        polarization["spdf"[ell]] = polarization.get("spdf"[ell], 0.0) + m
    print(f"\nFe: ours {charge} {polarization}; QE {lowdin}")
    for label in ("s", "p", "d"):
        # QE's spin-polarized PBE takes a rounded constant (test_spin.py)
        assert charge[label] == pytest.approx(lowdin["charge"][0][label], abs=2e-4)
        assert polarization[label] == pytest.approx(
            lowdin["polarization"][0][label], abs=2e-4
        )
    assert populations.moments.sum() == pytest.approx(
        lowdin["polarization"][0]["total"], abs=2e-4
    )
    assert populations.spilling == pytest.approx(lowdin["spilling"], abs=2e-4)
    labelled = system.with_columns(populations)
    assert labelled["lowdin_electrons"][0] == pytest.approx(
        lowdin["charge"][0]["total"], abs=2e-4
    )
    assert labelled["lowdin_moment"][0] == pytest.approx(
        lowdin["polarization"][0]["total"], abs=2e-4
    )


def test_the_projected_dos_of_silicon_against_projwfc():
    _dft = gpu.device()
    from mdapy.properties._phonons import _mesh
    from mdapy.properties.electronic import ProjectedDOS, electronic_structure

    system, dft, cell, fractions, file = silicon()
    structure = electronic_structure(system, dft)
    # every k-point of a mesh through Γ, as the field had them without symmetry
    full = _mesh([4, 4, 4])
    degauss = 0.02  # Ry: QE's Gaussians exp(-x^2) / sqrt(pi) of width degauss
    qe = espresso.run(cell / BOHR, fractions, ["Si", "Si"], {"Si": file}, 12.0, full,
                      np.full(len(full), 1 / len(full)), conv_thr=1e-14,
                      projwfc=f"degauss = {degauss}, DeltaE = 0.01, Emin = -8.0, Emax = 10.0")  # fmt: skip
    # QE's species of silicon is Si1, the files named after it
    (name,) = [n for n in qe["pdos"] if "atm#1(" in n and n.endswith("_wfc#2(p)")]
    table = np.loadtxt(qe["pdos"][name].splitlines(), comments="#")
    energies = table[:, 0] - structure.fermi
    dos = structure.projected_dos(
        4, energies=energies, sigma=degauss * RY / math.sqrt(2), bands=4
    )
    assert isinstance(dos, ProjectedDOS) and dos.projected.shape == (
        1,
        4,
        len(energies),
    )
    channel = dos.channels.index((0, "3P", 1))
    worst = np.abs(dos.projected[0, channel] - table[:, 1]).max()
    print(
        f"\nSi p of atom 1: max |pdos - projwfc| = {worst:.1e} of {table[:, 1].max():.3f}"
    )
    # projwfc.x writes three digits, half a unit of the last at most
    np.testing.assert_allclose(
        dos.projected[0, channel], table[:, 1], rtol=6e-3, atol=2e-3 * table[:, 1].max()
    )


def test_the_symmetry_unfolds_the_projections():
    gpu.device()
    from mdapy.build import build_crystal
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import electronic_structure

    pytest.importorskip("spglib")
    espresso.pseudo("C_std.upf")
    sic = build_crystal("wurtzite", 3.08, c=5.04, elements=["Si", "C"])
    found = {}
    for symmetry in (True, False):
        dft = DFT(
            400.0,
            kpoints=(4, 4, 3),
            smearing="fixed",
            symmetry=symmetry,
            tolerance=1e-9,
        )
        structure = electronic_structure(sic, dft)
        found[symmetry] = (dft.last["operations"], structure.projected_dos(4, bands=10),
                           structure.projected_dos(4, sigma=0.1, bands=10),
                           structure.populations(),
                           structure.projected_dos(4, energies=np.linspace(-30, 30, 4801),
                                                   sigma=0.1, bands=10))  # fmt: skip
    assert found[True][0] == 12 and found[False][0] == 1
    for tetrahedra, gaussians in (
        (found[True][1], found[False][1]),
        (found[True][2], found[False][2]),
    ):
        assert tetrahedra.channels == gaussians.channels
        np.testing.assert_allclose(tetrahedra.projected, gaussians.projected, atol=2e-5)
    # to the convergence of the two fields, which start from different random parts
    np.testing.assert_allclose(
        found[True][3].populations, found[False][3].populations, atol=1e-5
    )
    # the two silicon atoms alike, with Gaussians
    pdos = found[True][2]
    first, second = pdos.channels.index((0, "3S", 0)), pdos.channels.index((2, "3S", 0))
    np.testing.assert_allclose(
        pdos.projected[0, first], pdos.projected[0, second], atol=1e-6
    )
    # over energies that hold every band, the projections and what spills out
    # make up the whole density
    wide = found[True][4]
    step = np.diff(wide.energies).mean()
    np.testing.assert_allclose(wide.projected.sum() * step,
                               (1 - wide.spilling) * wide.dos.sum() * step, rtol=1e-6)  # fmt: skip
