# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The parts of the plane-wave DFT on the processor: UPF files read, in
hartree; Simpson's rule, its weights and the spherical Bessel functions; the
transforms of the projectors, the pseudo-orbitals, the augmentation charges,
the densities and the local potential against analytic ones, and the
interpolation of their tables; the Ewald sum against the Madelung constants
of rock salt and CsCl, and its forces against its differences. Pseudopotentials
of PseudoDojo are read from MDAPY_PSEUDO_DIR when it is set (test_upf.py reads
public ones of each kind)."""

import gc
import itertools
import math
import os
import threading
from pathlib import Path

import numpy as np
import pytest

from mdapy.calculators._dft import radial
from mdapy.calculators._dft.ewald import dynamical as ewald_dynamical
from mdapy.calculators._dft.ewald import ewald
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import InvalidParameter

from dft import gpu

BOHR = 0.529177210903  # Å


def write_upf(path, kind="NC", version="2.0.1", spin_orbit="F", core="T"):
    """A small UPF file: a mesh of 401 points every 0.01 bohr, a local potential,
    two projectors of l = 0 and 1, D, a core charge and the atom."""
    r = 0.01 * np.arange(401)

    def block(tag, values, extra=""):
        rows = "\n".join(" ".join(f"{v:.12e}" for v in values[i : i + 4])
                         for i in range(0, len(values), 4))  # fmt: skip
        return f'<{tag} type="real" size="{len(values)}" columns="4"{extra}>\n{rows}\n</{tag}>'

    beta0 = r * np.exp(-r * r)
    beta1 = r * r * np.exp(-r * r)
    text = f"""<UPF version="{version}">
<PP_INFO>input with a < sign & an ampersand</PP_INFO>
<PP_HEADER element="X" pseudo_type="{kind}" is_ultrasoft="F" is_paw="F" has_so="{spin_orbit}"
 core_correction="{core}" functional="PBE" z_valence="  3.00" mesh_size="401"
 number_of_proj="2"/>
<PP_MESH>
{block("PP_R", r)}
{block("PP_RAB", np.full(401, 0.01))}
</PP_MESH>
{block("PP_LOCAL", -6.0 * np.exp(-r))}
<PP_NONLOCAL>
{block("PP_BETA.2", beta1, ' index="2" angular_momentum="1"')}
{block("PP_BETA.1", beta0, ' index="1" angular_momentum="0"')}
{block("PP_DIJ", np.array([4.0, 0.0, 0.0, -2.0]))}
</PP_NONLOCAL>
<PP_PSWFC>
{block("PP_CHI.1", r * np.exp(-r), ' label="3S" l="0" occupation="2.0"')}
</PP_PSWFC>
{block("PP_NLCC", np.exp(-r))}
{block("PP_RHOATOM", 3 * 4 * r * r * np.exp(-2 * r) * 4 / (4 * math.pi) * 4 * math.pi / 4)}
</UPF>
"""
    path.write_text(text)
    return path


def test_a_upf_file_in_hartree(tmp_path):
    pp = read_upf(write_upf(tmp_path / "X.upf"))
    assert pp.element == "X" and pp.valence == 3.0 and pp.functional == "PBE"
    assert len(pp.r) == 401 and pp.r[-1] == pytest.approx(4.0)
    np.testing.assert_allclose(pp.local, -3.0 * np.exp(-pp.r), rtol=1e-11)  # Ry to Ha
    assert [p.angular for p in pp.projectors] == [0, 1]  # by their index
    np.testing.assert_allclose(pp.dij, [[2.0, 0.0], [0.0, -1.0]])
    np.testing.assert_allclose(pp.core, np.exp(-pp.r), rtol=1e-11)
    assert pp.orbitals[0].label == "3S" and pp.orbitals[0].occupation == 2.0
    assert pp.lmax == 1 and len(pp.digest) == 64
    plain = read_upf(write_upf(tmp_path / "Y.upf", core="F"))
    assert plain.core is None


@pytest.mark.parametrize(
    ("options", "message"),
    [({"version": "1.0"}, "version 1 or 2"), ({"kind": "US"}, "no PP_AUGMENTATION"),
     ({"kind": "PAW"}, "no PP_AUGMENTATION"),
     ({"kind": "XX"}, "norm-conserving, ultrasoft and PAW"), ({"spin_orbit": "T"}, "spin-orbit")],
)  # fmt: skip
def test_what_is_refused(tmp_path, options, message):
    with pytest.raises(InvalidParameter, match=message):
        read_upf(write_upf(tmp_path / "X.upf", **options))


def test_the_file_of_an_element_in_a_folder(tmp_path):
    """{element}.upf, or the one {element}_*, {element}.* or {element}-* of it,
    the element and the extension in either case, as the files of SSSP and
    PseudoDojo are named."""
    from mdapy.calculators._dft.calculator import _find_pseudopotential

    for name in ["ni_pbe_v1.4.uspp.F.UPF", "s_pbe_v1.4.uspp.F.UPF", "sb_pbe_v1.4.uspp.F.UPF",
                 "Sb_other.upf", "Hg.us.z_12.uspp.gbrv.v1.upf", "Al.upf", "Al_extra.upf", "notes.txt",
                 "Au-sp_r.upf", "C-low.upf", "Cr.upf"]:  # fmt: skip
        (tmp_path / name).write_text("")
    assert _find_pseudopotential(tmp_path, "Ni").name == "ni_pbe_v1.4.uspp.F.UPF"
    assert _find_pseudopotential(tmp_path, "S").name == "s_pbe_v1.4.uspp.F.UPF"
    assert _find_pseudopotential(tmp_path, "Hg").name == "Hg.us.z_12.uspp.gbrv.v1.upf"
    assert _find_pseudopotential(tmp_path, "Au").name == "Au-sp_r.upf"
    assert _find_pseudopotential(tmp_path, "C").name == "C-low.upf"  # not Cr.upf
    assert (
        _find_pseudopotential(tmp_path, "Al").name == "Al.upf"
    )  # the plain name first
    with pytest.raises(InvalidParameter, match="Sb_other.upf, sb_pbe_v1.4.uspp.F.UPF"):
        _find_pseudopotential(tmp_path, "Sb")
    with pytest.raises(InvalidParameter, match="found none"):
        _find_pseudopotential(tmp_path, "Xe")


def test_simpson_and_bessel():
    r = 0.01 * np.arange(1001)
    rab = np.full_like(r, 0.01)
    assert radial.simpson(r**3, rab) == pytest.approx(10.0**4 / 4, rel=1e-13)
    # an even number of points closes on the last interval, as QE 7.6 does
    assert radial.simpson(r**2, rab, 1000) == pytest.approx(9.99**3 / 3, rel=1e-13)
    assert radial.simpson(r**3, rab, 1000) == pytest.approx(9.99**4 / 4, rel=1e-9)
    assert radial.simpson(r, rab, 2) == 0.0
    assert radial.reach(r) == 1001  # the first beyond 10 bohr, odd
    x = np.linspace(0.0, 20.0, 2001)
    safe = np.where(x > 0, x, 1.0)
    exact = {
        0: np.sinc(x / math.pi),
        1: np.where(x > 0, np.sin(safe) / safe**2 - np.cos(safe) / safe, 0.0),
    }
    for ell, values in exact.items():
        np.testing.assert_allclose(radial.bessel(ell, x), values, atol=1e-12)
    # the series and the closed forms agree where they meet
    for ell in range(4):
        below = radial.bessel(ell, np.array([1.0 - 1e-9]))
        above = radial.bessel(ell, np.array([1.0]))
        assert below[0] == pytest.approx(above[0], rel=1e-8)
    # l up to 6 against j_l = (-i)^l / 2 int exp(ixt) P_l(t) dt by Gauss-Legendre
    t, w = np.polynomial.legendre.leggauss(200)
    for ell in range(7):
        legendre = np.polynomial.legendre.Legendre.basis(ell)(t)
        exact = np.real(
            0.5 * (-1j) ** ell * (np.exp(1j * np.outer(x, t)) * legendre * w).sum(1)
        )
        np.testing.assert_allclose(radial.bessel(ell, x), exact, atol=1e-13)
    with pytest.raises(ValueError, match="up to l = 6"):
        radial.bessel(7, x)


def gaussian_pseudopotential(ell):
    """r beta(r) = r^(l+1) exp(-r^2 / 2): its transform is (4 pi / sqrt(Omega))
    sqrt(pi / 2) q^l exp(-q^2 / 2)."""

    class P:
        reach = 10.0
        r = 0.01 * np.arange(1601)
        rab = np.full(1601, 0.01)
        kkbeta = 1601
        projectors = (
            type(
                "B",
                (),
                {
                    "angular": ell,
                    "r_beta": r ** (ell + 1) * np.exp(-r * r / 2),
                    "cutoff_index": len(r),
                },
            ),
        )

    return P


@pytest.mark.parametrize("ell", [0, 1, 2, 3])
def test_projector_tables_and_their_interpolation(ell):
    volume = 300.0
    table = radial.projector_table(gaussian_pseudopotential(ell), 6.0, volume)
    q = radial.DQ * np.arange(table.shape[1])
    factor = 4 * math.pi / math.sqrt(volume) * math.sqrt(math.pi / 2)
    # Simpson's rule every 0.01 bohr, to a few 1e-9
    np.testing.assert_allclose(
        table[0], factor * q**ell * np.exp(-q * q / 2), atol=1e-8
    )
    between = np.linspace(0.0, 5.9, 97)
    np.testing.assert_allclose(
        radial.interpolate(table, between)[0],
        factor * between**ell * np.exp(-(between**2) / 2),
        atol=1e-8,
    )


def test_the_tables_kept_while_the_pseudopotential_lives():
    """The integrals of the tables of a pseudopotential are made once while it
    lives, read only, the factor of each volume applied after them, and go
    with it."""
    pp = gaussian_pseudopotential(1)
    first = radial.projector_table(pp, 3.0, 100.0)
    (kept,) = radial._TABLES[id(pp)].values()
    assert not kept.flags.writeable
    second = radial.projector_table(pp, 3.0, 25.0)
    assert [t is kept for t in radial._TABLES[id(pp)].values()] == [True]
    np.testing.assert_allclose(second, 2.0 * first, rtol=1e-15)
    key = id(pp)
    del pp
    gc.collect()
    assert key not in radial._TABLES


def test_a_pseudopotential_that_goes_while_the_tables_of_another_are_kept(monkeypatch):
    """The garbage collector may run anywhere, also while the tables of a new
    pseudopotential are kept: those of an old one go without waiting."""
    old = gaussian_pseudopotential(1)
    radial.projector_table(old, 3.0, 100.0)
    key, garbage = id(old), [old]
    del old
    finalize = radial.weakref.finalize

    def collected(*args):
        garbage.clear()
        gc.collect()
        return finalize(*args)

    monkeypatch.setattr(radial.weakref, "finalize", collected)
    new = gaussian_pseudopotential(2)
    # in a thread of its own, so that waiting forever fails the test
    thread = threading.Thread(
        target=radial.projector_table, args=(new, 3.0, 100.0), daemon=True
    )
    thread.start()
    thread.join(10)
    assert not thread.is_alive()
    assert key not in radial._TABLES and id(new) in radial._TABLES


def test_the_weights_of_simpson():
    """(f w).sum() is Simpson's rule of f over the first n points, odd or
    even, on a mesh of any weights; nothing below three points."""
    rng = np.random.default_rng(12)
    rab = rng.uniform(0.5, 2.0, 41)
    f = rng.normal(size=41)
    for n in (None, 41, 40, 7, 6, 3):
        w = radial.simpson_weights(rab, n)
        assert (f * w).sum() == pytest.approx(radial.simpson(f, rab, n), rel=1e-13)
        if n is not None:
            assert not w[n:].any()
    assert not radial.simpson_weights(rab, 2).any()


def gaussian_tables(ell):
    """A pseudopotential on 0.01 bohr to 16 of a pseudo-orbital r chi(r) =
    r^(l+1) exp(-r^2 / 2) and the augmentation charge r^2 Q^L(r) = r^(L+2)
    exp(-r^2) of a pair of projectors of l and L - l."""
    r = 0.01 * np.arange(1601)
    orbital = type("O", (), {
        "angular": ell, "occupation": 1.0, "r_chi": r ** (ell + 1) * np.exp(-r * r / 2),
    })  # fmt: skip
    return type("P", (), {
        "reach": 10.0, "r": r, "rab": np.full(1601, 0.01), "kkbeta": 1601, "orbitals": (orbital,),
        "ultrasoft": False,
        "augmentation": {(0, 1, ell): r ** (ell + 2) * np.exp(-r * r),
                         (0, 0, 0): r**2 * np.exp(-r * r)},
    })  # fmt: skip


@pytest.mark.parametrize("ell", [0, 1, 2, 3, 4])
def test_the_tables_of_orbitals_and_augmentation_charges(ell):
    """(4 pi / sqrt(Omega)) sqrt(pi / 2) q^l exp(-q^2 / 2) of the orbital over
    the root of its norm Gamma(l + 3/2) / 2, and
    (4 pi / Omega) int r^(L+2) exp(-r^2) j_L(qr) dr = (4 pi / Omega) sqrt(pi)
    q^L exp(-q^2 / 4) / 2^(L+2) of the charge, every DQ to qmax and three
    steps more."""
    volume = 300.0
    pp = gaussian_tables(ell)
    orbitals = radial.orbital_table(pp, 5.0, volume)
    q = radial.DQ * np.arange(orbitals.shape[1])
    assert orbitals.shape == (1, int(5.0 / radial.DQ) + 4)
    factor = 4 * math.pi / math.sqrt(volume) * math.sqrt(math.pi / 2)
    factor /= math.sqrt(math.gamma(ell + 1.5) / 2)
    np.testing.assert_allclose(orbitals[0], factor * q**ell * np.exp(-q * q / 2), rtol=0, atol=1e-8)  # fmt: skip
    keys, tables = radial.augmentation_tables(pp, 5.0, volume)
    assert keys == sorted(pp.augmentation) and tables.shape == (2, orbitals.shape[1])
    for key, table in zip(keys, tables):
        big = key[2]
        exact = 4 * math.pi / volume * math.sqrt(math.pi) * q**big * np.exp(-q * q / 4) / 2 ** (big + 2)  # fmt: skip
        np.testing.assert_allclose(table, exact, rtol=0, atol=1e-9)


def test_the_norms_of_the_orbitals_as_quantum_espresso():
    """The orbitals are divided by the root of <chi|S|chi> (the integral of
    chi^2 over the whole mesh, with an overlap plus q_ij <beta_i|chi>
    <beta_j|chi> of the projectors of its l up to kkbeta) where it is off one
    by more than 1e-6, as pw.x on reading the file; within it, of a negative
    occupation or without norm they stay, and the table carries the factor."""
    r = 0.01 * np.arange(1601)
    rab = np.full(1601, 0.01)

    def orbital(ell, scale, occupation=1.0):
        chi = r ** (ell + 1) * np.exp(-r * r / 2) / math.sqrt(math.gamma(ell + 1.5) / 2)
        return type("O", (), {"angular": ell, "occupation": occupation, "r_chi": scale * chi})  # fmt: skip

    def beta(ell):
        b = r ** (ell + 1) * np.exp(-r * r)
        b[801:] = 0.0
        return type("B", (), {"angular": ell, "r_beta": b})

    orbitals = (orbital(0, 1.0), orbital(1, 1.0 + 5e-7), orbital(2, 1.0 + 2e-6),
                orbital(2, 0.8), orbital(1, 0.8, -1.0), orbital(0, 0.0))  # fmt: skip
    plain = type(
        "P",
        (),
        {"reach": 10.0, "r": r, "rab": rab, "orbitals": orbitals, "ultrasoft": False},
    )
    np.testing.assert_allclose(
        radial.orbital_scales(plain), [1, 1, 1 / (1 + 2e-6), 1.25, 1, 1], rtol=1e-9
    )
    # with an overlap: the projectors of l = 2 alone enter the norm of a d
    q = np.array([[0.3, 0.1, 0.0], [0.1, -0.2, 0.0], [0.0, 0.0, 5.0]])
    augmented = type("P", (), {
        "reach": 10.0, "r": r, "rab": rab, "orbitals": (orbital(2, 0.8),), "ultrasoft": True, "kkbeta": 801,
        "projectors": (beta(2), beta(2), beta(1)), "q": q,
    })  # fmt: skip
    chi = orbitals[3].r_chi
    w = radial.simpson(augmented.projectors[0].r_beta * chi, rab, 801)
    norm = 0.64 + (0.3 + 2 * 0.1 - 0.2) * w * w
    assert abs(math.sqrt(norm) - 1) > 1e-3 and abs(norm - 0.64) > 1e-3
    np.testing.assert_allclose(radial.orbital_scales(augmented), [1 / math.sqrt(norm)], rtol=1e-9)  # fmt: skip
    table = radial.orbital_table(augmented, 3.0, 200.0)
    augmented.q = np.zeros((3, 3))
    del radial._TABLES[id(augmented)]
    np.testing.assert_allclose(
        radial.orbital_table(augmented, 3.0, 200.0) * 0.8 / math.sqrt(norm), table, rtol=1e-12, atol=1e-15
    )  # fmt: skip


def test_the_transforms_of_densities():
    """A Gaussian density, given as rho or as 4 pi r^2 rho: pi^(3/2)
    exp(-q^2 / 4) / Omega, between the points of its table too."""

    class P:
        reach = 10.0
        r = 0.01 * np.arange(1201)
        rab = np.full(1201, 0.01)

    volume = 250.0
    q = np.array([0.0, 0.0137, 0.5, 1.2345, 3.3321])
    exact = math.pi**1.5 * np.exp(-q * q / 4) / volume
    rho = np.exp(-P.r * P.r)
    np.testing.assert_allclose(radial.radial_density(rho, P, q, volume, True), exact, rtol=0, atol=1e-10)  # fmt: skip
    charge = 4 * math.pi * P.r**2 * rho
    np.testing.assert_allclose(radial.radial_density(charge, P, q, volume, False), exact, rtol=0, atol=1e-10)  # fmt: skip


def test_the_free_atom_made_neutral():
    """A file whose free atom is an ion, 7 of its 9 electrons in PP_RHOATOM:
    the first density takes the 2 missing ones in the most diffuse s
    pseudo-orbital, r chi^2 normalized, and its transform at q = 0 holds the
    valence. A free atom that holds its valence, or a file without an s
    orbital, stays as it is, the same array."""
    from mdapy.calculators._dft.upf import Orbital

    r = 0.01 * np.arange(1201)

    def shell(ell, width):  # r chi, of unit norm
        chi = r ** (ell + 1) * np.exp(-r * r / (2 * width**2))
        return chi / math.sqrt(radial.simpson(chi * chi, P.rab))

    class P:
        reach = 10.0
        rab = np.full(1201, 0.01)
        valence = 9.0

    P.r = r
    compact, diffuse, p = shell(0, 0.6), shell(0, 2.0), shell(1, 0.8)
    P.orbitals = (Orbital("3S", 0, 2.0, compact), Orbital("4S", 0, 0.0, diffuse),
                  Orbital("3P", 1, 5.0, p))  # fmt: skip
    P.atom = 2 * compact**2 + 5 * p**2
    n = radial.reach(r)
    assert radial.simpson(P.atom, P.rab, n) == pytest.approx(7.0, abs=1e-9)
    neutral = radial.neutral_atom(P)
    assert radial.neutral_atom(P) is neutral  # kept
    assert radial.simpson(neutral, P.rab, n) == pytest.approx(9.0, abs=1e-9)
    np.testing.assert_allclose(neutral - P.atom, 2 * diffuse**2 / radial.simpson(diffuse**2, P.rab, n), atol=1e-14)  # fmt: skip
    volume = 300.0
    q = np.array([0.0, 0.5])
    first = radial.radial_density(neutral, P, q, volume, False)
    assert first[0] == pytest.approx(9.0 / volume, rel=1e-9)
    assert radial.radial_density(neutral, P, q, volume, False) is not first
    assert any(what == "density neutral False" for what, _ in radial._TABLES[id(P)])

    class Neutral(P):
        atom = 2 * compact**2 + 2 * diffuse**2 + 5 * p**2

    class WithoutS(P):
        orbitals = (Orbital("3P", 1, 5.0, p),)

    for other in (Neutral, WithoutS):
        assert radial.neutral_atom(other) is other.atom

    class WithoutAtom(P):  # as the files of Goedecker, Teter and Hutter
        atom = np.zeros(1201)
        orbitals = ()

    start = radial.neutral_atom(WithoutAtom)
    assert radial.simpson(start, P.rab, n) == pytest.approx(9.0, abs=1e-6)
    assert (start[1:] > 0).all()


def test_the_local_potential_of_a_bare_erf():
    """V(r) = -Z erf(r) / r: what is left in real space is nothing; V(q) =
    -(4 pi / Omega) Z exp(-q^2/4) / q^2, and at q = 0 pi Z / Omega."""

    class P:
        reach = 10.0
        r = 0.01 * np.arange(1201)
        rab = np.full(1201, 0.01)
        valence = 3.0
        local = -3.0 * np.array([math.erf(x) / x if x > 0 else 2 / math.sqrt(math.pi)
                                 for x in r])  # fmt: skip

    volume = 250.0
    q = np.array([0.0, 0.3, 1.0, 2.5])
    v = radial.local_potential(P, q, volume)
    assert v[0] == pytest.approx(math.pi * 3.0 / volume, rel=1e-6)
    np.testing.assert_allclose(
        v[1:],
        -4 * math.pi / volume * 3.0 * np.exp(-(q[1:] ** 2) / 4) / q[1:] ** 2,
        rtol=1e-9,
    )


def test_the_slopes_of_the_tables():
    """The slopes in q are the derivatives of the interpolated values, which
    stay continuous across the points of the tables."""

    class P:
        reach = 10.0
        r = 0.01 * np.arange(1201)
        rab = np.full(1201, 0.01)
        valence = 3.0
        local = np.array([-3.0 * math.erf(x) / x if x > 0 else -6 / math.sqrt(math.pi)
                          for x in r]) + 2.0 * np.exp(-r * r)  # fmt: skip
        core = np.exp(-2 * r * r)

    volume = 250.0
    q = np.array([0.137, 0.731, 1.2345, 3.3321])
    h = 1e-6
    for value, slope in [
        (lambda x: radial.local_potential(P, x, volume),
         radial.local_potential_slope(P, q, volume)),
        (lambda x: radial.radial_density(P.core, P, x, volume, True),
         radial.radial_density_slope(P.core, P, q, volume, True)),
    ]:  # fmt: skip
        np.testing.assert_allclose(
            (value(q + h) - value(q - h)) / (2 * h), slope, rtol=1e-6, atol=1e-10
        )
        knots = radial.DQ * np.array([17.0, 123.0])
        np.testing.assert_allclose(
            value(knots - 1e-12), value(knots + 1e-12), rtol=1e-10
        )
    assert radial.local_potential_slope(P, np.array([0.0]), volume)[0] == 0.0
    assert (
        radial.radial_density_slope(P.core, P, np.array([0.0]), volume, True)[0] == 0.0
    )


def test_ewald_against_madelung():
    a = 10.0
    fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    rocksalt = ewald(
        np.eye(3) * a, np.vstack([fcc, fcc + [0.5, 0, 0]]) * a, [1] * 4 + [-1] * 4
    )
    assert -rocksalt / 4 * (a / 2) == pytest.approx(1.747564594633, rel=1e-10)
    cscl = ewald(np.eye(3) * a, np.array([[0, 0, 0], [0.5, 0.5, 0.5]]) * a, [1, -1])
    assert -cscl * a * math.sqrt(3) / 2 == pytest.approx(1.762674773070, rel=1e-10)
    # silicon with an atom moved: a translation and a swap of the atoms leave
    # it (QE run live compares it in test_scf.py)
    half = 5.431 / 2 / BOHR
    cell = np.array([[0, half, half], [half, 0, half], [half, half, 0]])
    positions = np.array([[0, 0, 0], [0.27, 0.25, 0.25]]) @ cell
    assert ewald(cell, positions[::-1] + 1.3, [4.0, 4.0]) == pytest.approx(
        ewald(cell, positions, [4.0, 4.0]), abs=1e-11
    )


def test_ewald_forces():
    rng = np.random.default_rng(7)
    cell = np.array([[6.0, 0.3, 0.0], [0.5, 7.0, 0.2], [0.0, -0.4, 6.5]])
    positions = rng.uniform(0, 1, (4, 3)) @ cell
    charges = np.array([3.0, 1.0, 2.0, 4.0])
    energy, forces = ewald(cell, positions, charges, forces=True)
    assert energy == ewald(cell, positions, charges)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-10)
    h = 1e-4
    for atom, d in [(0, 0), (2, 1), (3, 2)]:
        up, down = positions.copy(), positions.copy()
        up[atom, d] += h
        down[atom, d] -= h
        slope = (ewald(cell, up, charges) - ewald(cell, down, charges)) / (2 * h)
        assert forces[atom, d] == pytest.approx(-slope, abs=1e-8)
    # the atoms of the rock salt feel nothing
    a = 10.0
    fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    _, f = ewald(np.eye(3) * a, np.vstack([fcc, fcc + [0.5, 0, 0]]) * a,
                 [1] * 4 + [-1] * 4, forces=True)  # fmt: skip
    np.testing.assert_allclose(f, 0.0, atol=1e-12)


PSEUDO = os.environ.get("MDAPY_PSEUDO_DIR")


@pytest.mark.skipif(not PSEUDO, reason="MDAPY_PSEUDO_DIR names no pseudopotentials")
@pytest.mark.parametrize("element", ["Si", "Fe", "Cu"])
def test_pseudodojo(element):
    pp = read_upf(Path(PSEUDO) / f"{element}_std.upf")
    assert pp.element == element and pp.core is not None
    # the free atom holds the valence
    assert radial.simpson(pp.atom, pp.rab) == pytest.approx(pp.valence, rel=1e-5)
    np.testing.assert_allclose(pp.dij, pp.dij.T)


@pytest.mark.skipif(not PSEUDO, reason="MDAPY_PSEUDO_DIR names no pseudopotentials")
@pytest.mark.parametrize("name", ["ni_pbe_v1.4.uspp.F.UPF", "W_pbe_v1.2.uspp.F.UPF"])
def test_gbrv_of_version_1(name):
    """Ultrasoft pseudopotentials of GBRV in files of version 1, from SSSP: the
    header, the projectors, the orbitals; inside rinner the augmentation
    charges are r^(L+2) times the polynomial of their coefficients, which
    keeps their integrals of L = 0, q_ij (test_ultrasoft_qe runs them against
    Quantum ESPRESSO)."""
    path = Path(PSEUDO) / "sssp" / name
    if not path.is_file():
        pytest.skip(f"no {path.name}")
    pp = read_upf(path)
    assert pp.ultrasoft and pp.paw is None and pp.core is not None
    from mdapy.calculators._dft.scf import functional_of

    assert functional_of([pp]) == "pbe_pw"
    assert radial.simpson(pp.atom, pp.rab) < pp.valence  # without the augmentation
    angular = [p.angular for p in pp.projectors]
    assert angular == sorted(angular) and all(p.cutoff_index > 0 for p in pp.projectors)
    assert [o.label[-1] for o in pp.orbitals][:3] == ["S", "P", "D"]
    np.testing.assert_allclose(pp.q, pp.q.T)
    for (i, j, ell), charge in pp.augmentation.items():
        assert abs(angular[i] - angular[j]) <= ell <= angular[i] + angular[j]
        if ell == 0:
            assert radial.simpson(charge, pp.rab) == pytest.approx(pp.q[i, j], abs=1e-5)


@pytest.mark.skipif(not PSEUDO, reason="MDAPY_PSEUDO_DIR names no pseudopotentials")
def test_fortran_numbers_of_atompaw():
    """The PAW datasets of the lanthanides of SSSP, made by atompaw, write
    1.d-12 in their attributes."""
    path = Path(PSEUDO) / "sssp" / "La.paw.z_11.atompaw.wentzcovitch.v1.2.upf"
    if not path.is_file():
        pytest.skip(f"no {path.name}")
    pp = read_upf(path)
    assert pp.paw is not None and pp.valence == 11.0 and pp.lmax == 3


@pytest.mark.skipif(not PSEUDO, reason="MDAPY_PSEUDO_DIR names no pseudopotentials")
@pytest.mark.parametrize("element", ["Al", "Fe"])
def test_pslibrary_ultrasoft(element):
    """The ultrasoft pseudopotentials of pslibrary 1.0.0 made by ld1.x: the
    integrals of the augmentation charges of L = 0 are q_ij of the file, to the
    1e-6 at which its two parts agree (the DFT takes the integrals, as QE)."""
    name = {
        "Al": "pslibrary/Al.pbe-n-rrkjus_psl.1.0.0.UPF",
        "Fe": "pslibrary/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF",
    }
    path = Path(PSEUDO) / name[element]
    if not path.is_file():
        pytest.skip(f"no {path.name}")
    pp = read_upf(path)
    assert pp.ultrasoft and pp.element == element
    np.testing.assert_allclose(pp.q, pp.q.T)
    angular = [p.angular for p in pp.projectors]
    for i in range(len(angular)):
        for j in range(i, len(angular)):
            if angular[i] == angular[j]:
                integral = radial.simpson(pp.augmentation[(i, j, 0)], pp.rab)
                assert integral == pytest.approx(pp.q[i, j], abs=2e-6)
            else:
                assert (i, j, 0) not in pp.augmentation
    # L runs from |l_i - l_j| to l_i + l_j by twos
    for i, j, ell in pp.augmentation:
        assert abs(angular[i] - angular[j]) <= ell <= angular[i] + angular[j]
        assert (ell + angular[i] + angular[j]) % 2 == 0


def test_functional_of_headers():
    from types import SimpleNamespace

    from mdapy.calculators._dft.scf import functional_of

    def of(*names):
        return functional_of([SimpleNamespace(functional=n) for n in names])

    # pslibrary writes QE's parts with several spaces between them
    # as Quantum ESPRESSO takes them, PW92 with the constants of its paper
    assert of(" SLA  PW   PBX  PBC") == "pbe_pw"
    assert of("PBE", "sla pw pbx pbc") == "pbe_pw"
    assert of("PW", "LDA") == "lda_pw"
    assert of("PBESOL") == "pbesol_pw" and of(" SLA  PW   PSX  PSC") == "pbesol_pw"
    with pytest.raises(ValueError, match="different functionals"):
        of("PBE", "PW")
    with pytest.raises(ValueError, match="no functional"):
        of("B3LYP")


def test_ewald_of_the_extension():
    """The Ewald sum of the extension, whose split grows with the atoms,
    against the NumPy one: a small triclinic cell and 64 atoms."""
    _dft = gpu.module()
    rng = np.random.default_rng(11)
    for count, cell in [
        (4, np.array([[6.0, 0.3, 0.0], [0.5, 7.0, 0.2], [0.0, -0.4, 6.5]])),
        (64, np.eye(3) * 20.5 + rng.normal(0, 0.3, (3, 3))),
    ]:
        positions = rng.uniform(0, 1, (count, 3)) @ cell
        charges = rng.uniform(1, 4, count)
        energy, forces, strain = ewald(cell, positions, charges, True, True)
        e, f, s = _dft.ewald(cell, np.ascontiguousarray(positions), charges)
        assert e == pytest.approx(energy, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(f, forces, rtol=0, atol=1e-10)
        np.testing.assert_allclose(s, strain, rtol=0, atol=1e-9)


def test_first_density_on_the_gpu(tmp_path):
    """The density and magnetization of the free atoms on the sphere, summed
    over the atoms on the GPU, against NumPy."""
    _dft = gpu.device()
    from mdapy.calculators._dft import scf

    cell = np.array([[7.0, 0.2, 0.0], [0.0, 6.5, 0.3], [0.4, 0.0, 8.0]])
    rng = np.random.default_rng(5)
    positions = rng.uniform(0, 1, (5, 3))
    kinds = [0, 1, 1, 0, 1]
    pseudos = [
        read_upf(write_upf(tmp_path / "X.upf")),
        read_upf(write_upf(tmp_path / "Y.upf", core="F")),
    ]
    magmoms = [0.5, -0.2, 0.1, 0.3, 0.0]
    miller, _, _, _ = _dft.sphere(
        cell, [0.0, 0.0, 0.0], 20.0, _dft.fft_grid(cell, 20.0)
    )
    _, _, atom, moment = scf.radial_parts(
        cell, positions, kinds, pseudos, miller, magmoms
    )
    _, _, factors = scf.form_factors(cell, pseudos, miller)
    gpu_atom, gpu_moment = scf.first_density(
        factors, positions, kinds, pseudos, miller, magmoms
    )
    np.testing.assert_allclose(gpu_atom, atom, rtol=0, atol=1e-12 * np.abs(atom).max())
    np.testing.assert_allclose(
        gpu_moment, moment, rtol=0, atol=1e-12 * np.abs(atom).max()
    )


def test_ewald_dynamical_matrices():
    """The dynamical matrices of the Ewald energy at the wave vectors of a
    supercell: the Fourier sums of the force constants there, differences of
    the forces on its atoms displaced one by one; Hermitian, that of -q the
    conjugate, and at Gamma a translation costs nothing."""
    cell = np.array([[5.0, 0.3, 0.1], [0.2, 5.5, -0.3], [0.4, 0.1, 6.0]])
    fractions = np.array([[0.0, 0.0, 0.0], [0.3, 0.4, 0.55], [0.7, 0.2, 0.1]])
    charges = np.array([4.0, 6.0, 1.0])
    repeats = (2, 1, 2)
    cells = np.array(list(itertools.product(*(range(r) for r in repeats))))
    big = cell * np.array(repeats)[:, None]
    positions = ((fractions[None] + cells[:, None, :]) @ cell).reshape(-1, 3)
    every = np.tile(charges, len(cells))
    n, h = len(charges), 1e-4
    constants = np.zeros((n, 3, len(cells), n, 3))
    for r in range(len(cells)):
        for j in range(n):
            for b in range(3):
                sides = []
                for sign in (1, -1):
                    moved = positions.copy()
                    moved[r * n + j, b] += sign * h
                    sides.append(ewald(big, moved, every, forces=True)[1])
                constants[:, :, r, j, b] = -((sides[0] - sides[1]) / (2 * h))[:n]
    for q in itertools.product(*(np.arange(r) / r for r in repeats)):
        q = np.array(q)
        expected = np.einsum(
            "iarjb,r->iajb", constants, np.exp(2j * np.pi * (cells @ q))
        ).reshape(3 * n, 3 * n)
        d = ewald_dynamical(cell, fractions @ cell, charges, q)
        np.testing.assert_allclose(d, expected, atol=2e-8)
        np.testing.assert_allclose(d, d.conj().T, atol=1e-12)
        np.testing.assert_allclose(
            ewald_dynamical(cell, fractions @ cell, charges, -q), d.conj(), atol=1e-12
        )
    at_gamma = ewald_dynamical(cell, fractions @ cell, charges, np.zeros(3))
    sums = at_gamma.reshape(n, 3, n, 3).sum(axis=2)
    np.testing.assert_allclose(sums, 0.0, atol=1e-10)
    # a wave vector off any small supercell, against one a reciprocal vector away
    q = np.array([0.31, -0.17, 0.43])
    np.testing.assert_allclose(
        ewald_dynamical(cell, fractions @ cell, charges, q + [1, 0, -2]),
        ewald_dynamical(cell, fractions @ cell, charges, q),
        atol=1e-10,
    )


@pytest.mark.parametrize(
    ("header", "functional"),
    [("SLA  PW   NOGX NOGC", "lda_pw"), ("PBE", "pbe_pw"), (" SLA PW PSX PSC", "pbesol_pw")],
)  # fmt: skip
def test_the_functional_of_a_header(header, functional):
    from types import SimpleNamespace

    from mdapy.calculators._dft.scf import functional_of

    assert functional_of([SimpleNamespace(functional=header)]) == functional
