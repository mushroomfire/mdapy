# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The density of a crystal less that of the atoms of the scattering factors: with a
pseudopotential made from an all-electron atom, where the answer is known, and with
the free atoms of public files of each kind."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import mdapy as mp
from mdapy.calculators._dft import radial
from mdapy.calculators._dft.psp8 import read_pseudopotential
from mdapy.elements import electron_form_factors
from mdapy.errors import InvalidParameter
from mdapy.properties._deformation import (
    BOHR,
    deformation,
    occupations,
    reference_atom,
)
from mdapy.properties._free_atoms import free_atom
from mdapy.properties.electronic import ElectronicStructure

from dft import public

MOTT = 1 / (2 * np.pi**2 * BOHR)


class Pseudo(SimpleNamespace):
    """What the density needs of a pseudopotential."""


def made(element="Al", shells=(("3p", 1.0), ("3s", 2.0)), **changes):
    """A pseudopotential whose free atom is the valence of the all-electron one."""
    r = np.exp(np.linspace(math.log(1e-5), math.log(40.0), 2001))
    density, core, _ = free_atom(element, shells, "pbe").at(r)
    options = dict(
        element=element,
        valence=sum(n for _, n in shells),
        functional="PBE",
        r=r,
        rab=r * math.log(r[1] / r[0]),
        reach=12.0,
        atom=4 * np.pi * r**2 * (density - core),
        orbitals=[SimpleNamespace(label=s.upper(), occupation=n) for s, n in shells],
        projectors=[SimpleNamespace(cutoff_index=1500)],
        core=None,
    )
    return Pseudo(**{**options, **changes})


def crystal_of(pp, charge=0.3, n=32):
    """An atom in a cube of 4 Å, the density of the valence that of the free atom with
    a Gaussian that took some of its electrons to the middle of the cell."""
    edge, width = 4.0 / BOHR, 0.9
    counts = np.fft.fftfreq(n, 1 / n)
    m = np.stack(np.meshgrid(counts, counts, counts, indexing="ij"), -1)
    q = 2 * np.pi * np.linalg.norm(m, axis=-1) / edge
    gauss = np.exp(-0.5 * (width * q) ** 2)
    bond = charge * gauss * (np.cos(np.pi * m.sum(-1)) - 1)
    free = radial.radial_density(pp.atom, pp, q.ravel(), 1.0, False).reshape(q.shape)
    series = (free + bond) / edge**3
    fixed = dict(
        cell=np.eye(3) * edge,
        positions=np.zeros((1, 3)),
        kinds=np.zeros(1, dtype=np.int32),
        pseudos=[pp],
        density_cutoff=0.5 * (2 * np.pi * 14 / edge) ** 2,
        charge=0.0,
        density=np.fft.ifftn(series, norm="forward").real,
    )
    return (
        fixed,
        lambda q, h: charge * np.exp(-0.5 * (width * q) ** 2) * ((-1) ** h - 1),
    )


def test_density_of_known_atoms():
    """The change is the bond and the difference between the true atom and that of the
    scattering factors."""
    pp = made()
    fixed, bond = crystal_of(pp)
    change = deformation(fixed, fixed["density"]) * (4.0 / BOHR) ** 3
    series = np.fft.fftn(change, norm="forward")
    assert abs(series[0, 0, 0]) < 1e-12
    atom = free_atom("Al", (("3p", 1.0), ("3s", 2.0)), "pbe")
    weight = 4 * np.pi * np.log(atom.r[1] / atom.r[0]) * atom.r**3 * atom.density
    for h in (1, 2, 5):
        q = 2 * np.pi * h * BOHR / 4.0
        whole = np.sinc(q * atom.r / np.pi) @ weight
        k = h / 4.0
        factor = electron_form_factors(["Al"], 2 * np.pi * k, parametrization="lobato")
        expected = whole - (13 - factor[0] * k**2 / MOTT) + bond(q, h)
        assert series[h, 0, 0] == pytest.approx(expected, abs=2e-4)
    # nothing beyond the sphere of the density
    assert abs(series[15, 0, 0]) < 1e-12 and abs(series[9, 9, 9]) < 1e-12


def structure_of(fixed, **changes):
    """The electronic structure of a field, without the calculation."""
    found = object.__new__(ElectronicStructure)
    box = mp.Box(fixed["cell"] * BOHR)
    found.system = mp.System(fixed["positions"] @ box.matrix, box, elements="Al")
    found.spins, found.spinors = 1, False
    found._ElectronicStructure__fixed = {**fixed, **changes}
    return found


def test_bonding_potential():
    """Of a structure: the whole structure factor is that of the nuclei and the true
    electrons, whatever the scattering factors of the atoms."""
    pp = made()
    fixed, bond = crystal_of(pp)
    found = structure_of(fixed).bonding_potential(
        orientation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    )
    assert found.density.unit == "e/Å^3" and found.orientation[0] == (1, 0, 0)
    _, whole = found.structure_factors([(1, 0, 0), (3, 0, 0)])
    atom = free_atom("Al", (("3p", 1.0), ("3s", 2.0)), "pbe")
    weight = 4 * np.pi * np.log(atom.r[1] / atom.r[0]) * atom.r**3 * atom.density
    for h, value in zip((1, 3), whole):
        q = 2 * np.pi * h * BOHR / 4.0
        electrons = np.sinc(q * atom.r / np.pi) @ weight + bond(q, h)
        expected = MOTT * (13 - electrons) / (h / 4.0) ** 2
        assert value == pytest.approx(expected, abs=5e-4)
    with pytest.raises(InvalidParameter, match="charged cell"):
        structure_of(fixed, charge=1.0).bonding_potential()
    with pytest.raises(InvalidParameter, match="no excited state"):
        structure_of(fixed, excited=True).bonding_potential()


def test_an_atom_of_another_configuration():
    """A file whose density is not that of its shells is refused."""
    pp = made(orbitals=[SimpleNamespace(label="3S", occupation=3.0)])
    fixed, _ = crystal_of(pp)
    with pytest.raises(
        InvalidParameter, match="free atom of the pseudopotential of Al"
    ):
        deformation(fixed, fixed["density"])


@pytest.mark.parametrize(
    "element, valence, expected",
    [
        ("Fe", 16, [{"3s": 2, "3p": 6, "3d": 6, "4s": 2}]),
        ("Ga", 13, [{"3d": 10, "4s": 2, "4p": 1}]),
        ("Bi", 15, [{"5d": 10, "6s": 2, "6p": 3}]),
        (
            "Nd",
            14,
            [
                {"5s": 2, "5p": 6, "4f": 4, "6s": 2},
                {"5s": 2, "5p": 6, "4f": 3, "5d": 1, "6s": 2},
            ],
        ),
    ],
)
def test_shells_without_names(element, valence, expected):
    pp = Pseudo(
        element=element,
        valence=valence,
        orbitals=[SimpleNamespace(label="", occupation=1.0)],
    )
    assert occupations(pp) == expected


def test_other_functionals():
    """A file of r2SCAN takes the atom of PBE."""
    pp = made(functional="R2SCAN01")
    atom, apart = reference_atom(pp)
    assert atom == ("Al", (("3p", 1.0), ("3s", 2.0)), "pbe", 0.0) and apart < 1e-4
    assert reference_atom(made(functional="PBESOL"))[0][2] == "pbesol"


@pytest.mark.parametrize(
    "name, shells, charge, limit",
    [
        ("Al.pbe-n-rrkjus_psl.1.0.0.UPF", {"3s": 2, "3p": 1}, 0, 2e-3),
        ("N.pbe-n-kjpaw_psl.1.0.0.UPF", {"2s": 2, "2p": 3}, 0, 1e-3),
        ("Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", {"3s": 2, "3p": 6, "3d": 6, "4s": 2}, 0, 5e-3),
        # a file with an ion
        ("ni_pbe_v1.4.uspp.F.UPF", {"3s": 2, "3p": 6, "3d": 8}, 2, 1e-3),
    ],
)  # fmt: skip
def test_atoms_of_files(name, shells, charge, limit):
    """Outside the core the free atom of a file is the all-electron one."""
    pp = read_pseudopotential(public.path(name))
    (_, found, functional, missing), apart = reference_atom(pp)
    assert dict(found) == shells and functional == "pbe"
    assert missing == charge and apart < limit
    if pp.paw is None:
        return
    # with what PAW has inside the spheres, at every wave
    weights, r, n = radial.simpson_weights(pp.rab), pp.r, pp.kkbeta
    paw = pp.paw
    inside = np.zeros(len(r))
    for i, count in enumerate(paw.occupations):
        inside += count * (paw.ae_waves[i] ** 2 - paw.ps_waves[i] ** 2)
        inside -= count * pp.augmentation.get((i, i, 0), 0.0)
    inside[n:] = 0.0
    whole = 4 * np.pi * r**2 * paw.ae_core + pp.atom + inside
    atom = free_atom(pp.element, found, "pbe")
    weight = 4 * np.pi * np.log(atom.r[1] / atom.r[0]) * atom.r**3 * atom.density
    for k in (0.15, 0.4, 0.8, 1.5):
        q = 2 * np.pi * k * BOHR
        own = np.sinc(q * atom.r / np.pi) @ weight
        assert own == pytest.approx(
            np.sinc(q * r / np.pi) @ (whole * weights), abs=5e-3
        )


def test_a_file_without_an_atom():
    """A local pseudopotential has no density of its free atom."""
    pp = read_pseudopotential(public.path("GGA/real/al.gga.psp"))
    assert reference_atom(pp)[1] > 0.5
