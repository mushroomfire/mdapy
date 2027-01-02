# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electric field gradients at the nuclei of a PAW field,

    V_ab = d_a d_b V = -int n(r) (3 r_a r_b - delta_ab r^2) / r^5 dr
                       + sum_J Z_J (3 R_a R_b - delta_ab R^2) / R^5,

V the potential of a positive charge without that of the nucleus itself, r and R
from the nucleus. The electrons are those of the plane waves with the
compensation charges, plus inside the sphere of the atom the all-electron less
the pseudo density of the partial waves. The nuclei with their frozen cores are
spheres: to the others point charges of the valence, by Ewald's sum, and
nothing to themselves."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy import units
from mdapy.core.result import Result
from mdapy.errors import InvalidParameter
from mdapy.properties._nuclei import (
    dipolar_spheres,
    occupations,
    plane_waves,
    principal,
)

# the mass number, the spin and the quadrupole moment (barn) of the natural
# isotopes of a spin of 1 or more, the most abundant first; of iron and tin those
# of the state of the Mössbauer line: N. J. Stone, Table of nuclear electric
# quadrupole moments, INDC(NDS)-0833 (IAEA, 2021); its moments of 33S, 39K, 40K and
# 41K are printed ten times too large, as its own 37K, which is relative to 39K, and
# the edition of 2013 show
# fmt: off
_MOMENTS = {
    "H": ((2, 1.0, 0.00286),),
    "Li": ((7, 1.5, -0.04), (6, 1.0, -0.000806),),
    "Be": ((9, 1.5, 0.0529),),
    "B": ((11, 1.5, 0.04059), (10, 3.0, 0.0846),),
    "N": ((14, 1.0, 0.02044),),
    "O": ((17, 2.5, -0.0256),),
    "Ne": ((21, 1.5, 0.1016),),
    "Na": ((23, 1.5, 0.104),),
    "Mg": ((25, 2.5, 0.199),),
    "Al": ((27, 2.5, 0.1466),),
    "S": ((33, 1.5, -0.0694),),
    "Cl": ((35, 1.5, -0.0817), (37, 1.5, -0.0644),),
    "K": ((39, 1.5, 0.0603), (41, 1.5, 0.0734), (40, 4.0, -0.075),),
    "Ca": ((43, 3.5, -0.0408),),
    "Sc": ((45, 3.5, -0.22),),
    "Ti": ((47, 2.5, 0.302), (49, 3.5, 0.247),),
    "V": ((51, 3.5, -0.052), (50, 6.0, 0.21),),
    "Cr": ((53, 1.5, -0.15),),
    "Mn": ((55, 2.5, 0.33),),
    "Fe": ((57, 1.5, 0.16),),
    "Co": ((59, 3.5, 0.42),),
    "Ni": ((61, 1.5, 0.162),),
    "Cu": ((63, 1.5, -0.22), (65, 1.5, -0.204),),
    "Zn": ((67, 2.5, 0.122),),
    "Ga": ((69, 1.5, 0.171), (71, 1.5, 0.107),),
    "Ge": ((73, 4.5, -0.196),),
    "As": ((75, 1.5, 0.311),),
    "Br": ((79, 1.5, 0.3087), (81, 1.5, 0.2579),),
    "Kr": ((83, 4.5, 0.259),),
    "Rb": ((85, 2.5, 0.276), (87, 1.5, 0.1335),),
    "Sr": ((87, 4.5, 0.305),),
    "Zr": ((91, 2.5, -0.176),),
    "Nb": ((93, 4.5, -0.32),),
    "Mo": ((95, 2.5, -0.022), (97, 2.5, 0.255),),
    "Ru": ((101, 2.5, 0.46), (99, 2.5, 0.079),),
    "Pd": ((105, 2.5, 0.66),),
    "In": ((115, 4.5, 0.772), (113, 4.5, 0.761),),
    "Sn": ((119, 1.5, -0.132),),
    "Sb": ((121, 2.5, -0.543), (123, 3.5, -0.692),),
    "I": ((127, 2.5, -0.688),),
    "Xe": ((131, 1.5, -0.114),),
    "Cs": ((133, 3.5, -0.00343),),
    "Ba": ((137, 1.5, 0.236), (135, 1.5, 0.153),),
    "La": ((139, 3.5, 0.206), (138, 5.0, 0.39),),
    "Pr": ((141, 2.5, -0.077),),
    "Nd": ((143, 3.5, -0.61), (145, 3.5, -0.314),),
    "Sm": ((147, 3.5, -0.26), (149, 3.5, 0.075),),
    "Eu": ((153, 2.5, 2.41), (151, 2.5, 0.903),),
    "Gd": ((157, 1.5, 1.35), (155, 1.5, 1.27),),
    "Tb": ((159, 1.5, 1.432),),
    "Dy": ((163, 2.5, 2.65), (161, 2.5, 2.51),),
    "Ho": ((165, 3.5, 3.58),),
    "Er": ((167, 3.5, 3.57),),
    "Yb": ((173, 2.5, 2.8),),
    "Lu": ((175, 3.5, 3.49), (176, 7.0, 4.92),),
    "Hf": ((177, 3.5, 3.37), (179, 4.5, 3.79),),
    "Ta": ((181, 3.5, 3.17), (180, 9.0, 4.8),),
    "Re": ((187, 2.5, 1.94), (185, 2.5, 2.07),),
    "Os": ((189, 1.5, 0.86),),
    "Ir": ((193, 1.5, 0.751), (191, 1.5, 0.816),),
    "Au": ((197, 1.5, 0.547),),
    "Hg": ((201, 1.5, 0.387),),
    "Bi": ((209, 4.5, -0.516),),
}
# fmt: on
# the energies (keV) of the Mössbauer lines between a spin of 3/2, whose moment is
# in _MOMENTS, and one of 1/2
_LINES = {"Fe": 14.4129, "Sn": 23.871}
# e Q V / h in MHz of a moment in barn (1e-28 m^2) and a gradient in V/Å^2
_COUPLING = units.ELEMENTARY_CHARGE / units.PLANCK_SI * 1e-28 * 1e20 / 1e6
_LIGHT = 299792458.0  # the speed of light in m/s
# a gradient (V/Å^2) below which its asymmetry is that of the rounding
_NOISE = 1e-3


@dataclass(frozen=True)
class FieldGradients(Result):
    """The electric field gradients at the nuclei, and the splitting of the
    levels of their quadrupole moments.

    Attributes
    ----------
    tensor : numpy.ndarray
        (N, 3, 3) float64 the second derivatives of the electrostatic potential at
        each nucleus in V/Å², without the potential of the nucleus itself,
        symmetric and of trace zero.
    principal : numpy.ndarray
        (N, 3) float64 the principal values V_xx, V_yy and V_zz in V/Å², V_xx the
        smallest and V_zz the largest in size.
    axes : numpy.ndarray
        (N, 3, 3) float64 the principal axes x, y and z of each nucleus, unit
        vectors in rows, right-handed.
    asymmetry : numpy.ndarray
        (N,) float64 the asymmetry (V_xx - V_yy) / V_zz, from 0 to 1; zero where
        V_zz is below 1e-3 V/Å².
    coupling : numpy.ndarray
        (N,) float64 the quadrupole coupling constant C_Q = e Q V_zz / h in MHz; NaN
        for an element without a quadrupole moment.
    splitting : numpy.ndarray
        (N,) float64 the quadrupole splitting of the Mössbauer line in mm/s of iron
        (57Fe, 14.4 keV) and tin (119Sn, 23.9 keV), with the sign of Q V_zz; NaN for
        other elements.
    quadrupole_moments : numpy.ndarray
        (N,) float64 the quadrupole moment Q of each nucleus in barn (1e-28 m²), of
        iron and tin that of the excited state; NaN without one.
    isotopes : tuple of str
        The isotope of each nucleus, such as ``"14N"``; the element alone where its
        moment was given as a number or where it has none.
    """

    tensor: np.ndarray
    principal: np.ndarray
    axes: np.ndarray
    asymmetry: np.ndarray
    coupling: np.ndarray
    splitting: np.ndarray
    quadrupole_moments: np.ndarray
    isotopes: tuple[str, ...]

    def columns(self) -> dict[str, np.ndarray]:
        """``field_gradient``, V_zz in V/Å², ``asymmetry`` and
        ``quadrupole_coupling`` in MHz of each atom."""
        return {
            "field_gradient": self.principal[:, 2],
            "asymmetry": self.asymmetry,
            "quadrupole_coupling": self.coupling,
        }


def _nuclei(elements, isotopes: Mapping[str, str | float] | None) -> tuple:
    """The isotope and the quadrupole moment (barn) of each atom."""
    given = dict(isotopes or {})
    unknown = sorted(set(given) - set(elements))
    if unknown:
        raise InvalidParameter(f"isotopes of {', '.join(unknown)}: no such atoms")
    found = {}
    for element in sorted(set(elements)):
        known = {f"{a}{element}": q for a, _, q in _MOMENTS.get(element, ())}
        value = given.get(element, next(iter(known), None))
        if value is None:
            found[element] = element, math.nan
        elif isinstance(value, str):
            if value not in known:
                raise InvalidParameter(
                    f"isotopes[{element!r}] must be one of {', '.join(known) or 'none'} or "
                    f"a quadrupole moment in barn, not {value!r}"
                )
            found[element] = value, known[value]
        else:
            moment = float(value)
            if not math.isfinite(moment):
                raise InvalidParameter(
                    f"the quadrupole moment of {element} must be finite"
                )
            found[element] = element, moment
    names = tuple(found[e][0] for e in elements)
    return names, np.array([found[e][1] for e in elements], dtype=float)


def _gradients(fixed: Mapping[str, Any]) -> np.ndarray:
    """(N, 3, 3) the gradients at the nuclei of a self-consistent field (the
    state of DFT._fixed_density) in hartree / (e bohr^2)."""
    from mdapy.calculators._dft import ewald, paw

    pseudos = fixed["pseudos"]
    without = sorted({pp.element for pp in pseudos if pp.paw is None})
    if without:
        raise InvalidParameter(
            f"field gradients take PAW datasets, which know the orbitals near the "
            f"nucleus; the pseudopotential of {', '.join(without)} is none. Use PAW "
            "files for all elements, such as those of PSlibrary (kjpaw in their names)"
        )
    cell = np.asarray(fixed["cell"], dtype=float)
    positions = np.asarray(fixed["positions"], dtype=float)
    kinds = np.asarray(fixed["kinds"], dtype=int)
    # of two spins up and down, of spinors the density and the three of the moment
    both = 2 if int(fixed["spins"]) == 2 else 1
    density = np.asarray(fixed["density"], dtype=float)
    density = density.reshape(-1, *density.shape[-3:])[:both].sum(axis=0)
    charges = np.array([pseudos[k].valence for k in kinds], dtype=float)
    total = ewald.field_gradients(cell, positions @ cell, charges)
    total -= plane_waves(density, cell, positions)[1]
    pairs = occupations(fixed)
    for s in np.unique(kinds):
        tensor = dipolar_spheres(paw.onecenter(pseudos[s], False))
        for i in np.flatnonzero(kinds == s):
            total[i] -= np.tensordot(pairs[i][:both].sum(axis=0), tensor, 1)
    return total


def _field_gradients(
    fixed: Mapping[str, Any],
    elements,
    isotopes: Mapping[str, str | float] | None = None,
) -> FieldGradients:
    """The field gradients at the nuclei of a self-consistent field.

    Parameters
    ----------
    fixed : mapping
        The state of DFT._fixed_density.
    elements : sequence of str
        (N,) the element of each atom.
    isotopes : mapping of str to str or float64, optional
        By element the isotope or the quadrupole moment (barn) of its nuclei.
    """
    from mdapy.calculators._dft.calculator import BOHR, HARTREE

    names, moments = _nuclei(elements, isotopes)
    tensor = _gradients(fixed) * HARTREE / BOHR**2
    values, axes = principal(tensor)
    largest = values[:, 2]
    asymmetry = np.zeros(len(tensor))
    clear = np.abs(largest) >= _NOISE
    asymmetry[clear] = (values[clear, 0] - values[clear, 1]) / largest[clear]
    coupling = _COUPLING * moments * largest
    # the speed c h C_Q / (2 E) sqrt(1 + eta^2 / 3) at which the source of a line of
    # the energy E follows the shift of the level, C_Q / (2 E / h) of c
    energies = np.array([_LINES.get(e, math.nan) for e in elements], dtype=float)
    frequency = energies * 1e3 * units.ELEMENTARY_CHARGE / units.PLANCK_SI / 1e6  # MHz
    splitting = coupling * np.sqrt(1 + asymmetry**2 / 3) / (2 * frequency)
    splitting *= _LIGHT * 1e3
    return FieldGradients(
        tensor=tensor,
        principal=values,
        axes=axes,
        asymmetry=asymmetry,
        coupling=coupling,
        splitting=splitting,
        quadrupole_moments=moments,
        isotopes=names,
    )
