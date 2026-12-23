# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The magnetic hyperfine tensors of the nuclei, of the spin Hamiltonian S · A · I,
from the spin density m = n_up - n_down of a PAW field:

    A_ab = K g / (2 S) int m(r) [ (8 pi / 3) delta_ab delta(r) + (3 r_a r_b - delta_ab r^2) / r^5 ] dr,

r from the nucleus, K = (mu_0 / 4 pi) g_e mu_B mu_N, g the g factor of the
nucleus and 2 S = N_up - N_down. The spin density is that of the plane waves
with the augmentation charges, everywhere, plus inside the sphere of the atom
the all-electron less the pseudo one of the partial waves; the contact with
the nucleus is taken over the sphere of Thomson's radius, and the spin
polarization of the frozen core is added to it (core_spin.py)."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy import units
from mdapy.core.result import Result
from mdapy.errors import InvalidParameter

# the g factor of the free electron (its size) and the nuclear magneton in J/T,
# CODATA 2022
_G = 2.00231930436092
_NUCLEAR_MAGNETON = 5.0507837393e-27
# (mu_0 / 4 pi) g_e mu_B mu_N / h in MHz Å^3; mu_0 / 4 pi is 1e-7 T^2 m^3 / J
_COUPLING = (
    1e-7
    * _G
    * units.BOHR_MAGNETON
    * units.ELEMENTARY_CHARGE
    * _NUCLEAR_MAGNETON
    / units.PLANCK_SI
    * 1e30
    / 1e6
)
# the mass number, the spin and the magnetic moment (nuclear magnetons) of the
# natural isotopes with a spin, the most abundant first: N. J. Stone, Table of
# recommended nuclear magnetic dipole moments, INDC(NDS)-0915 (IAEA, 2025)
# fmt: off
_MOMENTS = {
    "H": ((1, 0.5, 2.792847351), (2, 1.0, 0.857438231),),
    "He": ((3, 0.5, -2.12762531),),
    "Li": ((7, 1.5, 3.256407), (6, 1.0, 0.822043),),
    "Be": ((9, 1.5, -1.17743),),
    "B": ((11, 1.5, 2.688378), (10, 3.0, 1.8004636),),
    "C": ((13, 0.5, 0.702369),),
    "N": ((14, 1.0, 0.403573), (15, 0.5, -0.2830569),),
    "O": ((17, 2.5, -1.893543),),
    "F": ((19, 0.5, 2.628321),),
    "Ne": ((21, 1.5, -0.6617),),
    "Na": ((23, 1.5, 2.2175),),
    "Mg": ((25, 2.5, -0.85533),),
    "Al": ((27, 2.5, 3.6407),),
    "Si": ((29, 0.5, -0.555052),),
    "P": ((31, 0.5, 1.130925),),
    "S": ((33, 1.5, 0.64325),),
    "Cl": ((35, 1.5, 0.8217), (37, 1.5, 0.684),),
    "K": ((39, 1.5, 0.39147), (41, 1.5, 0.214872), (40, 4.0, -1.29797),),
    "Ca": ((43, 3.5, -1.31733),),
    "Sc": ((45, 3.5, 4.754),),
    "Ti": ((47, 2.5, -0.7865), (49, 3.5, -1.1014),),
    "V": ((51, 3.5, 5.1315), (50, 6.0, 3.3345),),
    "Cr": ((53, 1.5, -0.4722),),
    "Mn": ((55, 2.5, 3.4467),),
    "Fe": ((57, 0.5, 0.0902),),
    "Co": ((59, 3.5, 4.6151),),
    "Ni": ((61, 1.5, -0.7473),),
    "Cu": ((63, 1.5, 2.22369), (65, 1.5, 2.38199),),
    "Zn": ((67, 2.5, 0.87545),),
    "Ga": ((69, 1.5, 2.01502), (71, 1.5, 2.56033),),
    "Ge": ((73, 4.5, -0.87824),),
    "As": ((75, 1.5, 1.4383),),
    "Se": ((77, 0.5, 0.53356),),
    "Br": ((79, 1.5, 2.1046), (81, 1.5, 2.2686),),
    "Kr": ((83, 4.5, -0.97073),),
    "Rb": ((85, 2.5, 1.35306), (87, 1.5, 2.75129),),
    "Sr": ((87, 4.5, -1.09316),),
    "Y": ((89, 0.5, -0.137298),),
    "Zr": ((91, 2.5, -1.3012),),
    "Nb": ((93, 4.5, 6.1531),),
    "Mo": ((95, 2.5, -0.9097), (97, 2.5, -0.9287),),
    "Ru": ((101, 2.5, -0.7208), (99, 2.5, -0.6431),),
    "Rh": ((103, 0.5, -0.08829),),
    "Pd": ((105, 2.5, -0.638),),
    "Ag": ((107, 0.5, -0.113555), (109, 0.5, -0.130547),),
    "Cd": ((111, 0.5, -0.59485), (113, 0.5, -0.62226),),
    "In": ((115, 4.5, 5.5326), (113, 4.5, 5.5208),),
    "Sn": ((119, 0.5, -1.0459), (117, 0.5, -0.9995), (115, 0.5, -0.9174),),
    "Sb": ((121, 2.5, 3.358), (123, 3.5, 2.5457),),
    "Te": ((125, 0.5, -0.887), (123, 0.5, -0.7358),),
    "I": ((127, 2.5, 2.8087),),
    "Xe": ((129, 0.5, -0.777961), (131, 1.5, 0.691845),),
    "Cs": ((133, 3.5, 2.5778),),
    "Ba": ((137, 1.5, 0.9375), (135, 1.5, 0.8381),),
    "La": ((139, 3.5, 2.7791), (138, 5.0, 3.7084),),
    "Pr": ((141, 2.5, 4.266),),
    "Nd": ((143, 3.5, -1.065), (145, 3.5, -0.656),),
    "Sm": ((147, 3.5, -0.809), (149, 3.5, -0.6677),),
    "Eu": ((153, 2.5, 1.5294), (151, 2.5, 3.4635),),
    "Gd": ((157, 1.5, -0.3398), (155, 1.5, -0.2591),),
    "Tb": ((159, 1.5, 2.009),),
    "Dy": ((163, 2.5, 0.671), (161, 2.5, -0.479),),
    "Ho": ((165, 3.5, 4.16),),
    "Er": ((167, 3.5, -0.5623),),
    "Tm": ((169, 0.5, -0.231),),
    "Yb": ((173, 2.5, -0.678), (171, 0.5, 0.4923),),
    "Lu": ((175, 3.5, 2.2257), (176, 7.0, 3.16),),
    "Hf": ((177, 3.5, 0.791), (179, 4.5, -0.6389),),
    "Ta": ((181, 3.5, 2.357), (180, 9.0, 4.796),),
    "W": ((183, 0.5, 0.11692),),
    "Re": ((187, 2.5, 3.1888), (185, 2.5, 3.157),),
    "Os": ((189, 1.5, 0.6576), (187, 0.5, 0.0639),),
    "Ir": ((193, 1.5, 0.163), (191, 1.5, 0.1502),),
    "Pt": ((195, 0.5, 0.6027),),
    "Au": ((197, 1.5, 0.1452),),
    "Hg": ((199, 0.5, 0.5059), (201, 1.5, -0.5602),),
    "Tl": ((205, 0.5, 1.632), (203, 0.5, 1.616),),
    "Pb": ((207, 0.5, 0.5906),),
    "Bi": ((209, 4.5, 4.092),),
}
# fmt: on


@dataclass(frozen=True)
class HyperfineTensors(Result):
    """The hyperfine tensors of the nuclei, of the spin Hamiltonian S · A · I.

    Attributes
    ----------
    tensor : numpy.ndarray
        (N, 3, 3) float64 the tensor A of each nucleus in MHz, symmetric:
        ``isotropic`` on the diagonal plus ``dipolar``.
    isotropic : numpy.ndarray
        (N,) float64 the Fermi contact, a third of the trace of A, in MHz,
        with that of the core.
    core : numpy.ndarray
        (N,) float64 the part of ``isotropic`` of the spin polarization of the
        core electrons, in MHz; zero without core electrons.
    dipolar : numpy.ndarray
        (N, 3, 3) float64 the dipolar part in MHz, of trace zero.
    principal : numpy.ndarray
        (N, 3) float64 the principal values of A in MHz along x, y and z, z
        that farthest from ``isotropic`` and x the nearest to it.
    axes : numpy.ndarray
        (N, 3, 3) float64 the principal axes x, y and z of each nucleus, unit
        vectors in rows, right-handed.
    g_factors : numpy.ndarray
        (N,) float64 the g factor of each nucleus.
    isotopes : tuple of str
        The isotope of each nucleus, such as ``"13C"``; the element alone where
        its g factor was given as a number.
    spin : float64
        The spin S, half the difference of the electrons of the two spins.
    """

    tensor: np.ndarray
    isotropic: np.ndarray
    core: np.ndarray
    dipolar: np.ndarray
    principal: np.ndarray
    axes: np.ndarray
    g_factors: np.ndarray
    isotopes: tuple[str, ...]
    spin: float

    def columns(self) -> dict[str, np.ndarray]:
        """``hyperfine_iso`` and the principal values ``hyperfine_x``,
        ``hyperfine_y`` and ``hyperfine_z`` of each atom in MHz."""
        return {
            "hyperfine_iso": self.isotropic,
            **{f"hyperfine_{a}": self.principal[:, i] for i, a in enumerate("xyz")},
        }


def _nuclei(elements, isotopes: Mapping[str, str | float] | None) -> tuple:
    """The isotope and the g factor of each atom."""
    given = dict(isotopes or {})
    unknown = sorted(set(given) - set(elements))
    if unknown:
        raise InvalidParameter(f"isotopes of {', '.join(unknown)}: no such atoms")
    found = {}
    for element in sorted(set(elements)):
        known = {f"{a}{element}": mu / s for a, s, mu in _MOMENTS.get(element, ())}
        value = given.get(element, next(iter(known), None))
        if value is None:
            raise InvalidParameter(
                f"no isotope of {element} with a spin is known here: give the g factor "
                f"of its nucleus, isotopes={{{element!r}: g}}"
            )
        if isinstance(value, str):
            if value not in known:
                raise InvalidParameter(
                    f"isotopes[{element!r}] must be one of {', '.join(known) or 'none'} or "
                    f"a g factor, not {value!r}"
                )
            found[element] = value, known[value]
        else:
            g = float(value)
            if not math.isfinite(g):
                raise InvalidParameter(f"the g factor of {element} must be finite")
            found[element] = element, g
    names = tuple(found[e][0] for e in elements)
    return names, np.array([found[e][1] for e in elements], dtype=float)


def _moment(fixed: Mapping[str, Any]) -> float:
    """N_up - N_down of a self-consistent field (the state of
    DFT._fixed_density); InvalidParameter for a field that has no hyperfine
    tensors here."""
    if int(fixed["spins"]) != 2:
        raise InvalidParameter(
            "hyperfine tensors take collinear spins: DFT(magmoms=...) of numbers or "
            "DFT(total_magnetization=...), without spin_orbit"
        )
    without = sorted({pp.element for pp in fixed["pseudos"] if pp.paw is None})
    if without:
        raise InvalidParameter(
            f"hyperfine tensors take PAW datasets, which know the orbitals at the "
            f"nucleus; the pseudopotential of {', '.join(without)} is none"
        )
    rho = np.asarray(fixed["density"])
    moment = float((rho[0] - rho[1]).mean() * abs(np.linalg.det(fixed["cell"])))
    if abs(moment) < 0.5:
        raise InvalidParameter(
            f"the cell has {moment:.3f} unpaired electrons: hyperfine tensors need a spin "
            "of 1/2 or more"
        )
    return moment


def _plane_waves(spin_density, cell, positions) -> tuple[np.ndarray, np.ndarray]:
    """The value (N,) and the integral (N, 3, 3) with (3 r_a r_b - delta_ab r^2)
    / r^5 at positions (fractional) of a periodic density on a grid, the
    integral over all the images without the term of G = 0: -4 pi (G_a G_b /
    G^2 - delta_ab / 3) m(G)."""
    shape = spin_density.shape
    counts = [np.fft.fftfreq(n, 1 / n) for n in shape]
    phases = [
        np.exp(2j * math.pi * np.outer(c, positions[:, i]))
        for i, c in enumerate(counts)
    ]
    reciprocal = 2 * math.pi * np.linalg.inv(cell).T
    g = [
        sum(
            c.reshape([-1 if i == j else 1 for j in range(3)]) * reciprocal[i, a]
            for i, c in enumerate(counts)
        )
        for a in range(3)
    ]
    square = g[0] ** 2 + g[1] ** 2 + g[2] ** 2
    square[0, 0, 0] = 1.0
    transform = np.fft.fftn(spin_density) / spin_density.size

    def at_nuclei(field: np.ndarray) -> np.ndarray:
        rows = field.reshape(-1, shape[2]) @ phases[2]  # (n0 n1, N)
        rows = np.einsum("abn,bn->an", rows.reshape(shape[0], shape[1], -1), phases[1])
        return np.einsum("an,an->n", rows, phases[0]).real

    tensor = np.empty((len(positions), 3, 3))
    scaled = -4 * math.pi * transform / square
    for a in range(3):
        for b in range(a, 3):
            part = g[a] * g[b] - (square / 3 if a == b else 0.0)
            if a == b:
                part[0, 0, 0] = 0.0
            tensor[:, a, b] = tensor[:, b, a] = at_nuclei(scaled * part)
    return at_nuclei(transform), tensor


def _occupations(fixed: Mapping[str, Any]) -> list[np.ndarray]:
    """(2, pairs) of each atom, the occupations of the pairs of its PAW
    projector functions; with DFT+U those after the rows of its orbital."""
    becsum = np.asarray(fixed["becsum"], dtype=float)
    pseudos, hubbard = fixed["pseudos"], fixed.get("hubbard") or {}
    out, at = [], 0
    for s in (int(k) for k in fixed["kinds"]):
        pp = pseudos[s]
        width = sum(2 * p.angular + 1 for p in pp.projectors)
        if s in hubbard:
            label = str(hubbard[s][0]).lower()
            first = next(o for o in pp.orbitals if o.label.lower() == label)
            orbital = 2 * first.angular + 1
            at += orbital * (width + orbital) - orbital * (orbital - 1) // 2
        count = width * (width + 1) // 2
        out.append(becsum[:, at : at + count])
        at += count
    return out


def _spheres(pp, data: dict, contact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What each pair of projector functions of a species adds inside its
    sphere, the all-electron less the pseudo density: (P,) to the density at the
    nucleus, contact the weights of contact_weights, and (P, 3, 3) to the
    dipolar integral."""
    from mdapy.calculators._dft import angular, radial

    r, coef, pair = data["r"], data["coef"], data["pair"]
    ae, ps = data["ae"], data["ps"]
    spherical = (ae / (r * r)) @ contact - ps[:, 0, 0] / r[0] ** 2
    value = coef[:, 0] * spherical[pair] / math.sqrt(4 * math.pi)
    tensor = np.zeros((len(pair), 3, 3))
    if data["lmax_rho"] >= 2:
        w = radial.simpson_weights(data["rab"]) / r**3
        integral = (ae - ps[:, 2]) @ w
        # 3 r_a r_b / r^2 - delta_ab = sum_M Y_2M int 3 r_a r_b / r^2 Y_2M, and
        # r_a / r = sqrt(4 pi / 3) Y_1a
        p = [angular.index(1, 1), angular.index(1, -1), angular.index(1, 0)]
        gaunt = 4 * math.pi * angular.gaunt(1)[np.ix_(p, p, range(4, 9))]
        tensor = np.einsum("p,pm,abm->pab", integral[pair], coef[:, 4:9], gaunt)
    return value, tensor


def _principal(tensors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The principal values (N, 3) and axes (N, 3, 3) in rows of symmetric
    tensors, ordered by their distance from a third of the trace."""
    values, vectors = np.linalg.eigh(tensors)
    mean = values.mean(axis=1, keepdims=True)
    order = np.argsort(np.abs(values - mean), axis=1, kind="stable")
    axes = np.take_along_axis(np.swapaxes(vectors, 1, 2), order[..., None], axis=1)
    axes[np.linalg.det(axes) < 0, 0] *= -1
    return np.take_along_axis(values, order, axis=1), axes


def _hyperfine(
    fixed: Mapping[str, Any],
    elements,
    functional: str,
    isotopes: Mapping[str, str | float] | None = None,
) -> HyperfineTensors:
    """The hyperfine tensors of the nuclei of a self-consistent field.

    Parameters
    ----------
    fixed : mapping
        The state of DFT._fixed_density.
    elements : sequence of str
        (N,) the element of each atom.
    functional : str
        The functional of the field, in whose potential the core polarizes.
    isotopes : mapping of str to str or float64, optional
        By element the isotope or the g factor of its nuclei.
    """
    from mdapy.calculators._dft import paw
    from mdapy.calculators._dft.calculator import BOHR
    from mdapy.calculators._dft.core_spin import CoreSpin
    from mdapy.elements import atomic_numbers

    if functional == "r2scan":
        raise InvalidParameter(
            "the hyperfine tensors take no r2scan yet: the core polarizes in the "
            "potential of a functional of the density and its gradient, such as PBE "
            "or HSE06"
        )
    moment = _moment(fixed)
    names, g = _nuclei(elements, isotopes)
    rho = np.asarray(fixed["density"], dtype=float)
    kinds = np.asarray(fixed["kinds"], dtype=int)
    density, dipolar = _plane_waves(
        rho[0] - rho[1],
        np.asarray(fixed["cell"], dtype=float),
        np.asarray(fixed["positions"], dtype=float),
    )
    core = np.zeros(len(kinds))
    occupations = _occupations(fixed)
    for s in np.unique(kinds):
        pp = fixed["pseudos"][s]
        data = paw.onecenter(pp, False)
        atoms = np.flatnonzero(kinds == s)
        z = int(atomic_numbers([pp.element])[0])
        try:
            inner = CoreSpin(pp, data, z, functional)
        except ValueError as error:
            raise InvalidParameter(f"{pp.element}: {error}") from None
        value, tensor = _spheres(pp, data, inner.contact)
        becsum = np.stack([occupations[i] for i in atoms])
        spin = becsum[:, 0] - becsum[:, 1]
        density[atoms] += spin @ value
        dipolar[atoms] += np.tensordot(spin, tensor, 1)
        core[atoms] = inner.spin_density(becsum) @ inner.contact
    scale = _COUPLING / BOHR**3 / moment * g
    contact = 8 * math.pi / 3 * scale
    isotropic = contact * (density + core)
    dipolar = scale[:, None, None] * dipolar
    total = isotropic[:, None, None] * np.eye(3) + dipolar
    principal, axes = _principal(total)
    return HyperfineTensors(
        tensor=total,
        isotropic=isotropic,
        core=contact * core,
        dipolar=dipolar,
        principal=principal,
        axes=axes,
        g_factors=g,
        isotopes=names,
        spin=0.5 * abs(moment),
    )
