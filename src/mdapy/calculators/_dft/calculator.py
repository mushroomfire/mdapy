# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""MDAPY's plane-wave DFT as a calculator: energies, forces and virials of
periodic cells from norm-conserving, ultrasoft or PAW pseudopotentials on a
GPU."""

import copy
import hashlib
import inspect
import json
import math
import os
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mdapy import units
from mdapy.calculators._base import WITHOUT_VIRIAL, Calculator, CalculatorResult
from mdapy.calculators._dft import loader
from mdapy.core._together import together
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty

HARTREE = 27.211386245988  # eV, CODATA 2018
BOHR = 0.529177210903  # Å, CODATA 2018

# The settings of scf.run with a default, by their units: those in hartree or
# bohr, with the factor to eV or Å, and those without, so that the record of a
# computation gives every one in MDAPY's units (a test holds every setting to
# one of the two)
SCF_UNITS = {
    "sigma": HARTREE,
    "kerker": 1.0 / BOHR,
    "energy_tolerance": HARTREE,
    "density_tolerance": HARTREE,
    "magnetic_kerker": 1.0 / BOHR,
    "first_tolerance": HARTREE,
    "hold": HARTREE,
    "dielectric_tolerance": HARTREE,
}
# hartree: the residual of the bands of the first step of a computation from a
# ground state of a file, as the SCF takes it from the state of the one before
_STARTED_TOLERANCE = 1e-4

SCF_WITHOUT_UNITS = frozenset({
    "kgrid", "offset", "smearing", "beta", "minimum", "history", "metric_weight",
    "max_iterations", "davidson_iterations", "davidson_basis", "seed", "magnetic_beta",
    "stress", "correct_forces", "atomic_start", "kpoint_threads", "conditioning",
    "output_energies", "adaptive_damping", "first_held", "preconditioner", "precision",
    "kernels", "hold_steps", "kinetic", "exchange_each_step", "dielectric", "spin_orbit",
    "bands_on_host", "charge", "spiral_centred", "follow", "keep_exchange", "velocities",
})  # fmt: skip

# Bohr magnetons of absolute magnetization for each atom started with a
# moment, below which the moments of a computation count as lost
_LOST_MOMENT = 0.05

# the settings that may differ between two computations of one state: how the
# field is solved, and what follows from the cell or is measured in it
_SAME_STATE = frozenset({
    "bands", "moment_radius", "tolerance", "max_iterations", "mixing", "magnetic_mixing",
    "kerker", "preconditioner", "seed", "restart", "symmetry", "hirshfeld", "bader", "hessian",
    "basis_correction", "rescue", "precision", "kernels", "bands_on_host",
})  # fmt: skip

# the entries of last of the whole cell that go into the info of a result,
# each where it was computed
_OF_THE_CELL = (
    "charge",
    "fermi",
    "fermi_levels",
    "magnetization",
    "absolute_magnetization",
    "constraint_energy",
    "hubbard_energy",
    "exchange_energy",
    "dipole",
)

# the moments of the atoms within this of their targets (Bohr magnetons) end
# the steps of their multipliers, at most this many
_CONSTRAINT_TOLERANCE = 1e-4
_CONSTRAINT_STEPS = 50
# the relaxation of the moments: its largest field at the end (eV per Bohr
# magneton), its steps, its step along the fields (Bohr magnetons squared per
# eV) and its penalty (eV per Bohr magneton squared)
# the relaxation of the moments: the largest field at its end (eV per Bohr
# magneton), the held fields at most, the first strength of the hold and its
# bounds (eV per Bohr magneton squared); the held fields' tolerances a hundred
# times tighter once the largest field is below _RELAX_TIGHT
_RELAX_TOLERANCE = 2e-3
_RELAX_STEPS = 40
_RELAX_STRENGTH = (1.0, 0.01, 8.0)
_RELAX_TIGHT = 0.05

# Å, the least vacuum of the dipole correction: the density of a surface
# reaches a few Å into it, and the jump of the sawtooth must find none
_LEAST_VACUUM = 5.0

# Å, the least empty space along a vector of the box that is not periodic: the
# density of an atom ends 3 to 5 Å from it, so that those of the images do not meet
_LEAST_OPEN = 10.0

# the residual norm (hartree) of every band of a pass at a fixed density: the
# error of an eigenvalue is its square over the gap to the bands not solved
_BAND_TOLERANCE = 1e-6

# the bytes that the bands of the k-points solved together take in the pass of
# the first order of spin-orbit coupling
_FIRST_ORDER_MEMORY = 4.0e9
# the electrons in the highest band of spinors above which it warns: 3e-3 left
# 8e-8 hartree of first order in a cell without moments, 1e-7 less than 1e-10
_FIRST_ORDER_OCCUPATION = 1e-4

# of the response to displacements: the residual norm (hartree) of the bands
# it starts from, whose errors enter the dynamical matrix to first order, and
# the root mean square of the change of its potential (hartree), which
# leaves 2e-8 hartree/bohr^2 in the matrix
_PHONON_BANDS = 1e-8
_PHONON_TOLERANCE = 1e-8
# the steps its mixing keeps (PhononOptions::history), and the bytes they may
# take on the host for the perturbations solved together
_PHONON_HISTORY = 30
_PHONON_HISTORY_MEMORY = 8.0e9

# eV: the Hartree energy of the change of the density to which a field is
# converged before a response is taken at it. The error of the density enters
# a response to first order and the energy to second. The matrix of two atoms
# off their sites (ultrasoft, 7 eV/Å²), the mean of its rows taken away, was
# wrong by 0.05 eV/Å² for iron and 0.24 for cobalt at 1e-6 eV, the default of
# tolerance, by 0.04 for cobalt at 1e-8, and by 3e-5 at most at 1e-12. Of it
# phonons() keeps 4e-4: it takes the block of an atom with itself from the others
_RESPONSE_TOLERANCE = 1e-12

# phonons warn above this weight of the response where a density crosses zero,
# eV/Å²: for O2 at 544 eV 34 to 51 with ecutrho of four times encut, the matrix
# off by 1 to 5 eV/Å², 1.1 to 1.2 of six, off by 0.07 to 0.3, 0.002 of eight and
# 0 of twelve, off by less than 0.004; 0 for iron
_CROSSING_WARN = 0.05
# above this sum over the atoms of the second derivatives in eV/Å², which
# should be zero, hessian warns
_HESSIAN_SHIFT_WARN = 0.5

# what a field of HSE06 that does not converge can do about it
_HYBRID_HINT = (
    ". HSE06 takes up to three times max_iterations steps, many for metals with few "
    "k-points and degenerate levels partly filled: raise max_iterations, or tolerance "
    "where it is under the noise of the energy (5e-8 eV, or 2e-9 hartree, for an ion "
    "in vacuum), which cannot be reached"
)
# the largest occupation left in the highest band (with an electron temperature
# a heat capacity within 0.3 % of that of all the bands, the chemical
# potential within 0.5 meV, for free electrons up to 10 eV), the fields with
# more bands at most, and k_B T in eV above which it warns and is refused
_TOP_OCCUPATION = 1e-5
# k_B T in eV from which the electrons above the bands are added as a free gas
# (free_gas.py), below 1 meV an atom there, and those between which the bands
# then end earlier, at _HOT_TOP_OCCUPATION from the second on: choices by the
# temperature alone, the last one gradual, as a step would show in a Hugoniot
_GAS_FROM = 3.0
_HOT_CUT, _HOT_CUT_TO = 10.0, 20.0
_HOT_TOP_OCCUPATION = 1e-4
# the overlap of two cores, 1 - d / (r_i + r_j), above which it warns
_CORE_OVERLAP = 0.35
_HOT_TRIES = 6
# more bands are taken where the electrons that belong above them, which lower the
# free energy by sigma each or some times that, are worth more than this, eV an atom; those of
# an atom above which the state may be another; and the occupation of the highest
# band that stands for both where the bands above are not looked for
_BANDS_ENERGY = 1e-6
_OTHER_STATE = 1e-3
_FEW_BANDS_WARN = 1e-3
_HOT_WARN = 5.0
_HOT_MOST = 30.0
# the step in ln(encut) of the central difference for the Pulay stress: at half
# of it the few plane waves that come and go in a small cell show, at twice it
# the curvature of the energy with the cutoff
_BASIS_STEP = 0.025
# the states of free electrons of one spin below an energy E above the bottom
# of their band in a volume V: _FREE_STATES V E^(3/2), in 1/(Å³ eV^(3/2))
_FREE_STATES = (2.0 / (HARTREE * BOHR**2)) ** 1.5 / (6.0 * math.pi**2)

_SMEARINGS = (
    "fixed",
    "gaussian",
    "fermi-dirac",
    "methfessel-paxton",
    "marzari-vanderbilt",
)


def _electron_sigma(temperature: Any, thermal: bool = False) -> float:
    """k_B T in eV of an electron temperature in K: InvalidParameter if it is
    not positive or above _HOT_MOST, a warning above _HOT_WARN. thermal: the
    functional depends on the temperature."""
    if (
        isinstance(temperature, (bool, str))
        or np.ndim(temperature) != 0
        or not (math.isfinite(temperature) and temperature > 0)
    ):
        raise InvalidParameter(
            f"electron_temperature must be positive, in K, not {temperature!r}"
        )
    kt = units.BOLTZMANN * float(temperature)
    if kt > _HOT_MOST:
        raise InvalidParameter(
            f"electron_temperature is at most {_HOT_MOST / units.BOLTZMANN:.0f} K, "
            f"k_B T of {_HOT_MOST:g} eV, not {float(temperature):g} K: the frozen "
            "cores of the pseudopotentials"
            + (
                ""
                if thermal
                else " and the exchange and correlation of the ground state"
            )
            + " do not hold there"
        )
    if kt > _HOT_WARN:
        warnings.warn(
            f"an electron temperature of {float(temperature):g} K, k_B T above "
            f"{_HOT_WARN:g} eV: the frozen cores of the pseudopotentials"
            + (
                " and their projectors"
                if thermal
                else ", their projectors and the "
                "exchange and correlation of the ground state"
            )
            + " are outside the range they were tested in",
            stacklevel=3,
        )
    return kt


def _possible(r, moments, electrons: float) -> bool:
    """Whether a density can have the absolute magnetization of the field r: no
    more than its electrons."""
    return (
        moments is None
        or float(r.get("absolute_magnetization", 0.0)) <= 1.01 * electrons
    )


def _too_few(r, sigma: float, atoms: int) -> tuple[bool, bool]:
    """Whether more bands would change the energy of the field r of a smearing
    of sigma eV, and whether by so many electrons that its state may be
    another: by the electrons that the bands above its highest would hold, or,
    where they were not looked for, by those in its highest. Of a field that
    did not converge only so many are a reason for more bands."""
    above = float(r["electrons_above"])
    if math.isnan(above):
        return r["converged"] and float(r["top_occupation"]) > _FEW_BANDS_WARN, False
    other = above > _OTHER_STATE * atoms
    return other or (r["converged"] and above * sigma > _BANDS_ENERGY * atoms), other


def _relaxes(r, options) -> bool:
    """Whether the moments of the field r may be relaxed: those of collinear
    spins, some not zero, that nothing else holds."""
    moments = options["magmoms"]
    return (
        r["spins"] == 2
        and "constraint" not in options
        and "total_magnetization" not in options
        and moments is not None
        and bool(np.any(np.asarray(moments) != 0))
    )


def _electrons(pseudos, kinds, charge: float) -> float:
    """The electrons of a cell of the charge given, in e: the valence of its
    atoms less the charge; InvalidParameter if the charge leaves none."""
    electrons = float(sum(pseudos[k].valence for k in kinds)) - charge
    if not electrons > 0:
        raise InvalidParameter(
            f"charge = {charge:g} leaves no electrons: the atoms have "
            f"{electrons + charge:g} valence electrons"
        )
    return electrons


def _hot_bands(electrons: float, volume: float, reach: float) -> int:
    """The first count of bands, each of two electrons, for hot electrons in a
    cell of volume Å³: the states of free electrons from the bottom of a band
    that the electrons fill to reach eV above them, and two."""
    states = _FREE_STATES * volume
    depth = (0.5 * electrons / states) ** (2.0 / 3.0)
    return math.ceil(states * (depth + reach) ** 1.5) + 2


def _core_overlap(
    system: System, kinds: Sequence[int], radii: Sequence[float]
) -> tuple[float, tuple[int, int, float] | None]:
    """How deep the cores of two atoms overlap at most, 1 - d / (r_i + r_j) of
    their distance d and the radii in Å of their kinds, 0 where none do; and
    the two atoms with their distance in Å, or None."""
    from mdapy.neighbor import NeighborList

    reach = 2.0 * max(radii)
    if not reach > 0.0:
        return 0.0, None
    pairs = NeighborList.build(system, reach)
    if not len(pairs):
        return 0.0, None
    each = np.asarray(radii, dtype=float)[np.asarray(kinds)]
    both = each[pairs.i] + each[pairs.j]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(both > 0.0, 1.0 - pairs.distances / both, 0.0)
    k = int(np.argmax(depth))
    if not depth[k] > 0.0:
        return 0.0, None
    return float(depth[k]), (
        int(pairs.i[k]), int(pairs.j[k]), float(pairs.distances[k])
    )  # fmt: skip


def _more_hot_bands(
    bands: int,
    eigenvalues: np.ndarray,
    fermi: float,
    volume: float,
    reach: float,
) -> int:
    """More bands than those of a field with too much in its highest:
    eigenvalues (..., bands) and the Fermi level in eV, the volume in Å³. The
    states of free electrons between the lowest energy of the highest band and
    reach eV above the Fermi level, were all the bands of the field free, which
    counts them from above, a tenth more; at least a twentieth of the bands,
    and two."""
    states = _FREE_STATES * volume
    missing = fermi + reach - float(np.min(eigenvalues[..., -1]))
    depth = (bands / states) ** (2.0 / 3.0)
    more = states * ((depth + max(missing, 0.0)) ** 1.5 - depth**1.5)
    return bands + max(math.ceil(1.1 * more), math.ceil(0.05 * bands), 2)


def _find_pseudopotential(folder: Path, element: str) -> Path:
    """The UPF of an element in a folder: {element}.upf, or the one file
    {element}_*.upf, {element}.*.upf or {element}-*.upf, the element and the
    extension in either case (GBRV writes ni_pbe_v1.4.uspp.F.UPF, PseudoDojo
    Au-sp_r.upf)."""
    for name in (f"{element}.upf", f"{element}.UPF"):
        if (folder / name).is_file():
            return folder / name
    low = element.lower()
    found = sorted(
        p
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".upf"
        and p.name.lower().startswith((low + "_", low + ".", low + "-"))
    )
    if len(found) != 1:
        what = "none" if not found else ", ".join(p.name for p in found)
        raise InvalidParameter(
            f"one pseudopotential of {element} in {folder} is needed, found {what}; "
            "give them by element"
        )
    return found[0]


def _description(elements, species, mesh, setup) -> str:
    """The line of a computation in the log: its atoms, k-points, bands and
    grid."""
    formula = " ".join(f"{e} {elements.count(e)}" for e in species)
    text = (
        f"{len(elements)} atoms, {formula}; mesh {' '.join(map(str, mesh))}, "
        f"{setup['kpoints']} k-points, {setup['operations']} operations, "
        f"{setup['bands']} bands, grid {' '.join(map(str, setup['grid']))}"
    )
    if tuple(setup["smooth_grid"]) != tuple(setup["grid"]):
        text += f", bands on {' '.join(map(str, setup['smooth_grid']))}"
    if setup["spins"] == 2:
        text += ", collinear spins"
    elif setup["spins"] == 4:
        text += ", noncollinear spins"
    if setup["gamma"]:
        text += ", real bands at Gamma"
    return text


def _with_images(system: System, name: str = "DFT") -> System:
    """The system in a box periodic along a, b and c, as plane waves need it. Along
    a vector that was not periodic the atoms must leave at least 10 Å empty."""
    box = system.box
    if box.pbc.all():
        return system
    fractional = box.to_fractional(system["positions"])
    heights = 1.0 / np.linalg.norm(np.linalg.inv(box.matrix), axis=0)
    for axis in np.flatnonzero(~box.pbc):
        along = fractional[:, axis]
        empty = float(heights[axis] * (1.0 - np.ptp(along)))
        if empty < _LEAST_OPEN:
            raise InvalidParameter(
                f"{name} repeats the box along {'abc'[axis]} although it is not periodic, "
                f"and the atoms leave {max(empty, 0.0):.1f} Å empty there, less than the "
                f"{_LEAST_OPEN:g} Å that keep the images apart: make the box higher"
            )
    return system.with_box(Box(box.matrix, origin=box.origin))


class DFT(Calculator):
    """Energies, forces and virials from Kohn-Sham density functional theory
    in plane waves, computed by MDAPY on a GPU (the module ``_dft`` of the
    package ``mdapy-cuda12`` with NVIDIA's cuBLAS, cuFFT and cuSOLVER, or of
    ``mdapy-rocm6``), for periodic cells.

    Parameters
    ----------
    encut : float64
        The kinetic energy cutoff of the plane waves in eV, as VASP's ENCUT.
    ecutrho : float64, optional
        The cutoff of the density in eV, as QE's ecutrho. Default 4 encut,
        8 encut with ultrasoft or PAW pseudopotentials, whose augmentation charges
        need more.
    pseudopotentials : mapping or str or path-like, optional
        Norm-conserving, ultrasoft or PAW pseudopotentials in UPF, or local
        ones in UPF or psp8, by element; or a folder that holds
        ``{element}.upf`` or one ``{element}_*.upf`` of each element. Default
        the environment variable ``MDAPY_PSEUDO_DIR``.
    kpoints : sequence of int32, optional
        A Gamma-centered mesh of k-points, three numbers. Default from
        ``kspacing``.
    kspacing : float64, optional
        The largest spacing of the mesh of k-points in 1/Å, 2 pi included,
        as VASP's KSPACING. Default 0.25.
    smearing : str, optional
        ``"gaussian"`` (default), ``"fermi-dirac"``, ``"methfessel-paxton"``
        (first order; not with ``"hse"``), ``"marzari-vanderbilt"``, or
        ``"fixed"`` for insulators.
    sigma : float64, optional
        The width of the smearing in eV. Default 0.1.
    electron_temperature : float64, optional
        The temperature of the electrons in K, far above that of the ions as
        a laser pulse leaves them: Fermi-Dirac occupations of the width k_B T
        (``smearing`` and ``sigma`` are then set, and given only as these),
        and, without ``bands``, as many bands as leave at most 1e-5 of a full
        band in the highest, more solved until they do; from 116 045 to
        232 090 K (k_B T of 10 to 20 eV) this rises to 1e-4, and stays there,
        but with PAW datasets, which keep 1e-5.
        At most 348 136 K (30 eV). The energy, the forces and the virial are
        those of the free energy of the electrons at this temperature; from
        34 814 K (3 eV) the electrons above the bands are added to the energy,
        the entropy and the virial as a free electron gas
        (``last["free_gas"]``). Default None.
    charge : float64, optional
        The charge of the cell in elementary charges, positive with electrons
        removed: the cell holds the valence electrons of its atoms less the
        charge, which need not be a whole number, and a uniform background
        of the opposite charge makes it neutral. The energy is that of the
        ions, the electrons and the background, without a correction for the
        size of the cell; the forces and the virial are its derivatives at
        this charge. Not with ``dipole_correction``. Default 0.
    magmoms : mapping or sequence of float64, optional
        The first magnetic moments in Bohr magnetons, by element or one per
        atom; with them the spins are collinear. The magnetization stays
        theirs for the first steps of a computation from the free atoms,
        until the total density has settled (``last["held_steps"]``).
        Default none: no spin.
    total_magnetization : float64, optional
        The magnetic moment M of the cell in Bohr magnetons, held: collinear
        spins with (N + M) / 2 of the N electrons of spin up and (N - M) / 2
        of spin down (N those of the cell, with ``charge`` the valence of
        its atoms less the charge), each spin with its own Fermi level under the same
        smearing (``last["fermi_levels"]``); with ``smearing="fixed"`` both
        counts must be whole, and each spin fills its own bands. ``magmoms``
        still give the first moments; without them the moment starts spread
        evenly over the atoms. A moment of zero is two collinear spins with
        as many electrons each (first moments of opposite signs can then
        break the symmetry of the spins).
        The energy, the forces and the virial are
        those of the free energy at this moment. Not with noncollinear
        ``magmoms``, ``spin_orbit``, ``spin_spiral``, ``constrain_moments``
        or ``relax_moments``. Default None: the moment is free, one Fermi
        level.
    excitation : mapping of (str, int32) to float64, optional
        An excited state: orbitals of the ground state, each with the change
        of its occupation, such as ``{("down", 0): -1, ("down", 1): 1}`` for
        an electron of spin down taken from the highest occupied band to the
        lowest empty one. An orbital is a spin, ``"up"`` or ``"down"``, and
        the place of its band counted from the highest occupied one of that
        spin, 0, the bands above it 1, 2, ... and those below -1, -2, ...
        The changes add up to zero and leave every occupation between 0 and
        1. The bands that hold them are followed by their overlap; the other
        electrons fill the lowest of the other bands. The energy, the forces
        and the virial are those of the excited state. With
        ``smearing="fixed"``, ``total_magnetization`` (of the ground state)
        and ``kpoints=(1, 1, 1)``, without symmetry; not with
        ``basis_correction=True``. Default None: the ground state.
    hubbard : mapping of str to (str, float64), optional
        DFT+U of Dudarev: for an element the label of one of the
        pseudo-orbitals of its file (such as ``"3d"``) and U in eV, on
        Quantum ESPRESSO's atomic projectors (the pseudo-orbitals, not
        orthogonalized, and normalized where their norm in the file is off one
        by more than 1e-6). U belongs to its projectors: values
        fitted with those of other codes, such as the spheres of VASP's PAW,
        do not carry over. With ultrasoft and PAW pseudopotentials the
        projectors are S phi, as Quantum ESPRESSO's. Default none.
    spin_orbit : bool, optional
        Spin-orbit coupling: the bands are spinors and the projectors of the
        fully relativistic pseudopotentials act through the states of total
        angular momentum j = l +- 1/2. Without magmoms the magnetization is
        held at zero (a nonmagnetic crystal, its bands in Kramers pairs);
        with them, numbers along z or vectors, it follows the moments, whose
        direction then matters. Norm-conserving, ultrasoft or PAW
        pseudopotentials, fully relativistic for the heavy elements
        (scalar-relativistic ones act alike on both spins); of ultrasoft and
        PAW ones the augmentation acts through the states of j too, as
        Quantum ESPRESSO's. Without it fully relativistic norm-conserving ones
        act through their scalar-relativistic average, as Quantum ESPRESSO's
        average_pp takes them; ultrasoft and PAW ones then take their
        scalar-relativistic files. DFT+U takes it with norm-conserving
        pseudopotentials only. Default False.
    spin_spiral : sequence of float64, optional
        The wave vector q of a spin spiral, three fractions of the reciprocal
        lattice vectors of the cell, by the generalized Bloch theorem: the
        moments of the atoms of the cell are ``magmoms``, vectors, and those
        of the cell at R are turned by 2π q · R about z, the cone angle of
        each its angle with z. The bands are spinors, the spin up on the
        plane waves k - q/2 + G and the spin down on k + q/2 + G, so that a
        spiral of any q costs the cell alone. Norm-conserving
        pseudopotentials, without spin-orbit coupling, DFT+U, ``"r2scan"``,
        ``"hse"``, symmetry, ``constrain_moments`` or ``relax_moments``; the
        electronic structure, phonons and the dielectric response of a
        spiral are not computed. Default None.
    functional : str, optional
        ``"pbe"``, ``"pbe_pw"`` (PBE on the PW92 correlation of the paper, as
        Quantum ESPRESSO's PBE), ``"pbesol"``, ``"pbesol_pw"`` (likewise),
        ``"lda_pw"``, ``"lda_pw_mod"``, ``"r2scan"`` (the meta-GGA, on
        norm-conserving pseudopotentials or PAW datasets of another
        functional, not on ultrasoft ones, and collinear spins), ``"hse"``
        (the hybrid HSE06, at Γ or on a mesh of k-points, the irreducible
        ones with symmetry; of spinors, every k-point of the mesh) or, for
        electrons at an ``electron_temperature``, which they need,
        ``"lda_gdsmfb"`` (the free energy of the uniform electron gas at that
        temperature) or ``"kdt16"`` (its GGA, PBE of cold electrons, without
        spin), both on norm-conserving or ultrasoft pseudopotentials. Default
        that of the pseudopotentials as Quantum ESPRESSO takes it:
        ``"pbe_pw"``, ``"pbesol_pw"`` or ``"lda_pw"``.
    tolerance : float64, optional
        The self-consistent field stops when the energy changes by less than
        this between two steps and the Hartree energy of the change of the
        density is below it, in eV per cell. Default 1e-6.
    max_iterations : int32, optional
        The steps of the self-consistent field before it fails. Default 100.
    mixing : float64, optional
        The share of the residual of the density taken at each step. Default
        0.7 without spin, as Quantum ESPRESSO, and 0.4 with it: of the
        magnetic cells of the robustness study, iron packed at random as a
        liquid converges in 69 steps where 0.7 does not in 100, iron with a
        vacancy in 23 against 45.
    magnetic_mixing : float64, optional
        With spin, the share of the residual of the magnetization taken at
        each step, as VASP's AMIX_MAG. Default 1.0: 1.6 overshoots, and fcc
        nickel of GBRV started at 0.6 Bohr magnetons ends without moment, 0.3
        eV above its ferromagnetic state.
    kerker : float64, optional
        The wave vector of Kerker's preconditioner of the mixing in 1/Å, 0
        for none. Default 1.5: 32 atoms of aluminium converge in half the
        steps, 64 of silicon in as many.
    preconditioner : str, optional
        Of the mixing of the total density: ``"kerker"``, or ``"ldos"``, from
        the local density of states at the Fermi level of each step (Herbst
        and Levitt, 2021), which screens metal and not vacuum or insulator in
        one cell: slabs and surfaces, and magnetic alloys, whose moments
        Kerker's lets wander or fall. Default ``"kerker"``.
    bands : int32, optional
        Bands per k-point and spin. Default as Quantum ESPRESSO: four or 10 %
        more than the occupied ones for fixed occupations, else the larger
        of 1.2 N/2 and N/2 + 4 for N electrons, with first ``magmoms`` of
        collinear spins at least the larger spin and 4, and more where
        electrons belong above them (``last["electrons_above"]``), as with a
        wide smearing (not with HSE06); with ``electron_temperature`` those
        its occupations need.
    seed : int32, optional
        Seed of the random first bands. Default 0.
    gpu : int32, optional
        The GPU of this process, by its index among those it sees. Default
        the first (CUDA_VISIBLE_DEVICES chooses which). Processes on a node
        of several GPUs, each computing its own configurations, take one each.
    restart : bool or str, optional
        Start each computation from the bands and the density of the last,
        for the steps of a relaxation or of molecular dynamics. True, or
        "atomic": the density of the last computation less its free atoms,
        plus the free atoms where they are now. "second_order": that
        difference extrapolated from the last three computations (Arias,
        Payne and Joannopoulos), which saves iterations along a smooth path
        such as molecular dynamics. A computation starts cold when an atom
        is more than 0.25 Å from where it was in the last one, and starts
        again cold when it does not converge from it. With spin it follows
        the state it is in, which need not be the lowest; a warning tells,
        once, where it went to another. Default False: each
        computation starts cold, as the labels of a training set should.
    symmetry : bool, optional
        Use the symmetry of the crystal, found by spglib, to keep the
        irreducible k-points alone and make the density, the forces and the
        stress symmetric; with vectors of the moments or spin-orbit coupling,
        that of the magnetic group, whose operations keep each moment or
        reverse it together with time. Default None, which means True.
    moment_radius : float64, optional
        With spin, the radius in Å of the spheres within which the magnetic
        moment of each atom is integrated. Default none: half the shortest
        distance between two atoms of the cell, their periodic images
        included, the same for all atoms, so that the spheres do not overlap.
        With ``constrain_moments``, the outer radius of the spheres of the
        constraint, the same for all atoms.
    hirshfeld : bool, optional
        Also Hirshfeld's charge of each atom, and with spin its moment: the
        density shared among the atoms in proportion to the densities of
        their free atoms. They go into ``last`` and become the columns
        ``hirshfeld_charge`` and ``hirshfeld_moment`` of a result. Default
        False.
    bader : bool, optional
        Also Bader's charge, volume and with spin moment of each atom: the
        valence density shared among the basins of its maxima, with the
        partial core charges of the pseudopotentials. They go into ``last``
        and become the columns ``bader_charge`` and ``bader_moment`` of a
        result. Default False.
    hessian : bool, optional
        Also the second derivatives of the energy with the positions of the
        atoms, and with collinear ``magmoms`` the change of the moment of
        each atom with them, by perturbation theory: labels for the training
        of a potential, both without the part of a shift of all atoms
        together, as the forces are without their mean. They go into ``last``
        and into the ``info`` of a result. The field is then converged until
        its density changes by less than 1e-12 eV, whatever ``tolerance`` is.
        With spin ``moment_radius`` must be given, the outer radius of
        spheres with a smooth edge from 1/1.2 of it on, whose moments
        ``magmoms`` of a result then are. Default False.
    basis_correction : bool or float64, optional
        Add to the virial the Pulay stress of the incomplete basis, -2/3 of
        dE/dln(encut) on its diagonal, so that it is that of energies at a
        fixed cutoff: True estimates the derivative at each computation from
        two more fields, at cutoffs higher and lower by a factor of e^0.025;
        a number gives it in eV per atom, such as
        ``last["basis_derivative"]`` of an earlier computation. Default
        False.
    constrain_moments : bool or str, optional
        With ``magmoms``, hold the moment M of each atom, that of a sphere
        around it, at its value m in ``magmoms`` (``moment_radius`` the outer
        radius of the spheres in Å; by default 0.99 of half the distance from
        its species to the nearest atom, periodic images included). True or
        ``"exact"``: to 1e-4 Bohr magnetons, the self-consistent field run
        again with the multiplier of each atom until the moments are reached;
        ``"penalty"``: by the energy ``constraint_strength`` (M - m)^2 alone,
        which leaves M short of m, as Quantum ESPRESSO's
        ``constrained_magnetization = "atomic"``. The energy, the forces and
        the virial are those of the constrained state, the energy of the
        constraint included. Of noncollinear spins and spin-orbit coupling
        the moments are vectors, each held at its vector in ``magmoms``
        (numbers along z), the field on it a vector too. Default False.
    constraint_strength : float64, optional
        The strength of the constraint in eV per Bohr magneton squared.
        Default 1.
    relax_moments : bool, optional
        With ``magmoms`` of collinear spin, relax the moments of a field that
        does not converge in ``max_iterations``: fields with
        the moment of each atom held near that of the field before by a
        penalty, whose field is minus the derivative of the energy by the
        moment, each a proximal step downhill; the penalty, first 1 eV per
        Bohr magneton squared, halves after a held field that converges in
        half of ``max_iterations`` and doubles after one that does not, which
        is made again, between 0.01 and 8; until the largest field is below
        0.002 eV per Bohr magneton (the held fields' tolerances a hundred
        times tighter below 0.05), in at most 40 held fields; then the free
        field from that density. Should it not converge where the held
        fields reached 0.002, the last held field is the result, its energy
        less that of the constraint, with a warning.
        ``last["moment_relaxation"]`` holds their fields, strengths and
        steps, those of the free field and which was returned (``"free"``
        or ``"held"``). Default False.
    rescue : bool, optional
        Where a field does not converge in ``max_iterations``, or ends with
        more magnetization than electrons, start it again from the same first
        density and moments with other settings, one after another until one
        converges, to the same ``tolerance``: ``mixing`` 0.2 (never above
        that given) in twice ``max_iterations``; the other ``preconditioner``; with collinear
        moments that nothing holds, their relaxation as of
        ``relax_moments``. A constraint of the moments, a fixed total
        magnetization, a charge, DFT+U and spin-orbit coupling stay as they
        are. The result warns, ``last["rescue"]`` tells, and it may be another
        magnetic state than the one ``magmoms`` describes. Not with
        ``relax_moments`` or ``excitation``. Default False: a field that does
        not converge raises ``CalculationFailed``.
    dipole_correction : int32 or str, optional
        For a slab, or a molecule, separated from its periodic images by
        vacuum along a cell vector, 0, 1, 2 or x, y, z: a sawtooth potential
        along that vector cancels the field of the dipoles of the images in
        the vacuum, its jump in the middle of the widest gap between the
        atoms, as Quantum ESPRESSO's ``dipfield``; its energy, its field on
        the ions and its stress are added. The gap must be at least 5 Å.
        Default none.
    precision : str, optional
        ``"double"``, or ``"mixed"``: the first steps of the self-consistent
        field in single precision, the last in double, for GPUs of little
        double precision; the label is that of double precision.
        ``"auto"``: mixed on GPUs whose double
        precision runs at a small part of the rate of single (cards for games
        and workstations), double on the others (V100, A100, H100, GH200).
        Default ``"double"``.
    kernels : str, optional
        Whose kernels run on the GPU. ``"mdapy"``: those of MDAPY (the fast
        Fourier transforms, the dense linear algebra, the Hermitian
        eigensolver and the Cholesky factorization: all the DFT takes from
        them), without the libraries of the vendor, which only the FFTs of a
        grid given whose sizes are not products of 2, 3, 5 and 7 still take.
        ``"vendor"``: the GPU libraries of the vendor throughout (cuFFT,
        cuBLAS and cuSOLVER on NVIDIA GPUs, which
        ``pip install "mdapy[cuda12-vendor]"`` installs; hipFFT, hipBLAS and
        hipSOLVER on AMD GPUs). The results agree to rounding. Default
        ``"mdapy"``.
    bands_on_host : bool, optional
        Keep the bands of every spin and k-point in the memory of the host,
        each copied to the GPU while it is solved or added up: for runs of
        many k-points whose bands do not all fit on the GPU (small cells
        with noncollinear spins on dense meshes, several processes on one
        GPU), at the cost of these copies at each step. Not with ``"hse"``
        or band groups. Default ``False``.
    comm : mpi4py communicator, optional
        Processes that compute each configuration together, one GPU each,
        sharing its k-points and spins, and where they are more than those,
        the plane waves of the bands of each: every process calls ``compute``
        with the same system and gets the whole result. Without ``gpu``, each
        takes the GPU of its rank among the processes of its node. Default
        none: one process.
    log : str or path-like or stream, optional
        Where every step of the self-consistent field of each computation is
        written, with the parameters the computation took: a file, written
        anew by the first computation of this calculator and added to by the
        next, or a stream such as ``sys.stdout``. Under MPI the first process
        writes it. Default none.
    start : str or path-like, optional
        A ground state that ``save`` wrote: the first computation starts from
        its density (and the occupations of PAW or DFT+U) in place of those
        of the free atoms. It must be of the same elements, cell, positions,
        pseudopotentials and grid. Default none.

    Attributes
    ----------
    cutoff : float64
        0: the calculator needs no neighbor list.
    last : dict
        Of the last computation: ``iterations``, ``operations`` (of the
        symmetry used, 1 without), ``davidson`` (the
        iterations of the eigensolver over all steps, k-points and spins),
        ``restarted`` (from the one before), ``fermi`` (eV; with
        ``total_magnetization`` the mean of ``fermi_levels``, with fixed
        occupations the higher of them), ``charge`` (e, that of the cell)
        and ``electrons`` (those it holds), with ``total_magnetization``
        ``fermi_levels`` ((2,) float64 eV, those of spin up and down, NaN of
        a spin without electrons) and ``total_magnetization`` (Bohr
        magnetons), with ``excitation`` ``excitation`` (a list of a dict of
        each orbital: ``spin``, ``orbital`` and ``change`` as given,
        ``occupation``, ``band`` (its index at the end, from 0), ``energy``
        (eV) and ``overlap``, the weight of the band in the orbitals followed
        that hold as much, 1 at most) and, where the ground state at these positions
        was computed too, ``ground_energy`` and ``excitation_energy`` (eV,
        the energy less that of the ground state), ``entropy`` (eV,
        the term of the smearing in the energy, with Fermi-Dirac occupations
        minus the temperature times the entropy of the electrons, with that of
        exchange and correlation where ``functional`` depends on the
        temperature), ``xc_entropy`` (eV, the share of exchange and
        correlation in ``entropy``, 0 of the other functionals), with an
        electron temperature ``free_gas`` (what the electrons above the bands
        add, as a free gas, None where they are left out: a dict of
        ``free_energy``, ``energy`` and ``entropy``, minus the temperature
        times their entropy, in eV, ``pressure`` in GPa and ``electrons``,
        those of the gas that stands for the field; the first and the third
        are part of the energy and of ``entropy``), ``bands``
        (those solved at each k-point and spin),
        ``top_occupation`` (the largest occupation of the highest band, a
        fraction of a full band),
        ``electrons_above`` (the electrons of the cell that the next bands
        above the highest would hold, NaN where they are not looked for: with
        vectors of the moments, spin-orbit coupling, HSE06 and band groups),
        ``energy_difference`` (the energy of the output density of the last step
        less that of its input, eV: within ``tolerance``, or a warning says so),
        ``core_overlap`` (how deep the cores of the two closest atoms overlap,
        1 less their distance over the sum of the radii where the projectors of
        their pseudopotentials end; 0 where none do),
        ``magnetization`` and ``absolute_magnetization`` (Bohr magnetons, with
        spin), ``magnetic_moments`` ((N,) float64 Bohr magnetons, with spin:
        the magnetization density, spin up minus spin down of the density on
        the grid, integrated within a sphere of ``moment_radius`` around each
        atom, in the order of the atoms), ``moment_radius`` (Å, the radius
        used), ``sphere_moments`` (those within the spheres of
        ``moment_radius`` also with ``constrain_moments``), ``held_steps`` (with spin, the first steps whose magnetization
        stayed that of ``magmoms``) and ``moments_lost`` (with spin, whether
        the moments it started with are gone: an absolute magnetization
        below 0.05 Bohr magnetons for each atom started with a moment, which
        also warns), with ``constrain_moments`` ``magnetic_moments`` those of
        the spheres of the constraint, ``constraint_radii`` ((N,) float64 Å,
        their outer radii), ``constraint_energy`` (eV), ``constraint_fields``
        ((N,) float64 eV per Bohr magneton, the field on the moment of each
        atom, minus the derivative of the energy by its value in
        ``magmoms``; of spinors both (N, 3) vectors) and ``constraint_steps`` (the runs of the
        self-consistent field), after a rescue ``rescue`` (dict: ``remedy``,
        ``"mixing"``, ``"preconditioner"`` or ``"moments"``; ``tried``, all
        that ran; ``steps``, those of the first attempt and of each remedy;
        ``settings``, what the remedy changed; ``returned``, ``"free"`` or
        ``"held"``; ``above_first``, eV per atom above the lowest energy that
        the first attempt had at a residual below 1e-3 eV per atom, None
        where it had none; with ``magmoms`` ``turned`` and ``gone``, the
        numbers of atoms whose moment is opposite to the first or below 0.1
        Bohr magneton), with ``hirshfeld`` ``hirshfeld_charges`` ((N,) float64
        elementary charges) and with spin ``hirshfeld_moments`` ((N,) float64
        Bohr magnetons), with ``bader`` ``bader_charges`` ((N,) float64
        elementary charges), ``bader_volumes`` ((N,) float64 Å³) and with spin
        ``bader_moments`` ((N,) float64 Bohr magnetons), with
        ``basis_correction`` and the virial
        ``basis_derivative`` (eV per atom, dE/dln(encut)) and
        ``basis_correction`` ((3, 3) float64 eV, the Pulay stress added to the
        virial), with ``dipole_correction`` ``dipole`` (e·Å, the dipole of
        the cell along the normal of the other two cell vectors, toward the
        axis vector, the ions positive), with DFT+U ``hubbard_energy`` (eV)
        and ``hubbard_occupations``
        (the occupations of the orbitals of each Hubbard atom, (spins, 2l + 1,
        2l + 1) float64, a spin channel each), ``net_force`` (eV/Å, taken out
        of the forces), ``kpoints`` (the mesh), ``grid`` (the FFT grid),
        ``single_steps`` (the steps in single precision), ``gpu_memory``
        (MiB, float64, the largest at the end of the steps: ``in_use`` by the
        arrays of the DFT and ``reserved`` by its memory pool, of the whole
        process, the runs of its threads together, and ``device`` in use on
        the GPU, by the CUDA context, the libraries and other processes too),
        ``provenance``: what makes the labels of a set comparable, the SHA-256
        of each pseudopotential, the cutoff, the mesh, the smearing and its
        width, the functional, the spins, the grid, the bands and U,
        ``calculation`` (its number among the computations of this
        calculator, as the log counts them) and ``parameters``: every
        parameter the computation took, defaults and ``"auto"`` resolved, as
        the result's ``info`` keeps it under ``dft`` (see the guide).
    log : str or path-like or stream or None
        The log.
    start : str or path-like or None
        The ground state the first computation starts from.

    Notes
    -----
    ``compute(...).attach(system)`` writes what is of each atom into columns
    and what is of the cell into ``info``. The columns: ``forces``; with
    ``magmoms`` the moments of ``last["magnetic_moments"]`` as ``magmoms``
    and those of the spheres of ``moment_radius``, ``last["sphere_moments"]``,
    as ``sphere_moment``, and with ``constrain_moments`` the force on each,
    ``last["constraint_fields"]``, as ``mforces``; with ``hirshfeld``
    ``hirshfeld_charge`` and ``hirshfeld_moment``, with ``bader``
    ``bader_charge``, ``bader_volume`` and ``bader_moment``. ``info``:
    ``energy``, ``virial``, with ``electron_temperature`` ``entropy_term``
    (eV, ``last["entropy"]``), ``charge``, ``fermi``, where computed ``fermi_levels``,
    ``magnetization``, ``absolute_magnetization``, ``constraint_energy``, ``hubbard_energy``,
    ``exchange_energy`` and ``dipole``, in the units of ``last``, with
    ``rescue=True`` ``rescue``, ``"none"`` or the remedy, and ``dft``,
    the parameters with the steps of the field, its last residual and what
    the moments are. With ``constrain_moments="penalty"`` its ``energy`` is
    that of the result less ``constraint_energy``, the one ``magmoms`` and
    ``mforces`` belong to.

    The energy is the free energy of the smearing, VASP's TOTEN. The virial
    is the derivative at a fixed set of plane waves: it lacks the Pulay
    stress of an incomplete basis, which a higher cutoff makes small.

    Raises
    ------
    InvalidParameter
        If a parameter is out of range, if there is no GPU part with the DFT,
        or if the libraries of the DFT are missing.
    """

    implemented = frozenset({"energy", "forces", "virial"})
    device = "cuda"

    def __init__(
        self,
        encut: float,
        *,
        ecutrho: float | None = None,
        pseudopotentials: Mapping[str, str | os.PathLike]
        | str
        | os.PathLike
        | None = None,
        kpoints: Sequence[int] | None = None,
        kspacing: float = 0.25,
        smearing: str = "gaussian",
        sigma: float = 0.1,
        electron_temperature: float | None = None,
        charge: float = 0.0,
        magmoms: Mapping[str, float] | Sequence[float] | None = None,
        total_magnetization: float | None = None,
        excitation: Mapping[tuple[str, int], float] | None = None,
        hubbard: Mapping[str, tuple[str, float]] | None = None,
        spin_orbit: bool = False,
        spin_spiral: Sequence[float] | None = None,
        functional: str | None = None,
        tolerance: float = 1e-6,
        max_iterations: int = 100,
        mixing: float | None = None,
        magnetic_mixing: float = 1.0,
        kerker: float = 1.5,
        preconditioner: str = "kerker",
        bands: int | None = None,
        seed: int = 0,
        gpu: int | None = None,
        restart: bool | str = False,
        symmetry: bool | None = None,
        moment_radius: float | None = None,
        hirshfeld: bool = False,
        bader: bool = False,
        hessian: bool = False,
        basis_correction: bool | float = False,
        constrain_moments: bool | str = False,
        relax_moments: bool = False,
        rescue: bool = False,
        constraint_strength: float = 1.0,
        dipole_correction: int | str | None = None,
        precision: str = "double",
        kernels: str = "mdapy",
        bands_on_host: bool = False,
        comm: Any = None,
        log: Any = None,
        start: str | os.PathLike | None = None,
    ):
        from mdapy.calculators._dft import log as logs

        if not encut > 0:
            raise InvalidParameter("encut must be positive")
        if smearing not in _SMEARINGS:
            raise InvalidParameter(f"smearing must be one of {list(_SMEARINGS)}")
        if smearing != "fixed" and not sigma > 0:
            raise InvalidParameter("sigma must be positive")
        if (
            not tolerance > 0
            or max_iterations < 1
            or not (mixing is None or 0 < mixing <= 1)
            or kerker < 0
        ):
            raise InvalidParameter(
                "tolerance > 0, max_iterations >= 1, 0 < mixing <= 1 and kerker >= 0"
            )
        self.encut = float(encut)
        if ecutrho is not None and not ecutrho >= 4 * encut:
            raise InvalidParameter("ecutrho must be at least 4 encut")
        self.ecutrho = None if ecutrho is None else float(ecutrho)
        self.kpoints = None
        if kpoints is not None:
            mesh = np.asarray(kpoints)
            if (
                mesh.shape != (3,)
                or not np.issubdtype(mesh.dtype, np.integer)
                or (mesh < 1).any()
            ):
                raise InvalidParameter("kpoints must be three integers of at least 1")
            self.kpoints = tuple(int(k) for k in mesh)
        if not kspacing > 0:
            raise InvalidParameter("kspacing must be positive")
        self.kspacing = float(kspacing)
        if pseudopotentials is None:
            found = os.environ.get("MDAPY_PSEUDO_DIR")
            if found is None:
                raise InvalidParameter(
                    "give pseudopotentials, or set MDAPY_PSEUDO_DIR to their folder"
                )
            pseudopotentials = found
        if isinstance(pseudopotentials, Mapping):
            self.pseudopotentials = {
                str(k): Path(v) for k, v in pseudopotentials.items()
            }
            self.__folder = None
        else:
            self.pseudopotentials = {}
            self.__folder = Path(pseudopotentials)
            if not self.__folder.is_dir():
                raise InvalidParameter(f"{self.__folder} is not a folder")
        from mdapy.calculators._dft.scf import THERMAL

        self.electron_temperature = None
        if functional in THERMAL and electron_temperature is None:
            raise InvalidParameter(
                f"the functional {functional!r} is a free energy at the temperature of "
                "the electrons: give electron_temperature"
            )
        if electron_temperature is not None:
            kt = _electron_sigma(electron_temperature, functional in THERMAL)
            if smearing not in ("gaussian", "fermi-dirac") or not (
                sigma == 0.1 or math.isclose(sigma, kt, rel_tol=1e-6)
            ):
                raise InvalidParameter(
                    "electron_temperature sets the smearing 'fermi-dirac' and its "
                    "width k_B T: leave smearing and sigma out"
                )
            smearing, sigma = "fermi-dirac", kt
            self.electron_temperature = float(electron_temperature)
        self.smearing = smearing
        self.sigma = float(sigma)
        self.magmoms = magmoms
        self.hubbard = {}
        for element, value in (hubbard or {}).items():
            if not (
                isinstance(value, (tuple, list))
                and len(value) == 2
                and isinstance(value[0], str)
                and float(value[1]) >= 0
            ):
                raise InvalidParameter(
                    "hubbard maps an element to the label of a pseudo-orbital and U >= 0 in eV"
                )
            self.hubbard[str(element)] = (value[0], float(value[1]))
        self.spin_orbit = bool(spin_orbit)
        self.spin_spiral = None
        # of the spirals of spiral_energies: both spins on the plane waves of k
        self._spiral_centred = False
        # of _spirals: the pseudopotentials split exactly into their part alike
        # on both spins and their spin-orbit coupling, whose first order the
        # computation gives too
        self._first_order = False
        if spin_spiral is not None:
            wave = np.asarray(spin_spiral, dtype=float)
            if wave.shape != (3,) or not np.isfinite(wave).all():
                raise InvalidParameter(
                    "spin_spiral is three numbers, fractions of the reciprocal lattice vectors"
                )
            if wave.any():
                self.spin_spiral = tuple(float(x) for x in wave)
        self.functional = functional
        self.tolerance = float(tolerance)
        self.symmetry = symmetry
        if moment_radius is not None and not moment_radius > 0:
            raise InvalidParameter("moment_radius must be positive")
        self.moment_radius = None if moment_radius is None else float(moment_radius)
        self.hirshfeld = bool(hirshfeld)
        self.bader = bool(bader)
        self.hessian = bool(hessian)
        if not isinstance(basis_correction, bool) and not (
            isinstance(basis_correction, (int, float))
            and math.isfinite(basis_correction)
        ):
            raise InvalidParameter(
                f"basis_correction must be True, False or a number, not {basis_correction!r}"
            )
        self.basis_correction = (
            basis_correction
            if isinstance(basis_correction, bool)
            else float(basis_correction)
        )
        if constrain_moments not in (False, True, "exact", "penalty"):
            raise InvalidParameter(
                f"constrain_moments must be False, True, 'exact' or 'penalty', not {constrain_moments!r}"
            )
        self.constrain_moments = constrain_moments
        if not isinstance(relax_moments, bool):
            raise InvalidParameter(
                f"relax_moments must be True or False, not {relax_moments!r}"
            )
        self.relax_moments = relax_moments
        if not isinstance(rescue, bool):
            raise InvalidParameter(f"rescue must be True or False, not {rescue!r}")
        if rescue and relax_moments:
            raise InvalidParameter(
                "rescue relaxes the moments itself, after its other remedies: leave "
                "relax_moments out"
            )
        if rescue and excitation is not None:
            raise InvalidParameter(
                "rescue takes no excitation: its orbitals are followed from step to "
                "step, and a field started again may follow others"
            )
        self.rescue = rescue
        if not constraint_strength > 0:
            raise InvalidParameter("constraint_strength must be positive")
        self.constraint_strength = float(constraint_strength)
        if isinstance(dipole_correction, bool):
            raise InvalidParameter(
                f"dipole_correction is an axis, 0, 1, 2 or x, y, z, not {dipole_correction!r}"
            )
        if dipole_correction is not None:
            from mdapy.build._defects import _axis

            dipole_correction = _axis(dipole_correction)
        self.dipole_correction = dipole_correction
        if (
            isinstance(charge, bool)
            or not isinstance(charge, (int, float, np.integer, np.floating))
            or not math.isfinite(charge)
        ):
            raise InvalidParameter(
                f"charge is a number of elementary charges, not {charge!r}"
            )
        self.charge = float(charge)
        if self.charge != 0.0 and dipole_correction is not None:
            raise InvalidParameter(
                "dipole_correction takes no charge: the sawtooth cancels the field of "
                "the dipole of a neutral slab, and a charged one in a uniform background "
                "has a field of its own across the vacuum"
            )
        if precision not in ("double", "mixed", "auto"):
            raise InvalidParameter("precision must be 'double', 'mixed' or 'auto'")
        self.precision = precision
        if kernels not in ("mdapy", "vendor"):
            raise InvalidParameter("kernels must be 'mdapy' or 'vendor'")
        self.kernels = kernels
        if functional == "hse" and self.smearing == "methfessel-paxton":
            raise InvalidParameter(
                'functional="hse" does not take smearing="methfessel-paxton", whose '
                "occupations fall below zero, which the exact exchange cannot take: "
                "use 'gaussian', 'fermi-dirac', 'marzari-vanderbilt' or 'fixed'"
            )
        if bands_on_host and functional == "hse":
            raise InvalidParameter("bands_on_host does not take the hybrid 'hse'")
        self.bands_on_host = bool(bands_on_host)
        self.total_magnetization = None
        if self.spin_spiral is not None:
            self._check_spirals(symmetry is True)
        if total_magnetization is not None:
            if (
                isinstance(total_magnetization, bool)
                or not isinstance(
                    total_magnetization, (int, float, np.integer, np.floating)
                )
                or not math.isfinite(total_magnetization)
            ):
                raise InvalidParameter(
                    "total_magnetization must be a number of Bohr magnetons, not "
                    f"{total_magnetization!r}"
                )
            # no spin channels to count in spinors; the constraint of the
            # atoms already sets the moments its spheres hold
            refused = {"spin_orbit": self.spin_orbit, "spin_spiral": self.spin_spiral is not None,
                       "constrain_moments": bool(constrain_moments), "relax_moments": relax_moments}  # fmt: skip
            if any(refused.values()):
                raise InvalidParameter(
                    "total_magnetization takes none of "
                    + ", ".join(k for k, v in refused.items() if v)
                    + ": it counts the electrons of spin up and down of collinear spins, "
                    "and the moments of the atoms are then free"
                )
            self.total_magnetization = float(total_magnetization)
        self.excitation = excitation
        if excitation is not None:
            self.__check_excitation(self.kpoints or (1, 1, 1))
        self.max_iterations = int(max_iterations)
        self.mixing = None if mixing is None else float(mixing)
        self.kerker = float(kerker)
        if preconditioner not in ("kerker", "ldos"):
            raise InvalidParameter("preconditioner must be 'kerker' or 'ldos'")
        self.preconditioner = preconditioner
        if not magnetic_mixing > 0:
            raise InvalidParameter("magnetic_mixing must be positive")
        self.magnetic_mixing = float(magnetic_mixing)
        self.bands = bands
        self.seed = int(seed)
        if restart not in (False, True, "atomic", "second_order"):
            raise InvalidParameter(
                "restart must be False, True, 'atomic' or 'second_order'"
            )
        self.restart = restart
        if gpu is not None and int(gpu) < 0:
            raise InvalidParameter("gpu must be at least 0")
        self.gpu = None if gpu is None else int(gpu)
        if comm is not None and not all(
            callable(getattr(comm, name, None))
            for name in ("Get_size", "Get_rank", "Allreduce")
        ):
            raise InvalidParameter(
                f"comm must be a communicator of mpi4py, not {comm!r}"
            )
        self.comm = comm
        if comm is not None and gpu is None and comm.Get_size() > 1:
            from mpi4py import MPI

            self.gpu = comm.Split_type(MPI.COMM_TYPE_SHARED).Get_rank()
        logs.check_target(log)
        self.log = log
        from mdapy.calculators._dft import ground

        self.start = start
        self.__start = None if start is None else ground.read(start)
        self.__ground: dict[str, Any] | None = None
        loader.module()  # the GPU part with the DFT and its libraries, loaded
        self.__writer: Any = None
        self.__calculations = [0]  # shared with the copies of _heated
        # the bands an electron temperature took, by the atoms and electrons
        self.__hot_bands: dict[tuple[int, float], int] = {}
        self.__overlap_told = False  # whether it has warned of cores that overlap
        self.__apart_told = False  # of the two energies of a field
        self.__gas_told = False  # and of electrons above the bands left out
        self.__state = None
        self.__state_charge = self.charge  # that of the fields the state holds
        self.__followed: Any = None  # settings and moments of the last computation
        self.__state_told = False  # whether it has warned of another spin state
        # what a pass at the density of the last computation needs (_fixed_density)
        self.__fixed: dict[str, Any] | None = None
        self.__kinetic = False  # the kinetic energy density of the next computation
        self.__continued = None  # the field the next computation goes on from
        self.__unfolded = None  # what gives the label of a repeated cell
        self.cutoff = 0.0
        self.elements = None
        self.last: dict[str, Any] = {}
        self.__read: dict[str, Any] = {}
        self.__told_core = False  # of core charges without tau, once
        self.__files: dict[str, str] = {}

    def _check_spirals(self, symmetry: bool = False) -> None:
        """Raises InvalidParameter if the settings of this calculator take no
        spin spiral; symmetry, whether symmetry=True was given."""
        refused = {"spin_orbit": self.spin_orbit, "hubbard": bool(self.hubbard),
                   "r2scan or hse": self.functional in ("r2scan", "hse"), "symmetry=True": symmetry,
                   "constrain_moments": bool(self.constrain_moments), "relax_moments": self.relax_moments,
                   "precision='mixed'": self.precision == "mixed",
                   "total_magnetization": self.total_magnetization is not None}  # fmt: skip
        if any(refused.values()):
            raise InvalidParameter(
                "spin_spiral takes none of "
                + ", ".join(k for k, v in refused.items() if v)
                + " yet"
            )

    def __check_excitation(self, mesh: tuple[int, int, int]) -> list:
        """The orbitals of excitation (excited.normalized), InvalidParameter
        for one that is none and for what an excited state does not take."""
        from mdapy.calculators._dft import excited

        try:
            excited.check(self.smearing, self.total_magnetization, mesh, self.symmetry)
            rows = excited.normalized(self.excitation)
        except ValueError as error:
            raise InvalidParameter(str(error)) from None
        if self.basis_correction is True:
            raise InvalidParameter(
                "excitation takes no basis_correction=True, whose fields at other "
                "cutoffs do not follow its orbitals: give the derivative of the ground "
                "state, last['basis_derivative'], as basis_correction"
            )
        return rows

    def _moment_sizes(self, system: System) -> np.ndarray:
        """(N,) float64 the size of the moment that magmoms gives each atom of
        a cell, zeros without magmoms."""
        if "element" not in system.table.columns:
            raise MissingProperty("DFT needs the element column")
        elements = system.table["element"].cast(str).to_list()
        moments = self.__moments(elements)
        if moments is None:
            return np.zeros(len(elements))
        return np.linalg.norm(moments.reshape(len(elements), -1), axis=1)

    def _kpoint_mesh(self, system: System) -> tuple[int, int, int]:
        """The mesh of k-points of a cell, kpoints or that of kspacing."""
        return tuple(int(k) for k in self.__mesh(system.box))

    def _spirals(
        self,
        system: System,
        waves: np.ndarray,
        on_each: Any = None,
        centred: np.ndarray | None = None,
        *,
        spin_orbit: bool = False,
        counts: tuple[int, int, int] | None = None,
    ) -> list[dict[str, Any]]:
        """Flat spin spirals of a cell, for spiral_energies.

        The moment of each atom, of the size that magmoms gives it, lies in
        the plane normal to z at the angle 2 pi q . x of its fractional
        position x, and the cell at R turns it by 2 pi q . R. Every spiral
        runs on one density cutoff, ecutrho or else the reach of the largest
        |q|, without symmetry and from cold; the other settings are those of
        this calculator, which keeps them.

        Parameters
        ----------
        system : System
            The cell, with an ``element`` column.
        waves : numpy.ndarray
            (Q, 3) float64 the wave vectors q, fractions of the reciprocal
            lattice vectors; a row of zeros is the ferromagnet.
        on_each : callable, optional
            Called with the index and the row of each spiral once it is done.
        centred : numpy.ndarray, optional
            (Q,) bool the spirals whose two spins both take the plane waves
            of each k-point, those of the ferromagnet; the others each spin
            within the cutoff at its own wave vector, k - q / 2 and
            k + q / 2. Default none.
        spin_orbit : bool, optional
            Also the first order of the spin-orbit coupling of fully
            relativistic pseudopotentials, whose field takes their part alike
            on both spins without an average. Default False.
        counts : tuple of int32, optional
            The mesh of k-points through Γ of the first order, in one pass at
            the density of each spiral. Default that of the field.

        Returns
        -------
        list of dict
            Of each spiral ``energy`` (float64, eV per cell),
            ``magnetization`` ((3,) float64, Bohr magnetons per cell),
            ``moments`` ((N, 3) float64, the moments of the spheres of the
            atoms, Bohr magnetons), ``sizes`` ((N,) float64, the sizes of the
            moments it started from) and ``iterations`` (int32). With
            ``spin_orbit`` also ``first_order`` ((N, 3) float64, eV, of each
            atom the first-order energy of the spiral turned so that its
            moments rotate about x, y and z of the crystal) and ``of_field``,
            the same on the mesh of the field; zeros of the ferromagnet.
        """
        self._check_spirals()
        if "element" not in system.table.columns:
            raise MissingProperty("DFT needs the element column")
        elements = system.table["element"].cast(str).to_list()
        if any(self.__pseudopotential(e).ultrasoft for e in dict.fromkeys(elements)):
            raise InvalidParameter(
                "spin_spiral takes norm-conserving pseudopotentials only, for now"
            )
        if spin_orbit and not any(
            self.__pseudopotential(e).spin_orbit for e in dict.fromkeys(elements)
        ):
            raise InvalidParameter(
                "the first order of spin-orbit coupling needs fully relativistic pseudopotentials"
            )
        sizes = self._moment_sizes(system)
        if not sizes.any():
            raise InvalidParameter(
                "a spiral turns the moments of magmoms: give magmoms"
            )
        waves = np.asarray(waves, dtype=float).reshape(-1, 3)
        centred = (
            np.zeros(len(waves), dtype=bool)
            if centred is None
            else np.asarray(centred, dtype=bool).reshape(len(waves))
        )
        fractional = system.box.to_fractional(system["positions"])
        ecutrho = self.ecutrho
        if ecutrho is None:
            # the default of a spiral (compute), of the largest |q| for all
            reciprocal = 2 * np.pi * np.linalg.inv(system.box.matrix / BOHR).T
            reach = np.sqrt(8.0 * self.encut / HARTREE) + float(
                np.linalg.norm(waves @ reciprocal, axis=1).max()
            )
            ecutrho = max(4.0 * self.encut, 0.5 * reach**2 * HARTREE)
        saved = (
            self._first_order,
            self._spiral_centred,
            self.spin_spiral,
            self.magmoms,
            self.ecutrho,
            self.symmetry,
            self.restart,
        )
        rows: list[dict[str, Any]] = []
        top = 0.0
        try:
            self.ecutrho, self.symmetry, self.restart = float(ecutrho), False, False
            self._first_order = spin_orbit
            for i, (q, same) in enumerate(zip(waves, centred)):
                angle = 2 * np.pi * (fractional @ q)
                self.magmoms = sizes[:, None] * np.column_stack(
                    [np.cos(angle), np.sin(angle), np.zeros(len(angle))]
                )
                self._spiral_centred = bool(same)
                self.spin_spiral = tuple(float(x) for x in q) if q.any() else None
                energy = self.compute(system).energy
                rows.append(
                    {
                        "energy": float(energy),
                        "magnetization": np.array(
                            self.last["magnetization"], dtype=float
                        ),
                        "moments": np.array(self.last["magnetic_moments"], dtype=float),
                        "sizes": sizes,
                        "iterations": int(self.last["iterations"]),
                    }
                )
                if spin_orbit:
                    # odd in q, and so none of the ferromagnet
                    of_field = first = np.zeros((len(elements), 3))
                    if q.any():
                        of_field = first = self.last["first_order"]
                        top = max(top, self.last["top_occupation"])
                        if counts is not None and tuple(counts) != self._kpoint_mesh(
                            system
                        ):
                            first = self.__first_order_pass(counts)
                    rows[-1].update(first_order=first, of_field=of_field)
                if on_each is not None:
                    on_each(i, rows[-1])
        finally:
            (
                self._first_order,
                self._spiral_centred,
                self.spin_spiral,
                self.magmoms,
                self.ecutrho,
                self.symmetry,
                self.restart,
            ) = saved
        if top > _FIRST_ORDER_OCCUPATION:
            warnings.warn(
                f"{top:.1e} of a full band is left in the highest band of a spiral: the "
                "first order of the spin-orbit coupling lacks the bands above it, give more bands",
                UserWarning,
                stacklevel=2,
            )
        return rows

    def __first_order_pass(self, counts: tuple[int, int, int]) -> np.ndarray:
        """(N, 3) float64 in eV: the first order of the spin-orbit coupling of
        the flat spiral just computed, ``first_order`` of ``_spirals``, from
        the bands of a mesh of k-points through Γ in the potential of its
        density, k and -k as one."""
        from mdapy.calculators._dft import spin_orbit as spin_orbit_of

        ground = self.__fixed
        k, weights = loader.module().monkhorst_pack(
            [int(n) for n in counts], [0.0, 0.0, 0.0], True
        )
        of_bands = np.zeros((len(k), ground["bands"], len(ground["kinds"]), 3))

        def on_result(first: int, r: dict) -> None:
            part = np.asarray(r["band_couplings"])
            of_bands[first : first + len(part)] = part[:, : ground["bands"]]

        e = self._bands(
            ground, k, memory=_FIRST_ORDER_MEMORY, on_result=on_result, shared=(of_bands,),
            extra=dict(
                spin_spiral=self.spin_spiral, spiral_centred=self._spiral_centred,
                spin_couplings=[spin_orbit_of.couplings(pp) for pp in ground["files"]],
            ),
        )[0]  # fmt: skip
        electrons = _electrons(ground["pseudos"], ground["kinds"], ground["charge"])
        f = loader.module().occupy(
            np.ascontiguousarray(e / HARTREE), np.ascontiguousarray(weights), electrons,
            1.0, self.smearing, self.sigma / HARTREE,
        )[0]  # fmt: skip
        return HARTREE * np.einsum("k,kb,kbai->ai", weights, f, of_bands)

    def _pseudopotential_file(self, element: str) -> Path:
        """The file of the pseudopotential of an element."""
        if element in self.pseudopotentials:
            return self.pseudopotentials[element]
        if self.__folder is None:
            raise InvalidParameter(f"no pseudopotential of {element}")
        return _find_pseudopotential(self.__folder, element)

    def __pseudopotential(self, element: str):
        from mdapy.calculators._dft.psp8 import read_pseudopotential

        if element not in self.__read:
            path = self._pseudopotential_file(element)
            pp = read_pseudopotential(path)
            if pp.element != element:
                raise InvalidParameter(
                    f"{path} is a pseudopotential of {pp.element}, not {element}"
                )
            if self.hirshfeld and not pp.atom.any():
                raise InvalidParameter(
                    f"{path} holds no density of the free atom, which hirshfeld needs"
                )
            self.__read[element] = pp
            self.__files[element] = Path(path).name
        return self.__read[element]

    def save(self, path: str | os.PathLike) -> None:
        """Writes the ground state of the last computation.

        Parameters
        ----------
        path : str or path-like
            The file, written whole or not at all, in NumPy's ``.npz``: the
            parameters, the structure, the energy, the forces, the density,
            the occupations of PAW or DFT+U, the k-points and the bands
            (see the guide). Under MPI the first process writes it.

        Raises
        ------
        InvalidParameter
            Before a computation, or if the file cannot be written.
        """
        from mdapy.calculators._dft import ground

        if self.__ground is None:
            raise InvalidParameter("no computation yet: nothing to save")
        if self.comm is None or self.comm.Get_rank() == 0:
            ground.write(path, self.__ground)

    def __log_writer(self):
        """The writer of the log, made at the first computation, on the GPU
        it runs on."""
        from mdapy.calculators._dft import log as logs

        if self.__writer is None:
            active = self.comm is None or self.comm.Get_rank() == 0
            if self.log is None or not active:
                self.__writer = logs.Writer(None, [])
            else:
                from mdapy.simulation._log import _machine

                _dft = loader.module()
                gpu = _dft.device_name()
                if _dft.api != "HIP":
                    major, minor = _dft.device_capability()
                    gpu += f", compute capability {major}.{minor}"
                ranks = 1 if self.comm is None else self.comm.Get_size()
                if ranks > 1:
                    gpu += f"; {ranks} processes, one GPU each"
                self.__writer = logs.Writer(
                    self.log, [f"engine: MDAPY on {gpu}", f"machine: {_machine()}"]
                )
        return self.__writer

    def __record(
        self, pseudos, species, kinds, mesh, ecutrho, mixing, radius, setup, options
    ):
        """Every parameter a computation took, defaults and "auto" resolved:
        the arguments of DFT that give it again, the pseudopotentials by
        SHA-256, the settings of scf.run that DFT does not set, the variables
        MDAPY_DFT_* of the environment and the radii of a constraint."""
        from mdapy import __version__, _core
        from mdapy.calculators._dft import constraint as constraints
        from mdapy.calculators._dft import excited, scf
        from mdapy.calculators._dft import symmetry as symmetries

        if self.constrain_moments:
            radius = self.moment_radius  # none: the default of the constraint
        magmoms = self.magmoms

        # numbers, or the vectors of noncollinear spin as lists
        def plain(m):
            value = np.asarray(m, dtype=float)
            return float(value) if value.ndim == 0 else [float(x) for x in value]

        if isinstance(magmoms, Mapping):
            magmoms = {str(e): plain(m) for e, m in magmoms.items()}
        elif magmoms is not None:
            magmoms = [plain(m) for m in magmoms]
        arguments = {
            "encut": self.encut,
            "ecutrho": ecutrho,
            "kpoints": list(mesh),
            "kspacing": self.kspacing,
            "smearing": self.smearing,
            "sigma": self.sigma,
            "electron_temperature": self.electron_temperature,
            "charge": self.charge,
            "magmoms": magmoms,
            "total_magnetization": self.total_magnetization,
            "excitation": None
            if self.excitation is None
            else [
                [excited.SPINS[spin], n, change]
                for spin, n, change in excited.normalized(self.excitation)
            ],
            "hubbard": {e: [label, u] for e, (label, u) in self.hubbard.items()},
            "spin_orbit": self.spin_orbit,
            "functional": self.functional or scf.functional_of(pseudos),
            "tolerance": self.tolerance,
            "max_iterations": self.max_iterations,
            "mixing": mixing,
            "magnetic_mixing": self.magnetic_mixing,
            "kerker": self.kerker,
            "preconditioner": self.preconditioner,
            "bands": int(setup["bands"]),
            "seed": self.seed,
            "restart": self.restart,
            "symmetry": self.excitation is None and symmetries.wanted(self.symmetry),
            "moment_radius": None if radius is None else float(radius),
            "hirshfeld": self.hirshfeld,
            "bader": self.bader,
            "hessian": self.hessian,
            "basis_correction": self.basis_correction,
            "dipole_correction": self.dipole_correction,
            "constrain_moments": self.constrain_moments,
            "relax_moments": self.relax_moments,
            "rescue": self.rescue,
            "constraint_strength": self.constraint_strength,
            "precision": "mixed" if setup["mixed"] else "double",
            "kernels": setup["kernels"],
            "bands_on_host": self.bands_on_host,
            "spin_spiral": None if self.spin_spiral is None else list(self.spin_spiral),
        }
        internal = {}
        for name, p in inspect.signature(scf.run).parameters.items():
            # first_tolerance is set for a start from a file, a setting of the
            # field still
            if (name in options and name != "first_tolerance") or not isinstance(
                p.default, (bool, int, float, str, tuple)
            ):
                continue
            value = options.get(name, p.default)
            if name == "history":  # 0 for that of the spins: the one taken
                value = int(setup["history"])
            if isinstance(value, tuple):
                value = list(value)
            elif name in SCF_UNITS:
                value = value * SCF_UNITS[name]
            internal[name] = value
        _dft = loader.module()
        record = {
            "mdapy": __version__,
            "arguments": arguments,
            "pseudopotentials": {
                e: {"file": self.__files[e], "sha256": pp.digest}
                for e, pp in zip(species, pseudos)
            },
            "internal": internal,
            "environment": {
                k: v
                for k, v in sorted(os.environ.items())
                if k.startswith("MDAPY_DFT_")
            },
            "gpu": _dft.device_name(),
            "processes": 1 if self.comm is None else int(self.comm.Get_size()),
        }
        inner = None
        if "constraint" in options:
            inner = options["constraint"]["radii"] * BOHR
        elif self.hessian and options["magmoms"] is not None:
            inner = np.full(len(kinds), self.moment_radius / constraints.OUTER)
        if inner is not None:
            # the moments are those of the spheres of the constraint: their
            # radii, one for each species, the edge smooth between them
            record["constraint_radii"] = {
                e: float(inner[kinds.index(k)] * constraints.OUTER)
                for k, e in enumerate(species)
            }
            record["constraint_inner_radii"] = {
                e: float(inner[kinds.index(k)]) for k, e in enumerate(species)
            }
        record["commit"] = {"mdapy": _core.commit, "gpu": _dft.commit}
        functional = record["arguments"]["functional"]
        if setup["spins"] == 4 and (
            functional.startswith("pbe") or functional == "hse"
        ):
            # the gradient correction of noncollinear spins, which differs
            # between programs (Quantum ESPRESSO's takes the gradient of |m|)
            constants = _dft.noncollinear_constants
            axis = setup.get("spin_axis")
            if axis is not None:
                record["noncollinear_gga"] = {
                    "form": "axis", "axis": [float(x) for x in axis],
                    "terms": int(constants["terms"]),
                }  # fmt: skip
            else:
                record["noncollinear_gga"] = {
                    "form": "multicollinear", "below": float(constants["below"]),
                    "above": float(constants["above"]), "pairs": int(constants["pairs"]),
                }  # fmt: skip
        return record

    def __restart_state(self):
        if not self.restart:
            return None
        # the density of a state holds its electrons: none of another charge
        if self.__state is None or self.__state_charge != self.charge:
            self.__state_charge = self.charge
            self.__state = loader.module().State()
            self.__state.steps = 3 if self.restart == "second_order" else 1
        return self.__state

    def __other_state(
        self, r: dict[str, Any], elements: list[str], record: dict[str, Any],
        followed: bool, retried: bool,
    ) -> str | None:  # fmt: skip
        """What tells that a converged field with spin that restart began from
        the last one (followed) is another state: it converged only from the
        free atoms again (retried), or its total moment jumped at the same
        electrons and settings. Keeps those of this field for the next."""
        from mdapy.calculators._dft import moments as moments_of

        if int(r["spins"]) == 1:
            self.__followed = None
            return None
        settings = {
            k: v for k, v in record["arguments"].items() if k not in _SAME_STATE
        }
        moment = np.array(r["magnetization"], dtype=float)
        last, self.__followed = self.__followed, (
            (list(elements), record["pseudopotentials"], settings),
            moment, float(r["absolute_magnetization"]),
        )  # fmt: skip
        if not followed:
            return None
        told = None
        if last is not None and last[0] == self.__followed[0]:
            before, after = (float(np.linalg.norm(m)) for m in (last[1], moment))
            if moments_of.jumped(last[1], moment, last[2]):
                told = (
                    f"the total moment went from {before:.2f} to {after:.2f} Bohr magnetons "
                    "between two computations that restart joins, as between two spin states"
                )
        if retried:
            return (
                "the field with spin did not converge from the last ground state that "
                "restart keeps, only from the free atoms again, which may be another "
                "spin state" + ("" if told is None else f": {told}")
            )
        return told

    def __select_device(self) -> None:
        # with MPI the ranks share the GPUs of their node in turn
        if self.gpu is None:
            return
        _dft = loader.module()
        count = _dft.device_count()
        _dft.set_device(
            self.gpu % count if self.comm is not None and count > 0 else self.gpu
        )

    def __mesh(self, box: Box) -> tuple[int, int, int]:
        if self.kpoints is not None:
            for name, k, periodic in zip("abc", self.kpoints, box.pbc):
                if k > 1 and not periodic:
                    raise InvalidParameter(
                        f"kpoints must be 1 along {name}, where the box is not periodic, "
                        f"not {k}"
                    )
            return self.kpoints
        # |b_i| / kspacing up, b with 2 pi, in 1/Å
        b = 2 * math.pi * np.linalg.inv(box.matrix).T
        return tuple(
            max(1, math.ceil(float(np.linalg.norm(v)) / self.kspacing - 1e-8))
            if periodic
            else 1
            for v, periodic in zip(b, box.pbc)
        )

    def _first_moments(self, system: System) -> np.ndarray | None:
        """The first moments of the atoms of a cell in Bohr magnetons, (N,),
        or (N, 3) vectors where their direction counts; None without any. Those
        of a supercell are the moments of its cell where each copy has them."""
        if self.magmoms is None or "element" not in system.table.columns:
            return None
        n = len(system)
        given = np.asarray(0.0 if isinstance(self.magmoms, Mapping) else self.magmoms)
        copies = len(given) // n if given.ndim and len(given) % n == 0 else 1
        elements = [str(e) for e in system.table["element"]] * copies
        moments = self.__moments(elements)
        moments = moments.reshape(copies, n, *moments.shape[1:])
        if (moments != moments[0]).any():
            raise InvalidParameter(
                "the copies of the cell have different magmoms: give the cell that "
                "the magnetic order repeats"
            )
        first = moments[0]
        if self.spin_orbit and first.ndim == 1:
            first = np.outer(first, (0.0, 0.0, 1.0))
        return first

    def __moments(self, elements: list[str]) -> np.ndarray | None:
        """(N,) moments, or (N, 3) vectors of noncollinear spin (a number among
        vectors along z)."""
        if self.magmoms is None:
            return None
        if isinstance(self.magmoms, Mapping):
            values = {e: np.asarray(m, dtype=float) for e, m in self.magmoms.items()}
            if any(v.shape not in ((), (3,)) for v in values.values()):
                raise InvalidParameter(
                    "magmoms holds a number or a 3-vector of each element"
                )
            if not any(v.shape == (3,) for v in values.values()):
                return np.array([float(values.get(e, 0.0)) for e in elements])
            out = np.zeros((len(elements), 3))
            for i, e in enumerate(elements):
                v = values.get(e)
                if v is not None:
                    out[i] = v if v.shape == (3,) else (0.0, 0.0, float(v))
            return out
        moments = np.asarray(self.magmoms, dtype=float)
        if moments.shape not in ((len(elements),), (len(elements), 3)):
            raise InvalidParameter(
                f"magmoms holds {len(moments)} moments for {len(elements)} atoms"
            )
        return moments

    def compute(
        self,
        system: System,
        properties: Iterable[str] = ("energy", "forces"),
        *,
        neighbors: Any = None,
    ) -> CalculatorResult:
        """Computes the energy, the forces and the virial of a cell.

        Parameters
        ----------
        system : System
            With an ``element`` column. Along a vector of the box that is not
            periodic, at least 10 Å must be empty.
        properties : iterable of str, optional
            Of ``energy``, ``forces`` and ``virial``; the energy and the
            forces always come.
        neighbors : NeighborList, optional
            Not used.

        Returns
        -------
        CalculatorResult
            The energy in eV, the forces in eV/Å, and the virial in eV when
            asked; its ``info`` holds the record of the computation as
            ``dft`` and, with spin, ``magnetization`` and
            ``absolute_magnetization`` in Bohr magnetons.

        Warns
        -----
        UserWarning
            If the moments the computation started with are gone at its end
            (``last["moments_lost"]``), or if the field converged only by a
            remedy of ``rescue``.

        Raises
        ------
        InvalidParameter
            If the box has too little empty space along a vector that is
            not periodic, or ``kpoints`` more than one point, or a
            pseudopotential is missing.
        MissingProperty
            If the system lacks the element column.
        CalculationFailed
            If the self-consistent field does not converge, or converges with
            spin to an absolute magnetization above its electrons, where its
            steps ran away.
        """
        from mdapy.calculators._dft import constraint as constraints
        from mdapy.calculators._dft import dipole as dipoles
        from mdapy.calculators._dft import excited, ground, scf, upf
        from mdapy.calculators._dft import moments as moments_of
        from mdapy.calculators._dft import rescue as rescues
        from mdapy.calculators._dft import spin_orbit as spin_orbit_of

        properties = tuple(properties)
        wanted = self._check_properties(properties)
        # the stress costs a pass over the bands; dynamics asks without it on
        # the steps that need no pressure
        stress = "virial" in wanted and WITHOUT_VIRIAL not in properties
        self.__select_device()
        if "element" not in system.table.columns:
            raise MissingProperty("DFT needs the element column")
        mesh = self.__mesh(system.box)
        system = _with_images(system)
        elements = system.table["element"].cast(str).to_list()
        species = list(dict.fromkeys(elements))
        files = [self.__pseudopotential(e) for e in species]
        # without spin-orbit coupling, fully relativistic files through their
        # scalar-relativistic average, as Quantum ESPRESSO's average_pp
        pseudos = (
            files
            if self.spin_orbit
            else [
                upf.scalar_part(pp)
                if self._first_order
                else upf.scalar_relativistic(pp)
                for pp in files
            ]
        )
        if self.functional == "r2scan" and not self.__told_core:
            without = [
                pp.element
                for pp in files
                if pp.core is not None and pp.core_tau is None and not pp.ultrasoft
            ]
            if without:
                self.__told_core = True
                warnings.warn(
                    f"the pseudopotential of {', '.join(without)} has a core charge "
                    "without its kinetic energy density (PP_TAUMOD): r2SCAN then takes "
                    "the two of different electrons where the core is, which is not "
                    "consistent. A file made with a meta-GGA holds it",
                    stacklevel=2,
                )
        kinds = [species.index(e) for e in elements]
        cell = system.box.matrix
        fractional = system.box.to_fractional(system["positions"]) % 1.0
        moments = self.__moments(elements)
        electrons = _electrons(pseudos, kinds, self.charge)
        fixed_moment = self.total_magnetization
        if fixed_moment is not None:
            try:
                scf._fixed_moment(
                    fixed_moment, electrons, self.smearing, moments, self.spin_orbit,
                    self.spin_spiral, None, False, None,
                )  # fmt: skip
            except ValueError as error:
                raise InvalidParameter(str(error)) from None
            # collinear spins, the moment spread over the atoms: two spins
            # for a moment of zero too
            if moments is None:
                moments = np.full(len(elements), fixed_moment / len(elements))
        if self.excitation is not None:
            rows = self.__check_excitation(mesh)
            try:
                excited.orbitals(rows, electrons, fixed_moment)
            except ValueError as error:
                raise InvalidParameter(str(error)) from None
        # with spin-orbit coupling, S of an overlap mixes the spins of the
        # Hubbard orbitals
        if self.spin_orbit and self.hubbard and any(pp.ultrasoft for pp in pseudos):
            raise InvalidParameter(
                "spin_orbit takes hubbard with norm-conserving pseudopotentials only, for now"
            )
        if self.spin_spiral is not None and any(pp.ultrasoft for pp in pseudos):
            raise InvalidParameter(
                "spin_spiral takes norm-conserving pseudopotentials only, for now"
            )
        mixing = self.mixing
        if mixing is None:
            mixing = 0.7 if moments is None else 0.4
        radius = None
        if moments is not None:
            radius = self.moment_radius
            if radius is None:
                radius = moments_of.default_radius(cell, fractional @ cell)
        ecutrho = self.ecutrho
        if ecutrho is None:
            # ultrasoft augmentation charges need more of the density
            ecutrho = (8.0 if any(pp.ultrasoft for pp in pseudos) else 4.0) * self.encut
            if self.spin_spiral is not None:
                # the reach of the products of the bands in the frame that
                # turns with the spiral (scf.run)
                wave = np.linalg.norm(
                    np.asarray(self.spin_spiral)
                    @ (2 * np.pi * np.linalg.inv(cell / BOHR).T)
                )
                reach = np.sqrt(8.0 * self.encut / HARTREE) + wave
                ecutrho = max(ecutrho, 0.5 * reach**2 * HARTREE)
        options = dict(
            density_cutoff=ecutrho / HARTREE,
            kgrid=mesh, smearing=self.smearing, sigma=self.sigma / HARTREE,
            bands=self.bands, beta=mixing, kerker=self.kerker * BOHR, preconditioner=self.preconditioner,
            magnetic_beta=self.magnetic_mixing,
            energy_tolerance=self.tolerance / HARTREE,
            density_tolerance=self.tolerance / HARTREE,
            max_iterations=self.max_iterations, seed=self.seed,
            functional=self.functional, magmoms=moments, charge=self.charge,
            hubbard={species.index(e): (label, u / HARTREE)
                     for e, (label, u) in self.hubbard.items() if e in species} or None,
            stress=stress, state=self.__restart_state(),
            symmetry=self.symmetry, comm=self.comm, precision=self.precision,
            kernels=self.kernels, bands_on_host=self.bands_on_host,
        )  # fmt: skip
        # with an electron temperature and no bands given: those the last
        # computation of as many atoms and electrons took, or a first count
        hot = self.electron_temperature is not None and self.bands is None
        # at any smearing more than the default count, which does not know the
        # moment, where the highest band holds electrons; HSE06 keeps its bands
        grows = hot or (
            self.bands is None and self.smearing != "fixed" and self.functional != "hse"
        )
        spinors = self.spin_orbit or np.ndim(moments) == 2
        corrected, hot_left = None, _TOP_OCCUPATION
        if self.electron_temperature is not None:
            paw = any(pp.paw is not None for pp in pseudos)
            corrected, hot_left = self.__above_the_bands(spinors, paw)
        # how far above the Fermi level, in eV, the occupation falls to that
        reach = math.log(1.0 / hot_left)
        reach = self.sigma * (
            reach if self.smearing == "fermi-dirac" else math.sqrt(reach)
        )
        volume = float(abs(np.linalg.det(cell)))
        # of a fixed total moment the bands hold the spin with more electrons:
        # as many as twice its electrons take without spin
        most = electrons + abs(fixed_moment or 0.0)
        if fixed_moment is not None:
            options["total_magnetization"] = fixed_moment
        if self.excitation is not None:
            options["excitation"] = self.excitation
        if hot:
            count = self.__hot_bands.get((len(kinds), most))
            if count is None:
                count = max(
                    _hot_bands(most, volume, reach),
                    scf.bands_by_default(
                        most,
                        self.smearing,
                        None if spinors or fixed_moment is not None else moments,
                    ),
                )
            # of spinors each holds one electron
            options["bands"] = 2 * count if spinors else count
        elif grows and (len(kinds), most) in self.__hot_bands:
            count = self.__hot_bands[(len(kinds), most)]
            options["bands"] = 2 * count if spinors else count
        if self.dipole_correction is not None:
            start, width, gap = dipoles.region(
                cell / BOHR, fractional, self.dipole_correction
            )
            if gap * BOHR < _LEAST_VACUUM:
                raise InvalidParameter(
                    f"the dipole correction needs vacuum along its axis: the widest gap "
                    f"between the atoms is {gap * BOHR:.2f} Å, less than {_LEAST_VACUUM} Å"
                )
            options["dipole"] = (self.dipole_correction, start, width)
        if self.__kinetic:  # for the electronic structure
            options["kinetic"] = True
            options["keep_exchange"] = True
        if self.spin_orbit:
            options["spin_orbit"] = True
        if self.spin_spiral is not None:
            if moments is None or moments.ndim != 2:
                raise InvalidParameter(
                    "spin_spiral takes the moments of the atoms as vectors: give magmoms of 3-vectors"
                )
            options["spin_spiral"] = self.spin_spiral
            options["spiral_centred"] = self._spiral_centred
            if self._first_order:
                options["spin_couplings"] = [
                    spin_orbit_of.couplings(pp) for pp in files
                ]
        if self.constrain_moments:
            if moments is None:
                raise InvalidParameter(
                    "constrain_moments holds the moments at magmoms: give magmoms"
                )
            if self.moment_radius is None:
                inner = constraints.inner_radii(cell / BOHR, fractional, kinds)
            else:
                inner = np.full(
                    len(elements), self.moment_radius / constraints.OUTER / BOHR
                )
            # of spinors the vectors, numbers along z
            targets = moments
            if self.spin_orbit or moments.ndim == 2:
                targets = (
                    moments if moments.ndim == 2 else np.outer(moments, [0.0, 0.0, 1.0])
                )
            options["constraint"] = {"targets": targets, "radii": inner,
                                     "strength": self.constraint_strength / HARTREE}  # fmt: skip
        if self.hessian:
            self.__check_hessian(options, pseudos, moments, cell, fractional)
        if self.hessian or self.__continued is not None:  # for a response
            options["density_tolerance"] = (
                min(self.tolerance, _RESPONSE_TOLERANCE) / HARTREE
            )
        if self.__continued is not None:
            options["start_density"] = self.__continued["density"]
            options["start_becsum"] = self.__continued["becsum"]
            options["first_tolerance"] = _STARTED_TOLERANCE
        started = self.__start
        if started is not None:
            ground.check(started, self.start, elements, cell, system["positions"],
                         {e: pp.digest for e, pp in zip(species, pseudos)}, self.charge)  # fmt: skip
            options["start_density"] = started["density"] * BOHR**3
            if moments is None and not self.spin_orbit:  # spinors keep (n, m)
                options["start_density"] = options["start_density"][0]
            if "becsum" in started:
                options["start_becsum"] = started["becsum"]
            # the bands of the first step solved as tightly as from the state
            # of the computation before: from the free atoms' orbitals in a
            # converged potential, loose bands would undo the density (Al4 3
            # steps instead of 12, PAW Si2 4 instead of 15)
            options["first_tolerance"] = _STARTED_TOLERANCE
            self.__start = None
        self.__calculations[0] += 1
        number = self.__calculations[0]
        writer = self.__log_writer()
        record: dict[str, Any] = {}

        def on_start(setup: dict) -> None:
            if started is not None:
                ground.check_grid(started, self.start, setup["spins"], setup["grid"])
            record.update(
                self.__record(pseudos, species, kinds, mesh, ecutrho, mixing, radius, setup, options)
            )  # fmt: skip
            if self.hessian or self.__continued is not None:  # tighter than tolerance
                tight = options["density_tolerance"] * HARTREE
                record["internal"]["density_tolerance"] = tight
            if writer.on:
                writer.start(
                    number, _description(elements, species, mesh, setup), record
                )

        def on_step(
            step, energy, accuracy, magnetization, absolute, fermi, davidson, single,
            accepted, held,
        ):  # fmt: skip
            writer.step(step, energy * HARTREE, accuracy * HARTREE, magnetization,
                        absolute, fermi * HARTREE, davidson, single, accepted, held)  # fmt: skip

        began = time.perf_counter()
        try:
            r = scf.run(
                cell / BOHR, fractional, kinds, pseudos, self.encut / HARTREE, **options,
                on_start=on_start, on_step=on_step if writer.on else None,
            )  # fmt: skip
            followed = bool(r["restarted"])
            retried = followed and not r["converged"]
            if retried:
                # the state that the atoms were followed in may be none here,
                # as past the crossing of two spin states: from the free atoms
                writer.note(
                    f"not converged in {len(r['energies'])} steps from the last "
                    "ground state, from the free atoms again"
                )
                r = scf.run(
                    cell / BOHR, fractional, kinds, pseudos, self.encut / HARTREE, **options,
                    on_step=on_step if writer.on else None,
                )  # fmt: skip
            rescued, tries = None, 1
            while True:
                top = float(r["top_occupation"])
                short, other = _too_few(r, self.sigma, len(kinds))
                if hot and r["converged"]:
                    short, other = top > hot_left, False
                if grows and short and tries < _HOT_TRIES:
                    # of a fixed total moment the higher of the two levels
                    level = float(np.nanmax(r.get("spin_fermi_levels", r["fermi"])))
                    count = int(r["bands"]) // (2 if spinors else 1)
                    more = _more_hot_bands(
                        count, np.asarray(r["eigenvalues"]) * HARTREE,
                        level * HARTREE, volume, reach,
                    )  # fmt: skip
                    if not hot:
                        # those above half the cutoff the plane waves no longer hold
                        more = max(more, count + max(4, math.ceil(0.1 * count)))
                        waves = _FREE_STATES * volume * self.encut**1.5
                        more = min(more, int(0.5**1.5 * waves))
                    if more > count:
                        tries += 1
                        count = more
                        options["bands"] = 2 * count if spinors else count
                        # from the density of the field with fewer where they
                        # lacked only a tail; else as at first, from the first
                        # moments, as it may be of another state
                        afresh = not r["converged"] or (other and rescued is None)
                        writer.note(
                            f"{top:.1e} of a full band in the highest band, "
                            f"{options['bands']} bands from here"
                            + (", from the start again" if afresh else "")
                        )
                        if afresh:
                            if self.restart:  # what the last field left is none
                                self.__state = None
                                options["state"] = self.__restart_state()
                            start = {}
                        else:
                            start = dict(start_density=r["density"], start_becsum=r.get("becsum"),
                                         first_tolerance=_STARTED_TOLERANCE)  # fmt: skip
                        r = scf.run(
                            cell / BOHR, fractional, kinds, pseudos, self.encut / HARTREE,
                            **dict(options, **start), on_step=on_step if writer.on else None,
                        )  # fmt: skip
                        if rescued is not None and r["converged"]:
                            # with its settings: now a free field, also where the
                            # relaxation of the moments ended in a held one
                            for kept in (rescued, rescued.get("relaxation")):
                                if kept is not None:
                                    kept["returned"] = "free"
                        continue
                # a field that goes on from a converged one, for a response,
                # keeps to its state
                if self.rescue and rescued is None and self.__continued is None and not (
                    r["converged"] and _possible(r, moments, electrons)
                ):  # fmt: skip
                    r, rescued = self.__rescue(
                        r, options, cell, fractional, kinds, pseudos, electrons, writer,
                        on_step if writer.on else None,
                    )  # fmt: skip
                    continue
                break
            if hot and r["converged"] and top > hot_left:
                raise CalculationFailed(
                    f"{r['bands']} bands still leave {top:.1e} of a full band in the "
                    f"highest at an electron temperature of {self.electron_temperature:g} K"
                )
            if hot or tries > 1:
                self.__hot_bands[(len(kinds), most)] = count
                if record:
                    record["arguments"]["bands"] = int(options["bands"])
            constraint_steps = 1
            if "constraint" in options and self.constrain_moments != "penalty":
                # the multipliers, step by step, until the moments are the targets
                targets = options["constraint"]["targets"]
                multipliers = np.zeros_like(targets)
                strength = options["constraint"]["strength"]
                while r["converged"]:
                    off = r["constraint_moments"] - targets
                    if np.abs(off).max() < _CONSTRAINT_TOLERANCE:
                        break
                    if constraint_steps == _CONSTRAINT_STEPS:
                        raise CalculationFailed(
                            f"the moments did not reach their targets in {constraint_steps} "
                            f"steps of the multipliers, {np.abs(off).max():.1e} Bohr magnetons "
                            "away: raise constraint_strength"
                        )
                    multipliers = multipliers + 2.0 * strength * off
                    more = dict(options, start_density=r["density"], start_becsum=r.get("becsum"),
                                first_tolerance=_STARTED_TOLERANCE)  # fmt: skip
                    more["constraint"] = dict(
                        options["constraint"], multipliers=multipliers
                    )
                    r = scf.run(
                        cell / BOHR, fractional, kinds, pseudos, self.encut / HARTREE, **more,
                        on_step=on_step if writer.on else None,
                    )  # fmt: skip
                    constraint_steps += 1
            relaxed = None
            if not r["converged"] and self.relax_moments and _relaxes(r, options):
                r, relaxed = self.__relax_moments(
                    r, options, cell, fractional, kinds, pseudos,
                    on_step if writer.on else None,
                )  # fmt: skip
                if relaxed["returned"] == "held":
                    warnings.warn(
                        "the free field after the relaxation of the moments did not converge in "
                        f"{relaxed['free_steps']} steps; the result is the last held field, whose largest "
                        f"field is {relaxed['fields'][-1]:.1e} eV per Bohr magneton, its energy less that of "
                        "the constraint (last['moment_relaxation']['returned'] is 'held')",
                        stacklevel=2,
                    )
            elif rescued is not None:
                relaxed = rescued.pop("relaxation", None)
        except MemoryError as error:
            writer.end(f"stopped: {type(error).__name__}: {error}")
            raise MemoryError(
                self.__out_of_memory(
                    cell,
                    mesh,
                    kinds,
                    pseudos,
                    moments,
                    options["bands"] if grows else None,
                )  # fmt: skip
            ) from error
        except ValueError as error:
            writer.end(f"stopped: {type(error).__name__}: {error}")
            if self.electron_temperature is None or "plane waves" not in str(error):
                raise
            raise InvalidParameter(
                f"an electron temperature of {self.electron_temperature:g} K takes "
                f"{options['bands']} bands, more than the plane waves of encut: a higher "
                "encut holds them"
            ) from error
        except BaseException as error:
            writer.end(f"stopped: {type(error).__name__}: {error}")
            raise
        elapsed = time.perf_counter() - began
        if not r["converged"]:
            steps = len(r["energies"])
            writer.end(f"not converged in {steps} steps, {elapsed:.2f} s")
            tail = ", ".join(
                f"{e * HARTREE:.8f} eV ({a * HARTREE:.1e})"
                for e, a in zip(r["energies"][-4:], r["accuracy"][-4:])
            )
            raise CalculationFailed(
                f"the self-consistent field did not converge in {steps} steps; the last "
                f"energies (and the Hartree energies of the change of the density): {tail}"
                + (_HYBRID_HINT if "hybrid_steps" in r else "")
                + self.__rescue_hint(rescued)
            )
        # a field that ran away and settled where no density can be: more
        # magnetization in absolute value than there are electrons (a density that
        # is slightly negative somewhere has a little more when all are parallel)
        if not _possible(r, moments, electrons):
            writer.end(
                f"unphysical: absolute magnetization above {electrons:g} electrons"
            )
            raise CalculationFailed(
                "the self-consistent field converged to a state no density can have: an "
                f"absolute magnetization of {float(r['absolute_magnetization']):.1f} Bohr "
                f"magnetons for {electrons:g} electrons, where the steps ran away; a "
                "smaller mixing and magnetic_mixing (such as 0.2 and 0.3) keep them"
                + self.__rescue_hint(rescued)
            )
        energy = float(r["energy"]) * HARTREE
        forces = r["forces"] * HARTREE / BOHR
        virial = None
        basis = None
        if stress:
            virial = -r["strain_derivative"] * HARTREE
            if self.basis_correction is not False:
                # the Pulay stress: at a fixed cutoff a strained cell has the
                # plane waves of a cutoff strained alike, dln(cutoff) = -2/3
                # dln(V), which the derivative at fixed Miller indices lacks
                if self.basis_correction is True:
                    derivative = self.__basis_derivative(
                        r, cell, fractional, kinds, pseudos, options
                    )
                else:
                    derivative = self.basis_correction * len(system)
                basis = (derivative / len(system), -2.0 / 3.0 * derivative * np.eye(3))
                virial = virial + basis[1]
        gas = None
        if corrected:
            # the electrons above the bands, a free gas in the same volume
            gas = self.__free_gas(r, abs(float(np.linalg.det(cell))), spinors)
            energy += gas["free_energy"]
            if virial is not None:
                virial = virial + gas["pressure"] * system.box.volume * np.eye(3)
        # moments that were started and are gone: the state without spin
        lost = False
        if moments is not None:
            magnetic = int(
                np.count_nonzero(
                    np.linalg.norm(moments.reshape(len(elements), -1), axis=1)
                )
            )
            # not of a fixed total moment spread over the atoms as their start
            lost = (
                magnetic > 0
                and float(r["absolute_magnetization"]) < _LOST_MOMENT * magnetic
                and not (fixed_moment is not None and self.magmoms is None)
            )
        # a rescued field warns of itself
        other_state = self.__other_state(
            r, elements, record, followed and rescued is None, retried
        )
        if writer.on:
            if other_state is not None:
                writer.note(other_state)
            largest = float(np.linalg.norm(forces, axis=1).max())
            summary = (
                f"converged in {int(r['iterations'])} steps, {elapsed:.2f} s"
                + ("; from the last ground state" if r["restarted"] else "")
                + (
                    f"; from the ground state of {os.fspath(self.start)}"
                    if started is not None
                    else ""
                )
                + f"; energy {energy:.6f} eV, largest force {largest:.6f} eV/Å"
            )
            if virial is not None:
                pressure = np.trace(virial) / (3 * system.box.volume)
                summary += f", pressure {pressure * units.EV_PER_A3_TO_GPA:.4f} GPa"
            if gas is not None:
                summary += (
                    f"; of the energy {gas['free_energy']:.6f} eV by electrons above "
                    "the bands as a free gas"
                )
            if fixed_moment is not None:
                up, down = (float(x) * HARTREE for x in r["spin_fermi_levels"])
                summary += (
                    f"; total magnetization {fixed_moment:g} Bohr magnetons, Fermi "
                    f"levels {up:.6f} eV of spin up and {down:.6f} eV of spin down"
                )
            if "excitation" in r:
                summary += "; excited state"
                if "ground_energy" in r:
                    above = energy - float(r["ground_energy"]) * HARTREE
                    summary += f", {above:.6f} eV above the ground state"
                summary += ", orbitals " + ", ".join(
                    f"{o['orbital']} of spin {o['spin']} in band {o['band']} "
                    f"(occupation {o['occupation']:g}, {o['energy'] * HARTREE:.6f} eV, "
                    f"overlap {o['overlap']:.3f})"
                    for o in r["excitation"]
                )
            if lost:
                summary += "; the moments it started with are gone"
            if rescued is not None:
                summary += f"; rescued by {rescues.SAID[rescued['remedy']]}"
            summary += (
                f"; energies of the output and the input density "
                f"{float(r['energy_difference']) * HARTREE:.1e} eV apart"
            )
            writer.end(summary)
        overlap, closest = _core_overlap(
            system, kinds, [pp.core_radius * BOHR for pp in pseudos]
        )
        if overlap > _CORE_OVERLAP and not self.__overlap_told:
            self.__overlap_told = True  # once, not at each step of a dynamics
            i, j, d = closest
            a, b = elements[i], elements[j]
            warnings.warn(
                f"atoms {i} ({a}) and {j} ({b}) are {d:.3f} Å apart, and the cores of "
                f"their pseudopotentials reach {d / (1.0 - overlap):.3f} Å: they overlap "
                f"by {100 * overlap:.0f} %, where forces and pressures may be wrong; "
                "pseudopotentials with smaller core radii hold closer atoms. This "
                "calculator tells it once, last['core_overlap'] each time",
                stacklevel=2,
            )
        if other_state is not None and not self.__state_told:
            self.__state_told = True
            warnings.warn(
                f"{other_state}. The energy and the forces may not go on from those before, "
                "and neither state need be the lowest: compute the last atoms again without "
                "restart from several first moments and compare the energies"
                + (
                    ""
                    if fixed_moment is not None
                    else ", or hold the moment with total_magnetization"
                )
                + ". This calculator tells it once, its log each time",
                stacklevel=2,
            )
        self.last = {
            "calculation": number,
            "iterations": int(r["iterations"]),
            "davidson": int(np.sum(r["davidson"])),
            "restarted": bool(r["restarted"]),
            "operations": int(r["operations"]),
            "fermi": float(r["fermi"]) * HARTREE,
            "charge": self.charge,
            "electrons": float(r["electrons"]),
            # of a functional of the temperature, whose own entropy counts too
            "entropy": (float(r["entropy"]) + float(r["xc_entropy"])) * HARTREE
            + (0.0 if gas is None else gas["entropy"]),
            "xc_entropy": float(r["xc_entropy"]) * HARTREE,
            "bands": int(r["bands"]),
            "top_occupation": float(r["top_occupation"]),
            "electrons_above": float(r["electrons_above"]),
            "energy_difference": float(r["energy_difference"]) * HARTREE,
            "core_overlap": overlap,
            "net_force": r["net_force"] * HARTREE / BOHR,
            "kpoints": mesh,
            "grid": tuple(r["grid"]),
            "provenance": {
                "pseudopotentials": {e: pp.digest for e, pp in zip(species, pseudos)},
                "encut": self.encut,
                "ecutrho": self.ecutrho,
                "kpoints": mesh,
                "smearing": self.smearing,
                "sigma": self.sigma,
                "functional": self.functional or scf.functional_of(pseudos),
                "spins": int(r["spins"]),
                "grid": tuple(r["grid"]),
                "bands": int(r["bands"]),
                "hubbard": dict(self.hubbard),
                "kernels": r["kernels"],
            },
            "parameters": record,
            "single_steps": int(np.sum(r.get("single", 0))),
            "gpu_memory": {
                name: float(np.max(r["memory"][key])) / 2**20
                for name, key in (
                    ("in_use", "in_use"),
                    ("reserved", "reserved"),
                    ("device", "device_used"),
                )
            },
        }
        if self.electron_temperature is not None:
            if gas is not None:
                gas["pressure"] *= units.EV_PER_A3_TO_GPA
            self.last["free_gas"] = gas
        # what a pass at this density on other k-points needs
        self.__fixed = {
            "cell": cell / BOHR,
            "reciprocal": 2 * math.pi * np.linalg.inv(cell).T,
            "positions": fractional,
            "kinds": kinds,
            "pseudos": pseudos,
            # the files as read, fully relativistic ones with their j
            "files": files,
            "moments": moments,
            "charge": self.charge,
            "spin_orbit": self.spin_orbit,
            "density": r["density"],
            "kinetic_density": r.get("kinetic_density"),
            # the occupations of the projectors of PAW and DFT+U, whose
            # strengths a pass at this density takes from them
            "becsum": r.get("becsum")
            if any(pp.paw is not None for pp in pseudos) or options.get("hubbard")
            else None,
            "hubbard": options.get("hubbard"),
            "grid": tuple(r["grid"]),
            "smooth_grid": tuple(r["smooth_grid"]),
            "density_cutoff": ecutrho / HARTREE,
            # the k-points of the field, their weights and the occupations of
            # their bands (spins, k-points, bands), for the populations
            "kpoints": np.asarray(r["kpoints"], dtype=float),
            "weights": np.asarray(r["weights"], dtype=float),
            # the mesh of the field (counts along the reciprocal vectors)
            "mesh": np.asarray(mesh, dtype=np.int32),
            "occupations": np.asarray(r["occupations"], dtype=float).reshape(
                2 if int(r["spins"]) == 2 else 1, len(r["kpoints"]), -1
            ),
            "spins": int(r["spins"]),
            "bands": int(r["bands"]),
            "fermi": float(r["fermi"]) * HARTREE,
            "energy": energy,  # eV
            # -TS of the occupations in it, eV
            "entropy": float(r["entropy"]) * HARTREE,
            "total_magnetization": fixed_moment,
            "excited": self.excitation is not None,
            "symmetric": int(r["operations"]) > 1,
            "dipole": options.get("dipole"),
            # whether the energy has the free gas above the bands
            "free_gas": gas is not None,
            # of HSE06 the bands whose exact exchange its bands feel
            "held_exchange": r.get("held_exchange"),
        }
        if "mesh" in r:
            # symmetric spinors: the whole mesh, each k-point with the
            # occupations of its irreducible one, as the populations of
            # spinors take no symmetry
            mesh = r["mesh"]
            self.__fixed["kpoints"] = mesh["kpoints"]
            self.__fixed["weights"] = np.full(
                len(mesh["kpoints"]), 1.0 / len(mesh["kpoints"])
            )
            self.__fixed["occupations"] = self.__fixed["occupations"][:, mesh["star"]]
        if fixed_moment is not None:
            self.last["fermi_levels"] = (
                np.asarray(r["spin_fermi_levels"], dtype=float) * HARTREE
            )
            self.last["total_magnetization"] = fixed_moment
        if "excitation" in r:
            self.last["excitation"] = [
                dict(o, energy=o["energy"] * HARTREE) for o in r["excitation"]
            ]
            if "ground_energy" in r:
                self.last["ground_energy"] = float(r["ground_energy"]) * HARTREE
                self.last["excitation_energy"] = energy - self.last["ground_energy"]
        if basis is not None:
            self.last["basis_derivative"], self.last["basis_correction"] = basis
        if "dipole" in options:
            self.last["dipole"] = float(r["dipole"]) * BOHR
        if "hubbard_energy" in r:
            self.last["hubbard_energy"] = float(r["hubbard_energy"]) * HARTREE
            self.last["hubbard_occupations"] = r["hubbard_occupations"]
        # of a hybrid the exact exchanges made, and the energy of the last
        if "hybrid_steps" in r:
            self.last["hybrid_steps"] = int(r["hybrid_steps"])
            self.last["exchange_energy"] = float(r["exchange_energy"]) * HARTREE
        if r["spins"] == 4:
            # noncollinear: the vector of the cell, the vectors of the atoms
            self.last["magnetization"] = np.asarray(r["magnetization"], dtype=float)
            self.last["absolute_magnetization"] = float(r["absolute_magnetization"])
            self.last["held_steps"] = int(np.sum(r["held"]))
            self.last["moments_lost"] = bool(lost)
        if r["spins"] == 4 and radius is not None:  # magnetized, not spin-orbit alone
            self.last["magnetic_moments"] = np.stack(
                [
                    moments_of.magnetic_moments(
                        r["density"][c] / BOHR**3, cell, fractional @ cell, radius
                    )
                    for c in (1, 2, 3)
                ],
                axis=1,
            )
            if self.spin_spiral is not None:
                # those of the frame that turns with the spiral turned to the
                # one that turns with it about each atom: of atom I by 2 pi q . x_I
                angle = 2 * np.pi * (fractional @ np.asarray(self.spin_spiral))
                m = self.last["magnetic_moments"]
                c, s = np.cos(angle), np.sin(angle)
                self.last["magnetic_moments"] = np.column_stack(
                    [c * m[:, 0] - s * m[:, 1], s * m[:, 0] + c * m[:, 1], m[:, 2]]
                )
            self.last["moment_radius"] = float(radius)
        if self.spin_spiral is not None:
            self.last["spin_spiral"] = np.asarray(self.spin_spiral, dtype=float)
            if self._first_order:
                self.last["first_order"] = HARTREE * np.einsum(
                    "k,kb,kbai->ai", r["weights"], r["occupations"], r["band_couplings"]
                )
        if r["spins"] == 2:
            self.last["magnetization"] = float(r["magnetization"])
            self.last["absolute_magnetization"] = float(r["absolute_magnetization"])
            self.last["held_steps"] = int(np.sum(r["held"]))
            self.last["moments_lost"] = bool(lost)
            if relaxed is not None:
                self.last["moment_relaxation"] = relaxed
            # the density is (up, down) in electrons per bohr^3 on the grid of
            # the atoms' cell; the grid sums to r["magnetization"]
            m = (r["density"][0] - r["density"][1]) / BOHR**3
            self.last["magnetic_moments"] = moments_of.magnetic_moments(
                m, cell, fractional @ cell, radius
            )
            self.last["moment_radius"] = float(radius)
        if "magnetic_moments" in self.last:
            # those of the spheres of moment_radius, also where a constraint
            # gives the moments of its own spheres
            self.last["sphere_moments"] = self.last["magnetic_moments"]
        if "constraint_moments" in r:
            # the moments of the spheres of the constraint, of spinors vectors
            self.last["magnetic_moments"] = np.asarray(
                r["constraint_moments"], dtype=float
            )
            self.last["constraint_radii"] = (
                r["constraint_radii"] * constraints.OUTER * BOHR
            )
            self.last["constraint_energy"] = float(r["constraint_energy"]) * HARTREE
            self.last["constraint_fields"] = (
                np.asarray(r["constraint_fields"]) * HARTREE
            )
            self.last["constraint_steps"] = constraint_steps
        second = self.__hessian(r) if self.hessian else None
        if rescued is not None:
            if "magnetic_moments" in self.last and self.magmoms is not None:
                rescued.update(rescues.changes(moments, self.last["magnetic_moments"]))
            self.last["rescue"] = rescued
        spin_axis = (lambda a: a) if r["spins"] == 2 else (lambda a: a[None])
        # noncollinear: one set of bands, the density (n, mx, my, mz)
        density_axis = (lambda a: a) if r["spins"] != 1 else (lambda a: a[None])
        self.__ground = {
            "parameters": record,
            "elements": elements,
            "cell": np.array(cell, dtype=float),
            "positions": np.array(system["positions"], dtype=float),
            "energy": energy,
            "fermi": self.last["fermi"],
            "forces": forces,
            "density": density_axis(r["density"]) / BOHR**3,
            "kpoints": np.asarray(r["kpoints"], dtype=float),
            "weights": np.asarray(r["weights"], dtype=float),
            "eigenvalues": spin_axis(r["eigenvalues"]) * HARTREE,
            "occupations": spin_axis(r["occupations"]),
        }
        if "fermi_levels" in self.last:
            self.__ground["fermi_levels"] = self.last["fermi_levels"]
        if "becsum" in r:
            self.__ground["becsum"] = np.asarray(r["becsum"], dtype=float)
        if "magnetic_moments" in self.last:
            self.__ground["magnetic_moments"] = self.last["magnetic_moments"]
        per_atom = None
        if self.hirshfeld:
            per_atom = self.__hirshfeld(r, cell, fractional, kinds, pseudos, ecutrho)
        if self.bader:
            per_atom = (per_atom or {}) | self.__bader(
                r, cell, fractional, kinds, pseudos, ecutrho
            )
        if "magnetic_moments" in self.last:
            # the moments, and where they are held the force on each
            per_atom = dict(
                per_atom or {},
                magmoms=self.last["magnetic_moments"],
                sphere_moment=self.last["sphere_moments"],
            )
            if self.constrain_moments:
                per_atom["mforces"] = self.last["constraint_fields"]
            elif second is not None:  # of the free moments of a ground state
                per_atom["mforces"] = np.zeros(len(elements))
        # what is of the cell and not of an atom goes with each label too, with
        # the parameters how the field ended and what the moments are; the
        # memory, which is of the run, stays in last
        labelled: dict[str, Any] = dict(
            record,
            iterations=int(r["iterations"]),
            accuracy=float(r["accuracy"][-1]) * HARTREE,
        )
        if "magnetic_moments" in self.last:
            labelled["moments"] = {
                "magmoms": "constraint"
                if self.constrain_moments or second is not None
                else "sphere",
                "sphere_radius": self.last["moment_radius"],
            }
        if self.constrain_moments:
            labelled["energy_less_constraint"] = self.constrain_moments == "penalty"
        if rescued is not None:
            labelled["rescue"] = rescued
        info: dict[str, Any] = {"dft": labelled}
        if second is not None:
            labelled["hessian"] = second
            info["hessian"] = self.last["hessian"].ravel()
            info["hessian_projected"] = True
            if "moment_response" in self.last:
                info["moment_response"] = self.last["moment_response"]
        if self.rescue:  # of every label of a set, to choose by
            info["rescue"] = "none" if rescued is None else rescued["remedy"]
        info.update(
            {name: self.last[name] for name in _OF_THE_CELL if name in self.last}
        )
        if self.constrain_moments == "penalty":
            # minus mforces is the derivative by the moments of the energy
            # without that of the penalty; forces and virial are those of both,
            # at fixed targets and at fixed moments
            info["energy"] = energy - self.last["constraint_energy"]
        if self.electron_temperature is not None:
            if self.last["top_occupation"] > hot_left:
                warnings.warn(
                    f"the {self.last['bands']} bands given leave "
                    f"{self.last['top_occupation']:.1e} of a full band in the highest at "
                    f"an electron temperature of {self.electron_temperature:g} K, more "
                    f"than {hot_left:g}: without bands the calculator takes those "
                    "it needs",
                    stacklevel=2,
                )
            # bands of free electrons up to half the cutoff: 0.35 of its plane waves
            waves = _FREE_STATES * volume * self.encut**1.5
            held = self.last["bands"] / (2 if spinors else 1)
            if held > 0.5**1.5 * waves:
                warnings.warn(
                    f"the {self.last['bands']} bands of an electron temperature of "
                    f"{self.electron_temperature:g} K reach above half of encut, where "
                    "the plane waves no longer hold them well: a higher encut does",
                    stacklevel=2,
                )
        elif self.smearing != "fixed":
            above = float(r["electrons_above"])
            unknown = math.isnan(above)
            if _too_few(r, self.sigma, len(kinds))[0 if unknown else 1]:
                warnings.warn(
                    f"the {self.last['bands']} bands are too few: "
                    + (
                        f"the highest holds {self.last['top_occupation']:.1e} of a full band"
                        if unknown
                        else f"{above:.2g} electrons belong above them"
                    )
                    + ", and the energy, the moment and the forces may be those of "
                    "another state. Give more bands",
                    stacklevel=2,
                )
        apart = abs(self.last["energy_difference"])
        if not r["energies_agree"] and apart > self.tolerance and not self.__apart_told:
            self.__apart_told = True  # once, not at each step of a dynamics
            warnings.warn(
                "the self-consistent field met its tolerance, but the energies of its "
                f"last input and output densities differ by {apart:.1e} eV, more than "
                f"the tolerance of {self.tolerance:g} eV: the energy may be off by as "
                "much, or some times that. The magnetization may be close to changing "
                "into another state; other first magmoms or a wider smearing can help. "
                "This calculator tells it once, last['energy_difference'] each time",
                stacklevel=2,
            )
        weak = [o for o in self.last.get("excitation", ()) if o["overlap"] < 0.5]
        if weak:
            warnings.warn(
                "the excited state no longer has the orbitals it was given: "
                + ", ".join(
                    f"orbital {o['orbital']} of spin {o['spin']} is {o['overlap']:.2f} "
                    f"of band {o['band']}"
                    for o in weak
                )
                + ". It has mixed with other bands, or turned into the other partner of "
                "a degenerate level, and the energy is that of the band nearest to it",
                stacklevel=2,
            )
        if rescued is not None:
            warnings.warn(rescues.told(rescued), stacklevel=2)
        if lost:
            warnings.warn(
                f"the magnetic moments are gone: {magnetic} atoms started with moments "
                f"and the cell ends with an absolute magnetization of "
                f"{self.last['absolute_magnetization']:.4f} Bohr magnetons. This is the "
                "state without spin: the ground state of a cell that is not magnetic, "
                "otherwise a stationary state above it. If moments are expected, start "
                "from larger ones or from another pattern of signs (magmoms)",
                stacklevel=2,
            )
        return CalculatorResult(
            energy=energy,
            forces=forces,
            virial=virial,
            volume=system.box.volume,
            info=info,
            per_atom=per_atom,
            # of electrons at a temperature; that of a smearing is numerical
            entropy_term=(
                None if self.electron_temperature is None else self.last["entropy"]
            ),
        )

    def __basis_derivative(self, r, cell, fractional, kinds, pseudos, options) -> float:
        """dE/dln(encut) in eV of the field r: the central difference of the
        free energies of two more fields, at cutoffs of the plane waves and of
        the density higher and lower by e^(+-_BASIS_STEP), from its density.
        Both are on the FFT grids that hold the higher one, so that nothing
        but the plane waves differs between them."""
        from mdapy.calculators._dft import scf

        more = dict(options)
        more.update(
            stress=False, state=None, grid=None, smooth_grid=None,
            start_density=r["density"], start_becsum=r.get("becsum"),
        )  # fmt: skip
        energies = []
        for step in (_BASIS_STEP, -_BASIS_STEP):
            factor = math.exp(step)
            more["density_cutoff"] = options["density_cutoff"] * factor
            other = scf.run(
                cell / BOHR, fractional, kinds, pseudos, self.encut * factor / HARTREE, **more
            )  # fmt: skip
            if not other["converged"]:
                raise CalculationFailed(
                    "the field at another cutoff for the basis correction did not converge"
                )
            energies.append(float(other["energy"]))
            more["grid"], more["smooth_grid"] = (
                tuple(other["grid"]),
                tuple(other["smooth_grid"]),
            )
            more["start_density"] = scf.resampled(
                np.asarray(r["density"]), more["grid"]
            )
        return (energies[0] - energies[1]) / (2 * _BASIS_STEP) * HARTREE

    def __check_hessian(self, options, pseudos, moments, cell, fractional) -> None:
        """Refuses, before the field, what ``hessian`` does not take."""
        from mdapy.calculators._dft import moments as moments_of

        spinors = self.spin_orbit or np.ndim(moments) == 2
        spins = 4 if spinors else 1 if moments is None else 2
        self._check_response(
            {"hubbard": options["hubbard"], "pseudos": pseudos, "spins": spins},
            "hessian",
        )
        if moments is None:
            return
        if self.moment_radius is None:
            raise InvalidParameter(
                "hessian with magmoms needs moment_radius, the outer radius in Å of the "
                "spheres of the moments: the default follows the distances of the atoms"
            )
        most = moments_of.default_radius(cell, fractional @ cell)
        if self.moment_radius > most:
            raise InvalidParameter(
                f"the spheres of moment_radius {self.moment_radius:g} Å meet: two atoms "
                f"are {2 * most:.3f} Å apart"
            )

    def __hessian(self, r) -> dict[str, Any]:
        """The second derivatives of the energy at the field r, and with
        spin the moments of smooth spheres and their change, into ``last``;
        returns how they were made, for the label."""
        from mdapy.calculators._dft import constraint as constraints

        ground = self.__fixed
        assert ground is not None
        count, radii = len(ground["kinds"]), None
        if ground["spins"] == 2:
            radii = np.full(count, self.moment_radius / constraints.OUTER / BOHR)
        made: dict[str, Any] = {
            "method": "perturbation theory",
            "unit": "eV/Å²",
            "order": "1x 1y 1z 2x 2y 2z ...",
            "kpoints": [int(n) for n in ground["mesh"]],
            "irreducible_displacements": 3 * count,
        }
        if self.__unfolded is None:
            raw, change, crossing = self._dynamical(
                ground, ground["mesh"], np.zeros(3), raw=True, radii=radii
            )
        else:  # of all the atoms of the repeated cell
            raw, change, crossing, more = self.__unfolded(radii)
            made.update(more)
            count = len(raw) // 3
        raw = raw.real
        # the forces have their mean taken away: so do their derivatives, and
        # their change with a shift of all atoms, which only the grid makes
        rows = raw.reshape(count, 3, count, 3)
        kept = rows - rows.mean(axis=2, keepdims=True)
        kept = (kept - kept.mean(axis=0)).reshape(raw.shape)
        self.last["hessian"] = 0.5 * (kept + kept.T)
        label = made | {
            "asr_residual": float(np.abs(rows.sum(axis=2)).max()),
            "sym_error": float(np.abs(raw - raw.T).max()),
            "density_crossing": crossing,
        }
        if label["asr_residual"] > _HESSIAN_SHIFT_WARN:
            warnings.warn(
                f"a shift of all atoms together changes a force by "
                f"{label['asr_residual']:.2f} eV/Å², which should be zero: the density of a "
                "pseudopotential is too hard for the grid of the density. hessian is "
                "without this part, but keeps the error of the grid in the moves of the "
                "atoms against each other, as the forces do; try a higher ecutrho or "
                "another pseudopotential",
                stacklevel=2,
            )
        if radii is None:
            return label
        around = constraints.spheres(
            ground["cell"], ground["grid"], ground["positions"], radii, "smooth"
        )
        up, down = r["density"]
        volume = abs(np.linalg.det(ground["cell"]))
        self.last["magnetic_moments"] = constraints.moments(around, up - down, volume)
        change = change.reshape(count, count, 3)
        mean = change.mean(axis=1, keepdims=True)
        change = (change - mean).reshape(count, 3 * count)
        self.last["moment_response"] = change
        self.last["constraint_radii"] = np.full(len(radii), self.moment_radius)
        # they follow the atoms: the derivatives are not those at held moments
        label["moments"] = "relaxed"
        # the column of the frame that moment_response is the change of
        label["moment_response_of"] = "magmoms"
        label["moment_mean_residual"] = float(np.abs(mean).max())
        label["largest_moment_response"] = float(np.abs(change).max())
        label["radius"] = float(self.moment_radius)
        label["inner_radius"] = float(self.moment_radius / constraints.OUTER)
        return label

    def __bader(self, r, cell, fractional, kinds, pseudos, ecutrho):
        """Bader's charges, volumes (and moments) of the field r into last,
        and as the columns of the result."""
        from mdapy.calculators._dft import bader, scf

        bohr_cell = np.asarray(cell, dtype=float) / BOHR
        miller, _, _, _ = loader.module().sphere(
            bohr_cell, [0.0, 0.0, 0.0], ecutrho / HARTREE, tuple(r["grid"])
        )
        found = bader.analyze(
            r["density"], bohr_cell, fractional, kinds,
            np.array([pp.valence for pp in pseudos], dtype=float),
            miller, scf.form_factors(bohr_cell, pseudos, miller)[1],
        )  # fmt: skip
        self.last["bader_charges"] = found["charges"]
        self.last["bader_volumes"] = found["volumes"] * BOHR**3
        columns = {
            "bader_charge": found["charges"],
            "bader_volume": self.last["bader_volumes"],
        }
        if found["moments"] is not None:
            self.last["bader_moments"] = found["moments"]
            columns["bader_moment"] = found["moments"]
        return columns

    def __hirshfeld(self, r, cell, fractional, kinds, pseudos, ecutrho):
        """Hirshfeld's charges (and moments) of the field r into last, and
        as the columns of the result."""
        from mdapy.calculators._dft import hirshfeld, scf

        bohr_cell = np.asarray(cell, dtype=float) / BOHR
        miller, _, _, _ = loader.module().sphere(
            bohr_cell, [0.0, 0.0, 0.0], ecutrho / HARTREE, tuple(r["grid"])
        )
        # the free atoms of the files, as the documentation says
        atom_f = scf.form_factors(bohr_cell, pseudos, miller, neutral=False)[2]
        charges, moments = hirshfeld.partition(
            r["density"], miller, atom_f, fractional, kinds,
            np.array([pp.valence for pp in pseudos], dtype=float),
            abs(np.linalg.det(bohr_cell)),
        )  # fmt: skip
        self.last["hirshfeld_charges"] = charges
        columns = {"hirshfeld_charge": charges}
        if moments is not None:
            self.last["hirshfeld_moments"] = moments
            columns["hirshfeld_moment"] = moments
        return columns

    def _heated(self, temperature: float) -> "DFT":
        """A copy of this calculator at an electron temperature, which chooses
        its bands and starts each computation from its last; it writes the
        log of this one.

        Parameters
        ----------
        temperature : float64
            The temperature of the electrons in K.

        Returns
        -------
        DFT
            The copy, with nothing computed.
        """
        self._one_level("the properties of hot electrons take the electrons")
        other = self.__anew()
        other.restart = True
        other._reheat(temperature)
        return other

    def _for_small_strains(self, system: System) -> "DFT":
        """This calculator with ``kpoints``; else a copy with the mesh that
        ``kspacing`` gives the system, with nothing computed, which writes the
        log of this one: a mesh that changed between the strained cells would
        put the difference of the two meshes into their finite differences. A
        ground state ``start`` that this one has not used yet is also that of
        the copy, whose first computation takes it or raises."""
        if self.kpoints is not None:
            return self
        self.__log_writer()  # one for both
        other = self.__anew()
        other.start, other.__start = self.start, self.__start
        other.kpoints = self._kpoint_mesh(system)
        return other

    def __anew(self) -> "DFT":
        """A copy of these settings with nothing computed."""
        other = copy.copy(self)
        other.__state = other.__fixed = other.__ground = other.__start = None
        other.__followed = None
        other.__hot_bands = {}
        other.start = None
        other.hessian = False
        other.last = {}
        return other

    def __above_the_bands(self, spinors: bool, paw: bool) -> tuple[bool, float]:
        """Whether the electrons above the bands are added as a free gas at
        this electron temperature, and the most the highest band may hold. A
        warning, once, where the settings are not among those it is tested
        with, and the electrons are left out."""
        if self.sigma < _GAS_FROM:
            return False, _TOP_OCCUPATION
        untested = {
            f"functional={self.functional!r}": self.functional in ("hse", "r2scan"),
            "hubbard": bool(self.hubbard),
            "charge": self.charge != 0.0,
            "excitation": self.excitation is not None,
            "constrain_moments": bool(self.constrain_moments),
            "dipole_correction": self.dipole_correction is not None,
            "spin_spiral": self.spin_spiral is not None,
            "spin_orbit": self.spin_orbit,
            "noncollinear magmoms": spinors and not self.spin_orbit,
        }
        found = [name for name, given in untested.items() if given]
        if not found:
            part = (self.sigma - _HOT_CUT) / (_HOT_CUT_TO - _HOT_CUT)
            # the high bands of the PAW carbon tested are less those of free
            # electrons: 59 meV an atom off at 1e-4 and 20 eV, 1 at 1e-5
            part = 0.0 if paw else min(max(part, 0.0), 1.0)
            return True, _TOP_OCCUPATION * (
                _HOT_TOP_OCCUPATION / _TOP_OCCUPATION
            ) ** part
        if not self.__gas_told:
            self.__gas_told = True
            warnings.warn(
                "the electrons above the bands are left out of the energy, the entropy "
                f"and the pressure, which is not tested yet with {', '.join(found)}",
                stacklevel=3,
            )
        return False, _TOP_OCCUPATION

    def __free_gas(self, r: dict, volume: float, spinors: bool) -> dict[str, float]:
        """What the electrons above the bands of a field r add in a volume in
        Å³ (free_gas.py): free_energy, entropy (-T S) and energy in eV,
        pressure in eV/Å³, electrons those of the gas."""
        from mdapy.calculators._dft import free_gas

        eigenvalues = np.asarray(r["eigenvalues"], dtype=float)
        free, term, pressure, electrons = free_gas.correction(
            eigenvalues.reshape(-1, len(r["kpoints"]), eigenvalues.shape[-1]),
            r["weights"], r.get("spin_fermi_levels", r["fermi"]),
            volume / BOHR**3, self.sigma / HARTREE, spinors,
        )  # fmt: skip
        return {
            "free_energy": free * HARTREE,
            "energy": (free - term) * HARTREE,
            "entropy": term * HARTREE,
            "pressure": pressure * HARTREE / BOHR**3,
            "electrons": electrons,
        }

    def _reheat(self, temperature: float, bands: int | None = None) -> None:
        """Another electron temperature for the next computations, which go
        on from the state of the last.

        Parameters
        ----------
        temperature : float64
            The temperature of the electrons in K.
        bands : int32, optional
            The bands of each k-point and spin. Default those the temperature
            needs.
        """
        from mdapy.calculators._dft.scf import THERMAL

        self.sigma = _electron_sigma(temperature, self.functional in THERMAL)
        self.smearing = "fermi-dirac"
        self.electron_temperature = float(temperature)
        self.bands = bands

    def __out_of_memory(self, cell, mesh, kinds, pseudos, moments, bands=None) -> str:
        """What the bands of a configuration take on the GPU, and what the
        device holds besides, for the message of a run that ran out of its
        memory."""
        from mdapy.calculators._dft import scf

        volume = abs(np.linalg.det(cell)) / BOHR**3
        waves = volume * (2 * self.encut / HARTREE) ** 1.5 / (6 * math.pi**2)
        electrons = float(sum(pseudos[k].valence for k in kinds)) - self.charge
        electrons += abs(self.total_magnetization or 0.0)  # the spin with more
        spinors = np.ndim(moments) == 2 or self.spin_orbit
        count = self.bands or scf.bands_by_default(
            electrons,
            self.smearing,
            None if spinors or self.total_magnetization is not None else moments,
        )
        spins = 1 if moments is None or spinors else 2
        columns = 2 * count if spinors else count
        if (
            bands is not None
        ):  # those of an electron temperature, as the field took them
            columns = bands
        points = int(np.prod(mesh))
        gib = points * spins * columns * waves * 16 / 2**30
        message = (
            "the GPU ran out of memory: it holds the bands of every k-point and spin, "
            f"here up to {points} k-points x {spins} spins x {columns} bands of about "
            f"{waves:.0f} plane waves, {gib:.1f} GiB at most (time reversal and the "
            "symmetry of the crystal take fewer k-points), besides the projectors and "
            "the eigensolver"
        )
        # the failed run gave its memory back to the device, so what is not free
        # is held by the arrays the DFT of this process keeps (a restart state, other
        # calculators) or outside it: other processes on the GPU, other libraries
        # and the context of this process
        try:
            device = loader.module().memory()
        except Exception:  # the device cannot tell; the bands alone then
            device = None
        if device is not None:
            total, free, held = (device[k] / 2**30 for k in ("total", "free", "in_use"))
            message += (
                f"; of the {total:.1f} GiB of the device, {free:.1f} GiB are free now "
                f"that the run has stopped, the DFT of this process keeps {held:.1f} "
                f"GiB, and {max(total - free - held, 0.0):.1f} GiB are taken by other "
                "processes on the GPU, other libraries and the context of this process"
            )
        return message + (
            "; a larger kspacing, a lower encut, several GPUs sharing the k-points "
            "(comm) or fewer calculations sharing the GPU bring it down"
        )

    def __no_spiral(self) -> None:
        """InvalidParameter for what a spin spiral does not compute."""
        if self.spin_spiral is not None:
            raise InvalidParameter(
                "the electronic structure, phonons and the dielectric response of a spin spiral are not computed"
            )

    def _one_level(self, what: str) -> None:
        """The check of what takes one Fermi level for both spins.

        Parameters
        ----------
        what : str
            What takes it, the start of the message.

        Raises
        ------
        InvalidParameter
            With a fixed total moment, which has a Fermi level of each spin.
        """
        if self.total_magnetization is not None:
            raise InvalidParameter(
                f"{what} with one Fermi level, and total_magnetization holds one of "
                "each spin: leave total_magnetization out"
            )

    def _fixed_density(self, system: System) -> dict[str, Any]:
        """The self-consistent state of a system, for the bands at its
        density.

        Parameters
        ----------
        system : System
            As for ``compute``.

        Returns
        -------
        dict
            What ``_bands`` takes: the density and the cell it belongs to,
            with ``fermi`` (float64, eV), ``spins`` (int32, 4 of spinors) and
            ``bands`` (int32),
            ``reciprocal``, the (3, 3) float64 reciprocal lattice vectors in
            1/Å, ``density_cutoff`` (hartree), the ``kpoints``, ``weights``
            and ``occupations`` of the field, and ``symmetric`` (bool),
            whether the field used operations of the crystal besides the
            identity.
        """
        self.__no_spiral()
        # a field alone: no label with it
        hessian, self.hessian, self.__kinetic = self.hessian, False, True
        try:
            self.compute(system)
        finally:
            self.hessian, self.__kinetic = hessian, False
        return dict(self.__fixed)

    def _response_density(
        self, system: System, ground: dict[str, Any]
    ) -> dict[str, Any]:
        """The self-consistent state of a system converged as a response
        needs it, whatever ``tolerance`` is: the field goes on from its
        density until the density changes by less than 1e-12 eV.

        Parameters
        ----------
        system : System
            That of ``ground``.
        ground : dict
            The state of ``_fixed_density``, which ``_check_response`` let pass.

        Returns
        -------
        dict
            As ``_fixed_density`` returns; ``ground`` itself if its field was
            converged so.

        Raises
        ------
        CalculationFailed
            If the field does not converge.
        """
        if self.tolerance <= _RESPONSE_TOLERANCE:
            return ground
        self.__continued = ground
        try:
            return self._fixed_density(system)
        finally:
            self.__continued = None

    def _repeated_label(
        self, system: System, ground: dict[str, Any], unfolded: Any
    ) -> CalculatorResult:
        """The result of a cell with the label of its repeats, as
        ``hessian=True`` gives that of the cell.

        Parameters
        ----------
        system : System
            That of ``ground``.
        ground : dict
            The state of ``_response_density``, from which the field goes on.
        unfolded : callable
            Takes the inner radii (N,) float64 in bohr of the spheres of the
            moments, None without spin, and returns of the M atoms of the
            repeated cell the second derivatives (3 M, 3 M) float64 in eV/Å²
            as the response gives them, the change of the moments (M, 3 M)
            float64 in Bohr magnetons/Å or None, the part of points where a
            density crosses zero, and a dict of what else the label says.

        Returns
        -------
        CalculatorResult
            Energy, forces, virial and moments of the cell, and in ``info``
            the label of the repeated cell.
        """
        self.__no_spiral()
        hessian, self.hessian = self.hessian, True
        self.__continued, self.__unfolded = ground, unfolded
        try:
            return self.compute(system, ("energy", "forces", "virial"))
        finally:
            self.hessian = hessian
            self.__continued = self.__unfolded = None

    def _check_response(self, ground: dict[str, Any], response: str) -> None:
        """Refuses what a response does not take: the one place that knows.
        What a response leaves out of its pass it would leave out in silence.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``.
        response : str
            ``"dielectric"``, ``"phonons"``, ``"electron_phonon"``,
            ``"hessian"``, ``"dielectric_function"``, ``"rpa"``, ``"gw"``,
            ``"energy_loss"`` or ``"pair_exchange"``.

        Raises
        ------
        InvalidParameter
            With the names of the settings that it does not take, and of
            ``"gw"`` for a pseudopotential that splits a shell.
        """
        from mdapy.calculators._dft import scf

        functional = self.functional or scf.functional_of(ground["pseudos"])
        ultrasoft = any(pp.ultrasoft for pp in ground["pseudos"])
        settings = {
            "hubbard": bool(ground["hubbard"]),
            f'functional="{functional}"': functional in ("hse", "r2scan", *scf.THERMAL),
            "excitation": self.excitation is not None,
            "total_magnetization": self.total_magnetization is not None,
            "constrain_moments": bool(self.constrain_moments),
            "charge": self.charge != 0.0,
            "dipole_correction": self.dipole_correction is not None,
            "spin_orbit": self.spin_orbit,
            "spin_spiral": self.spin_spiral is not None,
            "noncollinear magmoms": ground["spins"] == 4 and not self.spin_orbit,
        }
        if response == "electron_phonon":
            settings["magmoms"] = ground["spins"] == 2
            settings["ultrasoft pseudopotentials or PAW datasets"] = ultrasoft
        if response == "dielectric_function":  # the bands of a pass, alone
            del settings["hubbard"]
            settings["hubbard with ultrasoft pseudopotentials or PAW datasets"] = (
                bool(ground["hubbard"]) and ultrasoft
            )
        if response == "pair_exchange":  # the bands of a pass, alone
            del settings["hubbard"]
            settings["relax_moments"] = self.relax_moments
        if response in ("rpa", "gw", "energy_loss", "pair_exchange"):
            if response != "energy_loss":
                settings["ultrasoft pseudopotentials or PAW datasets"] = ultrasoft
                settings["electron_temperature"] = self.electron_temperature is not None
            # occupations that do not fall with the energy of the band
            settings[f'smearing="{self.smearing}"'] = self.smearing in (
                "methfessel-paxton", "marzari-vanderbilt",
            )  # fmt: skip
        if response == "hessian":
            settings["relax_moments"] = self.relax_moments
            settings["comm"] = self.comm is not None and self.comm.Get_size() > 1
        refused = [name for name, given in settings.items() if given]
        if refused:
            instead = "; mdapy.properties.phonons.phonons displaces the atoms instead"
            raise InvalidParameter(
                f"{response} does not take {', '.join(refused)} yet"
                + (instead if response == "phonons" else "")
            )
        if response == "gw":
            self.__check_shells(ground["pseudos"])

    def __check_shells(self, pseudos: list) -> None:
        """Refuses pseudopotentials with d or f electrons whose shell is partly
        in the core: the exchange between the two would be that of the
        functional, and the levels move the wrong way.

        Parameters
        ----------
        pseudos : list
            Those of the field.

        Raises
        ------
        InvalidParameter
            With the element and the shells.
        """
        from mdapy.calculators._dft import gw
        from mdapy.elements import atomic_numbers

        for pp in pseudos:
            number = int(atomic_numbers([pp.element])[0])
            split = gw.split_shell(number, pp.valence)
            if split is not None:
                raise InvalidParameter(
                    f"gw: the pseudopotential of {pp.element} holds {split[0]} "
                    f"electrons and leaves {split[1]} in its core, where their "
                    "exchange with each other is lost. Take one that holds both: the "
                    "stringent table of PseudoDojo has them for Ga, Ge, As, Se, In, "
                    "Sn, Sb, Te, Tl, Pb, Bi and Po"
                )

    def __check_bands(
        self, ground: dict[str, Any], what: str, bands: bool = False
    ) -> None:
        """Refuses the settings whose part of the Hamiltonian a pass at the
        density of the field leaves out: the field that holds the moments, and
        but for the bands themselves the exact exchange, without which they
        would be those of PBE.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``.
        what : str
            What the pass gives, for the message.
        bands : bool, optional
            Whether it gives the bands alone, which feel the exact exchange of
            HSE06. Default False.

        Raises
        ------
        InvalidParameter
            With constrained moments, or HSE06.
        """
        from mdapy.calculators._dft import scf

        functional = self.functional or scf.functional_of(ground["pseudos"])
        if functional == "hse" and not bands:
            raise InvalidParameter(f'{what} does not take functional="hse" yet')
        if functional == "hse" and ground.get("held_exchange") is None:
            raise InvalidParameter(
                f'{what} does not take functional="hse" with more processes than '
                "the field has k-points (of each spin), which then share the bands"
            )
        if self.constrain_moments:
            raise InvalidParameter(
                f"{what} does not take constrain_moments yet: it would leave out the "
                "field that holds the moments"
            )

    def __rescue(
        self, r, options, cell, fractional, kinds, pseudos, electrons, writer, on_step
    ):
        """The field r that did not converge, or converged where no density can
        be, by the remedies of rescue.py one after another: the first field that
        converges, with its settings left in options and its record, or the last
        that failed, its record without a remedy."""
        from mdapy.calculators._dft import rescue, scf

        moments = options["magmoms"]
        rows = rescue.remedies(
            options["beta"], options["preconditioner"], options["max_iterations"],
            # a held field solves the free equations only to the size of its
            # fields: no ground state of second derivatives
            _relaxes(r, options) and not self.hessian,
        )  # fmt: skip
        first, started, tried = r, r, []
        steps = [len(r["energies"])]

        def leave(r):  # with restart, no field goes on from an impossible state
            if self.restart and r["converged"]:
                self.__state = None
                options["state"] = self.__restart_state()

        for i, (name, settings) in enumerate(rows):
            leave(r)
            how = "an impossible state" if r["converged"] else "not converged"
            writer.note(
                (f"{how} in {steps[-1]} steps; " if steps[-1] else "out of memory; ")
                + f"attempt {i + 2} of {len(rows) + 1}: {rescue.described(name, settings)}"
            )
            tried.append(name)
            record = None
            try:
                if name == "moments":
                    r, record = self.__relax_moments(
                        started, options, cell, fractional, kinds, pseudos, on_step
                    )
                    steps.append(int(record["steps"].sum()) + record["free_steps"])
                else:
                    r = scf.run(
                        cell / BOHR, fractional, kinds, pseudos, self.encut / HARTREE,
                        **dict(options, **settings), on_step=on_step,
                    )  # fmt: skip
                    steps.append(len(r["energies"]))
            except MemoryError:
                # the ranks of a communicator must do the same: only alone
                if self.comm is not None and self.comm.Get_size() > 1:
                    raise
                steps.append(0)
                continue
            possible = _possible(r, moments, electrons)
            if r["converged"] and possible:
                options.update(settings)
                found = {
                    "remedy": name,
                    "tried": tried,
                    "steps": steps,
                    "settings": rescue.named(settings),
                    "returned": "free" if record is None else record["returned"],
                    "above_first": rescue.above(
                        first["energies"], first["accuracy"], r["energy"], len(kinds)
                    ),
                }
                if record is not None:
                    found["relaxation"] = record
                return r, found
            # the relaxation starts from the field of the user's settings, but
            # not from one that ran away
            if not _possible(started, moments, electrons) and possible:
                started = r
        leave(r)
        return r, {"remedy": None, "tried": tried, "steps": steps}

    def __rescue_hint(self, rescued) -> str:
        """What the error of a field that failed says of rescue."""
        from mdapy.calculators._dft import rescue

        if rescued is not None and rescued["remedy"] is None:
            return ". Tried after it: " + ", ".join(
                f"{rescue.SAID[name]} ({n} steps)"
                for name, n in zip(rescued["tried"], rescued["steps"][1:])
            )
        if self.rescue or self.excitation is not None:
            return ""
        return ". rescue=True tries other settings, one after another"

    def __relax_moments(self, r, options, cell, fractional, kinds, pseudos, on_step):
        """The relaxation of the moments of a field r that did not converge,
        by proximal steps (relaxation.py): the free field after it and the
        record of its held fields."""
        from mdapy.calculators._dft import constraint as constraints
        from mdapy.calculators._dft import relaxation, scf

        lattice = cell / BOHR
        radii = constraints.inner_radii(lattice, fractional, kinds)
        found = constraints.spheres(
            lattice, tuple(r["grid"]), fractional, radii, "smooth"
        )
        density = np.asarray(r["density"])
        targets = constraints.moments(
            found, density[0] - density[1], abs(np.linalg.det(lattice))
        )
        first, lowest, highest = (x / HARTREE for x in _RELAX_STRENGTH)
        strengths = relaxation.Strengths(
            first, lowest, highest, quick=max(1, options["max_iterations"] // 2)
        )
        fields_ev, steps, used, start, tight, reached = [], [], [], r, False, False
        for _ in range(_RELAX_STEPS):
            held = dict(
                options, start_density=start["density"], start_becsum=start.get("becsum"),
                first_tolerance=_STARTED_TOLERANCE,
                constraint=dict(targets=targets, strength=strengths.strength, radii=radii),
            )  # fmt: skip
            if tight:
                held["energy_tolerance"] = options["energy_tolerance"] / 100
                held["density_tolerance"] = options["density_tolerance"] / 100
            last = scf.run(
                lattice,
                fractional,
                kinds,
                pseudos,
                self.encut / HARTREE,
                **held,
                on_step=on_step,
            )
            fields = np.asarray(last["constraint_fields"], dtype=float)
            used.append(strengths.strength * HARTREE)
            fields_ev.append(float(np.abs(fields).max()) * HARTREE)
            steps.append(len(last["energies"]))
            if last["converged"]:
                # the next targets the moments of this one, from its density
                start, targets = last, np.asarray(last["constraint_moments"])
                tight = tight or fields_ev[-1] < _RELAX_TIGHT
                if tight and fields_ev[-1] < _RELAX_TOLERANCE:
                    reached = True
                    break
            elif strengths.strength >= highest:
                break  # nothing stronger: the next would be this one again
            strengths.after(bool(last["converged"]), steps[-1])
        free = dict(options, start_density=start["density"], start_becsum=start.get("becsum"),
                    first_tolerance=_STARTED_TOLERANCE)  # fmt: skip
        r = scf.run(
            lattice,
            fractional,
            kinds,
            pseudos,
            self.encut / HARTREE,
            **free,
            on_step=on_step,
        )
        record = {
            "fields": np.array(fields_ev),
            "strengths": np.array(used),
            "steps": np.array(steps, dtype=np.int32),
            "free_steps": len(r["energies"]),
            "returned": "free",
        }
        if not r["converged"] and reached:
            # the free field wanders where the held one stands still: the held
            # field, whose fields vanish, is a solution of the free equations;
            # its energy less that of the constraint, its forces and stress
            # within terms of the size of the fields
            held = {k: v for k, v in start.items() if not k.startswith("constraint_")}
            held["energy"] = float(start["energy"]) - float(start["constraint_energy"])
            held["converged"] = True
            record["returned"] = "held"
            r = held
        return r, record

    def _mesh_error(self, ground: dict[str, Any], fold: int) -> dict[str, Any]:
        """The change of the band free energy of the field, at its potential,
        from its mesh of k-points to a denser one.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``.
        fold : int32
            How much denser along each reciprocal vector the mesh compared is.

        Returns
        -------
        dict
            ``correction`` float64 eV per atom, F(fold D) - F(D), and the
            ``mesh`` and the ``denser`` one (3,) int32.

        Raises
        ------
        InvalidParameter
            For HSE06, constrained moments, a fixed total moment, an
            excitation, or a fold below 2.
        CalculationFailed
            If a band does not converge.
        """
        self.__no_spiral()
        self._one_level("the error of the mesh takes the band free energy")
        if self.excitation is not None:
            raise InvalidParameter("the error of the mesh takes no excitation")
        self.__check_bands(ground, "the error of the mesh")
        if isinstance(fold, bool) or not isinstance(fold, int | np.integer) or fold < 2:
            raise InvalidParameter(
                f"fold must be an integer of 2 or more, not {fold!r}"
            )
        mesh = np.asarray(ground["mesh"], dtype=np.int32)
        denser = mesh * int(fold)
        free = [self.__band_free_energy(ground, counts) for counts in (mesh, denser)]
        return {
            "correction": (free[1] - free[0]) / len(ground["kinds"]),
            "mesh": mesh, "denser": denser,
        }  # fmt: skip

    def __band_free_energy(self, ground: dict[str, Any], counts: np.ndarray) -> float:
        """The sum of the energies of the electrons less the term of the
        smearing, eV per cell, at the potential of a field on another mesh
        through Gamma, each spin and band filled to one Fermi level, with the
        free gas above the bands where the energy of the field has it. The
        mesh is reduced by the operations that the field may use."""
        from mdapy.calculators._dft import symmetry as symmetries

        spins = ground["spins"]
        kpoints, weights = symmetries.mesh(
            counts, ground["cell"], ground["positions"], ground["kinds"],
            ground["moments"], spins == 4, symmetries.wanted(self.symmetry),
        )  # fmt: skip
        e = self._bands(ground, kpoints) / HARTREE
        # the states a band of one k-point holds, and those bands as rows
        most = 2.0 if spins == 1 else 1.0
        rows = np.ascontiguousarray(e.reshape(-1, e.shape[-1]))
        w = np.ascontiguousarray(np.tile(weights, len(e)))
        f, fermi, entropy, _ = loader.module().occupy(
            rows, w, _electrons(ground["pseudos"], ground["kinds"], ground["charge"]),
            most, self.smearing, self.sigma / HARTREE if self.smearing != "fixed" else 0.0,
        )  # fmt: skip
        band = float(most * np.sum(w[:, None] * np.asarray(f) * rows) + entropy)
        free = band * HARTREE
        if ground["free_gas"]:
            volume = abs(float(np.linalg.det(ground["cell"]))) * BOHR**3
            field = dict(eigenvalues=e, kpoints=kpoints, weights=weights, fermi=fermi)
            free += self.__free_gas(field, volume, spins == 4)["free_energy"]
        return free

    def _dielectric(
        self, ground: dict[str, Any], counts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The response of an insulator to a homogeneous electric field on a
        mesh through Γ, the bands in the potential of a self-consistent
        density.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``.
        counts : numpy.ndarray
            (3,) int32 wave vectors along each reciprocal lattice vector.

        Returns
        -------
        tuple of numpy.ndarray
            epsilon_inf, (3, 3) float64, and the Born effective charges,
            (N, 3, 3) float64 in e.

        Raises
        ------
        InvalidParameter
            With what ``_check_response`` refuses.
        CalculationFailed
            If a band or the response does not converge, or for a metal.
        """
        self._check_response(ground, "dielectric")
        from mdapy.calculators._dft import scf

        occupied = math.ceil(
            sum(ground["pseudos"][k].valence for k in ground["kinds"]) / 2
        )
        solved = max(ground["bands"], occupied + 4)
        self.__select_device()
        try:
            r = scf.run(
                ground["cell"], ground["positions"], ground["kinds"], ground["pseudos"],
                self.encut / HARTREE, density_cutoff=ground["density_cutoff"],
                kgrid=tuple(int(c) for c in counts), smearing=self.smearing,
                sigma=self.sigma / HARTREE, bands=solved, grid=ground["grid"],
                smooth_grid=ground["smooth_grid"], max_iterations=1, davidson_iterations=300,
                seed=self.seed, functional=self.functional, stress=False, symmetry=False,
                gamma=False, start_density=ground["density"],
                start_becsum=ground.get("becsum"), first_tolerance=_BAND_TOLERANCE,
                first_held=solved, dipole=ground["dipole"], magmoms=ground["moments"],
                spin_orbit=ground["spin_orbit"], dielectric=True, comm=self.comm,
            )  # fmt: skip
        except ValueError as error:
            if "insulator" in str(error):
                raise CalculationFailed(
                    f"no dielectric response of a metal: {error}"
                ) from None
            raise InvalidParameter(str(error)) from None
        if int(r["unconverged"][0]) > 0:
            raise CalculationFailed(
                f"{int(r['unconverged'][0])} bands did not converge"
            )
        if not r["dielectric_converged"]:
            raise CalculationFailed(
                "the response to the field did not converge "
                f"(residual {r['dielectric_residual']:.3g} hartree)"
            )
        return np.asarray(r["dielectric"]), np.asarray(r["born_charges"])

    def _dynamical(
        self,
        ground: dict[str, Any],
        counts: np.ndarray,
        q: np.ndarray,
        *,
        atoms: np.ndarray | None = None,
        operations: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        keep: bool = False,
        raw: bool = False,
        radii: np.ndarray | None = None,
        memory: float | None = None,
    ) -> Any:
        """The dynamical matrix at a wave vector by density-functional
        perturbation theory: the response of the bands of a mesh through Γ,
        in the potential of a self-consistent density, to the displacements
        of the atoms. By this process alone: of several, each takes wave
        vectors of its own (``ElectronicStructure.phonons``).

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``.
        counts : numpy.ndarray
            (3,) int32 wave vectors of the electrons along each reciprocal
            lattice vector.
        q : numpy.ndarray
            (3,) float64 the wave vector of the displacements in units of the
            reciprocal lattice vectors of the cell.
        atoms : numpy.ndarray, optional
            (A,) int64 the atoms displaced, in rising order. Default all.
        operations : tuple, optional
            A group of operations x → R x + t of the crystal that take ``q``
            to itself or to its opposite, each to within a reciprocal lattice
            vector, the mesh to itself, and each atom displaced to itself:
            the rotations (S, 3, 3) int64 and translations (S, 3) float64 on
            fractional coordinates, and (S,) bool whether each takes ``q`` to
            its opposite and is joined with time reversal. The bands are
            then those of the irreducible wave vectors of the mesh under
            them. Default none.
        keep : bool, optional
            Return the change of the potential too, every atom displaced (no
            ``atoms``). Default False.
        raw : bool, optional
            Return three: the matrix as the response gives it, not made
            Hermitian; with ``radii`` the change of the moments, else None;
            and how much of the response comes from points where the density
            of a spin crosses zero, float64 eV/Å². Default False.
        radii : numpy.ndarray, optional
            (N,) float64 inner radii in bohr of smooth spheres around the
            atoms, of a field with two spins: with ``raw`` the change of
            their moments comes too, (N, 3 N) Bohr magnetons/Å, float64 at Γ,
            else complex128: that of an atom in the cell at the lattice
            vector R by it times exp(iq·R). The columns of the atoms not
            displaced are zero.
        memory : float64, optional
            Bytes that the changes of the bands of the perturbations solved
            together may take on the GPU; more perturbations go one batch
            after another, with operations whole atoms, which costs up to
            twice the time. Default half of what the bands leave free of it.

        Returns
        -------
        numpy.ndarray
            (3 N, 3 N) complex128 the second derivatives of the energy of a
            cell by conj(u_Ia) and u_Jb in eV/Å², rows and columns 3 I + a,
            atom J of the cell at the lattice vector R moving by u_Jb
            exp(iq·R). Without ``atoms`` and ``operations`` made Hermitian;
            else the rows of the atoms displaced, zero elsewhere, with
            operations their sums over the irreducible wave vectors, which
            the operations carried through them and averaged make whole
            (``mdapy.properties._dynamical.complete``). With ``keep`` a pair
            of it and what ``_coupling_elements`` takes: (3 N, S, grid)
            complex128, the change of the Hartree and exchange-correlation
            potential of each displacement, hartree/bohr.

        Raises
        ------
        InvalidParameter
            With what ``_check_response`` refuses.
        CalculationFailed
            If a band or the response does not converge.
        """
        self._check_response(ground, "phonons")
        from mdapy.calculators._dft import scf
        from mdapy.calculators._dft import symmetry as symmetries

        _dft = loader.module()
        q = np.asarray(q, dtype=float).reshape(3)
        # at Γ the bands of -k are the conjugates of those of k: one of the two
        opposites = operations is None and not q.any()
        mesh, weights = _dft.monkhorst_pack(
            [int(c) for c in counts], [0.0, 0.0, 0.0], opposites
        )
        mesh, weights = np.asarray(mesh, dtype=float), np.asarray(weights, dtype=float)
        if operations is not None:
            # the irreducible wave vectors: k and R^-T k one, -R^-T k with time reversal
            turns = np.asarray(operations[0], dtype=np.int64)
            signs = np.where(np.asarray(operations[2], dtype=bool), -1, 1)
            mesh, weights = symmetries.irreducible(
                mesh, turns * signs[:, None, None], reversal=False
            )
        if q.any():  # the bands of each k + q after those of the mesh
            mesh = np.concatenate([mesh, mesh + q])
            weights = np.concatenate([weights, np.zeros(len(weights))])
        moved = len(ground["kinds"]) if atoms is None else len(atoms)
        occupied = math.ceil(
            sum(ground["pseudos"][k].valence for k in ground["kinds"]) / 2
        )
        # the bands that may hold electrons, converged, and a few above them
        # solved loosely, which converge last; of an insulator the full bands
        # alone: the response takes no empty one
        needed = (
            occupied if self.smearing == "fixed" else max(ground["bands"], occupied + 4)
        )
        # the perturbations solved together: their bare terms and the changes
        # of the bands, at every k-point
        volume = abs(np.linalg.det(ground["cell"]))
        waves = volume * (2 * self.encut / HARTREE) ** 1.5 / (6 * math.pi**2)
        states = waves * ground["spins"] * len(weights)
        each = 32.0 * needed * states / (2 if q.any() else 1)  # none at the k + q
        if memory is None:
            self.__select_device()
            device = _dft.memory()
            free = device["free"] + device["reserved"] - device["in_use"]
            memory = max(0.0, 0.5 * (free - 16.0 * (needed + 4) * states))
        # and on the host the history of the mixing of their potentials
        kept = 32.0 * np.prod(ground["grid"]) * ground["spins"] * _PHONON_HISTORY
        batch = min(int(memory // each), int(_PHONON_HISTORY_MEMORY // kept))
        batch = max(1, min(3 * moved, batch))
        if batch >= 3 or operations is not None:
            batch = max(3, batch - batch % 3)
        if keep and operations is not None:
            batch = 3 * moved  # the operations take any atom to any other
        phonon = {"q": q, "tolerance": _PHONON_TOLERANCE, "batch": batch,
                  "history": _PHONON_HISTORY, "time_reversal": opposites}  # fmt: skip
        phonon["keep"], phonon["radii"] = keep, radii
        if atoms is not None:
            phonon["atoms"] = [int(a) for a in atoms]
        if operations is not None:
            phonon["operations"] = operations
        self.__select_device()
        for _ in range(4):
            try:
                r = scf.run(
                    ground["cell"], ground["positions"], ground["kinds"],
                    ground["pseudos"], self.encut / HARTREE,
                    density_cutoff=ground["density_cutoff"],
                    kpoints=mesh, weights=weights, smearing=self.smearing,
                    sigma=self.sigma / HARTREE, bands=needed + max(4, math.ceil(0.1 * needed)),
                    grid=ground["grid"],
                    smooth_grid=ground["smooth_grid"], max_iterations=1,
                    davidson_iterations=300, seed=self.seed, functional=self.functional,
                    stress=False, symmetry=False, gamma=False,
                    start_density=ground["density"], start_becsum=ground.get("becsum"),
                    first_tolerance=_PHONON_BANDS,
                    first_held=needed, dipole=ground["dipole"], magmoms=ground["moments"],
                    spin_orbit=ground["spin_orbit"], phonon=phonon,
                )  # fmt: skip
            except ValueError as error:
                raise InvalidParameter(str(error)) from None
            except RuntimeError as error:
                if "more bands" not in str(error):
                    raise
                # the highest band holds electrons at some k + q
                needed += max(4, needed // 5)
                continue
            break
        else:
            raise CalculationFailed(
                f"{needed} bands still leave electrons in the highest one"
            )
        if int(r["unconverged"][0]) > 0:
            raise CalculationFailed(
                f"{int(r['unconverged'][0])} bands did not converge"
            )
        if not r["phonon_converged"]:
            raise CalculationFailed(
                "the response to the displacements did not converge "
                f"(residual {r['phonon_residual']:.3g} hartree)"
            )
        crossing = float(r["phonon_crossing"]) * (HARTREE / BOHR**2)
        if crossing > _CROSSING_WARN:
            warnings.warn(
                "the density of a spin swings through zero where there is little of it, "
                "as in a vacuum with ecutrho too low for the core charges, and the atoms' "
                "displacements move it across: the second derivatives of the energy, and "
                "the phonons, can be off by 0.1 eV/Å² and more. Raise ecutrho, to eight times "
                "encut for molecules",
                stacklevel=2,
            )
        matrix = np.asarray(r["dynamical"]) * (HARTREE / BOHR**2)
        if raw:
            change = r.get("moment_response")
            return matrix, None if change is None else change / BOHR, crossing
        if atoms is None and operations is None:
            matrix = 0.5 * (matrix + matrix.conj().T)
        return (matrix, r["phonon_potential"]) if keep else matrix

    def _coupling_elements(
        self,
        ground: dict[str, Any],
        kpoints: np.ndarray,
        q: np.ndarray,
        potential: np.ndarray,
        bands: int,
        *,
        memory: float = 1.0e9,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The elements of the first-order potentials of the displacements of
        a wave vector between the bands of any k and those of k + q.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``, without spin.
        kpoints : numpy.ndarray
            (K, 3) float64 wave vectors k in units of the reciprocal lattice
            vectors.
        q : numpy.ndarray
            (3,) float64 the wave vector of the displacements, that of
            ``potential``.
        potential : numpy.ndarray
            The change of the potential that ``_dynamical`` keeps.
        bands : int32
            Bands at each k and k + q, from the lowest.
        memory : float64, optional
            Bytes that the bands solved together may take on the GPU.
            Default 1e9.

        Returns
        -------
        tuple of numpy.ndarray
            (K, B) float64 the energies at k and at k + q in eV, and (K, 3 N,
            B, B) complex128 <k + q, m|dV/du_p|k, n> in eV/Å, n before m.

        Raises
        ------
        CalculationFailed
            If a band does not converge.
        """
        from mdapy.calculators._dft import scf

        q = np.asarray(q, dtype=float).reshape(3)
        kpoints = np.asarray(kpoints, dtype=float)
        sides = 2 if q.any() else 1
        solved = bands + max(4, math.ceil(0.1 * bands))
        volume = abs(np.linalg.det(ground["cell"]))
        waves = volume * (2 * self.encut / HARTREE) ** 1.5 / (6 * math.pi**2)
        step = max(1, int(memory // (16.0 * waves * solved * sides)))
        self.__select_device()
        parts = []
        for start in range(0, len(kpoints), step):
            k = kpoints[start : start + step]
            weights = np.full(len(k), 1.0 / len(k))
            if sides == 2:  # each k + q after them, of the weight zero
                k = np.concatenate([k, k + q])
                weights = np.concatenate([weights, np.zeros(len(weights))])
            r = scf.run(
                ground["cell"], ground["positions"], ground["kinds"],
                ground["pseudos"], self.encut / HARTREE,
                density_cutoff=ground["density_cutoff"],
                kpoints=k, weights=weights, smearing=self.smearing,
                sigma=self.sigma / HARTREE, bands=solved, grid=ground["grid"],
                smooth_grid=ground["smooth_grid"], max_iterations=1,
                davidson_iterations=300, seed=self.seed, functional=self.functional,
                stress=False, symmetry=False, gamma=False,
                start_density=ground["density"], first_tolerance=_PHONON_BANDS,
                first_held=bands, phonon={"q": q, "screened": potential},
            )  # fmt: skip
            if int(r["unconverged"][0]) > 0:
                raise CalculationFailed(
                    f"{int(r['unconverged'][0])} bands did not converge"
                )
            e = np.asarray(r["eigenvalues"])[:, :bands] * HARTREE
            half = len(k) // sides
            parts.append(
                (e[:half], e[-half:], r["phonon_elements"][0] * (HARTREE / BOHR))
            )
        first, second, elements = (np.concatenate(x) for x in zip(*parts))
        return first, second, elements

    def _bands(
        self,
        ground: dict[str, Any],
        kpoints: np.ndarray,
        bands: int | None = None,
        *,
        memory: float = 1.0e9,
        on_pass: Any = None,
        on_result: Any = None,
        shared: tuple[np.ndarray, ...] = (),
        extra: dict[str, Any] | None = None,
        symmetry: Any = False,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """The eigenvalues at any k-points in the potential of a
        self-consistent density, every band converged, in double precision.
        With a communicator of several processes each solves a block of the
        k-points, in order, and every process gets them all.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``.
        kpoints : numpy.ndarray
            (K, 3) float64 k-points in units of the reciprocal lattice
            vectors of the cell.
        bands : int32, optional
            Number of bands at each k-point. Default that of the
            self-consistent field.
        memory : float64, optional
            Bytes that the bands of the k-points solved together may take on
            the GPU; more k-points go in several passes. Default 1e9.
        on_pass : callable, optional
            Called after each pass with the index of its first k-point and
            the state that keeps its bands (``State.bands(spin, k)``, k
            counted from that first one), on the passes of this process.
            Default none.
        on_result : callable, optional
            Called after each pass with the index of its first k-point and
            what ``scf.run`` gave. Default none.
        extra : dict, optional
            Further arguments of ``scf.run``. Default none.
        symmetry : Symmetry, optional
            The operations that make the densities of each pass symmetric, of
            irreducible k-points. Default none.
        weights : numpy.ndarray, optional
            (K,) float64 weights of the k-points in the densities of each pass,
            which are those of its k-points alone with weights adding up to
            one. Default equal ones.
        shared : tuple of numpy.ndarray, optional
            Arrays that ``on_pass`` or ``on_result`` fills at the k-points of this process and
            leaves zero at the others: with several processes, summed over
            them at the end. Default none.

        Returns
        -------
        numpy.ndarray
            (S, K, B) float64 eigenvalues in eV, ascending at each k-point,
            S = 2 (up, down) with collinear spin, else 1 (of spinors too).

        Raises
        ------
        InvalidParameter
            For k-points that are not (K, 3) or bands that are not positive, with
            constrained moments, or HSE06 whose bands several processes shared.
        CalculationFailed
            If a band does not converge, on every process.
        """
        from mdapy.calculators._dft import scf

        self.__check_bands(ground, "the pass of the bands at the density", True)
        kpoints = np.ascontiguousarray(kpoints, dtype=float)
        if kpoints.ndim != 2 or kpoints.shape[1] != 3 or len(kpoints) == 0:
            raise InvalidParameter("kpoints must be (K, 3)")
        count = ground["bands"] if bands is None else int(bands)
        if count < 1:
            raise InvalidParameter(f"bands must be at least 1, not {bands!r}")
        cutoff = self.encut / HARTREE
        # bands above those asked for, and above those that hold the electrons
        # (one each of spinors, else two) for the occupations of the step,
        # converge last: solved loosely and dropped
        electrons = _electrons(ground["pseudos"], ground["kinds"], ground["charge"])
        # of a fixed total moment those of the spin with more electrons
        electrons += abs(ground.get("total_magnetization") or 0.0)
        least = math.ceil(electrons / (1 if ground["spins"] == 4 else 2) - 1e-9)
        base = max(count, least)
        solved = base + max(4, math.ceil(0.1 * base))
        volume = abs(np.linalg.det(ground["cell"]))
        waves = volume * (2 * cutoff) ** 1.5 / (6 * math.pi**2)
        # the sets of bands, and the components of each band
        sets = 2 if ground["spins"] == 2 else 1
        each = 16.0 * waves * solved * (1 if ground["spins"] == 1 else 2)
        step = max(1, int(memory // each))
        size, rank = (1, 0) if self.comm is None else (self.comm.Get_size(), self.comm.Get_rank())  # fmt: skip
        # the block of k-points of this process
        lo, hi = len(kpoints) * rank // size, len(kpoints) * (rank + 1) // size
        parts, failure = [np.zeros((sets, 0, count))], None
        with together(self.comm):
            self.__select_device()
            for first in range(lo, hi, step):
                last = min(first + step, hi)
                state = loader.module().State() if on_pass is not None else None
                r = scf.run(
                    ground["cell"], ground["positions"], ground["kinds"], ground["pseudos"],
                    cutoff,
                    density_cutoff=None if self.ecutrho is None else self.ecutrho / HARTREE,
                    kpoints=kpoints[first:last],
                    weights=None if weights is None
                    else weights[first:last] / weights[first:last].sum(),
                    smearing=self.smearing, sigma=self.sigma / HARTREE, bands=solved,
                    grid=ground["grid"], smooth_grid=ground["smooth_grid"],
                    max_iterations=1, davidson_iterations=300, seed=self.seed,
                    functional=self.functional, magmoms=ground["moments"],
                    spin_orbit=ground["spin_orbit"], stress=False,
                    symmetry=symmetry, gamma=False, start_density=ground["density"],
                    start_becsum=ground["becsum"], first_tolerance=_BAND_TOLERANCE,
                    start_tau=ground["kinetic_density"] if self.functional == "r2scan" else None,
                    first_held=count, state=state, dipole=ground["dipole"],
                    hubbard=ground.get("hubbard"), charge=ground["charge"],
                    total_magnetization=ground.get("total_magnetization"),
                    held_exchange=ground.get("held_exchange"), **(extra or {}),
                )  # fmt: skip
                if int(r["unconverged"][0]) > 0:
                    failure = (
                        f"{int(r['unconverged'][0])} bands did not converge at the k-points "
                        f"{first} to {last - 1}"
                    )
                    break
                if on_pass is not None:
                    on_pass(first, state)
                if on_result is not None:
                    on_result(first, r)
                e = np.asarray(r["eigenvalues"]) * HARTREE
                parts.append(e.reshape(sets, -1, solved)[:, :, :count])
        if size > 1:  # the failure of any process fails them all
            failure = next((f for f in self.comm.allgather(failure) if f), None)
        if failure is not None:
            raise CalculationFailed(failure)
        e = np.concatenate(parts, axis=1)
        if size > 1:
            e = np.concatenate(self.comm.allgather(e), axis=1)
            for array in shared:
                array[...] = self.comm.allreduce(array)
        return e

    def _rpa(
        self, ground: dict[str, Any], mesh: Any, exchange_mesh: Any,
        cutoff: float | None, frequencies: int,
    ) -> dict[str, Any]:  # fmt: skip
        """The exact exchange and the correlation energy of the random-phase
        approximation of a self-consistent field.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``, which ``_check_response`` let pass.
        mesh : array_like
            (3,) int32 wave vectors along each reciprocal lattice vector.
        exchange_mesh : array_like, optional
            The same of the exchange of an insulator; None for twice ``mesh``.
        cutoff : float64, optional
            The largest cutoff of the response in eV; None for half of
            ``encut``.
        frequencies : int32
            Number of imaginary frequencies.

        Returns
        -------
        dict
            ``exchange``, ``correlation``, ``error`` and ``semilocal``
            (float64, eV), ``cutoffs`` and ``correlations`` (C,) and
            ``frequencies`` (F,) float64 in eV, ``dielectric`` and ``bare``
            (F, 3, 3) float64 with and without local fields, ``plasma``
            (3, 3) float64 in eV², ``metal`` (bool), ``mesh`` and
            ``exchange_mesh`` (3,) int32 and ``bands`` (int32).

        Raises
        ------
        InvalidParameter
            For a cutoff that is not positive or above two thirds of
            ``encut``, or what the energy does not take.
        """
        from mdapy.calculators._dft import rpa, scf

        if cutoff is not None and not 0 < cutoff <= 2 / 3 * self.encut * (1 + 1e-9):
            raise InvalidParameter(
                "cutoff must be positive and at most two thirds of encut, "
                f"{2 / 3 * self.encut:g} eV, not {cutoff!r}"
            )
        self.__select_device()
        with together(self.comm):
            try:
                found = rpa.energy(
                    ground, self.functional or scf.functional_of(ground["pseudos"]),
                    self.encut / HARTREE, mesh, exchange_mesh,
                    None if cutoff is None else cutoff / HARTREE, frequencies,
                    self.smearing, self.sigma / HARTREE, self.comm, self.kernels,
                )  # fmt: skip
            except ValueError as error:
                raise InvalidParameter(f"rpa: {error}") from None
        for name in (
            "exchange", "correlation", "error", "semilocal", "cutoffs",
            "correlations", "frequencies",
        ):  # fmt: skip
            found[name] = found[name] * HARTREE
        found["plasma"] = found["plasma"] * HARTREE**2
        return found

    def _gw(
        self, ground: dict[str, Any], mesh: np.ndarray, kpoints: np.ndarray | None,
        bands: tuple[int, int] | None, cutoff: float | None,
    ) -> dict[str, Any]:  # fmt: skip
        """The quasiparticle energies of the one-shot GW approximation of a
        self-consistent field.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``, which ``_check_response`` let pass.
        mesh : numpy.ndarray
            (3,) int32 wave vectors along each reciprocal lattice vector.
        kpoints : numpy.ndarray, optional
            (K, 3) float64 those of the energies, points of the mesh; None for
            the ones that no operation relates.
        bands : tuple of int32, optional
            The first and the last band; None for four on each side of the gap.
        cutoff : float64, optional
            The largest cutoff of the response in eV; None for half of
            ``encut``.

        Returns
        -------
        dict
            ``energies``, ``errors``, ``kohn_sham``, ``exchange``,
            ``correlation``, ``semilocal`` (eV) and ``renormalization``
            (S, K, B) float64, ``kpoints`` (K, 3) float64, ``bands`` (2,),
            ``mesh`` (3,) and ``held`` (S,) int32, ``cutoffs`` (C,) float64 in
            eV, ``dielectric`` (3, 3) float64, ``tables``, of each spin, wave
            vector and band the energies and the self-energy (E,) float64 in
            eV, ``doubtful`` (S, K, B) bool, the states with a small
            ``renormalization`` or several solutions, and ``told``, a list of
            (spin, wave vector, band) of those that deserve a warning.

        Raises
        ------
        InvalidParameter
            For a cutoff that is not positive or above two thirds of
            ``encut``, or what the energies do not take.
        """
        from mdapy.calculators._dft import gw, scf

        if cutoff is not None and not 0 < cutoff <= 2 / 3 * self.encut * (1 + 1e-9):
            raise InvalidParameter(
                "cutoff must be positive and at most two thirds of encut, "
                f"{2 / 3 * self.encut:g} eV, not {cutoff!r}"
            )
        self.__select_device()
        with together(self.comm):
            try:
                found = gw.quasiparticles(
                    ground, self.functional or scf.functional_of(ground["pseudos"]),
                    self.encut / HARTREE, mesh, kpoints, bands,
                    None if cutoff is None else cutoff / HARTREE, self.comm,
                    self.kernels,
                )  # fmt: skip
            except ValueError as error:
                raise InvalidParameter(f"gw: {error}") from None
        for name in (
            "energies", "errors", "kohn_sham", "exchange", "correlation", "semilocal",
            "cutoffs",
        ):  # fmt: skip
            found[name] = found[name] * HARTREE
        found["tables"] = tuple(
            tuple(tuple((e * HARTREE, x * HARTREE) for e, x in k) for k in of_spin)
            for of_spin in found["tables"]
        )
        return found

    def _energy_loss(
        self, ground: dict[str, Any], mesh: np.ndarray, q: np.ndarray,
        energies: np.ndarray, broadening: float, cutoff: float, adiabatic: bool,
    ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """The inverse dielectric function at wave vectors and energies.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``, which ``_check_response`` let pass.
        mesh : numpy.ndarray
            (3,) int64 wave vectors along each reciprocal lattice vector.
        q : numpy.ndarray
            (Q, 3) float64 in units of the reciprocal lattice vectors.
        energies : numpy.ndarray
            (W,) float64 in eV.
        broadening : float64
            In eV.
        cutoff : float64
            That of the response in eV.
        adiabatic : bool
            Whether exchange and correlation respond.

        Returns
        -------
        tuple
            The inverse dielectric function (Q, W) complex128, and the
            electrons of the cell in its sum rule (Q,) float64.

        Raises
        ------
        InvalidParameter
            For what the response does not take.
        """
        from mdapy.calculators._dft import energy_loss, scf

        self.__select_device()
        with together(self.comm):
            try:
                return energy_loss.inverse_dielectric(
                    ground, self.functional or scf.functional_of(ground["pseudos"]),
                    self.encut / HARTREE, mesh, q, energies / HARTREE,
                    broadening / HARTREE, cutoff / HARTREE, adiabatic, self.smearing,
                    self.sigma / HARTREE, self.comm, self.kernels,
                )  # fmt: skip
            except ValueError as error:
                raise InvalidParameter(f"energy_loss: {error}") from None

    def _pair_exchange(
        self, system: System, kpoints: np.ndarray, mesh: np.ndarray, sites: np.ndarray,
        followers: np.ndarray, bands: int | None, on_wave: Any,
    ) -> dict[str, Any]:  # fmt: skip
        """The exchange interactions of the magnetic atoms of a collinear order,
        from the response of its field to small turns of the moments.

        Parameters
        ----------
        system : System
            The magnetic cell.
        kpoints : numpy.ndarray
            (3,) int64 the k-points of the bands.
        mesh : numpy.ndarray
            (3,) int64 the wave vectors, a divisor of them.
        sites : numpy.ndarray
            (S,) int64 the atoms whose moments are held.
        followers : numpy.ndarray
            (F,) int64 those whose moments follow.
        bands : int32, optional
            The bands of each spin.
        on_wave : callable
            Called with the number of each irreducible wave vector, how many
            there are, and the vector (3,) float64.

        Returns
        -------
        dict
            ``held`` (Q, S, S) complex128, the J of the wave vectors ``waves``
            (Q, 3) float64, with the part of an atom with itself; ``moments``
            and ``shares`` (S,) float64 in Bohr magnetons, those of the spheres
            and of all space shared among the sites; ``sum_rule`` (float64),
            ``bands`` (int), ``bonds`` (``transverse.bonds``, the values of J
            and of the bare one, the vectors in Å) and ``stars`` (B,) int64.
            Energies in meV.

        Raises
        ------
        InvalidParameter
            For what the response does not take.
        """
        from mdapy.calculators._dft import constraint, scf, symmetry, transverse

        ground = self._fixed_density(system)
        self._check_response(ground, "pair_exchange")
        ground = self._response_density(system, ground)
        positions = np.asarray(ground["positions"], dtype=float)
        kinds = np.asarray(ground["kinds"])
        cell = np.asarray(ground["cell"], dtype=float)
        if self.moment_radius is None:
            radii = constraint.inner_radii(cell, positions, kinds) * constraint.OUTER
        else:
            radii = np.full(len(kinds), self.moment_radius / BOHR)
        self.__select_device()
        with together(self.comm):
            try:
                found = transverse.pairs(
                    ground, self.functional or scf.functional_of(ground["pseudos"]),
                    self.encut / HARTREE, kpoints, mesh, sites, followers, radii, bands,
                    self.smearing, self.sigma / HARTREE, self.comm, self.kernels, on_wave,
                )  # fmt: skip
            except ValueError as error:
                raise InvalidParameter(f"pair_exchange: {error}") from None
        unit = 1e3 * HARTREE
        bonds = transverse.bonds(
            np.stack([found.held, found.bare]) * unit, found.waves, mesh, cell * BOHR,
            positions[sites],
        )  # fmt: skip
        operations = (
            symmetry.operations(cell, positions, kinds, ground["moments"])
            if ground["symmetric"]
            else symmetry.identity(len(kinds))
        )
        return {
            "held": found.held * unit, "waves": found.waves, "moments": found.moments,
            "shares": found.shares, "sum_rule": found.sum_rule * unit,
            "bands": found.bands, "bonds": bonds,
            "stars": transverse.stars(bonds, positions[sites], sites, operations),
        }  # fmt: skip

    def _velocities(
        self, ground: dict[str, Any], kpoints: np.ndarray, bands: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The bands at any k-points in the potential of a self-consistent
        density and the matrix elements of the velocity between them.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``.
        kpoints : numpy.ndarray
            (K, 3) float64 k-points in units of the reciprocal lattice
            vectors of the cell.
        bands : int32
            Number of bands at each k-point, from the lowest.

        Returns
        -------
        tuple of numpy.ndarray
            (S, K, B) float64 eigenvalues in eV, as ``_bands``, and (S, K, 3,
            B, B) complex128 the velocity times ħ in eV Å.

        Raises
        ------
        InvalidParameter
            As ``_check_response`` of ``"dielectric_function"``.
        CalculationFailed
            If a band does not converge.
        """
        self._check_response(ground, "dielectric_function")
        sets = 2 if ground["spins"] == 2 else 1
        out = np.zeros((sets, len(kpoints), 3, bands, bands), dtype=complex)

        def on_result(first: int, r: dict) -> None:
            part = r["velocities"]
            out[:, first : first + part.shape[1]] = part

        e = self._bands(
            ground, kpoints, bands, on_result=on_result, shared=(out,),
            extra={"velocities": True},
        )  # fmt: skip
        out *= HARTREE * BOHR
        return e, out

    def _real_time(
        self, system: System, field: np.ndarray | None = None, shift: bool = False,
        moving: bool = False,
    ) -> dict[str, Any]:  # fmt: skip
        """What a run in real time takes of a system, checked, before any
        computation.

        Parameters
        ----------
        system : System
            As for ``compute``.
        field : numpy.ndarray, optional
            (M, 3) float64 vectors that a uniform vector potential keeps to,
            for atoms at rest: the k-points are then those that the operations
            of the crystal that leave them as they are cannot make, and an
            electron temperature is taken. Default none, for moving atoms on
            the whole mesh.
        shift : bool, optional
            With field, the mesh of k-points shifted by half a step where the
            symmetry of the crystal stays. Default False.
        moving : bool, optional
            With field, for atoms that move: all k-points of the mesh.
            Default False.

        Returns
        -------
        dict
            The cell, atoms, pseudopotentials, k-points and the options of
            the self-consistent field, for ``_real_time_ground`` and
            ``_propagation``, and ``key``, a str that differs between two
            systems or calculators whose ground states differ.

        Raises
        ------
        InvalidParameter
            For a system that ``compute`` does not take, or a calculator with
            what the propagation lacks.
        """
        from mdapy.calculators._dft import scf, upf
        from mdapy.calculators._dft import symmetry as symmetries

        if "element" not in system.table.columns:
            raise MissingProperty("DFT needs the element column")
        if not all(system.box.pbc):
            raise InvalidParameter("DFT needs a box periodic along a, b and c")
        elements = system.table["element"].cast(str).to_list()
        species = list(dict.fromkeys(elements))
        files = [self.__pseudopotential(e) for e in species]
        pseudos = [upf.scalar_relativistic(pp) for pp in files]
        moments = self.__moments(elements)
        try:
            functional = self.functional or scf.functional_of(pseudos)
        except ValueError as error:
            raise InvalidParameter(str(error)) from None
        refused = {
            "ultrasoft or PAW pseudopotentials": any(pp.ultrasoft for pp in pseudos),
            f"the functional {functional!r}": functional
            not in ("lda_pw", "pbe_pw", "pbesol_pw"),
            "hubbard": bool(self.hubbard),
            "spin_orbit": self.spin_orbit,
            "spin_spiral": self.spin_spiral is not None,
            "noncollinear magmoms": np.ndim(moments) == 2,
            "total_magnetization": self.total_magnetization is not None,
            "excitation": self.excitation is not None,
            "constrain_moments": bool(self.constrain_moments),
            "relax_moments": bool(self.relax_moments),
            "rescue": self.rescue,
            "dipole_correction": self.dipole_correction is not None,
            "charge": self.charge != 0.0,
            "electron_temperature": self.electron_temperature is not None
            and field is None,
            # the electrons above the bands are then a free gas of the calculator
            f"an electron temperature of {_GAS_FROM / units.BOLTZMANN:.0f} K or more": self.electron_temperature
            is not None
            and field is not None
            and self.sigma >= _GAS_FROM,
            "an ecutrho above 4 encut": self.ecutrho is not None
            and self.ecutrho > 4 * self.encut * (1 + 1e-12),
        }
        if any(refused.values()):
            raise InvalidParameter(
                "electrons in real time take norm-conserving pseudopotentials with LDA, "
                "PBE or PBEsol, without spin or with collinear moments; not "
                + ", ".join(k for k, v in refused.items() if v)
            )
        cell = system.box.matrix / BOHR
        fractional = system.box.to_fractional(system["positions"]) % 1.0
        mesh = self.__mesh(system.box)
        options = dict(
            smearing=self.smearing, sigma=self.sigma / HARTREE, bands=self.bands,
            beta=self.mixing or (0.7 if moments is None else 0.4),
            kerker=self.kerker * BOHR, preconditioner=self.preconditioner,
            magnetic_beta=self.magnetic_mixing,
            energy_tolerance=self.tolerance / HARTREE,
            density_tolerance=self.tolerance / HARTREE,
            max_iterations=self.max_iterations, seed=self.seed, functional=functional,
            magmoms=moments, precision=self.precision, kernels=self.kernels,
        )  # fmt: skip
        parts = [
            elements, [pp.digest for pp in pseudos], mesh, self.encut, functional,
            self.smearing, self.sigma, self.bands, self.tolerance,
            None if moments is None else np.asarray(moments).tolist(),
            np.round(cell, 10).tolist(), np.round(fractional, 10).tolist(),
        ]  # fmt: skip
        kinds = [species.index(e) for e in elements]
        offset, group, points = (0.0, 0.0, 0.0), None, None
        if field is not None:
            crystal = symmetries.operations(cell, fractional, kinds, moments)
            if shift:
                offset = symmetries.half_step(crystal, mesh)
            # those that keep the field and the mesh through Gamma; the shifted
            # one with its images under them, which are as many irreducible ones
            group = symmetries.on_mesh(
                symmetries.keeping(crystal, field), mesh, (0.0, 0.0, 0.0)
            )
            full = loader.module().monkhorst_pack(list(mesh), list(offset), False)[0]
            points, weights = symmetries.completed(full, group.k_rotations())
            if symmetries.wanted(self.symmetry) and not moving:
                owner = symmetries.stars(points, group.k_rotations(), False)
                weights = np.bincount(owner, weights)[np.unique(owner)]
                points = points[np.unique(owner)]
            else:
                group = None
            points = (np.ascontiguousarray(points), np.ascontiguousarray(weights))
            parts += [offset, None if group is None else group.rotations.tolist()]
        shared = 1 if self.comm is None else self.comm.Get_size()
        pairs = (1 if moments is None else 2) * (
            math.prod(mesh) if points is None else len(points[1])
        )
        if shared > pairs:
            raise InvalidParameter(
                f"electrons in real time share the pairs of spin and k-point among the "
                f"processes: {shared} are more than the {pairs} of this mesh"
            )
        return {
            "cell": np.ascontiguousarray(cell),
            "positions": np.ascontiguousarray(fractional),
            "kinds": kinds, "pseudos": pseudos, "mesh": mesh, "options": options,
            "offset": offset, "symmetry": group, "points": points,
            "key": hashlib.sha256(json.dumps(parts).encode()).hexdigest(),
        }  # fmt: skip

    def _real_time_ground(
        self, taken: dict[str, Any], on_step: Any = None
    ) -> dict[str, Any]:
        """The ground state that a run in real time starts from, on the whole
        mesh of k-points, as with a moving atom neither the symmetry of the
        crystal nor that of k and -k holds; in a field on those that the
        operations that keep it leave.

        Parameters
        ----------
        taken : dict
            Of ``_real_time``.
        on_step : callable, optional
            Called after each step of the self-consistent field with its
            number (int32), the energy and the residual (float64, eV).
            Default none.

        Returns
        -------
        dict
            Arrays, for ``_propagation``: ``grid``, ``kpoints``, ``weights``,
            ``occupations``, and the bands of each spin and k-point, (bands,
            plane waves) complex128, as ``bands_0``, ``bands_1``, ...; of
            several processes those of its own rows, ``scf.own_rows``.

        Raises
        ------
        CalculationFailed
            If the field does not converge.
        MemoryError
            If the GPU has too little memory.
        """
        from mdapy.calculators._dft import scf

        self.__select_device()
        _dft = loader.module()
        group = taken["symmetry"]
        kpoints, weights = taken["points"] or _dft.monkhorst_pack(
            list(taken["mesh"]), [0.0] * 3, False
        )
        state = _dft.State()
        options, tries = dict(taken["options"]), 1
        volume = abs(float(np.linalg.det(taken["cell"]))) * BOHR**3
        reach = self.sigma * math.log(1.0 / _TOP_OCCUPATION)
        hot = self.electron_temperature is not None and self.bands is None
        if hot:
            electrons = sum(taken["pseudos"][s].valence for s in taken["kinds"])
            options["bands"] = max(
                _hot_bands(electrons, volume, reach),
                scf.bands_by_default(electrons, self.smearing, options["magmoms"]),
            )

        def step(number, energy, accuracy, *_):
            on_step(number, energy * HARTREE, accuracy * HARTREE)

        try:
            while True:
                r = scf.run(
                    taken["cell"], taken["positions"], taken["kinds"], taken["pseudos"],
                    self.encut / HARTREE, density_cutoff=4 * self.encut / HARTREE,
                    kpoints=np.ascontiguousarray(kpoints), weights=np.ascontiguousarray(weights),
                    symmetry=False if group is None else group, gamma=False, stress=False,
                    state=state, on_step=None if on_step is None else step, comm=self.comm,
                    **options,
                )  # fmt: skip
                top = float(r["top_occupation"])
                if not (hot and r["converged"]) or top <= _TOP_OCCUPATION:
                    break
                if tries == _HOT_TRIES:
                    raise CalculationFailed(
                        f"{r['bands']} bands still leave {top:.1e} of a full band in the "
                        f"highest at an electron temperature of {self.electron_temperature:g} K"
                    )
                options["bands"] = _more_hot_bands(
                    int(r["bands"]), np.asarray(r["eigenvalues"]) * HARTREE,
                    float(r["fermi"]) * HARTREE, volume, reach,
                )  # fmt: skip
                tries += 1
                state = _dft.State()
        except MemoryError as error:
            raise MemoryError(
                self.__out_of_memory(
                    taken["cell"] * BOHR, taken["mesh"], taken["kinds"], taken["pseudos"],
                    taken["options"]["magmoms"],
                )
            ) from error  # fmt: skip
        if not r["converged"]:
            raise CalculationFailed(
                f"the self-consistent field did not converge in {self.max_iterations} steps"
            )
        out = {k: np.asarray(r[k]) for k in ("grid", "kpoints", "weights")}
        out["occupations"] = np.asarray(r["occupations"]).reshape(
            -1, len(kpoints), np.shape(r["occupations"])[-1]
        )
        spins, bands = len(out["occupations"]), out["occupations"].shape[-1]
        for row in scf.own_rows(self.comm, spins * len(kpoints)):
            c = state.bands(*divmod(row, len(kpoints)))[1]
            out[f"bands_{row}"] = np.asarray(c)[:bands]
        return out

    def _propagation(
        self, taken: dict[str, Any], ground: dict[str, Any], velocities: np.ndarray,
        largest: float = 0.0, frozen: bool = False,
    ) -> Any:  # fmt: skip
        """The electrons of a ground state in real time, the atoms moving
        at constant velocities, or at rest in a vector potential.

        Parameters
        ----------
        taken : dict
            Of ``_real_time``.
        ground : dict
            Of ``_real_time_ground``.
        velocities : numpy.ndarray
            (N, 3) float64 in bohr per atomic unit of time.
        largest : float64, optional
            The largest vector potential of the run in atomic units. Default 0.
        frozen : bool, optional
            Whether the potential stays that of the start, for atoms at rest:
            independent electrons, without an energy. Default False.

        Returns
        -------
        Propagation
            Of the GPU part, in atomic units.
        """
        from mdapy.calculators._dft import scf

        self.__select_device()
        rows = len(ground["kpoints"]) * len(ground["occupations"])
        return scf.propagation(
            taken["cell"], taken["positions"], taken["kinds"], taken["pseudos"], velocities,
            ground, self.encut / HARTREE, 4 * self.encut / HARTREE,
            bands=[ground.get(f"bands_{i}") for i in range(rows)],
            functional=taken["options"]["functional"], kernels=self.kernels,
            field=largest, symmetry=taken["symmetry"], comm=self.comm, frozen=frozen,
        )  # fmt: skip

    def _force_theorem(
        self, ground: dict[str, Any], directions: np.ndarray, counts: np.ndarray
    ) -> list[dict[str, Any]]:
        """The band energies of spinors with spin-orbit coupling in the
        potential of a collinear self-consistent density, its magnetization
        turned along each direction, as Quantum ESPRESSO's lforcet: the
        charge n = up + down and the magnetization (up - down) u at every
        point, one pass at that density.

        Parameters
        ----------
        ground : dict
            The state of ``_fixed_density``, of a field of collinear spins.
        directions : numpy.ndarray
            (D, 3) float64 unit vectors, Cartesian.
        counts : numpy.ndarray
            (3,) int32 wave vectors along each reciprocal lattice vector, on a
            mesh through Γ.

        Returns
        -------
        list of dict
            Of each direction ``band``, the sum of the occupations times the
            eigenvalues, ``entropy``, the term of the smearing (-TS of
            Fermi-Dirac), and ``fermi``, in eV, and ``kpoints`` (int32), those
            the magnetic group left.

        Raises
        ------
        InvalidParameter
            For a field without collinear spin, without fully relativistic
            pseudopotentials, with ultrasoft or PAW ones, DFT+U, HSE06 or
            constrained moments, or with settings spinors do not take.
        CalculationFailed
            If a band does not converge.
        """
        self.__no_spiral()
        self._one_level("the force theorem fills the bands of spinors")
        from mdapy.calculators._dft import scf

        if ground["spins"] != 2:
            raise InvalidParameter(
                "the force theorem turns the magnetization of collinear spins: compute the field "
                "with magmoms of numbers and without spin_orbit"
            )
        files = ground["files"]
        if not any(pp.spin_orbit for pp in files):
            raise InvalidParameter(
                "the force theorem adds spin-orbit coupling, which needs fully relativistic "
                "pseudopotentials"
            )
        if any(pp.ultrasoft for pp in files):
            # the collinear field would need their scalar-relativistic
            # average, which Quantum ESPRESSO's average_pp refuses too
            raise InvalidParameter(
                "the force theorem takes norm-conserving pseudopotentials; with ultrasoft or "
                "PAW ones compare self-consistent runs with spin_orbit along each direction"
            )
        if ground.get("hubbard"):
            raise InvalidParameter("spin-orbit coupling takes no DFT+U yet")
        self.__check_bands(ground, "the force theorem")
        density = np.asarray(ground["density"], dtype=float)
        charge, magnetization = density[0] + density[1], density[0] - density[1]
        moments = np.asarray(ground["moments"], dtype=float)
        self.__select_device()
        out = []
        for u in directions:
            start = np.stack(
                [
                    charge,
                    magnetization * u[0],
                    magnetization * u[1],
                    magnetization * u[2],
                ]
            )
            try:
                r = scf.run(
                    ground["cell"], ground["positions"], ground["kinds"], files, self.encut / HARTREE,
                    density_cutoff=ground["density_cutoff"], kgrid=tuple(int(c) for c in counts),
                    smearing=self.smearing, sigma=self.sigma / HARTREE,
                    bands=2 * ground["bands"],
                    grid=ground["grid"], smooth_grid=ground["smooth_grid"], max_iterations=1,
                    davidson_iterations=300, seed=self.seed, functional=self.functional,
                    magmoms=np.outer(moments, u), spin_orbit=True, stress=False,
                    symmetry=self.symmetry, start_density=start, first_tolerance=_BAND_TOLERANCE,
                    dipole=ground["dipole"], comm=self.comm, precision="double", kernels=self.kernels,
                    bands_on_host=self.bands_on_host, charge=ground["charge"],
                )  # fmt: skip
            except ValueError as error:
                raise InvalidParameter(str(error)) from None
            if int(r["unconverged"][0]) > 0:
                raise CalculationFailed(
                    f"{int(r['unconverged'][0])} bands did not converge along {u.tolist()}"
                )
            out.append({
                "band": float(r["band"]) * HARTREE, "entropy": float(r["entropy"]) * HARTREE,
                "fermi": float(r["fermi"]) * HARTREE, "kpoints": len(r["kpoints"]),
            })  # fmt: skip
        return out
