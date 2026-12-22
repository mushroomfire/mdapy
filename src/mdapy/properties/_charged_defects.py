# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Charged point defects: the correction of their energy for the finite cell,
their formation energy against the Fermi level, and the levels between their
charge states. Potentials are potential energies of an electron, in eV."""

import itertools
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy.analysis._wigner_seitz import WignerSeitz
from mdapy.core.box import _pairwise_reduced
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter, MissingProperty

# e^2 / (4 pi epsilon_0) in eV Å: hartree times bohr, CODATA 2022
_COULOMB = 27.211386245981 * 0.529177210544

# a layer without atoms thicker than this (Å) makes the crystal a slab: the
# layers of van der Waals crystals are 3 to 4 Å apart
_VACUUM = 6.0

# atoms displaced further than this (Å), half of them, are another crystal
_DRIFT = 0.5

# below this part of the potential of a point charge the charge is that of the
# bands: 0.00 for a hole in the valence band. The potential of the neutral defect
# adds to the slope, 0.3 for the vacancy in 64 atoms of diamond, which holds the
# charge as V+ and shows 0.20
_LOCALIZED = 0.1

# a state within this (eV) of the edge of a band is counted as one of the band
_EDGE = 0.1


@dataclass(frozen=True)
class FiniteSizeResult(Result):
    """The correction of the energy of a charged defect for its finite cell.

    Attributes
    ----------
    energy : float64
        The correction in eV, to add to the energy of the cell with the
        defect: ``point_charge + alignment``.
    point_charge : float64
        The part in eV of the periodic images of a point charge and of the
        background in the dielectric medium.
    alignment : float64
        The part in eV of the alignment of the potential: ``charge * shift``.
    shift : float64
        The potential energy in eV of an electron far from the defect less
        that in the perfect crystal and that of the point charges, the mean
        over the atoms of ``far``: how much higher the bands of the crystal
        lie in the cell of the defect.
    scatter : float64
        The standard deviation in eV of the same difference over those
        atoms.
    localization : float64
        How much of the potential of a point charge the cell shows: the slope
        of ``difference`` against ``model`` over the atoms beyond half of
        ``radius``, near 1 for a charge that the cell holds, 0 for one spread
        over it. The potential of the neutral defect adds to it in a small
        cell. NaN without a charge.
    charge : float64
        The charge of the defect in e, positive with electrons removed.
    epsilon : numpy.ndarray
        (3, 3) float64 dielectric tensor.
    position : numpy.ndarray
        (3,) float64 position of the defect in Å.
    radius : float64
        The sites of the atoms of ``far`` lie beyond this distance from the
        defect, in Å.
    atoms : numpy.ndarray
        (M,) int64 atoms of the cell with the defect that keep their site and
        element of the perfect crystal.
    sites : numpy.ndarray
        (M,) int64 atom of the perfect crystal of each of ``atoms``.
    distance : numpy.ndarray
        (M,) float64 distance of each of ``atoms`` from the defect in Å.
    difference : numpy.ndarray
        (M,) float64 potential energy in eV of an electron at each of
        ``atoms`` less that at its site of the perfect crystal.
    model : numpy.ndarray
        (M,) float64 potential energy in eV of an electron there from the
        point charges and their background; infinite at ``position``.
    far : numpy.ndarray
        (M,) bool, whether the atom is one of those of the alignment.
    """

    energy: float
    point_charge: float
    alignment: float
    shift: float
    scatter: float
    localization: float
    charge: float
    epsilon: np.ndarray
    position: np.ndarray
    radius: float
    atoms: np.ndarray
    sites: np.ndarray
    distance: np.ndarray
    difference: np.ndarray
    model: np.ndarray
    far: np.ndarray


@dataclass(frozen=True)
class DefectFormationResult(Result):
    """The formation energy of a point defect in one charge state, in its
    parts.

    Attributes
    ----------
    energy : float64
        The formation energy in eV with the Fermi level at the valence band
        maximum: the sum ``defect - perfect + chemical + reference +
        point_charge + alignment``.
    charge : float64
        The charge of the defect in e, positive with electrons removed.
    defect : float64
        The energy of the cell with the defect in eV, as computed.
    perfect : float64
        The energy of the perfect crystal in eV.
    chemical : float64
        The part in eV of the atoms exchanged with their reservoirs, minus
        the sum of ``added`` times the chemical potentials.
    reference : float64
        The part in eV of the electrons at the valence band maximum, the
        charge times that level.
    point_charge : float64
        The part of the point charge of the finite-size correction, in eV.
    alignment : float64
        The part of the alignment of the finite-size correction, in eV.
    added : dict of str to int32
        The atoms of each element added to the perfect crystal, negative
        for atoms removed.
    """

    energy: float
    charge: float
    defect: float
    perfect: float
    chemical: float
    reference: float
    point_charge: float
    alignment: float
    added: dict[str, int]

    def at(self, fermi: ArrayLike) -> np.ndarray:
        """The formation energy at positions of the Fermi level.

        Parameters
        ----------
        fermi : array_like
            Float64 Fermi levels in eV above the valence band maximum.

        Returns
        -------
        numpy.ndarray
            Float64 formation energies in eV, of the shape of ``fermi``.
        """
        return self.energy + self.charge * np.asarray(fermi, dtype=float)


@dataclass(frozen=True)
class TransitionLevelsResult(Result):
    """The stable charge states of a defect and the levels between them.

    Attributes
    ----------
    charges : numpy.ndarray
        (Q,) float64 charges in e, from the most positive.
    energies : numpy.ndarray
        (Q,) float64 formation energy in eV of each charge with the Fermi
        level at the valence band maximum, of the lowest of its states.
    states : numpy.ndarray
        (Q,) int64 which of the states given that lowest one is.
    levels : numpy.ndarray
        (Q, Q) float64 transition level in eV above the valence band maximum
        between each pair of charges, NaN on the diagonal; it can lie outside
        the gap.
    stable : numpy.ndarray
        (T + 1,) float64 the charges that are stable somewhere in the gap, in
        the order of a rising Fermi level.
    transitions : numpy.ndarray
        (T,) float64 the levels in eV where one of ``stable`` gives way to
        the next.
    gap : float64
        The band gap in eV.
    """

    charges: np.ndarray
    energies: np.ndarray
    states: np.ndarray
    levels: np.ndarray
    stable: np.ndarray
    transitions: np.ndarray
    gap: float

    def level(self, first: float, second: float) -> float:
        """The transition level between two charges.

        Parameters
        ----------
        first, second : float64
            The charges in e, in any order.

        Returns
        -------
        float64
            The Fermi level in eV above the valence band maximum at which the
            two have the same formation energy.
        """
        found = []
        for charge in (first, second):
            where = np.flatnonzero(self.charges == charge)
            if len(where) == 0:
                raise InvalidParameter(
                    f"no state of the charge {charge!r}; there are "
                    f"{self.charges.tolist()}"
                )
            found.append(where[0])
        return float(self.levels[found[0], found[1]])

    def energy(self, fermi: ArrayLike) -> np.ndarray:
        """The lowest formation energy at positions of the Fermi level.

        Parameters
        ----------
        fermi : array_like
            Float64 Fermi levels in eV above the valence band maximum.

        Returns
        -------
        numpy.ndarray
            Float64 formation energies in eV, of the shape of ``fermi``.
        """
        fermi = np.asarray(fermi, dtype=float)
        return (self.energies + self.charges * fermi[..., None]).min(axis=-1)


@dataclass(frozen=True)
class BandFillingResult(Result):
    """The carriers in the bands of the crystal around a defect.

    Attributes
    ----------
    electrons : float64
        The electrons of the cell in states above the conduction band
        minimum.
    holes : float64
        The holes of the cell in states below the valence band maximum.
    """

    electrons: float
    holes: float


def _point_charges(
    cell: np.ndarray, epsilon: np.ndarray, points: np.ndarray, split: float = 1.0
) -> tuple[np.ndarray, float]:
    """The potential in 1/Å of unit point charges on the lattice of cell (rows,
    Å), with the uniform background that makes them neutral, in the medium of
    the dielectric tensor epsilon, its mean over the cell zero: at the points
    (P, 3), and at a charge without its own. split scales the parameter of the
    Ewald sum, on which nothing depends."""
    # x' = epsilon^(-1/2) x turns the medium into a vacuum, where the
    # potential is 1 / sqrt(det epsilon) of that of the unit charge
    values, vectors = np.linalg.eigh(epsilon)
    root = (vectors / np.sqrt(values)) @ vectors.T
    scale = 1.0 / math.sqrt(float(np.prod(values)))
    cell = _pairwise_reduced(cell @ root)
    x = points @ root
    x = x - np.round(x @ np.linalg.inv(cell)) @ cell
    volume = abs(float(np.linalg.det(cell)))
    reciprocal = 2 * math.pi * np.linalg.inv(cell).T
    # both sums to 1e-16 of their terms
    g = split * math.sqrt(math.pi) / volume ** (1 / 3)
    reach = 6.1 / g + float(np.linalg.norm(x, axis=1).max(initial=0.0))
    images = _lattice(cell, reciprocal, reach)
    waves = _lattice(reciprocal, cell, 2 * g * 6.1)
    waves = waves[np.einsum("ga,ga->g", waves, waves) > 0]
    square = np.einsum("ga,ga->g", waves, waves)
    weight = 4 * math.pi / volume * np.exp(-square / (4 * g * g)) / square
    background = math.pi / (volume * g * g)
    erfc = np.vectorize(math.erfc, otypes=[float])

    potential = np.empty(len(x))
    for i, point in enumerate(x):
        r = np.linalg.norm(images + point, axis=1)
        r = r[r * g < 6.1]
        with np.errstate(divide="ignore"):  # infinite at a charge
            near = (erfc(g * r) / r).sum()
        potential[i] = near + weight @ np.cos(waves @ point)
    r = np.linalg.norm(images, axis=1)
    r = r[(r > 0) & (r * g < 6.1)]
    own = (erfc(g * r) / r).sum() + weight.sum() - 2 * g / math.sqrt(math.pi)
    return scale * (potential - background), scale * float(own - background)


def _lattice(cell: np.ndarray, dual: np.ndarray, reach: float) -> np.ndarray:
    """The vectors of the lattice of cell (rows) within reach, dual its
    reciprocal vectors with 2 pi."""
    spans = np.floor(reach * np.linalg.norm(dual, axis=1) / (2 * math.pi) + 1e-9)
    counts = [np.arange(-int(s), int(s) + 1) for s in spans]
    n = np.stack(np.meshgrid(*counts, indexing="ij"), axis=-1).reshape(-1, 3)
    vectors = n @ cell
    return vectors[np.einsum("ra,ra->r", vectors, vectors) <= reach * reach]


def _tensor(epsilon: ArrayLike) -> np.ndarray:
    """The (3, 3) dielectric tensor of a number or a tensor."""
    tensor = np.array(epsilon, dtype=float)
    if tensor.ndim == 0:
        tensor = tensor * np.eye(3)
    if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
        raise InvalidParameter("epsilon is a number or a (3, 3) tensor")
    if np.abs(tensor - tensor.T).max() > 1e-2 * np.abs(tensor).max():
        raise InvalidParameter("the dielectric tensor is not symmetric")
    tensor = 0.5 * (tensor + tensor.T)
    # a hair below 1 is allowed to rounding
    if np.linalg.eigvalsh(tensor)[0] < 1.0 - 1e-6:
        raise InvalidParameter(
            "the dielectric tensor must have eigenvalues of 1, a vacuum, or more"
        )
    return tensor


def _elements(system: System) -> np.ndarray:
    if "element" not in system.table.columns:
        raise MissingProperty("a defect needs the element column of both cells")
    return np.array(system.table["element"].cast(str).to_list(), dtype=str)


def _bulk(perfect: System) -> None:
    """Raises unless the crystal fills its box in every direction."""
    if not perfect.box.pbc.all():
        raise InvalidParameter(
            "the finite-size correction needs a crystal periodic in every direction"
        )
    fractional = perfect.box.to_fractional(perfect["positions"])
    for axis, thickness in enumerate(perfect.box.thickness):
        along = np.sort(fractional[:, axis] % 1.0)
        empty = np.diff(along, append=along[0] + 1.0).max() * thickness
        if empty > _VACUUM:
            raise InvalidParameter(
                f"no atoms in a layer of {empty:.1f} Å across the box vector "
                f"{'abc'[axis]}: the correction is that of a charge in a crystal, "
                "not at a slab, a wire or a molecule in a vacuum"
            )


def _match(perfect: System, defect: System) -> tuple[np.ndarray, np.ndarray, list]:
    """The atoms that keep their site and element, the sites of these, and the
    points of the defect: empty sites, atoms of another element and atoms
    without a site of their own."""
    box = perfect.box
    x, sites = defect["positions"], perfect["positions"]
    before, after = _elements(perfect), _elements(defect)
    found = WignerSeitz(perfect).compute(defect)
    away = np.linalg.norm(box.minimum_image(x - sites[found.site]), axis=1)
    typical = float(np.median(away)) if len(away) else 0.0
    if typical > _DRIFT:
        raise InvalidParameter(
            f"half of the atoms lie {typical:.2f} Å or more from the sites of the "
            "perfect crystal: the two cells do not match"
        )
    points = [sites[i] for i in found.vacancies]
    # the nearest atom of a site is its own
    order = np.lexsort((away, found.site))
    site = found.site[order]
    first = np.append(True, site[1:] != site[:-1])
    own = np.zeros(len(x), dtype=bool)
    own[order[first]] = True
    owner = np.full(len(sites), -1)
    owner[site[first]] = order[first]
    for i in np.flatnonzero(~own):
        points.append(x[i])
        # two atoms that share a site, a dumbbell
        if away[owner[found.site[i]]] > 0.5 * away[i]:
            points.append(x[owner[found.site[i]]])
    points += [x[i] for i in np.flatnonzero(own & (after != before[found.site]))]
    atoms = np.flatnonzero(own & (after == before[found.site]))
    return atoms, found.site[atoms], points


def _localization(
    difference: np.ndarray, model: np.ndarray, taken: np.ndarray
) -> float:
    """The slope of the difference against the model over the atoms taken."""
    y, x = difference[taken], model[taken]
    x = x - x.mean()
    spread = float(x @ x)
    return float(x @ y) / spread if spread > 0 else math.nan


def _position(perfect: System, points: list, radius: float) -> np.ndarray:
    """The middle of the points of a defect."""
    if not points:
        raise InvalidParameter(
            "the cell with the defect has the atoms of the perfect crystal: give the "
            "position of the defect"
        )
    away = perfect.box.minimum_image(np.array(points) - points[0])
    middle = away.mean(axis=0)
    spread = float(np.linalg.norm(away - middle, axis=1).max())
    if spread > 0.5 * radius:
        raise InvalidParameter(
            f"{len(points)} sites differ from the perfect crystal, up to {spread:.1f} "
            "Å from their middle: the two cells do not match, or give the position "
            "of the defect"
        )
    return points[0] + middle


def finite_size_correction(
    perfect: System,
    defect: System,
    charge: float,
    epsilon: ArrayLike,
    perfect_potential: ArrayLike,
    defect_potential: ArrayLike,
    *,
    position: ArrayLike | None = None,
) -> FiniteSizeResult:
    """The correction of the energy of a charged point defect for the periodic
    images of its charge, the background of the cell and the zero of its
    potential.

    Parameters
    ----------
    perfect : System
        The perfect crystal in the cell of the defect, with ``element``.
    defect : System
        The cell with the defect, with ``element``, its atoms relaxed or not.
    charge : float64
        The charge of the cell in e, positive with electrons removed.
    epsilon : array_like
        The dielectric constant, or the (3, 3) float64 tensor: with the part
        of the ions for relaxed atoms, that of the electrons alone for atoms
        held at their sites.
    perfect_potential : array_like
        (N,) float64 electrostatic potential energy in eV of an electron at
        each atom of ``perfect``, such as ``VolumetricField.at`` gives it.
    defect_potential : array_like
        The same at each atom of ``defect``, computed in the same way.
    position : array_like, optional
        (3,) float64 position of the defect in Å. Default the middle of the
        vacancies, interstitials and atoms of another element found by
        comparing the two cells.

    Returns
    -------
    FiniteSizeResult
        The correction in its parts, and the potentials at the atoms.

    Raises
    ------
    InvalidParameter
        If the two cells differ in their box or their crystal, are not periodic in every
        direction or hold a vacuum, for a charge that is not finite, a tensor
        that is not that of a dielectric or potentials of another length, if
        the position is not given and cannot be found, or without an atom of
        the crystal far from the defect.
    MissingProperty
        Without ``element``.

    Warns
    -----
    UserWarning
        If the potential around the defect follows that of the point charge
        by less than a tenth (``localization``).
    """
    charge = float(charge)
    if not math.isfinite(charge):
        raise InvalidParameter(f"charge must be finite, not {charge!r}")
    tensor = _tensor(epsilon)
    _bulk(perfect)
    cell = perfect.box.matrix
    if not defect.box.pbc.all() or not np.allclose(
        defect.box.matrix, cell, rtol=0.0, atol=1e-6 * np.abs(cell).max()
    ):
        raise InvalidParameter("the defect must be in the box of the perfect crystal")
    potentials = []
    for name, values, system in (
        ("perfect_potential", perfect_potential, perfect),
        ("defect_potential", defect_potential, defect),
    ):
        values = np.asarray(values, dtype=float)
        if values.shape != (len(system),) or not np.isfinite(values).all():
            raise InvalidParameter(
                f"{name} is one finite value for each of the {len(system)} atoms"
            )
        potentials.append(values)

    reduced = _pairwise_reduced(cell)
    shifts = np.array([n for n in itertools.product((-1, 0, 1), repeat=3) if any(n)])
    radius = 0.5 * float(np.linalg.norm(shifts @ reduced, axis=1).min())
    atoms, sites, points = _match(perfect, defect)
    if position is None:
        center = _position(perfect, points, radius)
    else:
        center = np.array(position, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise InvalidParameter("position is (3,) finite values in Å")
    away = perfect.box.minimum_image(defect["positions"][atoms] - center)
    distance = np.linalg.norm(away, axis=1)
    # by the site, so that a relaxation keeps the atoms that count; a site on the
    # sphere, but for rounding, is within it
    from_site = perfect.box.minimum_image(perfect["positions"][sites] - center)
    far = np.linalg.norm(from_site, axis=1) > radius * (1 + 1e-6)
    if not far.any():
        raise InvalidParameter(
            f"no atom of the perfect crystal lies beyond {radius:.2f} Å from the "
            "defect: take a larger cell"
        )
    unit, own = _point_charges(cell, tensor, away)
    model = -charge * _COULOMB * unit
    difference = potentials[1][atoms] - potentials[0][sites]
    rest = (difference - model)[far]
    shift = float(rest.mean())
    scatter = float(rest.std())
    localization = _localization(difference, model, distance > 0.5 * radius)
    if localization < _LOCALIZED:
        warnings.warn(
            f"the potential around the defect changes by {localization:.2f} of that of a "
            "point charge: the charge is spread over the cell, or not at the position "
            "given, and the correction does not hold",
            UserWarning,
            stacklevel=2,
        )
    point_charge = -0.5 * charge**2 * _COULOMB * own
    alignment = charge * shift
    return FiniteSizeResult(
        energy=point_charge + alignment,
        point_charge=point_charge,
        alignment=alignment,
        shift=shift,
        scatter=scatter,
        localization=localization,
        charge=charge,
        epsilon=tensor,
        position=center,
        radius=radius,
        atoms=atoms,
        sites=np.asarray(sites, dtype=np.int64),
        distance=distance,
        difference=difference,
        model=model,
        far=far,
    )


def defect_formation_energy(
    perfect: System,
    defect: System,
    perfect_energy: float,
    defect_energy: float,
    chemical_potentials: Mapping[str, float],
    *,
    vbm: float | None = None,
    correction: FiniteSizeResult | None = None,
) -> DefectFormationResult:
    """The formation energy of a point defect in one charge state.

    Parameters
    ----------
    perfect : System
        The perfect crystal in the cell of the defect, with ``element``.
    defect : System
        The cell with the defect, with ``element``.
    perfect_energy : float64
        The energy of the perfect crystal in eV.
    defect_energy : float64
        The energy of the cell with the defect in eV, without correction.
    chemical_potentials : mapping of str to float64
        The chemical potential in eV of each element of which the defect
        holds more or fewer atoms, on the scale of the two energies.
    vbm : float64, optional
        The valence band maximum of the perfect crystal in eV, on the scale
        of the potentials of the correction. Needed for a charged defect.
    correction : FiniteSizeResult, optional
        The finite-size correction of the cell, which holds its charge.
        Default none, a neutral defect.

    Returns
    -------
    DefectFormationResult
        The formation energy with the Fermi level at the valence band
        maximum, and its parts.

    Raises
    ------
    InvalidParameter
        Without the chemical potential of an element exchanged, without the
        valence band maximum of a charged defect, or for energies that are
        not finite.
    MissingProperty
        Without ``element``.
    """
    before, after = _elements(perfect), _elements(defect)
    added = {}
    for element in sorted(set(before) | set(after)):
        count = int((after == element).sum()) - int((before == element).sum())
        if count:
            added[str(element)] = count
    missing = [e for e in added if e not in chemical_potentials]
    if missing:
        raise InvalidParameter(f"no chemical potential of {', '.join(missing)}")
    charge = 0.0 if correction is None else correction.charge
    if charge != 0.0 and vbm is None:
        raise InvalidParameter("a charged defect needs the valence band maximum, vbm")
    parts = {
        "defect": float(defect_energy),
        "perfect": float(perfect_energy),
        "chemical": -math.fsum(n * chemical_potentials[e] for e, n in added.items()),
        "reference": 0.0 if vbm is None else charge * float(vbm),
        "point_charge": 0.0 if correction is None else correction.point_charge,
        "alignment": 0.0 if correction is None else correction.alignment,
    }
    energy = math.fsum(-v if k == "perfect" else v for k, v in parts.items())
    if not math.isfinite(energy):
        raise InvalidParameter(
            "the energies, the chemical potentials and vbm must be finite"
        )
    return DefectFormationResult(energy=energy, charge=charge, added=added, **parts)


def charge_transition_levels(
    states: Sequence[DefectFormationResult], gap: float
) -> TransitionLevelsResult:
    """The stable charge states of a defect against the Fermi level, and the
    levels between its charges.

    Parameters
    ----------
    states : sequence of DefectFormationResult
        The formation energy of the defect in each charge state; several of
        one charge, such as its spin states, compete, and the lowest counts.
    gap : float64
        The band gap in eV: the Fermi level runs from 0 to it.

    Returns
    -------
    TransitionLevelsResult
        The lowest state of each charge, the level between each pair of
        charges, and the charges that are stable in the gap.

    Raises
    ------
    InvalidParameter
        Without states, for states of defects that differ in their atoms, or
        for a gap that is not positive.
    """
    states = list(states)
    if not states:
        raise InvalidParameter("give the formation energy of one state or more")
    if any(s.added != states[0].added for s in states):
        raise InvalidParameter("the states are of defects that differ in their atoms")
    gap = float(gap)
    if not (gap > 0 and math.isfinite(gap)):
        raise InvalidParameter(f"gap must be positive, not {gap!r}")
    lowest: dict[float, int] = {}
    for i, state in enumerate(states):
        if (
            state.charge not in lowest
            or state.energy < states[lowest[state.charge]].energy
        ):
            lowest[state.charge] = i
    charges = np.array(sorted(lowest, reverse=True), dtype=float)
    chosen = np.array([lowest[q] for q in charges], dtype=np.int64)
    energies = np.array([states[i].energy for i in chosen])
    with np.errstate(divide="ignore", invalid="ignore"):
        levels = np.subtract.outer(energies, energies) / -np.subtract.outer(
            charges, charges
        )
    np.fill_diagonal(levels, np.nan)
    # along the lower envelope each charge gives way to a more negative one,
    # the first whose line it meets; of those that meet there, the lowest after
    current = min(range(len(charges)), key=lambda i: (energies[i], charges[i]))
    stable, transitions = [charges[current]], []
    while current + 1 < len(charges):
        ahead = levels[current, current + 1 :]
        at = float(ahead.min())
        if at >= gap:
            break
        current += 1 + int(np.flatnonzero(ahead == at)[-1])
        stable.append(charges[current])
        transitions.append(at)
    return TransitionLevelsResult(
        charges=charges,
        energies=energies,
        states=chosen,
        levels=levels,
        stable=np.array(stable),
        transitions=np.array(transitions, dtype=float),
        gap=gap,
    )


def band_filling(
    eigenvalues: ArrayLike,
    occupations: ArrayLike,
    weights: ArrayLike,
    vbm: float,
    cbm: float,
    *,
    shift: float = 0.0,
) -> BandFillingResult:
    """The electrons above the conduction band minimum and the holes below the
    valence band maximum of a cell with a defect, states within 0.1 eV of an
    edge included.

    Parameters
    ----------
    eigenvalues : array_like
        (S, K, B) float64 bands in eV of the cell with the defect, S = 2 with
        collinear spin, up then down, else 1, as in the file of
        ``DFT.save``.
    occupations : array_like
        (S, K, B) float64 occupation of each, from 0 to 1.
    weights : array_like
        (K,) float64 weight of each wave vector; they add to 1.
    vbm, cbm : float64
        The edges of the bands of the perfect crystal in eV.
    shift : float64, optional
        How much higher the bands lie in the cell of the defect, in eV:
        ``FiniteSizeResult.shift`` of a charge that the cell holds. Default 0.

    Returns
    -------
    BandFillingResult
        The electrons and the holes of the cell.

    Raises
    ------
    InvalidParameter
        For arrays that do not match, or a conduction band minimum that is
        not above the valence band maximum.

    Warns
    -----
    UserWarning
        If the electrons or the holes are more than 0.01.
    """
    e = np.asarray(eigenvalues, dtype=float)
    f = np.asarray(occupations, dtype=float)
    w = np.asarray(weights, dtype=float)
    if e.ndim != 3 or len(e) > 2 or f.shape != e.shape or w.shape != e.shape[1:2]:
        raise InvalidParameter(
            "eigenvalues and occupations are (spins, k-points, bands), spins 1 or 2, "
            "and weights (k-points,)"
        )
    if not cbm > vbm:
        raise InvalidParameter("cbm must be above vbm")
    full = 2.0 / len(e)
    w = full * w[None, :, None]
    electrons = float((w * f)[e > cbm + shift - _EDGE].sum())
    holes = float((w * (1.0 - f))[e < vbm + shift + _EDGE].sum())
    if max(electrons, holes) > 0.01:
        warnings.warn(
            f"{electrons:.3f} electrons above the conduction band minimum and "
            f"{holes:.3f} holes below the valence band maximum: the charge is not "
            "that of a localized defect, and the filling of the bands changes with "
            "the size of the cell",
            UserWarning,
            stacklevel=2,
        )
    return BandFillingResult(electrons=electrons, holes=holes)
