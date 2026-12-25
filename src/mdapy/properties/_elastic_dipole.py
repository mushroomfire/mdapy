# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The elastic dipole of a point defect, from the stress it leaves in the box
of the perfect crystal, and its relaxation volume."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.calculators import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._elastic import ElasticResult
from mdapy.simulation import _minimize

# Voigt order xx yy zz yz xz xy
_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


@dataclass(frozen=True)
class ElasticDipoleResult(Result):
    """The elastic dipole of a point defect.

    Attributes
    ----------
    dipole : numpy.ndarray
        (3, 3) float64 elastic dipole in eV: the volume times the stress the
        defect leaves in the box of the perfect crystal, negative of it, so
        that it is positive for a defect that pushes the crystal apart.
    relaxation_volume : numpy.ndarray or None
        (3, 3) float64 relaxation volume tensor in Å³, the strain the dipole
        gives a crystal free of stress times its volume; its trace is the
        relaxation volume. None without elastic constants.
    system : System
        The crystal with the defect, relaxed in the box of the perfect one.
    """

    dipole: np.ndarray
    relaxation_volume: np.ndarray | None
    system: System


def _virial(
    system: System,
    calculator: Calculator,
    relax: bool,
    max_force: float,
    max_steps: int,
) -> tuple[np.ndarray, System]:
    """The virial (eV) of the system with its atoms relaxed in its box, or as
    they are."""
    if relax:
        result = _minimize.relaxed(
            system, calculator, max_force=max_force, max_steps=max_steps
        )
        if not result.converged:
            raise InvalidParameter(
                f"the minimization did not converge in {result.steps} steps "
                f"(largest force {result.max_force:.3g} eV/Å); raise max_steps"
            )
        system = result.system
    found = calculator.compute(system, ("energy", "forces", "virial")).virial
    return np.asarray(found, dtype=float), system


def _compliance(elastic: ElasticResult | ArrayLike) -> np.ndarray:
    """(6, 6) compliance in 1/GPa of elastic constants in GPa, Voigt order,
    shear strains engineering ones."""
    constants = elastic.constants if isinstance(elastic, ElasticResult) else elastic
    constants = np.asarray(constants, dtype=float)
    if constants.shape != (6, 6) or not np.isfinite(constants).all():
        raise InvalidParameter(
            "elastic is an ElasticResult or (6, 6) elastic constants in GPa"
        )
    if np.linalg.cond(constants) > 1e12:
        raise InvalidParameter("the elastic constants cannot be inverted")
    return np.linalg.inv(constants)


def _relaxation_volume(dipole: np.ndarray, compliance: np.ndarray) -> np.ndarray:
    """(3, 3) Å³ of a (3, 3) dipole in eV and a (6, 6) compliance in 1/GPa."""
    strain = compliance @ np.array([dipole[a, b] for a, b in _PAIRS])
    strain *= units.EV_PER_A3_TO_GPA  # eV / GPa in Å³
    out = np.empty((3, 3))
    for k, (a, b) in enumerate(_PAIRS):
        # engineering shear strains are twice the tensor's
        out[a, b] = out[b, a] = strain[k] if a == b else 0.5 * strain[k]
    return out


def elastic_dipole(
    perfect: System,
    defect: System,
    calculator: Calculator,
    *,
    elastic: ElasticResult | ArrayLike | None = None,
    relax: bool = True,
    max_force: float = 1e-4,
    max_steps: int = 10000,
) -> ElasticDipoleResult:
    """The elastic dipole of a point defect, from the stress it leaves in the
    box of the perfect crystal.

    Parameters
    ----------
    perfect : System
        The perfect crystal, periodic, best in the box of its relaxed lattice.
    defect : System
        The crystal with the defect, such as a vacancy or an interstitial, in
        the same box, large enough that the defect is far from its images.
    calculator : Calculator
        Computes the virial, and energies and forces to relax the positions.
    elastic : ElasticResult or array_like, optional
        The elastic constants of the perfect crystal, (6, 6) float64 in GPa
        in Voigt order as ``elastic_constants`` gives them, for the
        relaxation volume. Default none.
    relax : bool, optional
        Relax the positions of both crystals in their box. False takes them
        as they are, such as a saddle point of a path. Default True.
    max_force : float64, optional
        Convergence of the minimizations in eV/Å. Default 1e-4.
    max_steps : int32, optional
        Largest number of steps of each minimization. Default 10000.

    Returns
    -------
    ElasticDipoleResult
        The (3, 3) elastic dipole in eV, the relaxation volume tensor in Å³
        with elastic constants, and the relaxed crystal with the defect.

    Raises
    ------
    InvalidParameter
        If a crystal is not periodic in every direction, the two boxes
        differ, the calculator computes no virial, a minimization does not
        converge, or the elastic constants are not (6, 6) or cannot be
        inverted.
    """
    if not (perfect.box.pbc.all() and defect.box.pbc.all()):
        raise InvalidParameter("both crystals must be periodic in every direction")
    box = perfect.box.matrix
    if not np.allclose(defect.box.matrix, box, rtol=0.0, atol=1e-8 * np.abs(box).max()):
        raise InvalidParameter("the defect must be in the box of the perfect crystal")
    needed = {"energy", "forces", "virial"}
    if not needed <= calculator.implemented:
        raise InvalidParameter(
            f"{type(calculator).__name__} does not compute {sorted(needed)}"
        )
    compliance = None if elastic is None else _compliance(elastic)
    before, _ = _virial(perfect, calculator, relax, max_force, max_steps)
    after, system = _virial(defect, calculator, relax, max_force, max_steps)
    # virials are positive under compression: -V sigma
    dipole = after - before
    dipole = 0.5 * (dipole + dipole.T)
    return ElasticDipoleResult(
        dipole=dipole,
        relaxation_volume=None
        if compliance is None
        else _relaxation_volume(dipole, compliance),
        system=system,
    )
