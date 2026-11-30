# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The activation volume of a thermally activated event, from the change of
the elastic dipole from its initial state to its saddle point."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy.calculators import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._elastic import ElasticResult
from mdapy.properties._elastic_dipole import _compliance, _relaxation_volume


@dataclass(frozen=True)
class ActivationVolumeResult(Result):
    """The activation volume of an event.

    Attributes
    ----------
    barrier : float64
        The energy of the saddle point less that of the initial state, eV.
    dipole : numpy.ndarray
        (3, 3) float64 the elastic dipole of the saddle point less that of
        the initial state, eV: a strain of the box lowers the barrier by
        its product with it.
    volume : numpy.ndarray or None
        (3, 3) float64 activation volume tensor in Å³: a stress lowers the
        barrier by its product with it; its trace is the activation volume.
        None without elastic constants.
    """

    barrier: float
    dipole: np.ndarray
    volume: np.ndarray | None


def activation_volume(
    initial: System,
    saddle: System,
    calculator: Calculator,
    *,
    elastic: ElasticResult | ArrayLike | None = None,
) -> ActivationVolumeResult:
    """The activation volume of a thermally activated event, such as the
    jump of a vacancy, from its initial state and its saddle point.

    Parameters
    ----------
    initial : System
        The initial state, a minimum of the energy, periodic.
    saddle : System
        The saddle point, the same atoms in the same box, such as the image of
        highest energy of ``neb`` with the climbing image.
    calculator : Calculator
        Computes the energy and the virial.
    elastic : ElasticResult or array_like, optional
        The elastic constants of the crystal, (6, 6) float64 in GPa in Voigt
        order as ``elastic_constants`` gives them, for the activation volume
        tensor. Default none.

    Returns
    -------
    ActivationVolumeResult
        The barrier in eV, the change of the elastic dipole in eV and, with
        elastic constants, the activation volume tensor in Å³.

    Raises
    ------
    InvalidParameter
        If a state is not periodic in every direction, the two differ in
        their atoms or their box, the calculator does not compute the energy
        and the virial, or the elastic constants are not (6, 6) or cannot be
        inverted.
    """
    if not (initial.box.pbc.all() and saddle.box.pbc.all()):
        raise InvalidParameter("both states must be periodic in every direction")
    if len(initial) != len(saddle):
        raise InvalidParameter(
            f"the states have {len(initial)} and {len(saddle)} atoms"
        )
    box = initial.box.matrix
    if not np.allclose(saddle.box.matrix, box, rtol=0.0, atol=1e-8 * np.abs(box).max()):
        raise InvalidParameter("the two states must be in the same box")
    needed = {"energy", "virial"}
    if not needed <= calculator.implemented:
        raise InvalidParameter(
            f"{type(calculator).__name__} does not compute {sorted(needed)}"
        )
    compliance = None if elastic is None else _compliance(elastic)
    before = calculator.compute(initial, ("energy", "virial"))
    after = calculator.compute(saddle, ("energy", "virial"))
    # virials are positive under compression: -V sigma
    dipole = np.asarray(after.virial, dtype=float) - np.asarray(
        before.virial, dtype=float
    )
    dipole = 0.5 * (dipole + dipole.T)
    return ActivationVolumeResult(
        barrier=float(after.energy - before.energy),
        dipole=dipole,
        volume=None if compliance is None else _relaxation_volume(dipole, compliance),
    )
