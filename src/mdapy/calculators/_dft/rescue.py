# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The remedies of DFT(rescue=True) for a self-consistent field that does not
converge: which there are for a field, in which order, and what became of the
state. From the least to the most change of it: a smaller mixing, which
follows the same path more slowly; the other preconditioner; the relaxation of
the moments, which moves them downhill. The calculator runs them. Hartree
atomic units, moments in Bohr magnetons."""

from typing import Any

import numpy as np

HARTREE = 27.211386245988  # eV

# the mixing of the first remedy, of the density and of the magnetization, and
# its steps over max_iterations
MIXING = 0.2
MAGNETIC_MIXING = 0.3
STEPS = 2

# Bohr magnetons, below which a moment is gone
GONE = 0.1
# eV per atom: the residual below which the energy of a step of the attempt
# that failed counts, and the rise above it that is told of
KNOWN = 1e-3
HIGH = 5e-3

SAID = {
    "mixing": "a smaller mixing",
    "preconditioner": "the other preconditioner",
    "moments": "a relaxation of the moments",
}
_NAMES = {
    "beta": "mixing",
    "magnetic_beta": "magnetic_mixing",
    "preconditioner": "preconditioner",
    "max_iterations": "max_iterations",
}


def remedies(
    beta: float, magnetic_beta: float | None, preconditioner: str, steps: int, relax: bool
) -> list[tuple[str, dict[str, Any]]]:  # fmt: skip
    """The remedies of a field, each its name and the settings of scf.run that
    it changes.

    Parameters
    ----------
    beta : float64
        The mixing of the density.
    magnetic_beta : float64 or None
        That of the magnetization, None without spin.
    preconditioner : str
        ``"kerker"`` or ``"ldos"``.
    steps : int32
        The steps of an attempt.
    relax : bool
        Whether the moments may be relaxed.

    Returns
    -------
    list of (str, dict)
    """
    gentle: dict[str, Any] = {"beta": min(beta, MIXING)}
    if magnetic_beta is not None:
        gentle["magnetic_beta"] = min(magnetic_beta, MAGNETIC_MIXING)
    gentle["max_iterations"] = STEPS * steps
    other = "kerker" if preconditioner == "ldos" else "ldos"
    rows = [("mixing", gentle), ("preconditioner", {"preconditioner": other})]
    return [*rows, ("moments", {})] if relax else rows


def named(settings: dict[str, Any]) -> dict[str, Any]:
    """The settings by their names in DFT."""
    return {_NAMES[key]: value for key, value in settings.items()}


def described(name: str, settings: dict[str, Any]) -> str:
    """A remedy for the log."""
    if name == "moments":
        return "a relaxation of the moments"
    return ", ".join(f"{k} {v}" for k, v in named(settings).items())


def changes(first: np.ndarray, last: np.ndarray) -> dict[str, int]:
    """What became of the moments.

    Parameters
    ----------
    first, last : (N,) or (N, 3) float64
        The moments at the start and at the end.

    Returns
    -------
    dict
        ``turned``, the atoms whose moment is now opposite (of vectors, more
        than a right angle away), and ``gone``, those whose moment has
        vanished.
    """
    a = np.asarray(first, dtype=float).reshape(len(first), -1)
    b = np.asarray(last, dtype=float).reshape(len(last), -1)
    there = np.linalg.norm(b, axis=1) >= GONE
    had = np.linalg.norm(a, axis=1) >= GONE
    if a.shape[1] != b.shape[1]:  # numbers along z of the vectors of spinors
        a = a * np.array([[0.0, 0.0, 1.0]])
    along = np.einsum("ij,ij->i", a, b)
    return {
        "turned": int(np.count_nonzero(there & had & (along < 0))),
        "gone": int(np.count_nonzero(had & ~there)),
    }


def above(energies, residuals, energy: float, atoms: int) -> float | None:
    """How far an energy lies above the lowest that the attempt that failed had
    where its residual was small.

    Parameters
    ----------
    energies, residuals : sequence of float64
        Of the steps of that attempt, hartree.
    energy : float64
        Hartree.
    atoms : int32
        Of the cell.

    Returns
    -------
    float64 or None
        eV per atom, negative below; None where no residual was small.
    """
    e = np.asarray(energies, dtype=float)
    small = np.asarray(residuals, dtype=float) * HARTREE / atoms < KNOWN
    if not small.any():
        return None
    return float((energy - e[small].min()) * HARTREE / atoms)


def told(record: dict[str, Any]) -> str:
    """The warning of a rescued field."""
    text = (
        f"the self-consistent field converged only by {SAID[record['remedy']]}, after "
        + " + ".join(str(n) for n in record["steps"])
        + " steps (last['rescue'])"
    )
    if "turned" in record:
        text += f"; moments turned over: {record['turned']}, gone: {record['gone']}"
    if record["returned"] == "held":
        text += "; small fields still hold the moments"
    if record["above_first"] is not None and record["above_first"] > HIGH:
        text += (
            f"; its energy lies {1e3 * record['above_first']:.0f} meV per atom above that of "
            "the attempt that failed: a high state"
        )
    return text
