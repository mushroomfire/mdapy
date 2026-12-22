# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Excited states by occupations of their own (delta-SCF) for the DFT: orbitals
named by their place in the ground state, each with a change of its occupation,
followed by their overlap through the self-consistent field and along the
atoms. The energy of the bands filled with given occupations is stationary for
the eigenvectors of the Hamiltonian of their density, so that the forces, the
stress and dE/df = e are those of any field here; which eigenvector is which
orbital is all that is added (occupy_followed and assign_followed of
dft/scf/occupations.h)."""

import math
from collections.abc import Mapping

import numpy as np

from mdapy.calculators._dft import loader

SPINS = ("up", "down")

# what the kernel says of a state whose bands do not start this run
_NO_BANDS = "follows the bands of a run before it"

# the steps Pulay's mixing keeps at most for a hybrid, whose exact exchange is
# made again from the bands of each step: the residuals of older steps are of
# other exchanges, and close to the end the least squares over them lead away
# from the field (carbon monoxide to a density_tolerance of 1e-12 hartree: 21 to
# 46 steps with 4, up to 270 with 8, some fields not in 300 with 12 and 20; to
# 4e-8 the same with 4 and 8)
_HYBRID_HISTORY = 4


def normalized(excitation) -> list[tuple[int, int, float]]:
    """The orbitals of an excitation, a mapping of (spin, n) to the change of
    the occupation or the rows (spin, n, change), as (spin 0 or 1, n, change);
    ValueError for what is none: a spin other than "up" and "down", n not a
    whole number, a change that is not a finite number, an orbital twice, none
    at all, or changes that do not add up to zero."""
    text = (
        'excitation maps orbitals (spin, n), such as ("down", 0), to the change of '
        f"their occupation, not {excitation!r}"
    )
    if isinstance(excitation, Mapping):
        rows = [
            (*key, change) if isinstance(key, tuple) else (key, change)
            for key, change in excitation.items()
        ]
    elif isinstance(excitation, (list, tuple)):
        rows = list(excitation)
    else:
        raise ValueError(text)
    out: list[tuple[int, int, float]] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(text)
        spin, n, change = row
        if (
            not isinstance(spin, str)
            or spin not in SPINS
            or isinstance(n, bool)
            or not isinstance(n, (int, np.integer))
            or isinstance(change, bool)
            or not isinstance(change, (int, float, np.integer, np.floating))
            or not math.isfinite(change)
        ):
            raise ValueError(text)
        out.append((SPINS.index(spin), int(n), float(change)))
    if not out:
        raise ValueError("excitation names no orbital")
    if len({row[:2] for row in out}) < len(out):
        raise ValueError("excitation names an orbital twice")
    total = sum(change for _, _, change in out)
    if abs(total) > 1e-9:
        raise ValueError(
            f"the changes of excitation add up to {total:g} electrons, not zero: an "
            "electron leaves one orbital for another, and charge changes their number"
        )
    return out


def orbitals(rows, electrons: float, moment: float) -> list[tuple[int, int, float]]:
    """Of normalized rows the orbitals the field follows, (spin, band,
    occupation): the band where the electrons of each spin, those of the total
    moment, fill the lowest bands (n = 0 the highest full one). ValueError
    for a band below the first and an occupation outside 0 to 1."""
    out = []
    for spin, n, change in rows:
        whole = round(0.5 * (electrons + (moment if spin == 0 else -moment)))
        band = whole - 1 + n
        if band < 0:
            raise ValueError(
                f"no orbital {n} of spin {SPINS[spin]}: the ground state has {whole} "
                "full bands of it, and 0 is the highest"
            )
        full = 1.0 if band < whole else 0.0
        occupation = full + change
        if not -1e-9 <= occupation <= 1.0 + 1e-9:
            raise ValueError(
                f"the orbital {n} of spin {SPINS[spin]} holds {full:g} electrons in the "
                f"ground state, and {occupation:g} after the change {change:g}: from 0 to 1"
            )
        out.append((spin, band, min(max(occupation, 0.0), 1.0)))
    return out


def check(smearing, moment, kgrid, symmetry) -> None:
    """ValueError for a field that has no excited state: orbitals are counted
    from the highest full band of each spin, at one k-point."""
    if smearing != "fixed" or moment is None:
        raise ValueError(
            'excitation takes smearing="fixed" and total_magnetization, the moment of '
            "the ground state: its orbitals are counted from the highest full band of "
            "each spin"
        )
    if tuple(int(k) for k in kgrid) != (1, 1, 1):
        raise ValueError(
            f"excitation takes one k-point, kpoints=(1, 1, 1), not {tuple(kgrid)}: on a "
            "mesh an electron would be excited in every cell of the crystal the mesh "
            "stands for, each k-point with an orbital of its own"
        )
    if symmetry:
        raise ValueError(
            "excitation takes no symmetry=True: the density of an excited state may "
            "have less symmetry than the crystal"
        )


def _filled(followed, wholes, bands: int) -> np.ndarray:
    """(2, 1, bands) float64 the occupations of the bands with the orbitals
    (spin, name, occupation, band) in them, as occupy_followed fills them."""
    f = np.zeros((2, 1, bands))
    for spin in (0, 1):
        own = [o for o in followed if o[0] == spin]
        rest = wholes[spin] - sum(1 for o in own if o[1] < wholes[spin])
        others = np.setdiff1d(np.arange(bands), [o[3] for o in own])
        f[spin, 0, others[:rest]] = 1.0
        for _, _, occupation, band in own:
            f[spin, 0, band] = occupation
    return f


def _field(run, arguments: dict, followed, wholes) -> dict:
    """The field of an excited state from the bands of its state, those of
    the orbitals given; of a hybrid with the exact exchange made again
    from the bands of each step."""
    if arguments["functional"] != "hse":
        return run(**arguments, followed=followed)
    history = arguments["history"]
    r = run(
        **dict(
            arguments,
            followed=followed,
            exchange_occupations=_filled(followed, wholes, arguments["bands"]),
            exchange_each_step=True,
            max_iterations=3 * arguments["max_iterations"],
            history=min(history, _HYBRID_HISTORY) if history else _HYBRID_HISTORY,
        )
    )
    # the energy of the last bands with their own exchange, that of the field
    # already where it was made again at its last step
    change = r["exchange_energy"] - r["exchange_ace"]
    r["energy"] = r["energy"] + change
    r["hybrid_steps"] = r["exchange_builds"]
    r["converged"] = r["converged"] and abs(change) < arguments["energy_tolerance"]
    return r


def field(run, arguments: dict) -> dict:
    """The excited state of the arguments of scf.run (excitation among them):
    from the last run of its state where that was the same excited state,
    otherwise the ground state and from it the excited one, whose result then
    holds ground_energy (hartree). Without the symmetry of the crystal. The
    result holds excitation, a dict of each orbital: spin, orbital, change,
    occupation, band, energy (hartree) and overlap."""
    arguments = dict(arguments)
    rows = normalized(arguments.pop("excitation"))
    arguments.pop("followed")
    moment = arguments["total_magnetization"]
    one = arguments["kpoints"] is None or len(arguments["kpoints"]) == 1
    check(
        arguments["smearing"], moment,
        arguments["kgrid"] if arguments["kpoints"] is None else ((1, 1, 1) if one else (len(arguments["kpoints"]), 1, 1)),
        arguments["symmetry"],
    )  # fmt: skip
    pseudos, kinds = arguments["pseudos"], arguments["kinds"]
    electrons = float(sum(pseudos[s].valence for s in kinds)) - arguments["charge"]
    from mdapy.calculators._dft import scf

    moment = scf._fixed_moment(
        moment, electrons, "fixed", arguments["magmoms"], arguments["spin_orbit"],
        arguments["spin_spiral"], arguments["constraint"], arguments["dielectric"], arguments["phonon"],
    )  # fmt: skip
    wholes = [round(0.5 * (electrons + sign * moment)) for sign in (1, -1)]
    named = orbitals(rows, electrons, moment)
    least = max(*wholes, *(band + 1 for _, band, _ in named))
    if arguments["bands"] is None:
        arguments["bands"] = least + max(4, math.ceil(0.1 * least))
    elif arguments["bands"] < least:
        raise ValueError(
            f"excitation needs {least} bands at least, not {arguments['bands']}"
        )
    arguments["symmetry"] = False
    if arguments["functional"] == "hse" and any(pp.ultrasoft for pp in pseudos):
        arguments["gamma"] = False  # the exchange of augmented bands takes complex ones
    if arguments["state"] is None:
        arguments["state"] = loader.module().State()
    state, on_start, begun = arguments["state"], arguments["on_start"], []

    def once(setup):  # one computation, whatever fields it takes
        if on_start is not None and not begun:
            on_start(setup)
        begun.append(True)

    arguments["on_start"] = once
    # what a run from the bands of another does not take
    after = dict(arguments, start_density=None, start_becsum=None, start_tau=None, first_tolerance=0.0)  # fmt: skip

    def finished(r):
        values = np.asarray(r["eigenvalues"])[:, 0]
        r["excitation"] = [
            {"spin": SPINS[spin], "orbital": n, "change": change, "occupation": held,
             "band": int(band), "energy": float(values[spin, band]), "overlap": float(overlap)}
            for (spin, n, change), (_, _, held), band, overlap in zip(
                rows, named, r["followed_bands"], r["followed_overlaps"]
            )
        ]  # fmt: skip
        return r

    last = [tuple(o) for o in state.followed] if state.valid else []
    if [o[:3] for o in last] == named:
        try:
            r = _field(run, after, last, wholes)
            if r["converged"]:
                return finished(r)
        except ValueError as error:  # of other atoms or k-points: no start
            if _NO_BANDS not in str(error):
                raise
    if last or not state.valid:
        state.clear()
    ground = run(**dict(arguments, stress=False))
    if not ground["converged"]:
        return ground
    r = _field(run, after, [(*o, o[1]) for o in named], wholes)
    r["ground_energy"] = ground["energy"]
    r["restarted"] = ground["restarted"]
    return finished(r)
