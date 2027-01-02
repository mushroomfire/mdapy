# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Writing CIF files: one data block per system, all atoms in P1, or the space
group and the atoms that it does not make from each other."""

import re
from collections.abc import Iterable
from typing import BinaryIO

import numpy as np
import polars as pl

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter, MissingProperty

#: Largest difference of the displacement tensors, in square Å, of atoms that
#: the symmetry makes from each other.
_SAME_TENSOR = 1e-4
_WORD = re.compile(r"[^\s'\"_#;$\[\]][^\s'\"]*")


def _column(table: pl.DataFrame, name: str) -> np.ndarray | None:
    if name not in table.columns:
        return None
    if table[name].null_count():
        raise InvalidParameter(f"column {name!r} has missing values")
    return table[name].to_numpy()


def isotope_symbols(table: pl.DataFrame) -> list[str]:
    """The element of each atom, D and T for hydrogen of their masses."""
    if "element" not in table.columns:
        raise MissingProperty(
            "the format needs element symbols, but the system has no element column"
        )
    symbols = table["element"].cast(pl.String).to_list()
    mass = _column(table, "mass")
    if mass is not None:
        for k, (symbol, value) in enumerate(zip(symbols, mass)):
            if symbol == "H" and abs(value - 2.0141) < 0.01:
                symbols[k] = "D"
            elif symbol == "H" and abs(value - 3.016) < 0.01:
                symbols[k] = "T"
    return symbols


def _number(value: float) -> str:
    return "?" if np.isnan(value) else repr(float(value))


def _type_symbol(element: str, charge: float) -> str:
    if charge == 0:
        return element
    size = abs(float(charge))
    size = int(size) if size == int(size) else size
    return f"{element}{size}{'+' if charge > 0 else '-'}"


def _labels(table: pl.DataFrame, symbols: list[str]) -> list[str]:
    """A label of its own for each atom: that of site_label, or the element and
    a number, with _2, _3 and so on added to repeated ones."""
    given = _column(table, "site_label")
    if given is None:
        count: dict[str, int] = {}
        given = []
        for symbol in symbols:
            count[symbol] = count.get(symbol, 0) + 1
            given.append(f"{symbol}{count[symbol]}")
    used: set[str] = set()
    labels = []
    for word in map(str, given):
        if not _WORD.fullmatch(word):
            raise InvalidParameter(f"site label {word!r} cannot be written to a CIF")
        label, k = word, 1
        while label in used:
            k += 1
            label = f"{word}_{k}"
        used.add(label)
        labels.append(label)
    return labels


def _operation_text(rotation: np.ndarray, translation: np.ndarray) -> str:
    rows = []
    for row, shift in zip(rotation, translation):
        text = "".join(
            f"{'+' if c > 0 else '-'}{abs(c) if abs(c) != 1 else ''}{'*' if abs(c) != 1 else ''}{axis}"
            for c, axis in zip(row, "xyz")
            if c
        ).removeprefix("+")
        shift = shift - np.floor(shift + 1e-8)
        if abs(shift) > 1e-8:
            parts = round(shift * 24)
            if abs(shift * 24 - parts) < 1e-6:
                divisor = int(np.gcd(parts, 24))
                text += f"+{parts // divisor}/{24 // divisor}"
            else:
                text += f"+{shift:.12f}"
        rows.append(text)
    return ",".join(rows)


def _inequivalent(
    fractions: np.ndarray,
    lattice: np.ndarray,
    kinds: np.ndarray,
    tensors: np.ndarray | None,
    tolerance: float,
):
    """The atoms that the space group does not make from each other, its
    operations, and the lines that name it."""
    from mdapy.analysis._symmetry import _MAX_ATOMS, _dataset

    if len(fractions) > _MAX_ATOMS:
        raise InvalidParameter(
            f"symmetry=True is for cells of up to {_MAX_ATOMS} atoms, not "
            f"{len(fractions)}"
        )
    system = System(fractions @ lattice, Box(lattice))
    data = _dataset(system, tolerance, kinds)
    rotations = np.asarray(data.rotations)
    translations = np.asarray(data.translations)
    equivalent = np.asarray(data.equivalent_atoms)
    turn = lattice.T
    cartesian = turn @ rotations @ np.linalg.inv(turn)
    first = np.unique(equivalent)
    for atom in first:
        orbit = np.flatnonzero(equivalent == atom)
        images = rotations @ fractions[atom] + translations
        offset = images[:, None] - fractions[orbit][None]
        offset -= np.round(offset)
        distance = np.linalg.norm(offset @ lattice, axis=2)
        near = distance < 3 * tolerance + 1e-8
        good = near.any(axis=1).all() and near.any(axis=0).all()
        if good and tensors is not None:
            turned = cartesian @ tensors[atom] @ cartesian.transpose(0, 2, 1)
            for op, k in zip(*np.nonzero(near)):
                difference = np.nan_to_num(turned[op] - tensors[orbit[k]], nan=0.0)
                if np.abs(difference).max() > _SAME_TENSOR:
                    raise InvalidParameter(
                        "the u_aniso of the atoms does not follow the symmetry: "
                        "write with symmetry=False"
                    )
        if not good:
            raise InvalidParameter(
                f"the atoms do not follow the symmetry within the tolerance "
                f"{tolerance} Å"
            )
    names = [f"_space_group_IT_number {data.number}"]
    standard = np.allclose(data.transformation_matrix, np.eye(3)) and np.allclose(
        data.origin_shift - np.round(data.origin_shift), 0, atol=1e-6
    )
    if standard:
        names.append(f"_space_group_name_H-M_alt '{data.international}'")
    operations = [_operation_text(r, t) for r, t in zip(rotations, translations)]
    return first, operations, names


def _block(system: System, name: str, symmetry: bool, tolerance: float) -> str:
    table = system.table
    symbols = isotope_symbols(table)
    if not symbols:
        raise InvalidParameter("a CIF needs at least one atom")
    box = system.box
    # the cell parameters of a CIF describe right-handed vectors only
    axes = [0, 2, 1] if np.linalg.det(box.matrix) < 0 else [0, 1, 2]
    rotation = Box(box.matrix[axes]).to_lammps().rotation
    lattice = box.matrix[axes] @ rotation
    fractions = box.to_fractional(system["positions"])[:, axes]
    lengths = np.linalg.norm(lattice, axis=1)
    angles = []
    for i, j in ((1, 2), (0, 2), (0, 1)):
        cosine = lattice[i] @ lattice[j] / (lengths[i] * lengths[j])
        angle = 90.0 if abs(cosine) < 1e-12 else np.degrees(np.arccos(cosine))
        angles.append(angle)

    charge = _column(table, "charge")
    occupancy = _column(table, "occupancy")
    iso = _column(table, "u_iso")
    tensors = _column(table, "u_aniso")
    if tensors is not None:
        tensors = rotation.T @ tensors.reshape(-1, 3, 3) @ rotation
    groups = _column(table, "disorder_group")
    moments = _column(table, "magmoms")
    if moments is not None:
        if moments.ndim == 1:  # numbers are moments along z
            moments = np.outer(moments, [0.0, 0.0, 1.0])
        moments = moments @ rotation
        # components along the unit lattice vectors
        moments = (moments @ np.linalg.inv(lattice)) * lengths
    types = [
        _type_symbol(s, 0 if charge is None else q)
        for s, q in zip(symbols, symbols if charge is None else charge)
    ]
    labels = _labels(table, symbols)

    chosen = np.arange(len(symbols))
    operations, named = ["x,y,z"], ["_space_group_IT_number 1",
                                    "_space_group_name_H-M_alt 'P 1'"]  # fmt: skip
    if symmetry:
        if not box.pbc.all():
            raise InvalidParameter("symmetry=True needs a periodic box")
        if moments is not None:
            if np.abs(moments).max() > 1e-8:
                raise InvalidParameter(
                    "symmetry=True does not write magnetic space groups: use "
                    "symmetry=False"
                )
            # a loop of moments would make the reader take magnetic operations
            moments = None
        alike = [pl.Series("type", types)]
        for key, values in (("occupancy", occupancy), ("iso", iso)):
            if values is not None:
                alike.append(pl.Series(key, np.nan_to_num(values, nan=-1).round(6)))
        if groups is not None:
            alike.append(pl.Series("group", groups.astype(str)))
        kinds = pl.DataFrame(alike).select(pl.struct(pl.all()).rank("dense"))
        chosen, operations, named = _inequivalent(
            fractions,
            lattice,
            kinds.to_series().to_numpy().astype(np.int64),
            tensors,
            tolerance,
        )

    lines = [f"data_{name}"]
    for key, value in zip("abc", lengths):
        lines.append(f"_cell_length_{key} {_number(value)}")
    for key, value in zip(("alpha", "beta", "gamma"), angles):
        lines.append(f"_cell_angle_{key} {_number(value)}")
    lines += [*named, "loop_", "_space_group_symop_operation_xyz"]
    lines += [f"'{op}'" for op in operations]

    def loop(tags: list[str], rows) -> None:
        lines.extend(["loop_", *tags, *(" ".join(row) for row in rows)])

    if charge is not None:
        kinds = dict((types[k], charge[k]) for k in chosen)
        loop(
            ["_atom_type_symbol", "_atom_type_oxidation_number"],
            [(t, _number(q)) for t, q in kinds.items()],
        )
    tags = ["_atom_site_label", "_atom_site_type_symbol"]
    tags += [f"_atom_site_fract_{k}" for k in "xyz"]
    columns = [
        labels,
        types,
        *[[f"{v:.12f}" for v in fractions[:, k]] for k in range(3)],
    ]
    for tag, values in (
        ("_atom_site_occupancy", occupancy),
        ("_atom_site_U_iso_or_equiv", iso),
    ):
        if values is not None:
            tags.append(tag)
            columns.append([_number(v) for v in values])
    if groups is not None:
        words = [str(g) or "." for g in groups]
        if not all(_WORD.fullmatch(w) for w in words):
            raise InvalidParameter("disorder groups must be words without blanks")
        tags.append("_atom_site_disorder_group")
        columns.append(words)
    loop(tags, [[c[k] for c in columns] for k in chosen])
    if tensors is not None:
        # CIF refers U to the reciprocal vectors made unit long
        reciprocal = np.linalg.norm(np.linalg.inv(lattice), axis=0)
        inverse = np.linalg.inv(lattice)
        u = inverse.T @ tensors @ inverse / np.outer(reciprocal, reciprocal)
        parts = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
        loop(
            ["_atom_site_aniso_label"]
            + [f"_atom_site_aniso_U_{i + 1}{j + 1}" for i, j in parts],
            [
                (labels[k], *(_number(u[k, i, j]) for i, j in parts))
                for k in chosen
                if not np.isnan(u[k]).all()
            ],
        )
    if moments is not None:
        loop(
            [
                "_space_group_symop_magn_operation.id",
                "_space_group_symop_magn_operation.xyz",
            ],
            [("1", "x,y,z,+1")],
        )
        loop(
            ["_atom_site_moment.label"]
            + [f"_atom_site_moment.crystalaxis_{k}" for k in "xyz"],
            [(labels[k], *(_number(v) for v in moments[k])) for k in chosen],
        )
    return "\n".join(lines) + "\n"


def write_cif(
    file: BinaryIO,
    systems: Iterable[System],
    *,
    symmetry: bool = False,
    tolerance: float = 1e-5,
) -> None:
    """Writes each system as a data block."""
    if not tolerance > 0:
        raise InvalidParameter(f"tolerance must be positive, not {tolerance!r}")
    used: set[str] = set()
    for number, system in enumerate(systems, 1):
        name = system.info.get("name")
        if not isinstance(name, str) or not name or name.split() != [name]:
            name = f"frame_{number}"
        while name.lower() in used:
            name = f"{name}_{number}"
        used.add(name.lower())
        file.write(_block(system, name, symmetry, tolerance).encode())
