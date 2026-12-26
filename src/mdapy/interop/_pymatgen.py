# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Conversion between System and the structures of pymatgen."""

import warnings
from typing import Any

import numpy as np

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.elements import atomic_masses
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.interop._ase import _vectors
from mdapy.io._poscar import _directions

# pymatgen keeps velocities in Å/fs, as POSCAR files do.
_PS_PER_FS = 1e-3
# Columns of a System that a pymatgen structure holds elsewhere.
_HELD = {"positions", "element", "velocities", "movable"}


def _pymatgen():
    try:
        from pymatgen.core import Lattice, Molecule, Structure
    except ImportError:  # pragma: no cover - pymatgen is installed for the tests
        raise ImportError("converting to and from pymatgen needs pymatgen") from None
    return Lattice, Molecule, Structure


def to_pymatgen(system: System) -> Any:
    """The system as a pymatgen ``Structure``.

    Parameters
    ----------
    system : System
        The atoms, with an ``element`` column. The box becomes the lattice
        with its periodicity, and the positions are taken from the origin
        of the box; ``velocities`` (in Å/fs, as pymatgen keeps them) and
        ``movable`` (as ``selective_dynamics``) and other numeric columns
        become site properties; ``info`` becomes the properties.

    Returns
    -------
    pymatgen.core.Structure
        A new structure; nothing is shared with the system.

    Raises
    ------
    MissingProperty
        If the system has no ``element`` column.
    """
    Lattice, _, Structure = _pymatgen()
    table = system.table
    if "element" not in table.columns:
        raise MissingProperty("a pymatgen structure needs the element column")
    box = system.box
    sites: dict[str, Any] = {}
    if "velocities" in table.columns:
        sites["velocities"] = table["velocities"].to_numpy() * _PS_PER_FS
    if "movable" in table.columns:
        # of the lattice vectors, as in the POSCAR files pymatgen has them from
        sites["selective_dynamics"] = _directions(
            table["movable"].to_numpy(), box.matrix, reading=False
        )
    for name in table.columns:
        if name not in _HELD:
            values = table[name].to_numpy()
            if values.dtype.kind in "biuf":
                sites[name] = values.copy()
    return Structure(
        Lattice(box.matrix, pbc=tuple(bool(p) for p in box.pbc)),
        table["element"].cast(str).to_list(),
        system["positions"] - box.origin,
        coords_are_cartesian=True,
        site_properties={k: list(v) for k, v in sites.items()},
        properties=dict(system.info),
    )


def from_pymatgen(structure: Any) -> System:
    """A pymatgen ``Structure`` or ``Molecule`` as a System.

    Parameters
    ----------
    structure : pymatgen.core.Structure or pymatgen.core.Molecule
        The atoms, each site of one element. The lattice of a structure
        becomes the box, with its periodicity; a molecule gets a box that
        encloses it, not periodic. The site properties ``velocities``
        (Å/fs) and ``selective_dynamics`` become ``velocities`` (Å/ps) and
        ``movable``, other numeric site properties columns of the same name;
        the properties become ``info``. The site property ``magmom``, or the
        spins of the species, 0 where a species has none, become the column
        ``magmoms`` too, (N, 3) in Bohr magnetons, numbers along z, unless
        there is one. With deuterium or tritium the column ``mass`` holds
        the masses. A site property that lacks a value for some site is left
        out with a warning.

    Returns
    -------
    System
        A new system; nothing is shared with the structure.

    Raises
    ------
    InvalidParameter
        If a site is disordered, with more than one element.
    """
    _, _, Structure = _pymatgen()
    if not structure.is_ordered:
        raise InvalidParameter("a site of the structure holds more than one element")
    box = None
    if isinstance(structure, Structure):
        lattice = structure.lattice
        box = Box(lattice.matrix, pbc=lattice.pbc)
    elements = [site.specie.symbol for site in structure]
    columns: dict[str, Any] = {}
    for name, values in structure.site_properties.items():
        try:
            array = np.array(values)
        except ValueError:  # vectors for some sites only
            array = np.array(None)
        if array.dtype == object:
            warnings.warn(
                f"the site property {name!r} is not a number, or as many, for every "
                "site and is left out",
                stacklevel=2,
            )
        elif name == "velocities":
            columns["velocities"] = array.astype(np.float64) / _PS_PER_FS
        elif name == "selective_dynamics":
            free = array.astype(bool)
            columns["movable"] = (
                free if box is None else _directions(free, box.matrix, reading=True)
            )
        elif array.dtype.kind in "biuf":
            columns[name] = array
    spins = [getattr(site.specie, "spin", None) for site in structure]
    if "magmoms" not in columns:
        moments = columns.get("magmom")
        if moments is not None and moments.shape[1:] in ((), (3,)):
            columns["magmoms"] = _vectors(moments)
        elif "magmom" not in structure.site_properties and any(
            spin is not None for spin in spins
        ):
            columns["magmoms"] = _vectors([spin or 0.0 for spin in spins])
    if "mass" not in columns:
        species = [getattr(site.specie, "element", site.specie) for site in structure]
        isotopes = [
            k for k, s in enumerate(species) if getattr(s, "name", "") in ("D", "T")
        ]
        if isotopes:
            masses = np.array(atomic_masses(elements))
            masses[isotopes] = [float(species[k].atomic_mass) for k in isotopes]
            columns["mass"] = masses
    system = System(
        np.array(structure.cart_coords, dtype=np.float64),
        box,
        elements=elements,
        info=dict(structure.properties),
    )
    return system.with_columns(**columns) if columns else system
