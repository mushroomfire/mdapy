# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""A picture of a system in one call."""

import inspect
from collections.abc import Mapping
from os import PathLike
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy import _colors
from mdapy.core._atoms import _mask
from mdapy.core.system import System
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList
from mdapy.visualization._legend import _legend_width, _with_legend
from mdapy.visualization._scene import (
    LABEL_COLORS,
    Scene,
    _color,
    element_colors,
    element_radii,
    write_png,
)
from mdapy.visualization._scene import colormap as _colormap

# colors of the faces of Voronoi cells by their number of edges, 3 to 9
_ORDER_COLORS = np.array(_colors.FACES)


def atom_names(system: System) -> np.ndarray:
    """The names the colors and radii of the atoms go by.

    Parameters
    ----------
    system : System
        The atoms.

    Returns
    -------
    numpy.ndarray
        (N,) str, their elements; atoms of a type without an element, or of the
        element X, named after their type: ``Type 1``, ``Type 2`` and so on.
    """
    kinds, index = _kinds(system)
    return np.array(kinds, dtype=str)[index]


def _kinds(system: System) -> tuple[list[str], np.ndarray]:
    """The different atom_names and which of them each atom has, from the
    numbers in the columns: millions of strings take long."""
    table = system.table
    typed = "type" in table.columns
    if "element" not in table.columns:
        if not typed:
            return ["X"], np.zeros(len(system), dtype=np.int64)
        types = table["type"].unique().sort().to_numpy()
        return [f"Type {t}" for t in types], np.searchsorted(
            types, table["type"].to_numpy()
        )
    kinds = table["element"].dtype.categories.to_list()
    index = table["element"].to_physical().to_numpy().astype(np.int64)
    unnamed = index == kinds.index("X")
    if not typed or not unnamed.any():
        return kinds, index
    values = table["type"].to_numpy()[unnamed]
    types = np.unique(values)
    index[unnamed] = len(kinds) + np.searchsorted(types, values)
    return kinds + [f"Type {t}" for t in types], index


def atom_colors(
    system: System,
    color: Any = None,
    *,
    colormap: str = "viridis",
    value_range: Any = None,
    elements: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """(N, 3) sRGB colors of the atoms of a system.

    Parameters
    ----------
    system : System
        The atoms.
    color : optional
        None for the ``color`` column of the system where it has one, else
        the colors of the elements; one color for all; (N, 3) colors; a
        column, a component such as ``"positions.z"``, an expression over
        the columns or (N,) values through the colormap; or a structure
        result, with ``structure`` and ``colors``.
    colormap : str, optional
        The colormap of values. Default viridis.
    value_range : sequence of float64, optional
        The values at the two ends of the colormap.
    elements : mapping, optional
        Colors of elements, such as ``{"Cu": "#d4875a"}``, in place of
        their own, for the colors of the elements.

    Returns
    -------
    numpy.ndarray
        (N, 3) float64 colors from 0 to 1.
    """
    n = len(system)
    if color is None:
        if "color" in system.table.columns:
            return np.asarray(system["color"], dtype=float).reshape(n, 3).copy()
        kinds, index = _kinds(system)
        colors = element_colors(kinds)[index]
        for symbol, chosen in (elements or {}).items():
            value = _color(chosen)
            if symbol in kinds:
                colors[index == kinds.index(symbol)] = value
        return colors
    if hasattr(color, "structure") and hasattr(color, "colors"):
        palette = np.asarray(color.colors, dtype=float)
        return palette[np.asarray(color.structure, dtype=np.int64)]
    if isinstance(color, str):
        if color in system.table.columns:
            values = system.table[color].to_numpy()
        else:
            try:
                return np.broadcast_to(_color(color), (n, 3)).copy()
            except InvalidParameter:
                # not a color: a component or an expression, as in color_coding
                try:
                    values = np.asarray(system[color], dtype=float)
                except (InvalidParameter, TypeError, ValueError):
                    raise InvalidParameter(
                        f"unknown color {color!r}: not a color, a column, a "
                        "component or an expression of numbers"
                    ) from None
        if values.ndim != 1:
            raise InvalidParameter(f"{color} has components: give one of them")
        return _colormap(values, colormap, value_range)
    array = np.asarray(color) if not isinstance(color, str) else None
    if array is not None and array.dtype.kind not in "fiub":
        raise InvalidParameter(f"color must hold numbers, not {array.dtype}")
    if array is not None and array.shape == (n, 3):
        return np.asarray(array, dtype=float)
    if array is not None and array.shape == (n,) and n != 3:
        return _colormap(array, colormap, value_range)
    return np.broadcast_to(_color(color), (n, 3)).copy()


def _legend_items(
    system: System,
    color: Any,
    shown: np.ndarray,
    legend: Any,
    colormap: str,
    value_range: Any,
) -> dict[str, Any]:
    """What the colors of the atoms shown mean, as arguments of the legend."""
    title = legend if isinstance(legend, str) else ""
    if isinstance(legend, Mapping):
        return {"names": list(legend), "colors": list(legend.values())}
    if color is None and "color" not in system.table.columns:
        kinds, index = _kinds(system)
        present = np.unique(index[shown])
        palette = element_colors(kinds)
        return {
            "names": [kinds[k] for k in present],
            "colors": palette[present],
            "title": title,
        }
    if hasattr(color, "structure") and hasattr(color, "colors"):
        present = np.unique(np.asarray(color.structure)[shown])
        return {
            "names": [color.names[k] for k in present],
            "colors": np.asarray(color.colors, dtype=float)[present],
            "title": title,
        }
    values = None
    if isinstance(color, str) and color in system.table.columns:
        values, title = system.table[color].to_numpy(), title or color
    elif isinstance(color, str):
        try:  # a component or an expression; a single color has no legend
            _color(color)
        except InvalidParameter:
            values, title = np.asarray(system[color], dtype=float), title or color
    elif color is not None:
        array = np.asarray(color)
        if array.shape == (len(system),) and len(system) != 3:
            values = array
    if values is None:
        raise InvalidParameter(
            "a legend needs structures, elements or values to explain; for colors "
            "of your own, give it a mapping of names to colors"
        )
    if colormap == "labels":
        present = np.unique(values[shown])
        if len(present) > len(LABEL_COLORS):
            raise InvalidParameter(
                f"a legend of labels explains at most {len(LABEL_COLORS)} values, "
                f"not {len(present)}"
            )
        rank = np.searchsorted(np.unique(values), present)
        return {
            "names": [str(value.item()) for value in present],
            "colors": LABEL_COLORS[rank % len(LABEL_COLORS)],
            "title": title,
        }
    if value_range is None:
        finite = values[np.isfinite(values)]
        low, high = (finite.min(), finite.max()) if len(finite) else (0.0, 1.0)
    else:
        low, high = value_range
    return {"title": title, "bar": (float(low), float(high), colormap)}


def atom_radii(
    system: System,
    kind: str = "display",
    *,
    elements: Mapping[str, float] | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """(N,) radii of the atoms of a system in Å.

    Parameters
    ----------
    system : System
        The atoms.
    kind : {"display", "covalent", "vdw"}, optional
        The radii of the elements: those pictures show, the covalent radii or
        the van der Waals radii. Default display.
    elements : mapping, optional
        Radii of elements in Å, such as ``{"C": 0.6}``, in place of their
        own.
    scale : float64, optional
        A factor of every radius. Default 1.

    Returns
    -------
    numpy.ndarray
        (N,) float64, the ``radius`` column of the system where it has one, else the
        radii of the elements, times the scale.
    """
    if "radius" in system.table.columns:
        return np.asarray(system["radius"], dtype=float) * float(scale)
    kinds, index = _kinds(system)
    radii = np.asarray(element_radii(kinds, kind), dtype=float)[index]
    for symbol, chosen in (elements or {}).items():
        value = float(chosen)
        if symbol in kinds:
            radii[index == kinds.index(symbol)] = value
    return radii * float(scale)


def _with_colors(system: System, colors: np.ndarray, atoms: ArrayLike | None) -> System:
    """The system with its color column, the atoms not given in the colors
    they had."""
    if atoms is not None:
        chosen = _mask(atoms, len(system))
        colors = np.where(chosen[:, None], colors, atom_colors(system))
    return system.with_columns(color=np.asarray(colors, dtype=float))


def color_by_type(
    system: System, column: str, *, atoms: ArrayLike | None = None
) -> System:
    """The atoms colored by the value of a column, as OVITO's color by type:
    one of ``LABEL_COLORS`` for each value, in increasing order.

    Parameters
    ----------
    system : System
        The atoms.
    column : str
        A column of values of one component, such as ``"element"``,
        ``"type"`` or ``"cluster"``, or an expression over the columns.
    atoms : array_like, optional
        A boolean mask or indices of the atoms to color; the others keep
        their colors. All by default.

    Returns
    -------
    System
        The system with the colors in its ``color`` column.
    """
    values = np.asarray(system[column])
    if values.ndim != 1:
        raise InvalidParameter(f"{column} has components: give one of them")
    _, kind = np.unique(values, return_inverse=True)
    return _with_colors(
        system, LABEL_COLORS[kind.reshape(-1) % len(LABEL_COLORS)], atoms
    )


def color_coding(
    system: System,
    column: str,
    *,
    colormap: str = "rainbow",
    value_range: Any = None,
    atoms: ArrayLike | None = None,
) -> System:
    """The atoms colored by the values of a column through a colormap, as
    OVITO's color coding.

    Parameters
    ----------
    system : System
        The atoms.
    column : str
        A column of numbers, a component such as ``"velocities.z"`` or an
        expression over the columns.
    colormap : str, optional
        One of ``COLORMAPS``. Default rainbow, as OVITO's.
    value_range : sequence of float64, optional
        (low, high) values of the two ends; by default the smallest and the
        largest finite value of the atoms colored.
    atoms : array_like, optional
        A boolean mask or indices of the atoms to color; the others keep
        their colors. All by default.

    Returns
    -------
    System
        The system with the colors in its ``color`` column.
    """
    try:
        values = np.asarray(system[column], dtype=float)
    except (TypeError, ValueError):
        raise InvalidParameter(f"{column} is not numbers") from None
    if values.ndim != 1:
        raise InvalidParameter(f"{column} has components: give one of them")
    if value_range is None and atoms is not None:
        chosen = values[_mask(atoms, len(system))]
        finite = chosen[np.isfinite(chosen)]
        if len(finite):
            value_range = (float(finite.min()), float(finite.max()))
    return _with_colors(system, _colormap(values, colormap, value_range), atoms)


def assign_color(
    system: System, color: Any, *, atoms: ArrayLike | None = None
) -> System:
    """The atoms in one color, as OVITO's assign color.

    Parameters
    ----------
    system : System
        The atoms.
    color : str or sequence of float64
        A color: three numbers from 0 to 1, a code ``"#rrggbb"`` or a name
        such as ``"red"``.
    atoms : array_like, optional
        A boolean mask or indices of the atoms to color; the others keep
        their colors. All by default.

    Returns
    -------
    System
        The system with the colors in its ``color`` column.
    """
    colors = np.broadcast_to(_color(color), (len(system), 3))
    return _with_colors(system, colors, atoms)


#: The ways atoms and bonds are drawn: the radius of the atoms, the bonds
#: drawn and the radius of the bonds, each unless given.
REPRESENTATIONS: dict[str, tuple[Any, Any, float]] = {
    # atoms as spheres of their display radius
    "spheres": ("display", None, 0.15),
    # small balls, a quarter of the van der Waals radius, and covalent bonds
    "ball_and_stick": (("vdw", 0.25), "covalent", 0.15),
    # atoms as spheres of their van der Waals radius
    "space_filling": ("vdw", None, 0.15),
    # covalent bonds as sticks with round ends
    "licorice": (None, "covalent", 0.2),
}

# added to the sum of two covalent radii for a bond, as in Jmol
_BOND_TOLERANCE = 0.45


def covalent_bonds(system: System) -> NeighborList:
    """The covalent bonds of a system: the pairs of atoms closer than the sum
    of their covalent radii and 0.45 Å.

    Parameters
    ----------
    system : System
        The atoms, with an element column.

    Returns
    -------
    NeighborList
        The bonds, each pair both ways.
    """
    if "element" not in system.table.columns:
        raise InvalidParameter("covalent bonds need an element column")
    names = system.table["element"].cast(pl.String)
    kinds = names.unique(maintain_order=True).to_list()
    types = names.replace_strict(kinds, list(range(len(kinds))), return_dtype=pl.Int32)
    types = types.to_numpy()
    radii = element_radii(kinds, "covalent")
    limits = radii[:, None] + radii[None, :] + _BOND_TOLERANCE
    largest = float(limits.max(initial=_BOND_TOLERANCE))
    return NeighborList.build(system, largest)._cut(largest, limits, types)


def render(
    system: System,
    path: str | PathLike | None = None,
    *,
    atoms: ArrayLike | None = None,
    color: Any = None,
    colormap: str = "viridis",
    value_range: Any = None,
    representation: str = "spheres",
    radius: Any = None,
    bonds: Any = None,
    bond_radius: float | None = None,
    box: bool = True,
    box_radius: float | None = None,
    box_color: Any = "black",
    polyhedra: Any = None,
    polyhedra_alpha: float = 0.6,
    polyhedra_color: str = "atom",
    polyhedra_edges: float | None = None,
    mesh: Any = None,
    mesh_color: Any = "#aacffa",
    mesh_alpha: float = 1.0,
    dislocations: Any = None,
    dislocation_radius: float = 0.5,
    dislocation_color: Any = "family",
    burgers_vectors: bool = False,
    burgers_scale: float = 3.0,
    burgers_radius: float = 0.3,
    burgers_color: Any = (0.7, 0.7, 0.7),
    vectors: Any = None,
    vector_scale: float = 1.0,
    vector_radius: float = 0.5,
    vector_color: Any = "#ed733f",
    vector_alignment: str = "base",
    lines: Any = None,
    line_radius: float = 0.1,
    line_color: Any = (0.6, 0.6, 0.6),
    wrap_lines: bool = False,
    legend: Any = False,
    **options: Any,
) -> np.ndarray:
    """A picture of a system: its atoms, optionally bonds, the box,
    Voronoi cells and a surface.

    Parameters
    ----------
    system : System
        The atoms.
    path : str or path-like, optional
        A PNG file to write the picture to.
    atoms : array_like, optional
        A boolean mask or indices of the atoms shown. Default all.
    color : optional
        The colors of the atoms, see ``atom_colors``. Default those of
        the elements.
    colormap : str, optional
        The colormap of values. Default viridis.
    value_range : sequence of float64, optional
        The values at the two ends of the colormap.
    representation : str, optional
        How atoms and bonds are drawn, one of ``REPRESENTATIONS``: spheres,
        ball_and_stick, space_filling or licorice. It sets the defaults of
        radius, bonds and bond_radius. Default spheres.
    radius : float32, array_like or str, optional
        Radius of the atoms in Å, one or (N,) each, or the radii of the
        elements: "display", "covalent" or "vdw". Default the ``radius``
        column of the system where it has one, else that of the
        representation.
    bonds : float64, NeighborList, "covalent" or "topology", optional
        Bonds between the atoms closer than this cutoff in Å, the pairs of a
        neighbor list, covalent bonds (see ``covalent_bonds``), or the
        bonds of the topology of the system, such as those of a LAMMPS data
        file or of ``mdapy.transform.create_bonds``.
        Default that of the representation.
    bond_radius : float32, optional
        Radius of the bonds in Å. Default that of the representation.
    box : bool, optional
        Draw the edges of the box. Default True.
    box_radius : float32, optional
        Radius of the edges in Å. Default a tenth of the median atom radius.
    box_color : color, optional
        Color of the edges. Default black.
    polyhedra : VoronoiPolyhedra, optional
        Voronoi cells to draw for the atoms shown.
    polyhedra_alpha : float32, optional
        Opacity of the cells. Default 0.6.
    polyhedra_color : {"atom", "edges"}, optional
        Color the faces as their atoms, or by their number of edges.
        Default atom.
    polyhedra_edges : float32, optional
        Radius in Å of the edges of the cells; 0 draws none. Default a
        twentieth of the median atom radius.
    mesh : TriangleMesh, optional
        A surface to draw, such as that of
        ``mdapy.analysis.SurfaceMesh``. Triangles across a periodic
        boundary are cut there, the part outside moved in through the
        opposite face.
    mesh_color : optional
        One color for the surface, or (F, 3) colors of its triangles.
        Default light blue.
    mesh_alpha : float32, optional
        Opacity of the surface. Default 1.
    dislocations : DislocationResult, optional
        Dislocation lines to draw, such as those of
        ``mdapy.analysis.DislocationAnalysis``: tubes in the color of
        the family of their Burgers vector, cut at the periodic boundaries,
        the parts outside moved in through the opposite faces.
    dislocation_radius : float32, optional
        Radius of the tubes in Å. Default 0.5.
    dislocation_color : optional
        "family" for the color of the family of the Burgers vector of each
        line, "character" for the angle of each piece of a line to its
        Burgers vector, from blue for screw (0°) to red for edge (90°) on
        the colormap coolwarm, or one color. Default "family".
    burgers_vectors : bool, optional
        Also draw the Burgers vector of each line: an arrow from the middle
        of the line along the vector in space. Default False.
    burgers_scale : float32, optional
        Length of the arrows in units of the Burgers vectors. Default 3.
    burgers_radius : float32, optional
        Radius of the shafts of the arrows in Å. Default 0.3.
    burgers_color : optional
        One color for the arrows, or "family" for the color of each line.
        Default light gray.
    vectors : str or array_like, optional
        A column of three components, such as displacement, velocities or
        forces, or (N, 3) vectors: an arrow for each atom shown. A column of one
        component or (N,) values, such as collinear moments, are arrows along z.
    vector_scale : float32, optional
        Length of the arrows in units of the vectors; negative reverses
        them. Default 1.
    vector_radius : float32, optional
        Radius of the shafts of the arrows in Å. Default 0.5.
    vector_color : optional
        One color for the arrows, or "atom" for the color of each atom.
        Default orange.
    vector_alignment : {"base", "center", "head"}, optional
        The point of the arrow at its atom: its tail, its middle or its
        tip. Default base.
    lines : array_like or sequence of array_like, optional
        Polylines to draw, such as the paths of
        ``mdapy.analysis.trajectory_lines``: (M, T, 3) points, or
        (T, 3) points of each line.
    line_radius : float32, optional
        Radius of the lines in Å. Default 0.1.
    line_color : optional
        One color for the lines, or a color for each line. Default gray.
    wrap_lines : bool, optional
        Cut the lines at the periodic faces of the box and move the parts
        outside in through the opposite faces (True), or draw them as they
        are (False, default).
    legend : bool, str or mapping, optional
        A legend in a column of its own at the left of the picture, the scene
        framed in the rest, drawn by matplotlib. True gives the names
        of the structures or elements of the atoms shown with their colors, or
        a bar with the values and the colormap of a column or of (N,) values.
        A string does the same with this title, as for values that have no
        name. A mapping gives its own names and colors. Default none.
    **options
        The options of ``Scene.render``, such as width, height, view,
        style, zoom, perspective and background.

    Returns
    -------
    numpy.ndarray
        (height, width, 4) uint8 RGBA picture.
    """
    n = len(system)
    shown = np.ones(n, dtype=bool)
    if atoms is not None:
        mask = np.asarray(atoms)
        if mask.dtype == bool:
            if mask.shape != (n,):
                raise InvalidParameter(f"a mask of atoms must have {n} entries")
            shown = mask.copy()
        else:
            if mask.size and not np.issubdtype(mask.dtype, np.integer):
                raise InvalidParameter("atoms must be a mask or indices of atoms")
            if mask.size and not -n <= mask.min() <= mask.max() < n:
                raise InvalidParameter(f"the indices of atoms must be below {n}")
            shown = np.zeros(n, dtype=bool)
            shown[mask.astype(np.int64)] = True
    if representation not in REPRESENTATIONS:
        raise InvalidParameter(
            f"representation must be one of {tuple(REPRESENTATIONS)}, "
            f"not {representation!r}"
        )
    default_radius, default_bonds, default_bond_radius = REPRESENTATIONS[representation]
    bond_radius = default_bond_radius if bond_radius is None else float(bond_radius)
    if bonds is None:
        bonds = default_bonds
    if radius is None and "radius" in system.table.columns:
        radius = np.asarray(system["radius"], dtype=float)
    if radius is None:
        radius = bond_radius if default_radius is None else default_radius
    colors = atom_colors(system, color, colormap=colormap, value_range=value_range)
    if isinstance(radius, tuple) and len(radius) == 2 and isinstance(radius[0], str):
        kinds, kind_of = _kinds(system)
        radii = element_radii(kinds, radius[0])[kind_of] * radius[1]  # a fraction
    elif isinstance(radius, str):
        kinds, kind_of = _kinds(system)
        radii = element_radii(kinds, radius)[kind_of]
    else:
        radii = np.asarray(radius, dtype=float)
        if radii.ndim > 0 and radii.shape != (n,):
            raise InvalidParameter(
                f"radius must be one number or {n}, not {radii.shape}"
            )
        radii = np.broadcast_to(radii, (n,)).copy()
    index = np.flatnonzero(shown)
    every = len(index) == n
    scene = Scene()
    scene.add_spheres(
        system["positions"] if every else system["positions"][index],
        radii if every else radii[index],
        colors if every else colors[index],
        ids=index,
    )
    if isinstance(bonds, str) and bonds == "topology":
        # the bonds of the topology, each to the nearest image of its second
        # atom, each half from its own atom in its color
        topology = system.topology
        if topology is None or not len(topology.bonds):
            raise MissingProperty("bonds='topology' needs bonds in the topology")
        bonded = np.asarray(topology.bonds["atoms"].to_list(), dtype=np.int64)
        bonded = bonded[shown[bonded[:, 0]] & shown[bonded[:, 1]]]
        first, second = bonded[:, 0], bonded[:, 1]
        at = system["positions"]
        step = system.box.minimum_image(at[second] - at[first])
        bond_ids = np.full(len(bonded), n)
        scene.add_cylinders(
            at[first], at[first] + 0.5 * step, bond_radius, colors[first], ids=bond_ids
        )
        scene.add_cylinders(
            at[second],
            at[second] - 0.5 * step,
            bond_radius,
            colors[second],
            ids=bond_ids,
        )
    elif bonds is not None:
        if isinstance(bonds, NeighborList):
            nl = bonds
        elif isinstance(bonds, str):
            if bonds != "covalent":
                raise InvalidParameter(
                    "bonds must be a cutoff, a NeighborList, covalent or topology, "
                    f"not {bonds!r}"
                )
            nl = covalent_bonds(system)
        else:
            nl = NeighborList.build(system, float(bonds))
        i, j = nl.i.astype(np.int64), nl.j.astype(np.int64)
        both = shown[i] & shown[j]
        inside = (nl.shifts == 0).all(axis=1)
        # each half of a bond in the color of its atom; across the boundary
        # each atom draws its own half only, as the pair comes both ways
        half = both & ((inside & (i < j)) | ~inside)
        start = system["positions"][i[half]]
        middle = start + 0.5 * nl.vectors[half]
        scene.add_cylinders(
            start, middle, bond_radius, colors[i[half]], ids=np.full(int(half.sum()), n)
        )
        other = both & inside & (i < j)
        end = system["positions"][j[other]]
        middle = end - 0.5 * nl.vectors[other]
        scene.add_cylinders(
            end, middle, bond_radius, colors[j[other]], ids=np.full(int(other.sum()), n)
        )
    if box:
        scale = float(np.median(radii[index])) if len(index) else 1.0
        scene.add_box(
            system.box,
            radius=0.1 * scale if box_radius is None else box_radius,
            color=box_color,
        )
    if polyhedra is not None:
        faces = []
        for i in index:
            faces.extend(
                range(polyhedra.face_offsets[i], polyhedra.face_offsets[i + 1])
            )
        faces = np.array(faces, dtype=np.int64)
        if len(faces):
            owner = np.repeat(np.arange(n), np.diff(polyhedra.face_offsets))[faces]
            starts = polyhedra.corner_offsets[faces]
            sizes = polyhedra.corner_offsets[faces + 1] - starts
            corners = np.concatenate(
                [polyhedra.corners[s : s + k] for s, k in zip(starts, sizes)]
            )
            offsets = np.concatenate([[0], np.cumsum(sizes)])
            if polyhedra_color == "atom":
                face_colors = colors[owner]
            elif polyhedra_color == "edges":
                face_colors = _ORDER_COLORS[np.clip(sizes, 3, 9) - 3]
            else:
                raise InvalidParameter(
                    f"polyhedra_color must be atom or edges, not {polyhedra_color!r}"
                )
            scene.add_polygons(
                polyhedra.vertices,
                offsets,
                corners,
                face_colors,
                alpha=polyhedra_alpha,
                ids=n + 1 + faces,
            )
            scale = float(np.median(radii[index]))
            edge_radius = (
                0.05 * scale if polyhedra_edges is None else float(polyhedra_edges)
            )
            if edge_radius > 0:
                # each edge of a cell once: consecutive corners of its faces
                following = np.concatenate(
                    [
                        np.roll(corners[a:b], -1)
                        for a, b in zip(offsets[:-1], offsets[1:])
                    ]
                )
                pairs = np.unique(
                    np.sort(np.stack([corners, following], axis=1), axis=1), axis=0
                )
                points = polyhedra.vertices
                scene.add_cylinders(
                    points[pairs[:, 0]],
                    points[pairs[:, 1]],
                    edge_radius,
                    (0.15, 0.15, 0.15),
                    ids=np.full(len(pairs), n),
                )
                joints = np.unique(pairs)  # round corners
                scene.add_spheres(
                    points[joints],
                    edge_radius,
                    (0.15, 0.15, 0.15),
                    ids=np.full(len(joints), n),
                )
    if mesh is not None:
        corners, triangle = mesh.pieces()
        rgb = np.asarray(
            _color(mesh_color) if isinstance(mesh_color, str) else mesh_color,
            dtype=float,
        )
        if rgb.shape == (len(mesh), 3):
            rgb = rgb[triangle]
        elif rgb.shape != (3,):
            raise InvalidParameter(
                f"mesh_color must be one color or {len(mesh)} colors, "
                f"not shape {rgb.shape}"
            )
        # one id for the whole surface, after those of the atoms and cells
        surface = n + 1 + (0 if polyhedra is None else len(polyhedra.j))
        scene.add_triangles(
            corners, rgb, alpha=mesh_alpha, ids=np.full(len(corners), surface)
        )
    if dislocations is not None and dislocations.lines:
        from mdapy.analysis import DislocationAnalysis

        palette = DislocationAnalysis.FAMILY_COLORS[dislocations.crystal]
        if isinstance(dislocation_color, str) and dislocation_color in (
            "family",
            "character",
        ):
            one = None
        else:
            try:
                one = _color(dislocation_color)
            except InvalidParameter:
                raise InvalidParameter(
                    "dislocation_color must be family, character or one color, "
                    f"not {dislocation_color!r}"
                ) from None
        starts, ends, rgb = [], [], []
        for line in dislocations.lines:
            a, b = _inside(line.points, system.box)
            starts.append(a)
            ends.append(b)
            if one is not None:
                rgb.append(np.tile(one, (len(a), 1)))
            elif dislocation_color == "character":
                rgb.append(_character_colors(b - a, line.spatial_burgers))
            else:
                rgb.append(np.tile(palette[line.family], (len(a), 1)))
        starts, ends, rgb = map(np.concatenate, (starts, ends, rgb))
        radius = float(dislocation_radius)
        if not radius > 0:
            raise InvalidParameter(
                f"dislocation_radius must be positive, not {dislocation_radius!r}"
            )
        ids = np.full(len(starts), n)
        scene.add_cylinders(starts, ends, radius, rgb, ids=ids)
        # round joints
        scene.add_spheres(starts, radius, rgb, ids=ids)
        scene.add_spheres(ends, radius, rgb, ids=ids)
        if burgers_vectors:
            _burgers_arrows(
                scene,
                dislocations,
                system.box,
                palette,
                float(burgers_scale),
                float(burgers_radius),
                burgers_color,
                n,
            )
    if lines is not None:
        _lines(scene, lines, system.box, line_radius, line_color, wrap_lines, n)
    if vectors is not None:
        _vector_arrows(
            scene,
            system,
            index,
            colors,
            vectors,
            float(vector_scale),
            float(vector_radius),
            vector_color,
            vector_alignment,
        )
    if legend is False or legend is None:
        return scene.render(path, **options)
    # the legend takes a column of its own at the left, the scene the rest
    items = _legend_items(system, color, shown, legend, colormap, value_range)
    defaults = inspect.signature(Scene.render).parameters
    width = int(options.get("width", defaults["width"].default))
    height = int(options.get("height", defaults["height"].default))
    # a picture too narrow for a column is left to the checks of the scene
    column = min(_legend_width(height, **items), width - 1) if width > 1 else 0
    image = _with_legend(
        scene.render(**(options | {"width": width - column})),
        options.get("background", defaults["background"].default),
        column=column,
        **items,
    )
    if path is not None:
        write_png(path, image)
    return image


def _vector_arrows(
    scene, system, index, colors, vectors, scale, radius, color, alignment
):
    """An arrow along the vector of each atom shown, as OVITO's vector
    display draws them: a shaft with a flat tail, a head 2.5 times as wide
    and 4.5 times as long as the radius of the shaft; an arrow shorter than
    its head only a cone, narrowed in proportion."""
    n = len(system)
    values = system[vectors] if isinstance(vectors, str) else vectors
    values = np.asarray(values, dtype=float)
    if values.shape == (n,):  # along z, as collinear moments
        values = values[:, None] * np.array([0.0, 0.0, 1.0])
    if values.shape != (n, 3):
        raise InvalidParameter(
            f"vectors must be a column of one or three components, ({n},) or ({n}, 3), "
            f"not shape {values.shape}"
        )
    if not (np.isfinite(scale) and scale != 0):
        raise InvalidParameter(f"vector_scale must be finite and not 0, not {scale!r}")
    if not (np.isfinite(radius) and radius > 0):
        raise InvalidParameter(f"vector_radius must be positive, not {radius!r}")
    shifts = {"base": 0.0, "center": -0.5, "head": -1.0}
    if alignment not in shifts:
        raise InvalidParameter(
            f"vector_alignment must be one of {tuple(shifts)}, not {alignment!r}"
        )
    if isinstance(color, str) and color == "atom":
        rgb = colors
    else:
        try:
            rgb = np.tile(_color(color), (n, 1))
        except InvalidParameter:
            raise InvalidParameter(
                f"vector_color must be one color or atom, not {color!r}"
            ) from None
    v = scale * np.nan_to_num(values[index])
    lengths = np.linalg.norm(v, axis=1)
    keep = lengths > 0
    atoms, v, lengths = index[keep], v[keep], lengths[keep]
    tails = system["positions"][atoms] + shifts[alignment] * v
    unit = v / lengths[:, None]
    head = 4.5 * radius
    long = lengths > head
    bases = tails + unit * np.maximum(lengths - head, 0.0)[:, None]
    shafts = atoms[long]
    scene.add_cylinders(tails[long], bases[long], radius, rgb[shafts], ids=shafts)
    disks, owner = _disks(tails[long], unit[long], np.full(len(shafts), radius), 16)
    scene.add_triangles(disks, rgb[shafts[owner]], ids=shafts[owner])
    widths = 2.5 * radius * np.minimum(lengths / head, 1.0)
    cones, owner = _cones(bases, tails + v, widths, 16)
    scene.add_triangles(cones, rgb[atoms[owner]], ids=atoms[owner])


def _lines(scene, lines, box, radius, color, wrap, id_):
    """Tubes along polylines with round joints, cut at the periodic faces
    with wrap."""
    radius = float(radius)
    if not (np.isfinite(radius) and radius > 0):
        raise InvalidParameter(f"line_radius must be positive, not {radius!r}")
    lines = [np.asarray(points, dtype=float).reshape(-1, 3) for points in lines]
    try:
        rgb = np.tile(_color(color), (len(lines), 1))
    except (InvalidParameter, ValueError, TypeError):
        # a color for each line
        try:
            rgb = np.array([_color(c) for c in color]).reshape(-1, 3)
        except (InvalidParameter, ValueError, TypeError):
            rgb = None
        if rgb is None or len(rgb) != len(lines):
            raise InvalidParameter(
                f"line_color must be one color or {len(lines)}, one for each "
                f"line, not {color!r}"
            ) from None
    starts, ends, joints, segment_rgb, joint_rgb = [], [], [], [], []
    for points, own in zip(lines, rgb):
        if wrap:
            a, b = _inside(points, box)
            joint = box.wrap(points[1:-1])[0] if len(points) > 2 else points[:0]
        else:
            a, b = points[:-1], points[1:]
            joint = points[1:-1]
        starts.append(a)
        ends.append(b)
        joints.append(joint)
        segment_rgb.append(np.tile(own, (len(a), 1)))
        joint_rgb.append(np.tile(own, (len(joint), 1)))
    if not starts:
        return
    starts, ends, joints, segment_rgb, joint_rgb = map(
        np.concatenate, (starts, ends, joints, segment_rgb, joint_rgb)
    )
    scene.add_cylinders(
        starts, ends, radius, segment_rgb, ids=np.full(len(starts), id_)
    )
    scene.add_spheres(joints, radius, joint_rgb, ids=np.full(len(joints), id_))


def _ring(centers, axes, radii, sides):
    """(M, sides + 1, 3) points around each center, in the plane normal to
    its unit axis, the last the first again."""
    other = np.where(
        (np.abs(axes[:, 0]) < 0.9)[:, None], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    )
    p = np.cross(axes, other)
    p /= np.linalg.norm(p, axis=1)[:, None]
    q = np.cross(axes, p)
    angles = 2 * np.pi * np.arange(sides + 1) / sides
    return centers[:, None] + radii[:, None, None] * (
        np.cos(angles)[None, :, None] * p[:, None]
        + np.sin(angles)[None, :, None] * q[:, None]
    )


def _disks(centers, axes, radii, sides):
    """The triangles of disks normal to their unit axes, and the disk of
    each triangle."""
    ring = _ring(centers, axes, radii, sides)
    center = np.broadcast_to(centers[:, None], ring[:, 1:].shape)
    triangles = np.stack([center, ring[:, :-1], ring[:, 1:]], axis=2)
    return triangles.reshape(-1, 3, 3), np.repeat(np.arange(len(centers)), sides)


def _cones(bases, tips, radii, sides):
    """The triangles of cones from their bases to their tips, sides and
    base disks, and the cone of each triangle."""
    axes = tips - bases
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    ring = _ring(bases, axes, radii, sides)
    tip = np.broadcast_to(tips[:, None], ring[:, 1:].shape)
    mantle = np.stack([ring[:, :-1], ring[:, 1:], tip], axis=2)
    disks, _ = _disks(bases, axes, radii, sides)
    triangles = np.concatenate([mantle, disks.reshape(len(bases), sides, 3, 3)], axis=1)
    return triangles.reshape(-1, 3, 3), np.repeat(np.arange(len(bases)), 2 * sides)


def _character_colors(pieces: np.ndarray, burgers: np.ndarray) -> np.ndarray:
    """(P, 3) colors of the pieces of a line by their angle to the Burgers
    vector, 0° screw blue to 90° edge red."""
    lengths = np.linalg.norm(pieces, axis=1) * np.linalg.norm(burgers)
    cosine = np.abs(pieces @ burgers) / np.where(lengths > 0, lengths, 1.0)
    angle = np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))
    return _colormap(angle, "coolwarm", value_range=(0.0, 90.0))


def _burgers_arrows(scene, dislocations, box, palette, scale, radius, color, id_):
    """An arrow of the Burgers vector of each line, from its middle, in the
    box; the shaft a cylinder with a round end, the head a cone of
    triangles."""
    if not (np.isfinite(scale) and scale > 0):
        raise InvalidParameter(f"burgers_scale must be positive, not {scale!r}")
    if not (np.isfinite(radius) and radius > 0):
        raise InvalidParameter(f"burgers_radius must be positive, not {radius!r}")
    if isinstance(color, str) and color == "family":
        rgb = np.array([palette[line.family] for line in dislocations.lines])
    else:
        try:
            one = _color(color)
        except InvalidParameter:
            raise InvalidParameter(
                f"burgers_color must be one color or family, not {color!r}"
            ) from None
        rgb = np.tile(one, (len(dislocations.lines), 1))
    tails, vectors = [], []
    for line in dislocations.lines:
        # the middle of the line by its length
        steps = np.linalg.norm(np.diff(line.points, axis=0), axis=1)
        along = np.concatenate([[0.0], np.cumsum(steps)])
        k = min(
            int(np.searchsorted(along, along[-1] / 2, side="right")) - 1, len(steps) - 1
        )
        t = 0.0 if steps[k] == 0 else (along[-1] / 2 - along[k]) / steps[k]
        middle = line.points[k] + t * (line.points[k + 1] - line.points[k])
        fraction = (middle - box.origin) @ box.inverse
        tails.append(middle - np.where(box.pbc, np.floor(fraction), 0.0) @ box.matrix)
        vectors.append(scale * line.spatial_burgers)
    tails, vectors = np.array(tails), np.array(vectors)
    lengths = np.linalg.norm(vectors, axis=1)
    unit = vectors / lengths[:, None]
    head = np.minimum(3.0 * radius, 0.5 * lengths)  # length of the head
    bases = tails + unit * (lengths - head)[:, None]
    ids = np.full(len(tails), id_)
    scene.add_cylinders(tails, bases, radius, rgb, ids=ids)
    scene.add_spheres(tails, radius, rgb, ids=ids)
    cones, owner = _cones(bases, tails + vectors, np.full(len(tails), 2.5 * radius), 24)
    scene.add_triangles(cones, rgb[owner], ids=np.full(len(cones), id_))


def _inside(points: np.ndarray, box: Any) -> tuple[np.ndarray, np.ndarray]:
    """The pieces of a polyline in the box: each segment cut where it
    crosses a periodic boundary, each piece moved into the box; the starts
    and ends of the pieces."""
    starts, ends = [], []
    for p, q in zip(points[:-1], points[1:]):
        f, g = (p - box.origin) @ box.inverse, (q - box.origin) @ box.inverse
        # the fractions of the segment where it crosses a periodic face
        cuts = [0.0, 1.0]
        for k in np.flatnonzero(box.pbc):
            low, high = sorted((f[k], g[k]))
            for face in range(int(np.floor(low)) + 1, int(np.floor(high)) + 1):
                cuts.append((face - f[k]) / (g[k] - f[k]))
        cuts = np.unique(np.clip(cuts, 0.0, 1.0))
        for s, t in zip(cuts[:-1], cuts[1:]):
            a, b = f + s * (g - f), f + t * (g - f)
            image = np.where(box.pbc, np.floor(0.5 * (a + b)), 0.0)
            starts.append((a - image) @ box.matrix + box.origin)
            ends.append((b - image) @ box.matrix + box.origin)
    return np.array(starts).reshape(-1, 3), np.array(ends).reshape(-1, 3)
