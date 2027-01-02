# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Plot templates for figures of journals, and plots of the results of mdapy,
with matplotlib."""

import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import combinations
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy.errors import InvalidParameter

# the range of the values and the diagonal of each axes with a parity plot
_PARITY: "weakref.WeakKeyDictionary[Any, tuple]" = weakref.WeakKeyDictionary()

MM = 1 / 25.4
"""Inches per millimetre."""
SINGLE = 88 * MM
"""Width of a single column, in inches."""
DOUBLE = 180 * MM
"""Width of a double column, in inches."""

#: Colors safe for color blindness, after Okabe and Ito.
COLORS = (
    "#0072b2",
    "#e69f00",
    "#009e73",
    "#d55e00",
    "#cc79a7",
    "#56b4e9",
    "#f0e442",
    "#000000",
)

#: Settings of matplotlib for figures of journals: sans-serif text of 5 to 7
#: points, thin lines, no top and right spines, vector fonts.
STYLE: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "axes.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelpad": 2,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "patch.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "stixsans",
    "mathtext.default": "regular",
}


def _pyplot() -> Any:
    import matplotlib.pyplot as plt  # loaded when used, so importing MDAPY stays quick

    return plt


@contextmanager
def style(
    *,
    font_size: float | None = None,
    line_width: float | None = None,
    colors: str | Sequence[str] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> Iterator[None]:
    """A context in which matplotlib uses ``STYLE`` and ``COLORS``, changed by
    the options.

    Parameters
    ----------
    font_size : float64, optional
        Size of the text in points; tick labels and legends 6/7 of it.
        Default 7.
    line_width : float64, optional
        Width of the lines of data in points. Default 1.
    colors : str or sequence of str, optional
        The colors that lines and points take in turn. Default ``COLORS``.
    settings : mapping, optional
        Any other settings of matplotlib (its rcParams) by their names, such
        as ``{"axes.grid": True}``; they take precedence over the options.

    Raises
    ------
    InvalidParameter
        For a size or width that is not positive, no colors, a color or a
        setting that matplotlib does not know.
    """
    plt = _pyplot()
    from cycler import cycler

    chosen = dict(STYLE)
    if font_size is not None:
        if not font_size > 0:
            raise InvalidParameter(f"font_size must be positive, not {font_size!r}")
        small = float(font_size) * 6 / 7
        for key in ("font.size", "axes.titlesize", "axes.labelsize"):
            chosen[key] = float(font_size)
        for key in ("xtick.labelsize", "ytick.labelsize", "legend.fontsize"):
            chosen[key] = small
    if line_width is not None:
        if not line_width > 0:
            raise InvalidParameter(f"line_width must be positive, not {line_width!r}")
        chosen["lines.linewidth"] = float(line_width)
    try:
        if colors is None:
            palette = list(COLORS)
        else:
            palette = [colors] if isinstance(colors, str) else list(colors)
    except TypeError:
        raise InvalidParameter(
            f"colors must be a color or a sequence of colors, not {colors!r}"
        ) from None
    if not palette:
        raise InvalidParameter("colors must hold at least one color")
    chosen["axes.prop_cycle"] = cycler(color=palette)
    try:
        chosen |= dict(settings or {})
    except (TypeError, ValueError):
        raise InvalidParameter(
            f"settings must map names of matplotlib's settings to values, not {settings!r}"
        ) from None
    try:  # settings of matplotlib check each value, as rc_context would
        plt.matplotlib.RcParams(chosen)
    except (KeyError, ValueError) as error:
        raise InvalidParameter(f"matplotlib: {error}") from None
    try:
        with plt.rc_context(chosen):
            try:
                yield
                # a notebook draws its figures after the cell, when the style
                # no longer holds: they are shown here, in the style
                if "inline" in plt.get_backend():
                    plt.show()
            finally:
                # a notebook loads its backend at the first figure, which turns
                # interactive mode on: leaving the context must not turn it off,
                # or later figures of the notebook do not show by themselves
                interactive = plt.isinteractive()
    finally:
        plt.ion() if interactive else plt.ioff()


def figure(
    width: str | float = "single",
    height: float | None = None,
    *,
    nrows: int = 1,
    ncols: int = 1,
    **options: Any,
) -> tuple[Any, Any]:
    """A figure of the width of a column of a journal.

    Parameters
    ----------
    width : {"single", "double"} or float64, optional
        One column (88 mm), two (180 mm), or a width in mm. Default single.
    height : float64, optional
        Height in mm. Default 3/4 of the width of one panel times the rows.
    nrows, ncols : int32, optional
        Rows and columns of panels. Default 1.
    **options
        Passed to ``matplotlib.pyplot.subplots``.

    Returns
    -------
    tuple
        The figure and its axes, as ``matplotlib.pyplot.subplots`` returns.
    """
    plt = _pyplot()
    if width == "single":
        inches = SINGLE
    elif width == "double":
        inches = DOUBLE
    elif isinstance(width, int | float) and width > 0:
        inches = float(width) * MM
    else:
        raise InvalidParameter(
            f"width must be single, double or a positive width in mm, not {width!r}"
        )
    tall = 0.75 * inches / ncols * nrows if height is None else float(height) * MM
    options.setdefault("constrained_layout", True)
    return plt.subplots(nrows, ncols, figsize=(inches, tall), **options)


def panel_label(ax: Any, text: str, *, x: float = -0.12, y: float = 1.02) -> None:
    """A bold lower-case label of a panel, at the top left of its axes."""
    # axes in 3D place text in the plane of the figure with text2D
    write = ax.text2D if getattr(ax, "name", None) == "3d" else ax.text
    write(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def save(
    fig: Any,
    path: str | PathLike,
    *,
    formats: Sequence[str] = ("pdf", "svg", "png"),
) -> list[Path]:
    """Saves a figure in several formats: vector PDF and SVG with text kept as
    text, and PNG.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    path : str or path-like
        The file, its suffix replaced by each format.
    formats : sequence of str, optional
        Default PDF, SVG and PNG.

    Returns
    -------
    list of pathlib.Path
        The files written.
    """
    plt = _pyplot()
    written = []
    for fmt in formats:
        target = Path(path).with_suffix("." + fmt)
        with plt.rc_context({"svg.fonttype": "none"}):
            fig.savefig(target, dpi=300 if fmt == "png" else None)
        written.append(target)
    return written


def _axes(ax: Any) -> Any:
    return figure()[1] if ax is None else ax


def parity(
    reference: ArrayLike,
    predicted: ArrayLike,
    *,
    ax: Any = None,
    label: str = "",
    unit: str = "",
    scale: float = 1.0,
    density: bool = False,
    color: str | None = None,
) -> Any:
    """A parity plot of predicted against reference values, with the root
    mean square error in the legend.

    Parameters
    ----------
    reference, predicted : array_like of float64
        The values, of the same size.
    ax : matplotlib.axes.Axes, optional
        The axes; by default a new figure.
    label : str, optional
        Name of the set in the legend.
    unit : str, optional
        Unit of the error in the legend.
    scale : float64, optional
        Factor of the error in the legend, such as 1000 for meV from eV.
    density : bool, optional
        A hexagonal density map instead of points, for many values.
    color : str, optional
        Color of the points.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    r = np.asarray(reference, dtype=float).ravel()
    p = np.asarray(predicted, dtype=float).ravel()
    if r.shape != p.shape:
        raise InvalidParameter("reference and predicted must have the same size")
    keep = np.isfinite(r) & np.isfinite(p)
    r, p = r[keep], p[keep]
    rmse = float(np.sqrt(np.mean((p - r) ** 2))) * scale if len(r) else float("nan")
    text = f"{label + ': ' if label else ''}RMSE {rmse:.3g} {unit}".strip()
    if density:
        ax.hexbin(r, p, gridsize=80, mincnt=1, bins="log", cmap="viridis")
        ax.plot([], [], " ", label=text)
    else:
        ax.scatter(r, p, s=3, alpha=0.6, lw=0, color=color, label=text, rasterized=True)
    if len(r):
        low, high = min(r.min(), p.min()), max(r.max(), p.max())
        # sets drawn on the same axes widen its range and its one diagonal
        previous = _PARITY.get(ax)
        if previous is not None:
            low, high = min(low, previous[0]), max(high, previous[1])
        pad = 0.03 * (high - low or 1.0)
        span = [low - pad, high + pad]
        if previous is None:
            (diagonal,) = ax.plot(span, span, "k--", lw=0.6)
        else:
            diagonal = previous[2]
            diagonal.set_data(span, span)
        _PARITY[ax] = (low, high, diagonal)
        ax.set_xlim(*span)
        ax.set_ylim(*span)
    ax.set_xlabel("reference")
    ax.set_ylabel("predicted")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", handlelength=0.8)
    return ax


def scatter(
    system: Any,
    x: str,
    y: str,
    *,
    ax: Any = None,
    atoms: ArrayLike | None = None,
    max_points: int = 20000,
    color: str | None = None,
) -> Any:
    """Two columns of the atoms against each other, a point for each atom.

    Parameters
    ----------
    system : System
        The atoms.
    x, y : str
        A column of numbers, a component such as ``"positions.z"`` or an
        expression, as ``system[x]`` takes it; the labels of the axes.
    ax : matplotlib.axes.Axes, optional
        The axes; by default a new figure.
    atoms : array_like, optional
        A boolean mask or indices of the atoms drawn. Default all of them.
    max_points : int32, optional
        At most this many atoms drawn, picked at random with a fixed seed
        from those with finite values. Default 20000.
    color : str, optional
        Color of the points.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    from mdapy.core._atoms import _mask

    if max_points < 1:
        raise InvalidParameter(f"max_points must be positive, not {max_points}")
    xs = np.asarray(system[x], dtype=float)
    ys = np.asarray(system[y], dtype=float)
    if xs.ndim != 1 or ys.ndim != 1:
        raise InvalidParameter("x and y must be columns of one component")
    keep = np.isfinite(xs) & np.isfinite(ys)
    if atoms is not None:
        keep &= _mask(atoms, len(system))
    rows = np.flatnonzero(keep)
    if len(rows) > max_points:
        rows = np.sort(np.random.default_rng(0).choice(rows, max_points, replace=False))
    ax = _axes(ax)
    ax.scatter(xs[rows], ys[rows], s=3, alpha=0.6, lw=0, color=color, rasterized=True)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    return ax


# a curve of this many points or fewer shows them, as dots on its line
_DOTS_UP_TO = 30


def _dots(x: Any) -> dict[str, str]:
    """The options of ``ax.plot`` for a curve at the values x: dots on a
    curve of few points."""
    return {"marker": "o"} if len(x) <= _DOTS_UP_TO else {}


def rdf(result: Any, *, ax: Any = None, partial: bool = False) -> Any:
    """The radial distribution function, and optionally its partial
    functions, of a ``mdapy.analysis.RadialDistributionResult``."""
    ax = _axes(ax)
    if partial:
        for (a, b), g in result.partial.items():
            ax.plot(result.r, g, label=f"{a}–{b}", **_dots(result.r))
        ax.legend()
    else:
        ax.plot(result.r, result.g, **_dots(result.r))
    ax.axhline(1.0, color="0.6", lw=0.5, zorder=0)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.set_xlim(0, result.edges[-1])
    return ax


def warren_cowley(
    result: Any,
    *,
    ax: Any = None,
    shell: int | None = None,
    vmin: float = -2.0,
    vmax: float = 1.0,
    cmap: str = "GnBu",
) -> Any:
    """The Warren-Cowley parameters as a matrix of colors with their values
    written in, the central element along x and its neighbor along y.

    Parameters
    ----------
    result : mdapy.analysis.WarrenCowleyResult
        The parameters.
    ax : matplotlib.axes.Axes, optional
        The axes; by default a new figure.
    shell : int32, optional
        The shell to draw, from 0, of parameters of several shells.
    vmin, vmax : float64, optional
        The values at the two ends of the colors. Default -2 and 1.
    cmap : str, optional
        The name of a colormap of matplotlib. Default "GnBu".

    Returns
    -------
    matplotlib.axes.Axes
        The axes.

    Raises
    ------
    InvalidParameter
        Without a shell that exists for parameters of several shells, or with
        one for parameters of one shell.
    """
    alpha = result.alpha
    if alpha.ndim == 2:
        if shell is not None:
            raise InvalidParameter("the parameters are of one shell")
    elif shell is None:
        raise InvalidParameter(
            f"the parameters are of {len(alpha)} shells: choose one with shell"
        )
    elif not 0 <= shell < len(alpha):
        raise InvalidParameter(f"shell {shell} is not among {len(alpha)} shells")
    else:
        alpha = alpha[shell]
    ax = _axes(ax)
    image = ax.imshow(alpha.T, vmin=vmin, vmax=vmax, cmap=cmap, origin="lower")
    positions = np.arange(len(result.elements))
    ax.set_xticks(positions, result.elements)
    ax.set_yticks(positions, result.elements)
    for a, b in np.ndindex(alpha.shape):
        value = alpha[a, b]
        dark = value > vmin + 0.75 * (vmax - vmin)
        ax.text(
            a,
            b,
            # no atoms to tell, and no -0.00
            "–" if np.isnan(value) else f"{round(value, 2) + 0.0:.2f}",
            ha="center",
            va="center",
            color="w" if dark else "k",
        )
    ax.set_xlabel("Central element")
    ax.set_ylabel("Neighboring element")
    bar = ax.figure.colorbar(image, ax=ax, ticks=[vmin, 0.0, vmax])
    bar.set_label("Warren–Cowley α")
    return ax


def structure_factor(result: Any, *, ax: Any = None) -> Any:
    """The structure factor of a ``mdapy.analysis.StructureFactorResult``."""
    ax = _axes(ax)
    ax.plot(result.q, result.s, **_dots(result.q))
    ax.set_xlabel("q (1/Å)")
    ax.set_ylabel("S(q)")
    return ax


def fine_structure(result: Any, *, ax: Any = None, weight: int = 2) -> Any:
    """The fine structure of a ``mdapy.analysis.xray.EXAFSResult`` times a power of k,
    or the modulus of its transform, a ``mdapy.analysis.xray.EXAFSTransform``.

    Parameters
    ----------
    result : EXAFSResult or EXAFSTransform
        What to draw.
    ax : matplotlib.axes.Axes, optional
        Where to draw. Default a new figure.
    weight : int32, optional
        The power of k for an EXAFSResult; a transform has its own. Default 2.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    if hasattr(result, "chi_r"):
        ax.plot(result.r, np.abs(result.chi_r))
        ax.set_xlabel("R (Å)")
        ax.set_ylabel(rf"|$\chi$(R)| (Å$^{{-{result.weight + 1}}}$)")
        ax.set_xlim(0, 6)
        ax.set_ylim(0, None)
        return ax
    ax.plot(result.k, result.k**weight * result.chi)
    power = {0: "", 1: "k "}.get(weight, rf"k$^{weight}$ ")
    unit = {0: "", 1: " (1/Å)"}.get(weight, rf" (Å$^{{-{weight}}}$)")
    ax.set_xlabel("k (1/Å)")
    ax.set_ylabel(rf"{power}$\chi$(k){unit}")
    ax.set_xlim(0, result.k[-1])
    return ax


def bond_angles(result: Any, *, ax: Any = None) -> Any:
    """The bond angle distribution of a
    ``mdapy.analysis.BondAngleResult``."""
    ax = _axes(ax)
    ax.plot(result.angle, result.density, **_dots(result.angle))
    ax.set_xlabel("bond angle (°)")
    ax.set_ylabel("density (1/°)")
    ax.set_xlim(0, 180)
    return ax


def msd(
    result: Any,
    *,
    timestep: float = 1.0,
    ax: Any = None,
    fit: tuple[int, int] | None = None,
) -> Any:
    """The mean squared displacement of a
    ``mdapy.analysis.DisplacementResult`` against time, with a fit of
    the diffusion coefficient.

    Parameters
    ----------
    result : DisplacementResult
        The mean squared displacement.
    timestep : float64, optional
        Time between frames in ps. Default 1.
    ax : matplotlib.axes.Axes, optional
        The axes.
    fit : tuple of int32, optional
        (first, last) lags of a straight line fitted to the MSD, whose slope
        over 6 is the diffusion coefficient, shown in the legend.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    t = result.lag * timestep
    ax.plot(t, result.msd, label="MSD", **_dots(t))
    if fit is not None:
        first, last = fit
        slope, intercept = np.polyfit(t[first:last], result.msd[first:last], 1)
        ax.plot(
            t[first:last],
            slope * t[first:last] + intercept,
            "k--",
            lw=0.6,
            label=f"D = {slope / 6:.3g} Å²/ps",
        )
        ax.legend()
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("MSD (Å²)")
    return ax


def velocity_autocorrelation(
    result: Any, *, ax: Any = None, partial: bool = False
) -> Any:
    """The velocity autocorrelation of a
    ``mdapy.analysis.VelocityAutocorrelationResult`` against time, over its
    value at zero.

    Parameters
    ----------
    result : VelocityAutocorrelationResult
        The correlation.
    ax : matplotlib.axes.Axes, optional
        The axes.
    partial : bool, optional
        Also those of the atoms of each element. Default False.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    curves = {"all": result.correlation}
    if partial:
        curves |= result.partial_correlation
    for name, values in curves.items():
        ax.plot(result.times, values / values[0], label=name)
    if len(curves) > 1:
        ax.legend()
    ax.axhline(0.0, color="0.75", lw=0.5, zorder=0)
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("velocity autocorrelation")
    return ax


def vibrational_dos(result: Any, *, ax: Any = None, partial: bool = False) -> Any:
    """The vibrational density of states of a
    ``mdapy.analysis.VelocityAutocorrelationResult`` against the frequency,
    with a band of its standard error where it has one.

    Parameters
    ----------
    result : VelocityAutocorrelationResult
        The density of states.
    ax : matplotlib.axes.Axes, optional
        The axes.
    partial : bool, optional
        Also those of the atoms of each element. Default False.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    (line,) = ax.plot(result.frequencies, result.dos, label="all")
    if result.dos_error is not None:
        ax.fill_between(
            result.frequencies,
            result.dos - result.dos_error,
            result.dos + result.dos_error,
            color=line.get_color(),
            alpha=0.3,
            lw=0,
        )
    if partial:
        for name, values in result.partial_dos.items():
            ax.plot(result.frequencies, values, label=name)
        ax.legend()
    ax.set_xlabel("frequency (THz)")
    ax.set_ylabel("density of states (1/THz)")
    ax.set_xlim(0, None)
    return ax


#: What ``dynamic_structure_factor`` draws, and the label of its colors.
_SPECTRA = {
    "s": "S(q, ν) (1/THz)",
    "incoherent": "incoherent S(q, ν) (1/THz)",
    "longitudinal": "longitudinal current (Å²/ps² THz)",
    "transverse": "transverse current (Å²/ps² THz)",
}
#: The same of a ``SpinStructureFactorResult``.
_SPIN_SPECTRA = {
    "total": "S(q, ν) of the moments ($\\mu_B^2$/THz)",
    "longitudinal": "longitudinal S(q, ν) ($\\mu_B^2$/THz)",
    "transverse": "transverse S(q, ν) ($\\mu_B^2$/THz)",
}


def _edges(at: np.ndarray) -> np.ndarray:
    """The edges of the cells of a map around the points at, ascending: the
    middles between them, and the first and the last point."""
    return np.concatenate([at[:1], 0.5 * (at[1:] + at[:-1]), at[-1:]])


def dynamic_structure_factor(
    result: Any,
    quantity: str = "s",
    *,
    ax: Any = None,
    unit: str = "THz",
    log: bool = False,
    vmax: float | None = None,
    cmap: str = "viridis",
) -> Any:
    """A spectrum of a ``mdapy.analysis.DynamicStructureFactorResult`` or a
    ``mdapy.analysis.SpinStructureFactorResult`` as a map of colors, the
    frequencies upward and the wave vectors along x: along
    their path with the special points marked, by their length for shells, or
    in their order for points given one by one.

    Parameters
    ----------
    result : DynamicStructureFactorResult or SpinStructureFactorResult
        The spectra.
    quantity : {"s", "incoherent", "longitudinal", "transverse"}, optional
        Which one; of moments "total", "longitudinal" or "transverse".
        Default "s".
    ax : matplotlib.axes.Axes, optional
        The axes.
    unit : {"THz", "meV"}, optional
        The unit of the frequencies. Default "THz".
    log : bool, optional
        Colors by the logarithm, over four decades. Default False.
    vmax : float64, optional
        The value of the last color. Default the largest value.
    cmap : str, optional
        The colormap. Default "viridis".

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    spectra = _SPIN_SPECTRA if hasattr(result, "tensor") else _SPECTRA
    if quantity not in spectra:
        raise InvalidParameter(
            f"quantity must be one of {tuple(spectra)}, not {quantity!r}"
        )
    if unit not in ("THz", "meV"):
        raise InvalidParameter(f'unit must be "THz" or "meV", not {unit!r}')
    values = getattr(result, quantity)
    if values is None:
        raise InvalidParameter(f"the result was computed without the {quantity} part")
    waves = result.waves
    if waves.distances is not None:
        x = waves.distances
    elif waves.q is None:
        x = waves.length
    else:
        x = np.arange(len(waves), dtype=float)
    y = result.frequencies if unit == "THz" else result.energies
    ax = _spectral_map(
        ax, x, y, values, spectra[quantity], waves.labels, log, vmax, cmap
    )
    if waves.labels is None:
        ax.set_xlabel("q (1/Å)" if waves.q is None else "wave vector")
    ax.set_ylabel(f"frequency ({unit})" if unit == "THz" else "energy (meV)")
    return ax


def _spectral_map(
    ax: Any,
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    name: str,
    labels: Any,
    log: bool,
    vmax: float | None,
    cmap: str,
) -> Any:
    """A map of values (X, Y) with its color bar, and the special points of a path."""
    from matplotlib.colors import LogNorm, Normalize

    ends = _edges(x) if len(x) > 1 else np.array([x[0] - 0.5, x[0] + 0.5])
    if vmax is None:
        vmax = float(np.nanmax(values))
    norm = LogNorm(vmax * 1e-4, vmax, clip=True) if log else Normalize(0.0, vmax)
    ax = _axes(ax)
    image = ax.pcolormesh(
        ends, _edges(y), values.T, cmap=cmap, norm=norm, rasterized=True
    )
    ax.figure.colorbar(image, ax=ax).set_label(name)
    if labels is not None:
        for at, _ in labels:
            ax.axvline(at, color="0.75", lw=0.5)
        ax.set_xticks([at for at, _ in labels], [name for _, name in labels])
        ax.set_xlim(labels[0][0], labels[-1][0])
    return ax


def magnon_spectrum(
    result: Any,
    *,
    ax: Any = None,
    log: bool = False,
    vmax: float | None = None,
    cmap: str = "viridis",
) -> Any:
    """The intensity of neutrons scattered by magnons, a
    ``mdapy.properties.magnetism.MagnonSpectrum``, as a map of colors, the energies
    upward and the wave vectors along x: along their path with the special points
    marked, by their length for a powder, or in their order for others.

    Parameters
    ----------
    result : MagnonSpectrum
        The spectra, of ``MagnonScattering.spectrum`` or ``SpinWaves.powder``.
    ax : matplotlib.axes.Axes, optional
        The axes.
    log : bool, optional
        Colors by the logarithm, over four decades. Default False.
    vmax : float64, optional
        The value of the last color. Default the largest value.
    cmap : str, optional
        The colormap. Default "viridis".

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ordered = len(result.lengths) < 2 or (np.diff(result.lengths) > 0).all()
    if result.distances is not None:
        x = result.distances
    else:
        x = result.lengths if ordered else np.arange(len(result.lengths), dtype=float)
    name = "intensity (μ$_B$²/meV)"
    ax = _spectral_map(
        ax, x, result.energies, result.intensity, name, result.labels, log, vmax, cmap
    )
    if result.labels is None:
        ax.set_xlabel("q (1/Å)" if ordered else "wave vector")
    ax.set_ylabel("energy transfer (meV)")
    return ax


def van_hove(
    result: Any, *, ax: Any = None, element: str | None = None, gaussian: bool = False
) -> Any:
    """The density of the displacements of a
    ``mdapy.analysis.SelfVanHoveResult``, a curve for each time.

    Parameters
    ----------
    result : SelfVanHoveResult
        The densities.
    ax : matplotlib.axes.Axes, optional
        The axes.
    element : str, optional
        Those of the atoms of an element. Default all the atoms.
    gaussian : bool, optional
        Also, dashed, those of a Gaussian motion of the same mean squared
        displacement. Default False.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    density, msd = result.density, result.msd
    if element is not None:
        if element not in result.partial_density:
            raise InvalidParameter(
                f"element must be one of {tuple(result.partial_density)}, "
                f"not {element!r}"
            )
        density, msd = result.partial_density[element], result.partial_msd[element]
    ax = _axes(ax)
    r = result.r
    for time, values, square in zip(result.times, density, msd):
        (line,) = ax.plot(r, values, label=f"{time:.4g} ps")
        if gaussian and square > 0:
            shape = np.exp(-1.5 * r**2 / square) * (1.5 / (np.pi * square)) ** 1.5
            ax.plot(r, 4 * np.pi * r**2 * shape, "--", color=line.get_color(), lw=0.6)
    ax.legend()
    ax.set_xlabel("displacement (Å)")
    ax.set_ylabel("4πr² G$_s$(r, t) (1/Å)")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    return ax


def stm(
    image: Any,
    *,
    ax: Any = None,
    repeat: tuple[int, int] = (3, 3),
    colormap: str = "gray",
) -> Any:
    """An image of the scanning tunneling microscope, a
    ``mdapy.properties.electronic.TunnelingImage``, as seen from the end of the
    box vector across the vacuum, a to the right: bright where the density is
    high or the tip is far out.

    Parameters
    ----------
    image : TunnelingImage
        The image of one cell of the surface.
    ax : matplotlib.axes.Axes, optional
        The axes.
    repeat : tuple of int32, optional
        How many cells to draw along a and b. Default (3, 3).
    colormap : str, optional
        A colormap of Matplotlib. Default ``"gray"``.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, in Å.
    """
    ax = _axes(ax)
    a, b = np.asarray(image.vectors, dtype=float)
    right = a / np.linalg.norm(a)
    up = np.linalg.norm(b - (b @ right) * right)
    n1, n2 = image.values.shape
    i = np.arange(repeat[0] * n1 + 1)
    j = np.arange(repeat[1] * n2 + 1)
    values = image.values[np.ix_(i % n1, j % n2)]
    u, v = np.meshgrid(i / n1, j / n2, indexing="ij")
    ax.pcolormesh(
        u * np.linalg.norm(a) + v * (b @ right), v * up, np.ma.masked_invalid(values),
        shading="gouraud", cmap=colormap, rasterized=True,
    )  # fmt: skip
    ax.set_aspect("equal")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    return ax


def stacking_fault(result: Any, *, ax: Any = None, **options: Any) -> Any:
    """The generalized stacking fault energy of a
    ``mdapy.properties.defects.StackingFaultResult``, in mJ/m²: a point for each
    slip computed, joined by a line. ``options`` go to ``ax.plot``, such as
    ``label``."""
    ax = _axes(ax)
    ax.plot(result.fraction, 1000 * result.energy, **({"marker": "o"} | options))
    ax.set_xlabel("slip / slip vector")
    ax.set_ylabel("γ (mJ/m²)")
    ax.set_xlim(0, 1)
    return ax


def differential_displacement(
    result: Any,
    *,
    component: str = "screw",
    scale: float = 1 / 3,
    ax: Any = None,
    color: str | None = None,
) -> Any:
    """The differential displacements of a
    ``mdapy.analysis.DifferentialDisplacementResult``, seen along the line:
    the columns of atoms as circles, lighter the higher along the line, and
    between neighbors an arrow, toward the one that moved farther along the line
    (or, with ``component="edge"``, along the edge part of the Burgers vector),
    which joins the two where the displacement is ``scale`` of the Burgers
    vector and is shorter in proportion."""
    if component not in ("screw", "edge"):
        raise InvalidParameter(f"component must be screw or edge, not {component!r}")
    if not scale > 0:
        raise InvalidParameter(f"scale must be positive, not {scale!r}")
    ax = _axes(ax)
    first, second = (result.line + 1) % 3, (result.line + 2) % 3
    start = result.start[:, [first, second]]
    step = result.end[:, [first, second]] - start
    values = result.screw if component == "screw" else result.edge
    part = values / (scale * float(np.linalg.norm(result.burgers)))
    # the columns, each once, by the height of an atom of it
    atoms = np.concatenate([result.start, result.end])
    period = result.spacing
    places, rows = np.unique(
        np.round(atoms[:, [first, second]], 1), axis=0, return_index=True
    )
    columns = atoms[rows]
    ax.scatter(
        columns[:, first],
        columns[:, second],
        c=(columns[:, result.line] + 0.01) % period,
        cmap="gray",
        vmin=-0.5 * period,
        vmax=period,
        s=8,
        edgecolors="0.2",
        linewidths=0.4,
        zorder=3,
    )
    shown = np.abs(part) > 0.02
    arrow = step[shown] * part[shown, None]
    tail = start[shown] + step[shown] / 2 - arrow / 2
    ax.quiver(
        tail[:, 0],
        tail[:, 1],
        arrow[:, 0],
        arrow[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1,
        units="inches",
        width=0.8 / 72,
        headwidth=4,
        headlength=5,
        headaxislength=4.5,
        color=COLORS[0] if color is None else color,
        zorder=2,
    )
    ax.set_aspect("equal")
    ax.set_xlabel(f"{'xyz'[first]} (Å)")
    ax.set_ylabel(f"{'xyz'[second]} (Å)")
    return ax


def disregistry(result: Any, *, ax: Any = None, **options: Any) -> Any:
    """The part along the Burgers vector of the disregistry of a
    ``mdapy.analysis.DisregistryResult``, over the Burgers vector, against
    the position across the line. ``options`` go to ``ax.plot``, such as
    ``label``."""
    ax = _axes(ax)
    b = result.burgers
    part = result.disregistry @ b / (b @ b)
    ax.plot(result.x, part, **({"marker": "o"} | options))
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("disregistry / b")
    return ax


def site_potentials(result: Any, *, ax: Any = None) -> Any:
    """The potential around a charged defect of a
    ``mdapy.properties.defects.FiniteSizeResult`` against the distance: at
    each atom the difference from the perfect crystal, the model of point
    charges and what is left between them, whose mean over the atoms beyond
    the dashed line, the full line, aligns the two cells."""
    ax = _axes(ax)
    rest = result.difference - result.model
    for values, label in (
        (result.difference, "defect less crystal"),
        (result.model, "point charges"),
        (rest, "difference"),
    ):
        # at the defect itself the model is infinite
        shown = np.isfinite(values)
        ax.plot(result.distance[shown], values[shown], "o", ms=2.5, label=label)
    ax.axvline(result.radius, color="0.6", lw=0.5, ls="--", zorder=0)
    end = float(result.distance.max())
    ax.plot([result.radius, end], [result.shift] * 2, color="0.2", lw=0.8, zorder=3)
    ax.set_xlabel("distance from the defect (Å)")
    ax.set_ylabel("potential energy of an electron (eV)")
    ax.legend()
    return ax


def formation_energies(result: Any, *, ax: Any = None, **options: Any) -> Any:
    """The formation energy of a defect against the Fermi level of a
    ``mdapy.properties.defects.TransitionLevelsResult``: each charge a thin
    line, the stable one at each Fermi level a thick line with a point at each
    transition. ``options`` go to ``ax.plot`` of the thick line, such as
    ``label`` or ``color``."""
    ax = _axes(ax)
    ends = np.array([0.0, result.gap])
    corners = np.concatenate([[0.0], result.transitions, [result.gap]])
    (line,) = ax.plot(corners, result.energy(corners), **({"lw": 1.5} | options))
    color = line.get_color()
    ax.plot(result.transitions, result.energy(result.transitions), "o", color=color)
    for charge, energy in zip(result.charges, result.energies):
        ax.plot(ends, energy + charge * ends, color=color, lw=0.5, alpha=0.5, zorder=1)
    for i, charge in enumerate(result.stable):
        middle = 0.5 * (corners[i] + corners[i + 1])
        ax.annotate(
            f"{charge:+g}" if charge else "0",
            (middle, float(result.energy(middle))),
            xytext=(0, 4), textcoords="offset points", ha="center", color=color,
        )  # fmt: skip
    ax.set_xlim(0, result.gap)
    ax.set_xlabel("Fermi level above the valence band (eV)")
    ax.set_ylabel("formation energy (eV)")
    return ax


def huang_rhys_factors(
    result: Any, *, ax: Any = None, smearing: float = 0.006, **options: Any
) -> Any:
    """The Huang-Rhys factors of a
    ``mdapy.properties.defects.HuangRhysResult`` against the phonon energy: the
    spectral function, each mode a Gaussian of ``smearing`` eV, as a line on the
    left axis, and the factor of each mode as a bar on the right one.
    ``options`` go to ``ax.plot`` of the line, such as ``label``."""
    ax = _axes(ax)
    end = float(result.energies.max()) + 4 * smearing
    x = np.linspace(0, end, 1000)
    curve = result.spectral_function(x, smearing=smearing)
    ax.plot(1000 * x, curve / 1000, **options)
    bars = ax.twinx()
    shown = result.partial > 1e-3 * result.partial.max()
    bars.vlines(
        1000 * result.energies[shown], 0, result.partial[shown], color="0.5", lw=0.8
    )
    bars.spines["right"].set_visible(True)
    bars.set_ylim(0, None)
    bars.set_ylabel("Huang–Rhys factor of a mode")
    ax.set_xlim(0, 1000 * end)
    ax.set_ylim(0, None)
    ax.set_xlabel("phonon energy (meV)")
    ax.set_ylabel("S(E) (1/meV)")
    # the line over the bars
    ax.set_zorder(bars.get_zorder() + 1)
    ax.patch.set_visible(False)
    return ax


def lineshape(result: Any, *, ax: Any = None, **options: Any) -> Any:
    """The luminescence or absorption band of a
    ``mdapy.properties.defects.LineshapeResult`` against the photon energy, over
    the part that holds 99.8 % of it. ``options`` go to ``ax.plot``, such as
    ``label``; several bands on the same axes share the range of all."""
    ax = _axes(ax)
    first = not ax.lines
    ax.plot(result.energies, result.intensity, **options)
    part = np.cumsum(result.intensity) * (result.energies[1] - result.energies[0])
    low, high = result.energies[np.searchsorted(part, [0.001, 0.999])]
    if not first:
        low, high = min(low, ax.get_xlim()[0]), max(high, ax.get_xlim()[1])
    ax.set_xlim(low, high)
    ax.set_ylim(0, None)
    ax.set_xlabel("photon energy (eV)")
    ax.set_ylabel(
        "luminescence (1/eV)" if result.kind == "luminescence" else "absorption (1/eV)"
    )
    return ax


def configuration_coordinate(result: Any, *, ax: Any = None) -> Any:
    """The energies of two electronic states of a
    ``mdapy.properties.defects.ConfigurationCoordinateResult`` along the path
    between their structures, relative to the minimum of the ground state: the
    points given and the curves fitted."""
    ax = _axes(ax)
    value = np.polynomial.polynomial.polyval
    zero = value(result.ground_minimum, result.ground_curve)
    x = np.linspace(result.coordinates.min(), result.coordinates.max(), 200)
    for color, label, energies, curve in (
        ("C0", "ground state", result.ground_energies, result.ground_curve),
        ("C3", "excited state", result.excited_energies, result.excited_curve),
    ):
        ax.plot(x, value(x, curve) - zero, color=color, label=label)
        ax.plot(result.coordinates, energies - zero, "o", color=color)
    ax.set_xlabel("Q (amu$^{1/2}$ Å)")
    ax.set_ylabel("energy (eV)")
    ax.legend()
    return ax


def band_structure(
    result: Any,
    *,
    ax: Any = None,
    color: str | None = None,
    color_by: str | None = None,
    cmap: Any = None,
) -> Any:
    """The phonon frequencies of a
    ``mdapy.properties.phonons.BandStructure``, or the energies of a
    ``mdapy.properties.magnetism.MagnonBandStructure``, along its path, with the
    special points marked and labeled.

    Parameters
    ----------
    result : BandStructure or MagnonBandStructure
        The band structure; with ``connected=True`` each branch is one line
        through its crossings.
    ax : matplotlib.axes.Axes, optional
        The axes.
    color : str, optional
        One color for every branch; by default each branch its own.
    color_by : str, optional
        Color the branches by what moves in them, with a color bar from 0 to 1:
        "longitudinal", "participation_ratio" or an element. The band structure
        must have been computed with ``parts=True``.
    cmap : str or matplotlib.colors.Colormap, optional
        The colormap of ``color_by``. Default from blue for 0 to orange-red
        for 1.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.

    Raises
    ------
    InvalidParameter
        For ``color_by`` with a band structure without parts, an element that the
        cell does not have, or a ``color`` as well.
    """
    if color_by is not None:
        values, label = _band_values(result, color_by, color)
    ax = _axes(ax)
    # a line for each straight piece, so that breaks of the path stay open
    magnons = not hasattr(result, "frequencies")
    distances = result.distances
    frequencies = result.energies if magnons else result.frequencies
    breaks = np.flatnonzero(np.diff(distances) == 0) + 1
    if color_by is not None:
        _colored_bands(ax, distances, frequencies, values, breaks, cmap, label)
    for k, branch in enumerate(frequencies.T if color_by is None else ()):
        options = {"color": color if color is not None else f"C{k % 10}", "lw": 1.0}
        for piece_d, piece_f in zip(
            np.split(distances, breaks), np.split(branch, breaks)
        ):
            ax.plot(piece_d, piece_f, **options)
    for x, _ in result.labels:
        ax.axvline(x, color="0.75", lw=0.5, zorder=0)
    ax.axhline(0.0, color="0.75", lw=0.5, zorder=0)
    ax.set_xticks([x for x, _ in result.labels], [name for _, name in result.labels])
    ax.set_xlim(distances[0], distances[-1])
    ax.set_ylabel("energy (meV)" if magnons else "frequency (THz)")
    return ax


def _band_values(result: Any, color_by: str, color: Any) -> tuple[np.ndarray, str]:
    """(P, 3n) values from 0 to 1 of the modes of a band structure and their
    name."""
    if color is not None:
        raise InvalidParameter("give color or color_by, not both")
    if getattr(result, "parts", None) is None:
        raise InvalidParameter(
            "color_by needs a band structure computed with parts=True"
        )
    if color_by == "longitudinal":
        return result.parts.longitudinal, "longitudinal part"
    if color_by == "participation_ratio":
        return result.parts.participation_ratio, "participation ratio"
    return result.parts.element(color_by), f"part of {color_by}"


def _colored_bands(
    ax: Any,
    distances: np.ndarray,
    frequencies: np.ndarray,
    values: np.ndarray,
    breaks: np.ndarray,
    cmap: Any,
    label: str,
) -> None:
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap

    if cmap is None:
        # through a gray darker than the paper, so that every value is seen
        cmap = LinearSegmentedColormap.from_list(
            "parts", [COLORS[0], "#a7a3a0", COLORS[3]]
        )
    points = np.stack(np.broadcast_arrays(distances[:, None], frequencies), axis=2)
    lines = np.stack([points[:-1], points[1:]], axis=2)  # (P - 1, 3n, 2, 2)
    # the mean of the two ends of each piece, that of one where the other, at Γ,
    # has no value
    ends = np.stack([values[:-1], values[1:]])
    known = np.isfinite(ends)
    shades = np.where(known, ends, 0.0).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
    inside = np.delete(np.arange(len(lines)), breaks - 1)
    bands = LineCollection(
        lines[inside].reshape(-1, 2, 2),
        array=shades[inside].reshape(-1),
        cmap=cmap,
        clim=(0.0, 1.0),
        lw=1.2,
        capstyle="round",
    )
    ax.add_collection(bands)
    ax.autoscale_view()
    ax.figure.colorbar(bands, ax=ax).set_label(label)


def phonon_dos(result: Any, *, ax: Any = None, projected: bool = False) -> Any:
    """The density of states of a ``mdapy.properties.phonons.PhononDOS``, or of a
    ``mdapy.properties.magnetism.MagnonDOS``, frequencies or energies upward, to put
    beside a band structure.

    Parameters
    ----------
    result : PhononDOS or MagnonDOS
        The density of states.
    ax : matplotlib.axes.Axes, optional
        The axes.
    projected : bool, optional
        Also the density of each atom of the cell, when computed.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    if not hasattr(result, "frequencies"):
        ax.plot(result.dos, result.energies, color="k", lw=1.0)
        ax.set_xlabel("DOS (1/meV)")
        ax.set_xlim(0, None)
        return ax
    ax.plot(result.dos, result.frequencies, color="k", lw=1.0, label="total")
    if projected and result.projected is not None:
        for k, part in enumerate(result.projected.T):
            ax.plot(part, result.frequencies, lw=0.8, label=f"atom {k}")
        ax.legend()
    ax.set_xlabel("DOS (1/THz)")
    ax.set_xlim(0, None)
    return ax


def electronic_bands(result: Any, *, ax: Any = None, color: str | None = None) -> Any:
    """The energies of the electrons of a
    ``mdapy.properties.electronic.ElectronicBandStructure`` along its path,
    relative to the Fermi level, with the special points marked and labeled;
    with spin, up in solid lines and down in dashed ones.

    Parameters
    ----------
    result : ElectronicBandStructure
        The band structure.
    ax : matplotlib.axes.Axes, optional
        The axes.
    color : str, optional
        One color for every band; by default blue, and orange-red for the
        spin down.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    spins = len(result.energies)
    for s, energies in enumerate(result.energies):
        _along_path(
            ax, result.distances, energies, ("up", "down")[s] if spins == 2 else None,
            color=color or COLORS[3 if s else 0], lw=0.8, ls="--" if s else "-",
        )  # fmt: skip
    _special_points(ax, result)
    ax.set_ylabel("$E - E_F$ (eV)")
    if spins == 2:
        # above the axes, clear of the bands
        ax.legend(
            loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, borderaxespad=0.2
        )
    return ax


def _along_path(
    ax: Any, distances: np.ndarray, energies: np.ndarray, label: str | None, **options
) -> None:
    """The bands of energies (P, B), a line for each straight piece of the path,
    so that its breaks stay open; the label is of the first."""
    breaks = np.flatnonzero(np.diff(distances) == 0) + 1
    for band in energies.T:
        for piece_d, piece_e in zip(
            np.split(distances, breaks), np.split(band, breaks)
        ):
            ax.plot(piece_d, piece_e, label=label, **options)
            label = None


def _special_points(ax: Any, result: Any) -> None:
    """The special points of the path of a result and the zero of the energies."""
    for x, _ in result.labels:
        ax.axvline(x, color="0.75", lw=0.5, zorder=0)
    ax.axhline(0.0, color="0.5", lw=0.5, ls=":", zorder=0)
    ax.set_xticks([x for x, _ in result.labels], [name for _, name in result.labels])
    ax.set_xlim(result.distances[0], result.distances[-1])


def quasiparticle_bands(
    result: Any, *, ax: Any = None, color: str | None = None
) -> Any:
    """The quasiparticle energies of a
    ``mdapy.properties.electronic.QuasiparticleBandStructure`` along its path,
    over the bands of the functional in gray, each relative to its own highest
    occupied energy on the path; with spin, up in solid lines and down in
    dashed ones.

    Parameters
    ----------
    result : QuasiparticleBandStructure
        The energies along a path, some of occupied bands.
    ax : matplotlib.axes.Axes, optional
        The axes.
    color : str, optional
        One color for every quasiparticle band; by default blue, and orange-red
        for the spin down.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.

    Raises
    ------
    InvalidParameter
        If no band of ``result`` is occupied.
    """
    top = result.highest_occupied()
    if not np.isfinite(top):
        raise InvalidParameter("quasiparticle_bands needs an occupied band in result")
    ax = _axes(ax)
    spins = len(result.energies)
    for s in range(spins):
        ls, spin = "--" if s else "-", (" up", " down")[s] if spins == 2 else ""
        _along_path(
            ax, result.distances, result.kohn_sham[s] - result.highest_occupied(kohn_sham=True),
            None if s else "functional", color="0.65", lw=0.8, ls=ls, zorder=1,
        )  # fmt: skip
        _along_path(
            ax, result.distances, result.energies[s] - top, "GW" + spin,
            color=color or COLORS[3 if s else 0], lw=0.8, ls=ls,
        )  # fmt: skip
    _special_points(ax, result)
    ax.set_ylabel("$E - E_\\mathrm{VBM}$ (eV)")
    # above the axes, clear of the bands
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=3, borderaxespad=0.2)
    return ax


def unfolded_bands(
    result: Any, *, ax: Any = None, color: str | None = None, size: float = 4.0
) -> Any:
    """The bands of a supercell unfolded onto the path of a primitive cell,
    a ``mdapy.properties.electronic.UnfoldedBandStructure``: each state a dot
    of area proportional to its spectral weight, those below 1 % left out;
    with spin, up blue and down orange-red.

    Parameters
    ----------
    result : UnfoldedBandStructure
        The unfolded bands.
    ax : matplotlib.axes.Axes, optional
        The axes.
    color : str, optional
        One color for every state.
    size : float64, optional
        The area in points^2 of a dot of weight 1. Default 4.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    spins = len(result.energies)
    for s in range(spins):
        x = np.broadcast_to(result.distances[:, None], result.energies[s].shape)
        shown = result.weights[s] > 0.01
        ax.scatter(x[shown], result.energies[s][shown], s=size * result.weights[s][shown],
                   color=color or COLORS[3 if s else 0], linewidths=0,
                   label=("up", "down")[s] if spins == 2 else None)  # fmt: skip
    for x, _ in result.labels:
        ax.axvline(x, color="0.75", lw=0.5, zorder=0)
    ax.axhline(0.0, color="0.5", lw=0.5, ls=":", zorder=0)
    ax.set_xticks([x for x, _ in result.labels], [name for _, name in result.labels])
    ax.set_xlim(result.distances[0], result.distances[-1])
    ax.set_ylabel("$E - E_F$ (eV)")
    if spins == 2:
        ax.legend(
            loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, borderaxespad=0.2
        )
    return ax


def unfolded_phonons(
    result: Any,
    *,
    ax: Any = None,
    frequencies: Any = None,
    sigma: float = 0.1,
    element: str | None = None,
    vmax: float | None = None,
    cmap: str = "viridis",
) -> Any:
    """The spectral function of the phonons of a supercell along the path of a
    primitive cell, a ``mdapy.properties.phonons.UnfoldedPhonons``, as a map of
    colors, the frequencies upward, with the special points marked and labeled.

    Parameters
    ----------
    result : UnfoldedPhonons
        The unfolded phonons.
    ax : matplotlib.axes.Axes, optional
        The axes.
    frequencies : array_like of float64, optional
        The frequencies in THz of the map. Default 501 from 0, or a little
        below the lowest imaginary frequency, to a little above the highest.
    sigma : float64, optional
        Width in THz of a Gaussian for each mode. Default 0.1.
    element : str, optional
        The part of the atoms of this element alone; where it is negative it
        has the color of 0.
    vmax : float64, optional
        The value of the last color. Default the largest value.
    cmap : str, optional
        The colormap. Default "viridis".

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    if frequencies is None:
        low, high = float(result.frequencies.min()), float(result.frequencies.max())
        y = np.linspace(1.05 * low if low < -0.01 else 0.0, 1.03 * high, 501)
    else:
        y = np.asarray(frequencies, dtype=float)
    values = result.spectral(y, sigma, element=element)
    ax = _axes(ax)
    image = ax.pcolormesh(_edges(result.distances), _edges(y), values.T, cmap=cmap,
                          vmin=0.0, vmax=vmax, rasterized=True)  # fmt: skip
    ax.figure.colorbar(image, ax=ax).set_label("spectral function (1/THz)")
    for x, _ in result.labels:
        ax.axvline(x, color="0.75", lw=0.5)
    ax.set_xticks([x for x, _ in result.labels], [name for _, name in result.labels])
    ax.set_xlim(result.distances[0], result.distances[-1])
    ax.set_ylabel("frequency (THz)")
    return ax


def _temperature_index(result: Any, temperature: float | None) -> int:
    """The index of a temperature among those of a result, the first for None."""
    if temperature is None:
        return 0
    at = np.flatnonzero(np.isclose(result.temperatures, temperature))
    if len(at) == 0:
        raise InvalidParameter(
            f"temperature must be one of {result.temperatures.tolist()}, "
            f"not {temperature!r}"
        )
    return int(at[0])


def phonon_spectral_function(
    result: Any,
    *,
    ax: Any = None,
    temperature: float | None = None,
    frequencies: Any = None,
    broadening: float = 0.03,
    vmax: float | None = None,
    cmap: str = "viridis",
) -> Any:
    """The spectral function of the phonons of a crystal along a path, a
    ``mdapy.properties.phonons.PhononLineShapes``, summed over the modes, as a
    map of colors, the frequencies upward, with the special points marked and
    labeled.

    Parameters
    ----------
    result : PhononLineShapes
        The line shapes, computed with ``path``.
    ax : matplotlib.axes.Axes, optional
        The axes.
    temperature : float64, optional
        The temperature in K, one of those of the result. Default the first.
    frequencies : array_like of float64, optional
        The frequencies in THz of the map. Default 501 from 0 to a little
        above the highest harmonic frequency.
    broadening : float64, optional
        Half width in THz of the Lorentzian that broadens the lines, so that
        none falls between two frequencies of the map. Default 0.03.
    vmax : float64, optional
        The value of the last color. Default the largest value.
    cmap : str, optional
        The colormap. Default "viridis".

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    if result.distances is None:
        raise InvalidParameter("a map needs the line shapes along a path")
    at = _temperature_index(result, temperature)
    if frequencies is None:
        y = np.linspace(0.0, 1.05 * float(result.frequencies.max()), 501)
    else:
        y = np.asarray(frequencies, dtype=float)
    values = result.spectral(y, broadening=broadening)[at].sum(axis=1)
    ax = _axes(ax)
    image = ax.pcolormesh(_edges(result.distances), _edges(y), values.T, cmap=cmap,
                          vmin=0.0, vmax=vmax, rasterized=True)  # fmt: skip
    ax.figure.colorbar(image, ax=ax).set_label("spectral function (1/THz)")
    for x, _ in result.labels:
        ax.axvline(x, color="0.75", lw=0.5)
    ax.set_xticks([x for x, _ in result.labels], [name for _, name in result.labels])
    ax.set_xlim(result.distances[0], result.distances[-1])
    ax.set_ylabel("frequency (THz)")
    return ax


def phonon_line_shape(
    result: Any,
    q: int,
    mode: int,
    *,
    ax: Any = None,
    frequencies: Any = None,
    broadening: float = 0.0,
) -> Any:
    """The spectral function of one mode of a
    ``mdapy.properties.phonons.PhononLineShapes`` at every temperature, with a
    dotted line at its harmonic frequency.

    Parameters
    ----------
    result : PhononLineShapes
        The line shapes.
    q : int32
        The index of the wave vector.
    mode : int32
        The index of the mode, in the order of the harmonic frequencies.
    ax : matplotlib.axes.Axes, optional
        The axes.
    frequencies : array_like of float64, optional
        The frequencies in THz. Default 1001 around the lines.
    broadening : float64, optional
        Half width in THz of a Lorentzian that broadens the line. Default 0.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    own = float(result.frequencies[q, mode])
    if frequencies is None:
        gamma, shift = result.gamma[:, q, mode], result.shift_bubble[:, q, mode]
        half = max(8 * (float(gamma.max()) + broadening), 0.01 * own)
        x = np.linspace(
            max(0.0, own + float(shift.min()) - half),
            max(own, own + float(shift.max())) + half,
            1001,
        )
    else:
        x = np.asarray(frequencies, dtype=float)
    values = result.spectral(x, broadening=broadening)[:, q, mode]
    ax = _axes(ax)
    for temperature, line in zip(result.temperatures, values):
        ax.plot(x, line, lw=1.0, label=f"{temperature:g} K")
    ax.axvline(own, color="0.5", lw=0.8, ls=":", zorder=0)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0.0, None)
    ax.set_xlabel("frequency (THz)")
    ax.set_ylabel("spectral function (1/THz)")
    ax.legend()
    return ax


def energy_loss(result: Any, *, ax: Any = None, **options: Any) -> Any:
    """The loss function of a ``mdapy.properties.electronic.EnergyLoss``, a
    curve for each momentum transfer with its length as the label. ``options``
    go to ``ax.plot``."""
    ax = _axes(ax)
    for q, loss in zip(result.q, result.loss):
        name = {"label": f"{np.linalg.norm(q):.2f} 1/Å", **options}
        ax.plot(result.energies, loss, **name)
    ax.set_xlabel("energy loss (eV)")
    ax.set_ylabel("−Im 1/ε")
    ax.set_xlim(0, result.energies.max())
    ax.set_ylim(0, None)
    ax.legend()
    return ax


def electronic_dos(result: Any, *, ax: Any = None) -> Any:
    """The electronic density of states of a
    ``mdapy.properties.electronic.ElectronicDOS``, energies relative to the
    Fermi level upward, to put beside a band structure; with spin, up to the
    right and down to the left, each named in its upper corner.

    Parameters
    ----------
    result : ElectronicDOS
        The density of states.
    ax : matplotlib.axes.Axes, optional
        The axes.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    if len(result.dos) == 1:
        ax.plot(result.dos[0], result.energies, color="k", lw=1.0)
        ax.set_xlim(0, None)
    else:
        ax.plot(result.dos[0], result.energies, color=COLORS[0], lw=0.8)
        ax.plot(-result.dos[1], result.energies, color=COLORS[3], lw=0.8, ls="--")
        ax.axvline(0.0, color="0.75", lw=0.5, zorder=0)
        # each spin named in the corner of its side
        for x, name, color in ((0.98, "up", COLORS[0]), (0.02, "down", COLORS[3])):
            ax.text(x, 0.98, name, color=color, ha="right" if x > 0.5 else "left",
                    va="top", transform=ax.transAxes)  # fmt: skip
    ax.axhline(0.0, color="0.5", lw=0.5, ls=":", zorder=0)
    ax.set_xlabel("DOS (states/eV)")
    return ax


def structure_counts(result: Any, *, ax: Any = None) -> Any:
    """The number of atoms of each type of a structure identification, in
    the colors of the types."""
    ax = _axes(ax)
    counts = result.counts()
    names = list(counts)
    ax.bar(
        names,
        [counts[k] for k in names],
        color=[result.colors[result.names.index(k)] for k in names],
        edgecolor="0.3",
    )
    ax.set_ylabel("atoms")
    return ax


def _boundaries(result: Any) -> list[list[tuple[float, float]]]:
    """The boundaries of a binary phase diagram as (fraction, temperature) points:
    the same end of the tie lines of the same two phases from one temperature to
    the next. Of several such ends each goes on to the one of its order in the
    fraction; where their number changes, the nearest go on and the others begin
    or end."""
    at: dict[tuple[str, str, int], dict[float, list[float]]] = {}
    for line in result.tie_lines:
        for side, x in enumerate((line.first_fraction, line.second_fraction)):
            rows = at.setdefault((line.first, line.second, side), {})
            rows.setdefault(line.temperature, []).append(x)
    found = []
    for rows in at.values():
        going: list[list[tuple[float, float]]] = []
        for t in np.unique(result.temperatures).tolist():
            now = sorted(rows.get(t, []))
            before = [points[-1][0] for points in going]
            few, many = sorted((before, now), key=len)
            chosen = min(
                combinations(range(len(many)), len(few)),
                key=lambda c: sum(abs(many[k] - x) for k, x in zip(c, few)),
            )
            if few is before:  # the place now of each that goes on, from before
                of = {k: going[j] for j, k in enumerate(chosen)}
            else:
                of = {j: going[k] for j, k in enumerate(chosen)}
            going = [of.get(k, []) for k in range(len(now))]
            found += [points for points in going if not points]
            for points, x in zip(going, now):
                points.append((x, t))
    return found


def phase_diagram(result: Any, *, ax: Any = None, labels: bool = True) -> Any:
    """The boundaries of the phases of a
    ``mdapy.properties.thermodynamics.BinaryPhaseDiagram``: where each tie line ends, against
    the temperature, with the name of each phase in the middle of where it is the
    only one.

    Parameters
    ----------
    result : BinaryPhaseDiagram
        The phase diagram.
    ax : matplotlib.axes.Axes, optional
        The axes.
    labels : bool, optional
        Write the names of the phases. Default True.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    for points in _boundaries(result):
        x, t = np.array(points).T
        # a boundary at one temperature alone is a point
        ax.plot(x, t, color="black", lw=1.0, marker="." if len(x) == 1 else None)
    if labels:
        for k, name in enumerate(result.phases):
            rows, columns = np.nonzero(result.stable == k)
            if len(rows):
                ax.text(
                    result.fractions[columns].mean(),
                    result.temperatures[rows].mean(),
                    name,
                    ha="center",
                    va="center",
                )
    ax.set_xlim(0, 1)
    ax.set_ylim(result.temperatures.min(), result.temperatures.max())
    ax.set_xlabel(f"fraction of {result.elements[1]}")
    ax.set_ylabel("temperature (K)")
    return ax


def pressure_temperature(result: Any, *, ax: Any = None, labels: bool = True) -> Any:
    """The boundaries of the phases of a
    ``mdapy.properties.thermodynamics.PressureTemperatureDiagram``: the temperature of each
    against the pressure, with the name of each phase in the middle of where it
    is stable.

    Parameters
    ----------
    result : PressureTemperatureDiagram
        The phase diagram.
    ax : matplotlib.axes.Axes, optional
        The axes.
    labels : bool, optional
        Write the names of the phases. Default True.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    for boundary in result.boundaries:
        ax.plot(boundary.pressures, boundary.temperatures, color="black", marker="o")
    if labels:
        for k, name in enumerate(result.phases):
            rows, columns = np.nonzero(result.stable == k)
            if len(rows):
                ax.text(
                    result.pressures[rows].mean(),
                    result.temperatures[columns].mean(),
                    name,
                    ha="center",
                    va="center",
                )
    ax.set_xlabel("Pressure (GPa)")
    ax.set_ylabel("Temperature (K)")
    return ax


def _in_triangle(fractions: np.ndarray) -> np.ndarray:
    """(M, 2) points of (M, 3) fractions in a triangle with sides of 1."""
    return fractions @ np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(0.75)]])


def _outline(points: np.ndarray) -> np.ndarray:
    """The corners of the convex hull of points in a plane, in turn."""
    ordered = sorted(map(tuple, points.tolist()))
    chain: list[tuple[float, float]] = []
    for sequence in (ordered, ordered[::-1]):
        start = len(chain)
        for x, y in sequence:
            while len(chain) - start >= 2:
                (ax, ay), (bx, by) = chain[-2], chain[-1]
                if (bx - ax) * (y - ay) - (by - ay) * (x - ax) > 1e-9:
                    break
                chain.pop()
            chain.append((x, y))
        chain.pop()
    return np.array(chain)


def convex_hull(
    result: Any, *, ax: Any = None, labels: bool = True, above: float | None = None
) -> Any:
    """The convex hull of a
    ``mdapy.properties.thermodynamics.PhaseStability`` of two or three elements.
    Of two, the formation energy against the fraction of the second element,
    with the hull. Of three, the triangle of compositions with the lines that
    join the phases in equilibrium. Stable entries are black, the others are
    colored by their energy above the hull.

    Parameters
    ----------
    result : PhaseStability
        The stability of the phases.
    ax : matplotlib.axes.Axes, optional
        The axes.
    labels : bool, optional
        Write the names of the stable entries. Default True.
    above : float64, optional
        Draw only the entries at most this far above the hull in eV per atom.
        Default all.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.

    Raises
    ------
    InvalidParameter
        For a number of elements other than 2 or 3, which
        ``PhaseStability.table`` lists.
    """
    n = len(result.elements)
    if n not in (2, 3):
        raise InvalidParameter(
            f"a hull is drawn for 2 or 3 elements, not {n}: see result.table()"
        )
    ax = _axes(ax)
    shown = ~result.stable
    if above is not None:
        shown &= result.above_hull <= above
    # one name for each composition on the hull
    named: dict[tuple[float, ...], str] = {}
    for i in np.flatnonzero(result.stable):
        named.setdefault(tuple(result.fractions[i]), result.names[i])
    if n == 2:
        xy = np.column_stack([result.fractions[:, 1], result.formation_energy])
        corners = xy[result.stable]
        corners = corners[np.argsort(corners[:, 0], kind="stable")]
        ax.plot(*corners.T, color="black", lw=1.0, zorder=1)
        ax.set_xlim(-0.03, 1.03)
        ax.margins(y=0.1)
        ax.set_xlabel(f"fraction of {result.elements[1]}")
        ax.set_ylabel("formation energy (eV/atom)")
    else:
        xy = _in_triangle(result.fractions)
        # every side of a facet of the hull is a side of the region of a phase
        facets: set[tuple[str, ...]] = set()
        for name in named.values():
            region = result.stability_region(name, lowest=-1e4)
            facets |= {
                names
                for names, bounded in zip(region.coexisting, region.bounded)
                if bounded
            }
        for facet in sorted(facets):
            corners = _outline(xy[[result.names.index(name) for name in facet]])
            ax.plot(*np.vstack([corners, corners[:1]]).T, color="black", lw=0.7)
        # below the two lower corners and above the upper one
        for element, corner, offset, side in zip(
            result.elements,
            _in_triangle(np.eye(3)),
            ((-4, -10), (4, -10), (0, 10)),
            ("right", "left", "center"),
        ):
            ax.annotate(
                element,
                tuple(corner),
                xytext=offset,
                textcoords="offset points",
                ha=side,
                fontweight="bold",
            )
        ax.set_aspect("equal")
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.1, 0.98)
        ax.axis("off")
    if shown.any():
        dots = ax.scatter(
            *xy[shown].T,
            c=result.above_hull[shown],
            cmap="viridis_r",
            vmin=0.0,
            s=16,
            zorder=3,
        )
        ax.figure.colorbar(dots, ax=ax, label="above the hull (eV/atom)", shrink=0.8)
    ax.plot(*xy[result.stable].T, "o", color="black", ls="none", zorder=4)
    if labels:
        for fractions, name in named.items():
            if n == 3 and max(fractions) == 1:
                continue  # a corner, named by its element
            # outward of a side of the triangle, below elsewhere
            offset, side, level = (0, -9), "center", "baseline"
            if n == 2 and max(fractions) == 1:
                offset, level = (0, 5), "bottom"  # the elements, at the top
            elif n == 3 and fractions[1] == 0:
                offset, side, level = (-6, 0), "right", "center"
            elif n == 3 and fractions[0] == 0:
                offset, side, level = (6, 0), "left", "center"
            box = {"fc": "white", "ec": "none", "pad": 0.5}
            ax.annotate(
                name,
                tuple(xy[result.names.index(name)]),
                xytext=offset,
                textcoords="offset points",
                ha=side,
                va=level,
                bbox=box if n == 3 and min(fractions) > 0 else None,
                zorder=5,
            )
    return ax


def stability_region(
    region: Any, *, ax: Any = None, axes: Sequence[str] | None = None
) -> Any:
    """The chemical potentials in which a phase of three elements is stable, a
    ``mdapy.properties.thermodynamics.StabilityRegion``, in the plane of two of
    them, relative to the pure elements. Each side is labelled with the phases
    that coexist with it there. A dashed side is the limit of an element that
    the phase does not contain.

    Parameters
    ----------
    region : StabilityRegion
        The region.
    ax : matplotlib.axes.Axes, optional
        The axes.
    axes : sequence of 2 str, optional
        The elements of the horizontal and vertical axis. Default the two other
        than the one of which the phase holds most.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.

    Raises
    ------
    InvalidParameter
        For a number of elements other than 3, for which
        ``region.chemical_potentials`` lists the vertices, or axes that do not
        show the region.
    """
    elements = region.elements
    if len(elements) != 3:
        raise InvalidParameter(
            f"a region is drawn for 3 elements, not {len(elements)}: see "
            "region.chemical_potentials"
        )
    if axes is None:
        most = int(region.fractions.argmax())
        axes = [e for k, e in enumerate(elements) if k != most]
    axes = list(axes)
    if len(axes) != 2 or len(set(axes)) != 2 or not set(axes) <= set(elements):
        raise InvalidParameter(f"axes are two of {', '.join(elements)}, not {axes!r}")
    columns = [elements.index(e) for e in axes]
    left = ({0, 1, 2} - set(columns)).pop()
    # the third potential follows from the two only if the phase contains it
    if region.fractions[left] == 0:
        raise InvalidParameter(
            f"{region.phase} contains no {elements[left]}: it must be one of the axes"
        )
    ax = _axes(ax)
    xy = region.relative[:, columns]
    middle = xy.mean(axis=0)
    turn = np.argsort(np.arctan2(*(xy - middle).T[::-1]), kind="stable")
    ax.fill(*xy[turn].T, color="0.9", lw=0, zorder=1)
    sides = len(turn) if len(turn) > 2 else len(turn) - 1
    for k in range(sides):
        i, j = turn[k], turn[(k + 1) % len(turn)]
        shared = set(region.coexisting[i]) & set(region.coexisting[j])
        others = sorted(shared - set(region.phases))
        limit = not (region.bounded[i] or region.bounded[j]) and not others
        ax.plot(*xy[[i, j]].T, color="black", lw=0.8, ls="--" if limit else "-")
        if others:
            ax.text(
                *xy[[i, j]].mean(axis=0),
                ", ".join(others),
                ha="center",
                va="center",
                bbox={"fc": "white", "ec": "none", "pad": 0.5},
                zorder=4,
            )
    ax.plot(*xy.T, "o", color="black", ls="none", zorder=3)
    ax.text(*middle, region.phase, ha="center", va="center", fontweight="bold")
    ax.margins(0.15)
    ax.set_xlabel(rf"$\Delta\mu$({axes[0]}) (eV)")
    ax.set_ylabel(rf"$\Delta\mu$({axes[1]}) (eV)")
    return ax


#: The quantities of elastic constants along directions that ``elastic_surface``
#: and ``elastic_section`` draw: their labels, units, and whether they take a
#: second direction across the first.
_ELASTIC_QUANTITIES = {
    "young_modulus": ("Young's modulus", "GPa", False),
    "linear_compressibility": ("linear compressibility", "1/GPa", False),
    "shear_modulus": ("shear modulus", "GPa", True),
    "poisson_ratio": ("Poisson ratio", "", True),
}


def _elastic_quantity(quantity: str, extreme: str | None) -> str:
    """The label of a quantity, its unit in parentheses after it."""
    if quantity not in _ELASTIC_QUANTITIES:
        raise InvalidParameter(
            f"quantity must be one of {list(_ELASTIC_QUANTITIES)}, not {quantity!r}"
        )
    name, _, across = _ELASTIC_QUANTITIES[quantity]
    if across:
        if extreme not in ("min", "max"):
            raise InvalidParameter(
                f'{quantity} takes a second direction: extreme must be "min" or "max", '
                f"its smallest or largest value across each direction, not {extreme!r}"
            )
        name = ("smallest " if extreme == "min" else "largest ") + name
    elif extreme is not None:
        raise InvalidParameter(f"{quantity} takes no extreme, not {extreme!r}")
    return name


def _across(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to each unit vector and to each other."""
    axis = np.eye(3)[np.argmin(np.abs(directions), axis=-1)]
    first = np.cross(directions, axis)
    first /= np.linalg.norm(first, axis=-1, keepdims=True)
    return first, np.cross(directions, first)


def _elastic_values(
    result: Any, quantity: str, extreme: str | None, directions: np.ndarray
) -> np.ndarray:
    """A quantity along unit vectors (N, 3); of a quantity of two directions,
    its smallest or largest value over the directions across each."""
    if not _ELASTIC_QUANTITIES[quantity][2]:
        return getattr(result, quantity)(directions)
    # across a direction, the inverse of the shear modulus and the Poisson ratio
    # are quadratic forms of the second direction: a + b cos 2t + c sin 2t over
    # the angle t in the plane across, known from three angles
    first, second = _across(directions)
    if quantity == "shear_modulus":
        values = [
            1 / result.shear_modulus(normal=directions, direction=m)
            for m in (first, second, first + second)
        ]
    else:
        values = [
            result.poisson_ratio(directions, m) for m in (first, second, first + second)
        ]
    mean = (values[0] + values[1]) / 2
    swing = np.hypot((values[0] - values[1]) / 2, values[2] - mean)
    low, high = mean - swing, mean + swing
    if quantity == "shear_modulus":
        low, high = 1 / high, 1 / low
    return low if extreme == "min" else high


def elastic_surface(
    result: Any,
    quantity: str = "young_modulus",
    *,
    ax: Any = None,
    extreme: str | None = None,
    points: int = 60,
    colormap: str = "viridis",
) -> Any:
    """A quantity of an ``mdapy.properties.elastic.ElasticResult`` along every
    direction, as a surface in 3D: along each direction it lies as far from
    the origin as the size of the value there, in the color of the value.

    Parameters
    ----------
    result : ElasticResult
        The elastic constants.
    quantity : {"young_modulus", "linear_compressibility", "shear_modulus", "poisson_ratio"}, optional
        Default "young_modulus".
    ax : matplotlib.axes.Axes, optional
        Axes in 3D, made with ``projection="3d"``; by default a new figure.
    extreme : {"min", "max"}, optional
        Of the shear modulus and the Poisson ratio, which take a second
        direction across the first: their smallest or largest value over it.
    points : int32, optional
        Directions from the z axis to its opposite; twice as many around it.
        Default 60.
    colormap : str, optional
        The name of a colormap of matplotlib. Default "viridis".

    Returns
    -------
    matplotlib.axes.Axes
        The axes.

    Raises
    ------
    InvalidParameter
        For another quantity, no extreme of a quantity of two directions or one
        of another, fewer than 3 points, a colormap that matplotlib does not
        know, or axes not in 3D.
    """
    plt = _pyplot()
    name = _elastic_quantity(quantity, extreme)
    unit = _ELASTIC_QUANTITIES[quantity][1]
    if points < 3:
        raise InvalidParameter(f"points must be at least 3, not {points}")
    try:
        colors = plt.matplotlib.colormaps[colormap]
    except KeyError:
        raise InvalidParameter(f"matplotlib has no colormap {colormap!r}") from None
    if ax is None:
        ax = figure(subplot_kw={"projection": "3d"})[1]
    elif getattr(ax, "name", None) != "3d":
        raise InvalidParameter('ax must be axes in 3D, made with projection="3d"')
    polar, azimuth = np.meshgrid(
        np.linspace(0, np.pi, points),
        np.linspace(0, 2 * np.pi, 2 * points),
        indexing="ij",
    )
    directions = np.stack(
        [
            np.sin(polar) * np.cos(azimuth),
            np.sin(polar) * np.sin(azimuth),
            np.cos(polar),
        ],
        axis=-1,
    )
    values = _elastic_values(
        result, quantity, extreme, directions.reshape(-1, 3)
    ).reshape(polar.shape)
    surface = np.abs(values)[..., None] * directions
    scale = plt.matplotlib.colors.Normalize(values.min(), values.max())
    # no shading: the color of each face is its value on the color bar
    ax.plot_surface(
        *surface.transpose(2, 0, 1),
        facecolors=colors(scale(values)),
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
    )
    reach = float(np.abs(values).max())
    for axis in "xyz":
        getattr(ax, f"set_{axis}lim")(-reach, reach)
        getattr(ax, f"set_{axis}label")(f"{axis} ({unit})" if unit else axis)
        getattr(ax, f"{axis}axis").pane.fill = False
        getattr(ax, f"{axis}axis").set_major_locator(
            plt.matplotlib.ticker.MaxNLocator(4)
        )
    ax.set_box_aspect((1, 1, 1))
    bar = ax.figure.colorbar(
        plt.matplotlib.cm.ScalarMappable(scale, colors), ax=ax, shrink=0.6, pad=0.12
    )
    bar.set_label(f"{name} ({unit})" if unit else name)
    return ax


def _indices(vector: np.ndarray) -> str:
    """A direction as small whole numbers, such as [2 -1 -1], when it is one."""
    v = vector / np.abs(vector).max()
    for scale in range(1, 7):
        whole = np.round(v * scale)
        if np.allclose(v * scale, whole, atol=1e-6):
            return "[" + " ".join(f"{int(k)}" for k in whole + 0.0) + "]"
    return "[" + " ".join(f"{k:.2f}" for k in np.round(vector, 2) + 0.0) + "]"


def elastic_section(
    result: Any,
    quantity: str = "young_modulus",
    normal: ArrayLike = (0, 0, 1),
    *,
    ax: Any = None,
    extreme: str | None = None,
    points: int = 360,
    color: str | None = None,
    label: str | None = None,
) -> Any:
    """A quantity of an ``mdapy.properties.elastic.ElasticResult`` along the
    directions of a plane: a curve as far from the origin along each direction
    as the size of the value there, dashed where the value is negative.

    Parameters
    ----------
    result : ElasticResult
        The elastic constants.
    quantity : {"young_modulus", "linear_compressibility", "shear_modulus", "poisson_ratio"}, optional
        Default "young_modulus".
    normal : array_like, optional
        The normal (3,) float64 of the plane, in the axes of the box. Default
        (0, 0, 1). The first axis of the plot is the axis of the box most
        nearly in the plane, laid into it.
    ax : matplotlib.axes.Axes, optional
        The axes; by default a new figure.
    extreme : {"min", "max"}, optional
        Of the shear modulus and the Poisson ratio, which take a second
        direction across the first: their smallest or largest value over it,
        in any direction across, not only in the plane.
    points : int32, optional
        Directions around the plane. Default 360.
    color : str, optional
        Color of the curve.
    label : str, optional
        Name of the curve in a legend.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.

    Raises
    ------
    InvalidParameter
        For another quantity, no extreme of a quantity of two directions or one
        of another, a normal of another shape, zero or not finite, or fewer
        than 3 points.
    """
    _elastic_quantity(quantity, extreme)
    unit = _ELASTIC_QUANTITIES[quantity][1]
    n = np.asarray(normal, dtype=np.float64)
    if n.shape != (3,) or not np.all(np.isfinite(n)) or not np.any(n):
        raise InvalidParameter(
            f"normal must be a vector (3,), finite and not zero, not {normal!r}"
        )
    if points < 3:
        raise InvalidParameter(f"points must be at least 3, not {points}")
    n = n / np.linalg.norm(n)
    nearest = np.eye(3)[np.argmin(np.abs(n))]
    first = nearest - (nearest @ n) * n
    first /= np.linalg.norm(first)
    second = np.cross(n, first)
    angles = np.linspace(0, 2 * np.pi, points + 1)
    directions = np.cos(angles)[:, None] * first + np.sin(angles)[:, None] * second
    values = _elastic_values(result, quantity, extreme, directions)
    x, y = np.abs(values) * np.cos(angles), np.abs(values) * np.sin(angles)
    ax = _axes(ax)
    negative = values < 0
    # each part reaches into the next, so that the curve has no gap
    near = negative | np.roll(negative, 1) | np.roll(negative, -1)
    if not negative.all():
        keep = ~negative | np.roll(~negative, 1) | np.roll(~negative, -1)
        line = ax.plot(
            np.where(keep, x, np.nan),
            np.where(keep, y, np.nan),
            color=color,
            label=label,
            solid_capstyle="round",  # the two ends of the closed curve meet
        )
        color = line[0].get_color()
        label = None
    if negative.any():
        ax.plot(
            np.where(near, x, np.nan),
            np.where(near, y, np.nan),
            color=color,
            ls="--",
            label=label,
            dash_capstyle="round",
        )
    ax.axhline(0, color="0.8", lw=0.5, zorder=0)
    ax.axvline(0, color="0.8", lw=0.5, zorder=0)
    ax.set_aspect("equal", adjustable="datalim")
    suffix = f" ({unit})" if unit else ""
    ax.set_xlabel(_indices(first) + suffix)
    ax.set_ylabel(_indices(second) + suffix)
    return ax
