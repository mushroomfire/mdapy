# Plots

`mdapy.visualization.plot` helps you make figures for papers with matplotlib. It has a
style with the text sizes, line widths and column widths of journals, and one function for
each kind of result of MDAPY, such as radial distribution functions, phonon bands or
defect formation energies.

The example draws the partial radial distribution functions of an alloy and a parity plot
side by side:

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal, random_alloy
from mdapy.visualization import plot

alloy = random_alloy(
    build_crystal("fcc", 3.6, repeat=(5, 5, 5)), {"Cu": 1, "Ni": 1}, seed=1
)
rdf = RadialDistributionFunction(cutoff=8.0, bins=160).compute(alloy)

with plot.style():
    fig, (left, right) = plot.figure("double", nrows=1, ncols=2)
    plot.rdf(rdf, ax=left, partial=True)
    reference = np.random.default_rng(0).normal(size=500)
    plot.parity(
        reference, reference + 0.02, ax=right, label="test", unit="meV/atom", scale=1000
    )
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    # plot.save(fig, "figure")  # figure.pdf, figure.svg and figure.png
    fig.savefig("images/plots.png", dpi=200)
```

![The partial radial distribution functions of a CuNi alloy and a parity plot](images/plots.png)

*Two plots in the style of a journal. a: The partial radial distribution functions of a
random CuNi alloy. b: A parity plot, with the error in the legend.*

The style is active only inside `with plot.style():`. Make all changes to a figure there,
and also save it there. In a notebook, the figures appear at the end of the `with` block.

## Columns of the atoms

`scatter` plots two columns of the atoms against each other, with one point per atom. The
columns can also be components or expressions. The example plots the number of neighbors
of the atoms of a copper nanoparticle, displaced as by heat, against their distance from
its center:

```python
from mdapy.analysis import CoordinationNumber

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
center = crystal.box.matrix.sum(axis=0) / 2
particle = crystal.filter(np.linalg.norm(crystal["positions"] - center, axis=1) < 12)
rng = np.random.default_rng(1)
particle = particle.with_columns(
    positions=particle["positions"] + rng.normal(0, 0.1, (len(particle), 3))
)
particle = particle.with_columns(
    **CoordinationNumber(cutoff=3.0).compute(particle).columns(),
    distance=np.linalg.norm(particle["positions"] - center, axis=1),
)
with plot.style():
    fig, ax = plot.figure()
    plot.scatter(particle, "distance", "coordination", ax=ax)
    ax.set_xlabel("distance from the center (Å)")
    fig.savefig("images/scatter.png", dpi=200)
```

![The coordination of the atoms of a nanoparticle against their distance from its center](images/scatter.png)

*The coordination of the atoms of a nanoparticle. Inside it they have 12 neighbors, and
fewer at the surface, which is about 12 Å from the center.*

## Figures and styles

| Function | Purpose |
|---|---|
| `style(*, font_size=None, line_width=None, colors=None, settings=None)` | a context in which matplotlib uses `STYLE` and the colors `COLORS`. `font_size` is the size of the text in points (default 7); tick labels and legends have 6/7 of it. `line_width` is the width of data lines in points (default 1). `colors` contains one or more colors that lines and points use in turn. `settings` sets any other setting of matplotlib by its name and overrides the other options. [Figures with MDAPY](../../examples/plotting.md) shows them in use |
| `figure(width="single", height=None, *, nrows=1, ncols=1, **options)` | creates a figure with the width of one column (88 mm), of two columns (180 mm), or of `width` mm. `height` is in mm, by default 3/4 of the width of a panel for each row. `options` are passed to `plt.subplots` |
| `panel_label(ax, text, *, x=-0.12, y=1.02)` | adds a bold label at the top left of a panel |
| `save(fig, path, *, formats=("pdf", "svg", "png"))` | saves the figure in each format; the text of SVG files stays text |

`STYLE` follows the artwork guidelines of Nature: sans-serif text of 5 to 7 points, lines
of 0.5 to 1 point, no top and right spines, and fonts embedded as TrueType. `COLORS` are
the colors of Okabe and Ito, which are safe for color blindness. `MM`, `SINGLE` and
`DOUBLE` are the length of a millimetre and the widths of the two column formats in
inches.

## Parameters

Each of the following functions draws on `ax`, by default in a new figure, and returns the
axes. Functions with `options` pass them to `ax.plot`, for example a `label`.

**General plots**

| Function | Draws |
|---|---|
| `parity(reference, predicted, *, ax=None, label="", unit="", scale=1.0, density=False, color=None)` | predicted against reference values, with the diagonal. The legend shows the root mean square error, multiplied by `scale`. `density` draws a hexagonal map instead of points. Several sets on the same `ax` share its range and diagonal |
| `scatter(system, x, y, *, ax=None, atoms=None, max_points=20000, color=None)` | two columns, components or expressions of the atoms against each other, as `system[x]` takes them, for all atoms or for the mask or indices `atoms`. Only finite values are drawn, and at most `max_points` atoms, which are chosen at random with a fixed seed |

**Structure**

| Function | Draws |
|---|---|
| `rdf(result, *, ax=None, partial=False)` | g(r), or the partial functions |
| `structure_factor(result, *, ax=None)` | S(q) |
| `warren_cowley(result, *, ax=None, shell=None, vmin=-2.0, vmax=1.0, cmap="GnBu")` | the [Warren–Cowley parameters](../warren-cowley.md) as a colored matrix with the values written in it, with the central element along x and its neighbor along y. `shell` selects one of several shells. A value that cannot be determined appears as – |
| `bond_angles(result, *, ax=None)` | the density of bond angles |
| `fine_structure(result, *, ax=None, weight=2)` | the [fine structure of an absorption edge](../exafs.md) times k to the power `weight`, or the modulus of its transform |
| `structure_counts(result, *, ax=None)` | the number of atoms of each structure type, in its color |
| `differential_displacement(result, *, component="screw", scale=1/3, ax=None, color=None)` | the [differential displacements](../dislocation-cores.md) of a dislocation core, seen along its line. The columns of atoms are lighter the higher they are along the line. An arrow between two neighbors joins them when their displacement is `scale` times the Burgers vector. `component="edge"` draws the edge component |
| `disregistry(result, *, ax=None, **options)` | the disregistry of a [dislocation core](../dislocation-cores.md) along the Burgers vector, divided by its length, against the position across the line |

**Motion**

| Function | Draws |
|---|---|
| `msd(result, *, timestep=1.0, ax=None, fit=None)` | the mean squared displacement against the time in ps. `fit=(first, last)` fits a line over these lags, and the legend shows the diffusion coefficient, which is the slope divided by 6 |
| `velocity_autocorrelation(result, *, ax=None, partial=False)` | the [velocity autocorrelation](../velocity-autocorrelation.md) against the time, divided by its value at zero, and with `partial` that of each element |
| `vibrational_dos(result, *, ax=None, partial=False)` | the vibrational density of states of the same result against the frequency, with its standard error as a band, and with `partial` that of each element |
| `dynamic_structure_factor(result, quantity="s", *, ax=None, unit="THz", log=False, vmax=None, cmap="viridis")` | a map of the [dynamic structure factor](../dynamic-structure-factor.md), or of its `"incoherent"`, `"longitudinal"` or `"transverse"` spectrum. For [moments](../spin-structure-factor.md) it is the `"transverse"`, `"longitudinal"` or `"total"` one. The horizontal axis is the path, or the length or number of the wave vector. `unit="meV"` uses energies, `log` spreads the colors over four decades, and `vmax` is the value of the last color |
| `van_hove(result, *, ax=None, element=None, gaussian=False)` | the density of the displacements of the [self Van Hove function](../van-hove.md), with one curve for each time, for all atoms or for one `element`. `gaussian` adds a dashed curve for Gaussian motion with the same mean squared displacement |

**Phonons and electrons**

| Function | Draws |
|---|---|
| `band_structure(result, *, ax=None, color=None, color_by=None, cmap=None)` | phonon frequencies, or the energies of [magnons](../../properties/spin-waves.md), along a path, with the special points marked; one color for each branch, or one for all. `color_by` colors them by [what moves](vibrations-and-moments.md#bands-colored-by-what-moves), with a color bar from 0 to 1: `"longitudinal"`, `"participation_ratio"` or an element. The bands must have been computed with `parts=True`. `cmap` is a colormap of matplotlib, by default from blue for 0 to orange-red for 1 |
| `phonon_dos(result, *, ax=None, projected=False)` | a density of states of phonons or magnons with the frequency or energy upward, to stand beside a band structure; with `projected` also that of each atom of the cell |
| `magnon_spectrum(result, *, ax=None, log=False, vmax=None, cmap="viridis")` | a map of the [neutron intensity of magnons](../../properties/spin-waves.md) along a path, or against the length of the wave vector for a powder. `log` spreads the colors over four decades, and `vmax` is the value of the last color |
| `unfolded_phonons(result, *, ax=None, frequencies=None, sigma=0.1, element=None, vmax=None, cmap="viridis")` | a map of the [spectral function of the phonons](../../properties/phonon-unfolding.md) of a supercell along the path of a small cell, each mode broadened by `sigma` THz. `element` draws the part of one element, and `vmax` is the value of the last color |
| `phonon_spectral_function(result, *, ax=None, temperature=None, frequencies=None, broadening=0.03, vmax=None, cmap="viridis")` | a map of the [spectral function of the phonons](../../properties/phonon-line-shapes.md) of a crystal along a path at one temperature, summed over the modes, each line broadened by a Lorentzian of half width `broadening` THz. `vmax` is the value of the last color |
| `phonon_line_shape(result, q, mode, *, ax=None, frequencies=None, broadening=0.0)` | the [line](../../properties/phonon-line-shapes.md) of one mode at every temperature, with a dotted line at its harmonic frequency. `q` and `mode` are the indices of the wave vector and of the mode |
| `electronic_bands(result, *, ax=None, color=None)` | the energies of the electrons along a path relative to the Fermi level, with the special points marked. With spin, up is solid and down is dashed |
| `quasiparticle_bands(result, *, ax=None, color=None)` | the [GW energies](../../dft/gw.md#bands-along-a-path) along a path over the bands of the functional in gray, each relative to its highest occupied energy |
| `unfolded_bands(result, *, ax=None, color=None, size=4.0)` | the bands of a supercell unfolded onto the path of a primitive cell. Each state is a dot whose area is `size` times its spectral weight, and states with a weight below 1 % are left out. With spin, up and down have two colors |
| `electronic_dos(result, *, ax=None)` | an electronic density of states with the energy upward, to stand beside a band structure. With spin, up is to the right and down to the left |

**Mechanics**

| Function | Draws |
|---|---|
| `stacking_fault(result, *, ax=None, **options)` | a generalized stacking fault energy in mJ/m², with one point for each slip, joined by a line |
| `elastic_surface(result, quantity="young_modulus", *, ax=None, extreme=None, points=60, colormap="viridis")` | the `"young_modulus"`, `"linear_compressibility"`, `"shear_modulus"` or `"poisson_ratio"` of [elastic constants](../../properties/elastic-constants.md#along-directions) along every direction, [as a surface](#elastic-surfaces-and-sections) |
| `elastic_section(result, quantity="young_modulus", normal=(0, 0, 1), *, ax=None, extreme=None, points=360, color=None, label=None)` | the same quantity along the directions of the plane with the given `normal`, [as a curve](#elastic-surfaces-and-sections) |

**Phase diagrams**

| Function | Draws |
|---|---|
| `phase_diagram(result, *, ax=None, labels=True)` | the boundaries of the phases of a [binary alloy](../../properties/phase-diagram.md) against the fraction of its second element and the temperature; with `labels`, the name of each phase where it is the only one |
| `pressure_temperature(result, *, ax=None, labels=True)` | the boundaries of the phases in a [pressure–temperature diagram](../../properties/pressure-temperature.md); with `labels`, the name of each phase where it is stable |

**Defects**

| Function | Draws |
|---|---|
| `site_potentials(result, *, ax=None)` | the potential at each atom around a [charged defect](../../properties/charged-defects.md) against the distance, together with that of point charges and the difference. The mean of the difference beyond the dashed line aligns the cell |
| `formation_energies(result, *, ax=None, **options)` | the formation energy of a defect against the Fermi level: a thin line for each charge, and a thick line along the stable charges with a point at each transition |
| `huang_rhys_factors(result, *, ax=None, smearing=0.006, **options)` | the coupling of an optical transition of a [defect](../../properties/luminescence.md) to the phonons, against the phonon energy: the spectral function, where each mode is a Gaussian of `smearing` eV, and a bar for the factor of each mode, with its axis on the right |
| `lineshape(result, *, ax=None, **options)` | a luminescence or absorption band of a defect against the photon energy |
| `configuration_coordinate(result, *, ax=None)` | the energies of the two states of a defect along the path between their structures, as the given points and the fitted curves |

A curve of `rdf`, `structure_factor`, `bond_angles` or `msd` with 30 points or fewer, such
as the mean squared displacement of a few frames, also shows its points as dots.

### Elastic surfaces and sections

`elastic_surface` draws a surface whose distance from the origin along each direction is
the value there. The color also shows the value. The surface has no shading, so that you
can read its colors on the color bar. `points` is the number of directions from the z axis
to its opposite, and twice as many go around the axis. `ax` must be in 3D, created with
`projection="3d"`.

`elastic_section` draws a curve, which is dashed where the value is negative. The
horizontal axis is the axis of the box that is closest to the plane, projected into the
plane. The vertical axis is the direction perpendicular to it in the plane. Both are named
by their indices.

The shear modulus and the Poisson ratio also depend on a second direction, perpendicular
to the first. For them give `extreme`, which is `"min"` or `"max"`, to draw the smallest
or the largest value over this second direction.

## Errors

These functions raise `InvalidParameter`:

- `style` when `font_size` or `line_width` is not positive, when there are no colors, or
  when matplotlib does not know a color or a setting; the message of matplotlib is
  included;
- `figure` when the width is not `"single"`, `"double"` or a positive number;
- `parity` when the two sets of values have different sizes;
- `scatter` when a column has several components, or `max_points` is below 1;
- `warren_cowley` when the result has several shells and `shell` is missing or does not
  exist, or when it has one shell and you give `shell`;
- `dynamic_structure_factor` when `quantity` or `unit` is unknown, or the quantity was not
  computed;
- `van_hove` when no atom has the `element`;
- `band_structure` when you give `color_by` and the bands were computed without `parts=True`,
  when the cell has no atoms of the element, or when you also give `color`;
- `differential_displacement` when `component` is neither `"screw"` nor `"edge"`, or
  `scale` is not positive;
- `elastic_surface` and `elastic_section` when `quantity` is unknown, when `extreme` is
  missing for a shear modulus or a Poisson ratio or given for another quantity, or when
  `points` is below 3;
- `elastic_surface` when matplotlib does not know the colormap, or the axes are not in 3D;
- `elastic_section` when `normal` is not three finite numbers, or is zero.
