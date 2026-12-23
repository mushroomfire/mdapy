# Plots

`mdapy.visualization.plot` sets matplotlib up for the figures of journals
and plots the results of MDAPY: parity plots of energies and forces, radial
distribution functions, structure factors, bond angles, mean squared
displacements, stacking fault energies, counts of structures, phonon
band structures and densities of states, the moduli of a crystal along every
direction, and two columns of the atoms against each other.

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

*a: the partial radial distribution functions of a random CuNi alloy. b: a
parity plot with its error in the legend.*

In a notebook the figures of a `with plot.style():` show when it ends, as the
style holds only inside it. Add to a figure, and save it, inside the `with`.

## Columns of the atoms

`scatter` draws two columns of the atoms, components or expressions against
each other, a point for each atom: here the number of neighbors of the
atoms of a copper nanoparticle, shaken as by heat, against their distance
from its center.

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

*12 neighbors inside the nanoparticle, fewer at its surface, about 12 Å
from its center.*

## Parameters

| Function | Does |
|---|---|
| `style(*, font_size=None, line_width=None, colors=None, settings=None)` | a context in which matplotlib uses `STYLE` and the colors `COLORS`; `font_size` in points sets the text, its tick labels and legends 6/7 of it (default 7), `line_width` in points the lines of data (default 1), `colors` the colors that lines and points take in turn, one or several, and `settings` any other setting of matplotlib by its name, ahead of the options; [Figures with MDAPY](../../examples/plotting.md) shows them at work |
| `figure(width="single", height=None, *, nrows=1, ncols=1, **options)` | a figure one column (88 mm) or two (180 mm) wide, or `width` mm; `height` in mm, by default 3/4 of a panel's width per row; `options` go to `plt.subplots` |
| `panel_label(ax, text, *, x=-0.12, y=1.02)` | a bold label at the top left of a panel |
| `save(fig, path, *, formats=("pdf", "svg", "png"))` | the figure in each format, the text of SVG kept as text |
| `parity(reference, predicted, *, ax=None, label="", unit="", scale=1.0, density=False, color=None)` | predicted against reference values with the diagonal, the root mean square error, times `scale`, in the legend; `density` draws a hexagonal map; sets drawn on the same `ax` share its range and diagonal |
| `scatter(system, x, y, *, ax=None, atoms=None, max_points=20000, color=None)` | two columns, components or expressions of the atoms (or of those of the mask or indices `atoms`) against each other, as `system[x]` takes them, the atoms with finite values; at most `max_points` of them, picked at random with a fixed seed |
| `rdf(result, *, ax=None, partial=False)` | g(r), or the partial functions |
| `structure_factor(result, *, ax=None)` | S(q) |
| `warren_cowley(result, *, ax=None, shell=None, vmin=-2.0, vmax=1.0, cmap="GnBu")` | the [Warren–Cowley parameters](../warren-cowley.md) as a matrix of colors with their values written in, the central element along x and its neighbor along y; `shell` chooses one of several shells, and a value that cannot be told shows as – |
| `bond_angles(result, *, ax=None)` | the density of bond angles |
| `msd(result, *, timestep=1.0, ax=None, fit=None)` | the MSD against time in ps; `fit=(first, last)` fits a line over those lags, its slope over 6 the diffusion coefficient in the legend |
| `velocity_autocorrelation(result, *, ax=None, partial=False)` | the [velocity autocorrelation](../velocity-autocorrelation.md) against time, over its value at zero, and that of each element |
| `vibrational_dos(result, *, ax=None, partial=False)` | the vibrational density of states of the same result against the frequency, in a band of its standard error, and that of each element |
| `dynamic_structure_factor(result, quantity="s", *, ax=None, unit="THz", log=False, vmax=None, cmap="viridis")` | a map of the [dynamic structure factor](../dynamic-structure-factor.md), or of its `"incoherent"`, `"longitudinal"` or `"transverse"` spectrum, or of the `"transverse"`, `"longitudinal"` or `"total"` one of [moments](../spin-structure-factor.md), against the path, the length or the number of the wave vector; `unit="meV"` for energies, `log` for colors over four decades, `vmax` the value of the last color |
| `van_hove(result, *, ax=None, element=None, gaussian=False)` | the density of the displacements of the [self Van Hove function](../van-hove.md), a curve for each time, of all the atoms or of an `element`; `gaussian` adds, dashed, that of a Gaussian motion of the same mean squared displacement |
| `stacking_fault(result, *, ax=None, **options)` | a generalized stacking fault energy in mJ/m², a point for each slip joined by a line; `options` go to `ax.plot`, such as `label` |
| `differential_displacement(result, *, component="screw", scale=1/3, ax=None, color=None)` | the [differential displacements](../dislocation-cores.md) of a dislocation core along its line: the columns of atoms, lighter the higher along the line, and between neighbors an arrow that joins them where the displacement is `scale` of the Burgers vector; `component="edge"` for the part along its edge part |
| `disregistry(result, *, ax=None, **options)` | the disregistry of a [dislocation core](../dislocation-cores.md) along the Burgers vector, over it, against the position across the line; `options` go to `ax.plot`, such as `label` |
| `site_potentials(result, *, ax=None)` | the potential around a [charged defect](../../properties/charged-defects.md) at each atom against the distance, that of point charges and the difference, whose mean beyond the dashed line aligns the cell |
| `formation_energies(result, *, ax=None, **options)` | the formation energy of a defect against the Fermi level: a thin line for each charge, a thick one along the stable charges with a point at each transition; `options` go to its `ax.plot` |
| `huang_rhys_factors(result, *, ax=None, smearing=0.006, **options)` | the coupling of an optical transition of a [defect](../../properties/luminescence.md) to the phonons: the spectral function against the phonon energy, each mode a Gaussian of `smearing` eV, and a bar for the factor of each mode, on the axis at the right; `options` go to its `ax.plot` |
| `lineshape(result, *, ax=None, **options)` | a luminescence or absorption band of a defect against the photon energy; `options` go to `ax.plot`, such as `label` |
| `configuration_coordinate(result, *, ax=None)` | the energies of the two states of a defect along the path between their structures, the points given and the curves fitted |
| `structure_counts(result, *, ax=None)` | the atoms of each structure type, in its color |
| `band_structure(result, *, ax=None, color=None)` | phonon frequencies along a path, the special points marked; a color for each branch, or one for all |
| `phonon_dos(result, *, ax=None, projected=False)` | a phonon density of states, frequencies upward to stand beside a band structure, and that of each atom of the cell |
| `electronic_bands(result, *, ax=None, color=None)` | the energies of the electrons along a path relative to the Fermi level, the special points marked; with spin, up solid and down dashed |
| `unfolded_bands(result, *, ax=None, color=None, size=4.0)` | the bands of a supercell unfolded onto the path of a primitive cell, each state a dot of area `size` times its spectral weight, those below 1 % left out; with spin, up and down in two colors |
| `electronic_dos(result, *, ax=None)` | an electronic density of states, energies upward to stand beside a band structure; with spin, up to the right and down to the left |
| `elastic_surface(result, quantity="young_modulus", *, ax=None, extreme=None, points=60, colormap="viridis")` | the `"young_modulus"`, `"linear_compressibility"`, `"shear_modulus"` or `"poisson_ratio"` of [elastic constants](../../properties/elastic-constants.md#along-directions) along every direction, as a surface as far from the origin along each direction as the size of the value there, in the color of the value, unshaded so that the colors read on the color bar; the shear modulus and the Poisson ratio take a second direction across the first, and `extreme`, `"min"` or `"max"`, draws their smallest or largest value over it; `points` directions from the z axis to its opposite, twice as many around it; `ax` must be in 3D, made with `projection="3d"` |
| `elastic_section(result, quantity="young_modulus", normal=(0, 0, 1), *, ax=None, extreme=None, points=360, color=None, label=None)` | the same along the directions of the plane normal to `normal`, as a curve, dashed where the value is negative; the axes of the plot are the axis of the box most nearly in the plane, laid into it, and the direction across it in the plane, named by their indices | 

Each plot draws on `ax`, by default a new figure, and returns the axes. A curve of
`rdf`, `structure_factor`, `bond_angles` or `msd` of 30 points or fewer, such as the
MSD of a few frames, shows its points as dots on the line.

## Results

`STYLE` follows the artwork guides of Nature: sans-serif text of 5 to 7
points, lines of 0.5 to 1 point, no top and right spines, fonts embedded as
TrueType. `COLORS` are those of Okabe and Ito, safe for color blindness.
`MM`, `SINGLE` and `DOUBLE` give millimetres and the widths of the columns
in inches.

## Errors

`style` raises `InvalidParameter` for a `font_size` or `line_width` that is not
positive, no colors, and a color or a setting that matplotlib does not know, with
matplotlib's message. `van_hove` raises it for an `element` without atoms. `dynamic_structure_factor` raises `InvalidParameter` for
another `quantity`, one that was not computed, or another `unit`. `figure` raises it for a width that is neither single,
double nor a positive number, `parity` for values of different sizes,
`scatter` for a column of several components or `max_points` below 1, and
`warren_cowley` without a `shell` that exists for parameters of several shells,
or with one for parameters of one shell. `elastic_surface` and `elastic_section`
raise it for another `quantity`, a shear modulus or Poisson ratio without `extreme` or
another quantity with one, and `points` below 3; `elastic_surface` for a colormap that
matplotlib does not know or axes not in 3D, and `elastic_section` for a `normal` of
another shape, zero or not finite.
