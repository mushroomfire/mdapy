# Vibrations and magnetic structures

A frequency does not tell which atoms move and in which direction, and a list of moments
does not show the order they form. This page draws both, with the
[pictures](rendering.md), [movies](movies.md) and [plots](plots.md) of MDAPY. The
vibrations are the modes of [`phonons`](../../properties/phonons.md). The moments come from
any calculation or simulation, or from a formula.

## The direction of a vibration

`displace` returns a supercell with its atoms displaced along a mode. Its column
`displacement` tells how far each atom is from its place, and `render` draws this column as
arrows. If you make the displacement small and the arrows long, the atoms stay on their
places in the picture. This example draws a transverse and a longitudinal wave in copper,
both eight cells long:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons
from mdapy.simulation import minimize
from mdapy.visualization import render, write_png

eam = EAM.zhou(["Cu"])
copper = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), eam, cell="isotropic"
).system
a = copper.box.matrix[0, 0]  # Å
vibrations = phonons(copper, eam)

q = [1 / 8, 0, 0]  # a wave along x that repeats after eight cells
vibrations.frequencies(q)[:3]  # THz: 1.0, 1.0, 1.5
arrows = dict(vectors="displacement", vector_radius=0.15, vector_color="#015ba6")
pictures = []
for mode in (0, 2):
    wave = vibrations.displace(q, mode, 0.05, supercell=(8, 2, 1))  # 0.05 Å
    pictures.append(
        render(
            wave,
            atoms=wave["positions.z"] < 1,  # one layer
            radius=0.5,
            vector_scale=30,
            **arrows,
            view="top",
            box=False,
            focus=(3.75 * a, 0.75 * a, 0),
            span=2.4 * a,
            width=1000,
            height=280,
        )
    )
write_png("images/mode-arrows.png", np.vstack(pictures))
```

![A transverse and a longitudinal wave in a layer of copper atoms](images/mode-arrows.png)

*A layer of copper atoms with their displacements in two waves along x, to the right. In the
transverse wave at the top, the atoms move across the wave. In the longitudinal wave below,
they move along it, so they come closer together in some places and farther apart in others.*

The arrows show the atoms at one instant. With another `phase`, `displace` returns another
instant of the vibration.

## A movie of a wave

If `phase` goes through 2π, the atoms go through one period of the vibration. A movie of one
period therefore has no visible end when it repeats. This example shows a wave along the surface
of copper. The atoms do not move on straight lines there but on ellipses, which `lines` draws
from the positions in all frames:

```python
from mdapy.build import add_vacuum

slab = add_vacuum(build_crystal("fcc", a, elements="Cu", repeat=(1, 1, 7)), 12.0)
slab = minimize(slab, eam, max_force=1e-5).system
surface = phonons(slab, eam, supercell=(4, 4, 1))

count = 20  # frames
frames = [
    surface.displace(
        [1 / 4, 0, 0], 0, 0.6, phase=-2 * np.pi * k / count, supercell=(4, 1, 1)
    )
    for k in range(count)
]
paths = np.stack([frame["positions"] for frame in [*frames, frames[0]]], axis=1)
top = slab["positions.z"].max()
upper = np.tile(slab["positions.z"] > top - 1.7 * a, 4)  # four layers in each cell
pictures = [
    render(
        frame,
        atoms=upper,
        radius=0.42,
        lines=paths[upper],
        line_radius=0.05,
        line_color="#015ba6",
        view="front",
        box=False,
        focus=(1.75 * a, 0, top - 0.75 * a),
        span=2.2 * a,
        width=560,
        height=286,
    )
    for frame in frames
]
```

<!-- skip-test -->
```python
from mdapy.visualization import write_movie

write_movie("images/surface-wave.gif", pictures, fps=20)
```

![Atoms below a surface of copper that move on ellipses while a wave runs to the right](images/surface-wave.gif)

*A wave that runs to the right along the (001) surface of copper, and the paths of the atoms
in the four upper layers. The atoms at the surface go around their ellipses counterclockwise, so
at the top they move against the wave, as in a Rayleigh wave. In the second layer they move up
and down, and in the third they go around the other way.*

**Direction of the wave.** The wave runs along **q** when `phase` falls from 0 to −2π, as in
the example, and against **q** when it rises.

**GIF or MP4.** `write_movie` chooses the format by the name of the file. A GIF repeats by
itself on a web page or in a presentation. For long movies an MP4 is much smaller.

## Bands colored by what moves

With `parts=True`, `band_structure` also finds [what moves in each
mode](../../properties/phonons.md#mode-parts), and `plot.band_structure` colors the bands by
it. This example shows the phonons of the ordered alloy Cu<sub>3</sub>Au twice:

```python
from mdapy.visualization import plot

alloys = EAM.zhou(["Cu", "Au"])
ordered = build_crystal("l1_2", 3.75, elements=["Cu", "Au"])  # Cu3Au
ordered = minimize(ordered, alloys, cell="isotropic").system
bands = phonons(ordered, alloys).band_structure("sc", parts=True)

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    plot.band_structure(bands, ax=left, color_by="Au")
    plot.band_structure(bands, ax=right, color_by="longitudinal")
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    plot.save(fig, "images/bands-by-parts", formats=("png",))
```

![Phonon bands of ordered copper-gold, colored by the part of gold and by the longitudinal part](images/bands-by-parts.png)

*Phonon bands of Cu<sub>3</sub>Au. a: The color is the part of the gold atoms in the kinetic
energy of the mode. The heavy gold atoms move mostly in the lower branches. Above 4 THz, most
of the energy is in the copper atoms. b: The color is the longitudinal part, 1 for atoms that move along the wave
vector and 0 for atoms that move across it. From Γ to X, Γ to M and Γ to R, the steepest of the
three branches that start at zero is the longitudinal one.*

## Localized modes { #localized-modes }

In a perfect crystal every mode spreads over all cells. Around a defect or in a glass, some
modes move only a few atoms. The participation ratio finds them. It is 1 when all atoms of
the cell have the same part in the mode and 1/n when a single one of the n atoms moves. For
such a cell, the modes at Γ are enough.

This example puts an extra atom into copper. It shares the site of another atom, and the two
form a dumbbell:

```python
from mdapy.build import add_interstitials, add_vacancies

crystal = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
site = np.full(3, 2 * a)
shared = int(np.argmin(np.linalg.norm(crystal["positions"] - site, axis=1)))
dumbbell = add_interstitials(
    add_vacancies(crystal, atoms=[shared]),
    "Cu",
    positions=[site - [0, 0, 1.1], site + [0, 0, 1.1]],
)
dumbbell = minimize(dumbbell, eam, max_force=1e-6).system  # 257 atoms

gamma = [0, 0, 0]
local = phonons(dumbbell, eam, supercell=1)
parts = local.mode_parts(gamma)
ratio = parts.participation_ratio
chosen = [int(np.argmin(ratio)), 3]  # the most localized one, the lowest one

near = np.linalg.norm(dumbbell["positions"] - site, axis=1) < 4.5  # Å
pictures = []
for mode in chosen:
    moved = local.displace(gamma, mode, 0.05, phase=np.pi)
    pictures.append(
        render(
            moved,
            atoms=near,
            color=np.linalg.norm(moved["displacement"], axis=1),
            colormap="coolwarm",
            value_range=(-0.05, 0.05),  # white for atoms at rest
            radius=0.45,
            vector_scale=36,
            **arrows,
            view=(0.25, 1, -0.2),
            box=False,
            width=600,
            height=600,
        )
    )

with plot.style():
    fig, axes = plot.figure("double", 58, ncols=3)
    axes[0].plot(parts.frequencies, ratio, ".", ms=3)
    axes[0].plot(parts.frequencies[chosen], ratio[chosen], "o", mfc="none", color="C3")
    axes[0].set(xlabel="frequency (THz)", ylabel="participation ratio", ylim=(0, 1.05))
    for ax, picture, label in zip(axes[1:], pictures, "bc"):
        ax.imshow(picture)
        ax.axis("off")
        plot.panel_label(ax, label, x=0.0)
    plot.panel_label(axes[0], "a")
    plot.save(fig, "images/localized-modes", formats=("png",))
```

![The participation ratio of the modes of copper with an extra atom, and the atoms around it in two of the modes](images/localized-modes.png)

*a: Participation ratio of the modes of 257 copper atoms with one dumbbell. The two circles are
the modes of b and c. b: In the mode of the highest frequency, 10.9 THz, the two atoms of the
dumbbell move against each other. Only about three atoms take part. c: In the lowest mode above
zero, 0.9 THz, the dumbbell moves up and down along its axis as a whole.*

The three modes at 0 THz with a ratio of 1 move the whole crystal. The highest frequency of
perfect copper is 8.5 THz with this potential, so the modes above it cannot leave the dumbbell.

## Magnetic structures

`render` draws the moments in the column `magmoms` as arrows. Vectors, (N, 3), point in their
direction. Moments given as numbers, as in a collinear calculation, point along +z or −z. With
`vector_color="atom"`, an arrow has the color of its atom, for example by the sign of the
moment. This example sets up three orders by hand:

```python
import mdapy as mp
from mdapy.properties.magnetism import spiral_supercell

iron = build_crystal("bcc", 2.87, elements="Fe", repeat=(3, 2, 3))
parallel = iron.with_columns(magmoms=np.full(len(iron), 2.2))  # μB
opposite = iron.with_columns(magmoms=np.tile([2.2, -2.2], len(iron) // 2))
lattice = mp.Box([[2.8, 0, 0], [-1.4, 1.4 * np.sqrt(3), 0], [0, 0, 8]])
triangle = mp.System([[0.0, 0, 0]], lattice, elements=["Mn"])
triangle = spiral_supercell(
    triangle.with_columns(magmoms=[[2.2, 0, 0]]),
    [1 / 3, 1 / 3, 0],
    supercell=[[6, 0, 0], [3, 6, 0], [0, 0, 1]],
)

moments = dict(
    vectors="magmoms",
    vector_radius=0.15,
    vector_alignment="center",
    vector_color="atom",
)
size = dict(radius=0.32, width=400, height=400)
side = dict(color="magmoms", colormap="coolwarm", value_range=(-2.2, 2.2))
pictures = [
    render(parallel, **moments, **side, **size, view=(-0.3, 1, -0.25)),
    render(opposite, **moments, **side, **size, view=(-0.3, 1, -0.25)),
    render(
        triangle,
        **moments,
        **size,
        color="magmoms.x",
        colormap="coolwarm",
        view="top",
        box=False,
    ),
]
write_png("images/magnetic-orders.png", np.hstack(pictures))
```

![Moments of a ferromagnet, an antiferromagnet and a triangular lattice](images/magnetic-orders.png)

*Three magnetic orders. Left: A ferromagnet, with all moments along z. Middle: An
antiferromagnet with the two atoms of the bcc cell opposite to each other, red up and blue down.
Right: Moments on a triangular lattice at 120° to their neighbors, seen from above.*

The moments of a [`DFT`](../../dft/magnetism.md) calculation are in
`last["magnetic_moments"]`, so
`system.with_columns(magmoms=dft.last["magnetic_moments"])` prepares them for a picture. In
[spin-lattice MD](../../simulation/spin-lattice.md), the frames and `md.system` contain
`magmoms` already.

### Spin spirals { #spin-spirals }

In a [spin spiral](../../dft/spin-spirals.md), the moments turn from cell to cell. The DFT
needs only one cell for it, but a picture needs the whole wave. `spiral_supercell` repeats the
cell and turns the moments, with the same **q** and the same moments as `DFT(spin_spiral=q)`:

```python
atom = build_crystal("sc", 2.8, elements="Fe")
q = np.array([1 / 12, 0, 0])
camera = dict(view=(0, 1, -0.8), box=False, radius=0.32)
pictures = []
for moment in ([2.2, 0, 0], [1.2, 0, 1.85]):  # flat, and tilted toward z
    spiral = spiral_supercell(
        atom.with_columns(magmoms=[moment]), q, supercell=(12, 2, 1)
    )
    pictures.append(
        render(
            spiral,
            **moments,
            **camera,
            color="magmoms.x",
            focus=(5.5 * 2.8, 1.4, 0),
            span=6.5,
            width=1000,
            height=190,
        )
    )
write_png("images/spin-spirals.png", np.vstack(pictures))
```

![A flat and a conical spin spiral](images/spin-spirals.png)

*Two rows of atoms with the moments of a flat spiral, top, and of a cone, bottom, seen
obliquely from above. The wave runs along x, to the right, and the moments make a full turn
about z over twelve cells. The color is the component of the moments along x.*

### Spin waves { #spin-waves }

In a spin wave of a ferromagnet, every moment is tilted by the same angle and precesses about
the common direction, one after the other along the wave. At each instant this is a cone, so a
movie of `spiral_supercell` with a rising `phase` shows the spin wave:

```python
tilted = atom.with_columns(magmoms=[[1.1, 0, 1.9]])
count = 24  # frames
frames = [
    spiral_supercell(tilted, -q, phase=2 * np.pi * k / count, supercell=(12, 2, 1))
    for k in range(count)
]
tips = np.stack(
    [frame["positions"] + 0.5 * frame["magmoms"] for frame in [*frames, frames[0]]],
    axis=1,
)
pictures = [
    render(
        frame,
        **moments,
        **camera,
        color="magmoms.x",
        value_range=(-1.1, 1.1),
        lines=tips,
        line_radius=0.03,
        focus=(5.5 * 2.8, 1.4, 0.2),
        span=6.5,
        width=800,
        height=152,
    )
    for frame in frames
]
```

<!-- skip-test -->
```python
write_movie("images/spin-wave.gif", pictures, fps=20)
```

![Moments that precess about z while a spin wave runs to the right](images/spin-wave.gif)

*A spin wave that runs to the right through a ferromagnet with its moments along z. The tips of
the moments move on the gray circles, counterclockwise when seen from above, each a little later
than its neighbor on the left.*

**Direction and speed.** Moments that point along +z precess counterclockwise about it, so
`phase` rises with the time. The wave of the cone of **q** then runs against **q**. For a wave
along **q**, take −**q**, as in the example. One period takes h/E, where E is the energy of the
spin wave, such as that of [`Exchange.magnons`](../../dft/exchange.md#results). For E in meV this
is 4.136/E ps.

**What is not there.** `Exchange` describes ferromagnets with one magnetic atom in the cell, in
which all moments have the same tilt. With several magnetic atoms the tilts and phases differ
between the atoms, and MDAPY does not compute them. The cells of `spiral_supercell` may
contain any number of atoms, so you can give the moments of another calculation.

## Parameters

`spiral_supercell(system, q, *, phase=0.0, supercell=None)` returns a `System` with the moments of
a spiral:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the cell at the origin, with its moments as vectors in the column `magmoms`, (N, 3) |
| `q` | (3,) float64 | | | the wave vector in units of the reciprocal lattice vectors of the cell |
| `phase` | float64 | 0.0 | rad | an angle by which all moments are turned about z in addition |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | `None` | | how often to repeat the cell along its vectors, or an integer matrix. It must contain whole waves. By default MDAPY repeats the cell along each vector as few times as this needs, up to 24 |

The moments of the cell at the lattice vector **R** are those of `system`, turned about z by
2π **q** · **R** + `phase`, counterclockwise when seen from +z. The supercell contains the atoms
cell by cell, with all their columns. If the phase should follow the positions of several atoms
in the cell, turn their moments first, as the [DFT of spirals](../../dft/spin-spirals.md#parameters)
describes.

The parameters of the other functions are on their pages: [`displace`](../../properties/phonons.md#displaced-supercells),
[`mode_parts`](../../properties/phonons.md#mode-parts), [`render`](rendering.md#parameters),
[`write_movie`](movies.md#parameters) and [`plot.band_structure`](plots.md#parameters).

## Errors

`spiral_supercell` raises `InvalidParameter` when

- the system has no column `magmoms`, or its moments are numbers instead of vectors;
- `q` is not three finite numbers, or `phase` is not finite;
- the supercell does not contain whole waves, or no supercell of up to 24 cells along a vector
  does.
