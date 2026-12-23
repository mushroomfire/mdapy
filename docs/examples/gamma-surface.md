# Gamma surfaces

The [stacking fault energy](../properties/defect-energies.md) follows one slip
direction. The gamma surface gives the energy of every slip vector in the plane, as a map:
its valleys show how a dislocation dissociates and which paths slip takes. This page
computes it for copper on {111} and for tungsten on {110}, with the EAM potentials of Zhou
et al.

## The crystals

Each crystal has z normal to the plane and x and y along two directions of it, so the box
repeats the map along x and y. Free surfaces along z let the fault expand along its normal:
in a box periodic along z whose height stays fixed, the crystal is squeezed by the fault,
and the energy falls slowly with the number of layers.

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import EAM


def slab(structure, a, element, orientation):
    crystal = build_crystal(
        structure, a, elements=element, orientation=orientation, repeat=(1, 1, 4)
    )
    return crystal.with_box(mp.Box(crystal.box.matrix, pbc=(True, True, False)))


copper = slab("fcc", 3.615, "Cu", [(1, 1, -2), (-1, 1, 0), (1, 1, 1)])
tungsten = slab("bcc", 3.165, "W", [(1, -1, 0), (0, 0, 1), (1, 1, 0)])
```

## The map

[`gamma_surface`](../properties/defect-energies.md) moves the upper half of the crystal by
each slip vector over one period of the box, relaxes the atoms along the normal of the plane
only, as `stacking_fault_energy` does, and gives the energy above that of the crystal without
slip, per area of the plane:

```python
from mdapy.properties.defects import gamma_surface

fcc = gamma_surface(copper, EAM.zhou(["Cu"]), (36, 18))
bcc = gamma_surface(tungsten, EAM.zhou(["W"]), (24, 16))
```

## What it shows

```python
from mdapy.visualization import plot

lx, ly = copper.box.lengths[:2]
wx, wy = tungsten.box.lengths[:2]
with plot.style():
    fig, axes = plot.figure("double", ncols=2)
    for ax, surface, title in zip(axes, (fcc, bcc), ("Cu {111}", "W {110}")):
        # between its points the result gives the energy of any slip, by at()
        x = np.linspace(0.0, surface.vectors[0, 0], 145)
        y = np.linspace(0.0, surface.vectors[1, 1], 97)
        slips = np.stack([*np.meshgrid(x, y), np.zeros((97, 145))], axis=-1)
        shown = ax.pcolormesh(
            x, y, surface.at(slips), cmap="viridis", shading="gouraud", rasterized=True
        )
        ax.set_title(title)
        fig.colorbar(shown, ax=ax, label="γ (J/m²)")
    axes[0].set(xlabel="along [11-2] (Å)", ylabel="along [-110] (Å)")
    axes[1].set(xlabel="along [1-10] (Å)", ylabel="along [001] (Å)")
    # the two places of the intrinsic stacking fault in the cell
    axes[0].plot(
        [lx / 3, 5 * lx / 6], [0.0, ly / 2], "o", color="white", ms=4, clip_on=False
    )
    axes[0].annotate(
        "ISF", (5 * lx / 6, ly / 2), (5 * lx / 6 - 0.15, ly / 2 + 0.2), color="white"
    )
    # the Burgers vector a/2 <111>, across the middle of the cell
    axes[1].plot([0.0, wx / 2], [0.0, wy / 2], "--", color="white", lw=1)
    axes[1].annotate("b", (wx / 2, wy / 2), (wx / 2 + 0.1, wy / 2), color="white")
    plot.save(fig, "images/gamma-surface", formats=("png",))

(
    fcc.energy[12, 0],
    fcc.energy[6, 0],
)  # 0.0225 and 0.111 J/m²: the fault, and the way to it
(
    bcc.energy[6, 4],
    bcc.energy.max(),
)  # 1.73 at the middle of b; 3.57 J/m², atoms over atoms
```

![Gamma surfaces of copper and tungsten](images/gamma-surface.png)

*Left: copper on {111}. The deep valleys are the lattice vectors, and between them lie the
shallow minima of the intrinsic stacking fault at a/6 <11-2>, so a dislocation splits into
two partials. Right: tungsten on {110}. Along the Burgers vector a/2 <111> the energy rises
to one maximum at its middle, with no minimum on the way: no stable stacking fault, and no
splitting.*

Moving by a lattice vector brings the crystal back onto itself, so the energy is zero there,
and the map has the symmetry of the plane: on {111} the two sites of the fault have the same
energy, and each map is its own mirror image.

## See also

- [Peierls–Nabarro model](../properties/peierls-nabarro.md), which makes dislocation cores
  of these maps.
- [Defect energies](../properties/defect-energies.md) and
  [Point defects, stacking faults and surfaces](../structures/build/defects.md).
- [EAM](../simulation/potentials/eam.md) and
  [Energy minimization](../simulation/minimize.md).
- [Plots](../analysis/visualization/plots.md).

Next: [Peierls stress of a screw dislocation in iron](peierls-stress.md).
