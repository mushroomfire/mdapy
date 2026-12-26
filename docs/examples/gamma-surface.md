# Gamma surfaces

The [stacking fault energy](../properties/defect-energies.md) is computed along one slip
direction. The gamma surface is a map of this energy for every slip vector in the plane.
Its valleys show how a dislocation dissociates and which paths slip takes. This page
computes the gamma surface of copper on {111} and of tungsten on {110}, with the EAM
potentials of Zhou et al.

## The crystals

In each crystal, z is normal to the slip plane, and x and y are along two directions of
the plane. The map then repeats with the box along x and y. The crystals have free
surfaces along z, so that they can expand at the fault. In a box that is periodic along z
and keeps its height, the fault would squeeze the rest of the crystal, and the energy
would converge only slowly with the number of layers.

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
each slip vector over one period of the box. As in `stacking_fault_energy`, the atoms
relax only along the normal of the plane. The result is the energy above that of the
crystal without slip, per area of the plane:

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

*The gamma surfaces of copper on {111} (left) and of tungsten on {110} (right). The white
points mark the intrinsic stacking fault, and the dashed line is the Burgers vector a/2
<111>.*

In copper, the energy is zero at the lattice vectors. Between them are the shallow minima
of the intrinsic stacking fault, at a/6 <11-2>. A dislocation can therefore split into two
partials. In tungsten, the energy along the Burgers vector a/2 <111> rises to a single
maximum in the middle, with no minimum on the way. There is no stable stacking fault, and
the dislocation does not split.

A shift by a lattice vector brings the crystal back onto itself, so the energy is zero
there. The map also has the symmetry of the plane: on {111}, the two sites of the fault in
the cell have the same energy, and each map is its own mirror image.

## See also

- [Peierls–Nabarro model](../properties/peierls-nabarro.md), which computes dislocation
  cores from these maps.
- [Defect energies](../properties/defect-energies.md) and [Point defects, stacking faults
  and surfaces](../structures/build/defects.md).
- [EAM](../simulation/potentials/eam.md) and [Energy
  minimization](../simulation/minimize.md).
- [Plots](../analysis/visualization/plots.md).

Next: [Peierls stress of a screw dislocation in iron](peierls-stress.md).
