# A polycrystal of graphene

A polycrystal of a two-dimensional material is a columnar polycrystal one layer thick.
This page builds four grains of graphene with
[`build_polycrystal`](../structures/build/polycrystals.md) and relaxes the atoms at the
boundaries with a potential. The rings of the sheet then show where the boundaries are.

## The grains

The unit needs an orthogonal box. For graphene, x and y lie along two directions in the
plane, and there is vacuum along z. The box of the polycrystal is no longer than the unit
along z, so every grain spans it and turns only about z. With a `min_distance` of 1.2 Å,
atoms of neighboring grains that are much closer than a bond are removed:

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal

sheet = build_crystal(
    "graphene",
    2.46,
    c=10.0,
    elements="C",
    orientation=[(1, -1, 0, 0), (1, 1, -2, 0), (0, 0, 0, 1)],
)
flakes = build_polycrystal(
    sheet, mp.Box([80.0, 80.0, 1.0]), 4, min_distance=1.2, seed=4
)
flakes.box.lengths  # 80, 80 and 10 Å
```

You can do the same with a unit of two kinds of atoms, such as boron nitride with
`elements=["B", "N"]`.

## The boundaries settle

Next, minimize the energy and run a short simulation at 300 K, so that atoms at the
boundaries form bonds where they can reach each other. The potential is a
[NEP](../simulation/potentials/nep.md) model of carbon, trained with TorchNEP on the
GAP-2017 data. With `barostat="xy"`, the box follows the sheet in its plane.

!!! note "Cite the model and the data"

    The model comes from [Wu et al. (2026),
    TorchNEP](../reference/references.md#wu2026torchnep), trained on the data of [Deringer
    and Csányi (2017)](../reference/references.md#deringer2017). Cite both when you use
    it.

<!-- files: carbon -->

Download the model [`nep.txt`](carbon/nep.txt) into the working directory. It is a copy of
`carbon/nep_torchnep.txt` of the [TorchNEP
models](https://github.com/mushroomfire/TorchNEP_models).

```python
from mdapy.calculators import NEP
from mdapy.simulation import MolecularDynamics, minimize

carbon = NEP("nep.txt")
minimized = minimize(flakes, carbon, max_force=0.05, max_steps=2000).system
with MolecularDynamics(minimized, carbon, timestep=0.0005) as md:
    md.velocities(600, seed=1)
    md.run(6000, ensemble="npt", temperature=300.0, pressure=0.0, barostat="xy")
    settled = md.system
```

## The rings show the boundaries

[Ring statistics](../analysis/rings.md) finds hexagons inside the grains and other rings
along the boundaries. It searches for rings of up to `max_size` atoms, here 20. Larger
rings are not found and would stay white in the picture:

```python
from mdapy.analysis import RingStatistics
from mdapy.visualization import render, write_png

rings = RingStatistics(20, cutoff=1.8).compute(settled)
rings.counts[6] / rings.counts.sum()  # about 0.91 of the rings are hexagons
mesh, ring = rings.polygons(settled)
colors = {
    3: (0.30, 0.69, 0.29),
    4: (0.65, 0.85, 0.33),
    5: (1.00, 0.85, 0.18),
    6: (0.90, 0.90, 0.90),
    7: (0.45, 0.62, 0.94),
    8: (0.97, 0.51, 0.47),
    9: (0.60, 0.31, 0.64),
    10: (0.20, 0.20, 0.20),  # the larger rings too
}
sizes = np.minimum(rings.sizes, 10)
top = {"view": "top", "box": False, "width": 1100, "height": 800, "bonds": 1.8}
by_grain = render(
    settled,
    color="grain",
    colormap="labels",
    representation="ball_and_stick",
    legend=True,
    **top,
)
by_ring = render(
    settled,
    radius=0.3,
    style="flat",
    mesh=mesh,
    mesh_color=np.array([colors[size] for size in sizes[ring]]),
    legend={
        f"{size}{'+' if size == 10 else ''} atoms": colors[size]
        for size in np.unique(sizes)
    },
    **top,
)
write_png("images/graphene-polycrystal.png", np.hstack([by_grain, by_ring]))
```

![Grains of graphene](images/graphene-polycrystal.png)

*Four grains of graphene, turned about the normal of the sheet, after 3 ps at 300 K. Left:
the atoms by grain. The grains stay whole. Right: the rings, by their number of atoms;
rings of 10 or more would share one color. Along the boundaries, there are pentagons,
heptagons and other rings of four to nine atoms. With this potential, the boundaries
closed completely and left no larger ring.*

For the elastic constants and phonons of a perfect sheet, see
[Sheets](../properties/sheets.md).

## See also

- [Polycrystals and twins](../structures/build/polycrystals.md) and [Graphene on grain
  boundaries](../structures/build/graphene.md).
- [NEP](../simulation/potentials/nep.md), [Energy minimization](../simulation/minimize.md)
  and [Running molecular dynamics](../simulation/running.md).
- [Ring statistics](../analysis/rings.md) and
  [Rendering](../analysis/visualization/rendering.md).

Next: [A molecular polycrystal](molecular-polycrystal.md).
