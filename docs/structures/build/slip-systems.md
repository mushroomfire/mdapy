# Surfaces and slip systems

To study a surface or a slip plane, build a crystal whose z axis is normal to that plane.
[`orientation`](crystals.md#parameters) of `build_crystal` sets the crystal directions
along x, y and z. For slip, x is along the slip direction. The tables on this page give
the orientations for the common surfaces and slip systems. Each is a right-handed triple.
Except for the pyramidal systems, the three directions are orthogonal
($\mathbf z = \mathbf x \times \mathbf y$).

The example computes the energy of a surface of copper with `surface_energy`, and the
energy of slip along x with `stacking_fault_energy`, which moves the upper half of the
crystal over the lower half:

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import stacking_fault_energy, surface_energy

copper = EAM.zhou(["Cu"])
# the (111) plane of fcc copper, x along the partial slip direction [11-2]
orientation = [(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
cell = build_crystal("fcc", 3.615, elements="Cu", orientation=orientation)
period = cell.box.matrix[0, 0]  # the whole slip vector along x: a sqrt(6) / 2

crystal = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=orientation, repeat=(1, 4, 5)
)
surface_energy(crystal, copper).energy  # J/m², the (111) surface
curve = stacking_fault_energy(crystal, copper, [period, 0, 0], points=25)
curve.energy[8]  # J/m², the intrinsic stacking fault at a third: 1/6 [11-2]
```

**Slip vector.** Along x, `build_crystal` makes the box as long as the shortest period of
the crystal in that direction. The length of the box of one cell, `cell.box.matrix[0, 0]`,
is therefore the slip vector that leads from one perfect stacking to the next.

**Size.** Repeat the cell along z until the surfaces or the faults no longer influence
each other, which takes about 20 Å. In the plane, one period is enough for a flat surface
or a flat fault.

## Common surfaces

| Crystal | Surface | x | y | z |
|---|---|---|---|---|
| fcc, diamond | (100) | [100] | [010] | [001] |
| fcc, diamond | (110) | [001] | [1-10] | [110] |
| fcc, diamond | (111) | [1-10] | [11-2] | [111] |
| bcc | (100) | [100] | [010] | [001] |
| bcc | (110) | [001] | [1-10] | [110] |
| bcc | (112) | [11-1] | [-110] | [112] |
| hcp | basal (0001) | [10-10] | [-12-10] | [0001] |
| hcp | prismatic (10-10) | [-12-10] | [0001] | [10-10] |

The directions of hexagonal crystals have four Miller–Bravais indices.

The next example computes the surface energies of copper and iron with the EAM potentials
of Zhou et al. and draws the surfaces of copper from above:

```python
import numpy as np
from mdapy.visualization import render, write_png

iron = EAM.zhou(["Fe"])
surfaces = {
    ("fcc", "(100)"): [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    ("fcc", "(110)"): [(0, 0, 1), (1, -1, 0), (1, 1, 0)],
    ("fcc", "(111)"): [(1, -1, 0), (1, 1, -2), (1, 1, 1)],
    ("bcc", "(100)"): [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    ("bcc", "(110)"): [(0, 0, 1), (1, -1, 0), (1, 1, 0)],
    ("bcc", "(112)"): [(1, 1, -1), (-1, 1, 0), (1, 1, 2)],
}
energies, pictures = {}, []
for (kind, plane), orientation in surfaces.items():
    element, a, potential = (
        ("Cu", 3.615, copper) if kind == "fcc" else ("Fe", 2.865, iron)
    )
    cell = build_crystal(kind, a, elements=element, orientation=orientation)
    # at least 8 x 8 Å across and 24 Å thick
    repeat = np.ceil([8, 8, 24] / cell.box.matrix.diagonal()).astype(int)
    crystal = build_crystal(
        kind, a, elements=element, orientation=orientation, repeat=repeat
    )
    energies[kind, plane] = surface_energy(crystal, potential).energy
    if kind == "fcc":
        top = crystal["positions.z"]
        pictures.append(
            render(crystal, color=top, view="top", box=False, width=400, height=400)
        )
energies  # J/m²: fcc (111) 1.50 < (100) 1.56 < (110) 1.74; bcc (110) 1.43 < (100), (112) 1.69
write_png("images/surfaces.png", np.hstack(pictures))
```

![The (100), (110) and (111) surfaces of copper](images/surfaces.png)

*The (100), (110) and (111) surfaces of fcc copper seen from above. The atoms are colored
by height, and the top layer is yellow. It forms a square, a rectangular and a triangular
lattice. The (111) surface is the most closely packed and has the lowest energy.*

## Common slip systems

With $a$ and $c$ the lattice constants of the crystal:

| Crystal | Slip system | x (slip) | y | z (normal) | Whole slip vector |
|---|---|---|---|---|---|
| fcc | {111}<110>, full dislocations | [1-10] | [11-2] | [111] | $a/\sqrt2$ |
| fcc | {111}<112>, Shockley partials | [11-2] | [-110] | [111] | $a\sqrt6/2$, the partial $a/\sqrt6$ at a third |
| bcc | {110}<111> | [111] | [11-2] | [-110] | $a\sqrt3/2$ |
| bcc | {112}<111> | [111] | [1-10] | [11-2] | $a\sqrt3/2$; slip in the two opposite directions is not equivalent, and one of them is the twinning direction |
| hcp | basal (0001)<10-10>, partials | [10-10] | [-12-10] | [0001] | $\sqrt3 a$, the partial at a third |
| hcp | basal (0001)<11-20>, $\langle a\rangle$ | [2-1-10] | [01-10] | [0001] | $a$ |
| hcp | prismatic {10-10}<11-20>, $\langle a\rangle$ | [-12-10] | [0001] | [10-10] | $a$ |
| hcp | pyramidal I {10-11}<11-20>, $\langle a\rangle$ | [-12-10] | [-1012] | [0001] | $a$ |
| hcp | pyramidal I {10-11}<11-23>, $\langle c+a\rangle$ | [-1-123] | [-12-10] | [0001] | $\sqrt{a^2 + c^2}$ |
| hcp | pyramidal II {11-22}<11-23>, $\langle c+a\rangle$ | [-1-123] | [1-100] | [0001] | $\sqrt{a^2 + c^2}$ |
| diamond | {111}<110>, shuffle or glide set | [1-10] | [11-2] | [111] | $a/\sqrt2$ |
| diamond | {111}<112>, glide set | [11-2] | [-110] | [111] | $a\sqrt6/2$ |

In the pyramidal systems, the box is not orthogonal. The third direction, [0001], is not
normal to the pyramidal plane, because no short lattice vector is. Hexagonal crystals
allow such a box (see [Crystals](crystals.md#parameters)). The plane of the fault is still
normal to z, as `stacking_fault_energy` needs.

The spacing of the prismatic and pyramidal I planes alternates between narrow and wide, as
in diamond below. With the boxes used here, the fault lies in the middle of the box in a
wide gap, where slip is easiest.

The next example computes the generalized stacking fault energy of these slip systems with
the EAM potentials of Zhou et al. For magnesium it uses $a$ = 3.20 Å and $c$ = 5.20 Å, the
minimum of the energy with this potential:

```python
from mdapy.visualization import plot

magnesium = EAM.zhou(["Mg"])
mg = ("hcp", 3.20, {"elements": "Mg", "c": 5.20}, magnesium)
# the crystal, its potential, and the x, y and z of each slip system
systems = {
    "fcc Cu": ("fcc", 3.615, {"elements": "Cu"}, copper, {
        "{111}<112>": [(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
        "{111}<110>": [(1, -1, 0), (1, 1, -2), (1, 1, 1)],
    }),
    "bcc Fe": ("bcc", 2.865, {"elements": "Fe"}, iron, {
        "{110}<111>": [(1, 1, 1), (1, 1, -2), (-1, 1, 0)],
        "{112}<111>": [(1, 1, 1), (1, -1, 0), (1, 1, -2)],
    }),
    "hcp Mg, basal and prismatic": (*mg, {
        "basal <10-10>": [(1, 0, -1, 0), (-1, 2, -1, 0), (0, 0, 0, 1)],
        "basal <a>": [(2, -1, -1, 0), (0, 1, -1, 0), (0, 0, 0, 1)],
        "prismatic <a>": [(-1, 2, -1, 0), (0, 0, 0, 1), (1, 0, -1, 0)],
    }),
    "hcp Mg, pyramidal": (*mg, {
        "pyramidal I <a>": [(-1, 2, -1, 0), (-1, 0, 1, 2), (0, 0, 0, 1)],
        "pyramidal I <c+a>": [(-1, -1, 2, 3), (-1, 2, -1, 0), (0, 0, 0, 1)],
        "pyramidal II <c+a>": [(-1, -1, 2, 3), (1, -1, 0, 0), (0, 0, 0, 1)],
    }),
}  # fmt: skip
with plot.style():
    fig, axes = plot.figure("double", 110, nrows=2, ncols=2, sharex=True, sharey=True)
    for ax, (name, (kind, a, options, potential, paths)) in zip(
        axes.flat, systems.items()
    ):
        for label, orientation in paths.items():
            cell = build_crystal(kind, a, orientation=orientation, **options).box.matrix
            # about 8 Å across the plane and 30 Å along its normal
            across = max(1, int(np.ceil(8 / np.linalg.norm(cell[1]))))
            repeat = (1, across, int(np.ceil(30 / cell[2, 2])))
            crystal = build_crystal(
                kind, a, orientation=orientation, repeat=repeat, **options
            )
            curve = stacking_fault_energy(
                crystal, potential, [cell[0, 0], 0, 0], points=25
            )
            plot.stacking_fault(curve, ax=ax, label=label)
        ax.set_title(name)
        ax.legend()
        ax.label_outer()
    plot.save(fig, "images/slip-systems", formats=("png",))
```

![Generalized stacking fault energies](images/slip-systems.png)

*Generalized stacking fault energies along the slip vectors. Top left, copper: the path of
the partials has a local minimum at a third, the intrinsic stacking fault, and a lower
barrier than the whole <110> vector. This is why dislocations in fcc metals split. Top
right, iron: the {112} curve is not symmetric about one half, because slip in the twinning
direction costs less than slip in the opposite direction. Bottom left, magnesium: on the
basal plane, the path along <10-10> reaches the stacking fault at a third over a barrier
of 60 mJ/m², a third of the barrier of the straight path along $\langle a\rangle$. The
prismatic plane has a single barrier. Bottom right, magnesium: of the slip vectors on the
pyramidal planes, only $\langle c+a\rangle$ strains the crystal along c. Slip along
$\langle a\rangle$ on pyramidal I has a single barrier of 230 mJ/m². Slip along
$\langle c+a\rangle$ on pyramidal I and II first reaches a plateau at about 200 mJ/m² and
then higher barriers.*

## Shuffle and glide planes of diamond

The spacing of the (111) planes of diamond and silicon alternates: the narrow gaps are a
third of the wide ones. A fault can therefore lie in two places:

- **Shuffle set.** The fault lies in a wide gap and cuts one bond per atom.
- **Glide set.** The fault lies in a narrow gap and cuts three bonds per atom.

To choose between them, set `height` of `stacking_fault_energy`, the fractional height of
the fault in the box, to the middle of a wide or a narrow gap. The example uses silicon
with the Stillinger–Weber potential and writes its parameter file in the format of LAMMPS:

```python
from pathlib import Path

from mdapy.calculators import StillingerWeber

Path("Si.sw").write_text(
    "Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 0.6022245584 "
    "4.0 0.0 0.0\n"
)
silicon = StillingerWeber("Si.sw")
a = 5.431
partial = [(1, 1, -2), (-1, 1, 0), (1, 1, 1)]  # x along <112>, y along <110>
crystal = build_crystal(
    "diamond", a, elements="Si", orientation=partial, repeat=(1, 2, 4)
)

# the gaps between the planes of atoms, and the middle of a wide and of a narrow one
side = crystal.box.matrix[2, 2]
planes = np.unique(np.round(crystal["positions.z"] % side, 4))
gaps = np.diff(np.append(planes, planes[0] + side))
middles = (planes + gaps / 2) / side
wide = gaps > gaps.mean()
heights = {
    "shuffle": min(middles[wide], key=lambda h: abs(h - 0.5)),
    "glide": min(middles[~wide], key=lambda h: abs(h - 0.5)),
}
vectors = {"<110>": [0, a / np.sqrt(2), 0], "<112>": [a * np.sqrt(6) / 2, 0, 0]}

with plot.style():
    fig, ax = plot.figure("single")
    for name, height in heights.items():
        for path, vector in vectors.items():
            curve = stacking_fault_energy(
                crystal, silicon, vector, points=25, height=height
            )
            plot.stacking_fault(curve, ax=ax, label=f"{name} {path}")
    ax.set_yscale("symlog", linthresh=100)
    ax.set_ylim(0, None)
    ax.legend(loc="lower left", bbox_to_anchor=(0.4, 0.02))
    plot.save(fig, "images/shuffle-glide", formats=("png",))
```

![Shuffle and glide planes of silicon](images/shuffle-glide.png)

*Generalized stacking fault energies of silicon on the shuffle and glide sets. Slip along
<110> has a barrier of about 0.9 J/m² on the shuffle set and of nearly 7 J/m² on the glide
set. Along <112>, the glide set has its intrinsic stacking fault at a third. This fault
costs no energy with this potential, which has no interaction beyond the nearest
neighbors. In silicon, partial dislocations move on the glide set and perfect dislocations
on the shuffle set.*

## See also

- [Crystals](crystals.md) describes `orientation`.
- [Point defects, stacking faults and surfaces](defects.md) describes `slip` and
  `add_vacuum`.
- [Defect energies](../../properties/defect-energies.md) describes `surface_energy` and
  `stacking_fault_energy`.
- [Dislocations](dislocations.md) builds dislocations on these slip systems.
