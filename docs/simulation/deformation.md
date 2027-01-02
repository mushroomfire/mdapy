# Deformation

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix deform`</p>

To simulate a tensile, a compression or a shear test, use `Deform`. This
[control](controls.md) of [molecular dynamics](running.md) stretches, compresses or shears
the box at constant rates and carries the atoms with it.

The first example deforms copper at 300 K in three ways, each at 2 % per ps to a strain of
20 %. In uniaxial strain the box is stretched along x and its sides are held. In uniaxial
stress a barostat on y and z lets the sides move freely under zero stress. In the third run
the box is sheared in the xy plane.

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))  # 6912 atoms
copper = EAM.zhou(["Cu"])
rate = 0.02  # 1/ps

runs = {
    "uniaxial strain": {"ensemble": "nvt", "controls": Deform(xx=rate)},
    "uniaxial stress": {
        "ensemble": "npt",
        "pressure": 0.0,
        "barostat": "aniso",
        "controls": Deform(xx=rate),
    },
    "shear": {"ensemble": "nvt", "controls": Deform(xy=rate)},
}
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system  # at 300 K and no pressure, with its velocities

curves = {}
for name, options in runs.items():
    with MolecularDynamics(warm, copper, timestep=0.002) as md:
        md.run(5000, temperature=300, thermo=10, **options)
        pulled = md.thermo  # every 10 steps from the start of the run
    time = pulled["time"].to_numpy() - pulled["time"][0]
    curves[name] = (rate * time, np.stack(pulled["stress"].to_numpy()))
```

The second example stretches graphene to 30 % at the same rate, once along x, a zigzag
direction of its rings, and once along y, an armchair direction. The other direction is
held. It uses the [NEP model of
carbon](../examples/graphene-polycrystal.md#the-boundaries-settle) from the graphene
polycrystal: download [`nep.txt`](../examples/carbon/nep.txt) into the working directory.

<!-- files: ../examples/carbon -->

<!-- skip-test -->
```python
import mdapy
from mdapy.calculators import NEP
from mdapy.transform import orthogonal_cell, replicate

carbon = NEP("nep.txt")
cell = orthogonal_cell(build_crystal("graphene", 2.46, c=20.0, elements="C"))
sheet = replicate(cell, (20, 12, 1))  # 960 atoms, 4.9 nm by 5.1 nm
sheet = sheet.with_box(mdapy.Box(sheet.box.matrix, pbc=(True, True, False)))
with MolecularDynamics(sheet, carbon, timestep=0.0005) as md:
    md.velocities(300, seed=1)
    md.run(10000, ensemble="npt", temperature=300, pressure=0.0, barostat="xy")
    flat = md.system

pulls = {}
for name, deform in (
    ("zigzag, along x", Deform(xx=rate)),
    ("armchair, along y", Deform(yy=rate)),
):
    with MolecularDynamics(flat, carbon, timestep=0.0005) as md:
        md.run(30000, ensemble="nvt", temperature=300, thermo=20, controls=deform)
        pulled = md.thermo
    time = pulled["time"].to_numpy() - pulled["time"][0]
    # the stress of a sheet 3.35 Å thick, the spacing of the layers of graphite,
    # from the stress over the box with its vacuum, 20 Å high
    stress = np.stack(pulled["stress"].to_numpy())[:, :2] * flat.box.matrix[2, 2] / 3.35
    pulls[name] = (rate * time, stress)
```

The strain is the rate times the time since the run began. In each ps a length grows by the
rate times its length at the start, and the tilt xy grows by the rate times the length along
y.

The column `stress` of `thermo` is in the order xx, yy, zz, yz, xz, xy and positive under
tension. For a sheet it is computed with the volume of the box, [as in
LAMMPS](../properties/sheets.md#molecular-dynamics). Plot the curves; each point is the
stress at a single step, every 10 steps for copper and every 20 for graphene:

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b, c) = plot.figure("double", 60, nrows=1, ncols=3)
    for name in ("uniaxial strain", "uniaxial stress"):
        strain, stress = curves[name]
        a.plot(strain * 100, stress[:, 0], label=name, lw=0.8)
    strain, stress = curves["uniaxial stress"]
    a.plot(
        strain * 100,
        stress[:, 1:3].mean(axis=1),
        label="uniaxial stress, along y and z",
        lw=0.8,
    )
    a.set(xlabel="Strain along x (%)", ylabel="Stress (GPa)")
    a.legend()
    strain, stress = curves["shear"]
    b.plot(strain * 100, stress[:, 5], lw=0.8)
    b.set(xlabel="Shear strain xy (%)", ylabel="Shear stress xy (GPa)")
    for (name, (strain, stress)), k in zip(pulls.items(), (0, 1)):
        c.plot(strain * 100, stress[:, k], label=name, lw=0.8)
    c.set(xlabel="Strain (%)", ylabel="Stress of graphene (GPa)")
    c.legend()
    for ax, label in zip((a, b, c), "abc"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/deformation", formats=("png",))
```

![Stress against strain of copper stretched along x with its sides held or free and sheared in the xy plane, and of graphene stretched along a zigzag and an armchair direction](images/deformation.png)

*Stress against strain. a: Copper stretched along x, with its sides held (uniaxial strain)
or free (uniaxial stress). b: Copper sheared in the xy plane. c: Graphene stretched along
its zigzag and its armchair direction, for a thickness of 3.35 Å.*

**Uniaxial strain (a).** The stress along x rises by 134 GPa per unit strain over the first
percent. The elastic constant C11 of this potential at 300 K is 137 GPa, computed as in
[Elastic constants from molecular dynamics](../properties/md-elastic.md). At 0 K it is 169
GPa, so the vibrations of the atoms soften copper by a fifth with this potential. As the
strain grows, the stress rises less, to 15 GPa at 20 %.

**Uniaxial stress (a).** Once the barostat has let the sides move in, the stress rises by 45
GPa per unit strain over the first 2 %. Young's modulus along [100] is 46.5 GPa at 300 K.
The stress reaches 8.2 GPa at 14.6 %, where the crystal yields. The stresses along y and z
oscillate about zero while the barostat settles.

**Shear (b).** The shear stress rises by 54 GPa per unit strain, close to C44 = 55 GPa at
300 K. It reaches 9.3 GPa at 17 %, where the crystal yields.

**Graphene (c).** The curves of the two directions agree up to 15 %, because the elastic
response of a hexagonal sheet is the same in every direction of its plane. They separate at
larger strains. The sheet breaks at 125 GPa and 21.1 % along the armchair direction, and at
125 GPa and 22.2 % along the zigzag direction. Afterwards the stress oscillates about zero.
In experiments, suspended sheets indented by a tip had a Young's modulus of 1.0 TPa and a
strength of 130 ± 10 GPa ([Lee et al. 2008](../reference/references.md#lee2008)).

The runs take about 2 minutes for copper and 3.5 minutes for graphene on 8 cores. The rate
of 2 % per ps, or 2 × 10¹⁰ per second, is typical of molecular dynamics but billions of
times higher than in a laboratory test. The elastic part of the curves does not depend on
it, but the stress at which the crystal yields does.

## Parameters

`Deform(*, xx=0.0, yy=0.0, zz=0.0, yz=0.0, xz=0.0, xy=0.0, kind="engineering")` is passed to
`run` or `iterate` as `controls`, alone or in a list with other controls.

| Parameter | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `xx`, `yy`, `zz` | float64 | 0.0 | 1/ps | strain rates of the lengths of the box along x, y and z. Positive rates stretch the box and negative ones compress it; with 0 the control does not change the length |
| `yz`, `xz`, `xy` | float64 | 0.0 | 1/ps | shear strain rates. In each ps the tilts yz and xz grow by the rate times the length along z at the start of the run, and xy by the rate times the length along y |
| `kind` | str | `"engineering"` | | how the lengths grow. With `"engineering"` each grows by the rate times its length at the start of the run in every ps, at a constant speed. With `"true"` it grows by the rate times its current length, exponentially |

## How it acts

- At the end of each step the box takes the lengths and tilts that follow from the rates.
  The lengths change about the middle of the box. The atoms are carried along, so their
  positions as fractions of the box vectors do not change. Their velocities are not changed
  directly; the motion of the box affects them through the forces.
- Atoms that a [`Hold`](controls.md) keeps still go with the box in the same way. Held along
  x, y and z, they follow the strain exactly, without vibrating: for example, the bottom
  layers of a film, held while the box is stretched in the plane, act as a strained rigid
  substrate. Held along some axes only, they have no velocity of their own along these, and
  the box carries them there too.
- The rates act only in the run that you pass them to. The next run starts from the deformed
  box, and without a `Deform` it keeps that box.
- A barostat, `"npt"` or `"nph"` with `barostat="iso"` or `"aniso"`, controls the pressure
  along the lengths that the deformation leaves free. When x is stretched, `"iso"` couples y
  and z, and `"aniso"` controls each of them separately.
- In LAMMPS `Deform` runs as `fix deform 1` with `erate` or `trate`, `remap x` and
  `flip no`, and the barostat acts on the remaining lengths. These runs agree with those of
  MDAPY step by step.

## Errors

`Deform` raises `InvalidParameter` for rates that are not finite or all zero, and for a
`kind` other than `"engineering"` or `"true"`.

`run` and `iterate` raise it when

- a run has two `Deform`;
- atoms are moved by a [`Move`](controls.md), or a [`Wall`](walls.md), an
  [`Indenter`](indentation.md), an [`AdaptiveTimestep`](adaptive-timestep.md), a
  [`TwoTemperature`](two-temperature.md), a [`Deposit`](deposition.md) or a heat field is
  present;
- a tilt has a rate with `kind="true"`;
- a length with a rate is not periodic, or a tilt with a rate goes across one that is not
  (yz and xz across z, xy across y);
- the first vector of the box is not along x, or the second is not in the xy plane;
- there is a barostat, and it is not `"iso"` or `"aniso"`, or the box is sheared, all three
  lengths are deformed, or the system is a sheet.
