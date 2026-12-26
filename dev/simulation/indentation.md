# Indentation

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix indent`</p>

To press a tip into a crystal and record the load, use `Indenter`. This
[control](controls.md) of [molecular dynamics](running.md) is a virtual indenter like
`fix indent` of LAMMPS: a sphere, a cylinder or the region beyond a plane. It pushes out the
atoms inside it with a force $K d^2$, where $d$ is how far an atom is inside. When the
indenter moves into a crystal at a constant velocity, the force of the atoms on it is the
load.

The example presses a sphere with a radius of 4 nm into a copper film 36 nm thick at 50 m/s,
on a [GPU](gpu.md):

<!-- skip-test -->
```python
import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, Indenter

copper = EAM.zhou(["Cu"], device="cuda")
film = build_crystal("fcc", 3.615, elements="Cu", repeat=(80, 80, 100))  # 2560000 atoms
with MolecularDynamics(film, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system

# open along z: the top a free surface, the lowest 5 Å held
box = mdapy.Box(warm.box.matrix, origin=warm.box.origin, pbc=(True, True, False))
warm = warm.with_box(box)
z = warm["positions.z"]
surface, bottom = float(z.max()), z < z.min() + 5.0
radius = 40.0
middle = warm.box.matrix[0, 0] / 2
tip = Indenter(
    center=(middle, middle, surface + radius + 2.0),
    radius=radius,
    velocity=(0.0, 0.0, -0.5),  # Å/ps, 50 m/s
    name="tip",
)
with MolecularDynamics(warm, copper, timestep=0.002) as md:
    md.run(
        22000, ensemble="nvt", temperature=300, thermo=100, controls=[tip, Hold(bottom)]
    )
    thermo, deepest = md.thermo, md.system
```

The indenter reaches the surface after 4 ps. Plot the load against the depth below the
surface, together with the curve of Hertz for an elastic contact,
$P = \tfrac{4}{3} E^* R^{1/2} h^{3/2}$, fitted to the first 5 Å:

<!-- skip-test -->
```python
import numpy as np

from mdapy import units
from mdapy.visualization import plot

nN = units.ELEMENTARY_CHARGE * 1e19  # nN in 1 eV/Å
depth = 0.5 * thermo["time"].to_numpy() - 2.0  # Å
load = np.stack(thermo["tip_force"].to_numpy())[:, 2] * nN
early = (depth > 0) & (depth <= 5.0)
hertz = (load[early] * depth[early] ** 1.5).sum() / (depth[early] ** 3).sum()
modulus = 0.75 * hertz / np.sqrt(radius) * 100.0  # GPa, 1 nN/Å² = 100 GPa
h = np.linspace(0.0, depth.max(), 200)
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(depth, load, label="MDAPY")
    ax.plot(
        h, hertz * h**1.5, ls="--", color="0.5", label=f"Hertz, E* = {modulus:.0f} GPa"
    )
    ax.set(xlabel="Depth (Å)", ylabel="Load (nN)", xlim=(0, None), ylim=(0, None))
    ax.legend()
    plot.save(fig, "images/indentation-load", formats=("png",))
```

![The load on a sphere of 4 nm pressed into copper against its depth, with the curve of Hertz](images/indentation-load.png)

*Load on the sphere against its depth, with the fitted curve of Hertz. To about 8 Å the load
follows the elastic contact, with a reduced modulus of 84 GPa. Then the crystal yields under
the indenter and the load grows more slowly, to 310 nN at 20 Å. At times it falls by 20 to
30 nN, when dislocations nucleate and glide away.*

The run took 8 minutes on one V100.

Two pictures show the film at the largest depth. The first contains the atoms that are not
fcc by the [common neighbor analysis](../analysis/cna.md), without those of the top surface.
The second contains the dislocation lines from the [dislocation
analysis](../analysis/dislocations.md):

<!-- skip-test -->
```python
import numpy as np

from mdapy.analysis import DislocationAnalysis
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render, write_png

structures = CommonNeighborAnalysis().compute(deepest)
dislocations = DislocationAnalysis("fcc").compute(deepest)
below = deepest["positions.z"] < surface - 3.0  # all but the top surface
kinds = {"1/2<110>": "perfect", "1/6<112>": "Shockley", "1/6<110>": "stair-rod",
         "1/3<100>": "Hirth", "1/3<111>": "Frank"}  # fmt: skip
palette = DislocationAnalysis.FAMILY_COLORS["fcc"]
families = sorted({line.family for line in dislocations.lines})
view = (0.6, -1.0, -0.12)
# the same frame in both pictures
middle = deepest.box.origin + deepest.box.matrix.sum(axis=0) / 2
pictures = [
    render(
        deepest,
        atoms=(structures.structure != structures.names.index("fcc")) & below,
        color=structures,
        view=view,
        focus=middle,
        span=490.0,
        width=900,
        height=640,
        legend=True,
    ),
    render(
        deepest,
        atoms=[],  # the lines alone
        dislocations=dislocations,
        dislocation_radius=1.0,
        view=view,
        focus=middle,
        span=490.0,
        width=900,
        height=640,
        legend={f"{kinds.get(f, '')} {f}".strip(): palette[f] for f in families},
    ),
]
write_png("images/indentation-defects.png", np.hstack(pictures))
```

![The stacking faults and the dislocation lines under a sphere pressed 2 nm into copper](images/indentation-defects.png)

*Left: the atoms that are not fcc under the indenter at a depth of 20 Å. Right: the
dislocation lines, in the colors of the families of their Burgers vectors.*

**Stacking faults (left).** The atoms of the contact are white. Stacking faults, each two
layers of hcp atoms, extend from the indenter on the four {111} planes and are bounded by
partial dislocations. There are about 9300 hcp atoms. Loops of these faults have glided away
along ⟨110⟩, the deepest one halfway through the film. The lower half of the film stays fcc.
The atoms scattered through the film are classified as not fcc only for a moment, because of
the vibrations at 300 K.

**Dislocations (right).** The lines have a total length of 481 nm. Of these, 426 nm are
Shockley partials (amber) at the edges of the faults. Stair-rods (magenta) and Hirth locks
(green) lie where faults on two {111} planes meet. They close the loops that glide away.

## Parameters

`Indenter(shape="sphere", *, center=None, radius=None, axis=None, position=None, side=None, stiffness=10.0, velocity=None, name=None)`
is passed to `run` or `iterate` as `controls`.

| Parameter | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `shape` | str | `"sphere"` | | `"sphere"`, `"cylinder"` along `axis`, or `"plane"` across `axis` |
| `center` | (3,) float64 | | Å | the center of the sphere, or a point on the axis of the cylinder, at the start of the run |
| `radius` | float64 | | Å | the radius of the sphere or of the cylinder, 0 or larger |
| `axis` | str | `None` | | `"x"`, `"y"` or `"z"`: the axis of the cylinder, or the axis normal to the plane. A sphere has none |
| `position` | float64 | | Å | the coordinate of the plane along its axis at the start of the run |
| `side` | str | `"out"` for a sphere or a cylinder | | for a sphere or a cylinder, `"out"` pushes the atoms out of it and `"in"` keeps them inside it. For a plane, `"low"` or `"high"` is the side that it fills; there is no default |
| `stiffness` | float64 | 10.0 | eV/Å³ | the constant $K$, 0 or larger |
| `velocity` | (3,) float64, or float64 for a plane | `None`, still | Å/ps | the velocity of the center, or of the plane along its axis |
| `name` | str | `None` | | with a name, `thermo` records `<name>_force`, the force of the atoms on the indenter ((3,) float64, eV/Å), and `<name>_energy` (eV) |

## How it acts

- **Force.** MDAPY adds the forces of the indenter after those of the potential. An atom at
  a distance $r < R$ from the center of a sphere, or from the axis of a cylinder, is pushed
  outward along $r$ with the force $K (R - r)^2$. The opposite force acts on the indenter.
  The energy is $K (R - r)^3 / 3$. With `side="in"` an atom outside, at $r > R$, is pushed
  back in with $K (r - R)^2$. An atom that is past a plane by $d$ is pushed back across it
  with $K d^2$.
- **Periodic images.** The distances are those to the nearest periodic image, as in LAMMPS.
- **What is recorded.** The energy of the indenter is not part of the potential energy, and
  its forces are not part of the stress.
- **Several runs.** A moving indenter starts each run at the place that you give. If a run
  continues another one, give the position that the indenter had reached.
- **Held atoms** stay held: the forces of the indenter on them are removed like all others.
- **An indenter made of atoms**, such as a rigid tip cut from diamond, is a group of atoms
  that a [`Move`](controls.md) moves. The force on it is recorded with the name of the
  `Move`.
- **In LAMMPS** the indenter is `fix indent` with `units box`, and a moving coordinate is an
  equal-style variable of the steps of the run. These runs agree with those of MDAPY step by
  step.

## Errors

`Indenter` raises `InvalidParameter` for a shape other than `"sphere"`, `"cylinder"` or
`"plane"`, for a negative stiffness or radius, and when a parameter is missing or belongs to
another shape:

| Shape | Needs | Refuses |
|---|---|---|
| sphere | a center and a radius | an axis, a position, or a side other than `"out"` or `"in"` |
| cylinder | a center, a radius and an axis | a position, or a side other than `"out"` or `"in"` |
| plane | an axis, a finite position, and a side `"low"` or `"high"` | a center, a radius, or a velocity that is not one number |

`run` and `iterate` raise it when

- two controls have the same name;
- an indenter runs with a [`Deform`](deformation.md), or a moving one with an
  [`AdaptiveTimestep`](adaptive-timestep.md);
- the first vector of the box is not along x, or the second is not in the xy plane;
- the box is periodic along the axis of a plane.
