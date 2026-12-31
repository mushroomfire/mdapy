# Two-dimensional materials

For two-dimensional materials such as graphene, you call the same functions as for bulk
crystals: [elastic constants](elastic-constants.md), [phonons](phonons.md), the
[quasi-harmonic approximation](quasi-harmonic.md), [thermal
conductivity](thermal-conductivity.md), [elastic constants from molecular
dynamics](md-elastic.md) and [molecular dynamics](../simulation/running.md) itself. This
page shows what is different in their results.

MDAPY treats a system as a sheet when its box is periodic along two vectors in the x-y
plane, and not along the third, which must lie along z. You need not set anything else. The
example uses the [NEP model of
carbon](../examples/graphene-polycrystal.md#the-boundaries-settle) from the graphene
polycrystal. Download [`nep.txt`](../examples/carbon/nep.txt) into the working directory
first:

<!-- skip-test -->
```python
import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import NEP
from mdapy.properties.elastic import elastic_constants
from mdapy.properties.phonons import phonons
from mdapy.simulation import minimize

potential = NEP("nep.txt")
crystal = build_crystal("graphene", 2.46, c=20.0, elements="C")
sheet = crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=(True, True, False)))
sheet = minimize(sheet, potential, cell="full", max_stress=1e-3).system

elastic = elastic_constants(sheet, potential)
elastic.constants  # (3, 3) N/m: 359, 51 and 154
elastic.young_modulus(), elastic.poisson_ratio()  # 352 N/m, 0.14

result = phonons(sheet, potential)
bands = result.band_structure("hexagonal")  # Γ-M-K-Γ
dos = result.dos(100)  # the mesh is 100 x 100 x 1
thermal = result.thermal([100, 300, 1000], mesh=100)  # F, E, S, C_V per atom
```

The phonons of graphene are drawn with the same calls as those of a crystal:

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.band_structure(bands, ax=left)
    plot.phonon_dos(dos, ax=right)
    plot.save(fig, "images/sheets", formats=("png",))
```

![Phonons of graphene](images/sheets.png)

*Phonon bands and density of states of graphene with the NEP model of carbon. Near Γ, the
lowest branch is quadratic. In this mode the atoms move perpendicular to the sheet. The two
branches above it are linear.*

The height of the box does not matter, and you need no vacuum around the atoms, because a
sheet has no periodic images along z. Some calculators, such as
[VASP](../simulation/potentials/vasp.md), always treat the box as periodic. For them, choose
the box so high that the images of the sheet do not interact.

## With DFT

[`DFT`](../dft/dft.md) takes only boxes that are periodic in every direction, and raises
`InvalidParameter` for the box of a sheet. The functions on this page can therefore not call
it. For the phonons you can compute the forces yourself, in a box that is periodic along z
too, and fit the [force constants](force-constants.md) of the sheet to them. Relax the sheet
in such a box first. Then give its cell the box of a sheet again, which is `sheet` here:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.properties.phonons import displaced_supercells, force_constants

dft = DFT(500.0, kspacing=0.2)
frames = []
for supercell in displaced_supercells(sheet, supercell=5):
    box = mdapy.Box(supercell.box.matrix, origin=supercell.box.origin)
    closed = supercell.with_box(box)  # periodic along z too
    forces = dft.compute(closed, ("forces",)).forces
    frames.append(closed.with_columns(forces=forces))
result = force_constants(sheet, frames).phonons()
```

## Elastic constants

`elastic_constants` strains the sheet along xx, yy and xy only. It has the same
[parameters](elastic-constants.md) as for a crystal, and returns a `SheetElasticResult`. The
elastic constants are per area and not per volume, in N/m, so you need not choose a
thickness.

| Attribute or method | Type | Meaning |
|---|---|---|
| `constants` | (3, 3) float64 | the elastic constants $C$ in N/m, in the order xx, yy, xy, read-only |
| `young_modulus(axis="x")` | float64 | the Young's modulus in N/m along `"x"` or `"y"` |
| `poisson_ratio(axis="x")` | float64 | the Poisson ratio for a stretch along `"x"` or `"y"`: how much the sheet contracts across it, divided by the stretch |
| `shear_modulus()` | float64 | the shear modulus in N/m |
| `area_modulus()` | float64 | the area modulus in N/m: the tension needed per relative change of the area |

The moduli follow from the compliances $S = C^{-1}$, whose indices 1, 2 and 3 are xx, yy and
xy. $E_x$ and $E_y$ are the Young's moduli, $\nu_x$ and $\nu_y$ the Poisson ratios of
stretches along x and y, $G$ is the shear modulus and $K$ the area modulus:

$$
E_x = \frac{1}{S_{11}}, \quad E_y = \frac{1}{S_{22}}, \quad
\nu_x = -\frac{S_{12}}{S_{11}}, \quad \nu_y = -\frac{S_{12}}{S_{22}}, \quad
G = \frac{1}{S_{33}}, \quad K = \frac{1}{S_{11} + S_{22} + 2 S_{12}}.
$$

## Phonons

`phonons` returns the same `Phonons` as for a crystal, with these differences:

- `supercell` repeats the cell in its plane only. One integer applies to both vectors, and
  the last of three integers must be 1. The default is a supercell close to a square that is
  at least twice the cutoff of the calculator wide.
- One integer as the `mesh` of `dos` and `thermal` applies to the plane, and the last of
  three integers must be 1. The thermodynamic properties converge slowly with the mesh,
  because of the vibrations perpendicular to the sheet. A mesh of 100 is a good start.
- The paths `"auto"` and `"hexagonal"` of `band_structure` contain only the sections in the
  plane, Γ-M-K-Γ for a hexagonal sheet.

`primitive_cell` returns the primitive cell in the plane, in a box of the same height.

## Quasi-harmonic approximation

`quasi_harmonic` computes the phonons of a sheet at several areas and keeps the height of
the box. It returns a `SheetQuasiHarmonicResult`:

<!-- skip-test -->
```python
from mdapy.properties.thermodynamics import quasi_harmonic

qha = quasi_harmonic(sheet, potential, [0, 100, 300], mesh=100)
qha.area  # Å² per atom: 2.594, 2.593, 2.590, the relaxed sheet 2.581
qha.thermal_expansion  # 1/K: 0, -4.4e-6, -6.3e-6, as the sheet shrinks
qha.area_modulus  # N/m: 194, 191, 183
```

`volumes` are here the areas, as ratios to the area of `sheet`. `pressures` and `pressure`
act in the plane and are in N/m. A tension is a negative pressure.

**Areas.** The default is 9 areas from 1 to 1.04 and not below 1, because a sheet that is
compressed in its plane bends. The vibrations perpendicular to it then have imaginary
frequencies, and `quasi_harmonic` raises `InvalidParameter`.

This also limits the temperature. Graphene shrinks on heating, and you can follow it only as
long as its equilibrium area is larger than that of the relaxed sheet. With this model, the
zero-point vibrations stretch the sheet by 0.5 %, and the limit is about 950 K. With a
tension, given as a negative `pressure`, you can go higher.

| Attribute | Type | Meaning |
|---|---|---|
| `temperatures` | (T,) float64 | the temperatures in K |
| `pressure` | float64 | the pressure in the plane in N/m |
| `area` | (T,) float64 | the equilibrium area per atom in Å² |
| `gibbs_energy` | (T,) float64 | the Gibbs energy per atom in eV: the static energy, the free energy of the vibrations, and the pressure times the area |
| `entropy` | (T,) float64 | the entropy per atom in eV/K |
| `area_modulus` | (T,) float64 | the isothermal area modulus in N/m |
| `thermal_expansion` | (T,) float64 | the thermal expansion of the area in 1/K |
| `heat_capacity` | (T,) float64 | the heat capacity at constant pressure per atom in eV/K |
| `areas`, `energies` | (A,) float64 | the areas per atom in Å² at which the phonons were computed, and the static energy per atom at each in eV |
| `free_energies` | (A, T) float64 | the free energy of the vibrations per atom at each area and temperature in eV |
| `cells` | tuple of `System` | the relaxed cell at each area |

At each temperature $T$, the free energy is fitted by a cubic polynomial in $1/A$, where $A$
is the area per atom. This is the form of the third-order Birch–Murnaghan equation in two
dimensions. With the Gibbs energy $G$ and the entropy $S$ per atom, the area modulus is
$K = A\, \partial^2 G / \partial A^2$ and the thermal expansion of the area
$\alpha = (\partial S/\partial A)/K$. The heat capacity at constant pressure in the plane is
$C_\sigma = C_A + T A K \alpha^2$, where $C_A$ is that at constant area.

## Thermal conductivity

[`thermal_conductivity`](thermal-conductivity.md) computes the heat that the phonons carry in the
plane of the sheet. It takes the same arguments as for a crystal, on the processor and on a
[GPU](thermal-conductivity.md#on-a-gpu), with these differences:

- A sheet has no volume of its own, so you have to choose the `thickness` in Å over which its
  heat flux is taken. For graphene, use the 3.35 Å between the layers of graphite. The
  conductivity is inversely proportional to it, so when you compare two results, make sure that
  they use the same thickness. The product `result.kappa * thickness * 1e-10` does not depend
  on it. This is the conductance of a square of the sheet in W/K.
- One integer as `mesh` applies to the plane, and the last of three integers must be 1.
- All components of `kappa` along z are zero.

This example uses graphene with the Tersoff potential of [Lindsay and Broido
(2010)](../reference/references.md#lindsay2010), with natural isotopes and a sample of 10 µm:

```python
from pathlib import Path

import mdapy
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import Tersoff
from mdapy.properties.phonons import displaced_supercells, force_constants
from mdapy.properties.transport import thermal_conductivity
from mdapy.simulation import minimize

Path("C.tersoff").write_text(
    "C C C 3.0 1.0 0.0 38049 4.3484 -0.93 0.72751 1.5724e-7 2.2119 430.0 "
    "1.95 0.15 3.4879 1393.6\n"
)
carbon = Tersoff("C.tersoff")
crystal = build_crystal("graphene", 2.49, c=20.0, elements="C")
layer = crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=(True, True, False)))
layer = minimize(layer, carbon, cell="full", max_stress=1e-6, max_force=1e-8).system
moved = displaced_supercells(
    layer, supercell=5, method="random", displacement=0.003, count=4, seed=1
)
frames = [s.with_columns(forces=carbon.compute(s, ("forces",)).forces) for s in moved]
constants = force_constants(layer, frames, cutoff_third=2.7)

temperatures = np.arange(200.0, 801.0, 100.0)
options = dict(mesh=48, thickness=3.35, boundary=1e5, mass_variances=True)
relaxed = thermal_conductivity(constants, temperatures, **options)
direct = thermal_conductivity(constants, temperatures, method="direct", **options)
relaxed.kappa[1, 0, 0], direct.kappa[1, 0, 0]  # 606 and 2910 W/(m K) at 300 K
```

```python
from mdapy.visualization import plot

_, vectors = constants.phonons().modes(direct.q)
height = (np.abs(vectors[..., 2]) ** 2).sum(axis=-1)  # 1 for motion along z

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    left.plot(temperatures, direct.kappa[:, 0, 0], marker="o", label="direct")
    left.plot(temperatures, relaxed.kappa[:, 0, 0], marker="o", label="relaxation")
    left.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    left.legend()
    for modes, label in ((height > 0.5, "out of plane"), (height <= 0.5, "in plane")):
        right.scatter(
            direct.frequencies[modes], direct.gamma[1][modes], s=4, label=label
        )
    right.set(xlabel="Frequency (THz)", ylabel="Γ/2π at 300 K (THz)", ylim=(0, None))
    right.legend()
    plot.save(fig, "images/sheets-conductivity", formats=("png",))
```

![Thermal conductivity of graphene](images/sheets-conductivity.png)

*Graphene with a Tersoff potential. Left: the conductivity by the direct solution and in the
relaxation-time approximation. Right: half the linewidth of each mode at 300 K by three-phonon
scattering, for the modes that move out of the plane and in it.*

In graphene, use [`method="direct"`](heat-transport.md#direct-solution). Most collisions pass the
heat on, and the relaxation-time approximation counts them as a loss. At 300 K the direct
solution is almost five times as large ([Lindsay et al.
(2010)](../reference/references.md#lindsay2010b)). The modes that move out of the plane scatter
least, because a flat sheet is its own mirror image: only collisions with an even number of these
modes are possible. In the direct solution they carry 79 % of the heat at 300 K.

**Force constants.** In a sheet at rest, the frequency of the lowest branch grows with the square
of the wave vector near Γ, and small errors of the force constants change this branch first.

- Relax the cell of the sheet well, as above. A sheet under tension has a linear lowest branch,
  and a compressed sheet has imaginary frequencies.
- Use small random displacements. MDAPY makes the force constants invariant when the whole sheet
  is moved, but not when it is rotated, so large displacements disturb the lowest branch. With
  displacements of 0.03 Å instead of 0.003 Å, its frequencies near Γ become imaginary, and the
  conductivity on a mesh of 36 falls by 6 %. You can also fit the fourth order at the same time,
  with `cutoff_fourth`.
- Do not choose `cutoff` or `cutoff_third` smaller than the range of the forces. With this
  potential, the second neighbors at 2.49 Å belong to it. Without them in the third order, the
  conductivity becomes more than ten times too large.

Imaginary frequencies appear as negative numbers in `result.frequencies`. These modes are left out
of the conductivity, so check that there are none except at Γ.

**Converging the mesh.** The conductivity of sheets converges slowly, because phonons with long
waves carry much of the heat. Give the size of your sample as `boundary`. Without it, the direct
solution for graphene still grows by 5 % between the two finest meshes of this table, which shows
the conductivity at 300 K in W/(m K) with natural isotopes:

| Mesh | relaxation, 10 µm | direct, 1 µm | direct, 10 µm | direct, no boundary |
|---|---|---|---|---|
| 24 | 597 | 1521 | 2389 | 2574 |
| 48 | 606 | 1649 | 2910 | 3249 |
| 72 | 608 | 1683 | 3113 | 3557 |
| 96 | 609 | 1691 | 3201 | 3719 |

On an Apple M5 with 10 cores, the direct solution takes about 2 s on a mesh of 48 and half a minute
on one of 96.

At long waves, the in-plane modes of graphene keep a finite width while their frequency goes to
zero ([Bonini et al. (2012)](../reference/references.md#bonini2012)). Once the two are comparable,
such a mode is no longer a phonon with a lifetime, and the Boltzmann equation does not describe it.
Compare `result.gamma` with `result.frequencies` before you go to very fine meshes.

!!! warning "Four phonons in a flat sheet"
    `four_phonons=True` works for sheets too, but the result need not converge with the mesh. In
    graphene with this potential, the widths of the modes by four phonons grow in proportion to the
    mesh, and the relaxation-time conductivity at 300 K falls from 427 W/(m K) on a mesh of 8 to
    329 on one of 24 and 300 on one of 32. The reason is the quadratic lowest branch: its phonons
    with long waves are so many that this order of perturbation theory has no finite limit. If this
    branch is linear near Γ, the widths converge. How much four phonons change the conductivity of
    graphene is still debated ([Feng and Ruan (2018)](../reference/references.md#feng2018), [Han and
    Ruan (2023)](../reference/references.md#han2023)).

[`line_shapes`](phonon-line-shapes.md) accepts sheets in the same way, with a `mesh` in the plane.
It needs no thickness.

## Elastic constants from molecular dynamics

`md_elastic_constants` returns a `SheetElasticResult` in N/m, with the standard errors in
`errors`. It first finds the mean shape of the sheet under `pressure`. By default it then
computes the elastic constants from the fluctuations of the stress at this shape. `pressure`
is in GPa over the height of the box, as in [molecular dynamics](#molecular-dynamics), and
the barostats change the sheet in its plane only.

<!-- skip-test -->
```python
from mdapy.properties.elastic import md_elastic_constants
from mdapy.transform import replicate

hot = md_elastic_constants(
    replicate(sheet, (16, 16, 1)), potential, 300.0, timestep=0.0005,
    equilibration=20000, production=1000000,
)  # fmt: skip
hot.constants, hot.errors  # (3, 3) N/m
```

**Why fluctuations.** Crystals use strains by default, but a sheet that is compressed forms
wrinkles instead of getting shorter, and resists less than a stretched one.
`method="strain"` averages over strains of +1 % and −1 % and mixes the two. For 16 × 16
cells of graphene at 100 K, it gives C11 of 298 N/m along x and 247 N/m along y, although
the symmetry makes them equal. The fluctuations give 349 N/m for both. Near 0 K, where
graphene hardly ripples, the strains still work.

**How long to run.** The vibrations perpendicular to the sheet are slow, so the fluctuations
need long runs. A million steps of 0.5 fs give errors of 1 to 3 N/m for 512 atoms. The
elastic constants of a free sheet also depend on its size, because larger sheets ripple
more. [Elastic constants of graphene](../examples/graphene-elastic.md) compares molecular
dynamics with the quasi-harmonic approximation from 100 to 1000 K, for sheets of 128 to 2048
atoms.

## In gigapascals

To compare a sheet with a bulk material, you have to choose a thickness $h$, such as the
3.35 Å between the layers of graphite. Then
$C[\mathrm{GPa}] = 10\, C[\mathrm{N/m}] / h[\text{Å}]$. For graphene, 359 N/m become 1072
GPa.

## Molecular dynamics

[`MolecularDynamics`](../simulation/running.md) runs a sheet without further settings. The
barostats change it in its plane and keep the height of the box. `"iso"` and `"xy"` scale
both directions by the same factor, `"aniso"` scales each on its own, and `"tri"` can also
change the angle between the two vectors:

<!-- skip-test -->
```python
from mdapy.simulation import MolecularDynamics

with MolecularDynamics(sheet, potential) as md:
    md.velocities(600.0, seed=1)
    md.run(20000, ensemble="npt", temperature=300.0, pressure=0.0, barostat="xy")
```

The pressure is computed with the volume of the whole box, including the vacuum. For a
tension of $\sigma$ in N/m, set the pressure to $-10\, \sigma / h$ GPa, where $h$ is the
height of the box in Å. At zero pressure the height does not matter.

## Errors

- `elastic_constants`, `md_elastic_constants`, `quasi_harmonic`, `phonons`,
  `thermal_conductivity`, `line_shapes` and `primitive_cell` raise `InvalidParameter` when the box is neither periodic in every
  direction nor that of a sheet. `MolecularDynamics.run` raises it when you use a barostat
  with such a box.
- `phonons` raises it when `supercell` repeats the cell out of the plane, and `dos` and
  `thermal` when `mesh` has more than one wave vector along z.
- The methods of `SheetElasticResult` raise it when `axis` is not `"x"` or `"y"`, or when
  the elastic constants cannot be inverted.
- `thermal_conductivity` raises it when `thickness` is missing, and like `line_shapes` when `mesh`
  has more than one wave vector along z.
- `quasi_harmonic` raises it when the sheet has imaginary frequencies at one of the areas,
  or when the equilibrium area is outside the areas.
- If you give `elastic_constants` a sheet in a box that is periodic along z too, with
  vacuum, you get the `ElasticResult` of a crystal. Its moduli raise `InvalidParameter`,
  because its elastic constants cannot be inverted.
