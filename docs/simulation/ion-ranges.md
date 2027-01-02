# Ranges of ions and channeling

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md)</p>

Fast ions are shot into a crystal to dope a semiconductor, to make color centers in diamond or to
damage a metal on purpose. To know how deep they go, use `ion_ranges`. It shoots ions into a target
one by one and follows each of them until it stops or leaves. You get the depth of every ion, the
energy that it gave to atoms and to electrons at each depth, and the atoms that it hit.

The target is a real structure, so the ions can run along open channels between the rows of atoms.
In a channel they go much deeper than in other directions, and you can see how far the sample must
be tilted to avoid this. Each ion feels all atoms around it, but the atoms do not feel each other.
This makes an ion cost about a millisecond instead of the minutes of a full simulation. The method
is good for energies from about 1 keV.

In this example, nitrogen ions of 4 keV hit the (001) surface of diamond at 300 K, straight and
with the sample tilted by 7° and by 20°:

```python
import numpy as np
import polars as pl

from mdapy.build import build_crystal
from mdapy.simulation.ion_ranges import Layer, debye_displacement, ion_ranges
from mdapy.visualization import plot

diamond = build_crystal("diamond", 3.567, elements="C")
options = {
    "stopping": "lindhard-scharff",
    "displacements": {"C": debye_displacement("C", 1880.0, 300.0)},  # 0.043 Å
}
runs = {
    tilt: ion_ranges(diamond, "N", 4000.0, 4000, direction=(tilt, 0.0), **options)
    for tilt in (0.0, 7.0, 20.0)
}
for tilt, run in runs.items():
    print(f"{tilt:2.0f}°: {run.mean_depth:.0f} ± {run.mean_depth_error:.0f} Å")
#  0°: 171 ± 1 Å,  7°: 81 ± 1 Å, 20°: 72 ± 1 Å

dose = 1e13  # ions per cm²
edges = np.arange(0.0, 400.0, 3 * 3.567)  # as many planes of atoms in every bin
with plot.style():
    fig, (a, b) = plot.figure("double", 65, ncols=2)
    for tilt, run in runs.items():
        profile = run.profile(edges).filter(pl.col("stopped") > 0)
        a.semilogy(
            profile["depth"], dose * 1e8 * profile["stopped"], label=f"{tilt:g}°"
        )
    a.set(xlim=(0, 400), ylim=(1e16, 3e19))
    a.set(xlabel="Depth (Å)", ylabel="Nitrogen (cm$^{-3}$)")
    a.legend(title="Tilt")
    for tilt, style in ((0.0, "--"), (7.0, "-")):
        profile = runs[tilt].profile(edges)
        b.plot(profile["depth"], profile["nuclear"], style, color="C0")
        b.plot(profile["depth"], profile["electronic"], style, color="C1")
    b.plot([], [], color="C0", label="To atoms")
    b.plot([], [], color="C1", label="To electrons")
    b.set(xlim=(0, 300), ylim=(0, None))
    b.set(xlabel="Depth (Å)", ylabel="Energy loss (eV/Å)")
    b.legend()
    plot.save(fig, "images/ion-ranges", formats=("png",))
```

![Depth profiles of nitrogen in diamond at three tilts, and the energy lost to atoms and electrons along the depth](images/ion-ranges.png)

*Left: the concentration of nitrogen for 10¹³ ions per cm². Without tilt many ions run along the
⟨001⟩ channels and stop much deeper. Right: the energy that an ion gives to atoms and to
electrons at each depth, with a tilt of 7° (solid) and without (dashed).*

Before you use such numbers, read the next two sections. The ranges are only as good as the
electronic stopping that you give.

## Choose the electronic stopping { #stopping }

An ion loses energy in two ways. It pushes atoms, which the calculation follows, and it slows down
by the friction of the electrons. You must give this friction, the electronic stopping power, in one
of two forms:

- **A table** for the ion in your target, `{"B": (energies, values)}` in eV and eV/Å, the same form
  that [`ElectronicStopping`](electronic-stopping.md) takes. You can export one from SRIM, take
  measured values or compute it with [TDDFT](../dft/electronic-stopping.md). An `ElectronicStopping`
  read from a LAMMPS file works too.
- **`"lindhard-scharff"`**, the formula of [Lindhard and Scharff
  (1961)](../reference/references.md#lindhard1961). It needs no data, but it can be far off for
  some ions.

Boron in silicon is such an ion. Here it hits silicon at 80 keV, with the tilt of 7° and the twist
of 30° of a measurement. The first run uses the formula and the second a table with 1.6 times its
values:

```python
from mdapy import units
from mdapy.elements import atomic_masses

silicon = build_crystal("diamond", 5.431, elements="Si")
shaking = {"Si": debye_displacement("Si", 519.0, 300.0)}  # 0.079 Å
beam = {"displacements": shaking, "direction": (7.0, 30.0)}

# the formula for boron in silicon, proportional to the speed
bohr, e2, v0 = 0.529177, 14.399645, 21876.9  # Å, eV Å, Å/ps
density = 8 / 5.431**3  # atoms per Å³
area = 8 * np.pi * e2 * bohr * 5 ** (7 / 6) * 14 / (5 ** (2 / 3) + 14 ** (2 / 3)) ** 1.5
energies = np.geomspace(100.0, 1e5, 200)
speeds = np.sqrt(2 * energies / (atomic_masses(["B"])[0] * units.AMU_A2_PER_PS2_TO_EV))
table = (energies, 1.6 * density * area * speeds / v0)

formula = ion_ranges(silicon, "B", 80e3, 600, stopping="lindhard-scharff", **beam)
stronger = ion_ranges(silicon, "B", 80e3, 600, stopping={"B": table}, **beam)
formula.mean_depth, stronger.mean_depth
# 3355 and 2517 Å, each ± 1 %
```

The measured mean depth is 2579 Å ([Nordlund et al.
2025](../reference/references.md#nordlund2025)). With the formula, boron goes 30 % too deep. So
bring a table whenever you can. If you have a measured profile, you can also look for the factor that
matches it. Here the same factor of 1.6 fits a second energy: boron of 15 keV stops at 632 Å, and the
measured depth is 638 Å.

Below the first energy of a table, the stopping falls in proportion to the speed of the ion. The
table must reach up to the energy of the ions. The formula is refused for ions that are faster than
\(Z_1^{2/3}\) times the Bohr velocity, where it does not hold.

## Stopping in channels { #local }

A table of stopping powers is an average over the crystal. In the middle of a channel there are
fewer electrons, so an ion loses less there. With `local` the friction follows the density of the
electrons at the place of the ion. MDAPY takes this density from the free atoms and scales the
stopping so that its mean over the crystal stays that of your table. Directions without channels
therefore change little.

A number for `local` is a power of the density. Tungsten ions of 50 keV along the ⟨001⟩ channels of
tungsten show how much this matters:

```python
tungsten = build_crystal("bcc", 3.165, elements="W")
channel = {
    "stopping": "lindhard-scharff",
    "displacements": {"W": debye_displacement("W", 310.0, 300.0)},
    "divergence": 0.06,  # degrees
}
deepest = {}
for local in (None, 2 / 3):
    run = ion_ranges(tungsten, "W", 50e3, 3000, local=local, **channel)
    deepest[local] = np.quantile(run.ions["depth"], 0.999)
# without local 1149 Å, with the power 2/3 3172 Å
```

In the measurement, one ion in a thousand went deeper than 3289 Å, with an error of 3 % (measured by
Eriksson and others in 1967, as quoted by [Sand et al.
2019](../reference/references.md#sand2019)). The power 2/3 is that of slow ions in a thin gas of
electrons. It was compared with this one measurement only, so the default is `None`, which means
the same stopping everywhere. If the depth in channels matters to you, compute the stopping power
along a channel and off it with [TDDFT](../dft/electronic-stopping.md) and choose the power that
fits. You can also give a table `(densities, factors)` with densities in electrons per Å³. Only the
shape of the factors matters, because MDAPY scales them.

## Find the channels { #channeling-map }

To see which directions are open, compute the mean depth for many tilts and twists. A hundred
ions for each direction are enough for a map:

```python
tilts, twists = np.arange(0.0, 31.0, 2.5), np.arange(0.0, 46.0, 7.5)
beams = np.stack(np.meshgrid(tilts, twists, indexing="ij"), axis=-1).reshape(-1, 2)
each = np.repeat(beams, 100, axis=0)  # the tilt and the twist of every ion
run = ion_ranges(diamond, "N", 4000.0, len(each), direction=each, **options)

stopped = run.ions["fate"].to_numpy() == "stopped"
depths = np.where(stopped, run.ions["depth"], np.nan)
depths = np.nanmean(depths.reshape(len(tilts), len(twists), 100), axis=2)
with plot.style():
    fig, ax = plot.figure("single", 62)
    image = ax.pcolormesh(tilts, twists, depths.T, shading="nearest")
    fig.colorbar(image, ax=ax, label="Mean depth (Å)")
    ax.set(xlabel="Tilt (°)", ylabel="Twist (°)")
    plot.save(fig, "images/ion-ranges-map", formats=("png",))
```

![Mean depth of nitrogen in diamond against the tilt and the twist of the beam](images/ion-ranges-map.png)

*The mean depth of 4 keV nitrogen in diamond (001). The bright stripe on the left is the ⟨001⟩
channel. At a twist of 45° the beam stays in a {110} plane, and the ions go deeper at most tilts.*

The twist turns the beam about the normal of the surface, starting from the first box vector. At
this low energy the ⟨001⟩ channel is wide. A tilt of 7° does not quite leave it, and a tilt above 10°
with a twist below 30° is better. `direction` takes one pair of angles for each ion, so the whole
map is one call. Each call uses the same random numbers unless you change `seed`.

## Describe the target { #target }

The first two box vectors lie in the surface, and the structure must be periodic along them. The
ions come from the side where the third vector begins. If the box is periodic along the third vector
too, the crystal has no end. Otherwise it is a film, and ions can pass through it. For another
surface, use the option `orientation` of [`build_crystal`](../structures/build/crystals.md).

Give a list of `Layer` for a stack, from the surface down. The layers need not fit to each other,
because every layer repeats with its own period. Here 20 Å of carbon without order cover the
diamond. The places are random in this example. For real work, take a structure from a [melt and
quench](../examples/index.md) simulation:

```python
import mdapy

rng = np.random.default_rng(1)
places = rng.random((1000, 3)) * 20.0
disordered = mdapy.System(places, np.eye(3) * 20.0, elements="C")
cover = Layer(disordered, thickness=20.0, shift_images=True)
covered = ion_ranges([cover, Layer(diamond)], "N", 4000.0, 4000, **options)
covered.mean_depth  # 97 Å instead of 171 Å
```

The cover scatters the ions before they reach the crystal, and fewer of them find a channel.

Use `shift_images=True` for every amorphous structure. Without it, the repeated images of a small
cell stand exactly behind each other and form channels that do not exist. MDAPY then moves each
image sideways at random, another way for every ion.

Three ways describe the vibrations of the atoms:

- `displacements={"Si": 0.079}` gives the root mean square displacement along one axis.
  `debye_displacement(element, debye_temperature, temperature)` computes it in the Debye model.
- A (3, 3) matrix in Å² instead of a number describes atoms that vibrate more in one direction.
  [`PhononBands.thermal_displacements`](../properties/phonons.md) returns such matrices.
- `displacements=None` leaves the atoms where they are. Use it with frames of a simulation: pass a
  list of systems with the same box, and each ion meets one of them at random.

The target stays undamaged from one ion to the next, so the results are those of a low dose.

## Use the recoils { #recoils }

`recoils` lists the atoms that got at least `recoil_threshold`, 10 eV by default. These are the
atoms that start collision cascades. To simulate one, give its energy and its direction to
[`set_pka`](running.md):

```python
run = runs[7.0]
hard = run.recoils.sort("energy", descending=True)
hard.row(0, named=True)  # the hardest hit, with its energy and direction
len(run.recoils) / len(run.ions)  # 25 atoms for each ion
run.ions.select("nuclear", "electronic").mean()  # 3263 eV to atoms, 735 eV to electrons
```

MDAPY does not turn the recoils into a number of displaced atoms. Apply the formula that you trust
to the column `energy`.

## Many ions on the GPU { #gpu }

A rare event needs many ions, such as the few that go deepest along a channel. Use `device="cuda"`
to let them fly on a GPU, NVIDIA's or AMD's, with the
[GPU part of MDAPY](../getting-started/installation.md#on-a-gpu):

<!-- skip-test -->
```python
many = ion_ranges(diamond, "N", 4000.0, 1_000_000, device="cuda", **options)
```

The table shows how many ions fly in a second:

| Ions | 32 processor cores | NVIDIA V100 | AMD MI250X, one of its two halves |
|---|---|---|---|
| N of 4 keV in diamond, tilt 7° | 18 300 | 58 700 | 41 700 |
| Si of 10 keV in silicon, tilt 20° | 17 500 | 41 900 | 31 300 |
| B of 15 keV in silicon, tilt 7° | 4 000 | 9 200 | 6 600 |
| W of 50 keV in tungsten, along ⟨001⟩ | 5 600 | 16 500 | 12 200 |

*Measured with 250 000 to two million ions on the GPUs and 200 000 or 800 000 on an AMD EPYC 7713.*

The GPU needs some thousands of ions in one call to be worth it. So give the beams of a map in one
call, as above. On the V100 this map takes 0.4 s in one call and 10 s in 91 calls.

With the same `seed`, every ion starts at the same place and meets the same displaced atoms on
the processor and on the GPU. Both use double precision, but each collision amplifies the rounding
errors, and after many collisions an ion takes another way. Of the nitrogen ions of 4 keV in
diamond, 99.7 % stop within 0.001 Å of the same place. Of the silicon ions of 10 keV in silicon 38 %
do, and of the boron ions of 15 keV, which fly further, almost none. Averages over many ions agree
within their statistical errors. On one device, the same call returns the same ions again.

## Parameters

`mdapy.simulation.ion_ranges.ion_ranges(target, ion, energy, count, *, stopping, displacements, direction=(0.0, 0.0), divergence=0.0, local=None, repulsion=None, mass=None, recoil_threshold=10.0, seed=0, device="cpu", log=None, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `target` | `System`, `Layer` or a sequence of either | | | the atoms, with an `element` column. Several systems are frames of one layer, several layers a stack |
| `ion` | str | | | the element of the ions |
| `energy` | float64 or (C,) float64 | | eV | the kinetic energy, one for all or one for each ion |
| `count` | int64 | | | the number of ions |
| `stopping` | dict, `ElectronicStopping` or `"lindhard-scharff"` | | eV, eV/Å | the electronic stopping, see [above](#stopping) |
| `displacements` | dict or `None` | | Å or Å² | for each element of the target the displacement along one axis, or a (3, 3) float64 matrix of mean products along the axes of the system. `None` for none |
| `direction` | (float64, float64) or (C, 2) float64 | (0, 0) | ° | the tilt of the beam from the normal of the surface and the twist about it, or those of each ion |
| `divergence` | float64 | 0.0 | ° | the standard deviation of the angle of the ions from the beam, along each of two directions |
| `local` | float64, two arrays or `None` | `None` | 1/Å³ | how the stopping depends on the density of the electrons, see [above](#local) |
| `repulsion` | dict or `None` | `None` | eV, Å | other repulsions for pairs of elements, see [below](#repulsion) |
| `mass` | float64 or `None` | `None` | amu | the mass of the ion, for an isotope. `None` means that of the element |
| `recoil_threshold` | float64 | 10.0 | eV | the least energy of an atom listed in `recoils`. Raise it for many ions of high energy, to save memory |
| `seed` | int64 | 0 | | the seed of the random numbers |
| `device` | `"cpu"` or `"cuda"` | `"cpu"` | | the processor or the [GPU](#gpu) |
| `log` | str, path, stream or `None` | `None` | | where to write a line for each batch of ions, 1000 or more on the processor and a million on the GPU |
| `progress` | callable or `None` | `None` | | called as `progress(done, total)` with the ions |
| `cancel` | `CancelToken` or `None` | `None` | | stops the run, see [Parallelism](../structures/parallelism.md) |

The results do not depend on the number of threads.

`Layer(atoms, thickness=None, stopping=None, displacements=None, shift_images=False)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `atoms` | `System` or a sequence of them | | | the structure, or frames of it |
| `thickness` | float64 or `None` | `None` | Å | the structure is repeated and cut at this thickness. `None` is allowed for the last layer only, which then has no end or is a film of one structure |
| `stopping`, `displacements` | as above | `None` | | those of this layer. `None` takes those of the call |
| `shift_images` | bool | `False` | | move the images along the depth sideways at random, for amorphous structures |

### Repulsion { #repulsion }

By default, the ion and an atom repel each other with the universal formula of Ziegler, Biersack and
Littmark. A better one for a pair can be given in two forms:

- `{("B", "Si"): (a, b)}` with three numbers each, for
  \(V(r) = \frac{Z_1 Z_2 e^2}{r} \sum_i a_i e^{-b_i r}\), with b in 1/Å. [Nordlund et al.
  (2025)](../reference/references.md#nordlund2025) published these numbers for all pairs up to
  uranium. In their comparison with 16 measured profiles in silicon, the universal formula was
  3.8 % too deep on average and the numbers of the pairs 1.4 %.
- `{("B", "Si"): (distances, energies)}`, a table in Å and eV with at least four rows.

The repulsion is cut where it falls to 0.3 eV, or at 4 Å.

## Results

`ion_ranges` returns an `IonRanges`. Its x axis is the first box vector of the first layer, and its
z axis is the depth.

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `ions` | `polars.DataFrame` | Å, eV | a row for each ion: `fate` (`"stopped"`, `"reflected"` or `"transmitted"`), `x` and `y` from where it entered, `depth`, `energy` and `direction` at the end, `electronic` and `nuclear` (the energy given to electrons and to atoms) and `path` |
| `recoils` | `polars.DataFrame` | Å, eV | a row for each atom hit: `ion`, `layer`, `atom`, `element`, `x`, `y`, `depth`, `energy` and `direction` |
| `mean_depth`, `mean_depth_error` | float64 | Å | the mean depth of the ions that stopped, and its standard error |
| `straggle`, `lateral_straggle` | float64 | Å | the standard deviation of the depth, and that along an axis of the surface |
| `reflected`, `transmitted` | float64 | | the part of the ions that left at the front and at the back |
| `profile(bins=100)` | `polars.DataFrame` | 1/Å, eV/Å | for each bin of the depth: `depth`, `stopped`, `electronic`, `nuclear` and their standard errors, for one ion on average. `bins` is a number or the edges in Å |
| `energies` | (C,) float64 | eV | the energies at the start |
| `thickness` | float64 | Å | of the target, infinite for a crystal without end |
| `worst_violation`, `mean_violation` | float64 | | how well the energy of the ions is accounted for, as a part of their energy |
| `losses`, `loss_width` | (G, B, 2) float64, float64 | eV, Å | the sums from which `profile` computes the losses, for G groups of ions, and the width of their bins |

Multiply `stopped` by the number of ions per area to get a concentration. The nuclear energy is the
kinetic energy of the atoms just after they were hit. The binding to their neighbors is not
subtracted.

## Errors

`InvalidParameter` is raised when

- the target is not periodic along its first two box vectors, or a layer above the last has no
  thickness;
- `stopping` has no table for the ion, the table ends below the energy of the ions, or the ions are
  too fast for `"lindhard-scharff"`;
- `displacements` lacks an element of the target;
- a film is a single plane of atoms. Its thickness is then unknown, so give a periodic structure
  and a thickness;
- a pair in `repulsion` does not occur;
- `device` is `"cuda"` and there is no GPU, or MDAPY has no GPU part.

`MissingProperty` is raised when the atoms have no `element` column. A warning appears for energies
below 1000 eV.

## What the method leaves out

- **Binding of the atoms.** The atoms do not hold each other, so a slow ion moves too easily. We
  compared silicon ions in silicon with molecular dynamics in which all atoms move. At 300 eV, in a
  direction without channels, the ions stop 3 Å too deep, at a mean depth of 13 Å instead of 10 Å.
  Along ⟨110⟩ they go about three times too deep at 100 and at 300 eV. At high energies a few Å do
  not matter. Below 1 keV use [molecular dynamics](running.md) with [`set_pka`](running.md).
- **Damage.** Every ion meets the perfect target. At a high dose the damage closes the channels and
  the real profile is shallower.
- **Straggling of the electronic loss.** All ions at the same place and energy lose the same. This
  matters most for light ions.
- **Spectra of backscattered ions** of MeV energy, which need one rare collision among many ions.

## The method

The ion moves by Newton's equations in the repulsion of all atoms within the cutoff. An atom starts
to move when the ion comes near, feels the ion only, and keeps its kinetic energy when the ion has
left. This is the recoil interaction approximation ([Beardmore and Grønbech-Jensen
1999](../reference/references.md#beardmore1999); [Nordlund et al.
2016](../reference/references.md#nordlund2016)). The step is at most a tenth of the distance to the
atom that the ion approaches, and at most 0.2 Å.

No crystal is stored. Each atom that the ion comes near gets its thermal displacement from the seed,
the ion and the place of the atom. So an ion never meets the same surroundings twice, however small
the cell is.

An ion loses energy to electrons only between the first and the last atoms of the target, and only
if an atom is within 4 Å. Most of the way through a wide pore therefore costs nothing, but the first
4 Å behind each wall still count as solid. This matters only where the walls are thin, a few tens of Å. For
`"lindhard-scharff"` and `local`, the density of the atoms and the mean of the stopping are taken
over this part of the structure.

An ion has stopped when its kinetic energy stays below 5 eV over a path of 0.5 Å.

We checked the method in three ways. A single collision gives an atom the energy of the exact
scattering integral within 0.45 %. Ions that cross a thin film of silicon hit the same atoms as in
LAMMPS with forces between the ion and the atoms only, and give them the same energies within 1.5 %.
The energies of ions, atoms and electrons add up to the energy at the start: for silicon of 10 keV
in silicon and tungsten of 50 keV in tungsten, the mean difference is below 0.01 % and the largest
below 0.05 %.
