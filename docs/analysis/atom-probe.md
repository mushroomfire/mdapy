# Atom probe tomography

An atom probe takes a needle-shaped sample apart atom by atom. A high voltage on the needle makes the
field at its tip so strong that single atoms leave as ions. A detector records where each ion arrives,
and a reconstruction turns the hits back into the positions of the atoms. This gives the elements in a
volume of millions of atoms, but the picture is distorted: ions do not fly along straight lines, about
half of them are lost, and phases that lose their atoms at different fields magnify each other.

`mdapy.analysis.atom_probe` follows this chain for a structure that you know, for example the
precipitates from a [kinetic Monte Carlo of a vacancy](../simulation/vacancy-monte-carlo.md). `cut_tip` cuts a tip
out of a crystal or an alloy, `evaporate` lets its atoms leave one after the other and computes where
they hit the detector, and `reconstruct` builds the volume back. You can then see how far the reconstruction is from the truth. `reconstruct` also accepts measured hits, and
MDAPY reads [the files of atom probes](#measured-files).
If only the losses and the limited resolution matter, `degrade` applies them to a structure directly.
`evaporate` runs on the processor and on [NVIDIA and AMD GPUs](../simulation/gpu.md), the rest on the
processor.

The first example evaporates 12,000 atoms from an aluminum tip that points along [012]:

```python
import numpy as np
from mdapy.analysis import atom_probe
from mdapy.build import build_crystal
from mdapy.visualization import plot, render

aluminum = build_crystal("fcc", 4.05, elements="Al")
tip = atom_probe.cut_tip(aluminum, (0, 1, 2), radius=60, length=100, shank_angle=1.5)
hits = atom_probe.evaporate(tip, {"Al": 1.9}, 12000)  # 1.9 V/Å = 19 V/nm
hits  # DetectorHits(12000 ions, 9649 detected: Al 9649)

render(
    hits.remaining,
    "images/atom-probe-tip.png",
    color="surface_field",
    colormap="plasma",
    view=[0.6, -0.4, -1],
    box=False,
    width=560,
    height=560,
    legend="field (V/Å)",
)


def pole(hkl, compression=1.2):
    """Where a pole of the crystal lies on the detector: x and y in mm."""
    x, y, z = np.array([[1, 0, 0], [0, 2, -1], [0, 1, 2]]) @ hkl / [1, 5**0.5, 5**0.5]
    return 100 * np.array([x, y]) / (z + (compression - 1) * np.linalg.norm(hkl))


late = hits[2000:]  # after the tip has found its shape
with plot.style():
    fig, ax = plot.figure("single", 80)
    ax.plot(late.x[late.detected], late.y[late.detected], ".", ms=1.5, mew=0)
    for hkl in ((0, 0, 1), (0, 1, 1), (1, 1, 1), (-1, 1, 1)):
        name = "".join(str(i) if i >= 0 else rf"$\bar{{{-i}}}$" for i in hkl)
        ax.text(*pole(hkl), name, ha="center", va="center", color="C1")
    ax.set(xlabel="x (mm)", ylabel="y (mm)", aspect="equal")
    plot.save(fig, "images/atom-probe-map", formats=("png",))
```

![An aluminum tip colored by the field](images/atom-probe-tip.png){ width="44%" }
![The hits of an aluminum tip on the detector](images/atom-probe-map.png){ width="50%" }

*Left: the tip after 12,000 ions, seen from above and colored by the field. The field is highest at the
edges of the terraces, and the atoms leave from there. Right: the hits on the detector, 100 mm away.
Hardly any ion arrives around the poles of the large terraces, 001 and 111, and empty double lines run
between them. The labels are at the places where the crystal has these poles.*

## What the model predicts

The tip is a conductor, and every atom of its surface carries a charge. The atom whose field is largest
compared with its evaporation field leaves, the charges of the others adjust, and the ion flies in their
field. From this alone follow the poles and the empty lines of a map, the order in which two phases
evaporate, and the distortions that both cause in a reconstruction.

The model does not know everything that happens in an instrument:

- **The evaporation field is a number that you give for each element.** In reality it also depends on the
  neighbors of an atom ([Yao et al. (2015)](../reference/references.md#yao2015)). Therefore an effect of
  short-range order on the evaporation does not appear.
- **The voltage and the image compression are not predictions.** They depend on the whole needle and on
  the electrode in front of it, which the model does not contain. For the tip above, the voltage divided by
  the radius and the evaporation field is 0.7 without a shank, 1.2 with the default shank and 1.5 with a
  shank of 400 radii. Experiments give 2 to 8 for this field factor
  ([Gault et al. (2008)](../reference/references.md#gault2008)). Compare voltages only among tips of the
  same shape, and take the compression from the poles of a map.
- **Atoms keep their places until they leave.** They do not diffuse or relax. Molecular ions, several
  ions at once, laser pulses and oxides are not included.
- **Simulated tips are small.** Real tips have radii of 30 to 100 nm. On a smaller tip the terraces have
  fewer atoms, so the empty regions of the map are wider.

## Two phases

The next example puts a precipitate into the tip, a ball with a diameter of 24 Å. It is evaporated
twice, once with a lower and once with a higher evaporation field than aluminum, and reconstructed:

```python
alloy = build_crystal("fcc", 4.05, elements="Al", repeat=(24, 24, 48))
middle = alloy.box.matrix.sum(axis=0) / 2
near = np.linalg.norm(alloy["positions"] - middle, axis=1) < 12
alloy = alloy.with_columns(element=np.where(near, "Sc", "Al"))
# the precipitate is 15 Å above the center of the hemisphere
tip = atom_probe.cut_tip(
    alloy, (0, 0, 1), 40, 110, shank_angle=1.5, center=middle - [0, 0, 15]
)
samples = {"tip": tip}
for field in (1.6, 2.4):
    hits = atom_probe.evaporate(tip, {"Al": 1.9, "Sc": field}, 14000)
    samples[f"{field} V/Å"] = atom_probe.reconstruct(
        hits, atomic_volume=16.6, compression=1.2, radius=42, shank_angle=1.5
    )

with plot.style():
    fig, axes = plot.figure("double", 62, ncols=3)
    for ax, (name, sample) in zip(axes, samples.items()):
        x, y, z = sample["positions"].T
        for element in ("Al", "Sc"):
            slab = (abs(y) < 4) & (sample["element"] == element)
            ax.plot(x[slab], z[slab], ".", ms=2, mew=0)
        ax.set(
            aspect="equal", title=name, xlabel="x (Å)", xlim=(-40, 40), ylim=(-60, 2)
        )
    axes[0].set_ylabel("z (Å)")
    plot.save(fig, "images/atom-probe-precipitate", formats=("png",))
```

![A precipitate in a tip and in two reconstructions](images/atom-probe-precipitate.png)

*A slab 8 Å thick through the middle: the tip as it was, and the reconstructions for an evaporation field
of the precipitate of 1.6 and 2.4 V/Å, with 1.9 V/Å for aluminum. The precipitate with the lower field
forms a dip that focuses its ions, so its atoms lie too densely and mix with aluminum. With the higher
field it sticks out and appears 1.5 times too wide.*

Both reconstructions use the same settings. For the same tip of pure aluminum, these settings return the
places of the atoms with a mean error of 1.5 Å across the axis and 0.8 Å in depth.

## How large a tip

The tip must be longer than the part that evaporates. The hemisphere moves down with the ions, so a depth
$h$ needs a `length` of about `radius` + $h$ + 20 Å. If the tip is too short, `evaporate` warns that it is
used up. In fcc aluminum, a tip with a radius of 60 Å loses about 700 atoms for each Å of depth.

Below its atoms the tip continues as a cone without atoms, the shank, which carries charges too. Its
`shank` length is given in radii.

The time per ion grows with the number of charged atoms, and so with the surface of the tip. In the first
example about 5,000 atoms carry charges, and an ion takes 0.8 ms on four cores of an Apple M5.

`device="cuda"` runs `evaporate` on a GPU. An ion then takes between 0.5 and 1 ms on a Tesla V100,
almost independent of the size:

| Radius | Charges | Tesla V100 | 4 cores | 38 cores |
|---|---|---|---|---|
| 30 Å | 2,800 | 0.5 ms | 1.9 ms | 1.0 ms |
| 60 Å | 7,200 | 0.5 ms | 4.7 ms | 1.7 ms |
| 150 Å | 31,000 | 0.7 ms | 21 ms | 4.4 ms |
| 300 Å | 107,000 | 1.0 ms | 77 ms | 13 ms |

*Time per ion for aluminum tips that are 60 Å longer than their radius. The processor is that of the same
node, two Intel Xeon E5-2698 v4 with 40 cores.*

Below about 4,000 charges, four cores of the Apple M5 are faster than this GPU. The GPU computes in double
precision, so consumer GPUs, which are slow in it, gain less. The ions are those of the processor, in the
same order, until rounding decides between two equal sites of a crystal.

## Compression and radius { #compression-and-radius }

`reconstruct` needs the image compression factor $\xi$ and the radius of the tip. For measured hits, find
them in this order:

1. **The compression from two poles.** Look for the poles of the crystal on the map. For a pole at the
   angle $\theta$ from the axis of the tip, seen at the angle $\theta'$ on the detector,

    $$
    \xi = 1 - \cos\theta + \frac{\sin\theta}{\tan\theta'} .
    $$

2. **The radius from the planes.** Reconstruct with a first guess of the radius. Near a pole, the distance
   between the atomic planes must be that of the crystal. The depth is proportional to
   $1/(\eta R^2)$, with the efficiency $\eta$ of the detector.

The radius can be given in three ways: one number for a short run, `radius` with `shank_angle` for a tip
that becomes blunter with depth, or `field_factor` with `evaporation_field` to follow the voltage. In a
simulation the voltage jumps from ion to ion, so use one of the first two there.

Hits from an experiment go into `DetectorHits`, in the order in which they were recorded.
[Measured files](#measured-files) shows how to read them from a file:

```python
rng = np.random.default_rng(0)
x, y = rng.normal(0, 12, (2, 1000))  # mm, here only as an example
measured = atom_probe.DetectorHits(
    x, y, flight_length=90, element=["Al"] * 1000, voltage=np.linspace(4.0, 4.2, 1000)
)
sample = atom_probe.reconstruct(
    measured,
    atomic_volume={"Al": 16.6},
    compression=1.65,
    field_factor=3.3,
    evaporation_field=1.9,
    efficiency=0.57,
)
sample  # System: 1000 atoms (Al1000)
```

## Measured files { #measured-files }

Atom probes hand over their data in [POS and ePOS files](../reference/formats/pos.md), which
`mdapy.io.read` reads. A POS file contains the reconstructed positions and the mass-to-charge ratio of
each ion, but not the elements. These follow from a file of ranges, which says which part of the mass
spectrum belongs to which ion. `read_ranges` reads such files in the formats RRNG and RNG, and
`Ranges.atoms` gives each ion its element:

```python
from mdapy.elements import atomic_masses
from mdapy.io import read, write

# a file such as an instrument writes, made from the reconstruction above
probe = samples["2.4 V/Å"]
charge = np.where(probe["element"] == "Sc", 2, 1)
late = rng.exponential(0.05, len(probe))  # ions that leave late seem heavier
mass = atomic_masses(probe["element"]) / charge
write("alloy.pos", probe.with_columns(mass_to_charge=mass + late))
with open("alloy.rrng", "w") as f:
    f.write("""\
[Ions]
Number=2
Ion1=Al
Ion2=Sc
[Ranges]
Number=2
Range1=22.4 22.7 Vol:0.02500 Sc:1 Color:D32B48
Range2=26.9 27.2 Vol:0.01661 Al:1 Color:7BB4F5
""")

ions = read("alloy.pos")  # positions and mass_to_charge
ranges = atom_probe.read_ranges("alloy.rrng")
atoms = ranges.atoms(ions)  # with the columns element and ion

with plot.style():
    fig, ax = plot.figure("single", 55)
    ax.hist(ions["mass_to_charge"], bins=np.arange(22, 28, 0.02), color="0.3")
    for low, high, name, color in zip(
        ranges.low, ranges.high, ranges.name, ranges.color
    ):
        ax.axvspan(low, high, color=f"#{color}", alpha=0.4, lw=0, label=name)
    ax.set(xlabel="mass / charge (Da)", ylabel="ions", yscale="log")
    ax.legend()
    plot.save(fig, "images/atom-probe-spectrum", formats=("png",))
```

![The mass spectrum with its ranges](images/atom-probe-spectrum.png)

*The mass spectrum of the file. The colored parts are the two ranges. Scandium appears at half its mass
because its ions have two charges here. The ions in the tails of the peaks lie outside the ranges and stay
without an element.*

`atoms` contains only the ions inside a range. A molecular ion, such as AlO, becomes one atom of
aluminum and one of oxygen at the same place, so the composition is right, but the distance between
these two is zero. The column `ion` tells which atoms belong together. Look at the spectrum before you
trust a file of ranges, because the ranges were chosen by hand, and different people choose them
differently.

An ePOS file also contains the hits on the detector and the voltages. With them you can repeat the
reconstruction with your own settings:

<!-- skip-test -->
```python
atoms = ranges.atoms(read("measured.epos"))
measured = atom_probe.DetectorHits(
    atoms["detector_x"],
    atoms["detector_y"],
    flight_length=90,
    element=atoms["element"],
    voltage=atoms["voltage"] + atoms["pulse_voltage"],
)
```

With voltage pulses, the ion leaves at the sum of the two voltages. With laser pulses,
`pulse_voltage` is zero. The file does not contain the flight length. Take it from the description of
your instrument.

## The start of an ion { #the-start-of-an-ion }

By default an ion starts at rest from the place of its atom. Then its path depends only on the shape of the
tip, and not on the voltage, its charge or its mass. The empty lines between the poles are then sharper than
in measured maps. [Shaikh et al. (2026)](../reference/references.md#shaikh2026) describe two effects that
blur them, both with a random energy along the surface:

- `Lateral(mean, spread)` sends the ion off in a random direction along the surface. For aluminum they
  found a mean of 0.3 and a standard deviation of 0.095 eV.
- `RollUp(mean, spread)` first moves the atom on top of its neighbor with the largest charge. The ion
  leaves from there and keeps moving in the same direction. For nickel they found 0.155 eV for both.

These energies belong to 1 kV. The angle depends on the energy divided by the charge and the voltage, so
give `voltage=1.0` with them:

```python
blurred = atom_probe.evaporate(
    tip,
    {"Al": 1.9, "Sc": 1.9},
    500,
    emission=atom_probe.Lateral(0.3, 0.095),
    voltage=1.0,
)
```

At a finite `temperature`, the atom with the largest field does not always leave first. The atoms then
leave in a random order according to their rates.

## Loss and noise { #loss-and-noise }

A detector records about half of the ions, and the positions have errors. `degrade` applies both to a
structure without a tip. This is enough to find out how much of an order or of a cluster would be
left in a measurement. [He et al. (2024)](../reference/references.md#he2024) use this model for the
short-range order of alloys, with 57 % of the ions, 2.5 Å across the axis and 1 Å in depth:

```python
from mdapy.analysis import WarrenCowley

rng = np.random.default_rng(1)
alloy = build_crystal("l1_2", 3.6, elements=("Al", "Ni"), repeat=30)
element = np.array(alloy["element"])
some = rng.random(len(alloy)) < 0.6
element[some] = rng.permutation(element[some])  # part of the order is lost
alloy = alloy.with_columns(element=element)
order = WarrenCowley(cutoff=3.05)
order.compute(alloy)["Al", "Ni"]  # -0.052
for lateral, depth in ((0, 0), (1.0, 0.5), (2.5, 1.0)):
    seen = atom_probe.degrade(alloy, efficiency=0.57, lateral=lateral, depth=depth)
    order.compute(seen)["Al", "Ni"]  # -0.051, then -0.013, then -0.004
```

The loss alone does not change the parameter as long as the neighbors are counted within a distance. If
you count a fixed number of nearest neighbors instead, some of them come from the second shell when atoms
are missing, and the order appears weaker. The noise hides most of the order. How much it hides
depends on the order itself, so calibrate with a model that is ordered like your sample.

## Parameters

`cut_tip(system, direction, radius, length, *, shank_angle=0.0, center=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | System | | | the atoms. A periodic system is repeated as far as the tip reaches |
| `direction` | tuple of float64 | | | the Cartesian direction that becomes the axis of the tip |
| `radius` | float64 | | Å | the radius of the hemisphere |
| `length` | float64 | | Å | the length of the tip, with the hemisphere |
| `shank_angle` | float64 | 0.0 | ° | the angle between the axis and the side, below 45 |
| `center` | tuple of float64 | None | Å | the point of the system that becomes the center of the hemisphere. None is the center of the box |

`evaporate(tip, evaporation_fields, count, *, charge_states=1, emission=None, voltage=None, temperature=0.0, barrier=1.0, shank=60.0, shank_angle=None, half_angle=45.0, flight_length=100.0, fixed=None, cutoff=None, coordination=None, seed=0, device="cpu", progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `tip` | System | | | the atoms, in one piece, with the axis along z and the apex up |
| `evaporation_fields` | dict or (N,) float64 | | V/Å | the evaporation field of each element, or of each atom. Tables list V/nm: 10 V/nm = 1 V/Å |
| `count` | int64 | | | the number of ions. With 0 only the field of the tip is computed |
| `charge_states` | float64, dict or (N,) float64 | 1 | e | the charges of the ions. They matter only with `emission` |
| `emission` | Lateral or RollUp | None | eV | [how an ion starts](#the-start-of-an-ion). None is at rest |
| `voltage` | float64 | None | kV | the voltage that the energy of `emission` is compared with. None is the voltage at which each ion leaves |
| `temperature` | float64 | 0.0 | K | above 0 the atoms leave in a random order, by their rates |
| `barrier` | float64 | 1.0 | eV | the barrier without a field, for the rates |
| `shank` | float64 | 60.0 | radii | the length of the cone below the atoms. None is no cone, for a free particle |
| `shank_angle` | float64 | None | ° | the angle of this cone. None is the angle given to `cut_tip` |
| `half_angle` | float64 | 45.0 | ° | the edge of the detector. Ions beyond it are kept, with `detected` False |
| `flight_length` | float64 | 100.0 | mm | the distance to the detector |
| `fixed` | (N,) bool | None | | atoms that never leave. None is the lowest layer, 5.66 nearest-neighbor distances thick |
| `cutoff` | float64 | None | Å | the distance within which atoms are neighbors. None is 1.3 times the nearest-neighbor distance |
| `coordination` | int64 | None | | the neighbors of an atom inside. None is the most common number |
| `seed` | int64 | 0 | | the seed of the random numbers |
| `device` | str | `"cpu"` | | `"cuda"` for a GPU of NVIDIA or AMD |
| `progress`, `cancel` | callable, CancelToken | None | | [progress and cancellation](../structures/parallelism.md) |

The defaults of `cutoff` and `coordination` find the surface of fcc, hcp, bcc and diamond, and also that
of a Cu-Zr glass. For other structures, choose a `cutoff` between two shells of neighbors.

`reconstruct(hits, *, atomic_volume, compression, radius=None, shank_angle=None, field_factor=None, evaporation_field=None, efficiency=1.0, half_angle=None, form="wide")`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `hits` | DetectorHits | | | the ions, in the order in which they left. Only detected ones are used |
| `atomic_volume` | float64 or dict | | Å³ | the volume of an atom, for all or for each element |
| `compression` | float64 | | | the image compression factor $\xi$, from 1 to 2 |
| `radius` | float64 | None | Å | the radius of the tip, at the first ion if `shank_angle` is given |
| `shank_angle` | float64 | None | ° | the angle by which the radius grows with the depth |
| `field_factor`, `evaporation_field` | float64 | None | , V/Å | the radius follows the voltage: $R = V/(k F)$ |
| `efficiency` | float64 | 1.0 | | the share of the ions within the edge of the detector that it records |
| `half_angle` | float64 | None | ° | the angle at the edge of the detector, a circle. None is the outermost ion |
| `form` | str | `"wide"` | | `"wide"` is exact at any angle, `"small-angle"` is the classical form for a narrow detector |

`degrade(system, *, efficiency=1.0, lateral=0.0, depth=0.0, direction=(0, 0, 1), seed=0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `efficiency` | float64 | 1.0 | | the probability that an atom is kept |
| `lateral` | float64 | 0.0 | Å | the standard deviation of the displacement along each axis across `direction` |
| `depth` | float64 | 0.0 | Å | the standard deviation of the displacement along `direction` |
| `direction` | tuple of float64 | (0, 0, 1) | | the axis of the tip in the system |
| `seed` | int64 | 0 | | the seed of the random numbers |

`read_ranges(path)` and `write_ranges(path, ranges)` take the format from the extension, `.rrng` or
`.rng`. You can also make the ranges yourself: `Ranges(low, high, composition, name=None, volume=None, color=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `low`, `high` | (K,) float64 | | Da | the limits of each range. `low` belongs to it, `high` does not |
| `composition` | K dicts | | | the atoms of an ion, such as `{"Al": 1, "O": 1}`. Empty for noise |
| `name` | K str | None | | the names. None takes the formulas |
| `volume` | (K,) float64 | None | Å³ | the volume of an ion, 0 where it is not known. None is 0 for all |
| `color` | K str | None | | six hexadecimal digits, or None |

## Results

`evaporate` returns a `DetectorHits`, with one entry for each ion in the order in which they left.
`hits[mask]` selects ions. `hits.map(bins=200, width=None)` counts the detected ions in squares and
returns the counts, with x along the first axis, and the edges in mm.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `x`, `y` | (M,) float64 | mm | the place on the detector. NaN for an ion that does not fly towards it |
| `detected` | (M,) bool | | whether the ion is within `half_angle` |
| `element` | (M,) str | | the element, if the tip has the column |
| `voltage` | (M,) float64 | kV | the voltage at which the ion left |
| `direction` | (M, 3) float64 | | the direction at the end of the flight |
| `atom` | (M,) int64 | | the index of the atom in the tip |
| `site` | (M, 3) float64 | Å | the place of the atom in the tip |
| `flight_length` | float64 | mm | the distance to the detector |
| `remaining` | System | | what is left of the tip, with the columns `atom`, the index in the tip, and `surface_field` in V/Å. The field is NaN for atoms inside |

`cut_tip`, `reconstruct` and `degrade` return a `System`. In a tip and in a reconstruction, the apex is at
the origin and the sample lies below it. A reconstruction has the columns `element`, `voltage` and `atom`
if the hits have them. A degraded system has the column `atom`, the index in the original one.

A `Ranges` has the attributes `low`, `high`, `composition`, `name`, `volume` and `color`.
`ranges.atoms(ions)` returns a `System` with the columns of the ions, `element`, and `ion`, the index of
the ion. `ranges.find(mass_to_charge)` returns the index of the range of each value, and -1 outside.

## Errors

`InvalidParameter` is raised

- when the box of the tip is periodic, or the tip is not one piece;
- when an element has no evaporation field. MDAPY contains no table, because the values in the
  literature differ;
- when no atom may leave, or no atom has fewer neighbors than `coordination`;
- when a tip that does not come from `cut_tip` has a `shank` but no `shank_angle`;
- when `reconstruct` gets no radius or more than one, when ions lie outside `half_angle`, or when the
  edge of the detector lies beyond the side of the cap;
- when ranges are empty or overlap, or a composition contains something that is not an element;
- when a number is out of range.

`FileFormatError` is raised for a file of ranges that does not follow its format, with the line, and
`UnsupportedFormat` when its name ends in neither `.rrng` nor `.rng`. The errors of POS and ePOS files
are on [their page](../reference/formats/pos.md#errors).

`CalculationFailed` is raised when the charges do not converge, which happens if atoms almost coincide,
and `MemoryError` when they do not fit into the memory of the GPU. `evaporate` warns when the tip is
used up and when ions fall back onto it. Such ions count as not detected.

## Definition

**Charges.** The surface atoms and the elements of the shank carry charges $q_i$ that bring all of them to
the voltage $V$ of the tip:

$$
\frac{1}{4\pi\varepsilon_0}\Bigl(\sum_{j\ne i}\frac{q_j}{r_{ij}} + \frac{3.921}{\sqrt{A_i}}\,q_i\Bigr) = V .
$$

The second term is the potential of a charge on itself. With this value a flat lattice of charges acts as
a smooth sheet. $A_i$ is the area of an atom, $\sqrt3 d^2/2$ with the nearest-neighbor distance $d$. The
models of [Rolland et al. (2015)](../reference/references.md#rolland2015),
[Klaes et al. (2021)](../reference/references.md#klaes2021) and
[Shaikh et al. (2026)](../reference/references.md#shaikh2026) also place a charge on each surface atom and
determine the charges from Robin's equation for the field at the surface, whereas MDAPY requires equal
potentials.

**Surface.** At the start, an atom belongs to the surface if it has fewer neighbors than atoms inside and
lies off the center of the atoms around it by more than a quarter of $d$. Later, the neighbors of an atom that leaves
join the surface. The normal $\mathbf n_i$ points from the center of the atoms within $2.55d$ to the atom.

**Order.** The field above an atom is $F_i = 2\,\mathbf n_i\cdot\mathbf E_i$, with the field $\mathbf E_i$
of the other charges at the atom. All fields are proportional to $V$. The atom with the largest
$f_i = F_i/F_{\mathrm e,i}$ leaves, at the voltage where its field reaches the evaporation field
$F_{\mathrm e,i}$. At a temperature $T$, an atom leaves with the probability

$$
p_i \propto \exp\Bigl[-\frac{C}{k_{\mathrm B}T}\Bigl(1-\frac{f_i}{f_{\max}}\Bigr)\Bigr],
$$

with the `barrier` $C$. After each ion, the charges within $5.66d$ are solved again. All charges are solved
together whenever a quarter of their number has left. Between these solutions the fields are accurate to
0.1 to 0.3 %.

**Flight.** The equation of motion in the field of the charges is integrated with the adaptive method of
Dormand and Prince to a distance of 30 lengths of the shank. The error in the direction is about 10⁻³ degrees.

**Reconstruction.** An ion seen at the angle $\theta'$ comes from the angle
$\theta = \theta' + \arcsin[(\xi-1)\sin\theta']$ on a spherical cap of the radius $R$ ([Gault et al.
(2011)](../reference/references.md#gault2011)). Each ion moves the cap down by

$$
\Delta h = \frac{\Omega/\eta + (S_{\mathrm{cap}}-S)\,\Delta R}{S},\qquad
S = \pi R^2\sin^2\theta_{\mathrm D},\quad S_{\mathrm{cap}} = 2\pi R^2(1-\cos\theta_{\mathrm D}),
$$

with the atomic volume $\Omega$, the efficiency $\eta$ and the angle $\theta_{\mathrm D}$ of the edge of the
detector. $S$ is the area of the cap projected along the axis, because the volume between a cap and the
same cap moved down is this area times the distance. With it, an ideal projection is returned exactly.
The atom is placed at $z = -h - R(1-\cos\theta)$. In the form `"small-angle"`
([Gault et al. (2008)](../reference/references.md#gault2008)), the distance from the axis is $\xi R\tan\theta'$.

The charges were tested against the field of a conducting spheroid and against dense solutions in NumPy, the flights
against Coulomb orbits in closed form, and the order at a temperature against the probabilities above.

!!! quote "Please cite"
    [Rolland et al. (2015)](../reference/references.md#rolland2015) for simulations with charges on the surface atoms, [Shaikh et al. (2026)](../reference/references.md#shaikh2026) for `Lateral` and `RollUp`, [Gault et al. (2011)](../reference/references.md#gault2011) for the reconstruction, and [He et al. (2024)](../reference/references.md#he2024) for `degrade`.

## See also

- [POS and ePOS](../reference/formats/pos.md) describes the files of atom probes.
- [Warren–Cowley parameters](warren-cowley.md) measure the chemical short-range order.
- [Spatial binning](spatial-binning.md) computes composition profiles.
- [Scanning transmission electron microscopy](scanning-microscopy.md) shows the columns of atoms in the
  same structure.
