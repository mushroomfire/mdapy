# STM images

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#stm-images)</p>

A scanning tunneling microscope (STM) moves a sharp tip a few Å above a surface and measures
the current of the electrons that tunnel between them. The image shows electrons and not
atoms, so a bright spot is not always an atom, and the image can change with the voltage.
`stm` computes the image of a slab from its [electronic structure](electronic-structure.md),
in the approximation of Tersoff and Hamann
([1983](../reference/references.md#tersoffhamann1983),
[1985](../reference/references.md#tersoffhamann1985)): the current is proportional to the
density, at the place of the tip, of the states between the Fermi level and the voltage.

The example is the (001) surface of silicon. Its top atoms join in pairs, the dimers, and each
dimer is tilted. The script builds six layers with four dimers, lets the atoms relax, and
computes the image of the filled states at −2 V and that of the empty states at +0.6 V:

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.simulation import minimize
from mdapy.transform import replicate
from mdapy.visualization import plot

# six layers of Si(001), 2 × 2 dimers on top, hydrogen on the bonds cut below
a = 5.47
crystal = build_crystal("diamond", a, elements="Si", repeat=(2, 2, 2),
                        orientation=((1, 1, 0), (-1, 1, 0), (0, 0, 1)))  # fmt: skip
positions = crystal["positions"][8:].copy()  # ordered by z, then y, then x
top, bottom = positions[-4:], positions[:4]
top[:, 1] += 0.77 * np.array([1, 1, -1, -1])  # two rows of atoms meet
top[:, 2] += -0.35 + 0.37 * np.array([1, -1, -1, 1])  # neighbors tilt in turn
hydrogen = [bottom + [0, 1.21, -0.85], bottom - [0, 1.21, 0.85]]
width = crystal.box.matrix[0, 0]
slab = mdapy.System(np.vstack([positions, *hydrogen]),
                    mdapy.Box(np.diag([width, width, 23.0])),
                    elements=["Si"] * 24 + ["H"] * 8)  # fmt: skip

options = dict(smearing="gaussian", sigma=0.05)
slab = minimize(slab, DFT(350.0, kpoints=(2, 2, 1), **options), max_force=0.03).system

dft = DFT(350.0, kpoints=(4, 4, 1), dipole_correction="z", **options)
structure = electronic_structure(slab, dft)
filled = structure.stm(-2.0, mesh=8)  # V
empty = structure.stm(0.6, mesh=8)

atoms = replicate(slab, (2, 2, 1))["positions"]
depth = atoms[:, 2].max() - atoms[:, 2]
upper, lower = atoms[depth < 0.3], atoms[(depth > 0.3) & (depth < 1.0)]
with plot.style():
    fig, axes = plot.figure("double", 75, ncols=2)
    for ax, scan, title in zip(axes, (filled, empty), ("−2 V", "+0.6 V")):
        plot.stm(scan.constant_current(4.0), ax=ax, repeat=(2, 2))
        ax.plot(upper[:, 0], upper[:, 1], "o", color="#d32b48", ms=5)
        ax.plot(lower[:, 0], lower[:, 1], "o", color="#4a92dd", ms=3)
        ax.set_title(title)
    plot.save(fig, "images/stm-silicon", formats=("png",))
```

![STM images of Si(001) at two voltages](images/stm-silicon.png)

*Constant-current images of the same surface, with the upper (red) and the lower (blue) atom of
each dimer. Left: at −2 V the filled states show the upper atoms, in zigzag. Right: at +0.6 V
the empty states show the lower atoms instead. PBE; 5 minutes on a V100, most of it for the
relaxation.*

## The voltage

`bias` is the voltage of the sample in V, as most experiments give it:

- **Negative**: electrons tunnel from the sample, and the image shows its filled states from
  `bias` up to the Fermi level.
- **Positive**: electrons tunnel into the sample, and the image shows its empty states up to
  `bias`.

The edges of this window are not sharp. They have the width `sigma`, by default the width of
the smearing of the calculator, so states up to about twice `sigma` outside the window still
count. Use a `sigma` much smaller than the voltage, and for small voltages a denser `mesh` as
well.

An insulator has no states in its gap, and a voltage that reaches none of them raises
`InvalidParameter`. The voltage counts from the Fermi level of the calculation, which is the top of
the valence bands with `smearing="fixed"` and lies in the gap with a smearing. In an
experiment the doping decides where it is, so shift the voltage if they differ. Also remember
that PBE gaps are too small.

## Two kinds of image

`stm` returns a `TunnelingScan`, the density of these states from 1.5 to 10 Å above the
topmost atom. It gives both kinds of image, as often as you like and without another
calculation:

<!-- skip-test -->
```python
image = filled.constant_height(5.0)  # Å: the density there, e/Å³
image = filled.constant_current(5.0)  # Å: the height of the tip that keeps the current
image = filled.constant_current(density=1e-6)  # e/Å³: the same, for a density
image.values  # (n1, n2)
plot.stm(image, repeat=(3, 3))
```

- **Constant height**: the tip stays at one height, and the image is the density.
- **Constant current**: the tip moves up and down so that the density stays the same, and the
  image is its height. Most experiments work this way. Give either the height at which the
  average density is taken, or the density itself. Where the tip would have to go closer than
  the lowest height of the scan, as over a deep hole, the image is NaN.

An experiment gives the current in nA, and this theory does not say which height belongs to
it, because that depends on the tip. Compare the pattern of the image and how it changes with
the voltage and the height, not its absolute height.

## Parameters

```text
ElectronicStructure.stm(bias, *, side="upper", mesh=None, sigma=None, axis=None)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `bias` | float64 | | V | the voltage of the sample, not 0 |
| `side` | str | `"upper"` | | the surface: `"upper"` faces the vacuum along the box vector across it, `"lower"` is the other one |
| `mesh` | int32 or (3,) int32 | 0.15 1/Å apart | | the wave vectors along each reciprocal vector, in a mesh through Γ. One integer applies to both directions along the surface |
| `sigma` | float64 | of the calculator | eV | the width of the edges of the window; 0 for sharp edges, the default with `smearing="fixed"` |
| `axis` | int32 or str | of the dipole correction, or z | | the box vector across the vacuum |

`plot.stm(image, *, ax=None, repeat=(3, 3), colormap="gray")` draws an image, bright where
the density is high or the tip is far out. It looks along the box vector across the vacuum
from its end, with **a** to the right. This is also true for `side="lower"`, whose image is
then seen through the slab.

## Results

A `TunnelingScan` has these attributes:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `density` | (C, Z, n1, n2) float64 | e/Å³ | the density of the states. With collinear spins, a second component is spin up minus spin down; with magnetized spinors, three more are its components along x, y and z |
| `heights` | (Z,) float64 | Å | the heights above the topmost atom, 0.1 apart |
| `vectors` | (2, 3) float64 | Å | the vectors of the cell of the surface. Point (i, j) lies at (i/n1) **a** + (j/n2) **b** |
| `bias`, `side`, `sigma` | | V, –, eV | as given |
| `mesh` | (3,) int32 | | the numbers of wave vectors |
| `work_function` | float64 | eV | the work function of this side |

Its methods `constant_height(height, *, polarization=None)` and
`constant_current(height=None, *, density=None, polarization=None)` return a
`TunnelingImage`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `values` | (n1, n2) float64 | e/Å³ or Å | the image of one cell |
| `vectors` | (2, 3) float64 | Å | as above |
| `unit` | str | | `"e/Å^3"` or `"Å"` |
| `height` | float64 | Å | the height given, NaN for a density |
| `level` | float64 | e/Å³ | the average density of the image, or that which the tip follows |
| `bias` | float64 | V | the voltage |

**A magnetic tip** sees the spins of the surface. `polarization` is the polarization of its
electrons, from −1 to 1, and the image is that of n + **P** · **m**
([Wortmann et al. 2001](../reference/references.md#wortmann2001)). With collinear spins give
a number; with noncollinear spins give a vector.

## Converging an image

- **The slab.** Leave at least 15 Å of vacuum. `stm` warns below 10 Å and refuses less than
  5 Å. With two different surfaces, use the [dipole
  correction](slabs.md#slabs-and-the-dipole-correction), so that each has its own vacuum
  level.
- **The mesh.** A small voltage picks few states, so an image needs a denser mesh than the
  energy. Graphene and graphite need a mesh whose numbers are multiples of 3, because their
  states at the Fermi level are at the corner K of the Brillouin zone. Increase `mesh` until
  the image no longer changes. Only this second step is repeated, not the self-consistent
  field.
- **The cutoff** that is right for the energy is enough. Plane waves of a low cutoff describe
  the vacuum badly, but MDAPY uses them only up to 2.5 Å, as [explained
  below](#from-the-surface-to-the-tip). If even there they are poor, `stm` warns and asks for
  a higher `encut`.

## The local density of states

`local_dos(low, high, *, mesh=None, sigma=None)` gives the density of the states between two
energies, in eV from the Fermi level, in the whole cell and for any system, not only slabs. It
is a [`VolumetricField`](fields.md#working-with-a-field) and shows where the electrons of a
band or of a defect level are:

<!-- skip-test -->
```python
from mdapy.properties.phonons import primitive_cell

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
bulk = electronic_structure(silicon, DFT(500.0, kspacing=0.2, smearing="fixed"))
edge = bulk.local_dos(-0.5, 0.0, mesh=12)  # the top of the valence bands, e/Å³
edge.integral()  # the number of these states
```

`mesh` and `sigma` mean the same as above, with one integer for all three directions. The
field contains both spins and, with ultrasoft and PAW pseudopotentials, the augmentation
charges. Its integral is the number of states in the window. Far from the atoms it has the
noise of the plane waves, so use `stm` for images.

## From the surface to the tip

The density falls by a factor of 10 or more for each Å away from the surface. Plane waves cannot
follow this far: with a cutoff that is good for energies, noise of a constant size
covers the corrugation from about 4 Å on.

Therefore MDAPY takes the plane waves only up to 2.5 Å above the topmost atom and continues
each state from there. Along the surface a state is a sum of waves $a_{\mathbf q}(z)\,
e^{i\mathbf q\cdot\mathbf r}$. In the vacuum the potential depends almost only on the height,
so that each of them follows

$$
a_{\mathbf q}'' = \left[q^2 + \frac{2m}{\hbar^2}\left(U(z) - E\right)\right] a_{\mathbf q} ,
$$

where $U(z)$ is the average, over the plane at height $z$, of the potential in which the
states were computed, and joins the vacuum level of this side. MDAPY takes the solution that
decays. With spin-orbit coupling or noncollinear spins, the two spins are those along the
average exchange field at 2.5 Å.

Compared with plane waves of a very high cutoff, the average density at 3 to 6 Å agrees within
3 % for aluminum, graphene and a sheet of iron, and a single atom on aluminum appears with its
height right to 0.05 Å ([comparison](verification.md#stm-images)).

**Functionals.** With [DFT+U](functionals.md) and [r2SCAN](functionals.md), the
orbital-dependent terms act near the atoms, where the electrons are. They are gone at 2.5 Å,
and the same comparison finds the same agreement. The exact exchange of HSE06 is not a
potential that a plane average could replace, so `stm` refuses HSE06. `local_dos` takes all of
them.

## What the theory leaves out

- **The tip.** It is a single round orbital. Real tips also have p and d orbitals, which
  often make the image sharper. On close-packed metals such as Al(111), the computed
  corrugation is 0.04 Å at 4 Å and 0.015 Å at 5 Å, while experiments have seen up to 0.3 Å.
  [Wintterlin et al. (1989)](../reference/references.md#wintterlin1989) explain it by the
  forces between the tip and the surface.
- **The field of the tip** and the change of the potential with the voltage. Keep the voltage
  small against the work function.
- **The decay of the current with the energy** is contained in the states, but each counts
  the same whatever the density of states of the tip.

## Errors

| Method | `InvalidParameter` for | `CalculationFailed` when |
|---|---|---|
| `stm` | a `bias` of 0, one that reaches the vacuum level, or one without any state; another `side`; a negative `sigma`; a mesh that is not one or three positive integers; an `axis` that [`work_function`](slabs.md#work-functions) refuses; less than 5 Å of vacuum; HSE06, a [charged cell](charged-cells.md), a [fixed total moment](fixed-moment.md), an [excited state](excited-states.md) or [constrained moments](constraints.md) | a band does not converge, or the bands do not reach the voltage |
| `local_dos` | energies that are not finite or not in order; a negative `sigma`; a mesh as above; constrained moments | a band does not converge, or the bands do not reach `high` |
| `constant_height` | a height outside the scan; a `polarization` above 1, of the wrong shape or for states without spin | |
| `constant_current` | both or neither of height and density; a density that is not positive, or that the scan reaches nowhere or beyond its highest height; a `polarization` as above | |

## See also

- [Slabs, dipoles and work functions](slabs.md) explains how to set up a surface.
- [Densities and potentials on the grid](fields.md) shows how to draw the local density of
  states.
