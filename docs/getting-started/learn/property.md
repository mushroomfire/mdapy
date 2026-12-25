# 6. A property of a material

In lesson 5 you computed the energy of a vacancy by hand, from two energies. Most
properties need many more computations, for example with strained boxes or displaced
atoms. MDAPY does all of them in one function, which takes a crystal and a calculator. In
this lesson you compute the elastic constants and the phonons of copper with the potential
of lesson 5. It takes seconds on a laptop.

## Relax the crystal

Start from a relaxed crystal, with no force on its atoms and no stress on its box.
`minimize` with `cell="full"` relaxes both:

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize

potential = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu")  # the cubic cell, 4 atoms
crystal = minimize(crystal, potential, cell="full", max_stress=1e-4).system
print(f"lattice parameter {crystal.box.matrix[0, 0]:.4f} Å")
```

```text
lattice parameter 3.6150 Å
```

## Elastic constants

`elastic_constants` strains the box a little in each independent way, relaxes the atoms
and computes the stress. The result is a 6 × 6 matrix in the order xx, yy, zz, yz, xz, xy.
A cubic crystal has only three independent constants:

```python
from mdapy.properties.elastic import elastic_constants

elastic = elastic_constants(crystal, potential)
c = elastic.constants  # GPa
print(f"C11 {c[0, 0]:.1f}, C12 {c[0, 1]:.1f}, C44 {c[3, 3]:.1f} GPa")
print(f"bulk modulus {elastic.bulk_modulus():.1f} GPa")
```

```text
C11 168.6, C12 121.6, C44 75.4 GPa
bulk modulus 137.3 GPa
```

At room temperature the measured values of copper are 168, 121 and 75 GPa. The potential
was fitted to them. The same result also contains the moduli along any direction, as
[Elastic constants](../../properties/elastic-constants.md) shows.

## Phonons

Phonons are the vibrations of the crystal. `phonons` displaces the atoms of one cell in a
supercell a little and computes the forces. From these force constants follow the vibrations at any
wave vector. The computation is fastest with the primitive cell, which has one atom here:

```python
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.visualization import plot

vibrations = phonons(primitive_cell(crystal), potential)
bands = vibrations.band_structure("fcc")  # Γ–X–U|K–Γ–L–W–X
dos = vibrations.dos(20)  # 20 × 20 × 20 wave vectors
print(f"highest frequency {bands.frequencies.max():.2f} THz")

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.band_structure(bands, ax=left)
    plot.phonon_dos(dos, ax=right)
    plot.save(fig, "images/copper-phonons", formats=("png",))
```

```text
highest frequency 8.39 THz
```

![The phonons of copper](images/copper-phonons.png)

*Left: the frequencies of the phonons along lines between special wave vectors. Right:
their density of states. There are three branches, two transverse and one longitudinal,
and they meet at Γ, where the crystal moves as a whole.*

Neutron scattering finds the transverse branches at X at 5.1 THz and the top of the
longitudinal branch at about 7.3 THz. The potential was fitted to energies and elastic
constants, not to phonons. It gives the first value correctly, but its longitudinal branch
is some 15 % too high.

## Heat in the vibrations

From the phonons, `thermal` computes the heat capacity of the crystal at each temperature.
In classical physics it is always 3 k<sub>B</sub> per atom. In quantum mechanics a
vibration of frequency ν contributes fully only when hν is well below k<sub>B</sub> T:

```python
import numpy as np

thermal = vibrations.thermal([50, 100, 300, 600])
classical = 3 * 8.617333e-5  # 3 k_B in eV/K, per atom
print(np.round(thermal.heat_capacity / classical, 3))
```

```text
[0.241 0.612 0.939 0.984]
```

These are the heat capacities at 50, 100, 300 and 600 K, divided by the classical value.
At room temperature copper is nearly classical. At 50 K most of its vibrations are frozen.

## Any calculator

These functions work with any calculator in place of `potential`, for example a
[MIRAP](../../simulation/potentials/mirap.md) or [NEP](../../simulation/potentials/nep.md)
model, the [DFT](../../dft/index.md) or LAMMPS. [Properties](../../properties/index.md)
lists all of them, from defect energies to melting points, and says which ones run
molecular dynamics.

## Try it

1. Compute the elastic constants with `relax=False`. The atoms then stay where the strain
   puts them. Why do the constants of copper not change?
2. Compute the elastic constants and the phonons of aluminum with `EAM.zhou(["Al"])` and
   a lattice constant of 4.05 Å. Is it softer than copper?

??? note "An answer"

    ```python
    clamped = elastic_constants(crystal, potential, relax=False)
    print(np.abs(clamped.constants - elastic.constants).max())  # 0: every atom of
    # fcc copper is a center of symmetry, so a strain moves no atom off its place

    aluminum = EAM.zhou(["Al"])
    al = build_crystal("fcc", 4.05, elements="Al")
    al = minimize(al, aluminum, cell="full", max_stress=1e-4).system
    c = elastic_constants(al, aluminum).constants
    print(f"C11 {c[0, 0]:.1f}, C12 {c[0, 1]:.1f}, C44 {c[3, 3]:.1f} GPa")
    top = phonons(primitive_cell(al), aluminum).band_structure("fcc").frequencies.max()
    print(f"highest frequency {top:.2f} THz")
    ```

    ```text
    C11 105.5, C12 59.8, C44 27.8 GPa
    highest frequency 9.09 THz
    ```

    Aluminum is softer, as its elastic constants show, but its highest frequency is
    above the 8.39 THz of copper. A frequency grows with the square root of the stiffness
    over the mass, and an aluminum atom has a mass of only 27 u, against 63.5 u for
    copper.

Next: [a nanoparticle melts](trajectories.md). See also [Elastic
constants](../../properties/elastic-constants.md), [Phonons](../../properties/phonons.md)
and [Properties](../../properties/index.md).
