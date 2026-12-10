# 6. A property of a material

Lesson 5 computed the energy of a vacancy by hand, from two energies. Most properties of
a material take many more computations, strained boxes or displaced atoms, each relaxed;
MDAPY does them in one call, a function of a crystal and a calculator. This lesson gets
the elastic constants and the phonons of copper with the potential of lesson 5, in
seconds on a laptop.

## Relax the crystal

A property belongs to the crystal at rest, with no force on its atoms and no stress on
its box. `minimize` with `cell="full"` relaxes both:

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

`elastic_constants` strains the box a little in each way that differs, relaxes the
atoms in it and reads the stress. The constants are a 6 × 6 matrix in the order xx,
yy, zz, yz, xz, xy; a cubic crystal has three of its own:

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

Copper measures 168, 121 and 75 GPa at room temperature, the values the potential was
fitted to. The same result gives the moduli along any direction:
[Elastic constants](../../properties/elastic-constants.md).

## Phonons

`phonons` displaces each atom of a supercell a little and reads the forces: the force
constants, from which come the vibrations at any wave vector. The primitive cell of one
atom is the cheapest to give it:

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

*Three branches at each wave vector, two transverse and one longitudinal, which meet
at Γ, where the crystal moves as a whole. Neutron scattering finds the transverse
branches at X at 5.1 THz and the top of the longitudinal one at about 7.3 THz: the
potential, fitted to energies and elastic constants, gets the first and puts the
longitudinal branch some 15 % high.*

## Heat in the vibrations

The phonons give the heat capacity of the crystal, quantum mechanically: each mode
holds its full k<sub>B</sub> T only when its quantum of energy, hν, is well below
k<sub>B</sub> T:

```python
import numpy as np

thermal = vibrations.thermal([50, 100, 300, 600])
classical = 3 * 8.617333e-5  # 3 k_B in eV/K, per atom
print(np.round(thermal.heat_capacity / classical, 3))
```

```text
[0.241 0.612 0.939 0.984]
```

The heat capacity over its classical value 3 k<sub>B</sub> per atom, at 50, 100, 300 and
600 K: at room temperature copper is nearly classical; at 50 K most of its modes are
frozen.

## Any calculator

The calls take any calculator: a [NEP](../../simulation/potentials/nep.md) model, the
[DFT](../../dft/index.md) or LAMMPS, in place of `potential`. [Properties](../../properties/index.md)
lists them all, from defect energies to melting points, and those that run molecular
dynamics at a temperature.

## Try it

1. Compute the elastic constants with `relax=False`, the atoms kept where the strain
   puts them. Why does copper not change?
2. Compute the phonons of aluminium with `EAM.zhou(["Al"])` and a lattice parameter of
   4.05 Å. Is it softer than copper?

??? note "An answer"

    ```python
    clamped = elastic_constants(crystal, potential, relax=False)
    print(np.abs(clamped.constants - elastic.constants).max())  # 0: every atom of
    # fcc copper is a center of symmetry, so a strain moves no atom off its place

    aluminium = EAM.zhou(["Al"])
    al = build_crystal("fcc", 4.05, elements="Al")
    al = minimize(al, aluminium, cell="full", max_stress=1e-4).system
    c = elastic_constants(al, aluminium).constants
    print(f"C11 {c[0, 0]:.1f}, C12 {c[0, 1]:.1f}, C44 {c[3, 3]:.1f} GPa")
    top = phonons(primitive_cell(al), aluminium).band_structure("fcc").frequencies.max()
    print(f"highest frequency {top:.2f} THz")
    ```

    ```text
    C11 105.5, C12 59.8, C44 27.8 GPa
    highest frequency 9.09 THz
    ```

    Aluminium is softer, as its constants say, yet it vibrates faster than copper's
    8.39 THz: a frequency grows as the square root of a stiffness over a mass, and an
    atom of aluminium weighs 27 u against 63.5 u.

Next: [a nanoparticle melts](trajectories.md). See also
[Elastic constants](../../properties/elastic-constants.md),
[Phonons](../../properties/phonons.md) and [Properties](../../properties/index.md).
