# Densities and potentials on the grid

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

A self-consistent calculation gives the density of the electrons and their potential at
every point of a grid. This page shows how to draw such a field, integrate it, average it
over planes, and write it to a file or read it from one.

Six methods of an `ElectronicStructure` return such fields, each as a `VolumetricField`:

| Method | Field |
|---|---|
| `density()` | the density of the valence electrons |
| `magnetization()` | spin up minus spin down; with noncollinear spins, the component along a direction |
| `electrostatic_potential()` | the electrostatic potential energy of an electron |
| `kinetic_energy_density()` | the kinetic energy density of the bands |
| `elf()` | the electron localization function |
| `local_dos(low, high)` | the density of the states between two energies ([page](stm.md#the-local-density-of-states)) |

[`electronic_structure(system, dft)`](electronic-structure.md) runs the self-consistent
calculation once and returns the `ElectronicStructure`, called `structure` below. The
example draws the density of silicon and the magnetization of iron:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.visualization import render

silicon = build_crystal("diamond", 5.431, elements="Si")  # the cubic cell
structure = electronic_structure(silicon, DFT(500.0, kspacing=0.2, smearing="fixed"))
density = structure.density()  # e/Å³
density.integral()  # 32 valence electrons
surface = density.isosurface(0.45)
blue, red = "#4a92dd", "#d32b48"
render(
    silicon, "images/electronic-density.png", radius=0.45, mesh=surface, mesh_color=blue
)

iron = build_crystal("bcc", 2.83, elements="Fe")
dft = DFT(1200.0, kspacing=0.2, smearing="marzari-vanderbilt", magmoms={"Fe": 2.5})
m = electronic_structure(iron, dft).magnetization()  # μB/Å³
m.integral(), dft.last["magnetization"]  # the same
surface = m.isosurface(1.5)
render(
    iron,
    "images/electronic-magnetization.png",
    radius=0.25,
    mesh=surface,
    mesh_color=red,
)
```

![Valence density of silicon](images/electronic-density.png){ width="49%" }
![Magnetization of iron](images/electronic-magnetization.png){ width="49%" }

*Left: surface on which the valence density of silicon is 0.45 e/Å³. It surrounds the bonds
between neighboring atoms. Right: surface on which the magnetization of bcc iron is
1.5 μB/Å³. It surrounds the d shells of the atoms at the corner and the center of the
cubic cell.*

## What each field contains

**Density.** `density` contains both spins and, with ultrasoft and PAW pseudopotentials, the
augmentation charges. Its integral is the number of valence electrons.

**Magnetization.** The integral of `magnetization` is the moment of the cell. With
noncollinear spins it returns the component along `direction`, by default the direction of
the magnetization of the cell.

**Electrostatic potential.** `electrostatic_potential` is the Hartree potential of the
density plus the local part of the pseudopotentials, as an electron feels them, without
exchange and correlation. Its zero is the zero of the eigenvalues and of `fermi`: the mean
of the Hartree potential over the cell is zero. With the [dipole
correction](slabs.md#slabs-and-the-dipole-correction) of the calculator, it also contains
the sawtooth.

This is the potential of the pseudopotentials, not that of a real sample. For the images of an electron
microscope, `bonding_potential` returns what the [bonds](../analysis/electron-microscopy.md#bonds)
change in the potential of the atoms.

**Kinetic energy density.** `kinetic_energy_density` is ½ Σ f |∇ψ|² of the bands, for both
spins together. Its integral is their kinetic energy.

**Electron localization function.** `elf` shows where electrons form pairs. It is the
function of [Becke and Edgecombe (1990)](../reference/references.md#becke1990) in the form
of [Savin et al. (1992)](../reference/references.md#savin1992), [defined
below](#definition):

- near 1 where electrons are paired, in bonds, lone pairs and shells;
- ½ where they are as free as in a uniform gas, and about this value between the atoms of
  simple metals such as aluminum;
- small between shells and between the atoms of transition metals.

The kinetic energy density and the ELF are computed from the pseudo-wavefunctions of the
valence electrons, as in VASP and Quantum ESPRESSO:

<!-- skip-test -->
```python
elf = structure.elf()  # the silicon above
surface = elf.isosurface(0.85)
render(silicon, "images/electronic-elf.png", radius=0.45, mesh=surface, mesh_color=blue)
```

![Electron localization function of silicon](images/electronic-elf.png){ width="49%" }

*Surface on which the electron localization function of silicon is 0.85. It shows a pair
of electrons in the middle of each bond. The shell around each atom appears because the
pseudo-wavefunctions are smooth there and contain no core electrons.*

## Working with a field

A `VolumetricField` has these attributes and methods:

| Attribute or method | Type | Meaning |
|---|---|---|
| `values` | (n1, n2, n3) float64 | the field at the points origin + (i/n1) **a** + (j/n2) **b** + (k/n3) **c** of the box |
| `box` | `Box` | the box of the system |
| `unit` | str | `"e/Å^3"`, `"muB/Å^3"`, `"eV"`, `"eV/Å^3"` or `""` |
| `integral()` | float64 | the integral over the box, the mean of the values times the volume |
| `isosurface(level)` | `TriangleMesh` | the surface on which the field has the value `level`, continued across the periodic boundaries, for [`render`](../analysis/visualization/rendering.md) (`mesh=`) |
| `at(positions, width=0.5)` | (P,) float64 | the field at positions in Å, averaged around each with a Gaussian of standard deviation `width` in Å; `width=0` gives the field itself; at the atoms, this gives the [site potentials](../properties/charged-defects.md) |
| `planar_average(axis=2)` | tuple of (n,) float64 | the distance in Å of each plane of the grid that the other two box vectors span, and the mean of the field on that plane |

## Cube and VASP files

`read_volumetric` reads the atoms and the fields from cube files, which many programs
write, and from VASP's CHGCAR, CHG, AECCAR, PARCHG, LOCPOT and ELFCAR. `write_cube` writes
a field to a cube file for other programs. Neither needs a GPU:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.properties.electronic import VolumetricField, read_volumetric, write_cube
from mdapy.visualization import render

# a model density: 8 electrons in a Gaussian on each oxygen of MgO
crystal = build_crystal("rocksalt", 4.21, elements=["Mg", "O"])
points = np.stack(np.meshgrid(*[np.arange(48) / 48] * 3, indexing="ij"), axis=-1)
density, sigma = np.zeros((48, 48, 48)), 0.45
for oxygen in crystal["positions"][crystal["element"] == "O"]:
    apart = points - crystal.box.to_fractional(oxygen[None])[0]
    r = np.linalg.norm((apart - np.rint(apart)) @ crystal.box.matrix, axis=-1)
    density += 8 * np.exp(-(r**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2) ** 1.5
write_cube("mgo.cube", crystal, VolumetricField(density, crystal.box, "e/Å^3"))

system, fields = read_volumetric("mgo.cube")
field = fields["field"]
field.integral()  # 32 electrons
surface = field.isosurface(1.5)
render(
    system,
    "images/volumetric-cube.png",
    radius=0.45,
    mesh=surface,
    mesh_color="#4a92dd",
    mesh_alpha=0.6,
    view=(-3, 6, -2),
)
```

![Model density of MgO from a cube file](images/volumetric-cube.png){ width="49%" }

*Surface on which the model density read from the cube file is 1.5 e/Å³. It surrounds each
oxygen of MgO, and the magnesium atoms lie between.*

For a VASP calculation with spin:

<!-- skip-test -->
```python
system, fields = read_volumetric("CHGCAR")
fields["density"].integral()  # the valence electrons
fields["magnetization"].integral()  # the moment of the cell in Bohr magnetons

_, fields = read_volumetric("LOCPOT")
z, mean = fields["potential"].planar_average("z")  # eV
```

`read_volumetric` returns a `System`, periodic along the three vectors, and a dict of
`VolumetricField` with these names:

| File | Fields | Unit |
|---|---|---|
| cube | `field` | set by `unit` |
| CHGCAR, CHG, AECCAR, PARCHG | `density`; with spin `magnetization`, up minus down; noncollinear `magnetization_x`, `_y`, `_z`, along the axes of `SAXIS` | e/Å³, μB/Å³ |
| LOCPOT | `potential`; with spin `potential_up`, `potential_down`; noncollinear `potential` and `field_x`, `_y`, `_z` | eV |
| ELFCAR | `elf`; with spin `elf_up`, `elf_down` | |

VASP writes the density multiplied by the volume of the cell, and `read_volumetric`
divides by the volume. The potential is the one that VASP wrote, with exchange and
correlation (`LVTOT`) or without (`LVHAR`). A CHGCAR also contains the occupancies of the
augmentation charges and the moments of the atoms, which are not kept.

The parameters are:

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `path` | str or path | | the file, also compressed with gzip, bzip2, xz or zstd |
| `format` | str | from the name | `"cube"`, `"chgcar"` (also CHG, AECCAR and PARCHG), `"locpot"` or `"elfcar"`; by default found from the extension `.cube` or `.cub`, from the beginning of the name (`CHG`, `AECCAR`, `PARCHG`, `LOCPOT`, `ELFCAR`) or from an extension such as `.chgcar`. The VASP files look the same inside, so a file with another name needs `format` |
| `unit` | str | `"e/bohr^3"` | for a cube, the unit of its values: `"e/bohr^3"`, `"e/Å^3"`, `"muB/bohr^3"`, `"Ha"`, `"Ry"`, `"eV"`, `"Ha/bohr^3"` or `""` |
| `repeated` | bool | from the planes | for a cube, whether the last plane along each axis repeats the first |
| `elements` | sequence of str | | for a file of VASP 4, which does not name the elements, the element of each atom count |

### What a cube file leaves open

A cube file does not say what it contains, so MDAPY makes three assumptions:

- **The unit.** The values are read as a density in electrons per bohr³ unless `unit` says
  otherwise. A potential in rydberg, as Quantum ESPRESSO writes it, needs `unit="Ry"`.
  Densities are converted to e/Å³ or μB/Å³ and energies to eV. The lengths in the file are
  in bohr.
- **The period.** The grid is read as the grid of a periodic cell. This also applies to a
  molecule in a box, whose box is then repeated.
- **The last planes.** Some programs write the first plane of each axis again at the end.
  If the last planes equal the first within the digits of the file, they are left out. If
  they differ, the grid is kept as it is. Sometimes the planes do not tell: the field may
  not change there, as in vacuum, or a mirror plane between them may make them equal. If
  no axis tells, or the axes disagree, `read_volumetric` raises `InvalidParameter`, and
  you give `repeated`.

`write_cube(path, system, field)` writes the atoms, the origin and the grid in bohr, and
the values with six digits in e/bohr³, μB/bohr³, hartree, hartree/bohr³ or without a unit.
It does not repeat the last planes. The second line of the file records the unit and that
no plane is repeated, and `read_volumetric` uses this line, so you need neither `unit` nor
`repeated`.

### Files that are not read

These files raise `FileFormatError` with the line:

- a file that is damaged or cut short. The exception is a CHGCAR that ends exactly after a
  grid. It is read as a file with fewer grids, because nothing in the file tells how many
  there should be;
- a cube with several values at each point, or with molecular orbitals;
- a cube with negative numbers of points, because programs disagree on their meaning;
- a CHG with the densities of several steps of a molecular dynamics.

## Definition

The electron localization function of a density $n = \sum_s n_s$ and the kinetic
energy density of its bands $\tau = \frac12\sum_{b} f_b |\nabla\psi_b|^2$ is

$$
\mathrm{ELF} = \frac{1}{1 + \chi^2}, \qquad
\chi = \frac{\tau - \sum_s |\nabla n_s|^2/(8 n_s) + 5\times10^{-6}}
{\frac{3}{10}(6\pi^2)^{2/3}\sum_s n_s^{5/3}},
$$

in hartree atomic units. Here $|\nabla n_s|^2/(8 n_s)$ is von Weizsäcker's kinetic energy
density of a single orbital of each spin. The denominator is Thomas and Fermi's kinetic
energy density of the uniform gas, $\frac{3}{10}(3\pi^2)^{2/3} n^{5/3}$ without spin. The
small constant is the one of Quantum ESPRESSO and keeps the function near zero where the
density vanishes. Where a density is not positive, the function is zero. The gradients
come from the Fourier components of the density within its cutoff.

For magnetized spinors, that is, with noncollinear spins or a moment with spin-orbit
coupling, the two spins are defined along the magnetization $\mathbf m$ at each point,
$n_\pm = (n \pm |\mathbf m|)/2$. The von Weizsäcker term is then the lowest kinetic energy
density that spinor orbitals can have for the given density, magnetization and gradients,

$$
\tau_W = \sum_\pm \frac{|\nabla n_\pm|^2}{8 n_\pm}
+ \frac{\sum_a |\nabla m_a|^2 - |\nabla|\mathbf m||^2}{8 n},
$$

which is an eighth of the quantum Fisher information of the spin density matrix
$(n + \mathbf m\cdot\boldsymbol\sigma)/2$
([Braunstein and Caves 1994](../reference/references.md#braunstein1994)), just as
$|\nabla n|^2/(8n)$ is an eighth of the classical one.

The last term describes the turning of $\mathbf m$ and vanishes where $\mathbf m$ keeps
its direction. There the ELF equals the ELF of collinear spins along that direction, and
rotating all spins together does not change it. $\tau_W$ never exceeds $\tau$. For a
single spinor orbital, $\tau - \tau_W$ is the energy of its current alone.
