# Densities and potentials on the grid

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

`density`, `magnetization`, `electrostatic_potential`, `kinetic_energy_density` and
`elf` give the fields of the self-consistent field on its grid, each a
`VolumetricField`: integrate it, cut an isosurface for a picture, average it over planes
or write it to a file. These are methods of an `ElectronicStructure`, the result of [`electronic_structure(system, dft)`](electronic-structure.md), which runs the self-consistent field once; `structure` below is one.
The density of silicon and the magnetization of iron:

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

*Left: where the valence density of silicon is 0.45 e/Å³, on the bonds between
neighboring atoms. Right: where the magnetization of bcc iron is 1.5 μB/Å³, in the
d shells of its atoms, at the corner and the center of the cubic cell.*

`density` holds both spins and, with ultrasoft and PAW pseudopotentials, the
augmentation charges, as the field mixes it; it integrates to the valence electrons.
`electrostatic_potential` is the Hartree potential of that density and the local part
of the pseudopotentials, as an electron feels them, without exchange and correlation:
the potential the eigenvalues and `fermi` are measured in, with the zero of the
self-consistent field, where the Hartree potential averages to zero over the cell. With
the calculator's [dipole correction](slabs.md#slabs-and-the-dipole-correction)
it holds its sawtooth too.

`kinetic_energy_density` is ½ Σ f |∇ψ|² of the bands of the field, both spins; it
integrates to their kinetic energy. `elf` is the electron localization function of
[Becke and Edgecombe (1990)](../reference/references.md#becke1990) in the form of
[Savin et al. (1992)](../reference/references.md#savin1992), near 1 where electrons pair,
in bonds, lone pairs and shells, ½ where they are as free as in a uniform gas, and small
between shells and in metals' interstices ([below](#definition)). Both are of the
pseudo-wavefunctions of the valence, as VASP's and Quantum ESPRESSO's are:

<!-- skip-test -->
```python
elf = structure.elf()  # the silicon above
surface = elf.isosurface(0.85)
render(silicon, "images/electronic-elf.png", radius=0.45, mesh=surface, mesh_color=blue)
```

![Electron localization function of silicon](images/electronic-elf.png){ width="49%" }

*Where the electron localization function of silicon is 0.85: a pair of electrons at the
middle of each bond, and a shell around each atom, where the pseudo-wavefunctions,
without the core electrons, are smooth.*

| Attribute or method | Type | Meaning |
|---|---|---|
| `values` | (n1, n2, n3) float64 | the field at the points origin + (i/n1) **a** + (j/n2) **b** + (k/n3) **c** of the box |
| `box` | `Box` | the box of the system |
| `unit` | str | `"e/Å^3"`, `"muB/Å^3"`, `"eV"`, `"eV/Å^3"` or `""` |
| `integral()` | float64 | the integral over the box, the mean of the values times the volume |
| `isosurface(level)` | `TriangleMesh` | the surface where the field crosses the level, across the periodic boundaries, for [`render`](../analysis/visualization/rendering.md) (`mesh=`) |
| `at(positions, width=0.5)` | (P,) float64 | the field at points in Å, averaged around each with a Gaussian of the standard deviation `width` in Å, 0 for the field itself: the [site potentials](../properties/charged-defects.md) of the atoms |
| `planar_average(axis=2)` | tuple of (n,) float64 | the distance in Å of each plane of the grid spanned by the other two box vectors, and the mean of the field on it |

## Cube and VASP files

`read_volumetric` reads the atoms and the fields of a cube file, which many programs
write, and of VASP's CHGCAR, CHG, AECCAR, PARCHG, LOCPOT and ELFCAR. `write_cube` writes
a field to a cube, for other programs. Neither needs a GPU:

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

*Where the model density read from the cube is 1.5 e/Å³, around
each oxygen of MgO, with the magnesium atoms between.*

Of a calculation of VASP with spin:

<!-- skip-test -->
```python
system, fields = read_volumetric("CHGCAR")
fields["density"].integral()  # the valence electrons
fields["magnetization"].integral()  # the moment of the cell in Bohr magnetons

_, fields = read_volumetric("LOCPOT")
z, mean = fields["potential"].planar_average("z")  # eV
```

It returns a `System`, periodic along the three vectors, and a dict of
`VolumetricField`:

| File | Fields | Unit |
|---|---|---|
| cube | `field` | that of `unit` |
| CHGCAR, CHG, AECCAR, PARCHG | `density`; with spin `magnetization`, up less down; noncollinear `magnetization_x`, `_y`, `_z`, along the axes of `SAXIS` | e/Å³, μB/Å³ |
| LOCPOT | `potential`; with spin `potential_up`, `potential_down`; noncollinear `potential` and `field_x`, `_y`, `_z` | eV |
| ELFCAR | `elf`; with spin `elf_up`, `elf_down` | |

VASP writes the density times the volume of the cell, which is divided out. The
potential is what VASP wrote, with the exchange and correlation or without
(`LVTOT`, `LVHAR`). The occupancies of the augmentation charges and the moments of the
atoms that stand between the grids of a CHGCAR are not kept.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `path` | str or path | | the file, also compressed with gzip, bzip2, xz or zstd |
| `format` | str | from the name | `"cube"`, `"chgcar"` (also CHG, AECCAR and PARCHG), `"locpot"` or `"elfcar"`; the name tells it by `.cube` or `.cub`, by its beginning (`CHG`, `AECCAR`, `PARCHG`, `LOCPOT`, `ELFCAR`) or by an extension as `.chgcar`. The grids of VASP look the same inside, so another name needs `format` |
| `unit` | str | `"e/bohr^3"` | of a cube, the unit of its values: `"e/bohr^3"`, `"e/Å^3"`, `"muB/bohr^3"`, `"Ha"`, `"Ry"`, `"eV"`, `"Ha/bohr^3"` or `""` |
| `repeated` | bool | from the planes | of a cube, whether its last plane along each axis is its first again |
| `elements` | sequence of str | | of a file of VASP 4, the element of each atom count |

A cube does not say what it holds, so three things are assumed:

- **The unit.** The values are taken as a density in electrons per bohr³ unless `unit`
  says otherwise; a potential in rydberg, as Quantum ESPRESSO writes, needs `unit="Ry"`.
  Densities become e/Å³ or μB/Å³ and energies eV. The lengths of a cube are in bohr.
- **The period.** The grid is taken to divide a periodic cell. That of a molecule in a box
  is read the same way: its box is then repeated.
- **The last planes.** Some programs write the first plane of each axis again at the end.
  When the last planes equal the first to the digits of the file, they are left out;
  when they differ, the grid is taken as it is. Planes in vacuum, where the field does not
  change, and equal planes that a mirror between them explains tell nothing; where nothing
  tells, or the axes differ, `InvalidParameter` asks for `repeated`.

`write_cube(path, system, field)` writes the atoms, the origin and the grid in bohr and
the values with six digits, in e/bohr³, μB/bohr³, hartree or without a unit. The last
planes are not repeated. The second line of the file says both, and
`read_volumetric` goes by it.

A damaged file, or one cut short, raises `FileFormatError` with the line. A CHGCAR that
ends exactly after a grid reads as one with fewer grids, as nothing in it tells how many
there should be. Three kinds of cubes are refused: those with several values at each point, those
of molecular orbitals, and those with negative numbers of points, whose meaning programs disagree on; so is a CHG with
the densities of several steps of a molecular dynamics.

## Definition

The electron localization function of a density $n = \sum_s n_s$ and the kinetic
energy density of its bands $\tau = \frac12\sum_{b} f_b |\nabla\psi_b|^2$ is

$$
\mathrm{ELF} = \frac{1}{1 + \chi^2}, \qquad
\chi = \frac{\tau - \sum_s |\nabla n_s|^2/(8 n_s) + 5\times10^{-6}}
{\frac{3}{10}(6\pi^2)^{2/3}\sum_s n_s^{5/3}},
$$

in hartree atomic units: $|\nabla n_s|^2/(8 n_s)$ is the kinetic energy density of a
single orbital of each spin (von Weizsäcker's) and the denominator that of the uniform
gas (Thomas and Fermi's), $\frac{3}{10}(3\pi^2)^{2/3} n^{5/3}$ without spin. The small
constant is Quantum ESPRESSO's, which keeps the function near zero where the density
vanishes; it is zero where a density is not positive. The gradients come from the
Fourier components of the density on its sphere.

Of magnetized spinors, with noncollinear spins or a moment with spin-orbit coupling, the
spins are those along the magnetization $\mathbf m$ at each point,
$n_\pm = (n \pm |\mathbf m|)/2$, and the von Weizsäcker term is the least kinetic energy
density that spinor orbitals of the density and magnetization there and their gradients
can have,

$$
\tau_W = \sum_\pm \frac{|\nabla n_\pm|^2}{8 n_\pm}
+ \frac{\sum_a |\nabla m_a|^2 - |\nabla|\mathbf m||^2}{8 n},
$$

an eighth of the quantum Fisher information of the spin density matrix
$(n + \mathbf m\cdot\boldsymbol\sigma)/2$
([Braunstein and Caves 1994](../reference/references.md#braunstein1994)), as
$|\nabla n|^2/(8n)$ is an eighth of the classical one. Its last term, of the turning of
$\mathbf m$, vanishes where $\mathbf m$ keeps its direction: there the ELF is that of
collinear spins along it, which a rotation of all the spins does not change. It never
exceeds $\tau$: of one spinor orbital $\tau - \tau_W$ is the energy of its current alone.
