# Densities and potentials on the grid

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md)</p>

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
| `unit` | str | `"e/Å^3"`, `"muB/Å^3"` or `"eV"` |
| `integral()` | float64 | the integral over the box, the mean of the values times the volume |
| `isosurface(level)` | `TriangleMesh` | the surface where the field crosses the level, across the periodic boundaries, for [`render`](../analysis/visualization/rendering.md) (`mesh=`) |
| `at(positions, width=0.5)` | (P,) float64 | the field at points in Å, averaged around each with a Gaussian of the standard deviation `width` in Å, 0 for the field itself: the [site potentials](../properties/charged-defects.md) of the atoms |
| `planar_average(axis=2)` | tuple of (n,) float64 | the distance in Å of each plane of the grid spanned by the other two box vectors, and the mean of the field on it |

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
