# Electronic structure

!!! warning "Under development"
    The electronic structure comes from MDAPY's [plane-wave DFT](../potentials/dft.md),
    which is new and runs on a GPU. Its results are those of Quantum ESPRESSO on the
    same input, as [below](#how-the-results-compare-with-quantum-espresso).

`mdapy.properties.electronic.electronic_structure(system, calculator)` runs the
self-consistent field of a crystal once with the calculator
[`DFT`](../potentials/dft.md), and then gives the energies of the electrons at any wave
vectors in the potential of that density: band structures along a path through the
Brillouin zone and densities of states; and its fields on the grid, the density, the
magnetization and the electrostatic potential.

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
dft = DFT(500.0, kspacing=0.2, smearing="fixed")  # eV, 1/Å
structure = electronic_structure(silicon, dft)

structure.energies([0.5, 0.0, 0.5])  # eV relative to the Fermi level, at X
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # states per eV of the cell, 14 × 14 × 14 wave vectors

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.electronic_bands(bands, ax=left)
    plot.electronic_dos(dos, ax=right)
    plot.save(fig, "images/electronic-silicon", formats=("png",))
```

![Electronic structure of silicon](images/electronic-silicon.png)

*The bands of silicon along Γ–X–U|K–Γ–L–W–X with PBE, and the density of states
beside them: four valence bands below the Fermi level at the top of the valence
bands at Γ, the gap above it, and four conduction bands.*

A metal and a magnet take the same calls, with a smearing and with first magnetic
moments:

<!-- skip-test -->
```python
import numpy as np

aluminium = primitive_cell(build_crystal("fcc", 4.04, elements="Al"))
dft = DFT(500.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)
structure = electronic_structure(aluminium, dft)
bands = structure.band_structure("fcc", bands=8)
dos = structure.dos(18, bands=8)

iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
dft = DFT(1200.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1,
          magmoms={"Fe": 2.5})  # fmt: skip
structure = electronic_structure(iron, dft)
bands = structure.band_structure("bcc", bands=16)  # Γ–H–N–Γ–P–H|P–N
# up and down, (2, F), from 8 eV below the Fermi level: the 3s and 3p
# semicore states of the pseudopotential lie far lower
dos = structure.dos(energies=np.linspace(-8.0, 6.0, 1401), bands=16)
```

![Electronic structure of aluminium](images/electronic-aluminium.png)

*The bands of aluminium, close to those of free electrons, and its density of
states, which rises as the square root of the energy from the bottom of the band.*

![Electronic structure of iron](images/electronic-iron.png)

*The bands of ferromagnetic iron, 2.26 Bohr magnetons per atom, up in solid and
down in dashed lines, the d bands of the two spins split by 2 to 3 eV at Γ, and the
density of states of the two spins, up to the right and down to the left.*

Spin-orbit coupling and noncollinear moments take the same calls. Their bands are
spinors, one set of them, each holding one electron: `energies` has S = 1 and twice
the bands of a field without spin.

<!-- skip-test -->
```python
tungsten = primitive_cell(build_crystal("bcc", 3.17, elements="W"))
options = dict(kspacing=0.3, smearing="marzari-vanderbilt", sigma=0.1)
plain = electronic_structure(tungsten, DFT(1000.0, **options))
dft = DFT(1000.0, spin_orbit=True, pseudopotentials="pd-fr", **options)
coupled = electronic_structure(tungsten, dft)  # coupled.spinors is True

with plot.style():
    fig, ax = plot.figure("single")
    plot.electronic_bands(plain.band_structure("bcc", bands=10), ax=ax, color="0.65")
    plot.electronic_bands(coupled.band_structure("bcc", bands=20), ax=ax)  # (1, P, 20)
    plot.save(fig, "images/electronic-tungsten", formats=("png",))
```

![Bands of tungsten with spin-orbit coupling](images/electronic-tungsten.png)

*The bands of bcc tungsten without spin-orbit coupling, gray, and with it, blue. The threefold d level at Γ, 1.4 eV below the Fermi level, parts into four states at −1.57 eV and two at −1.06 eV; that at P, at −3.1 eV, into four and two 0.6 eV apart; crossings along the lines open into gaps.*

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | `System` | | the crystal, periodic along a, b and c, with an `element` column; best its [primitive cell](phonons.md) |
| `calculator` | `DFT` | | the [DFT](../potentials/dft.md) whose self-consistent field gives the density; with a communicator of several processes, they share the wave vectors ([below](#results)) |

The self-consistent field runs on the mesh of k-points of the calculator, with its
smearing, symmetry and every other setting, as `DFT.compute` runs it. Its density
then stays fixed: the energies at other wave vectors come from one step of the
bands in its potential, every band converged to a residual norm of 1e-6 hartree, as
Quantum ESPRESSO's `calculation = "bands"`. As many wave vectors are solved
together as fit a share of the memory of the GPU.

## Results

`electronic_structure` returns an `ElectronicStructure`. Wave vectors are in units of
the reciprocal lattice vectors of the cell: $\mathbf k = (h, k, l)$ is
$h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$, with
$\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$. Energies are in eV relative to the
Fermi level of the self-consistent field; with fixed occupations, to its highest
occupied level.

| Attribute or method | Type | Meaning |
|---|---|---|
| `system` | `System` | the crystal |
| `fermi` | float64 | the Fermi level of the self-consistent field in eV |
| `spins` | int32 | 2 with collinear spin, else 1 |
| `spinors` | bool | whether the bands are spinors, of spin-orbit coupling or noncollinear `magmoms`, each holding one electron |
| `bands` | int32 | the number of bands of the self-consistent field |
| `energies(k, *, bands=None)` | (S, K, B) or (S, B) float64 | the energies at K wave vectors or one, ascending; S = 2 with collinear spin, up then down |
| `band_structure(path, *, points=51, bands=None)` | `ElectronicBandStructure` | the energies along a path |
| `dos(mesh=None, *, energies=None, sigma=None, bands=None)` | `ElectronicDOS` | the density of states |
| `thermal(temperatures, *, mesh=None)` | `ElectronicThermalProperties` | the free energy, entropy and heat capacity of the electrons excited across the Fermi level, per atom |
| `density()` | `VolumetricField` | the density of the valence electrons on the grid, e/Å³ |
| `magnetization(direction=None)` | `VolumetricField` | with spin, the magnetization density, spin up less spin down; of noncollinear spins its component along `direction`; μB/Å³ |
| `electrostatic_potential()` | `VolumetricField` | the electrostatic potential energy of an electron, eV |
| `kinetic_energy_density()` | `VolumetricField` | the kinetic energy density of the bands, ½ Σ f \|∇ψ\|², eV/Å³ |
| `elf()` | `VolumetricField` | the electron localization function, from 0 to 1 |
| `projected_dos(mesh=None, *, energies=None, sigma=None, bands=None)` | `ProjectedDOS` | the density of states projected on the pseudo-orbitals of the atoms |
| `populations()` | `OrbitalPopulations` | the electrons of the pseudo-orbitals of the atoms, and with spin their moments |
| `unfold(primitive, path, *, points=51, bands=None)` | `UnfoldedBandStructure` | the bands of a supercell unfolded onto a path of a primitive cell |
| `bader()` | `BaderResult` | Bader's charge, volume and with spin moment of each atom |
| `work_function(axis=None)` | (2,) float64 | of a slab, the work functions of its upper and lower surfaces, eV |
| `dielectric(mesh=None)` | `DielectricResponse` | of an insulator, the high-frequency dielectric tensor and the Born effective charges |
| `phonons(supercell, *, mesh=None, symmetry=None)` | [`Phonons`](phonons.md#results) | harmonic phonons by density-functional perturbation theory, on the wave vectors of a supercell (experimental) |
| `mesh_error(fold=2)` | `MeshError` | the error of the energy of the field from its mesh of wave vectors, eV per atom (experimental) |
| `magnetic_anisotropy(directions, *, mesh=None)` | [`MagneticAnisotropy`](magnetic-anisotropy.md#results) | of collinear spins, the energy of magnetic anisotropy by the force theorem |

`bands` is the number of bands from the lowest, by default that of the
self-consistent field, which holds a few empty ones above the occupied: ask for
more to see more of the conduction bands.

**Band structures.** `path` is that of the [phonons](phonons.md): `"auto"` for
the standard path of any crystal from its symmetry by
[seekpath](https://seekpath.readthedocs.io), `"sc"`, `"fcc"`, `"bcc"` or
`"hexagonal"` for that of the lattice in the orientation `build_crystal` gives, or
the sections of a path by hand, `[[("Γ", (0, 0, 0)), ("X", (0.5, 0, 0.5))], ...]`.
`points` is the number of wave vectors on each line, its ends included.

| Attribute | Type | Meaning |
|---|---|---|
| `k` | (P, 3) float64 | the wave vectors |
| `distances` | (P,) float64 | their distance along the path in 1/Å |
| `energies` | (S, P, B) float64 | the energies in eV relative to `fermi`, ascending at each wave vector |
| `fermi` | float64 | the Fermi level in eV; `energies + fermi` are the eigenvalues |
| `labels` | tuple of (float64, str) | the distance and label of each special point; where the path breaks, the two labels join, as in `"U\|K"` |

**Densities of states.** The energies on a mesh through Γ of `mesh` wave vectors
along each reciprocal lattice vector give the density by the linear tetrahedron
method, or with a Gaussian of width `sigma` eV for each state. The default mesh is
the smallest with at most 0.15 1/Å (2π included) between neighbors along each
reciprocal lattice vector. It follows the lengths of the reciprocal vectors, and so
the choice of the cell: 14 × 14 × 14 for the primitive cell of silicon whose vectors
make 60° with each other, 16 × 14 × 14 for that of `primitive_cell` above, whose
vectors make 90° and 120°. A mesh that the symmetry maps onto itself, as the first,
needs the fewest wave vectors solved. Only one wave vector of each
set that the symmetry operations of the self-consistent field relate is solved,
and of k and −k one, which have the same energies; without the symmetry, k and −k
alone. Magnetized spinors break time reversal: their sets are those of the magnetic
group, k related to R^T k by an operation and to −R^T k by one joined with time
reversal, and without the symmetry k and −k are both solved.
`energies` are where the density is given, by default 1001 from 0.5 eV
(and 3 `sigma`) below the lowest band to the lowest energy of the highest band:
above that, states of higher bands are missing.

| Attribute | Type | Meaning |
|---|---|---|
| `energies` | (F,) float64 | energies in eV relative to `fermi` |
| `dos` | (S, F) float64 | states per eV of the cell; with collinear spin, up then down, else both spins together |
| `fermi` | float64 | the Fermi level of the self-consistent field in eV |
| `mesh` | (3,) int32 | the number of wave vectors along each reciprocal lattice vector |

Below the Fermi level the density holds the electrons of the cell, to the accuracy
of the mesh: 8 for the two atoms of silicon, whose gap is empty. The Fermi level is
that of the self-consistent field, on its own mesh and with its smearing; a finer
mesh for the density of states places the states a little differently around it.
Gaussians of width $\sigma_\text{SCF}/\sqrt 2$ on the mesh of the field, with
`smearing="gaussian"`, hold its occupations exactly: their integral up to the Fermi
level is the number of electrons, and with spin the difference of the two its
magnetization.

`plot.electronic_bands(bands, ax=None, color=None)` and
`plot.electronic_dos(dos, ax=None)` of
[`mdapy.visualization.plot`](../visualization/plots.md) draw them, the density with
the energies upward to put beside the bands.

**Electrons at a temperature.** In a metal, heat excites electrons from below the Fermi
level to above it, which adds to the free energy, the entropy and the heat capacity of the
crystal, most where the density of states at the Fermi level is high. `thermal` gives
them per atom at each temperature, with the chemical potential that keeps the number of
electrons, from the density of states of the self-consistent field, which the temperature
does not change; the [quasi-harmonic approximation](quasi-harmonic.md) adds them to those
of the vibrations at each volume:

<!-- skip-test -->
```python
from mdapy import units

hot = electronic_structure(aluminium, dft).thermal(np.arange(0, 3001, 250))
hot.free_energy  # eV per atom: -0.0028 at 750 K, -0.044 at 3000 K
hot.heat_capacity / units.BOLTZMANN  # Boltzmann constants per atom: 0.17 at 1500 K
```

The density of states comes by the linear tetrahedron method, on a mesh through Γ of
`mesh` wave vectors along each reciprocal lattice vector, by default the fewest with at
most 0.05 1/Å between neighbors: finer than that of `dos`, because the integrals over
the Fermi surface converge only as the square of the spacing. The bands must reach 20 kT
above the chemical potential at the highest temperature, where the occupations are
e<sup>−20</sup>; where those of the field do not, `thermal` solves half as many more, as
often as it takes, up to six times.

| Attribute | Type | Meaning |
|---|---|---|
| `temperatures` | (T,) float64 | the temperatures in K |
| `free_energy` | (T,) float64 | the free energy of the excited electrons in eV per atom, 0 at 0 K |
| `energy` | (T,) float64 | their energy in eV per atom, 0 at 0 K |
| `entropy` | (T,) float64 | their entropy in eV/K per atom |
| `heat_capacity` | (T,) float64 | their heat capacity at constant volume in eV/K per atom |
| `chemical_potential` | (T,) float64 | the chemical potential of the electrons in eV relative to `fermi` |

**Densities and potentials.** The fields of the self-consistent field on its grid of
the density:

<!-- skip-test -->
```python
from mdapy.visualization import render

silicon = build_crystal("diamond", 5.431, elements="Si")  # the cubic cell
structure = electronic_structure(silicon, DFT(500.0, kspacing=0.2, smearing="fixed"))
density = structure.density()  # e/Å³
density.integral()  # 32 valence electrons
render(
    silicon, "images/electronic-density.png", radius=0.45, mesh=density.isosurface(0.45)
)

iron = build_crystal("bcc", 2.83, elements="Fe")
dft = DFT(1200.0, kspacing=0.2, smearing="marzari-vanderbilt", magmoms={"Fe": 2.5})
m = electronic_structure(iron, dft).magnetization()  # μB/Å³
m.integral(), dft.last["magnetization"]  # the same
render(iron, "images/electronic-magnetization.png", radius=0.25, mesh=m.isosurface(1.5))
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
the calculator's [dipole correction](../potentials/dft.md#slabs-and-the-dipole-correction)
it holds its sawtooth too.

`kinetic_energy_density` is ½ Σ f |∇ψ|² of the bands of the field, both spins; it
integrates to their kinetic energy. `elf` is the electron localization function of
[Becke and Edgecombe (1990)](../../reference/references.md#becke1990) in the form of
[Savin et al. (1992)](../../reference/references.md#savin1992), near 1 where electrons pair,
in bonds, lone pairs and shells, ½ where they are as free as in a uniform gas, and small
between shells and in metals' interstices ([below](#definition)). Both are of the
pseudo-wavefunctions of the valence, as VASP's and Quantum ESPRESSO's are:

<!-- skip-test -->
```python
elf = structure.elf()  # the silicon above
render(silicon, "images/electronic-elf.png", radius=0.45, mesh=elf.isosurface(0.85))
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
| `isosurface(level)` | `TriangleMesh` | the surface where the field crosses the level, across the periodic boundaries, for [`render`](../visualization/rendering.md) (`mesh=`) |
| `planar_average(axis=2)` | tuple of (n,) float64 | the distance in Å of each plane of the grid spanned by the other two box vectors, and the mean of the field on it |

**Work functions.** The work function of a surface is the energy from the Fermi level up
to the vacuum level, the electrostatic potential energy of an electron in the vacuum far
from it. A slab whose two surfaces differ needs the calculator's
[dipole correction](../potentials/dft.md#slabs-and-the-dipole-correction), across its
vacuum; the potential is then flat on both sides of the slab, at two vacuum levels:

<!-- skip-test -->
```python
import mdapy

# aluminium (111), four layers stacked ABCA, oxygen in the fcc hollows of the top
a, layer = 4.04 / np.sqrt(2), 4.04 / np.sqrt(3)
box = mdapy.Box(
    [[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 3 * layer + 0.7 + 16.0]]
)
sites = [[0, 0, 0], [1 / 3, 1 / 3, 0], [2 / 3, 2 / 3, 0], [0, 0, 0], [1 / 3, 1 / 3, 0]]
heights = np.array([0, 1, 2, 3, 3]) * layer + [0, 0, 0, 0, 0.7] + 2.0
slab = mdapy.System(np.array(sites) @ box.matrix + np.outer(heights, [0, 0, 1]), box,
                    elements=["Al"] * 4 + ["O"])  # fmt: skip

options = dict(kpoints=(12, 12, 1), smearing="marzari-vanderbilt", sigma=0.1)
structure = electronic_structure(slab, DFT(600.0, **options, dipole_correction="z"))
w = structure.work_function()  # [4.68, 4.04] eV: the oxygen side, then the clean side
z, v = structure.electrostatic_potential().planar_average()  # Å, eV
plain = electronic_structure(slab, DFT(600.0, **options))
z, v0 = plain.electrostatic_potential().planar_average()
plain.work_function()  # [4.33, 4.33] eV: the middle of the vacuum
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(z, v - structure.fermi, label="with the dipole correction")
    ax.plot(z, v0 - plain.fermi, ls="--", label="without")
    ax.set_ylim(-3, 6)
    ax.text(11.3, w[0] + 0.3, f"oxygen side: {w[0]:.2f} eV", fontsize="x-small")
    ax.text(
        23.2, w[1] - 0.6, f"clean side: {w[1]:.2f} eV", fontsize="x-small", ha="right"
    )
    plot.save(fig, "images/electronic-work-function", formats=("png",))
```

![Electrostatic potential across a slab](images/electronic-work-function.png)

*The electrostatic potential energy of an electron averaged over the planes of four
layers of aluminium (111) with oxygen on top, from the Fermi level. With the dipole
correction the vacuum is flat on both sides of the jump of the sawtooth, at 4.68 eV above
the oxygen and 4.04 eV below the clean side. Without it a false field slopes across the
vacuum, and its middle gives 4.33 eV for both.*

`work_function` gives the work function of the upper surface of the slab in the cell,
which faces the vacuum along the box vector, and of the lower one. With the dipole
correction the vacuum levels are the planar averages next to the jump of its sawtooth,
on either side of it, and `axis` is that of the correction. Without it, `axis` (z by
default) is the box vector across the vacuum, and the vacuum level is the planar average
in the middle of the widest gap between the atoms, the same for both surfaces: right for
a slab alike on both sides, whose potential is flat there.

**Projections on the atoms.** The states project on the pseudo-orbitals of the atoms
that the pseudopotentials hold (3s, 4s, 3p and 3d of iron, for one), made orthonormal
as Löwdin did, with the overlap of ultrasoft and PAW pseudopotentials, as Quantum
ESPRESSO's `projwfc.x` makes them. `projected_dos` gives the density of states of each
atom and pseudo-orbital, its m together, as `dos` gives the whole, and `populations`
the electrons of each in the self-consistent field, and with spin its moment:

<!-- skip-test -->
```python
iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
dft = DFT(1200.0, kspacing=0.2, smearing="marzari-vanderbilt", magmoms={"Fe": 2.5})
structure = electronic_structure(iron, dft)
populations = structure.populations()
populations.channels  # ((0, '3S', 0), (0, '3P', 1), (0, '3D', 2), (0, '4S', 0))
populations.populations  # electrons: 1.98, 6.00, 6.84, 0.96
populations.moments  # μB: 0.00, 0.00, 2.41, -0.06

pdos = structure.projected_dos(energies=np.linspace(-8.0, 6.0, 1401), bands=16)
d = pdos.channels.index((0, "3D", 2))
with plot.style():
    fig, ax = plot.figure("single")
    for s, sign, style in ((0, 1, "-"), (1, -1, "--")):  # up, then down below
        ax.plot(pdos.energies, sign * pdos.dos[s], color="0.6", ls=style)
        ax.plot(pdos.energies, sign * pdos.projected[s, d], ls=style)
    plot.save(fig, "images/electronic-projected", formats=("png",))
```

![Projected density of states of iron](images/electronic-projected.png)

*The density of states of ferromagnetic iron, up above and down below, gray, and that of
its 3d pseudo-orbital, which holds nearly all of it within 5 eV of the Fermi level: its
up states filled, its down states half empty, the 2.4 μB of the 3d.*

Spinors project on each pseudo-orbital with spin up and with spin down, and on the
states $|l\,j\,m_j\rangle$ of the orbitals of fully relativistic pseudopotentials, as
`projwfc.x` does: their channels carry j in the label, `(0, "5D5/2", 2)` and
`(0, "5D3/2", 2)` of gold. The moments of magnetized spinors on scalar-relativistic
pseudo-orbitals are vectors, (C, 3); with fully relativistic ones there are none.

| Attribute | Type | Meaning |
|---|---|---|
| `channels` | tuple of (int32, str, int32) | the atom, the label of its pseudo-orbital (of a fully relativistic one with its j, `"5D5/2"`) and its l of each channel |
| `projected` | (S, C, F) float64 | of `ProjectedDOS`: the density of each channel, per eV |
| `dos`, `energies`, `fermi`, `mesh` | | of `ProjectedDOS`: as `ElectronicDOS` |
| `populations` | (C,) float64 | of `OrbitalPopulations`: the electrons of each channel, both spins |
| `moments` | (C,) or (C, 3) float64 or `None` | of `OrbitalPopulations`: with collinear spin the electrons up less down of each channel; of magnetized spinors on scalar-relativistic pseudo-orbitals the vector of each; μB |
| `of_atoms()` | (N,) float64 | of `OrbitalPopulations`: the electrons of each atom |
| `spilling` | float64 | the mean of the part of each state outside the pseudo-orbitals: of the bands asked for in `ProjectedDOS`, of the occupied states in `OrbitalPopulations` |

The pseudo-orbitals span the states near the atoms; the states far above the Fermi
level, and those between the atoms, spill out of them, so that the channels add up to
the whole density less the spilling. The density of each channel with the tetrahedron
method weighs each tetrahedron by the mean of the weights at its corners; the states of
a degenerate set share their projections equally, which the eigensolver would split at
random. With the symmetry of the field, one wave vector of each star is solved and the
operations carry its projections to the atoms they move; the projections of spinors, whose
spin turns with the operations, are solved at every wave vector.

**Unfolded bands.** The bands of a supercell, of an alloy or a crystal with a defect,
fold into its small Brillouin zone. `unfold` carries them back onto a path through the
zone of the primitive cell: at each wave vector of that path every state of the
supercell, with its spectral weight, the part of it that has the translational
symmetry of the primitive cell at that wave vector:

<!-- skip-test -->
```python
silicon = build_crystal("diamond", 5.431, elements="Si")
primitive = primitive_cell(silicon)
cell = build_crystal("diamond", 5.431, elements="Si", repeat=(2, 1, 1))
elements = list(cell["element"])
elements[0] = "C"  # one carbon atom among 16
alloy = cell.with_columns(element=elements)

structure = electronic_structure(alloy, DFT(400.0, kspacing=0.25, smearing="fixed"))
unfolded = structure.unfold(primitive, "fcc", points=31, bands=40)
a = unfolded.spectral(np.linspace(-13.0, 5.0, 1801))  # (1, P, 1801) per eV
with plot.style():
    fig, ax = plot.figure("single")
    plot.unfolded_bands(unfolded, ax=ax, size=6.0)
    ax.set_ylim(-13, 5)
    plot.save(fig, "images/electronic-unfolded", formats=("png",))
```

![Unfolded bands of carbon in silicon](images/electronic-unfolded.png)

*The bands of 15 silicon atoms and one carbon atom unfolded onto the path of silicon's
primitive cell, each state a dot of area proportional to its weight: along most of the
path the bands of silicon, as on the first picture; near X, L and W the bands of
silicon split, and faint states with little weight anywhere lie between them.*

`primitive` is the primitive cell whose lattice vectors the box of the system is an
integer combination of, here `primitive_cell` of the crystal without its defect;
`path`, `points` and `bands` are those of `band_structure` in that cell. `bands`
counts the bands of the supercell, a multiple of those of the primitive cell: 40 here
for 16 atoms, the 32 occupied and 8 empty.

| Attribute or method | Type | Meaning |
|---|---|---|
| `k` | (P, 3) float64 | the wave vectors, in units of the reciprocal lattice vectors of the primitive cell |
| `distances` | (P,) float64 | their distance along the path in 1/Å |
| `energies` | (S, P, B) float64 | the energies of the supercell in eV relative to `fermi`, ascending at each wave vector |
| `weights` | (S, P, B) float64 | the spectral weight of each state, from 0 to 1 |
| `fermi` | float64 | the Fermi level in eV |
| `labels` | tuple of (float64, str) | the distance and label of each special point |
| `spectral(energies, sigma=0.05)` | (S, P, F) float64 | the spectral function, the weights of the states with a Gaussian of width `sigma` eV each, per eV |

In a perfect crystal the weights are 0 or 1: each state of the supercell is a state
of the primitive cell at one of the wave vectors that fold onto its own, and the
weights of a state over those wave vectors add up to 1. A defect mixes them, and the
weights spread. The states of a degenerate set share their weights equally.
`plot.unfolded_bands(unfolded, ax=None, color=None, size=4.0)` draws each state of a
weight above 1 % as a dot of area `size` times its weight in points², with spin up and
down in two colors.

**Bader charges.** `bader()` shares the valence density among the atoms by the surfaces
of zero flux of its gradient ([Bader 1990](../../reference/references.md#bader1990)):
the basin of each maximum, the points from which the density rises to it. Each atom gets
the electrons of its basin, the charge its valence less those, and its volume:

<!-- skip-test -->
```python
import mdapy
from mdapy.transform import replicate
from mdapy.visualization import render

# rutile
a, c, u = 4.594, 2.959, 0.305
box = mdapy.Box(np.diag([a, a, c]))
fractions = [[0, 0, 0], [0.5, 0.5, 0.5], [u, u, 0], [1 - u, 1 - u, 0],
             [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5]]  # fmt: skip
rutile = mdapy.System(
    np.array(fractions) @ box.matrix, box, elements=["Ti"] * 2 + ["O"] * 4
)
structure = electronic_structure(rutile, DFT(1000.0, smearing="gaussian", sigma=0.05))
bader = structure.bader()
bader.charges  # e: 2.27 on Ti, -1.13 on O
bader.volumes  # Å³: 7.2 and 12.0
charged = replicate(rutile.with_columns(bader_charge=bader.charges), (3, 3, 1))
render(charged, "images/electronic-bader.png", color="bader_charge", colormap="coolwarm",
       value_range=(-2.5, 2.5), legend="Bader charge (e)", view="top")  # fmt: skip
```

![Bader charges of rutile](images/electronic-bader.png)

*Rutile seen along c, each atom colored by its Bader charge: titanium gives oxygen 2.27
electrons, 1.13 to each of the two oxygens of its formula.*

| Attribute | Type | Meaning |
|---|---|---|
| `charges` | (N,) float64 | the valence of each atom less the electrons of its basin, e |
| `volumes` | (N,) float64 | the volume of each basin, Å³ |
| `moments` | (N,) float64 or `None` | with spin, the magnetization of each basin, μB |
| `nonnuclear` | (A, 3) float64 | the positions in Å of maxima farther than 0.53 Å from every atom |
| `vacuum_electrons`, `vacuum_volume` | float64 | the electrons and the volume (Å³) of the vacuum |

The basins follow the weight method of
[Yu and Trinkle (2011)](../../reference/references.md#yu2011): each point of the grid of
the density goes to its neighbors of higher density in proportion to the flux through
the faces of its Voronoi cell, in any cell, so that a point on a surface between basins
goes to both in part and the charges converge quickly with the grid. The valence density
of a pseudopotential need not have a maximum at its nucleus: the basins are those of the
valence density with the partial core charges of the pseudopotentials, which put one
there, as the surfaces of VASP's charges are those of the all-electron density with the
cores; the electrons counted are the valence ones, with the augmentation charges of
ultrasoft and PAW pseudopotentials. A maximum away from every atom, as metals of low
density can have, gives its basin to the nearest atom and is listed in `nonnuclear`.
Where the density with the cores is below 1e-3 e/Å³, in a vacuum, the points belong to
no atom. With spin, the magnetization is shared with the same basins, so that the moments
add up to the magnetization.

**Dielectric response.** `dielectric` gives the high-frequency dielectric tensor of an
insulator, ε∞, that of the electrons with the ions held fixed, and the Born effective
charge of each atom, the force on it per unit of a homogeneous electric field, by
density-functional perturbation theory: the response of the bands of the
self-consistent field to the field, which changes the density, which changes the
potential, until the two agree.

<!-- skip-test -->
```python
silicon_carbide = primitive_cell(
    build_crystal("zincblende", 4.36, elements=["Si", "C"])
)
dft = DFT(800.0, kspacing=0.2, smearing="fixed")
structure = electronic_structure(silicon_carbide, dft)
response = structure.dielectric(10)  # 10 × 10 × 10 wave vectors through Γ
response.epsilon  # 6.964 on the diagonal
response.born_charges  # +2.696 for Si and −2.703 for C on the diagonals
```

| Attribute | Type | Meaning |
|---|---|---|
| `epsilon` | (3, 3) float64 | ε∞, the polarization along the rows and the field along the columns |
| `born_charges` | (N, 3, 3) float64 | the Born effective charge of each atom in e, the field along the rows and the force along the columns |
| `mesh` | (3,) int32 | the wave vectors of the mesh along each reciprocal lattice vector |

The density of the self-consistent field stays fixed for the bands, which are solved on
every wave vector of the mesh (those of −k from those of k); `mesh` is one count or
three, by default the same count along the three vectors, the fewest with at most
0.25 1/Å between neighbours: 9 × 9 × 9 for silicon, and 12 × 12 × 12 for the cell of
3C-SiC above, whose reduced vectors make 60°, 90° and 120° and the longest of whose
reciprocal vectors sets the count.
The same count along three vectors of a primitive cell makes the mesh of the reciprocal
lattice divided by it, whatever basis the cell takes, which the symmetry of the crystal maps
onto itself: the tensors keep that symmetry. Counts that differ break it, by 0.02 in ε∞ of
3C-SiC on 12 × 10 × 10 of the cell above.
Both tensors converge slowly with the mesh, as sums over the occupied bands of every wave
vector. The charges of the atoms add up to zero only as the mesh and the cutoff grow
(−0.007 above).

With collinear spins each spin's bands must be full or empty, as in a magnetic insulator,
and a small smearing finds the moment. For now the response takes norm-conserving
pseudopotentials and LDA or GGA functionals, not noncollinear spins, DFT+U or the dipole
correction.

**Phonons by perturbation theory.**

!!! warning "Experimental"
    `phonons` is new. Its dynamical matrices are compared with those of Quantum
    ESPRESSO's `ph.x` on the same input and with MDAPY's own forces
    [below](#how-the-results-compare-with-quantum-espresso), for norm-conserving
    pseudopotentials without spin. For a small cell and a small supercell, displaced
    atoms are as fast or faster ([times](#phonon-times) below).

`phonons` gives the harmonic [phonons](phonons.md) of the crystal without a supercell:
the response of the bands of the self-consistent field to a displacement of the atoms
that turns from cell to cell with a wave vector **q**, which the cell itself holds
whatever **q** is. The second derivatives of the energy by such displacements, the
dynamical matrix at **q**, are found at every wave vector that a supercell repeats,
and their Fourier sum is the force constants of that supercell, the same that
[`phonons`](phonons.md) finds by displacing atoms in it:

<!-- skip-test -->
```python
silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
dft = DFT(450.0, kpoints=(6, 6, 6), smearing="fixed", tolerance=1e-9)
structure = electronic_structure(silicon, dft)
vibrations = structure.phonons(4)  # the wave vectors of 4 × 4 × 4 cells
vibrations.frequencies([0.0, 0.0, 0.0])  # THz
bands = vibrations.band_structure("fcc")
dos = vibrations.dos(20)

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.band_structure(bands, ax=left)
    plot.phonon_dos(dos, ax=right)
    plot.save(fig, "images/electronic-phonons", formats=("png",))
```

![Phonons of silicon by perturbation theory](images/electronic-phonons.png)

*The phonons of silicon with PBE from the dynamical matrices at the 8 wave vectors of
4 × 4 × 4 cells that its symmetry does not relate, and their density of states.*

| Parameter | Default | Meaning |
|---|---|---|
| `supercell` | — | repeats of the cell along its vectors, one count or three: the dynamical matrices are found at the wave vectors (i/n₁, j/n₂, k/n₃), and the force constants are those of this supercell |
| `mesh` | that of the self-consistent field | wave vectors of the electrons along each reciprocal lattice vector, one count or three, on a mesh through Γ |
| `symmetry` | whenever spglib is installed | use the symmetry of the crystal and time reversal: the dynamical matrices only at the wave vectors they do not relate to others, and each of them from the wave vectors of the electrons and the atoms that the operations keeping it do not relate |

The result is a [`Phonons`](phonons.md#results), as displaced atoms give it: its force
constants are made symmetric in the two atoms and sum to zero over the atoms, so that
a translation of the crystal costs nothing. A metal takes its smearing: the occupations
of its bands respond too, and at Γ the Fermi level with them. A polar crystal takes
the non-analytic correction from its dielectric response, both from the same bands:

<!-- skip-test -->
```python
structure = electronic_structure(silicon_carbide, dft)
response = structure.dielectric(10)
polar = structure.phonons(4).with_dielectric(response.epsilon, response.born_charges)
```

The density of the self-consistent field stays fixed, so converge it well (`tolerance`
of the calculator): what it lacks enters the frequencies directly. The wave vectors of
the electrons are those of `mesh` and, for each **q**, those moved by **q**. With
`symmetry` the operations of the crystal that keep **q**, its
[small group](../../reference/glossary.md), and those that take it to −**q**, which
time reversal brings back, leave only the wave vectors of the electrons that they do not
relate, and only the atoms that they do not relate are displaced, each in its three
directions: at Γ of silicon 8 wave vectors of a 4 × 4 × 4 mesh instead of 64, and one
atom instead of two. The perturbations are solved together where the memory of the GPU
holds them. For now the response takes norm-conserving pseudopotentials and LDA or GGA
functionals without spin, a box periodic in every direction and one process.

<a id="phonon-times"></a>
The cost grows with the number of wave vectors of the phonons that the symmetry does
not relate, 3 for 2 × 2 × 2 cells of an fcc crystal, 8 for 4 × 4 × 4 and 16 for
6 × 6 × 6, where displaced atoms need a supercell of 8, 64 and 216 cells. Seconds on
one Tesla V100, after the self-consistent field, the displaced atoms with the wave
vectors of the electrons that the supercell folds onto the same mesh:

| Crystal | Cells | Wave vectors | Perturbation theory | Displaced atoms |
|---|---|---|---|---|
| silicon, 450 eV, electrons on 6 × 6 × 6 | 2 × 2 × 2 | 3 | 3.2 | 1.2 (3 × 3 × 3) |
| | 3 × 3 × 3 | 4 | 8.9 | 8.5 (2 × 2 × 2) |
| | 4 × 4 × 4 | 8 | 19 | — |
| | 6 × 6 × 6 | 16 | 57 | — |
| silicon, 218 eV, 4 × 4 × 4 | 2 × 2 × 2 | 3 | 0.7 | 0.6 (2 × 2 × 2) |
| aluminium, 218 eV, 6 × 6 × 6, smearing | 2 × 2 × 2 | 3 | 1.0 | 0.3 (3 × 3 × 3) |
| 3C-SiC, 327 eV, 4 × 4 × 4 | 2 × 2 × 2 | 3 | 0.9 | 1.2 (2 × 2 × 2) |

The silicon at 450 eV is the example above (`tolerance=1e-9`); the frequencies of the
two ways part by 1e-3 THz there, the anharmonic part of displacements of 0.01 Å. No
mesh of 4 × 4 × 4 cells folds onto 6 × 6 × 6, and the 432 atoms of 6 × 6 × 6 cells did
not fit the memory of the node. A small supercell of a small cell is faster displaced;
perturbation theory gains as the supercell grows.

**The error of the mesh.** The energy of a self-consistent field depends on its mesh of
wave vectors, in a metal by the band free energy above all. `mesh_error` estimates how much
it changes on a mesh `fold` times denser along each reciprocal lattice vector, at the
potential of the field: a reduced Hamiltonian, made of the bands of a coarse mesh,
gives the bands at any wave vector at a small part of their cost, and its band free energy
on the two meshes differs as the energy does.

!!! warning "Experimental"
    `mesh_error` is new: its results and its parameters may change. It takes
    norm-conserving or ultrasoft pseudopotentials and PAW datasets, with or without
    collinear spin, not yet spinors, r2SCAN, HSE06 or the dipole correction.

<!-- skip-test -->
```python
aluminium = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
dft = DFT(544.0, kpoints=(8, 8, 8), smearing="gaussian", sigma=0.2)
structure = electronic_structure(aluminium, dft)
error = structure.mesh_error()  # the mesh of 16 × 16 × 16 against that of 8
error.correction  # -0.009535 eV/atom
error.uncertainty  # 0.000024 eV/atom
```

| Attribute | Type | Meaning |
|---|---|---|
| `correction` | float64 | the energy in eV per atom to add to that of the field for the mesh `denser` |
| `uncertainty` | float64 | the change of the correction between the two ranks, eV per atom |
| `corrections` | (2,) float64 | the correction at each of `ranks`, eV per atom |
| `ranks` | (2,) int32 | the functions of the reduced Hamiltonian |
| `mesh` | (3,) int32 | the wave vectors of the mesh of the field along each reciprocal lattice vector |
| `denser` | (3,) int32 | those of the denser mesh |

The reduced Hamiltonian takes the bands of a closed mesh of about 0.3 1/Å between
neighbours, both faces of the zone included, on one set of plane waves for every wave
vector (those within the sphere of the cutoff of every wave vector of the meshes), and their
leading singular vectors as its functions: up to the rank where the singular values fall
below 3 × 10⁻⁴ of the first, twenty a band at least and 1024 at most, and three quarters of
it. The uncertainty is the change of the
correction between the two; it does not hold the part of the error of the cutoff that the
larger set of plane waves adds, which is a fraction of a percent of it: keep the cutoff
near its converged value (at 300 eV, below the cutoff of its pseudopotential, aluminium's
correction above moves by 0.5 meV/atom). The model runs on the GPU of the calculator.

**Several GPUs.** With a `DFT` of a communicator of several processes, started by
`mpirun`, the self-consistent field runs on all of them as the
[DFT](../potentials/dft.md#many-gpus) does, and so does what follows: the bands at other
wave vectors (`energies`, `band_structure`, `dos`, `projected_dos`, `populations`,
`unfold`, `thermal`) are shared among the processes, one GPU each, each solving a block of
the wave vectors, and `dielectric` shares the wave vectors of its mesh (and the spins) as
the pools of the field do; every process gets the whole result. The fields of the density
(`density`, `magnetization`, `kinetic_energy_density`, `elf`, `electrostatic_potential`,
`bader`, `work_function`) are computed on every process.

<!-- skip-test -->
```python
# mpirun -np 4 python sic.py, on a machine of four GPUs
from mpi4py import MPI

dft = DFT(800.0, kspacing=0.2, smearing="fixed", comm=MPI.COMM_WORLD)
structure = electronic_structure(silicon_carbide, dft)
response = structure.dielectric(10)
bands = structure.band_structure("auto")  # the same on every process
```

## Errors

`electronic_structure` raises `InvalidParameter` for a calculator that is not
`DFT`, and what
`DFT.compute` raises for the system; `CalculationFailed` when the self-consistent
field does not converge. `energies`, `band_structure` and `dos` raise
`InvalidParameter` for `bands` that is not positive, `energies` for wave vectors
that are not three numbers each, `band_structure` for a path as the phonons raise
it, and `dos` for a mesh that is not one or three positive integers or a `sigma`
that is not positive; all three raise `CalculationFailed` when a band does not
converge, on every process of a communicator. `thermal` raises `InvalidParameter` for a negative temperature and a mesh as
`dos` does, and `CalculationFailed` when a band does not converge or the bands do not
reach 20 kT above the chemical potential after six tries. `magnetization` raises
`InvalidParameter` for a field without magnetization, a `direction` of collinear spins
and a `direction` of zero length; `elf` for magnetized spinors, for now;
`projected_dos` raises what `dos` raises, and it and `populations` `CalculationFailed`
when a band does not converge. `unfold` raises `InvalidParameter` for a box that is not
a supercell of the primitive cell and what `band_structure` raises; `spectral` raises
`InvalidParameter` for a `sigma` that is not positive.
`work_function` raises `InvalidParameter` for an axis that is not 0, 1, 2, x, y or z, or
another than that of the dipole correction; `planar_average` for an axis that is not one
of those. `dielectric` raises `InvalidParameter` for a mesh as `dos` does and with what
the response does not take yet (spinors, ultrasoft or PAW pseudopotentials,
r2SCAN, HSE06, the dipole correction), and `CalculationFailed` for a metal, whose bands are not all full or
empty, and when a band or the response does not converge. `phonons` raises `InvalidParameter` for a
supercell or a mesh that is not one or three positive integers, a box that is not
periodic in every direction, an atom without a mass, `symmetry=True` without spglib and
with what the response does not take yet (spin, spinors, ultrasoft or PAW
pseudopotentials, r2SCAN, HSE06, the dipole correction, several processes) and for a
metal with `smearing="fixed"`, and `CalculationFailed` when a band or the response
does not converge. `mesh_error` raises `InvalidParameter` for a
`fold` that is not an integer of 2 or more, for spinors, ultrasoft pseudopotentials or
PAW datasets of some species only, r2SCAN, HSE06, DFT+U and the dipole correction.

## Definition

The density of states of a cell is

$$
g_s(E) = \frac{2}{S}\,\frac{1}{K}\sum_{\mathbf k, n} \delta(E - \varepsilon_{n s}(\mathbf k)),
$$

where $\varepsilon_{ns}(\mathbf k)$ is the energy of band $n$ of spin $s$ at the wave
vector $\mathbf k$ of a mesh of $K$, $S$ the number of spins (each state holds two
electrons without spin; of spinors one, $2/S$ then 1), and $\delta$ the Dirac delta
function. The linear
tetrahedron method divides each cell of the mesh into six tetrahedra around its
shortest main diagonal and spreads each delta function over the tetrahedra between
the energies at their corners, interpolated linearly inside
([Lehmann and Taut (1972)](../../reference/references.md#lehmann1972),
[Blöchl et al. (1994)](../../reference/references.md#blochl1994), without the
correction of the latter). With `sigma`, each delta function is a Gaussian
$\exp(-(E - \varepsilon)^2/2\sigma^2)/(\sigma\sqrt{2\pi})$; Quantum ESPRESSO's
`degauss` is $\sqrt 2\,\sigma$.

The spectral weight of a state $\psi_{n\mathbf K} = \sum_{\mathbf G} c_n(\mathbf K +
\mathbf G)\, e^{i(\mathbf K + \mathbf G)\cdot\mathbf r}$ of the supercell at a wave
vector $\mathbf k$ of the primitive cell that folds onto $\mathbf K$ is

$$
P_{n\mathbf K}(\mathbf k) = \frac{\sum_{\mathbf g} |c_n(\mathbf k + \mathbf g)|^2}
{\sum_{\mathbf G} |c_n(\mathbf K + \mathbf G)|^2},
$$

the sum above over the reciprocal lattice vectors $\mathbf g$ of the primitive cell,
those of the plane waves of the state that are $\mathbf k$ plus one of them
([Popescu and Zunger (2012)](../../reference/references.md#popescu2012)). With
ultrasoft and PAW pseudopotentials the coefficients are those of the smooth part of
the state. The spectral function is
$A(\mathbf k, E) = \sum_n P_{n\mathbf K}(\mathbf k)\, \delta(E - \varepsilon_n(\mathbf K))$,
each delta function a Gaussian of width `sigma`.

The thermal properties of the electrons are those of a density of states $g(E)$,
summed over the spins, that the temperature does not change, as in Mermin's free energy
([Mermin (1965)](../../reference/references.md#mermin1965)) at a fixed density. With the
occupation $f(E) = 1/(e^{(E - \mu)/kT} + 1)$, the chemical potential $\mu(T)$ keeps the
number of electrons, $\int g f\, dE = \int_{-\infty}^{E_F} g\, dE$, and

$$
U = \int g E f\, dE - \int_{-\infty}^{E_F} g E\, dE, \qquad
S = -k \int g \left[f \ln f + (1 - f) \ln (1 - f)\right] dE, \qquad
F = U - TS, \qquad C_V = \frac{dU}{dT},
$$

the integrals by trapezoids a hundredth of $kT$ apart, at most 1 meV, within 20 $kT$
of $E_F$ and $\mu$, of the density of states between its points 2 meV apart.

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

The dielectric response follows
[Baroni et al. (2001)](../../reference/references.md#baroni2001) and
[Gonze and Lee (1997)](../../reference/references.md#gonze1997), in hartree atomic units,
the sums over the bands also over the spins with $f$ the occupation of a full band, 2
without spin and 1 with. The position operator $r_a$ of a crystal enters through its commutator with
the Hamiltonian, $[H, r_a] = -i\, \partial H_k / \partial k_a$, the derivative of the
kinetic energy and of the projectors of the pseudopotentials by the wave vector: for each
occupied band $\psi_v$ of energy $\varepsilon_v$,

$$
(H - \varepsilon_v + \alpha P_v)\, x^a_v = P_c\, [H, r_a]\, \psi_v,
$$

with $P_v$ and $P_c = 1 - P_v$ the projectors on the occupied and the empty bands and
$\alpha$ twice the width of the occupied bands, gives $x^a_v = P_c\, r_a \psi_v$. A field
$E_b$ adds $E_b r_b$ to the potential of the electrons, whose bands change by

$$
(H - \varepsilon_v + \alpha P_v)\, \Delta\psi^b_v = -\left(x^b_v + P_c\, \Delta V^b \psi_v\right),
\qquad
\Delta n^b = 2 \sum_k w_k \sum_v f\, \mathrm{Re}\left(\psi_v^* \Delta\psi^b_v\right),
$$

$\Delta V^b$ the change of the Hartree potential, without its average, and of the
exchange-correlation potential of each spin by $\Delta n^b$, the derivative of that
potential along it: the change of the derivatives of the energy density at each point by
the changes of its densities (the core charge included) and of their gradients, a central
difference of its own inputs with a step of 1e-4 of their size there, then the same
gradients and divergence as the potential. They are solved by preconditioned conjugate
gradients and mixed by Anderson's method until $\Delta V^b$ changes by less than 1e-10
hartree, the root mean square on the grid. Then, $\Omega$ the volume of the cell,

$$
\varepsilon^\infty_{ab} = \delta_{ab} - \frac{8\pi}{\Omega} \sum_k w_k \sum_v f\,
\mathrm{Re} \langle x^a_v | \Delta\psi^b_v \rangle,
\qquad
Z^*_{I,ab} = Z_I\, \delta_{ab} - \int \Delta n^a \frac{\partial V_\mathrm{loc}}{\partial u_{Ib}}
- 2 \sum_k w_k \sum_v f\, \mathrm{Re}\langle \Delta\psi^a_v | \frac{\partial V_\mathrm{nl}}{\partial u_{Ib}} | \psi_v \rangle
- \int \Delta V^a_\mathrm{xc} \frac{\partial n_\mathrm{core}}{\partial u_{Ib}},
$$

$Z_I$ the charge of the ion of atom $I$ and $u_{Ib}$ its displacement: the derivative of
the force on it by the field.

The phonons by perturbation theory follow
[Baroni et al. (2001)](../../reference/references.md#baroni2001) and, for metals,
[de Gironcoli (1995)](../../reference/references.md#degironcoli1995), as Quantum
ESPRESSO's `ph.x` does. Atom $J$ of the cell at the lattice vector $\mathbf R$ moves by
$u_{Jb}\, e^{i\mathbf q\cdot\mathbf R}$; the dynamical matrix is the second derivative of
the energy of a cell,

$$
D_{Ia,Jb}(\mathbf q) = \frac{\partial^2 E}{\partial u^*_{Ia}\, \partial u_{Jb}}
= \sum_{\mathbf R} C_{Ia,Jb}(\mathbf R)\, e^{i\mathbf q\cdot\mathbf R},
$$

the Fourier sum of the force constants $C$. A displacement changes the local potential of
its atom, its projectors and its core charge, perturbations $\Delta V^p_\mathrm{bare}$
and $\Delta n^p_c$ of wave vector $\mathbf q$ for each atom and direction $p = (J, b)$,
which take a band $\psi_{\mathbf k v}$ to the wave vector $\mathbf k + \mathbf q$:

$$
(H_{\mathbf k+\mathbf q} - \varepsilon_{\mathbf k v} + \alpha P_{\mathbf k+\mathbf q})\,
\Delta\psi^p_{\mathbf k v} = -\left(\tilde\theta_{\mathbf k v} - P_{\mathbf k v}\right)
\left(\Delta V^p_\mathrm{bare} + \Delta V^p_\mathrm{Hxc}\right) \psi_{\mathbf k v},
\qquad
\Delta n^p = \frac{4}{\Omega} \sum_{\mathbf k} w_{\mathbf k} \sum_v
u^*_{\mathbf k v}\, \Delta u^p_{\mathbf k v},
$$

$u$ the periodic parts. Of an insulator $\tilde\theta = 1$ and $P_{\mathbf k v}$ is the
projector on the occupied bands of $\mathbf k + \mathbf q$. With a smearing
$\tilde\theta_{\mathbf k v}$ is the occupation of the band and
$P_{\mathbf k v} = \sum_m \beta_{vm} |\psi_{\mathbf k+\mathbf q, m}\rangle\langle\psi_{\mathbf k+\mathbf q, m}|$
with de Gironcoli's weights $\beta$ between each pair of bands, so that the bands near the
Fermi level change their occupations instead of dividing by the small differences of their
energies; at $\mathbf q = 0$ the Fermi level shifts by $-\int\Delta n^p / N(\varepsilon_F)$,
which adds the local density of states at the Fermi level times that shift to
$\Delta n^p$ and keeps the number of electrons. $\Delta V^p_\mathrm{Hxc}$ is the Hartree
potential of $\Delta n^p$, $4\pi\Delta n^p(\mathbf q+\mathbf G)/|\mathbf q+\mathbf G|^2$,
and the change of the exchange-correlation potential by $\Delta n^p + \Delta n^p_c$,
linear in it: the derivatives of the potential and of $\partial E_\mathrm{xc}/\partial\sigma$
by the density and by $\sigma = |\nabla n|^2$, central differences along each alone at
every point of the grid, with the gradients of a function of wave vector $\mathbf q$;
the two are solved and mixed as for the field. Then

$$
D_{p p'} = 4 \sum_{\mathbf k} w_{\mathbf k} \sum_v
\langle \Delta\psi^p_{\mathbf k v} | \Delta V^{p'}_\mathrm{bare} | \psi_{\mathbf k v} \rangle
+ \int \left(\Delta V^p_\mathrm{xc}\right)^* \Delta n^{p'}_c
+ \delta_{IJ} \left[ \int n\, \frac{\partial^2 V_\mathrm{loc}}{\partial u_{Ia} \partial u_{Ib}}
+ 2 \sum_{\mathbf k} w_{\mathbf k} \sum_v f_{\mathbf k v}
\langle \psi_{\mathbf k v} | \frac{\partial^2 V_\mathrm{nl}}{\partial u_{Ia} \partial u_{Ib}} | \psi_{\mathbf k v} \rangle
+ \int V_\mathrm{xc} \frac{\partial^2 n_c}{\partial u_{Ia} \partial u_{Ib}} \right]
+ D^\mathrm{ions}_{p p'}(\mathbf q),
$$

the last term the second derivative of the Ewald energy of the ions. The matrices of the
wave vectors of the supercell that an operation of the crystal or time reversal relates
follow from one of them, $D(S\mathbf q)$ from $D(\mathbf q)$ with the atoms and the
directions turned by $S$ and $D(-\mathbf q) = D(\mathbf q)^*$; the images that meet at a
wave vector are averaged.

Within one wave vector the operations $S$ with $S\mathbf q = \mathbf q + \mathbf G_0$,
and those with $S\mathbf q = -\mathbf q + \mathbf G_0$ joined with time reversal,
form a group. The sums over $\mathbf k$ run over the wave vectors of the mesh that it
does not relate, $\mathbf k$ and $\pm S\mathbf k$ being one, each with the weight of
its star, and the change of the density is made whole at every step: with $C$ the
rotation of $S$ on Cartesian vectors, $\mathbf t$ its translation, and atom $J$ taken
to atom $I$ of the cell moved by $\mathbf L$,

$$
\Delta n^{Ia}(\mathbf G) = \frac{1}{N_S} \sum_S e^{i\mathbf q\cdot\mathbf L}\,
e^{-i(\mathbf q+\mathbf G)\cdot\mathbf t} \sum_b C_{ab}\,
\Delta n^{Jb}\!\left(C^{-1}(\mathbf G - \mathbf G_0)\right),
$$

and with time reversal the conjugate of
$\Delta n^{Jb}(-C^{-1}(\mathbf G + \mathbf G_0))$, as Quantum ESPRESSO makes it
symmetric. Instead of its irreducible representations, the atoms that the group does
not relate are displaced, each with the operations that keep it, so that the three
displacements of an atom go into one another; the rows of $D$ of these atoms are then
carried to those of the others like the matrices between wave vectors. The potentials
of the displacements that the operations mix are mixed as one vector. The force constants of the supercell of $N_q$ cells are

$$
C_{Ia,Jb}(\mathbf R) = \frac{1}{N_q} \sum_{\mathbf q} D_{Ia,Jb}(\mathbf q)\, e^{-i\mathbf q\cdot\mathbf R}.
$$

The correction of `mesh_error` is $F(m D) - F(D)$, the difference of the band free energy

$$
F(X) = \frac{2}{S} \sum_{s,\,\mathbf k \in X} w_{\mathbf k} \sum_n f_{n s}(\mathbf k)\,
\varepsilon_{n s}(\mathbf k) - TS
$$

of one Fermi level on the denser mesh $mD$ and on the mesh $D$ of the field, per atom, of the
energies of the reduced Hamiltonian $H_B(\mathbf k) = B^\dagger H(\mathbf k) B$
([Shirley (1996)](../../reference/references.md#shirley1996),
[Prendergast and Louie (2009)](../../reference/references.md#prendergast2009)): on one set
of plane waves for every wave vector its matrices are
$A_0 + \mathbf k \cdot \mathbf A_1 + \tfrac12 |\mathbf k|^2 + P(\mathbf k)^\dagger D\,
P(\mathbf k)$, with $A_0 = B^\dagger(\tfrac12|\mathbf G|^2 + V)B$,
$\mathbf A_1 = B^\dagger \mathbf G B$ and $P(\mathbf k)$ the projections of the functions
$B$ on the projectors at $\mathbf k$. The error of the model largely cancels in the
difference.

## How the results compare with Quantum ESPRESSO

Quantum ESPRESSO 7.6 runs in the tests each time, on the same cells,
pseudopotentials, cutoffs, FFT grids and smearing, with `pbe_pw`.

- **Bands.** `pw.x` with `calculation = "bands"` after its own self-consistent
  field, on the same path and a wave vector without symmetry, every band converged
  (`diago_full_acc`): the eigenvalues of the occupied and empty bands agree to
  2e-9 hartree for silicon and aluminium (PseudoDojo) and for silicon with PAW
  (pslibrary), to 4e-9 hartree for nickel (GBRV, ultrasoft), and to 5e-8 hartree for
  iron with spin, norm-conserving and PAW, whose spin-polarized PBE in Quantum
  ESPRESSO takes a rounded constant (see the
  [DFT](../potentials/dft.md#how-the-results-compare-with-quantum-espresso)).
  Through `electronic_structure`, with the grids the calculator chooses, silicon
  agrees to 3e-7 eV and PAW iron to 1e-6 eV.
- **Spinors.** Gold with spin-orbit coupling (PseudoDojo FR) in a sheared cell, against
  `pw.x` with `lspinorb` and `calculation = "bands"`: through `electronic_structure` the
  eigenvalues agree to 1.3e-6 eV; k and −k have the same levels, and the levels come in
  pairs at every wave vector, the two atoms of one element having an inversion. Iron
  tilted 40 degrees from z without spin-orbit coupling is the collinear field turned: its
  bands are those of both spins to 2e-5 eV, and its density of states, populations,
  magnetization, Bader moments and kinetic energy density are the collinear ones turned
  onto its axis. Silicon with spin-orbit coupling of a scalar-relativistic
  pseudopotential gives each band of the field without spin twice, its fields and its
  unfolded bands.
- **Densities of states.** `dos.x` of Quantum ESPRESSO with
  `bz_sum = "tetrahedra_lin"` and with `bz_sum = "smearing"`, on the energies of
  its own `calculation = "nscf"` on a mesh through Γ, every wave vector without
  symmetry: the densities of MDAPY's sums on the same energies agree to the four
  digits `dos.x` writes, half a unit of the last at most, for silicon (6 × 6 × 6)
  and iron with spin (5 × 5 × 5).
- **Projections.** `projwfc.x` after `pw.x` on the same k-points: the Löwdin charges
  of each atom by l and the spilling of silicon, and of PAW iron with spin its charges
  and polarizations by l, to the four digits it prints, and likewise of spinors: the
  charges by l of gold with spin-orbit coupling, on its states of l and j, and the
  charges and polarization along z of the tilted iron; the density of states of a
  p orbital of silicon with Gaussians to the three digits its files keep. The symmetry
  of the field changes the projected densities of wurtzite SiC, whose operations move
  its atoms, by less than 2e-5 against every k-point of the mesh solved.
- **Bader charges.** critic2's weight method (`YT`), run live on the same density and
  reference written as cube files: the charges and the volumes of the basins of zinc-blende
  SiC to 5e-9 e and 2e-7 bohr³, those of two Gaussians in an orthogonal cell to the nine
  digits critic2 prints; in a skewed cell, whose faces critic2 takes otherwise, to 1e-5 e.
  The basins of two Gaussians of one width meet on a plane, and their electrons, error
  functions, are reached as the square of the spacing of the grid.
- **Densities and potentials.** `pp.x` after `pw.x` on the same grid, point by point:
  the density of silicon to 1e-8 e/bohr³ of 0.1, its electrostatic potential to
  1.3e-6 eV over a range of 73 eV, and the magnetization of iron to 5e-8 μB/bohr³;
  the kinetic energy density (`plot_num = 22`) to 1e-7 of its largest value and the
  electron localization function (`plot_num = 8`) to 3e-7 for silicon and 1e-7 for iron
  with spin.
- **Work functions.** A water molecule in a box with the dipole correction, against `pw.x`
  with `tefield` and `dipfield` and `pp.x` after it: the potential with its sawtooth point
  by point to 2e-6 eV over 100 eV, and the work functions from it to 1e-5 eV. A slab of
  aluminium (111) alike on both sides has the same work function, 4.19 eV, with the
  correction and without it.
- **Electrons at a temperature.** Against MDAPY's self-consistent field with Fermi–Dirac
  occupations of width $kT$, whose free energy is Mermin's: for aluminium, the free energy
  from 750 to 3000 K, −0.04145 eV per atom on meshes of 64³ and 80³ wave vectors, agrees
  to 0.3 % with the default mesh of `thermal`, and to 1e-6 eV extrapolated from meshes of
  64³ and 96³, as the square of their spacing. The first step at 3000 K from the density
  at 750 K, at which the density is fixed, gives the self-consistent free energy to
  1e-6 eV: the density barely changes with the temperature, the density of states does
  the rest. The mesh of `dos`, 0.15 1/Å, would leave 4 %. Without the DFT, flat densities
  of states give Sommerfeld's results to 1e-7, free electrons his limits at low
  temperatures, and other densities $S = -\partial F/\partial T$ and $C_V = \partial U/\partial T$.
- **Dielectric response.** `ph.x` with `epsil = .true.` and `trans = .false.` after
  `pw.x` without symmetry, both converged far (`tr2_ph = 1e-18`), on 3C-SiC with its
  atoms off their sites and a mesh of 3 × 3 × 3 wave vectors without Γ: ε∞ and the Born
  effective charges agree to 1.3e-6. On a mesh through Γ they part by more, 1.6e-3 of
  the dielectric tensor of distorted silicon on 4 × 4 × 4: at k + G = 0, `ph.x` takes
  the derivative of the radial part of each projector as zero, where for l = 1 it is its
  slope there, nearly all of the commutator on that plane wave. MDAPY's derivative of the
  Hamiltonian by the wave vector agrees with central differences of the Hamiltonian at
  nearby wave vectors, at Γ and elsewhere, to 1e-5 of the largest element (the radial
  tables of the projectors are cubic between their points, whose slopes step there).
  With collinear spins, triplet CH2 in a box at two opposite wave vectors: with LDA,
  ε∞ to 5e-8 and the charges to 1e-5; with PBE, 1e-5 and 1e-4, as `ph.x` leaves out the
  gradient terms of its kernel where the density is below 1e-6, around the molecule.
  At a single wave vector without its opposite `ph.x` keeps the imaginary part of its
  change of the density, which time reversal would take away, and parts by 2e-3. Water
  without spin with LDA agrees to 7e-8 and 4e-6 at 45 hartree; at 30, below the cutoff
  the oxygen of PseudoDojo asks for, its core charge rings around the nucleus, the
  density there is negative, and the charge of oxygen parts by 3e-4.
- **Phonons by perturbation theory.** `ph.x` after `pw.x` without symmetry, both
  converged far (`tr2_ph = 1e-17`), on the same wave vectors of the electrons through Γ.
  The dynamical matrices, in hartree/bohr²: silicon with its atoms off their sites (the
  core charge of PseudoDojo) at Γ and at wave vectors on the mesh and off it, to 2e-7 of
  0.15 with LDA and to 8e-7 with PBE (1.4e-6 at one wave vector), the PBE ones parting
  on the blocks of each atom with itself, alike at every wave vector; two atoms of
  aluminium off their sites with each smearing (Gaussian, Methfessel-Paxton,
  Marzari-Vanderbilt, Fermi-Dirac), at Γ with the shift of the Fermi level and off it,
  to 3e-7 of 0.05; 3C-SiC off its sites at a general wave vector to 7e-7 of 0.32.
  Against MDAPY's own forces, which are those of `pw.x` to 4e-9 hartree/bohr: at Γ the
  matrix of SiC is their derivative by central differences to 4e-7, the error of the
  differences; a wave of half a reciprocal lattice vector frozen in a supercell of
  silicon gives a column of the matrix there, and MDAPY's agrees with it to 5e-8 of
  0.14 with PBE, that of `ph.x` to 1.3e-6, on the block of the atom with itself (2e-7
  and 4e-7 with LDA): the PBE difference between the programs is on the side of `ph.x`.
  At half a reciprocal lattice vector **q** and −**q** are one wave vector and the matrix
  is real. Both programs keep the changes of the density and of the potentials on the
  plane waves **G** of the density, which **q** + **G** and −**q** + **G** do not fill
  alike, so that at a cutoff below what an element needs MDAPY's matrix keeps an
  imaginary part there: 2e-9 for silicon at 12 hartree, 1.5e-5 for SiC at 14 hartree with PBE
  (6e-6 at 15, 2e-6 at 35; 3e-7 with LDA). `ph.x` takes it away by time reversal, as
  `phonons` does when it completes the mesh, and the real parts agree to 9e-7. For the
  same reason a frozen wave, whose supercell keeps the plane waves **q** + **G**, parts
  from both programs where the cutoff lacks: for SiC at 15 hartree, far below what its
  carbon needs, by 2e-5 of 0.09 on the block of carbon with itself and by 7e-8
  elsewhere. Through `phonons`: the force constants of 2 × 2 × 2 cells of silicon are
  those of atoms displaced in that supercell, with the same wave vectors of the
  electrons, to 1.4e-3 eV/Å² of 14 at displacements of 0.01 Å and 5e-4 at 0.005 Å, the
  frequencies to 1.7e-3 and 7e-4 THz; those of aluminium to 7e-5 eV/Å² of 5.4 and
  1e-4 THz.
- **Phonons by perturbation theory with symmetry.** The dynamical matrix of a wave
  vector from the wave vectors of the electrons and the atoms that its operations do
  not relate, against that of the whole mesh with every atom displaced, made symmetric
  afterwards, both converged to 1e-11 hartree in the potential, in hartree/bohr². Inside
  the Brillouin zone they are the same calculation: 2e-12 to 2e-11 at Γ, on lines of
  symmetry and at general wave vectors of silicon, of aluminium with a smearing, of
  3C-SiC, of two layers of aluminium whose Fermi level moves with a displacement, and
  of wurtzite SiC stretched until four operations are left, two of them with half a
  cell along c. On the zone boundary an operation takes **q** to **q** + **G**, and the
  plane waves **G** of the density, on which both programs keep the changes of the
  density and of the potentials, are not those of its image: the matrix of the whole
  mesh is itself not symmetric before it is made so, and the two symmetric matrices
  part by a share of what it lacks. For silicon at 8 hartree 4e-9 at L and 4e-8 at X;
  for aluminium 5e-8 and 2e-7; for SiC at 12 hartree, far below what its carbon needs,
  5e-7 at L and 6e-6 at X, where the whole mesh is 1.5e-5 and 7e-5 from symmetric
  (at X 8e-9 at 20 hartree, 6e-10 at 30 and 4e-11 at 40; for silicon 2e-11 at 16; for
  aluminium 4e-10 at 16 and 6e-11 at 24). The largest is half of what the whole mesh lacks: at (1/3, 0, 1/2) of the
  stretched wurtzite one operation is left, which takes each atom to the other of its
  kind, so that one atom of each kind is displaced and the rows of the other follow by
  that operation, where the whole mesh averages the two: 3e-4 of 0.26 at 12 hartree.
  Through `phonons`, the force constants of 2 × 2 × 2 cells with and without the
  operations inside each wave vector part by 1e-6 eV/Å² of 14 for silicon, 5e-6 of 5.4
  for aluminium and 2e-4 of 26 for SiC at 12 hartree. Against `ph.x` with its symmetry
  on, which solves its irreducible representations on its irreducible wave vectors
  (`tr2_ph = 1e-17`), with PBE: silicon at Γ to 5e-7 of 0.15, at L and on the line Δ to
  1e-6, aluminium at X to 2e-7 of 0.11, and SiC on Δ to 1e-6 of 0.37, the differences of
  the crystals off their sites above.
- **Unfolded bands.** Quantum ESPRESSO does not unfold bands; the tests use the
  perfect crystal, whose answer is known. The cubic cell of silicon unfolded onto its
  primitive cell: each degenerate set weighs a whole number of states to 1e-6, those
  states are the bands of the primitive cell to 0.05 eV (the two fields on meshes of
  their own), and at the four wave vectors of the primitive cell that fold onto Γ of
  the cubic cell the weights of each state add up to 1 to 1e-6.

**The error of the mesh** (experimental) is compared instead with the exact band free
energies of the same potential, every band of both meshes solved: aluminium of one atom at
544 eV with a Gaussian of 0.2 eV, +58.983 ± 0.018 against +59.003 meV/atom on 6 × 6 × 6 and
−9.535 ± 0.024 against −9.524 on 8 × 8 × 8; cells of four atoms of aluminium at 20 hartree,
displaced and strained, on 14 × 14 × 14 against 28 × 28 × 28, within 0.008 to 0.010
meV/atom of corrections of 0.31 to 0.77 at a rank of 200.

!!! quote "Please cite"
    The DFT as on [its page](../potentials/dft.md); the paths
    ([Setyawan and Curtarolo (2010)](../../reference/references.md#setyawan2010),
    [Hinuma et al. (2017)](../../reference/references.md#hinuma2017) for
    `"auto"` and fcc), the tetrahedron method
    ([Lehmann and Taut (1972)](../../reference/references.md#lehmann1972),
    [Blöchl et al. (1994)](../../reference/references.md#blochl1994)), for
    unfolded bands [Popescu and Zunger (2012)](../../reference/references.md#popescu2012),
    for the dielectric response
    [Baroni et al. (2001)](../../reference/references.md#baroni2001) and
    [Gonze and Lee (1997)](../../reference/references.md#gonze1997), and for the error
    of the mesh [Shirley (1996)](../../reference/references.md#shirley1996).
