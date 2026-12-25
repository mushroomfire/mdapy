# Electronic structure

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md#the-electronic-structure-against-quantum-espresso)</p>

`mdapy.properties.electronic.electronic_structure(system, calculator)` runs the
self-consistent field of a crystal once with the calculator
[`DFT`](dft.md), and then gives the energies of the electrons at any wave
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

structure.energies([0.5, 0.5, 0.5])  # eV relative to the Fermi level, at X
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
| `system` | `System` | | the crystal, periodic along a, b and c, with an `element` column; best its [primitive cell](../properties/phonons.md) |
| `calculator` | `DFT` | | the [DFT](dft.md) whose self-consistent field gives the density; with a communicator of several processes, they share the wave vectors ([below](#results)) |

The self-consistent field runs on the mesh of k-points of the calculator, with its
smearing, symmetry and every other setting, as `DFT.compute` runs it. Its density
then stays fixed: the energies at other wave vectors come from one step of the
bands in its potential, every band converged to a residual norm of 1e-6 hartree, as
Quantum ESPRESSO's `calculation = "bands"`. As many wave vectors are solved
together as fit a share of the memory of the GPU.

## Results

`electronic_structure` returns an `ElectronicStructure`. Each method has a page of its
own, linked in the table. Wave vectors are in units of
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
| `energies(k, *, bands=None)` | (S, K, B) or (S, B) float64 | the energies at K wave vectors or one, ascending; S = 2 with collinear spin, up then down ([page](bands.md)) |
| `band_structure(path, *, points=51, bands=None)` | `ElectronicBandStructure` | the energies along a path ([page](bands.md#band-structures)) |
| `dos(mesh=None, *, energies=None, sigma=None, bands=None)` | `ElectronicDOS` | the density of states ([page](bands.md#densities-of-states)) |
| `thermal(temperatures, *, mesh=None)` | `ElectronicThermalProperties` | the free energy, entropy and heat capacity of the electrons excited across the Fermi level, per atom ([page](bands.md#electrons-at-a-temperature)) |
| `density()` | `VolumetricField` | the density of the valence electrons on the grid, e/Å³ ([page](fields.md)) |
| `magnetization(direction=None)` | `VolumetricField` | with spin, the magnetization density, spin up less spin down; of noncollinear spins its component along `direction`; μB/Å³ ([page](fields.md)) |
| `electrostatic_potential()` | `VolumetricField` | the electrostatic potential energy of an electron, eV ([page](fields.md)) |
| `kinetic_energy_density()` | `VolumetricField` | the kinetic energy density of the bands, ½ Σ f \|∇ψ\|², eV/Å³ ([page](fields.md)) |
| `elf()` | `VolumetricField` | the electron localization function, from 0 to 1 ([page](fields.md)) |
| `projected_dos(mesh=None, *, energies=None, sigma=None, bands=None)` | `ProjectedDOS` | the density of states projected on the pseudo-orbitals of the atoms ([page](projections.md)) |
| `populations()` | `OrbitalPopulations` | the electrons of the pseudo-orbitals of the atoms, and with spin their moments ([page](projections.md)) |
| `cohp(cutoff, mesh=None, *, energies=None, sigma=None, bands=None)` | `CrystalOrbitalPopulations` | the COHP and COOP of the pairs of atoms closer than `cutoff` Å and their integrals ([page](bonding.md)) |
| `hyperfine(isotopes=None)` | [`HyperfineTensors`](hyperfine.md#results) | of a molecule or a defect with a spin, the hyperfine tensors of its nuclei, MHz, with PAW datasets |
| `zero_field_splitting()` | [`ZeroFieldSplitting`](zero-field-splitting.md#results) | of a spin of 1 or more at Γ, the zero-field splitting by the dipolar interaction of its electrons, MHz |
| `unfold(primitive, path, *, points=51, bands=None)` | `UnfoldedBandStructure` | the bands of a supercell unfolded onto a path of a primitive cell ([page](unfolding.md)) |
| `bader()` | `BaderResult` | Bader's charge, volume and with spin moment of each atom ([page](charges.md#bader-charges-of-a-ground-state)) |
| `work_function(axis=None)` | (2,) float64 | of a slab, the work functions of its upper and lower surfaces, eV ([page](slabs.md#work-functions)) |
| `dielectric(mesh=None)` | `DielectricResponse` | of an insulator, the high-frequency dielectric tensor and the Born effective charges ([page](dielectric.md)) |
| `dielectric_function(energies=None, *, mesh=None, bands=None, sigma=None, damping=None, scissors=0.0)` | [`DielectricFunction`](dielectric-function.md#results) | the dielectric tensor at the frequencies of light, from the transitions between the bands and the free carriers |
| `phonons(supercell, *, mesh=None, symmetry=None)` | [`Phonons`](../properties/phonons.md#results) | harmonic phonons by density-functional perturbation theory, on the wave vectors of a supercell ([page](dfpt.md)) |
| `hessian(supercell)` | `System` | the crystal repeated, with the second derivatives of its energy and the change of its moments as labels for training a potential ([page](hessian-labels.md#a-crystal-repeated)) |
| `electron_phonon(supercell, *, mesh=None, temperature=20000.0, sigma=None, symmetry=None)` | [`ElectronPhononCoupling`](electron-phonon.md#results) | the coupling of the electrons of a metal to its phonons ([page](electron-phonon.md)) |
| `mesh_error(fold=2)` | `MeshError` | the error of the energy of the field from its mesh of wave vectors, eV per atom ([page](convergence.md#the-error-of-the-mesh)) |
| `magnetic_anisotropy(directions, *, mesh=None)` | [`MagneticAnisotropy`](magnetic-anisotropy.md#results) | of collinear spins, the energy of magnetic anisotropy by the force theorem |

`bands` is the number of bands from the lowest, by default that of the
self-consistent field, which holds a few empty ones above the occupied: ask for
more to see more of the conduction bands.

## Errors

`electronic_structure` raises `InvalidParameter` for a calculator that is not
`DFT`, and what
`DFT.compute` raises for the system; `CalculationFailed` when the self-consistent
field does not converge. `energies`, `band_structure` and `dos` raise
`InvalidParameter` for `bands` that is not positive, `energies` for wave vectors
that are not three numbers each, `band_structure` for a path as the phonons raise
it, and `dos` for a mesh that is not one or three positive integers or a `sigma`
that is not positive; all three raise `CalculationFailed` when a band does not
converge, on every process of a communicator. The bands of [constrained
moments](constraints.md) are not computed yet, as the pass at the density would leave out
the field that holds the moments: these three, `unfold`, `projected_dos`, `populations`,
`thermal`, `mesh_error`, `magnetic_anisotropy` and `zero_field_splitting` raise
`InvalidParameter` with them, while the fields on the grid, `bader` and `work_function`
are given. With [HSE06](functionals.md#hse06-bands) `mesh_error` and `magnetic_anisotropy`
raise it always, and all methods that compute bands where the field had more processes than
k-points times spins, so that several shared the bands of one k-point. `thermal` raises `InvalidParameter` for
a negative temperature, a mesh as `dos` does, and a fixed total moment, which gives each
spin a Fermi level of its own, and `CalculationFailed` when a band does not converge or the bands do not
reach 20 kT above the chemical potential after six tries. `magnetization` raises
`InvalidParameter` for a field without magnetization, a `direction` of collinear spins
and a `direction` of zero length;
`projected_dos` raises what `dos` raises, and it and `populations` `CalculationFailed`
when a band does not converge; `cohp`, `hyperfine` and `zero_field_splitting` raise what their pages list ([bonds](bonding.md#errors),
[hyperfine tensors](hyperfine.md#errors),
[zero-field splitting](zero-field-splitting.md#errors)), and so does `hessian` ([its page](hessian-labels.md#errors)). `unfold` raises `InvalidParameter` for a box that is not
a supercell of the primitive cell and what `band_structure` raises; `spectral` of its result raises
`InvalidParameter` for a `sigma` that is not positive.
`work_function` raises `InvalidParameter` for an axis that is not 0, 1, 2, x, y or z, or
another than that of the dipole correction; `planar_average` for an axis that is not one
of those. `dielectric` raises `InvalidParameter` for a mesh as `dos` does and with what
the response does not take yet ([its page](dielectric.md) lists it), and `CalculationFailed` for a metal, whose bands are not all full or
empty, and when a band or the response does not converge; `dielectric_function` raises what its
[page](dielectric-function.md#errors) lists. `phonons` raises `InvalidParameter` for a
supercell or a mesh that is not one or three positive integers, a box that is not
periodic in every direction, an atom without a mass, and
with what the response does not take yet ([its page](dfpt.md) lists it) and for a
metal with `smearing="fixed"`, and `CalculationFailed` when a band or the response
does not converge; `electron_phonon` raises what its [page](electron-phonon.md#errors) lists. `mesh_error` raises `InvalidParameter` for a
`fold` that is not an integer of 2 or more, with HSE06, a fixed total moment, constrained
moments and an excitation. `dielectric` and `phonons` also refuse a [charged cell](charged-cells.md#what-is-refused)
and a fixed total moment.
