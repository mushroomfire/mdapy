# Electronic structure

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#the-electronic-structure-against-quantum-espresso)</p>

Once a self-consistent field has converged, the energies of the electrons follow at any wave
vector, and with them the band structure, the density of states and much more.
`mdapy.properties.electronic.electronic_structure(system, calculator)` converges the field
once, with the calculator [`DFT`](dft.md), and returns an object whose methods compute the
rest from it.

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

structure.energies([0.5, 0, 0])  # eV relative to the Fermi level, at X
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

*The bands of silicon along Γ–X–U|K–Γ–L–W–X, computed with PBE, and the density of states
beside them. The Fermi level is at the top of the four valence bands, at Γ. Above it are the
gap and four conduction bands.*

Metals and magnets work the same way. A metal needs a smearing, and a magnet also needs
starting moments:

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

![Electronic structure of aluminum](images/electronic-aluminium.png)

*The bands of aluminum and its density of states. The bands are close to those of free
electrons, so the density of states rises from the bottom of the band as the square root of
the energy.*

![Electronic structure of iron](images/electronic-iron.png)

*The bands of ferromagnetic iron, with 2.26 Bohr magnetons per atom: spin up in solid
lines, spin down in dashed lines. At Γ the d bands of the two spins are 2 to 3 eV apart.
The density of states is drawn to the right for spin up and to the left for spin down.*

The same calls also work with spin-orbit coupling and noncollinear moments. The bands are
then spinors: instead of one set for each spin there is a single set, and each band holds
one electron. `energies` therefore has S = 1 and twice as many bands as without spin.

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

*The bands of bcc tungsten without spin-orbit coupling (gray) and with it (blue). At Γ,
the threefold d level 1.4 eV below the Fermi level splits into four states at −1.57 eV and
two at −1.06 eV. At P, the level at −3.1 eV splits into four and two states, 0.6 eV apart.
Where bands cross along the lines, gaps open.*

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | `System` | | the crystal, periodic along a, b and c, with an `element` column. Its [primitive cell](../properties/phonons.md) is best, because it is the smallest |
| `calculator` | `DFT` | | the [DFT](dft.md) that converges the density. If it has a communicator of several processes, they share the wave vectors |

The self-consistent field uses the k-points, the smearing, the symmetry and every other
setting of the calculator, exactly as `DFT.compute` does. After that the density stays
fixed. To find the energies at other wave vectors, MDAPY solves for the bands once in the
potential of this density, until the residual norm of every band is below 1e-6 hartree.
Quantum ESPRESSO calls this `calculation = "bands"`. MDAPY solves as many wave vectors
together as fit into about 1 GB of GPU memory.

## Results

`electronic_structure` returns an `ElectronicStructure`. The table lists its methods and
links to the page that explains each.

Wave vectors are given in units of the reciprocal lattice vectors of the cell:
$\mathbf k = (h, k, l)$ is $h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$, with
$\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$. Energies are in eV relative to the Fermi
level of the self-consistent field, or to the highest occupied level if the occupations
are fixed.

| Attribute or method | Type | Meaning |
|---|---|---|
| `system` | `System` | the crystal |
| `fermi` | float64 | the Fermi level of the self-consistent field in eV |
| `spins` | int32 | 2 with collinear spin, else 1 |
| `spinors` | bool | whether the bands are spinors, which hold one electron each, as with spin-orbit coupling or noncollinear `magmoms` |
| `bands` | int32 | the number of bands of the self-consistent field |
| `energies(k, *, bands=None)` | (S, K, B) or (S, B) float64 | the energies at K wave vectors or at one, in ascending order; with collinear spin S = 2, up first ([page](bands.md)) |
| `band_structure(path, *, points=51, bands=None)` | `ElectronicBandStructure` | the energies along a path ([page](bands.md#band-structures)) |
| `dos(mesh=None, *, energies=None, sigma=None, bands=None)` | `ElectronicDOS` | the density of states ([page](bands.md#densities-of-states)) |
| `thermal(temperatures, *, mesh=None)` | `ElectronicThermalProperties` | the free energy, entropy and heat capacity of the electrons excited across the Fermi level, per atom ([page](bands.md#electrons-at-a-temperature)) |
| `density()` | `VolumetricField` | the density of the valence electrons on the grid, e/Å³ ([page](fields.md)) |
| `magnetization(direction=None)` | `VolumetricField` | with spin, the magnetization density in μB/Å³: spin up minus spin down, or with noncollinear spins the component along `direction` ([page](fields.md)) |
| `electrostatic_potential()` | `VolumetricField` | the electrostatic potential energy of an electron, eV ([page](fields.md)) |
| `kinetic_energy_density()` | `VolumetricField` | the kinetic energy density of the bands, ½ Σ f \|∇ψ\|², eV/Å³ ([page](fields.md)) |
| `elf()` | `VolumetricField` | the electron localization function, from 0 to 1 ([page](fields.md)) |
| `local_dos(low, high, *, mesh=None, sigma=None)` | `VolumetricField` | the local density of states: the density of the states between two energies, e/Å³ ([page](stm.md#the-local-density-of-states)) |
| `projected_dos(mesh=None, *, energies=None, sigma=None, bands=None)` | `ProjectedDOS` | the density of states divided among the pseudo-orbitals of the atoms ([page](projections.md)) |
| `populations()` | `OrbitalPopulations` | the number of electrons in each pseudo-orbital of the atoms, and with spin the moments ([page](projections.md)) |
| `cohp(cutoff, mesh=None, *, energies=None, sigma=None, bands=None)` | `CrystalOrbitalPopulations` | the COHP and COOP of the pairs of atoms closer than `cutoff` Å, with their integrals ([page](bonding.md)) |
| `hyperfine(isotopes=None)` | [`HyperfineTensors`](hyperfine.md#results) | for a molecule or a defect with a spin, the hyperfine tensors of the nuclei, MHz; needs PAW datasets |
| `field_gradients(isotopes=None)` | [`FieldGradients`](field-gradients.md#results) | the electric field gradient at every nucleus, V/Å², with the quadrupole couplings, MHz; needs PAW datasets |
| `zero_field_splitting()` | [`ZeroFieldSplitting`](zero-field-splitting.md#results) | for a spin of 1 or more, computed at Γ, the zero-field splitting from the dipolar interaction of the electrons, MHz |
| `unfold(primitive, path, *, points=51, bands=None)` | `UnfoldedBandStructure` | the bands of a supercell unfolded onto a path of a primitive cell ([page](unfolding.md)) |
| `bader()` | `BaderResult` | the Bader charge and volume of each atom, and with spin the moment ([page](charges.md#bader-charges-of-a-ground-state)) |
| `work_function(axis=None)` | (2,) float64 | for a slab, the work functions of the upper and lower surfaces, eV ([page](slabs.md#work-functions)) |
| `stm(bias, *, side="upper", mesh=None, sigma=None, axis=None)` | [`TunnelingScan`](stm.md#results) | for a slab, the images of a scanning tunneling microscope ([page](stm.md)) |
| `dielectric(mesh=None)` | `DielectricResponse` | for an insulator, the high-frequency dielectric tensor and the Born effective charges ([page](dielectric.md)) |
| `dielectric_function(energies=None, *, mesh=None, bands=None, sigma=None, damping=None, scissors=0.0)` | [`DielectricFunction`](dielectric-function.md#results) | the dielectric tensor at the frequencies of light, from the transitions between the bands and the free carriers |
| `energy_loss(q, energies=None, *, mesh=None, broadening=0.5, kernel="adiabatic", cutoff=80.0)` | [`EnergyLoss`](energy-loss.md#results) | the energy loss of fast electrons and X-rays at finite momentum transfers, with the electrons responding to each other |
| `phonons(supercell, *, mesh=None, symmetry=None)` | [`Phonons`](../properties/phonons.md#results) | harmonic phonons by density-functional perturbation theory, on the wave vectors of a supercell ([page](dfpt.md)) |
| `hessian(supercell)` | `System` | the crystal repeated, with labels for training a potential: the second derivatives of the energy and, with collinear spins, the change of the moments ([page](hessian-labels.md#a-crystal-repeated)) |
| `electron_phonon(supercell, *, mesh=None, temperature=20000.0, sigma=None, symmetry=None)` | [`ElectronPhononCoupling`](electron-phonon.md#results) | for a metal, the coupling between electrons and phonons ([page](electron-phonon.md)) |
| `rpa(mesh=None, *, exchange_mesh=None, cutoff=None, frequencies=16)` | [`RPAEnergy`](rpa.md#results) | the energy with exact exchange and the correlation of the random-phase approximation, eV |
| `gw(kpoints=None, bands=None, *, mesh=None, cutoff=None)` | [`QuasiparticleEnergies`](gw.md#results) | for a crystal with a gap, the energies at which it gives up and takes electrons, in the GW approximation |
| `gw_band_structure(path, *, points=11, bands=None, mesh=None, cutoff=None)` | [`QuasiparticleBandStructure`](gw.md#bands-along-a-path) | the same along a path through the Brillouin zone |
| `mesh_error(fold=2)` | `MeshError` | the error of the energy caused by the mesh of k-points, eV per atom ([page](convergence.md#the-error-of-the-mesh)) |
| `magnetic_anisotropy(directions, *, mesh=None)` | [`MagneticAnisotropy`](magnetic-anisotropy.md#results) | with collinear spins, the magnetic anisotropy energy from the force theorem |

`bands` counts from the lowest band. The default is the number of bands in the
self-consistent field, which includes only a few empty ones, so ask for more if you want
to see more of the conduction bands.

## Errors

`electronic_structure` raises `InvalidParameter` if the calculator is not a `DFT`, and
otherwise the errors that `DFT.compute` raises for the system, such as `CalculationFailed`
if the self-consistent field does not converge. Its methods raise:

| Method | `InvalidParameter` for | `CalculationFailed` when |
|---|---|---|
| `energies` | `bands` that is not positive; wave vectors that are not three numbers each | a band does not converge |
| `band_structure` | `bands` that is not positive; a path that the phonons would refuse too | a band does not converge |
| `dos` | `bands` or `sigma` that is not positive; a mesh that is not one or three positive integers | a band does not converge |
| `projected_dos` | the same as `dos` | a band does not converge |
| `populations` | | a band does not converge |
| `thermal` | a negative temperature; a mesh as for `dos`; a fixed total moment, which gives each spin its own Fermi level | a band does not converge, or the bands still do not reach 20 kT above the chemical potential after six tries |
| `unfold` | a box that is not a supercell of the primitive cell; what `band_structure` refuses. `spectral` of the result refuses a `sigma` that is not positive | a band does not converge |
| `magnetization` | a field without magnetization; a `direction` with collinear spins, or one of zero length | |
| `work_function` | an axis that is not 0, 1, 2, x, y or z, or that differs from the axis of the dipole correction; a cell with a charge. `planar_average` of a field refuses the same names of axes | |
| `mesh_error` | a `fold` that is not an integer of 2 or more; HSE06, a fixed total moment, constrained moments or an excitation | a band does not converge |
| `dielectric` | a mesh as for `dos`; settings that the [response](dielectric.md) does not support yet, such as HSE06 or DFT+U; a [charged cell](charged-cells.md#what-is-refused) or a fixed total moment | the crystal is a metal, whose bands are not all full or empty; the self-consistent field cannot be converged further, as the response needs; a band or the response does not converge |
| `phonons` | a supercell or mesh that is not one or three positive integers; a box that is not periodic in every direction; an atom without a mass; a metal with `smearing="fixed"`; settings that the [response](dfpt.md) does not support yet; a charged cell or a fixed total moment | the self-consistent field cannot be converged further, as the response needs; a band or the response does not converge |

The other methods have their errors on their own pages: [`cohp`](bonding.md#errors),
[`stm` and `local_dos`](stm.md#errors),
[`hyperfine`](hyperfine.md#errors),
[`field_gradients`](field-gradients.md#errors),
[`zero_field_splitting`](zero-field-splitting.md#errors),
[`dielectric_function`](dielectric-function.md#errors),
[`energy_loss`](energy-loss.md#errors),
[`hessian`](hessian-labels.md#errors),
[`electron_phonon`](electron-phonon.md#errors),
[`rpa`](rpa.md#errors),
[`gw`](gw.md#errors) and
[`magnetic_anisotropy`](magnetic-anisotropy.md#errors). When several processes share the
calculation, all of them raise the error.

Some settings of the calculator do not work with every method, which then raises
`InvalidParameter`. The page of each method lists them. Two kinds of calculation in
particular support only some of the methods:

- **[Constrained moments](constraints.md).** The bands cannot be computed yet, because
  solving for them at the fixed density would leave out the field that holds the moments.
  This rules out `energies`, `band_structure`, `dos` and every other method that needs
  bands. The fields on the grid, `bader`, `hyperfine`, `field_gradients` and
  `work_function` still work.
- **[HSE06](functionals.md#hse06-bands).** `mesh_error`, `magnetic_anisotropy`,
  `dielectric`, `dielectric_function`, `phonons`, `hessian`, `electron_phonon`, `stm`,
  `rpa` and `gw` never work. No method that computes bands works if the self-consistent field ran on more
  processes than there are k-points times spins, so that several processes shared the
  bands of one k-point.
