# Electrons beyond the ground state

Read this with [dft.md](dft.md) before using orbital-free DFT, real-time TDDFT, hot electrons,
magnetism or what is derived from a ground state.

## Orbital-free DFT

`mdapy.calculators.OrbitalFreeDFT` keeps only the density: time and memory grow with the number
of atoms and there are no k-points. It runs on the processor and on a GPU. **It is accurate
for a few simple metals only** (the page compares aluminum), needs local pseudopotentials
(the BLPS library has Li, Mg, Al, Si, P, Ga, As, In and Sb; a file does not mean that a
functional describes the element), and `"wgc"` can fail for strongly disordered atoms. Check against `DFT` for the element
and property. `dft/orbital-free.md`.

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import OrbitalFreeDFT

ofdft = OrbitalFreeDFT(600.0, pseudopotentials={"Al": "al.lda.lps"})  # eV
result = ofdft.compute(build_crystal("fcc", 4.05, elements="Al"), ("energy", "forces"))
```

`kinetic=` is `"wt"` (default), `"ext-wt"`, `"wgc"`, `"lkt"` or `"tf-vw"`; the last two take
`electron_temperature` in K. With vacuum `"wt"` and `"wgc"` need `reference_density`, the valence
electrons per Å³ of the solid; `"ext-wt"` finds it itself, also for expanded crystals.

## Hot electrons and real time (GPU only)

Functions of `mdapy.properties.electronic`, with a `DFT`.

| What | Function | Page |
|---|---|---|
| energy absorbed from a femtosecond laser pulse, atoms at rest or with `move_atoms=True` | `laser_excitation(system, dft, pulse)` with `LaserPulse`, giving `LaserExcitation`; norm-conserving, LDA, PBE, PBEsol | `dft/laser-pulses.md` |
| stopping power of a fast atom (experimental) | `electronic_stopping`, giving `StoppingPower` | `dft/electronic-stopping.md` |
| heat capacity and coupling of hot electrons | `hot_electrons`, giving `HotElectrons`; `DFT(electron_temperature=)` | `dft/hot-electrons.md` |
| warm dense matter and Hugoniot | `shock_hugoniot` | `dft/warm-dense-matter.md` |
| absorption and emission of a color center | `DFT(excitation=)` | `dft/excited-states.md` |

`laser_excitation` and `electronic_stopping` follow the electrons in thousands of tiny time
steps, far longer than a ground state: run a small cell first and use `restart=`.

## From a ground state (GPU)

`electronic_structure(cell, dft)` gives an `ElectronicStructure`; its methods do the rest.

| What | Method, with what it returns | Page |
|---|---|---|
| bands, DOS, heat of electrons | `.band_structure`, `.dos`, `.thermal`: `ElectronicBandStructure`, `ElectronicDOS`, `ElectronicThermalProperties` | `dft/bands.md` |
| per orbital; bonds | `.projected_dos`, `.populations`, `.cohp`: `ProjectedDOS`, `OrbitalPopulations`, `CrystalOrbitalPopulations` | `dft/projections.md`, `dft/bonding.md` |
| bands of a supercell | `.unfold`: `UnfoldedBandStructure` | `dft/unfolding.md` |
| densities, potentials, charges | `.density`, `.elf`: `VolumetricField`; `.bader`: `BaderResult` | `dft/fields.md`, `dft/charges.md` |
| STM images of a slab; density of the states between two energies | `.stm(bias)`: `TunnelingScan`, whose `constant_current(height)` and `constant_height(height)` give a `TunnelingImage` for `plot.stm`; `bias` is that of the sample, negative for filled states; not HSE06. `.local_dos(low, high)`: `VolumetricField` | `dft/stm.md` |
| phonons without a supercell | `.phonons`; `.hessian` for training labels | `dft/dfpt.md`, `dft/hessian-labels.md` |
| dielectric tensor, Born charges, optical spectra | `.dielectric`, `.dielectric_function`: `DielectricResponse`, `DielectricFunction` | `dft/dielectric.md`, `dft/dielectric-function.md` |
| energy loss (EELS, inelastic X-ray scattering), plasmons at a momentum | `.energy_loss(q)`, `q` Cartesian in 1/Å and not zero: `EnergyLoss` with `loss`, `plasmon_energies`, `structure_factor`, for `plot.energy_loss`; choose `q` and `mesh` that fit each other | `dft/energy-loss.md` |
| energy with exact exchange and RPA correlation, of small cells | `.rpa(mesh)`: `RPAEnergy`, whose `energy` is for differences between crystals of the same atoms, no single atoms; norm-conserving pseudopotentials only; no forces | `dft/rpa.md` |
| band gap and bands of semiconductors and insulators, better than PBE or LDA | `.gw()`: `QuasiparticleEnergies` with `gap`, `direct_gap`, `energies`, `errors`, `doubtful`, at any `kpoints`; `.gw_band_structure(path)`: `QuasiparticleBandStructure` for `plot.quasiparticle_bands`; no metals, slabs or molecules; norm-conserving pseudopotentials with complete d shells (stringent PseudoDojo for Ga, Ge, As, In, Sn and others) | `dft/gw.md` |
| electron-phonon coupling | `.electron_phonon`: `ElectronPhononCoupling` | `dft/electron-phonon.md` |
| defect spins | `.hyperfine`, `.zero_field_splitting`: `HyperfineTensors`, `ZeroFieldSplitting` | `dft/hyperfine.md`, `dft/zero-field-splitting.md` |
| quadrupole couplings (NMR, NQR), Mössbauer splitting | `.field_gradients`: `FieldGradients` with `coupling` (MHz), `asymmetry`, `splitting` (mm/s); PAW datasets only, whose choice often limits the accuracy | `dft/field-gradients.md` |
| magnetic anisotropy | `.magnetic_anisotropy`: `MagneticAnisotropy` | `dft/magnetic-anisotropy.md` |
| error of the k-mesh | `.mesh_error`: `MeshError` | `dft/convergence.md` |

Results are saved and read with `write_electronic` and `read_electronic`; fields also with
`write_cube` and `read_volumetric`.

## Magnetism

`mdapy.properties.magnetism`, with a `DFT`: `exchange` (`Exchange`: couplings, spin waves,
Curie temperature; `dft/exchange.md`), `spiral_energies` (`SpiralEnergies`;
`dft/spin-spirals.md`), `spiralization` (`Spiralization`, Dzyaloshinskii-Moriya;
`dft/dmi.md`), `spiral_supercell` for the atoms and moments of a spiral, and `binder_crossing`
(`BinderCrossing`) for the Curie temperature of runs of several sizes, those of
`spin_monte_carlo` or of spin-lattice MD with `sample_magnetization`. An `Exchange` goes
directly into `SpinHamiltonian(result, cutoff)`.

Without a `DFT`, `spin_waves(system, hamiltonian, spiral=..., relax=...)` gives the magnons of any
`SpinHamiltonian` in linear theory, as `SpinWaves` (`properties/spin-waves.md`):
`.energies(q)` in meV, `.band_structure(path)` (`MagnonBandStructure`), `.dos()` (`MagnonDOS`),
`.moments(temperatures)` (`MagnonMoments`), and for neutrons `.scattering(q, temperature,
form_factors={"Mn": "Mn2+"})` (`MagnonScattering`) with `.spectrum(energies, resolution)`, or
`.powder(...)`, both a `MagnonSpectrum` for `plot.magnon_spectrum`.

- Papers write H = J S.S with each pair once; `SpinHamiltonian` counts pairs twice over unit
  vectors and is positive for a ferromagnet: pass -J S^2 / 2.
- Moments not at rest are refused: `relax=True`, also for rounded directions or a field across
  the moments. "not a minimum" means that the structure is wrong, not the numerics.
- `exchange` needs one magnetic atom per cell. Antiferromagnets, ferrimagnets and alloys:
  `pair_exchange(system, dft, mesh=3)` (`PairExchange`, `dft/pair-exchange.md`), LDA, PBE or
  PBEsol with or without +U, norm-conserving, collinear; `magmoms` only on magnetic atoms,
  induced moments (Pt) also in `follow`. Then `spin_waves(result.system,
  SpinHamiltonian(result, cutoff))`. Of its `bonds`, the column J holds the moments and
  J_bare is the force theorem of most papers. J belongs to the magnetic order it was
  computed in.
