# Verification of the DFT

A density functional code is only as useful as it is right. MDAPY's
[plane-wave DFT](dft.md) is checked in four ways, from the code to the physics: against
its own derivatives; against [Quantum ESPRESSO](https://www.quantum-espresso.org) 7.6
run on the same input; against the all-electron equations of state of 72 elements and
294 oxides, by the protocol of [Bosoni et al. (2024)](../reference/references.md#bosoni2024);
and against those of six magnetic elements with spin, of the Delta project. The first
two show that MDAPY solves the equations it means to solve. The last two measure its
results against the exact solution of density functional theory with the same
functional, where what remains is the error of the pseudopotentials.

| What | Against | How close | Section |
|---|---|---|---|
| forces, stress, symmetry, exchange and correlation, eigenvalues | MDAPY's own differences of the energy, libxc, NumPy | forces 1e-7 hartree/bohr, stress 5e-8 hartree | [Its own derivatives](#its-own-derivatives) |
| energy and each of its terms, eigenvalues, Fermi level, forces, stress, magnetization; norm-conserving, ultrasoft and PAW, with and without spin | `pw.x` on the same input, in the tests | energy below 1e-7 hartree per atom, stress 0.003 to 0.03 kbar, magnetization 1e-4 Bohr magneton | [The calculator against Quantum ESPRESSO](#the-calculator-against-quantum-espresso) |
| dielectric tensor and Born effective charges; HSE06 gaps; magnetic anisotropy with spin-orbit coupling | `ph.x` and `pw.x` on the same input | ε∞ and Z* 2e-5, gap 0.012 meV, anisotropy 0.06 μeV per atom | [The response to a field, HSE06 and spin-orbit coupling](#the-response-to-a-field-hse06-and-spin-orbit-coupling) |
| bands, spinors, densities of states, projections, Bader charges, densities and potentials, work functions, phonons by perturbation theory | `pw.x`, `dos.x`, `projwfc.x`, `pp.x`, `ph.x`, critic2, in the tests | bands 2e-9 to 5e-8 hartree; spinors 1.3e-6 eV | [The electronic structure against Quantum ESPRESSO](#the-electronic-structure-against-quantum-espresso) |
| equations of state of 288 elemental crystals and 294 oxides, PseudoDojo | the paper's Quantum ESPRESSO; WIEN2k and FLEUR | ν below 0.013 against Quantum ESPRESSO; against the all-electron codes the ν of Quantum ESPRESSO, structure by structure | [All-electron equations of state](#all-electron-equations-of-state) |
| the same with SSSP 1.3, 256 structures | the paper's Quantum ESPRESSO, and `pw.x` 7.6 where they differ | 248 within ν 0.01 | [With SSSP](#with-sssp) |
| six magnetic elements with spin | `pw.x` on the same input; WIEN2k | ν below 0.005 against `pw.x`; Δ 0.3 to 1.7 meV per atom with SSSP | [Magnetic elements](#magnetic-elements) |
| `relax_moments` on CrCoNi expanded, whose field converges neither in MDAPY nor in `pw.x` | the states found by 140 runs of every mixing | a result from each of 38 starts; the lowest of eight random starts 0.2 and 1.4 meV per atom above the lowest found | [Moments that compete](#moments-that-compete) |
| spin spirals: energy, forces, stress, LDA and PBE | the supercell of a commensurate spiral and the collinear antiferromagnet; differences of the energy of an incommensurate one | energy 1e-11 hartree per cell; forces and stress 5e-9 converged far, 2e-7 at the tolerances of the tests | [Spin spirals](#spin-spirals) |
| electronic stopping in real time | the exponential of a dense Hamiltonian; energy, time reversal, Galilei's boost and slow motion; the published stopping of hydrogen in aluminum | energy gained and work of the projectile 0.01 % apart with steps of 0.0125 Å; 1 % from the published values below 1 atomic unit, 3 to 5 % above, of which the pseudopotentials explain about half | [Electronic stopping](#electronic-stopping) |
| electrons in a laser pulse; the spectrum after a kick | work and energy; the sum over the bands; ABACUS with the same pulse | 1e-5 hartree of the energy and 5e-5 of the current of ABACUS, falling with the step | [Laser pulses](#laser-pulses) |
| exchange interactions, stiffness and Curie temperatures from flat spirals | classical Heisenberg models of known J, in the tests; bcc iron against the k-points and published values | J of the models 1e-12 meV; iron: J and T<sub>C</sub> converged to 2 % with 16³ k-points, the stiffness from 24³ on, where it agrees with a published plane-wave value and lies a fifth to a third below those of the atomic sphere approximation | [Exchange interactions](#exchange-interactions) |
| exchange between all magnetic atoms, from the response | MDAPY's own noncollinear calculations with moments held at small angles; NumPy; other magnetic orders | 1 to 4 % of the energies of held moments in Fe, FeCo, MnO and NiO; response 1e-9 relative | [Exchange between all magnetic atoms](#exchange-between-all-magnetic-atoms) |
| the density of the states between two energies, and STM images | `pp.x` on the same input; the energies of the bands; plane waves of a much higher cutoff | 1e-7 to 1e-5 of the largest value of `pp.x`; from 3 to 6 Å above flat surfaces the average within 4 % of the high cutoff | [STM images](#stm-images) |
| exact exchange and RPA correlation | formulas in NumPy, the electron gas, ABINIT with the same pseudopotential | response and energies 1e-12 of NumPy, its long waves 1e-8; silicon: exchange 1e-6 hartree from ABINIT, correlation without the long waves at **q** = 0 8e-6 | [Exact exchange and RPA energies](#exact-exchange-and-rpa-energies) |
| quasiparticle energies with GW | sums over all poles of the response in NumPy, ABINIT with the same pseudopotential, published PAW values | sums 1e-6 hartree; correction of the gap 0.01 eV from ABINIT for silicon and 0.02 eV for MgO; gaps of C, Si, SiC and MgO 0.02 to 0.22 eV from the published ones | [Quasiparticle energies with GW](#quasiparticle-energies-with-gw) |
| energy loss at finite momentum: RPA and the adiabatic kernel, LDA and PBE, cold and hot electrons; norm-conserving, ultrasoft, PAW | formulas in NumPy, free electrons, `turbo_eels.x` with the same pseudopotential; the relations between the spectrum and its sums | NumPy 2e-3 of the response; `turbo_eels.x` mostly 1e-5 to 5e-4 of a peak of 0.5 to 8, at most 5e-3, with ultrasoft pseudopotentials 2e-3 to 1e-2 | [Energy loss at finite momentum](#energy-loss-at-finite-momentum) |
| charged cells: energy, forces, stress, magnetization; norm-conserving, ultrasoft, PAW, HSE06 | `pw.x` with `tot_charge` on the same input; the Madelung energy of a point charge; differences of the energy; the Fermi level as −dE/dq | energy 1e-7 hartree, all of it the Ewald sum of `pw.x`, forces 3e-7 hartree/bohr, stress 0.02 kbar; Madelung term 2e-5 of its value | [Charged cells](#charged-cells) |
| excited states with given occupations: energy, forces, stress, levels; norm-conserving, ultrasoft, PAW, HSE06, r2SCAN, DFT+U | differences of the energy; dE/df against the eigenvalues; the state of a fixed moment; `pw.x` with `occupations = 'from_input'` | dE/df 1e-7 hartree, forces 3e-7 hartree/bohr (norm-conserving); `pw.x` within 2e-6 hartree, forces 1e-5 hartree/bohr | [Excited states](#excited-states) |
| zero-field splitting: the tensor of Gaussian orbitals; O₂, CH₂ | integrals in closed form, point dipoles, exact spin algebra; PyZFS on the same orbitals; published and measured values | 1e-6 of the closed forms, 4e-8 of PyZFS with its sum over the images | [Zero-field splitting](#zero-field-splitting) |
| hyperfine tensors of radicals and of NV⁻ | closed forms and all-electron radial atoms, in the tests; all-electron calculations in Gaussian functions; GPAW, `gipaw.x`; published and measured values | dipolar part 1 to 3 %; contact 1 MHz (¹H), 3 MHz (¹⁴N), 2 % (¹³C); NV⁻ 1 % (¹³C) and 3 % (¹⁴N) of published PBE values | [Hyperfine tensors](#hyperfine-tensors) |
| electric field gradients of PAW fields: 7 crystals with metals and oxides, 6 molecules, NV⁻ | lattice sums, closed forms, in the tests; ABINIT on the same datasets; the all-electron codes Elk and, for molecules, PySCF; published and measured values | the parts 5e-7 or better in the tests; each part 1e-4 to 1e-2 of ABINIT's; 1 to 18 % from all-electron with pslibrary, mostly 1 to 3 % with better datasets | [Electric field gradients](#electric-field-gradients) |
| the correction of a charged defect for the size of its cell | a charge in a dielectric medium, whose energy alone is an integral; pydefect | 1e-6 eV for the charge; the term of the point charges 1e-6 eV | [Charged defects](#charged-defects) |
| the free energy of exchange and correlation of hot electrons: points, entropy, forces, pressure, `"lda_gdsmfb"` and `"kdt16"` | the program of its authors, libxc, the published equations; T dF/dT and differences of F; ABACUS on the same input; published pressures of aluminum | points 1e-15 of the authors' program; ABACUS 34 μeV per atom, 0.001 GPa; the published change of the pressure within 0.6 GPa in LDA and, in GGA, to about 2 % with an ultrasoft and 12 % with a norm-conserving pseudopotential | [Exchange and correlation of hot electrons](#exchange-and-correlation-of-hot-electrons) |
| the luminescence and absorption of a defect with its phonons | closed forms, sums over levels, exact arithmetic; nonrad, PyPhotonics; the energies along the path against the force constants, with the DFT | bands 1e-6 of their peak, overlaps 2e-13; the quantum along the path within 0.1 % | [Luminescence of defects](#luminescence-of-defects) |
| the core of a screw dislocation in aluminum with a flexible boundary | published numbers | distance of the partials 4.9 and 7.3 Å by two measures, published 5.0 and 7.5 Å | [A dislocation core in aluminum](#a-dislocation-core-in-aluminum) |

## Its own derivatives

The tests check, each time they run:

| Quantity | Against | Agreement |
|---|---|---|
| forces | central differences of the energy of displaced atoms (silicon, aluminum, iron with spin; norm-conserving, ultrasoft and PAW) | 1e-7 hartree/bohr |
| stress | differences of the energy of strained cells whose plane waves keep their Miller indices | 5e-8 hartree |
| symmetry | the same cell on the whole mesh of k-points without symmetry | 1e-14 hartree (norm-conserving), 1e-8 (PAW, see below) |
| exchange and correlation | [libxc](https://libxc.gitlab.io), point by point, with and without spin | 1e-10 of the energy |
| eigenvalues | the dense matrix of the Hamiltonian diagonalized by NumPy | 1e-10 hartree |
| PAW one-center terms on the GPU | a NumPy implementation of the same equations | 1e-11 of each term |

With PAW, the one-center terms are integrated over a set of directions that is not
cubic, as in Quantum ESPRESSO; a cell run without symmetry keeps a trace of that, 1e-8
hartree in bcc iron, which the symmetry, averaging the occupations and strengths of the
projectors over the operations, removes, as Quantum ESPRESSO's does.

## Quantum ESPRESSO on the same input

Every term of the energy, the eigenvalues, the Fermi level, the forces, the stress and
the magnetization agree with `pw.x` 7.6 on the same cells, pseudopotentials, cutoffs,
k-points and FFT grids, for norm-conserving, ultrasoft and PAW pseudopotentials, with
and without spin, with and without symmetry. The tests run `pw.x` each time; the
numbers are on the page of the [DFT](#the-calculator-against-quantum-espresso).

### The response to a field, HSE06 and spin-orbit coupling

`benchmarks/dft_features.py` runs the newer parts of the DFT and Quantum ESPRESSO 7.6 on
the same input: PseudoDojo 0.4 PBE standard at the cutoffs of its normal hints, every
k-point of each mesh given to both codes, without symmetry.

The high-frequency dielectric tensor and the Born effective charges, against `ph.x`
(`epsil`) on a 6 × 6 × 6 mesh shifted off Γ (at k + G = 0 `ph.x` takes the radial
derivative of each projector as zero; see the
[electronic structure](#the-electronic-structure-against-quantum-espresso)):

| Crystal | ε∞ (average of the diagonal) | largest difference of ε∞ | Z* of the first atom | largest difference of Z* |
|---|---:|---:|---:|---:|
| Si | 12.994316 | 4.6e-06 | −0.0061 | 7.5e-06 |
| C | 5.762395 | 1.3e-07 | +0.0003 | 2.2e-07 |
| SiC | 6.926476 | 1.6e-06 | +2.699091 | 1.3e-06 |
| BN | 4.543149 | 5.4e-07 | +1.906811 | 5.9e-07 |
| AlAs | 9.275208 | 8.0e-06 | +2.112282 | 1.8e-05 |
| MgO | 3.191764 | 2.2e-07 | +1.988627 | 9.8e-06 |
| LiF | 2.050827 | 3.8e-07 | +1.052388 | 6.3e-06 |
| NaCl | 2.510214 | 3.3e-06 | +1.099944 | 3.5e-06 |

The charges of silicon and carbon, not zero, are those of the mesh and the cutoff, the
same in both codes.

HSE06 on a 3 × 3 × 3 mesh through Γ, the wave vectors of the exchange on the same mesh,
without the extrapolation or the treatment of the divergence at q + G = 0 (`pw.x`'s
`exxdiv_treatment = 'none'`, `x_gamma_extrapolation = .false.`), against `pw.x`: the gap
between the highest occupied and the lowest empty band over the mesh, and the energy.

| Crystal | gap (eV) | difference of the gap (meV) | difference of the energy (meV/atom) |
|---|---:|---:|---:|
| Si | 1.43935 | +0.002 | +0.0003 |
| C | 5.72018 | +0.012 | +0.0001 |
| SiC | 3.65248 | +0.004 | +0.0000 |
| MgO | 6.64482 | +0.002 | +0.0002 |
| LiF | 11.53845 | +0.004 | +0.0001 |

Spin-orbit coupling with the fully relativistic PseudoDojo files: the magnetic anisotropy
energy, the energy with the magnetization along one direction less that along another,
of bcc iron and fcc nickel on a 12 × 12 × 12 mesh and hcp cobalt on 12 × 12 × 8,
Marzari-Vanderbilt smearing of 0.1 eV, against `pw.x` with `lspinorb`:

| Crystal | directions | MDAPY (μeV/atom) | `pw.x` (μeV/atom) | difference (μeV/atom) |
|---|---|---:|---:|---:|
| Fe | [111] − [001] | +1.55 | +1.50 | +0.06 |
| Co | [100] − [001] | +50.81 | +50.82 | −0.01 |
| Ni | [111] − [001] | −0.79 | −0.82 | +0.03 |

The few μeV of iron and nickel are far from converged in the mesh at 12 × 12 × 12; the
comparison is of the two codes on the same input.

```bash
python benchmarks/dft_features.py prepare features   # pseudopotentials, cases, inputs of QE
python benchmarks/dft_features.py mdapy features      # MDAPY on the GPU
# pw.x (and ph.x after it) in a folder of its own for each input of features/qe
python benchmarks/dft_features.py qe features eps-Si  # each case, reading its outputs
python benchmarks/dft_features.py report features
```

## The calculator against Quantum ESPRESSO

Its [speed against Quantum ESPRESSO](../performance/dft.md) on GPUs and processors is on
its own page.

Quantum ESPRESSO 7.6 (`pw.x`) runs on the same cells, PseudoDojo files, cutoff,
k-points, FFT grid and smearing, with `pbe_pw`. The tests run it each time. The
differences:

| | Silicon, diamond, aluminum (four smearings) | bcc iron, fcc nickel, antiferromagnetic chromium, with spin |
|---|---|---|
| total energy and each of its terms | below 1e-7 hartree per atom | below 1e-7 hartree per atom once the rounded constant below is allowed for |
| eigenvalues of the occupied bands, Fermi level | below 1e-7 hartree | below 1e-6 hartree |
| forces | below 1e-7 hartree/bohr | |
| stress, in sheared cells | 0.003 kbar | 0.02 kbar |
| magnetization | | below 1e-4 Bohr magneton |

With the ultrasoft files of pslibrary 1.0.0, on one grid and on two (`ecutrho`
4 and 8 times `encut`), silicon and aluminum agree in every term of the
energy, the occupied eigenvalues and the Fermi level to 1e-7 hartree and in
the forces to 1e-7 hartree/bohr; bcc iron with spin in the energy to 1e-7
hartree per atom once the rounded constant is allowed for, and in the
magnetization to 1e-6 Bohr magneton. The stress of sheared silicon agrees to
0.01 kbar, that of sheared iron with spin to 0.03 kbar, and both with
differences of strained cells at a fixed basis to 1e-7 hartree.

With the PAW files of pslibrary 1.0.0 (`ecutrho` 8 times `encut`),
aluminum, silicon of two displaced atoms and bcc iron with spin agree in the
energy to 1e-8 hartree per atom (iron once the rounded constant is allowed
for), in the occupied eigenvalues to 1e-7 hartree, in the forces to 1e-7
hartree/bohr, in the stress to 0.01 kbar and, iron, in the magnetization to
1e-6 Bohr magneton.

With DFT+U against Quantum ESPRESSO's `HUBBARD (atomic)`, antiferromagnetic NiO
of four displaced atoms with U = 6 eV on the 3d of nickel, and two displaced
atoms of copper without spin with U = 4 eV, agree in the energy to 1e-8 hartree
per atom (NiO once the rounded constant is allowed for), in the Hubbard energy
to the 8 digits Quantum ESPRESSO prints, in the traces of the occupations to
1e-5, in the forces to 1e-6 hartree/bohr, in the stress to 0.003 kbar, in the
occupied eigenvalues to 1e-6 hartree and, NiO, in the magnetization to 1e-6
Bohr magneton. With ultrasoft and PAW pseudopotentials, two displaced atoms of copper
(PAW of pslibrary, U = 4 eV) and nickel with spin (the semicore ultrasoft dataset of
pslibrary) agree with `pw.x` in the forces to 4e-7 hartree/bohr, in the stress to 1e-7
hartree/bohr³ and in the occupied eigenvalues to 1e-7 hartree, and the change of the
forces and of the stress that U makes agrees with differences of the energy to 3e-6; the
energy agrees to 1e-8 hartree (nickel 2e-11), as without U, the Hubbard energy to 1e-8
hartree and the traces of the occupations to the five decimals `pw.x` prints.

With DFT+U on spinors, against `pw.x` with `noncolin`: antiferromagnetic NiO of four
displaced atoms with its moments along a skew axis (LDA, U = 6 eV on the 3d of nickel)
agrees in the energy to 1e-8 hartree, in the Hubbard energy to 2e-7 hartree, in the
magnetization to 2e-6 Bohr magneton and in the forces to 1e-6 hartree/bohr. Two atoms of
iron with spin-orbit coupling (the fully relativistic PseudoDojo, U = 3 eV on the 3d),
magnetized along z and along x, agree in the energy to 1e-8 hartree, in the Hubbard
energy to 2e-7 hartree, in the forces to 2e-7 hartree/bohr, in the magnetization along
the axis to 2e-5 Bohr magneton, and in the energy of magnetic anisotropy, E(x) − E(z),
to 5e-9 hartree. The magnetization of `pw.x` leans off the axis by up to 4e-4 Bohr
magneton, its direction soft at its threshold of 1e-10 Ry; MDAPY's stays on it to 1e-6,
as the mirror normal to the axis holds it. The Hubbard energy is not stationary, and
agrees to the first order in the density of `pw.x`.

With the dipole correction, against `pw.x` with `tefield` and `dipfield` on the same jump
of the sawtooth (`edir`, `emaxpos` and `eopreg`), and `pp.x` after it: a water molecule
upright in a box (norm-conserving) agrees in the energy to 3e-9 hartree, in the forces to
2e-7 hartree/bohr and in the dipole to the four digits `pw.x` prints, its electrostatic
potential with the sawtooth point by point to 2e-6 eV over 100 eV, and its work functions
to 1e-5 eV; a slab of three layers of aluminum (111) with silicon on one side
(ultrasoft) in the energy to 3e-9 hartree and in the forces to 2e-9 hartree/bohr.
`pw.x` gives no stress with the correction; MDAPY's agrees with differences of strained
cells at a fixed basis to 3e-8 hartree, the water and the slab, with LDA. The vacuum on
both sides of the water is flat, and the two vacuum levels differ by 4πp/A, the step of
a layer of dipoles p per area A.

With the constraint of the moments against `pw.x` with `constrained_magnetization =
"atomic"` and the same `lambda` (`"penalty"`, with the linear edge of the weights of
`pw.x` where MDAPY's are smooth): fcc nickel held at 5.4 Bohr magnetons, `pw.x`'s
`starting_magnetization` times the valence, agrees in the radius of the spheres to 1e-4
bohr, in the moment of the sphere to the 1e-4 Bohr magneton `pw.x` prints, in the energy
of the constraint to 1e-7 hartree, in the energy without it, which is `pw.x`'s total, to
1e-7 hartree, and in the magnetization to 1e-5 Bohr magneton. `pw.x` leaves the terms of
the spheres out of the forces. In two atoms of bcc iron held at 1.3 and 3.1 Bohr magnetons,
where those terms are 3e-5 hartree/bohr in the forces and 3e-3 hartree in the derivative
by the strain, MDAPY's agree with differences of the energy to 2e-7 hartree/bohr and
1e-7 hartree. With `"exact"`, the derivative of the energy by the value of a moment agrees
with −μ to 2e-5 eV per Bohr magneton. Of noncollinear spins, against `pw.x` with `noncolin`
and the same constraint: bcc iron held at 1.5 Bohr magnetons along a direction of no
symmetry agrees in the energy of the constraint to 1e-8 hartree, in the energy without it
to 2e-8 hartree and in the magnetization of the cell to 1e-6 Bohr magneton; two atoms of
iron off their sites held at moments in two directions have forces and a derivative by the
strain that agree with differences of the energy to 2e-7 hartree/bohr and 2e-7 hartree, with
LDA and with PBE.

With noncollinear spin, against `pw.x` with `noncolin`: iron tilted 40 degrees from z
agrees in the energy to 2e-8 hartree and in the size of the magnetization to 1e-5 Bohr
magneton (without spin-orbit `pw.x` lets its direction drift by 1e-4; MDAPY keeps it),
and gives the collinear energy to 1e-13 hartree with LDA and with PBE. Three atoms of
chromium on a triangular lattice with their moments at 120 degrees, breathing so that the
forces are not zero, agree in the energy to 2e-8 hartree, in the forces to 4e-8
hartree/bohr, in the eigenvalues to 1e-6 hartree and in the absolute magnetization to
2e-5 Bohr magneton, with LDA; their strain derivative agrees with differences of strained
cells to 2e-7 hartree.

With PBE the gradient correction of exchange is the multi-collinear one where |**m**| is
small against n, passing smoothly to that of (n ± |**m**|)/2 where it is not
([Noncollinear magnetism](noncollinear.md)); `pw.x` does not have it, so noncollinear PBE is
checked by itself. At points and on the grid, with |**m**| up to 0.97 of n, it gives the
collinear functional of moments along any axis, of either sign, to 1e-11 of the potentials,
and its potentials and derivative by the strain agree with differences of the energy, the
potentials to 1e-8 of their size, the strain derivative with a difference that falls as the
square of the step. Two moments of iron held 1 and 3 degrees from parallel change the
energy as the square of the angle (the ratio 8.99, against 9), twice the change over the
angle agreeing with the torque of the constraint fields to 0.03 % at 1 degree; held parallel
and antiparallel they give the collinear energies to 4e-13 hartree. The breathing triangle of chromium converges with PBE in 24 steps at 20
hartree and in 23 at 25 hartree, its angles within 2e-4 degree of 120, where `pw.x`, whose
gradient of |**m**| has a kink where the magnetization vanishes between the atoms, stalls at
5e-8 Ry after 67 steps at 20 hartree.

Noncollinear spins with ultrasoft and PAW pseudopotentials, against `pw.x` with `noncolin`
at 15 hartree on 2 × 2 × 1 k-points, with LDA: the breathing triangle of chromium (GBRV's
ultrasoft file) agrees in the energy to 1e-8 hartree, in the stress to 3e-8 hartree/bohr³
and in the absolute magnetization to 3e-8 Bohr magneton; PAW iron of pslibrary in the same
triangle, moments of 3.1 Bohr magnetons, in the energy to 7e-9 hartree, in the forces to
2e-7 hartree/bohr, in the stress to 6e-9 hartree/bohr³, in the one-center energy to 6e-8
hartree and in the occupied levels to 7e-7 hartree (`pw.x` lets the angles drift, its net
magnetization 6e-4 to 2e-3 Bohr magneton; MDAPY keeps them). Iron tilted 40 degrees from z,
ultrasoft and PAW, gives the collinear energy to 2e-12 hartree, the forces to 3e-8
hartree/bohr and the strain derivative to 8e-7 hartree, with PBE; the one-center terms of
a magnetization along one axis are the collinear ones to 1e-14, and those of a
magnetization that turns their strengths agree with differences of the energy. The strain
derivative of the ultrasoft triangle agrees with differences of strained cells to 2e-7
hartree, the symmetry of the magnetic group (6 of 18 k-points) gives the whole mesh's
energy to 2e-13 hartree and forces to 4e-9 hartree/bohr. With PBE, the triangle of
chromium with the ultrasoft file converges in 27 steps and that of iron with PAW in 31,
their angles within 2e-4 degree of 120; iron in that triangle converges in `pw.x` with
neither file, from the kinks of |**m**| above.

With spin-orbit, against `pw.x` with `lspinorb` and PseudoDojo's FR pseudopotentials: two
atoms of gold in a sheared cell, one off its site, without magnetism, agree in the energy to
2e-8 hartree, in the forces to 3e-7 hartree/bohr, in the stress to 1e-8 hartree/bohr³ and in
the eigenvalues to 1e-7 hartree, every level twice. Tetragonal iron (c/a 1.1, LDA) magnetized along z and
along x agrees in the energy to 3e-8 hartree and in the magnetization to 1e-6 Bohr
magneton, its size changing with the direction (2.7421 and 2.7459), and in the energy of
magnetic anisotropy, 5.4e-5 hartree, to 3e-11; with PBE the magnetized energies part by
9e-7 hartree, from the rounded constant of Quantum ESPRESSO's spin-polarized PBE (below).
The forces of gold
and strain derivative agree with central differences of the energy to 2e-7. Scalar-relativistic
pseudopotentials with spin-orbit give the field without spin to 1e-9 hartree.

What differs is Quantum ESPRESSO's own:

- Its Ewald sum is converged to about 1e-7 Ry.
- Its spin-polarized PBE correlation takes γ = 0.031091, rounded, where its
  paramagnetic one takes (1 − ln 2)/π². This moves the energy of iron by 1e-6
  hartree, and with PAW by 4e-6 more through the one-center densities. A NumPy
  evaluation of the difference on MDAPY's densities accounts for it to 1e-8.
- It leaves gradient corrections out where the density or its gradient is small: without
  spin those of the exchange and the correlation where the density is not above
  1e-6 e/bohr³ or the square of its gradient not above 1e-10, whatever the density; with
  spin that of the correlation at 1e-6 and 1e-12, and both where the density is negative,
  as the Fourier tails of the partial core charges leave it in a vacuum. Its energy of a
  density then depends on whether it is given as two equal spins, and its potential is not
  the derivative of the energy at the edges of those regions. MDAPY's energy is one
  functional, odd in the density, with one cut (a spin density of 5e-11 e/bohr³), and its
  potential the exact derivative. In bulk the two are the same.
- What `pw.x` leaves out is 4.5e-7 hartree for a slab of three layers of aluminum with
  silicon on it, and moves the electrostatic potential around a water molecule by up to
  3e-5 eV. For an O₂ molecule in a box of 5 to 6 Å it is 8e-8 hartree, at any cutoff of the
  density, and 2e-8 hartree in what HSE06 adds to PBE. The tests of the slab and of HSE06
  evaluate it in NumPy on MDAPY's density and add it to `pw.x`'s energy; the two then agree
  within 1e-8 hartree. The potential of water is compared with LDA.
- A molecule with spin differs more where its density rings about zero: triplet O₂ at 544 eV
  with PBE by 63 meV with a density cutoff of four times that of the bands, where both are
  more than 0.1 eV from the converged energy (`pw.x` by 0.24 eV, MDAPY by 0.17), and by
  0.01 meV with eight times, where the forces agree to 1e-4 eV/Å.

The screened exchange of HSE06 is the same function as `pw.x`'s, and agrees to 6e-7 of its
value with the numerical integral of the published exchange hole, at 1500 points of that box.
libxc 7.0.0's `gga_x_wpbeh`, at the same screening and densities, gives another value: 1e-4
hartree of 6.94 for the box, and up to 2.6 % at single points of low density.

The forces also agree with differences of the energy of displaced atoms, to 1e-7
hartree/bohr. The stress agrees with differences of strained cells whose plane
waves keep their Miller indices, to 5e-8 hartree.

With HSE06, `pw.x` runs silicon of eight atoms moved off their sites at Γ, one q-point and
q = 0 without extrapolation or regularization (`x_gamma_extrapolation = .false.`,
`exxdiv_treatment = 'none'`), both taking π/ω² there: what HSE06 adds to the energy of PBE
agrees to 1e-8 hartree, the occupied levels to 1e-7 hartree and the forces to 1e-6
hartree/bohr. The stress agrees with differences of the energy to 2e-7 hartree; that of
`pw.x` differs from it by a pressure, half the derivative by the volume of the term of
q + G = 0 (the exchange of each band with itself, π/ω² over the volume), which both energies
hold, and by up to 1e-6 hartree/bohr³ (0.3 kbar) besides: `pw.x`'s stress of exact
exchange is δE_x/(2Ω) + T/4 where the derivative of the energy is δE_x/Ω + T (T the
derivative of the kernel, `exx_stress` of `exx_bp.f90`), which its own bands reproduce to
2e-9 hartree/bohr³ and differences of its own energies under strain confirm. For triplet O2
in a box with spin at 40 hartree, what HSE06 adds to the energy of PBE agrees to 1e-9
hartree and the forces to 6e-7 hartree/bohr; its occupied levels move away from those of
`pw.x` by 3e-6 to 4.4e-6 hartree more than with PBE: beyond s = 8.3, in the tails of the
density, both hold the reduced gradient of the short-range exchange near 8.57, but the
potential of `pw.x` (`pbexsr`) leaves out the derivative of that cap; `pw.x` with it put in
agrees with MDAPY's levels to 4e-7. On a mesh of 2 × 2 × 2 k-points (q the same), two atoms
of silicon in a sheared cell, one off its site: what HSE06 adds to the energy of PBE agrees
to 1e-9 hartree, the forces to 5e-8 hartree/bohr and the occupied levels to 5e-8 hartree,
and the strain derivative agrees with differences of the energy to 1e-7.

With r2SCAN, `pw.x` 7.6 built with libxc 7.1.2 runs silicon and iron with spin in sheared
cells: the energies agree to 2e-8 hartree, the forces to 2e-8 hartree/bohr, the stress
to 0.002 kbar, the occupied levels to 1e-8 hartree and the magnetization to 1e-9 Bohr
magneton; the stress agrees with differences of the energy to 1e-8 hartree, and the
forces with them before their mean is taken out to 1e-9 hartree/bohr. Compare with
libxc 7 or newer: older ones cap the gradient where τ is below the bound of von Weizsäcker, which `pw.x`
turns off only from 7 on, and its stress of iron is then off by 3e-6 hartree/bohr³ (0.9 kbar).

**r2SCAN with PAW datasets**, which `pw.x` does not take, is checked otherwise:

| Part | Against | Agreement |
|---|---|---|
| the one-center energies and their derivatives by the occupations, C and Fe, without and with spin | a NumPy implementation of the tests | 6e-12 of the largest |
| the kinetic energy density of the core of C, Fe and Cu, of the JTH datasets | the program `atompaw` 4.2, which made them | 1e-5 to 3e-3 |
| forces of diamond and of iron with spin, sheared cells | central differences of the energy | 5e-9 hartree/bohr |
| the strain derivative of the same | the same | 3e-8 hartree |
| the same with DFT+U on iron | the same | 2e-8 hartree/bohr, 1e-7 hartree |
| the bands on their own grid, coarser than that of the density | both on the finer grid | 1e-9 hartree |

Spin polarization of free atoms, the energy without spin less that with it, in
millihartree. The all-electron atoms, scalar-relativistic with the same occupations, are of a radial
program of our own, once with every electron relaxed and once with the core of PBE without spin, as in a
dataset; MDAPY with pslibrary's datasets in a cube of 9 Å, `ecutrho` 14 times `encut`:

| | PBE: relaxed, frozen core | MDAPY | r2SCAN: relaxed, frozen core | MDAPY |
|---|---:|---:|---:|---:|
| C, 4 unpaired electrons | −108.94, −109.05 | −109.11 | −59.62, −59.64 | −59.74 |
| N, 3 | 106.29, 106.21 | 106.28 | 150.33, 150.01 | 150.20 |
| Si, 4 | −132.59, −132.70 | −132.57 | −94.83, −95.37 | −95.07 |

Lattice constants (Å) of the equation of state from five volumes, within 4 % of the middle one. MDAPY with
pslibrary's datasets, for copper that with 3s and 3p in the core and that with them in the valence; GPAW 24.6
with its own datasets at 800 eV; ABINIT 10.4.7 with the JTH datasets, to which the kinetic energy
densities of the core made by MDAPY were added:

| | PBE: MDAPY | GPAW | ABINIT | r2SCAN: MDAPY | GPAW | ABINIT |
|---|---:|---:|---:|---:|---:|---:|
| C | 3.573 | 3.573 | 3.573 | 3.562 | 3.561 | 3.561 |
| Al | 4.043 | 4.047 | | 3.993 | 3.998 | |
| Si | 5.470 | 5.477 | | 5.441 | 5.451 | |
| Cu | 3.630, 3.633 | 3.643 | 3.628 | 3.576, 3.581 | 3.591 | 3.582 |

Silicon with a norm-conserving pseudopotential made with r2SCAN, whose file holds the kinetic energy
density of its core, has 5.440 Å. Such a file agrees with `pw.x` as those without it: silicon and iron with
spin to 2e-8 hartree.

The JTH datasets are made to leave their compensation charge out of the exchange-correlation
energy, as ABINIT does; MDAPY has it in, as Quantum ESPRESSO. With them MDAPY finds 3.642 Å for copper with PBE
and 3.555 Å with r2SCAN, off by 0.014 and 0.027 Å, but 3.572 and 3.559 Å for
carbon. The field of JTH's silicon does not converge with r2SCAN; that of pslibrary's does.

!!! quote "Please cite"
    The pseudopotentials ([van Setten et al. 2018](../reference/references.md#vansetten2018)
    for PseudoDojo) and the functional ([Perdew and Wang 1992](../reference/references.md#perdew1992),
    [Perdew et al. 1996](../reference/references.md#perdew1996), for PBEsol
    [Perdew et al. 2008](../reference/references.md#perdew2008), for r2SCAN
    [Furness et al. 2020](../reference/references.md#furness2020), and for HSE06
    [Heyd et al. 2003](../reference/references.md#heyd2003) and
    [Lin 2016](../reference/references.md#lin2016)); the methods:
    [Theurich and Hill (2001)](../reference/references.md#theurich2001) for spin-orbit,
    [Davidson (1975)](../reference/references.md#davidson1975),
    [Kresse and Furthmüller (1996)](../reference/references.md#kresse1996),
    [Kerker (1981)](../reference/references.md#kerker1981),
    [White and Bird (1994)](../reference/references.md#white1994),
    [Nielsen and Martin (1985)](../reference/references.md#nielsen1985),
    [Methfessel and Paxton (1989)](../reference/references.md#methfessel1989),
    [Marzari et al. (1999)](../reference/references.md#marzari1999).
    The comparisons are with Quantum ESPRESSO
    ([Giannozzi et al. 2017](../reference/references.md#giannozzi2017)).

## The electronic structure against Quantum ESPRESSO

Quantum ESPRESSO 7.6 runs in the tests each time, on the same cells,
pseudopotentials, cutoffs, FFT grids and smearing, with `pbe_pw`.

- **Bands.** `pw.x` with `calculation = "bands"` after its own self-consistent
  field, on the same path and a wave vector without symmetry, every band converged
  (`diago_full_acc`): the eigenvalues of the occupied and empty bands agree to
  2e-9 hartree for silicon and aluminum (PseudoDojo) and for silicon with PAW
  (pslibrary), to 4e-9 hartree for nickel (GBRV, ultrasoft), and to 5e-8 hartree for
  iron with spin, norm-conserving and PAW, whose spin-polarized PBE in Quantum
  ESPRESSO takes a rounded constant (see the
  [DFT](#the-calculator-against-quantum-espresso)).
  Through `electronic_structure`, with the grids the calculator chooses, silicon
  agrees to 3e-7 eV and PAW iron to 1e-6 eV.
- **Bands of HSE06.** At wave vectors off the mesh of the field, against the matrix of the
  Hamiltonian in NumPy, its exact exchange summed over the occupied bands without a grid or a
  compression, for a small cell of silicon without symmetry: the lowest bands agree within
  1e-6 eV without spin, with spin, of spinors and with spin-orbit coupling. The bands of a cell
  twice as long at Γ are those of the short one on a mesh of two, folded: within 5e-7 eV at
  14 hartree, norm-conserving, ultrasoft and PAW. On the mesh they are the eigenvalues of the
  field to 2e-6 eV.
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
  aluminum (111) alike on both sides has the same work function, 4.19 eV, with the
  correction and without it.
- **Electrons at a temperature.** Against MDAPY's self-consistent field with Fermi–Dirac
  occupations of width $kT$, whose free energy is Mermin's: for aluminum, the free energy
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
  With ultrasoft pseudopotentials and PAW datasets, off Γ: ε∞ to 1e-6 and the charges to
  2e-6 for 3C-SiC, also with ultrasoft silicon beside norm-conserving carbon, and 2e-5
  and 9e-6 for distorted silicon. Triplet CH2 of PAW datasets agrees to 4e-8 and 6e-6
  with the density at 16 times the cutoff of the bands; at 8 times, where the density of
  the vacuum rings about zero, the two part by 8e-4 and 2e-3. With PBE they agree to
  8e-6 and 1e-4 at 16 and 24 times the cutoff. These are at ±(¼, ¼, ¼); at ±(½, ½, ¼) and
  16 times the cutoff they part by 8e-5 and 2e-4, with either functional at most. The
  density of LDA is negative on 0.7 % of the grid there and next to nowhere at the first
  pair, which is likely the reason, but not proven.
  Of three hydrogen atoms with parallel spins, where the other spin holds no electron, the
  charges less their mean, 1e-3 at most, are the slope of the dipole of the density to
  3e-5, with norm-conserving pseudopotentials and PAW datasets, and turning all the spins
  over changes them by 1e-10.
  The Born charges are also the change of the polarization as an atom moves, which the
  Berry phase of the bands gives without any response
  ([King-Smith and Vanderbilt 1993](../reference/references.md#kingsmith1993)): for carbon in
  3C-SiC with PAW datasets the two agree to better than 1e-4 from 44 to 72 hartree, and
  part by 1.7e-3 at 28, with norm-conserving pseudopotentials by 1.5e-4 there: the
  response is the derivative inside the set of plane waves of each wave vector, while the
  Berry phase runs through the sets of all. In a model in one dimension the response
  agrees with the change inside each set to 5e-7 at every cutoff, where the two part by
  up to 0.1.
- **Optical spectra.** The static limit of the sum over the states of silicon is that of
  the response above without local fields, 24.24 on 4 × 4 × 4: below it by 6.6e-3, 1.9e-3,
  4.6e-4 and 2.3e-4 with 20, 40, 80 and 110 bands, and by 5e-4 with 110 bands of
  ultrasoft pseudopotentials and of PAW datasets. The velocity of a band is the slope of
  its energy to 5e-4 of the largest, in silicon with the three kinds of pseudopotentials
  and in nickel with spin and with DFT+U. `epsilon.x` of Quantum ESPRESSO 7.6 at three
  wave vectors of silicon, with its broadening put on MDAPY's velocities, gives a
  spectrum of the same shape, to 2e-6 of its largest value with norm-conserving
  pseudopotentials and 4e-5 with the other two. Its height needs `nspin = 2` in `pw.x`: on
  8 × 8 × 8 wave vectors of silicon with 20 bands its static limit is then 14.6303, MDAPY's
  to 2e-5. Without spin the same run gives 55.52, an ε − 1 4.0000 times as large, with the
  symmetry of the crystal or with all 512 wave vectors listed: `epsilon.x` then counts the
  two electrons of a band in the occupations and twice more, in the weights of the wave
  vectors and in its prefactor, all of them 1 with spin.
  The sum rule: the integral of ω Im ε, with the free carriers, finds 2.96 of the 3 valence
  electrons of aluminum (ultrasoft) up to 150 eV and 7.42 of the 8 of silicon
  (norm-conserving), still rising there; the nonlocal part of the pseudopotentials also
  changes the full sum.
- **Phonons by perturbation theory.** `ph.x` after `pw.x` without symmetry, both
  converged far (`tr2_ph = 1e-17`), on the same wave vectors of the electrons through Γ.
  The dynamical matrices, in hartree/bohr²: silicon with its atoms off their sites (the
  core charge of PseudoDojo) at Γ and at wave vectors on the mesh and off it, to 2e-7 of
  0.15 with LDA and to 8e-7 with PBE (1.4e-6 at one wave vector), the PBE ones parting
  on the blocks of each atom with itself, alike at every wave vector; two atoms of
  aluminum off their sites with each smearing (Gaussian, Methfessel-Paxton,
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
  frequencies to 1.7e-3 and 7e-4 THz; those of aluminum to 7e-5 eV/Å² of 5.4 and
  1e-4 THz. One atom of bcc iron on its site at Γ, without spin, whose matrix is what the
  grid of exchange and correlation leaves of a translation: against the second
  differences of the energy at displacements of 0.0025 and 0.005 bohr, extrapolated, to
  2.3e-7 hartree/bohr² of 1.3e-3 with PBEsol. The gradient of the density vanishes at
  points of high symmetry of the grid, where the functionals drop the gradient
  correction and the change of the potential takes its limit; without that limit the
  matrix was 5e-3 off with PBEsol (with PBE and no spin the corrections of exchange and
  correlation cancel there).
- **The field of a response.** The error of the density of the self-consistent field enters
  a response to first order. Two atoms off their sites in strained cells at Γ, with
  ultrasoft pseudopotentials and spin, the mean of the rows over the atoms taken away:
  against a field of 1e-13 eV one column of the matrix is off by 0.05 eV/Å² for iron and
  0.24 for cobalt, of 7, with the field at 1e-6 eV, by 6e-4 and 0.04 at 1e-8, by 1e-3 and
  8e-4 at 1e-10, and by 3e-5 at most at 1e-12, to which MDAPY converges it; silicon by
  4e-5 of 14 at 1e-6. Derivatives of the forces by differences part there from
  perturbation theory by 5e-4 for iron, their step, and 3e-5 for cobalt. `phonons` takes
  the block of an atom with itself from the others, by the sum rule, and with it most of
  the error: its force constants change by up to 4e-4 eV/Å² and its frequencies by up to
  3e-4 THz from a field at 1e-6 eV to one at 1e-12. The dielectric constant of 3C-SiC changes
  by 3e-4 and its Born charges by 7e-5.
- **Phonons by perturbation theory with symmetry.** The dynamical matrix of a wave
  vector from the wave vectors of the electrons and the atoms that its operations do
  not relate, against that of the whole mesh with every atom displaced, made symmetric
  afterwards, both converged to 1e-11 hartree in the potential, in hartree/bohr². They
  are the same calculation, and agree within 1e-9: at Γ, on lines of symmetry, at general
  wave vectors and on the zone boundary, of silicon, of aluminum with a smearing, of
  3C-SiC, of two layers of aluminum whose Fermi level moves with a displacement, and
  of wurtzite SiC stretched until four operations are left, two of them with half a
  cell along c. On the zone boundary an operation takes **q** to **q** + **G**; the
  changes of the density and of the potentials hold the plane waves of
  |**q** + **G**| within the cutoff, which are those of the image too, so that the matrix
  of the whole mesh is symmetric within 1e-9 before it is made so, at any cutoff.
  Against `ph.x` with its symmetry
  on, which solves its irreducible representations on its irreducible wave vectors
  (`tr2_ph = 1e-17`), with PBE: silicon at Γ to 5e-7 of 0.15, at L and on the line Δ to
  1e-6, aluminum at X to 2e-7 of 0.11, and SiC on Δ, at 30 hartree, to 2e-6.
<a id="a-wave-vector"></a>

- **A wave vector and the cell that repeats it.** The changes at **q** hold the plane
  waves of |**q** + **G**| within the cutoff of the density, those of the supercell that
  **q** fits, and the matrix at **q** is that of the supercell at any cutoff. The matrix of
  q = (½, 0, 0) with PBE against the [Hessian label](hessian-labels.md) of the two cells
  that hold it, which needs no wave vector, in eV/Å², and in brackets with the changes
  cut at |**G**|: SiC at 14 hartree to 5e-5 of 27 (0.023), silicon at 12.5 hartree with
  the ultrasoft file of pslibrary to 1e-6 of 13 and with its PAW dataset to 7e-6 (0.08
  both), aluminum with them to 6e-6 and 1.5e-5 of 5.7 (6e-4 both), iron
  norm-conserving at 20 hartree to 3e-4 of 60 (0.9) and with PAW, the density to 8 times
  the cutoff of the bands, to 1e-3 of 19 (0.05). The two need grids that fit one
  another: with the density of PAW iron to 4 times that cutoff the grids of the cell and
  of its repeat differ, and with them exchange and correlation by 4 eV/Å².
  `ph.x` cuts the changes at |**G**|, and off Γ the two programs part at low cutoffs: by
  4e-4 of 0.32 hartree/bohr² for SiC at 14 hartree, 2e-3 of 0.31 for iron and 0.04 of 0.67
  for nickel at 18. The forces of `pw.x` 7.6 decide: the atoms displaced one way in the
  first of the two cells that hold q = (½, 0, 0) and the other way in the second, along
  each axis by 0.02, 0.04 and 0.08 bohr and extrapolated, on the same files, FFT grids and
  k-points. The largest differences in hartree/bohr², the bands to 12.5 hartree for
  silicon (two atoms off their sites) and 20 for iron (PAW, LDA, one atom, 2.25 μB), the
  density to a multiple of that:

    | Matrix against the forces of `pw.x` | | 4 | 8 | 12 | 16 | 24 |
    |---|---|---|---|---|---|---|
    | silicon, ultrasoft, PBE | MDAPY | 1.1e-6 | 8e-7 | 6e-7 | 6e-7 | 6e-7 |
    | | `ph.x` | 6.7e-4 | 2.2e-5 | 2.6e-5 | 5.8e-6 | 3.0e-6 |
    | silicon, ultrasoft, LDA | MDAPY | 8e-7 | 6e-7 | 6e-7 | 6e-7 | 6e-7 |
    | | `ph.x` | 8.9e-6 | 9.5e-6 | 1.6e-6 | 2.7e-6 | 2.0e-6 |
    | silicon, PAW, PBE | MDAPY | 1.3e-6 | 1.0e-6 | | | |
    | | `ph.x` | 6.7e-4 | 2.3e-5 | | | |
    | iron, PAW, LDA, spin | MDAPY | 2.9e-6 | 3.4e-6 | 3.4e-6 | 3.4e-6 | |
    | | `ph.x` | 2.0e-3 | 4.1e-4 | 3.9e-5 | 1.6e-5 | |

  The forces of MDAPY for the same cells are those of `pw.x` to 1e-6 for silicon and 4e-6
  for iron. With its changes cut at |**G**| too, MDAPY gave the numbers of `ph.x` at every
  one of these cutoffs, to 2e-6 for silicon and 6e-6 for iron: the cut is the whole
  difference, an error of `ph.x` that goes with the cutoff of the density. The comparisons
  with `ph.x` off Γ below and above are at cutoffs where it is small.
- **Phonons by perturbation theory with collinear spins.** Two spins that hold the same
  electrons give the matrix without spin, for silicon and for aluminum with a
  smearing, with LDA and PBE, at Γ and off it, within 2e-8 hartree/bohr² (1e-12 for
  aluminum at Γ). Against `ph.x` (`nspin = 2`, without symmetry, `tr2_ph = 1e-17`),
  whose moments and Fermi levels are MDAPY's to 1e-6 μB and 3e-8 hartree: an
  antiferromagnetic insulator, hydrogen on the sites of rock salt with a = 5 Å and one
  atom off its site, to 3e-7 of 0.016 with LDA and to 1.5e-6 of 0.012 with PBE, at Γ
  and at a general wave vector, and the same with full and empty bands as with a
  smearing far narrower than its gap, to 1e-12; two atoms of bcc iron off their sites
  with PBE and a moment of 4.0 μB, at Γ, where the Fermi level of both spins shifts, to
  3e-6 of 0.55, the sum rule of a translation missed alike by both programs; one atom
  of iron and of fcc nickel at a general wave vector with LDA, at 45 hartree, to 2e-6 of
  0.070 and 1.2e-6 of 0.056. With PBE and one atom on its site of symmetry the two programs part,
  by 3e-5 of 0.31 for iron and by 2e-3 of 0.6 for nickel at that wave vector, and by
  2e-2 of 1.0 for iron at H. There the gradient of the density vanishes at grid points
  of high symmetry, where the functionals drop their gradient corrections; the change
  of the potential still needs them, through the gradient of the change of the density,
  and MDAPY takes their limit of no gradient. (Without polarization the two corrections
  of PBE, of exchange and of correlation, cancel in that limit; with a polarization, or
  with PBEsol, they do not.) What decides is the energy: at Γ the matrix of a crystal
  of one atom is the second derivative of the energy as the atom moves against the
  grid, which needs no perturbation theory. From MDAPY's energies at two displacements,
  extrapolated, and from its perturbation theory, at 18 hartree, in hartree/bohr²:
  iron with PBE and spin 0.0065079 and 0.0065080; nickel −0.0103443 and −0.0103443
  (where `ph.x` gives −0.0116, −0.0113 and −0.0116 with 2.4e-4 between two axes, and
  0.0264, 0.0260 and 0.0260 for iron); iron with PBEsol 0.0015321 and 0.0015323 with
  spin, 0.0013013 and 0.0013010 without; iron and nickel with PBE without spin to 5e-8
  and 2e-7; nickel with LDA and spin to 2e-8. Two atoms of iron off their sites with
  PBE and spin, the diagonal of the matrix at Γ against the same second differences:
  1.5e-6 of 0.55 for the atom on a point of the grid, 4e-7 for the other.
  Through `phonons`, at the cutoff the pseudopotentials need (45 hartree), bcc iron and
  fcc nickel with PBE on 2 × 2 × 2 cells against atoms displaced in that supercell with
  the same moments: the frequencies to 1e-3 THz of 9.5 at displacements of 0.01 Å, and
  to 1e-4 THz once the displaced atoms are extrapolated to no displacement; nickel on
  3 × 3 × 3 cells at 35 hartree to 3e-3 THz of 6.1, and to 1e-3 extrapolated. Below
  that cutoff, at 25 hartree, iron parts from the displaced atoms by 0.003 THz of 4.6 at
  H and by 0.018 of 4.3 at N (with the changes cut at |**G**| by 0.49 and 0.03). With the operations that keep the moments, two atoms of iron with unlike
  first moments keep 48 of the 96 operations, and the matrix is that of the whole mesh
  to 2e-11.
- **Phonons by perturbation theory with ultrasoft pseudopotentials.** The files of
  pslibrary 1.0.0 (`rrkjus`), the dynamical matrix in hartree/bohr². At Γ against
  MDAPY's own forces and energies of displaced atoms, extrapolated to no displacement:
  silicon off its sites with LDA to 1e-8 (forces) and 3e-9 (energies), with PBE to
  2e-7 and 1e-7, aluminum with a Marzari-Vanderbilt smearing to 2e-7 and 1e-7, bcc
  iron with PBE and spin to 5e-8 on its diagonal. Against `ph.x` without symmetry
  (`tr2_ph = 1e-17`), the density on the grid of the bands (`ecutrho` 4 times
  `ecutwfc`): silicon with PBE and aluminum at Γ to 3e-7 of 0.09. With the density to 8
  times the cutoff of the bands, which then live on their smooth grid: silicon at Γ to
  1.1e-6, and at a general wave vector with LDA at 30 hartree to 1.1e-6 of 0.15, with
  PBE, the density to 300 hartree, to 5e-6; aluminum at general wave vectors to 1e-6 of
  0.04. On a mesh that does not hold k + q for each of its k the matrix
  depends on how the occupations of the two ends are combined; MDAPY takes the
  combination of `ph.x`, and on a mesh that holds them the choices give the same.
  Through `phonons`, silicon with PBE on 2 × 2 × 2 cells against the atoms displaced in
  the supercell: the frequencies to 0.03 THz of 15 and the force constants to 0.016 eV/Å²
  of 13.9 at 12.5 hartree, to 0.004 THz and 0.002 eV/Å² at 25, and with the symmetry of
  the crystal as without it to 3e-7 eV/Å².
- **Phonons by perturbation theory with PAW datasets.** The datasets of pslibrary 1.0.0
  (`kjpaw`), the dynamical matrix in hartree/bohr². At Γ against MDAPY's own forces and
  energies of displaced atoms, extrapolated to no displacement: silicon off its sites
  with LDA to 1e-8 (energies), with PBE to 2e-7 (forces) and 7e-7 (energies), aluminum
  with a Marzari-Vanderbilt smearing to 2e-7 and 6e-7; one atom of bcc iron on its site
  with PBE and no spin to 1e-7 and 7e-7 of 0.028, with LDA and spin to 5e-7 and 2e-7
  of 0.0052. Against `ph.x` without symmetry (`tr2_ph = 1e-17`): silicon at Γ with LDA
  to 1e-7 of 0.18, and at a general wave vector with PBE, the density to 300 hartree, to
  4e-6 of 0.16; aluminum with a smearing to 1.2e-6 of 0.046; one atom of iron with spin and
  LDA at q = (⅓, 0, −⅓), the density to 320 hartree, to 5e-6 of 0.080. The one-center strengths change with the
  occupations of the pairs of projectors by a matrix that is the second derivative of
  the one-center energy, so symmetric; from the differences of the strengths it is
  symmetric to 2e-9 for silicon with LDA, 5e-7 with PBE, 3e-6 for iron with PBE and
  3e-5 for iron with PBE and spin, the same at steps of 1e-3 and 1e-4, and MDAPY takes
  its symmetric part. What is left is the gradient correction of the one-center terms,
  whose potential, the divergence of a flux taken in harmonics on directions about the
  z axis, is not the derivative of their energy to the last digit. With spin it shows:
  the pseudo-density of the minority spin of this dataset of iron is negative near the
  nucleus, the gradient correction of that spin ends on a surface inside the sphere,
  and the forces along x and y are then not the slope of the energy. For one atom of
  iron with PBE and spin at Γ the second difference of the energy is 0.0039168 along x,
  y and z; the slope of the force is 0.0038879 along x and y and 0.0039173 along z; and
  the matrix by perturbation theory is 0.0038873, 0.0038873 and 0.0039168 on its
  diagonal: that of the forces, within 6e-7 along each axis, as displaced atoms give
  it. (Without spin the three axes agree to 3e-7, and with the ultrasoft pseudopotential
  and spin the matrix is the second difference of the energy to 5e-8.) Two atoms of
  iron off their sites with PBE and spin: the column of an atom at Γ against the slope
  of the forces to 1e-6 of 0.11. What the density of the field lacks enters the matrix
  to first order, and with the augmentation charges of such a dataset strongly: for
  these two atoms without a moment at 20 hartree a density within 4e-8 electrons/bohr³
  of the converged one leaves 1.2e-5 on the diagonal of the matrix, and one within
  5e-10 leaves 2e-7, against the forces and the energies alike.
  Through `phonons`, silicon with PBE on 2 × 2 × 2 cells against the atoms displaced in
  the supercell at 25 hartree: the frequencies to 0.01 THz and the force constants to
  0.005 eV/Å².
<a id="hessian-labels"></a>

- **Hessian labels.** The second derivatives and the change of the moments of
  [`DFT(hessian=True)`](hessian-labels.md) against the forces and moments of the frame moved
  both ways by two small steps, extrapolated, each frame with a field of its own. The tests
  take two atoms of silicon, norm-conserving, and two of iron with spin, PAW, both strained
  and off their sites, for a move that keeps the mean position, the label read from a file.
  For moves of 1 Å root mean square the forces agree to 5e-5 of 30 eV/Å² for silicon and, for
  iron, to 0.005 of 9 to 12 with PAW, 0.0015 of 9 to 11 norm-conserving and 3e-4 of 12 to 15
  with the ultrasoft file of GBRV. The symmetry of the field takes the net force of the two
  like atoms away; without it PAW agrees to 0.0012. The change of the moments with
  norm-conserving, ultrasoft and PAW files agrees with differences to 5e-5 Bohr magnetons/Å.
- **Unfolded bands.** Quantum ESPRESSO does not unfold bands; the tests use the
  perfect crystal, whose answer is known. The cubic cell of silicon unfolded onto its
  primitive cell: each degenerate set weighs a whole number of states to 1e-6, those
  states are the bands of the primitive cell to 0.05 eV (the two fields on meshes of
  their own), and at the four wave vectors of the primitive cell that fold onto Γ of
  the cubic cell the weights of each state add up to 1 to 1e-6.

**The error of the mesh** is compared instead with the energies of two fields: aluminum of
one atom at 544 eV with a Gaussian of 0.2 eV, −9.524 against −9.506 meV/atom from 8 × 8 × 8
to 16 × 16 × 16. The wave vectors that the symmetry leaves are compared with the whole
meshes, filled in NumPy, with ultrasoft pseudopotentials, DFT+U, r2SCAN, noncollinear
moments and spin-orbit coupling, within 1e-6 eV. With hot electrons, aluminum against two
fields at the same temperature, meV/atom:

| functional | k<sub>B</sub>T (eV) | meshes | `mesh_error` | two fields |
|---|---|---|---|---|
| `"pbe_pw"` | 0.5 | 4 to 8 | −167.540 | −167.531 |
| `"lda_gdsmfb"` | 0.5 | 4 to 8 | −167.858 | −167.841 |
| `"kdt16"` | 0.5 | 4 to 8 | −167.526 | −167.517 |
| `"pbe_pw"` | 15 | 1 to 2 | −101.986 | −102.001 |
| `"lda_gdsmfb"` | 15 | 1 to 2 | −100.497 | −100.502 |
| `"kdt16"` | 15 | 1 to 2 | −103.213 | −103.162 |

At 15 eV the free gas above the bands is −1.4 meV/atom of the correction.

!!! quote "Please cite"
    The DFT as on [its page](dft.md); the paths
    ([Setyawan and Curtarolo (2010)](../reference/references.md#setyawan2010),
    [Hinuma et al. (2017)](../reference/references.md#hinuma2017) for
    `"auto"` and fcc), the tetrahedron method
    ([Lehmann and Taut (1972)](../reference/references.md#lehmann1972),
    [Blöchl et al. (1994)](../reference/references.md#blochl1994)), for
    unfolded bands [Popescu and Zunger (2012)](../reference/references.md#popescu2012), and
    for the dielectric response
    [Baroni et al. (2001)](../reference/references.md#baroni2001) and
    [Gonze and Lee (1997)](../reference/references.md#gonze1997).

## All-electron equations of state

Bosoni et al. computed the equations of state of every element from hydrogen to curium
in four cubic structures, FCC, BCC, SC and diamond, and of six oxides of each, with two
all-electron codes, WIEN2k and FLEUR, whose results agree with each other closely;
their average is the reference ([data](https://doi.org/10.24435/materialscloud:s4-3h),
CC BY 4.0). They also ran nine pseudopotential codes on the same structures by the same
protocol, among them Quantum ESPRESSO with the pseudopotentials used here.

### The protocol

MDAPY follows it as the paper sets it out, on the input of the Quantum ESPRESSO the
paper ran:

- PBE (`"pbe_pw"`) without spin, the valence scalar relativistic;
- the pseudopotentials of [PseudoDojo](http://www.pseudo-dojo.org) 0.4, PBE, scalar
  relativistic, standard, in UPF ([van Setten et al. 2018](../reference/references.md#vansetten2018)),
  at the cutoff of their "normal" hint, 18 to 55 hartree, and `ecutrho` four times
  that, as the paper's Quantum ESPRESSO took them;
- the FFT grids Quantum ESPRESSO makes for these cutoffs: of the factors 2, 3 and 5
  and, with symmetry, multiples of the denominators of the fractional translations
  (4 in diamond);
- Fermi–Dirac smearing of 0.0045 Ry, and the free energy E − TS;
- seven volumes from 94 % to 106 % of the central volume of the set, in steps of 2 %;
- a Γ-centered mesh of k-points no more than 0.06 1/Å apart (2π included) along each
  reciprocal vector at the smallest volume, the same mesh at every volume: from
  17 × 17 × 17 to 61 × 61 × 61, 400 to 4000 irreducible k-points with the
  [symmetry](functionals.md#definition) of the crystal;
- the Birch–Murnaghan equation of state fitted as the Delta project fits it, the
  energy a cubic polynomial in V^(−2/3), for the volume V0, the bulk modulus B0 and its
  derivative B1.

Two numbers compare two equations of state. ν is 100 times the length of the relative
differences of V0, B0 and B1, the last two weighted by 1/20 and 1/400. ε is the root
of the mean squared difference of the two energies over the volumes, aligned at their
minima, over the root of the product of their variances. Below 0.1 for ν or 0.06 for
ε the paper calls the agreement excellent; below 0.33 or 0.2, good.

### Results

The 288 structures of the elements:

| Structure | ν against Quantum ESPRESSO, median | largest | ν against all-electron, median | of Quantum ESPRESSO |
|---|---:|---:|---:|---:|
| FCC | 0.00005 | 0.004 | 0.134 | 0.134 |
| BCC | 0.00004 | 0.012 | 0.138 | 0.138 |
| SC | 0.00005 | 0.004 | 0.133 | 0.133 |
| Diamond | 0.00005 | 0.005 | 0.147 | 0.147 |

![ν and ε of MDAPY against Quantum ESPRESSO, and ν of MDAPY against the all-electron codes beside that of Quantum ESPRESSO](images/dft-verification.png)

*a: MDAPY against Quantum ESPRESSO on the same pseudopotentials, each of the 288
structures (the 72 elements of PseudoDojo's table in four structures); the dashed
lines are the paper's bounds of excellent agreement. b: MDAPY against the all-electron codes, beside Quantum ESPRESSO
against them, on the same pseudopotentials; the line is their equality.*

- **The code.** Against Quantum ESPRESSO, all 288 structures agree to ν < 0.013, an
  eighth of the paper's bound of excellent agreement, 271 of them to 0.001, and all to
  ε < 0.004.
- **The pseudopotentials.** Against the all-electron codes MDAPY and Quantum ESPRESSO
  agree with each other structure by structure (b), to the second decimal of ν: 105 of
  the 288 structures within ν < 0.1 for both, 220 within 0.33. The largest
  differences, neon in BCC (3.4), barium in diamond (3.0), copper (2.0 to 2.3) and zinc
  (1.8 to 2.2), are those of the pseudopotentials of PseudoDojo 0.4 for these
  elements, the same in both codes.

The 294 oxides X2O, XO, X2O3, XO2, X2O5 and XO3 of 49 metals, from lithium to polonium,
at the higher of the "normal" hints of the metal and of oxygen:

| Oxide | ν against Quantum ESPRESSO, median | largest | ν against all-electron, median | of Quantum ESPRESSO |
|---|---:|---:|---:|---:|
| X2O | 0.00002 | 0.003 | 0.150 | 0.150 |
| XO | 0.00001 | 0.002 | 0.220 | 0.220 |
| X2O3 | 0.00001 | 0.005 | 0.257 | 0.257 |
| XO2 | 0.00001 | 0.002 | 0.254 | 0.254 |
| X2O5 | 0.00001 | 0.010 | 0.225 | 0.225 |
| XO3 | 0.00002 | 0.003 | 0.278 | 0.278 |

![ν and ε of MDAPY against Quantum ESPRESSO, and ν of MDAPY against the all-electron codes beside that of Quantum ESPRESSO, for the oxides](images/dft-verification-oxides.png)

*The oxides as the elements above: a, against Quantum ESPRESSO on the same
pseudopotentials; b, against the all-electron codes beside Quantum ESPRESSO.*

- **The code.** All 294 oxides agree with Quantum ESPRESSO to ν < 0.01, 281 of them to
  0.001, and to ε < 0.003.
- **The pseudopotentials.** Against the all-electron codes the two codes agree again
  oxide by oxide (b). The largest differences, BaO3 (9.9), RbO3 (2.2), Ba2O (2.1),
  Cu2O (1.9) and PoO3 (1.8), are the pseudopotentials'.

What brings two codes this close is the same input in full: the cutoff the reference
took (at the "high" hints, a few hartree higher, the softest structures move by
tenths of a meV: ν 0.24 for sodium in diamond, 0.28 for BaO3) and the same FFT grid
at every volume, since the exchange and correlation of GGA is integrated on the grid
(grids of 50 and 54 points where Quantum ESPRESSO kept 60 made ν 0.8 for neon in
diamond).

ε is computed as the paper defines it; the scripts of the paper take the mean energy
of the first curve where the definition has that of the second, which changes ε by
about 1e-4 of itself.

### Reproducing it

The script `benchmarks/dft_verification.py` downloads the structures and the
reference data of the paper and the pseudopotentials of PseudoDojo with their hints,
runs the volumes of each structure and compares them:

```bash
python benchmarks/dft_verification.py prepare verification
python benchmarks/dft_verification.py run verification Fe BCC Fe FCC Fe SC Fe Diamond --hint normal
python benchmarks/dft_verification.py run verification Fe XO Fe X2O3 --hint normal  # oxides
python benchmarks/dft_verification.py report verification table.md --hint normal
python benchmarks/dft_verification.py figure verification verification.png unaries --hint normal
python benchmarks/dft_verification.py figure verification oxides.png oxides --hint normal
```

The 288 structures of the elements took 36 GPU-hours, mostly on V100 GPUs, 1 to 22
minutes each; the 294 oxides 73 GPU-hours.

### With SSSP

The same protocol with the pseudopotentials of SSSP 1.3 precision
([Prandini et al. 2018](../reference/references.md#prandini2018)), norm-conserving,
ultrasoft and PAW of several libraries, at the cutoffs SSSP recommends (the highest of
the elements of a structure), against the paper's Quantum ESPRESSO on the same files:
the 256 structures of 64 elements apart from the lanthanides:

| Structure | ν against Quantum ESPRESSO, median | largest | ν against all-electron, median | of Quantum ESPRESSO |
|---|---:|---:|---:|---:|
| FCC | 0.00002 | 0.054 | 0.079 | 0.079 |
| BCC | 0.00002 | 0.106 | 0.067 | 0.067 |
| SC | 0.00002 | 0.078 | 0.071 | 0.071 |
| Diamond | 0.00002 | 0.079 | 0.082 | 0.086 |

248 of them agree to ν < 0.01. Where MDAPY and the paper differ by more, Quantum
ESPRESSO 7.6 run here on the same input decides: the same files, cutoffs, meshes and
smearing, the seven volumes of each structure. That is iridium and lanthanum in all four
structures:

| Structure | ν against the paper | ν of pw.x 7.6 against the paper | ν of pw.x 7.6 against MDAPY |
|---|---:|---:|---:|
| Ir FCC | 0.030 | 0.030 | 0.0000 |
| Ir BCC | 0.106 | 0.106 | 0.0000 |
| Ir SC | 0.047 | 0.047 | 0.0000 |
| Ir Diamond | 0.072 | 0.072 | 0.0000 |
| La FCC | 0.054 | 0.054 | 0.0000 |
| La BCC | 0.037 | 0.037 | 0.0000 |
| La SC | 0.078 | 0.078 | 0.0000 |
| La Diamond | 0.079 | 0.079 | 0.0000 |

pw.x gives MDAPY's equation of state in each, its energies within 0.0002 meV per atom at
every volume, and lies as far from the paper as MDAPY does: the paper's runs of these two
elements differ in a setting not identified here.

The 56 structures of the lanthanides from cerium to lutetium, for which SSSP takes the
atompaw PAW datasets of the Wentzcovitch group with the 4f shell in the valence, lie
0.006 to 1.12 in ν from the paper's Quantum ESPRESSO, 0.20 in the median, and both codes
lie far from the all-electron results (ν 3.8 in the median for each). pw.x 7.6 on
MDAPY's input decides here too: its equations of state lie within ν 0.0015 of MDAPY's
in all 56 (0.0001 in the median), its energies within 0.0006 meV per atom at every
volume, and as far from the paper's as MDAPY's. The paper's runs of the lanthanides
differ in a setting not identified here, and they are left out of the table above.

```bash
python benchmarks/dft_verification.py run verification Fe BCC --library sssp
python benchmarks/dft_verification.py report verification table.md --library sssp
# the second check: pw.x on MDAPY's input, verification/pwx/Ir-BCC/v0.in to v6.in
python benchmarks/dft_verification_pwx.py inputs verification Ir-BCC
pw.x -nk 8 -in v0.in > v0.out  # in verification/pwx/Ir-BCC, for each of the seven
python benchmarks/dft_verification_pwx.py report verification Ir-BCC
```

## Magnetic elements

The protocol above is without spin. The Delta project
([Lejaeghere et al. 2016](../reference/references.md#lejaeghere2016)) took six
elements with their magnetic order: oxygen, chromium and manganese antiferromagnetic
(the two molecules of oxygen, the corner and the center of bcc chromium, and the (001)
planes of manganese in its simpler fcc cell opposed), iron, cobalt and nickel
ferromagnetic, with WIEN2k as the all-electron reference. MDAPY takes them with spin,
the first moments of these orders, and the protocol above otherwise; against pw.x on
the same input (the moments, the mesh, the grids, `conv_thr` 1e-11 Ry) and against
WIEN2k, with PseudoDojo at its "normal" hints and with SSSP 1.3 precision
([Prandini et al. 2018](../reference/references.md#prandini2018)):

| Element | Order | ν against pw.x, PseudoDojo | Δ against WIEN2k, PseudoDojo (meV/atom) | Δ against WIEN2k, SSSP (meV/atom) | \|m\| at V0, PseudoDojo / SSSP (μB/atom) |
|---|---|---:|---:|---:|---:|
| O | AFM | 0.0000 | 2.0 | 1.2 | 0.96 / 0.96 |
| Cr | AFM | 0.0001 | 11.1 | 1.6 | 1.63 / 1.20 |
| Mn | AFM | 0.0000 | 8.5 | 1.6 | 2.22 / 1.96 |
| Fe | FM | 0.0045 | 5.1 | 1.7 | 2.41 / 2.28 |
| Co | FM | 0.0006 | 0.9 | 0.4 | 1.81 / 1.83 |
| Ni | FM | 0.0000 | 0.8 | 0.3 | 0.75 / 0.75 |

- **The code.** On the same input MDAPY and pw.x give the same equations of state with
  spin, ν below 0.005.
- **The pseudopotentials.** Δ is the root of the mean squared difference of two
  equations of state over ±6 % of the volume, the number of the Delta project. With
  the standard PseudoDojo, chromium, manganese and iron are 5 to 11 meV per atom from
  WIEN2k, in pw.x as in MDAPY; with SSSP's files all six are within 2 meV per atom:
  for labels of magnetic systems, these.
- **The magnetic state.** With Kerker's preconditioner, nickel of SSSP's ultrasoft file
  fell to the state without moment at the three largest volumes, from 0.7 Bohr
  magnetons, 59 to 83 meV per atom above the ferromagnet; the preconditioner of the
  local density of states (`preconditioner="ldos"`) keeps the moment at every volume,
  and the row above is of that run.

`benchmarks/dft_magnetic.py` takes the structures and WIEN2k's equations of state from
the archive of the Delta project:

```bash
python benchmarks/dft_magnetic.py prepare verification
python benchmarks/dft_magnetic.py run verification O Cr Mn Fe Co Ni --hint normal
python benchmarks/dft_magnetic.py run verification O Cr Mn Fe Co --library sssp
python benchmarks/dft_magnetic.py run verification Ni --library sssp --preconditioner ldos
python benchmarks/dft_magnetic.py report verification --library sssp
```

??? note "Every structure of the elements"

    | Element | Structure | V0 (Å³) | B0 (GPa) | B1 | ν against QE | ε against QE | ν against all-electron | ν of QE against all-electron |
    |---|---|---:|---:|---:|---:|---:|---:|---:|
    | Ag | FCC | 17.843 | 91.2 | 5.83 | 0.000 | 0.000 | 0.029 | 0.029 |
    | Ag | BCC | 17.989 | 88.6 | 5.70 | 0.000 | 0.000 | 0.042 | 0.042 |
    | Ag | SC | 20.812 | 67.1 | 5.83 | 0.000 | 0.000 | 0.025 | 0.025 |
    | Ag | Diamond | 60.201 | 30.1 | 5.68 | 0.000 | 0.000 | 0.104 | 0.104 |
    | Al | FCC | 16.443 | 78.4 | 4.62 | 0.001 | 0.000 | 0.320 | 0.319 |
    | Al | BCC | 16.869 | 69.2 | 4.46 | 0.001 | 0.000 | 0.339 | 0.338 |
    | Al | SC | 20.110 | 57.1 | 4.41 | 0.001 | 0.000 | 0.227 | 0.226 |
    | Al | Diamond | 55.187 | 37.4 | 4.16 | 0.001 | 0.000 | 0.130 | 0.130 |
    | Ar | FCC | 51.833 | 0.8 | 7.24 | 0.001 | 0.000 | 0.879 | 0.880 |
    | Ar | BCC | 52.830 | 0.8 | 7.29 | 0.002 | 0.000 | 1.036 | 1.037 |
    | Ar | SC | 64.792 | 0.5 | 5.84 | 0.001 | 0.000 | 0.720 | 0.720 |
    | Ar | Diamond | 195.932 | 0.2 | 7.53 | 0.000 | 0.000 | 0.675 | 0.675 |
    | As | FCC | 19.325 | 79.1 | 4.31 | 0.000 | 0.000 | 0.041 | 0.041 |
    | As | BCC | 19.061 | 81.3 | 4.29 | 0.000 | 0.000 | 0.048 | 0.048 |
    | As | SC | 20.380 | 77.9 | 4.27 | 0.000 | 0.000 | 0.059 | 0.059 |
    | As | Diamond | 57.054 | 46.3 | 3.79 | 0.000 | 0.000 | 0.037 | 0.037 |
    | Au | FCC | 17.924 | 140.6 | 5.95 | 0.000 | 0.000 | 0.309 | 0.309 |
    | Au | BCC | 17.988 | 137.9 | 5.98 | 0.000 | 0.000 | 0.304 | 0.304 |
    | Au | SC | 20.707 | 106.6 | 5.61 | 0.000 | 0.000 | 0.306 | 0.306 |
    | Au | Diamond | 58.355 | 53.2 | 5.89 | 0.000 | 0.000 | 0.322 | 0.322 |
    | B | FCC | 5.901 | 270.9 | 3.76 | 0.000 | 0.000 | 0.163 | 0.163 |
    | B | BCC | 6.153 | 228.3 | 4.88 | 0.000 | 0.000 | 0.230 | 0.230 |
    | B | SC | 6.699 | 233.7 | 3.63 | 0.000 | 0.000 | 0.021 | 0.021 |
    | B | Diamond | 16.602 | 176.9 | 3.54 | 0.000 | 0.000 | 0.145 | 0.145 |
    | Ba | FCC | 64.338 | 8.2 | 2.57 | 0.000 | 0.000 | 0.353 | 0.352 |
    | Ba | BCC | 63.521 | 8.8 | 2.95 | 0.000 | 0.000 | 0.344 | 0.344 |
    | Ba | SC | 62.236 | 7.4 | 3.67 | 0.000 | 0.000 | 1.021 | 1.021 |
    | Ba | Diamond | 116.598 | 7.3 | 8.16 | 0.000 | 0.000 | 3.038 | 3.038 |
    | Be | FCC | 7.932 | 119.7 | 3.51 | 0.000 | 0.000 | 0.761 | 0.761 |
    | Be | BCC | 7.875 | 124.5 | 3.31 | 0.000 | 0.000 | 0.753 | 0.753 |
    | Be | SC | 10.318 | 75.7 | 3.40 | 0.000 | 0.000 | 0.493 | 0.493 |
    | Be | Diamond | 29.494 | 43.9 | 3.45 | 0.000 | 0.000 | 0.409 | 0.409 |
    | Bi | FCC | 31.803 | 51.7 | 4.66 | 0.000 | 0.000 | 0.030 | 0.030 |
    | Bi | BCC | 31.628 | 52.2 | 4.64 | 0.000 | 0.000 | 0.026 | 0.026 |
    | Bi | SC | 35.178 | 46.3 | 4.71 | 0.000 | 0.000 | 0.080 | 0.080 |
    | Bi | Diamond | 96.813 | 28.8 | 4.39 | 0.000 | 0.000 | 0.094 | 0.094 |
    | Br | FCC | 26.372 | 27.7 | 5.55 | 0.000 | 0.000 | 0.176 | 0.176 |
    | Br | BCC | 26.740 | 28.0 | 5.54 | 0.000 | 0.000 | 0.165 | 0.165 |
    | Br | SC | 29.783 | 29.2 | 5.52 | 0.000 | 0.000 | 0.153 | 0.153 |
    | Br | Diamond | 86.046 | 15.0 | 5.20 | 0.000 | 0.000 | 0.146 | 0.146 |
    | C | FCC | 7.359 | 150.3 | 3.59 | 0.000 | 0.000 | 0.507 | 0.507 |
    | C | BCC | 6.720 | 180.8 | 4.43 | 0.000 | 0.000 | 0.508 | 0.508 |
    | C | SC | 5.602 | 328.0 | 4.25 | 0.000 | 0.000 | 0.356 | 0.356 |
    | C | Diamond | 11.397 | 432.4 | 3.71 | 0.000 | 0.000 | 0.050 | 0.050 |
    | Ca | FCC | 42.177 | 17.4 | 3.27 | 0.000 | 0.000 | 0.041 | 0.041 |
    | Ca | BCC | 42.124 | 16.6 | 2.75 | 0.000 | 0.000 | 0.062 | 0.062 |
    | Ca | SC | 43.569 | 10.8 | 3.26 | 0.000 | 0.000 | 0.037 | 0.037 |
    | Ca | Diamond | 159.904 | 4.1 | 2.73 | 0.000 | 0.000 | 0.042 | 0.042 |
    | Cd | FCC | 22.988 | 41.2 | 5.85 | 0.000 | 0.000 | 0.644 | 0.644 |
    | Cd | BCC | 23.543 | 35.4 | 6.38 | 0.000 | 0.000 | 0.532 | 0.532 |
    | Cd | SC | 27.055 | 29.5 | 5.94 | 0.000 | 0.000 | 0.496 | 0.496 |
    | Cd | Diamond | 75.615 | 13.7 | 6.45 | 0.000 | 0.000 | 0.964 | 0.964 |
    | Cl | FCC | 21.260 | 30.4 | 5.45 | 0.000 | 0.000 | 0.135 | 0.135 |
    | Cl | BCC | 21.430 | 31.2 | 5.41 | 0.000 | 0.000 | 0.119 | 0.119 |
    | Cl | SC | 23.441 | 33.8 | 5.38 | 0.000 | 0.000 | 0.101 | 0.101 |
    | Cl | Diamond | 67.446 | 17.9 | 5.06 | 0.000 | 0.000 | 0.104 | 0.104 |
    | Co | FCC | 10.317 | 254.3 | 4.75 | 0.000 | 0.000 | 0.083 | 0.083 |
    | Co | BCC | 10.550 | 238.6 | 4.76 | 0.000 | 0.000 | 0.054 | 0.054 |
    | Co | SC | 11.904 | 183.2 | 4.64 | 0.000 | 0.000 | 0.089 | 0.089 |
    | Co | Diamond | 29.790 | 131.4 | 4.66 | 0.000 | 0.000 | 0.074 | 0.074 |
    | Cr | FCC | 11.907 | 239.2 | 4.14 | 0.000 | 0.000 | 0.180 | 0.180 |
    | Cr | BCC | 11.566 | 260.1 | 4.23 | 0.000 | 0.000 | 0.160 | 0.160 |
    | Cr | SC | 12.836 | 189.8 | 4.11 | 0.000 | 0.000 | 0.229 | 0.229 |
    | Cr | Diamond | 33.186 | 102.0 | 3.82 | 0.000 | 0.000 | 0.349 | 0.348 |
    | Cs | FCC | 117.268 | 1.9 | 3.51 | 0.000 | 0.000 | 0.079 | 0.079 |
    | Cs | BCC | 116.752 | 2.0 | 3.48 | 0.000 | 0.000 | 0.077 | 0.077 |
    | Cs | SC | 128.236 | 1.5 | 3.70 | 0.000 | 0.000 | 0.096 | 0.096 |
    | Cs | Diamond | 377.137 | 0.7 | 3.13 | 0.000 | 0.000 | 0.099 | 0.099 |
    | Cu | FCC | 12.190 | 156.7 | 2.78 | 0.000 | 0.000 | 2.043 | 2.043 |
    | Cu | BCC | 11.787 | 184.7 | 5.37 | 0.000 | 0.000 | 2.312 | 2.312 |
    | Cu | SC | 14.183 | 87.6 | 11.86 | 0.000 | 0.000 | 1.947 | 1.947 |
    | Cu | Diamond | 38.873 | 57.4 | 6.87 | 0.000 | 0.000 | 1.369 | 1.369 |
    | F | FCC | 10.120 | 50.8 | 5.66 | 0.000 | 0.000 | 0.276 | 0.276 |
    | F | BCC | 10.059 | 53.3 | 5.61 | 0.000 | 0.000 | 0.250 | 0.250 |
    | F | SC | 10.502 | 61.9 | 5.59 | 0.000 | 0.000 | 0.181 | 0.181 |
    | F | Diamond | 28.963 | 38.6 | 5.34 | 0.000 | 0.000 | 0.148 | 0.148 |
    | Fe | FCC | 10.252 | 286.2 | 4.59 | 0.004 | 0.002 | 0.078 | 0.075 |
    | Fe | BCC | 10.488 | 268.6 | 4.63 | 0.004 | 0.002 | 0.118 | 0.115 |
    | Fe | SC | 11.646 | 208.0 | 4.44 | 0.004 | 0.003 | 0.046 | 0.042 |
    | Fe | Diamond | 28.902 | 155.3 | 4.46 | 0.005 | 0.003 | 0.077 | 0.072 |
    | Ga | FCC | 18.950 | 48.8 | 4.86 | 0.000 | 0.000 | 0.025 | 0.025 |
    | Ga | BCC | 19.213 | 47.8 | 5.06 | 0.000 | 0.000 | 0.043 | 0.043 |
    | Ga | SC | 20.135 | 46.2 | 4.90 | 0.000 | 0.000 | 0.087 | 0.087 |
    | Ga | Diamond | 50.927 | 35.7 | 5.10 | 0.000 | 0.000 | 0.176 | 0.176 |
    | Ge | FCC | 19.567 | 63.1 | 4.32 | 0.000 | 0.000 | 0.080 | 0.080 |
    | Ge | BCC | 19.261 | 64.1 | 4.60 | 0.000 | 0.000 | 0.048 | 0.048 |
    | Ge | SC | 19.945 | 67.6 | 4.67 | 0.000 | 0.000 | 0.021 | 0.021 |
    | Ge | Diamond | 47.881 | 59.0 | 4.86 | 0.000 | 0.000 | 0.113 | 0.113 |
    | H | FCC | 2.961 | 108.5 | 3.24 | 0.000 | 0.000 | 0.142 | 0.142 |
    | H | BCC | 2.963 | 108.0 | 3.27 | 0.000 | 0.000 | 0.130 | 0.130 |
    | H | SC | 3.082 | 102.2 | 3.24 | 0.000 | 0.000 | 0.153 | 0.153 |
    | H | Diamond | 6.821 | 91.3 | 3.17 | 0.000 | 0.000 | 0.154 | 0.154 |
    | He | FCC | 17.677 | 0.9 | 6.51 | 0.002 | 0.000 | 0.560 | 0.562 |
    | He | BCC | 17.948 | 0.8 | 6.42 | 0.004 | 0.001 | 0.481 | 0.478 |
    | He | SC | 21.354 | 0.6 | 6.33 | 0.003 | 0.001 | 0.663 | 0.665 |
    | He | Diamond | 64.010 | 0.3 | 6.63 | 0.000 | 0.000 | 0.332 | 0.332 |
    | Hf | FCC | 22.576 | 103.0 | 3.34 | 0.000 | 0.000 | 0.081 | 0.081 |
    | Hf | BCC | 22.335 | 101.1 | 3.29 | 0.000 | 0.000 | 0.153 | 0.153 |
    | Hf | SC | 24.839 | 73.5 | 3.46 | 0.000 | 0.000 | 0.237 | 0.237 |
    | Hf | Diamond | 70.415 | 30.3 | 1.32 | 0.000 | 0.000 | 0.379 | 0.379 |
    | Hg | FCC | 32.088 | 5.6 | 0.41 | 0.002 | 0.000 | 0.807 | 0.808 |
    | Hg | BCC | 29.036 | 9.8 | 10.94 | 0.000 | 0.000 | 0.726 | 0.725 |
    | Hg | SC | 29.673 | 14.0 | 11.09 | 0.000 | 0.000 | 0.638 | 0.638 |
    | Hg | Diamond | 111.637 | 1.8 | 3.28 | 0.000 | 0.000 | 0.843 | 0.843 |
    | I | FCC | 35.179 | 23.4 | 5.64 | 0.000 | 0.000 | 0.213 | 0.213 |
    | I | BCC | 36.037 | 23.0 | 5.61 | 0.000 | 0.000 | 0.141 | 0.141 |
    | I | SC | 41.583 | 22.4 | 5.66 | 0.000 | 0.000 | 0.050 | 0.050 |
    | I | Diamond | 121.296 | 10.9 | 5.25 | 0.000 | 0.000 | 0.124 | 0.124 |
    | In | FCC | 27.469 | 35.7 | 5.09 | 0.000 | 0.000 | 0.150 | 0.150 |
    | In | BCC | 27.742 | 34.3 | 5.32 | 0.000 | 0.000 | 0.141 | 0.141 |
    | In | SC | 29.522 | 31.0 | 5.38 | 0.000 | 0.000 | 0.099 | 0.099 |
    | In | Diamond | 76.401 | 21.4 | 5.43 | 0.000 | 0.000 | 0.051 | 0.051 |
    | Ir | FCC | 14.473 | 348.7 | 5.11 | 0.000 | 0.000 | 0.220 | 0.220 |
    | Ir | BCC | 15.023 | 308.0 | 5.07 | 0.000 | 0.000 | 0.215 | 0.215 |
    | Ir | SC | 16.959 | 246.9 | 5.02 | 0.000 | 0.000 | 0.209 | 0.209 |
    | Ir | Diamond | 43.099 | 185.1 | 5.02 | 0.000 | 0.000 | 0.220 | 0.220 |
    | K | FCC | 74.013 | 3.5 | 3.77 | 0.000 | 0.000 | 0.012 | 0.012 |
    | K | BCC | 73.793 | 3.6 | 3.78 | 0.000 | 0.000 | 0.019 | 0.019 |
    | K | SC | 79.364 | 2.8 | 3.77 | 0.000 | 0.000 | 0.013 | 0.013 |
    | K | Diamond | 223.803 | 1.2 | 3.24 | 0.000 | 0.000 | 0.002 | 0.002 |
    | Kr | FCC | 65.531 | 0.7 | 7.23 | 0.000 | 0.000 | 0.810 | 0.809 |
    | Kr | BCC | 66.958 | 0.6 | 7.07 | 0.001 | 0.000 | 0.780 | 0.781 |
    | Kr | SC | 82.181 | 0.4 | 7.47 | 0.001 | 0.000 | 0.604 | 0.605 |
    | Kr | Diamond | 248.359 | 0.2 | 7.50 | 0.000 | 0.000 | 0.565 | 0.565 |
    | La | FCC | 36.906 | 24.5 | 2.59 | 0.000 | 0.000 | 0.110 | 0.110 |
    | La | BCC | 37.780 | 26.2 | 2.83 | 0.000 | 0.000 | 0.099 | 0.099 |
    | La | SC | 36.656 | 23.7 | 3.59 | 0.000 | 0.000 | 0.245 | 0.245 |
    | La | Diamond | 74.346 | 43.6 | 6.14 | 0.000 | 0.000 | 0.392 | 0.392 |
    | Li | FCC | 20.248 | 13.8 | 3.30 | 0.000 | 0.000 | 0.119 | 0.119 |
    | Li | BCC | 20.286 | 13.9 | 3.37 | 0.000 | 0.000 | 0.092 | 0.092 |
    | Li | SC | 20.430 | 12.2 | 3.30 | 0.000 | 0.000 | 0.102 | 0.102 |
    | Li | Diamond | 51.429 | 5.4 | 2.97 | 0.000 | 0.000 | 0.082 | 0.082 |
    | Lu | FCC | 28.888 | 41.3 | 4.47 | 0.000 | 0.000 | 0.308 | 0.308 |
    | Lu | BCC | 29.561 | 43.8 | 3.56 | 0.000 | 0.000 | 0.243 | 0.243 |
    | Lu | SC | 32.683 | 31.8 | 5.57 | 0.000 | 0.000 | 0.906 | 0.906 |
    | Lu | Diamond | 101.943 | 12.3 | 1.33 | 0.000 | 0.000 | 0.719 | 0.719 |
    | Mg | FCC | 23.178 | 35.1 | 4.00 | 0.000 | 0.000 | 0.229 | 0.229 |
    | Mg | BCC | 22.966 | 34.9 | 4.05 | 0.000 | 0.000 | 0.214 | 0.214 |
    | Mg | SC | 27.645 | 22.6 | 3.95 | 0.000 | 0.000 | 0.233 | 0.233 |
    | Mg | Diamond | 81.005 | 10.7 | 4.27 | 0.000 | 0.000 | 0.190 | 0.190 |
    | Mn | FCC | 10.749 | 281.4 | 4.40 | 0.000 | 0.000 | 0.022 | 0.022 |
    | Mn | BCC | 10.779 | 279.2 | 4.46 | 0.000 | 0.000 | 0.018 | 0.018 |
    | Mn | SC | 11.903 | 211.9 | 4.30 | 0.000 | 0.000 | 0.036 | 0.037 |
    | Mn | Diamond | 30.354 | 145.2 | 4.17 | 0.000 | 0.000 | 0.038 | 0.038 |
    | Mo | FCC | 16.056 | 237.9 | 4.05 | 0.000 | 0.000 | 0.132 | 0.132 |
    | Mo | BCC | 15.814 | 258.8 | 4.21 | 0.000 | 0.000 | 0.136 | 0.136 |
    | Mo | SC | 17.622 | 189.2 | 4.20 | 0.000 | 0.000 | 0.144 | 0.144 |
    | Mo | Diamond | 46.088 | 106.6 | 4.12 | 0.000 | 0.000 | 0.175 | 0.175 |
    | N | FCC | 7.629 | 178.9 | 4.17 | 0.000 | 0.000 | 0.366 | 0.366 |
    | N | BCC | 7.264 | 186.9 | 4.03 | 0.000 | 0.000 | 0.407 | 0.407 |
    | N | SC | 6.528 | 206.9 | 3.50 | 0.000 | 0.000 | 0.744 | 0.744 |
    | N | Diamond | 18.438 | 157.1 | 3.41 | 0.000 | 0.000 | 0.458 | 0.458 |
    | Na | FCC | 37.160 | 7.7 | 3.69 | 0.000 | 0.000 | 0.165 | 0.165 |
    | Na | BCC | 37.060 | 7.7 | 3.69 | 0.000 | 0.000 | 0.120 | 0.120 |
    | Na | SC | 39.813 | 6.1 | 3.74 | 0.000 | 0.000 | 0.157 | 0.157 |
    | Na | Diamond | 109.416 | 2.8 | 3.60 | 0.000 | 0.000 | 0.284 | 0.284 |
    | Nb | FCC | 18.792 | 163.4 | 3.66 | 0.000 | 0.000 | 0.128 | 0.128 |
    | Nb | BCC | 18.168 | 169.3 | 3.68 | 0.000 | 0.000 | 0.145 | 0.145 |
    | Nb | SC | 20.137 | 129.6 | 3.87 | 0.000 | 0.000 | 0.111 | 0.111 |
    | Nb | Diamond | 51.648 | 66.6 | 4.30 | 0.000 | 0.000 | 0.168 | 0.168 |
    | Ne | FCC | 23.830 | 1.2 | 9.28 | 0.001 | 0.000 | 1.972 | 1.973 |
    | Ne | BCC | 24.444 | 1.4 | -5.33 | 0.000 | 0.000 | 3.381 | 3.381 |
    | Ne | SC | 29.366 | 0.9 | 7.38 | 0.002 | 0.001 | 1.301 | 1.302 |
    | Ne | Diamond | 88.363 | 0.4 | 7.20 | 0.000 | 0.000 | 0.905 | 0.905 |
    | Ni | FCC | 10.847 | 200.8 | 4.88 | 0.000 | 0.000 | 0.119 | 0.119 |
    | Ni | BCC | 10.905 | 196.9 | 4.91 | 0.000 | 0.000 | 0.100 | 0.100 |
    | Ni | SC | 12.575 | 146.0 | 4.85 | 0.000 | 0.000 | 0.131 | 0.131 |
    | Ni | Diamond | 33.054 | 91.0 | 4.82 | 0.000 | 0.000 | 0.137 | 0.137 |
    | O | FCC | 7.992 | 140.7 | 4.76 | 0.000 | 0.000 | 0.081 | 0.081 |
    | O | BCC | 7.781 | 151.6 | 4.68 | 0.000 | 0.000 | 0.064 | 0.064 |
    | O | SC | 7.951 | 172.0 | 4.56 | 0.000 | 0.000 | 0.035 | 0.035 |
    | O | Diamond | 21.359 | 118.7 | 4.42 | 0.000 | 0.000 | 0.016 | 0.016 |
    | Os | FCC | 14.314 | 390.7 | 4.80 | 0.000 | 0.000 | 0.189 | 0.189 |
    | Os | BCC | 14.753 | 352.7 | 4.79 | 0.000 | 0.000 | 0.191 | 0.191 |
    | Os | SC | 16.703 | 271.7 | 4.68 | 0.000 | 0.000 | 0.165 | 0.165 |
    | Os | Diamond | 42.829 | 205.3 | 4.62 | 0.000 | 0.000 | 0.168 | 0.168 |
    | P | FCC | 14.568 | 92.4 | 3.96 | 0.000 | 0.000 | 0.035 | 0.035 |
    | P | BCC | 14.240 | 97.2 | 3.88 | 0.000 | 0.000 | 0.069 | 0.069 |
    | P | SC | 14.677 | 108.8 | 4.90 | 0.000 | 0.000 | 0.144 | 0.144 |
    | P | Diamond | 41.383 | 43.3 | 2.61 | 0.000 | 0.000 | 0.159 | 0.159 |
    | Pb | FCC | 31.995 | 39.7 | 4.75 | 0.000 | 0.000 | 0.120 | 0.120 |
    | Pb | BCC | 31.937 | 39.0 | 4.77 | 0.000 | 0.000 | 0.107 | 0.107 |
    | Pb | SC | 34.437 | 35.5 | 4.88 | 0.000 | 0.000 | 0.118 | 0.118 |
    | Pb | Diamond | 87.989 | 25.4 | 4.77 | 0.000 | 0.000 | 0.118 | 0.118 |
    | Pd | FCC | 15.276 | 171.4 | 5.55 | 0.000 | 0.000 | 0.341 | 0.341 |
    | Pd | BCC | 15.386 | 167.4 | 5.54 | 0.000 | 0.000 | 0.393 | 0.393 |
    | Pd | SC | 17.821 | 122.3 | 5.39 | 0.000 | 0.000 | 0.228 | 0.228 |
    | Pd | Diamond | 48.919 | 67.3 | 5.35 | 0.000 | 0.000 | 0.211 | 0.211 |
    | Po | FCC | 32.606 | 49.7 | 4.97 | 0.000 | 0.000 | 0.131 | 0.131 |
    | Po | BCC | 32.876 | 50.1 | 4.97 | 0.000 | 0.000 | 0.068 | 0.068 |
    | Po | SC | 37.572 | 45.6 | 4.89 | 0.000 | 0.000 | 0.063 | 0.063 |
    | Po | Diamond | 104.946 | 25.6 | 4.57 | 0.000 | 0.000 | 0.019 | 0.019 |
    | Pt | FCC | 15.619 | 248.4 | 5.47 | 0.000 | 0.000 | 0.240 | 0.240 |
    | Pt | BCC | 15.803 | 239.0 | 5.43 | 0.000 | 0.000 | 0.230 | 0.230 |
    | Pt | SC | 18.042 | 186.4 | 5.45 | 0.000 | 0.000 | 0.247 | 0.247 |
    | Pt | Diamond | 48.106 | 115.1 | 5.44 | 0.000 | 0.000 | 0.257 | 0.257 |
    | Rb | FCC | 91.423 | 2.8 | 3.76 | 0.000 | 0.000 | 0.006 | 0.006 |
    | Rb | BCC | 91.140 | 2.8 | 3.77 | 0.000 | 0.000 | 0.004 | 0.004 |
    | Rb | SC | 98.961 | 2.1 | 3.84 | 0.000 | 0.000 | 0.019 | 0.018 |
    | Rb | Diamond | 282.670 | 1.0 | 3.31 | 0.000 | 0.000 | 0.030 | 0.030 |
    | Re | FCC | 14.996 | 363.4 | 4.46 | 0.000 | 0.000 | 0.138 | 0.138 |
    | Re | BCC | 15.083 | 354.9 | 4.54 | 0.000 | 0.000 | 0.143 | 0.143 |
    | Re | SC | 17.145 | 259.8 | 4.36 | 0.000 | 0.000 | 0.094 | 0.094 |
    | Re | Diamond | 45.116 | 177.9 | 4.21 | 0.000 | 0.000 | 0.075 | 0.075 |
    | Rh | FCC | 14.076 | 256.1 | 5.22 | 0.000 | 0.000 | 0.179 | 0.179 |
    | Rh | BCC | 14.502 | 232.4 | 5.15 | 0.000 | 0.000 | 0.195 | 0.195 |
    | Rh | SC | 16.342 | 183.1 | 5.08 | 0.000 | 0.000 | 0.222 | 0.222 |
    | Rh | Diamond | 42.002 | 128.3 | 5.16 | 0.000 | 0.000 | 0.241 | 0.241 |
    | Rn | FCC | 91.808 | 0.6 | 7.13 | 0.001 | 0.000 | 1.505 | 1.506 |
    | Rn | BCC | 94.139 | 0.5 | 7.31 | 0.000 | 0.000 | 1.419 | 1.419 |
    | Rn | SC | 116.628 | 0.4 | 7.17 | 0.000 | 0.000 | 0.923 | 0.923 |
    | Rn | Diamond | 350.566 | 0.2 | 7.54 | 0.003 | 0.001 | 1.008 | 1.008 |
    | Ru | FCC | 13.862 | 305.3 | 4.87 | 0.000 | 0.000 | 0.180 | 0.180 |
    | Ru | BCC | 14.266 | 278.6 | 4.87 | 0.000 | 0.000 | 0.214 | 0.214 |
    | Ru | SC | 15.874 | 220.1 | 4.76 | 0.000 | 0.000 | 0.224 | 0.224 |
    | Ru | Diamond | 40.673 | 163.2 | 4.75 | 0.000 | 0.000 | 0.213 | 0.213 |
    | S | FCC | 15.873 | 78.9 | 4.31 | 0.000 | 0.000 | 0.048 | 0.048 |
    | S | BCC | 15.754 | 83.1 | 4.27 | 0.000 | 0.000 | 0.048 | 0.048 |
    | S | SC | 17.214 | 83.6 | 4.11 | 0.000 | 0.000 | 0.035 | 0.035 |
    | S | Diamond | 48.540 | 43.9 | 3.54 | 0.000 | 0.000 | 0.045 | 0.045 |
    | Sb | FCC | 27.519 | 58.7 | 4.60 | 0.000 | 0.000 | 0.107 | 0.107 |
    | Sb | BCC | 27.254 | 59.9 | 4.62 | 0.000 | 0.000 | 0.105 | 0.105 |
    | Sb | SC | 30.072 | 54.8 | 4.63 | 0.000 | 0.000 | 0.029 | 0.030 |
    | Sb | Diamond | 85.368 | 31.1 | 4.06 | 0.000 | 0.000 | 0.008 | 0.008 |
    | Sc | FCC | 24.705 | 51.1 | 3.14 | 0.000 | 0.000 | 0.074 | 0.074 |
    | Sc | BCC | 24.901 | 52.9 | 3.25 | 0.000 | 0.000 | 0.059 | 0.059 |
    | Sc | SC | 26.151 | 35.2 | 3.20 | 0.000 | 0.000 | 0.035 | 0.035 |
    | Sc | Diamond | 68.976 | 8.4 | 5.61 | 0.001 | 0.000 | 0.109 | 0.109 |
    | Se | FCC | 20.367 | 69.6 | 4.66 | 0.000 | 0.000 | 0.056 | 0.056 |
    | Se | BCC | 20.348 | 71.9 | 4.62 | 0.000 | 0.000 | 0.062 | 0.062 |
    | Se | SC | 22.668 | 70.3 | 4.56 | 0.000 | 0.000 | 0.069 | 0.069 |
    | Se | Diamond | 63.472 | 38.8 | 4.10 | 0.000 | 0.000 | 0.062 | 0.062 |
    | Si | FCC | 14.481 | 82.8 | 4.28 | 0.000 | 0.000 | 0.013 | 0.013 |
    | Si | BCC | 14.642 | 92.9 | 4.43 | 0.000 | 0.000 | 0.022 | 0.022 |
    | Si | SC | 16.220 | 100.5 | 4.44 | 0.000 | 0.000 | 0.058 | 0.058 |
    | Si | Diamond | 40.894 | 88.2 | 4.29 | 0.000 | 0.000 | 0.054 | 0.054 |
    | Sn | FCC | 28.030 | 46.9 | 4.75 | 0.000 | 0.000 | 0.076 | 0.076 |
    | Sn | BCC | 27.677 | 47.2 | 4.78 | 0.000 | 0.000 | 0.106 | 0.106 |
    | Sn | SC | 29.479 | 46.3 | 4.87 | 0.000 | 0.000 | 0.090 | 0.090 |
    | Sn | Diamond | 73.761 | 35.8 | 4.90 | 0.000 | 0.000 | 0.099 | 0.100 |
    | Sr | FCC | 54.881 | 11.7 | 3.29 | 0.000 | 0.000 | 0.021 | 0.021 |
    | Sr | BCC | 54.009 | 11.5 | 3.62 | 0.012 | 0.003 | 0.013 | 0.014 |
    | Sr | SC | 57.152 | 7.1 | 3.31 | 0.000 | 0.000 | 0.040 | 0.040 |
    | Sr | Diamond | 223.673 | 2.7 | 2.89 | 0.000 | 0.000 | 0.049 | 0.049 |
    | Ta | FCC | 18.829 | 190.6 | 3.71 | 0.000 | 0.000 | 0.069 | 0.069 |
    | Ta | BCC | 18.291 | 194.5 | 3.76 | 0.000 | 0.000 | 0.037 | 0.037 |
    | Ta | SC | 20.671 | 143.0 | 3.79 | 0.000 | 0.000 | 0.031 | 0.031 |
    | Ta | Diamond | 56.852 | 69.9 | 3.16 | 0.000 | 0.000 | 0.065 | 0.065 |
    | Tc | FCC | 14.528 | 296.9 | 4.50 | 0.000 | 0.000 | 0.106 | 0.106 |
    | Tc | BCC | 14.640 | 291.9 | 4.57 | 0.000 | 0.000 | 0.139 | 0.139 |
    | Tc | SC | 16.258 | 223.0 | 4.48 | 0.000 | 0.000 | 0.141 | 0.141 |
    | Tc | Diamond | 42.548 | 150.7 | 4.35 | 0.000 | 0.000 | 0.132 | 0.132 |
    | Te | FCC | 28.388 | 53.6 | 4.84 | 0.000 | 0.000 | 0.387 | 0.387 |
    | Te | BCC | 28.600 | 54.9 | 4.88 | 0.000 | 0.000 | 0.295 | 0.295 |
    | Te | SC | 32.838 | 50.2 | 4.79 | 0.000 | 0.000 | 0.135 | 0.135 |
    | Te | Diamond | 92.979 | 26.5 | 4.33 | 0.000 | 0.000 | 0.192 | 0.192 |
    | Ti | FCC | 17.414 | 107.3 | 3.43 | 0.000 | 0.000 | 0.109 | 0.109 |
    | Ti | BCC | 17.288 | 105.8 | 3.38 | 0.000 | 0.000 | 0.121 | 0.121 |
    | Ti | SC | 18.416 | 78.0 | 3.42 | 0.000 | 0.000 | 0.017 | 0.017 |
    | Ti | Diamond | 45.821 | 34.2 | 2.78 | 0.000 | 0.000 | 0.054 | 0.054 |
    | Tl | FCC | 31.038 | 27.1 | 5.52 | 0.000 | 0.000 | 0.331 | 0.331 |
    | Tl | BCC | 31.311 | 26.6 | 5.42 | 0.000 | 0.000 | 0.332 | 0.332 |
    | Tl | SC | 34.277 | 22.1 | 5.34 | 0.000 | 0.000 | 0.345 | 0.345 |
    | Tl | Diamond | 90.001 | 14.1 | 5.32 | 0.000 | 0.000 | 0.324 | 0.325 |
    | V | FCC | 13.917 | 176.1 | 3.86 | 0.000 | 0.000 | 0.089 | 0.089 |
    | V | BCC | 13.476 | 181.4 | 3.78 | 0.000 | 0.000 | 0.116 | 0.115 |
    | V | SC | 14.689 | 136.7 | 3.82 | 0.000 | 0.000 | 0.060 | 0.060 |
    | V | Diamond | 37.205 | 64.1 | 4.14 | 0.001 | 0.000 | 0.095 | 0.095 |
    | W | FCC | 16.453 | 282.7 | 4.02 | 0.000 | 0.000 | 0.044 | 0.044 |
    | W | BCC | 16.141 | 303.2 | 4.18 | 0.000 | 0.000 | 0.037 | 0.037 |
    | W | SC | 18.371 | 214.2 | 4.16 | 0.000 | 0.000 | 0.028 | 0.028 |
    | W | Diamond | 49.572 | 120.1 | 3.76 | 0.000 | 0.000 | 0.048 | 0.048 |
    | Xe | FCC | 86.549 | 0.6 | 7.19 | 0.000 | 0.000 | 0.545 | 0.545 |
    | Xe | BCC | 88.564 | 0.5 | 7.23 | 0.001 | 0.000 | 0.548 | 0.548 |
    | Xe | SC | 109.342 | 0.4 | 7.60 | 0.001 | 0.000 | 0.431 | 0.431 |
    | Xe | Diamond | 330.411 | 0.2 | 7.58 | 0.003 | 0.001 | 0.466 | 0.464 |
    | Y | FCC | 32.488 | 38.9 | 3.27 | 0.000 | 0.000 | 0.052 | 0.052 |
    | Y | BCC | 33.048 | 38.7 | 2.99 | 0.000 | 0.000 | 0.052 | 0.052 |
    | Y | SC | 34.850 | 26.0 | 3.00 | 0.000 | 0.000 | 0.096 | 0.095 |
    | Y | Diamond | 87.811 | 9.1 | 12.30 | 0.000 | 0.000 | 0.394 | 0.394 |
    | Zn | FCC | 14.981 | 73.4 | 6.17 | 0.000 | 0.000 | 1.232 | 1.232 |
    | Zn | BCC | 15.664 | 50.5 | 5.21 | 0.000 | 0.000 | 2.211 | 2.211 |
    | Zn | SC | 18.237 | 50.9 | 6.08 | 0.000 | 0.000 | 0.442 | 0.442 |
    | Zn | Diamond | 48.491 | 28.6 | 7.35 | 0.002 | 0.000 | 1.818 | 1.819 |
    | Zr | FCC | 23.240 | 90.1 | 3.29 | 0.000 | 0.000 | 0.114 | 0.114 |
    | Zr | BCC | 22.870 | 87.6 | 3.13 | 0.000 | 0.000 | 0.111 | 0.111 |
    | Zr | SC | 24.770 | 67.9 | 3.56 | 0.000 | 0.000 | 0.107 | 0.107 |
    | Zr | Diamond | 62.045 | 36.2 | 3.15 | 0.000 | 0.000 | 0.218 | 0.218 |

??? note "Every oxide"

    | Metal | Oxide | V0 (Å³) | B0 (GPa) | B1 | ν against QE | ε against QE | ν against all-electron | ν of QE against all-electron |
    |---|---|---:|---:|---:|---:|---:|---:|---:|
    | Ag | X2O | 48.351 | 83.7 | 5.24 | 0.000 | 0.000 | 0.079 | 0.079 |
    | Ag | XO | 25.502 | 129.0 | 5.22 | 0.000 | 0.000 | 0.034 | 0.034 |
    | Ag | X2O3 | 131.315 | 127.3 | 5.17 | 0.000 | 0.000 | 0.033 | 0.033 |
    | Ag | XO2 | 34.398 | 144.6 | 5.25 | 0.000 | 0.000 | 0.044 | 0.044 |
    | Ag | X2O5 | 149.899 | 129.6 | 5.12 | 0.000 | 0.000 | 0.020 | 0.020 |
    | Ag | XO3 | 65.457 | 79.2 | 4.94 | 0.000 | 0.000 | 0.342 | 0.342 |
    | Al | X2O | 46.017 | 57.3 | 5.24 | 0.000 | 0.000 | 0.435 | 0.435 |
    | Al | XO | 22.366 | 133.9 | 4.02 | 0.000 | 0.000 | 0.405 | 0.405 |
    | Al | X2O3 | 98.018 | 186.5 | 4.00 | 0.000 | 0.000 | 0.470 | 0.469 |
    | Al | XO2 | 26.184 | 208.2 | 4.10 | 0.000 | 0.000 | 0.445 | 0.445 |
    | Al | X2O5 | 125.652 | 172.5 | 4.26 | 0.000 | 0.000 | 0.391 | 0.391 |
    | Al | XO3 | 49.563 | 121.5 | 4.04 | 0.000 | 0.000 | 0.364 | 0.364 |
    | Au | X2O | 49.294 | 105.3 | 5.42 | 0.000 | 0.000 | 0.324 | 0.324 |
    | Au | XO | 26.808 | 145.3 | 5.17 | 0.000 | 0.000 | 0.277 | 0.277 |
    | Au | X2O3 | 133.869 | 152.9 | 5.08 | 0.000 | 0.000 | 0.298 | 0.298 |
    | Au | XO2 | 34.899 | 176.6 | 5.11 | 0.000 | 0.000 | 0.300 | 0.300 |
    | Au | X2O5 | 149.886 | 153.4 | 5.09 | 0.000 | 0.000 | 0.318 | 0.318 |
    | Au | XO3 | 63.747 | 98.2 | 5.01 | 0.000 | 0.000 | 0.337 | 0.337 |
    | Ba | X2O | 81.619 | 34.3 | 4.92 | 0.000 | 0.000 | 2.145 | 2.145 |
    | Ba | XO | 43.691 | 68.5 | 4.62 | 0.000 | 0.000 | 0.886 | 0.886 |
    | Ba | X2O3 | 236.905 | 48.2 | 4.10 | 0.000 | 0.000 | 1.301 | 1.301 |
    | Ba | XO2 | 61.191 | 45.5 | 3.92 | 0.000 | 0.000 | 1.399 | 1.399 |
    | Ba | X2O5 | 229.446 | 61.5 | 4.36 | 0.000 | 0.000 | 0.980 | 0.980 |
    | Ba | XO3 | 100.706 | 15.3 | 5.86 | 0.000 | 0.000 | 9.933 | 9.933 |
    | Be | X2O | 26.839 | 107.9 | 3.23 | 0.000 | 0.000 | 0.021 | 0.021 |
    | Be | XO | 12.086 | 243.3 | 3.80 | 0.000 | 0.000 | 0.315 | 0.315 |
    | Be | X2O3 | 77.428 | 175.9 | 3.98 | 0.000 | 0.000 | 0.222 | 0.222 |
    | Be | XO2 | 22.141 | 182.3 | 4.08 | 0.000 | 0.000 | 0.200 | 0.200 |
    | Be | X2O5 | 114.376 | 151.1 | 4.13 | 0.004 | 0.001 | 0.239 | 0.238 |
    | Be | XO3 | 39.021 | 113.2 | 4.17 | 0.000 | 0.000 | 0.076 | 0.076 |
    | Bi | X2O | 69.309 | 67.7 | 4.68 | 0.000 | 0.000 | 0.098 | 0.098 |
    | Bi | XO | 36.060 | 105.0 | 4.53 | 0.000 | 0.000 | 0.097 | 0.097 |
    | Bi | X2O3 | 175.338 | 104.8 | 4.39 | 0.000 | 0.000 | 0.262 | 0.262 |
    | Bi | XO2 | 42.234 | 133.7 | 4.75 | 0.000 | 0.000 | 0.383 | 0.383 |
    | Bi | X2O5 | 178.419 | 117.8 | 4.11 | 0.000 | 0.000 | 0.267 | 0.267 |
    | Bi | XO3 | 75.021 | 79.8 | 5.26 | 0.000 | 0.000 | 1.317 | 1.317 |
    | Ca | X2O | 55.930 | 47.1 | 4.12 | 0.000 | 0.000 | 0.290 | 0.290 |
    | Ca | XO | 28.112 | 105.5 | 4.34 | 0.000 | 0.000 | 0.279 | 0.279 |
    | Ca | X2O3 | 159.461 | 77.6 | 4.37 | 0.000 | 0.000 | 0.257 | 0.257 |
    | Ca | XO2 | 42.209 | 79.7 | 4.34 | 0.000 | 0.000 | 0.232 | 0.232 |
    | Ca | X2O5 | 168.366 | 93.2 | 4.28 | 0.000 | 0.000 | 0.282 | 0.282 |
    | Ca | XO3 | 94.043 | 30.8 | 3.96 | 0.000 | 0.000 | 0.255 | 0.255 |
    | Cd | X2O | 53.200 | 73.4 | 5.05 | 0.000 | 0.000 | 0.224 | 0.224 |
    | Cd | XO | 27.109 | 125.8 | 4.82 | 0.000 | 0.000 | 0.056 | 0.056 |
    | Cd | X2O3 | 146.537 | 98.4 | 4.77 | 0.000 | 0.000 | 0.024 | 0.024 |
    | Cd | XO2 | 38.553 | 105.4 | 4.75 | 0.000 | 0.000 | 0.043 | 0.043 |
    | Cd | X2O5 | 161.266 | 113.7 | 4.77 | 0.000 | 0.000 | 0.019 | 0.019 |
    | Cd | XO3 | 73.366 | 53.8 | 5.02 | 0.000 | 0.000 | 0.292 | 0.292 |
    | Co | X2O | 29.804 | 186.3 | 4.63 | 0.000 | 0.000 | 0.110 | 0.110 |
    | Co | XO | 17.252 | 217.6 | 4.66 | 0.000 | 0.000 | 0.146 | 0.146 |
    | Co | X2O3 | 90.493 | 226.4 | 4.65 | 0.000 | 0.000 | 0.152 | 0.152 |
    | Co | XO2 | 24.970 | 254.2 | 4.62 | 0.000 | 0.000 | 0.254 | 0.254 |
    | Co | X2O5 | 117.781 | 197.7 | 4.62 | 0.000 | 0.000 | 0.111 | 0.111 |
    | Co | XO3 | 47.108 | 147.8 | 4.74 | 0.000 | 0.000 | 0.067 | 0.067 |
    | Cr | X2O | 30.441 | 203.7 | 4.48 | 0.000 | 0.000 | 0.004 | 0.005 |
    | Cr | XO | 17.626 | 247.5 | 4.54 | 0.000 | 0.000 | 0.220 | 0.220 |
    | Cr | X2O3 | 96.302 | 234.1 | 4.40 | 0.000 | 0.000 | 0.269 | 0.269 |
    | Cr | XO2 | 25.357 | 273.8 | 4.41 | 0.000 | 0.000 | 0.268 | 0.268 |
    | Cr | X2O5 | 115.964 | 233.4 | 4.48 | 0.003 | 0.001 | 0.260 | 0.260 |
    | Cr | XO3 | 46.781 | 197.8 | 4.55 | 0.002 | 0.001 | 0.203 | 0.202 |
    | Cs | X2O | 96.235 | 20.7 | 4.96 | 0.000 | 0.000 | 0.276 | 0.276 |
    | Cs | XO | 53.167 | 18.9 | 5.64 | 0.000 | 0.000 | 0.244 | 0.244 |
    | Cs | X2O3 | 281.928 | 10.8 | 5.51 | 0.000 | 0.000 | 0.512 | 0.512 |
    | Cs | XO2 | 63.304 | 17.1 | 7.05 | 0.000 | 0.000 | 0.434 | 0.434 |
    | Cs | X2O5 | 243.228 | 28.4 | 5.22 | 0.000 | 0.000 | 0.429 | 0.429 |
    | Cs | XO3 | 75.493 | 48.7 | 7.12 | 0.000 | 0.000 | 0.936 | 0.936 |
    | Cu | X2O | 35.160 | 133.1 | 3.86 | 0.000 | 0.000 | 1.872 | 1.872 |
    | Cu | XO | 19.060 | 170.2 | 3.83 | 0.000 | 0.000 | 0.318 | 0.318 |
    | Cu | X2O3 | 104.486 | 174.3 | 4.24 | 0.000 | 0.000 | 0.766 | 0.766 |
    | Cu | XO2 | 28.186 | 183.0 | 5.33 | 0.000 | 0.000 | 0.351 | 0.351 |
    | Cu | X2O5 | 128.635 | 146.8 | 4.70 | 0.000 | 0.000 | 0.185 | 0.185 |
    | Cu | XO3 | 52.133 | 103.4 | 4.48 | 0.000 | 0.000 | 0.259 | 0.259 |
    | Fe | X2O | 29.326 | 201.7 | 4.35 | 0.003 | 0.002 | 0.230 | 0.227 |
    | Fe | XO | 17.090 | 233.9 | 4.70 | 0.002 | 0.001 | 0.272 | 0.270 |
    | Fe | X2O3 | 90.533 | 241.4 | 4.56 | 0.002 | 0.001 | 0.373 | 0.371 |
    | Fe | XO2 | 24.109 | 275.5 | 4.62 | 0.002 | 0.001 | 0.352 | 0.350 |
    | Fe | X2O5 | 115.778 | 212.4 | 4.55 | 0.001 | 0.001 | 0.206 | 0.205 |
    | Fe | XO3 | 45.804 | 172.2 | 4.63 | 0.001 | 0.001 | 0.288 | 0.286 |
    | Ga | X2O | 52.980 | 49.6 | 4.64 | 0.000 | 0.000 | 0.120 | 0.120 |
    | Ga | XO | 24.330 | 123.9 | 4.59 | 0.000 | 0.000 | 0.094 | 0.094 |
    | Ga | X2O3 | 110.805 | 159.6 | 4.49 | 0.000 | 0.000 | 0.168 | 0.168 |
    | Ga | XO2 | 29.222 | 184.9 | 4.57 | 0.000 | 0.000 | 0.136 | 0.136 |
    | Ga | X2O5 | 135.431 | 148.8 | 4.69 | 0.000 | 0.000 | 0.183 | 0.183 |
    | Ga | XO3 | 57.551 | 99.1 | 3.85 | 0.000 | 0.000 | 0.146 | 0.146 |
    | Hf | X2O | 48.599 | 116.0 | 4.38 | 0.000 | 0.000 | 0.098 | 0.098 |
    | Hf | XO | 24.065 | 191.5 | 4.44 | 0.000 | 0.000 | 0.695 | 0.695 |
    | Hf | X2O3 | 127.128 | 208.7 | 4.27 | 0.000 | 0.000 | 0.964 | 0.964 |
    | Hf | XO2 | 32.777 | 247.7 | 4.24 | 0.000 | 0.000 | 1.031 | 1.031 |
    | Hf | X2O5 | 141.660 | 223.7 | 4.24 | 0.000 | 0.000 | 0.706 | 0.706 |
    | Hf | XO3 | 70.265 | 125.8 | 4.01 | 0.000 | 0.000 | 0.809 | 0.809 |
    | Hg | X2O | 55.991 | 67.0 | 6.14 | 0.000 | 0.000 | 0.343 | 0.343 |
    | Hg | XO | 29.721 | 112.7 | 5.16 | 0.000 | 0.000 | 0.319 | 0.319 |
    | Hg | X2O3 | 152.160 | 101.1 | 5.13 | 0.000 | 0.000 | 0.343 | 0.343 |
    | Hg | XO2 | 39.163 | 114.0 | 5.35 | 0.000 | 0.000 | 0.358 | 0.358 |
    | Hg | X2O5 | 165.980 | 112.7 | 5.05 | 0.000 | 0.000 | 0.339 | 0.339 |
    | Hg | XO3 | 72.447 | 63.9 | 4.94 | 0.000 | 0.000 | 0.253 | 0.253 |
    | In | X2O | 65.876 | 43.4 | 4.99 | 0.000 | 0.000 | 0.088 | 0.088 |
    | In | XO | 30.488 | 102.7 | 4.68 | 0.000 | 0.000 | 0.024 | 0.024 |
    | In | X2O3 | 140.553 | 131.7 | 4.74 | 0.000 | 0.000 | 0.123 | 0.123 |
    | In | XO2 | 36.533 | 151.5 | 4.67 | 0.000 | 0.000 | 0.164 | 0.164 |
    | In | X2O5 | 156.875 | 140.1 | 4.76 | 0.000 | 0.000 | 0.027 | 0.027 |
    | In | XO3 | 75.196 | 65.0 | 4.36 | 0.000 | 0.000 | 0.571 | 0.571 |
    | Ir | X2O | 40.241 | 228.1 | 4.93 | 0.000 | 0.000 | 0.237 | 0.237 |
    | Ir | XO | 23.347 | 204.5 | 4.56 | 0.000 | 0.000 | 0.256 | 0.256 |
    | Ir | X2O3 | 110.620 | 256.6 | 4.88 | 0.000 | 0.000 | 0.378 | 0.378 |
    | Ir | XO2 | 30.318 | 279.6 | 4.76 | 0.000 | 0.000 | 0.311 | 0.311 |
    | Ir | X2O5 | 130.523 | 242.6 | 4.75 | 0.000 | 0.000 | 0.281 | 0.281 |
    | Ir | XO3 | 53.611 | 193.0 | 5.17 | 0.000 | 0.000 | 0.469 | 0.469 |
    | K | X2O | 67.845 | 27.0 | 4.44 | 0.000 | 0.000 | 0.232 | 0.232 |
    | K | XO | 42.653 | 23.5 | 4.42 | 0.000 | 0.000 | 0.217 | 0.217 |
    | K | X2O3 | 227.201 | 21.1 | 4.81 | 0.000 | 0.000 | 0.170 | 0.170 |
    | K | XO2 | 58.247 | 24.0 | 4.84 | 0.000 | 0.000 | 0.202 | 0.202 |
    | K | X2O5 | 198.239 | 46.9 | 5.32 | 0.000 | 0.000 | 0.268 | 0.268 |
    | K | XO3 | 136.159 | 5.5 | 3.50 | 0.000 | 0.000 | 0.278 | 0.278 |
    | La | X2O | 64.915 | 72.3 | 4.69 | 0.000 | 0.000 | 0.339 | 0.339 |
    | La | XO | 34.318 | 124.8 | 4.53 | 0.000 | 0.000 | 0.329 | 0.329 |
    | La | X2O3 | 181.865 | 111.4 | 4.20 | 0.000 | 0.000 | 0.359 | 0.358 |
    | La | XO2 | 47.719 | 112.5 | 4.19 | 0.000 | 0.000 | 0.336 | 0.336 |
    | La | X2O5 | 189.325 | 123.0 | 4.26 | 0.000 | 0.000 | 0.334 | 0.334 |
    | La | XO3 | 90.806 | 28.6 | 3.55 | 0.000 | 0.000 | 0.076 | 0.076 |
    | Li | X2O | 24.693 | 79.7 | 3.88 | 0.000 | 0.000 | 0.120 | 0.120 |
    | Li | XO | 16.807 | 72.2 | 4.20 | 0.000 | 0.000 | 0.115 | 0.115 |
    | Li | X2O3 | 89.467 | 82.0 | 4.16 | 0.000 | 0.000 | 0.036 | 0.036 |
    | Li | XO2 | 24.909 | 93.6 | 4.57 | 0.000 | 0.000 | 0.056 | 0.056 |
    | Li | X2O5 | 123.475 | 97.7 | 4.57 | 0.010 | 0.003 | 0.176 | 0.174 |
    | Li | XO3 | 46.185 | 52.4 | 4.64 | 0.000 | 0.000 | 0.214 | 0.214 |
    | Lu | X2O | 54.082 | 63.9 | 4.90 | 0.000 | 0.000 | 0.284 | 0.284 |
    | Lu | XO | 26.476 | 136.3 | 4.56 | 0.000 | 0.000 | 0.318 | 0.318 |
    | Lu | X2O3 | 144.191 | 143.2 | 3.81 | 0.000 | 0.000 | 0.189 | 0.189 |
    | Lu | XO2 | 37.049 | 153.4 | 4.33 | 0.000 | 0.000 | 0.586 | 0.586 |
    | Lu | X2O5 | 157.208 | 152.3 | 4.46 | 0.000 | 0.000 | 0.430 | 0.430 |
    | Lu | XO3 | 76.989 | 62.3 | 3.89 | 0.000 | 0.000 | 1.412 | 1.412 |
    | Mg | X2O | 44.909 | 58.2 | 3.58 | 0.000 | 0.000 | 0.106 | 0.106 |
    | Mg | XO | 19.233 | 149.0 | 4.10 | 0.000 | 0.000 | 0.084 | 0.084 |
    | Mg | X2O3 | 113.494 | 111.6 | 4.20 | 0.000 | 0.000 | 0.054 | 0.054 |
    | Mg | XO2 | 30.577 | 118.7 | 4.25 | 0.000 | 0.000 | 0.045 | 0.045 |
    | Mg | X2O5 | 138.736 | 119.4 | 4.30 | 0.000 | 0.000 | 0.115 | 0.115 |
    | Mg | XO3 | 62.228 | 57.9 | 4.37 | 0.000 | 0.000 | 0.144 | 0.144 |
    | Mn | X2O | 29.523 | 205.3 | 4.56 | 0.000 | 0.000 | 0.157 | 0.157 |
    | Mn | XO | 17.236 | 244.7 | 4.60 | 0.000 | 0.000 | 0.334 | 0.334 |
    | Mn | X2O3 | 92.626 | 240.8 | 4.47 | 0.000 | 0.000 | 0.330 | 0.330 |
    | Mn | XO2 | 24.573 | 277.7 | 4.48 | 0.000 | 0.000 | 0.329 | 0.329 |
    | Mn | X2O5 | 115.073 | 223.7 | 4.49 | 0.000 | 0.000 | 0.220 | 0.220 |
    | Mn | XO3 | 45.473 | 192.7 | 4.64 | 0.000 | 0.000 | 0.294 | 0.294 |
    | Mo | X2O | 39.729 | 200.2 | 4.50 | 0.000 | 0.000 | 0.029 | 0.029 |
    | Mo | XO | 21.504 | 241.5 | 4.72 | 0.000 | 0.000 | 0.062 | 0.062 |
    | Mo | X2O3 | 113.373 | 242.2 | 4.50 | 0.000 | 0.000 | 0.146 | 0.146 |
    | Mo | XO2 | 29.683 | 278.4 | 4.46 | 0.000 | 0.000 | 0.154 | 0.154 |
    | Mo | X2O5 | 125.617 | 274.3 | 4.55 | 0.000 | 0.000 | 0.151 | 0.151 |
    | Mo | XO3 | 55.568 | 209.3 | 4.57 | 0.000 | 0.000 | 0.094 | 0.094 |
    | Na | X2O | 43.703 | 45.4 | 4.31 | 0.000 | 0.000 | 0.022 | 0.022 |
    | Na | XO | 27.765 | 41.9 | 4.52 | 0.000 | 0.000 | 0.021 | 0.021 |
    | Na | X2O3 | 141.866 | 44.0 | 4.75 | 0.000 | 0.000 | 0.105 | 0.105 |
    | Na | XO2 | 36.686 | 53.2 | 4.84 | 0.000 | 0.000 | 0.034 | 0.034 |
    | Na | X2O5 | 148.544 | 76.8 | 5.04 | 0.000 | 0.000 | 0.118 | 0.118 |
    | Na | XO3 | 82.261 | 19.3 | 4.38 | 0.000 | 0.000 | 0.153 | 0.153 |
    | Nb | X2O | 43.283 | 164.2 | 4.18 | 0.000 | 0.000 | 0.007 | 0.007 |
    | Nb | XO | 22.359 | 229.8 | 4.63 | 0.000 | 0.000 | 0.077 | 0.077 |
    | Nb | X2O3 | 119.962 | 224.9 | 4.40 | 0.000 | 0.000 | 0.170 | 0.170 |
    | Nb | XO2 | 31.189 | 261.5 | 4.34 | 0.000 | 0.000 | 0.183 | 0.183 |
    | Nb | X2O5 | 131.320 | 263.7 | 4.42 | 0.000 | 0.000 | 0.184 | 0.184 |
    | Nb | XO3 | 61.560 | 175.3 | 4.43 | 0.000 | 0.000 | 0.104 | 0.104 |
    | Ni | X2O | 31.594 | 152.5 | 4.68 | 0.000 | 0.000 | 0.144 | 0.144 |
    | Ni | XO | 17.941 | 205.3 | 4.60 | 0.000 | 0.000 | 0.301 | 0.301 |
    | Ni | X2O3 | 95.793 | 201.8 | 4.67 | 0.000 | 0.000 | 0.217 | 0.217 |
    | Ni | XO2 | 26.146 | 220.0 | 4.71 | 0.000 | 0.000 | 0.212 | 0.212 |
    | Ni | X2O5 | 121.323 | 178.5 | 4.64 | 0.000 | 0.000 | 0.093 | 0.093 |
    | Ni | XO3 | 49.199 | 127.1 | 4.61 | 0.000 | 0.000 | 0.020 | 0.020 |
    | Os | X2O | 39.475 | 251.1 | 4.62 | 0.000 | 0.000 | 0.200 | 0.200 |
    | Os | XO | 22.473 | 221.2 | 4.65 | 0.000 | 0.000 | 0.277 | 0.277 |
    | Os | X2O3 | 108.983 | 276.4 | 4.73 | 0.000 | 0.000 | 0.392 | 0.392 |
    | Os | XO2 | 28.682 | 317.3 | 4.69 | 0.000 | 0.000 | 0.395 | 0.395 |
    | Os | X2O5 | 125.973 | 273.3 | 4.68 | 0.000 | 0.000 | 0.313 | 0.313 |
    | Os | XO3 | 52.859 | 232.9 | 4.76 | 0.000 | 0.000 | 0.432 | 0.432 |
    | Pb | X2O | 70.325 | 55.1 | 4.74 | 0.000 | 0.000 | 0.024 | 0.024 |
    | Pb | XO | 36.502 | 86.9 | 4.56 | 0.000 | 0.000 | 0.031 | 0.031 |
    | Pb | X2O3 | 173.133 | 81.8 | 4.77 | 0.000 | 0.000 | 0.303 | 0.303 |
    | Pb | XO2 | 39.777 | 130.8 | 5.11 | 0.000 | 0.000 | 0.501 | 0.500 |
    | Pb | X2O5 | 176.913 | 96.4 | 5.34 | 0.000 | 0.000 | 0.258 | 0.258 |
    | Pb | XO3 | 80.244 | 61.6 | 3.74 | 0.000 | 0.000 | 1.222 | 1.222 |
    | Pd | X2O | 42.110 | 132.3 | 5.23 | 0.000 | 0.000 | 0.251 | 0.251 |
    | Pd | XO | 23.250 | 173.1 | 5.01 | 0.000 | 0.000 | 0.261 | 0.261 |
    | Pd | X2O3 | 117.919 | 182.3 | 5.03 | 0.000 | 0.000 | 0.114 | 0.114 |
    | Pd | XO2 | 31.377 | 206.2 | 4.96 | 0.000 | 0.000 | 0.048 | 0.048 |
    | Pd | X2O5 | 137.758 | 174.8 | 4.95 | 0.000 | 0.000 | 0.120 | 0.120 |
    | Pd | XO3 | 58.733 | 108.2 | 4.87 | 0.000 | 0.000 | 0.247 | 0.247 |
    | Po | X2O | 70.461 | 69.8 | 4.74 | 0.000 | 0.000 | 0.188 | 0.188 |
    | Po | XO | 37.395 | 99.4 | 4.63 | 0.000 | 0.000 | 0.154 | 0.154 |
    | Po | X2O3 | 169.868 | 117.7 | 4.56 | 0.000 | 0.000 | 0.360 | 0.360 |
    | Po | XO2 | 41.943 | 161.3 | 4.63 | 0.000 | 0.000 | 0.379 | 0.379 |
    | Po | X2O5 | 171.339 | 152.6 | 4.47 | 0.000 | 0.000 | 0.389 | 0.389 |
    | Po | XO3 | 72.193 | 81.4 | 5.05 | 0.000 | 0.000 | 1.836 | 1.836 |
    | Pt | X2O | 43.114 | 173.7 | 5.21 | 0.000 | 0.000 | 0.257 | 0.257 |
    | Pt | XO | 24.592 | 187.1 | 4.90 | 0.000 | 0.000 | 0.242 | 0.242 |
    | Pt | X2O3 | 120.883 | 208.6 | 4.92 | 0.000 | 0.000 | 0.289 | 0.289 |
    | Pt | XO2 | 32.198 | 234.2 | 4.88 | 0.000 | 0.000 | 0.273 | 0.273 |
    | Pt | X2O5 | 138.172 | 202.7 | 4.90 | 0.000 | 0.000 | 0.255 | 0.255 |
    | Pt | XO3 | 57.079 | 139.0 | 5.46 | 0.000 | 0.000 | 0.451 | 0.451 |
    | Rb | X2O | 81.037 | 22.7 | 4.63 | 0.000 | 0.000 | 0.052 | 0.052 |
    | Rb | XO | 48.751 | 18.3 | 4.14 | 0.000 | 0.000 | 0.076 | 0.076 |
    | Rb | X2O3 | 268.946 | 16.0 | 4.52 | 0.005 | 0.002 | 0.072 | 0.068 |
    | Rb | XO2 | 69.037 | 16.6 | 4.33 | 0.000 | 0.000 | 0.055 | 0.055 |
    | Rb | X2O5 | 228.520 | 35.7 | 4.92 | 0.000 | 0.000 | 0.079 | 0.079 |
    | Rb | XO3 | 112.131 | 3.8 | 6.55 | 0.000 | 0.000 | 2.249 | 2.249 |
    | Re | X2O | 40.128 | 242.0 | 4.31 | 0.000 | 0.000 | 0.159 | 0.159 |
    | Re | XO | 22.053 | 245.3 | 4.73 | 0.000 | 0.000 | 0.280 | 0.280 |
    | Re | X2O3 | 110.318 | 277.3 | 4.63 | 0.000 | 0.000 | 0.340 | 0.340 |
    | Re | XO2 | 29.204 | 311.2 | 4.57 | 0.000 | 0.000 | 0.340 | 0.340 |
    | Re | X2O5 | 124.065 | 296.5 | 4.64 | 0.003 | 0.001 | 0.333 | 0.333 |
    | Re | XO3 | 53.605 | 241.9 | 4.62 | 0.000 | 0.000 | 0.368 | 0.368 |
    | Rh | X2O | 38.901 | 184.2 | 5.01 | 0.000 | 0.000 | 0.095 | 0.095 |
    | Rh | XO | 22.018 | 194.1 | 4.81 | 0.000 | 0.000 | 0.052 | 0.052 |
    | Rh | X2O3 | 108.811 | 221.7 | 4.97 | 0.000 | 0.000 | 0.050 | 0.050 |
    | Rh | XO2 | 29.590 | 251.2 | 4.80 | 0.000 | 0.000 | 0.024 | 0.024 |
    | Rh | X2O5 | 130.798 | 209.9 | 4.80 | 0.000 | 0.000 | 0.027 | 0.027 |
    | Rh | XO3 | 54.349 | 155.1 | 4.79 | 0.000 | 0.000 | 0.158 | 0.158 |
    | Ru | X2O | 37.920 | 214.4 | 4.76 | 0.000 | 0.000 | 0.092 | 0.092 |
    | Ru | XO | 21.408 | 214.4 | 4.94 | 0.000 | 0.000 | 0.011 | 0.011 |
    | Ru | X2O3 | 107.244 | 246.9 | 4.74 | 0.000 | 0.000 | 0.059 | 0.059 |
    | Ru | XO2 | 28.176 | 286.2 | 4.73 | 0.000 | 0.000 | 0.075 | 0.074 |
    | Ru | X2O5 | 126.519 | 237.8 | 4.69 | 0.000 | 0.000 | 0.050 | 0.050 |
    | Ru | XO3 | 52.554 | 196.9 | 4.86 | 0.000 | 0.000 | 0.103 | 0.103 |
    | Sc | X2O | 43.036 | 91.3 | 4.25 | 0.000 | 0.000 | 0.195 | 0.195 |
    | Sc | XO | 22.285 | 175.3 | 4.41 | 0.000 | 0.000 | 0.213 | 0.213 |
    | Sc | X2O3 | 124.125 | 158.2 | 4.04 | 0.000 | 0.000 | 0.250 | 0.250 |
    | Sc | XO2 | 32.918 | 169.4 | 4.19 | 0.000 | 0.000 | 0.215 | 0.215 |
    | Sc | X2O5 | 142.441 | 162.0 | 4.22 | 0.000 | 0.000 | 0.217 | 0.217 |
    | Sc | XO3 | 70.400 | 81.1 | 3.99 | 0.000 | 0.000 | 0.139 | 0.139 |
    | Sn | X2O | 63.585 | 61.4 | 4.63 | 0.000 | 0.000 | 0.107 | 0.108 |
    | Sn | XO | 33.561 | 92.7 | 4.47 | 0.000 | 0.000 | 0.075 | 0.075 |
    | Sn | X2O3 | 145.693 | 107.8 | 4.61 | 0.000 | 0.000 | 0.476 | 0.476 |
    | Sn | XO2 | 34.178 | 185.0 | 4.99 | 0.000 | 0.000 | 0.506 | 0.506 |
    | Sn | X2O5 | 154.044 | 143.2 | 4.95 | 0.000 | 0.000 | 0.307 | 0.307 |
    | Sn | XO3 | 68.202 | 112.4 | 4.85 | 0.000 | 0.000 | 0.788 | 0.788 |
    | Sr | X2O | 70.052 | 36.9 | 4.29 | 0.000 | 0.000 | 0.146 | 0.146 |
    | Sr | XO | 34.976 | 84.8 | 4.49 | 0.000 | 0.000 | 0.225 | 0.225 |
    | Sr | X2O3 | 194.876 | 61.9 | 4.47 | 0.000 | 0.000 | 0.213 | 0.213 |
    | Sr | XO2 | 51.194 | 62.1 | 4.30 | 0.000 | 0.000 | 0.186 | 0.186 |
    | Sr | X2O5 | 195.075 | 77.8 | 4.70 | 0.000 | 0.000 | 0.252 | 0.252 |
    | Sr | XO3 | 113.618 | 18.7 | 2.24 | 0.000 | 0.000 | 0.209 | 0.209 |
    | Ta | X2O | 44.957 | 174.5 | 3.95 | 0.000 | 0.000 | 0.150 | 0.150 |
    | Ta | XO | 22.769 | 231.5 | 4.43 | 0.000 | 0.000 | 0.391 | 0.391 |
    | Ta | X2O3 | 119.288 | 243.4 | 4.42 | 0.000 | 0.000 | 0.533 | 0.533 |
    | Ta | XO2 | 31.224 | 275.7 | 4.35 | 0.000 | 0.000 | 0.540 | 0.540 |
    | Ta | X2O5 | 130.641 | 284.2 | 4.40 | 0.000 | 0.000 | 0.483 | 0.484 |
    | Ta | XO3 | 61.390 | 187.6 | 4.40 | 0.000 | 0.000 | 0.584 | 0.584 |
    | Tc | X2O | 38.379 | 212.7 | 4.37 | 0.000 | 0.000 | 0.026 | 0.026 |
    | Tc | XO | 21.198 | 238.0 | 4.87 | 0.000 | 0.000 | 0.080 | 0.080 |
    | Tc | X2O3 | 109.063 | 249.9 | 4.63 | 0.000 | 0.000 | 0.151 | 0.151 |
    | Tc | XO2 | 28.676 | 287.6 | 4.58 | 0.000 | 0.000 | 0.163 | 0.163 |
    | Tc | X2O5 | 124.434 | 261.5 | 4.67 | 0.003 | 0.001 | 0.136 | 0.135 |
    | Tc | XO3 | 53.067 | 213.4 | 4.67 | 0.000 | 0.000 | 0.069 | 0.069 |
    | Ti | X2O | 36.258 | 146.9 | 4.31 | 0.000 | 0.000 | 0.162 | 0.162 |
    | Ti | XO | 19.575 | 222.5 | 4.45 | 0.000 | 0.000 | 0.224 | 0.224 |
    | Ti | X2O3 | 108.222 | 207.0 | 4.27 | 0.000 | 0.000 | 0.286 | 0.286 |
    | Ti | XO2 | 28.097 | 249.5 | 4.27 | 0.000 | 0.000 | 0.298 | 0.298 |
    | Ti | X2O5 | 127.179 | 211.4 | 4.32 | 0.000 | 0.000 | 0.225 | 0.225 |
    | Ti | XO3 | 57.280 | 141.1 | 4.30 | 0.000 | 0.000 | 0.124 | 0.124 |
    | Tl | X2O | 72.076 | 38.3 | 5.02 | 0.000 | 0.000 | 0.218 | 0.218 |
    | Tl | XO | 33.911 | 81.4 | 5.42 | 0.000 | 0.000 | 0.146 | 0.146 |
    | Tl | X2O3 | 159.314 | 99.9 | 5.23 | 0.000 | 0.000 | 0.020 | 0.020 |
    | Tl | XO2 | 40.752 | 117.8 | 5.12 | 0.000 | 0.000 | 0.097 | 0.097 |
    | Tl | X2O5 | 171.857 | 111.7 | 5.14 | 0.000 | 0.000 | 0.067 | 0.067 |
    | Tl | XO3 | 79.650 | 54.5 | 4.89 | 0.000 | 0.000 | 0.769 | 0.769 |
    | V | X2O | 32.662 | 179.9 | 4.28 | 0.000 | 0.000 | 0.163 | 0.163 |
    | V | XO | 18.271 | 242.5 | 4.49 | 0.000 | 0.000 | 0.262 | 0.262 |
    | V | X2O3 | 101.256 | 222.3 | 4.34 | 0.000 | 0.000 | 0.310 | 0.310 |
    | V | XO2 | 26.493 | 263.5 | 4.35 | 0.000 | 0.000 | 0.320 | 0.320 |
    | V | X2O5 | 119.629 | 231.6 | 4.41 | 0.006 | 0.003 | 0.257 | 0.261 |
    | V | XO3 | 50.150 | 182.5 | 4.40 | 0.000 | 0.000 | 0.181 | 0.181 |
    | W | X2O | 41.744 | 212.5 | 4.12 | 0.000 | 0.000 | 0.095 | 0.095 |
    | W | XO | 22.192 | 247.8 | 4.53 | 0.000 | 0.000 | 0.193 | 0.193 |
    | W | X2O3 | 113.948 | 266.1 | 4.52 | 0.000 | 0.000 | 0.281 | 0.281 |
    | W | XO2 | 30.060 | 296.8 | 4.46 | 0.000 | 0.000 | 0.282 | 0.282 |
    | W | X2O5 | 125.171 | 305.0 | 4.53 | 0.000 | 0.000 | 0.313 | 0.313 |
    | W | XO3 | 55.854 | 232.9 | 4.52 | 0.000 | 0.000 | 0.347 | 0.347 |
    | Y | X2O | 56.008 | 71.5 | 4.35 | 0.000 | 0.000 | 0.036 | 0.036 |
    | Y | XO | 28.023 | 137.9 | 4.93 | 0.000 | 0.000 | 0.114 | 0.114 |
    | Y | X2O3 | 152.287 | 133.6 | 4.12 | 0.000 | 0.000 | 0.159 | 0.159 |
    | Y | XO2 | 40.130 | 140.5 | 4.21 | 0.000 | 0.000 | 0.153 | 0.153 |
    | Y | X2O5 | 164.670 | 143.5 | 4.27 | 0.000 | 0.000 | 0.176 | 0.176 |
    | Y | XO3 | 88.832 | 55.3 | 2.55 | 0.000 | 0.000 | 0.103 | 0.103 |
    | Zn | X2O | 40.590 | 92.0 | 4.75 | 0.000 | 0.000 | 0.225 | 0.225 |
    | Zn | XO | 20.290 | 154.9 | 4.71 | 0.000 | 0.000 | 0.334 | 0.334 |
    | Zn | X2O3 | 112.946 | 132.5 | 4.93 | 0.000 | 0.000 | 0.277 | 0.277 |
    | Zn | XO2 | 30.339 | 141.2 | 4.74 | 0.000 | 0.000 | 0.188 | 0.188 |
    | Zn | X2O5 | 136.991 | 133.3 | 4.58 | 0.000 | 0.000 | 0.036 | 0.036 |
    | Zn | XO3 | 56.730 | 80.2 | 4.65 | 0.000 | 0.000 | 0.322 | 0.322 |
    | Zr | X2O | 48.084 | 122.4 | 4.28 | 0.000 | 0.000 | 0.008 | 0.008 |
    | Zr | XO | 24.271 | 195.6 | 4.72 | 0.000 | 0.000 | 0.057 | 0.057 |
    | Zr | X2O3 | 130.092 | 197.4 | 4.25 | 0.000 | 0.000 | 0.138 | 0.138 |
    | Zr | XO2 | 33.419 | 236.4 | 4.22 | 0.000 | 0.000 | 0.163 | 0.163 |
    | Zr | X2O5 | 143.744 | 214.8 | 4.25 | 0.000 | 0.000 | 0.156 | 0.156 |
    | Zr | XO3 | 72.278 | 117.6 | 3.78 | 0.000 | 0.000 | 0.061 | 0.061 |

## Moments that compete

Equiatomic CrCoNi of 27 atoms expanded by 4, 8 and 12 % in volume is the hardest of the
cells of `benchmarks/dft_robustness.py` for the self-consistent field: random fcc,
SSSP 1.3 with its GBRV ultrasoft files at 45 and 360 Ry, Gaussian smearing of 0.1 eV.
From the ferromagnetic start and from the one with chromium reversed (cobalt 2, nickel 1,
chromium ±2 Bohr magnetons), neither MDAPY, with either preconditioner, nor `pw.x`
7.6, with its default or its local Thomas–Fermi mixing, converges in 100 steps. With
`relax_moments=True` and `preconditioner="ldos"`, 100 steps for each field, and from
random starts too, the moments of chromium of random sign:

| | 4 % | 8 % | 12 % |
|---|---:|---:|---:|
| results from the two starts of the set | 2 of 2 | 2 of 2 | 2 of 2 |
| results from random starts | 4 of 4 | 12 of 12 | 16 of 16 |
| random starts that reach the lowest state found | 3 | 1 | 1 |
| one random start above the lowest state found, on average (meV/atom) | 0.17 | 2.9 | 7.6 |
| the lowest of eight random starts above it, on average (meV/atom) | 0 | 0.2 | 1.4 |
| self-consistent states found by the 140 runs of every mixing that converged (meV/atom) | 4 within 0.74 | 12 within 7.9 | 24 within 16.4 |

- **A result from every start.** Of the 38 results 8 converged in the first field, 24
  are free fields after the relaxation and 6 the last held field, its fields below 0.002
  eV per Bohr magneton and the free field wandering near it. Where both converge, the
  held field less its constraint and the free field agree to 1e-6 eV per atom.
- **Not the lowest state.** The frustrated moments of chromium give these cells many
  collinear self-consistent states a few meV per atom apart, the more the larger the
  volume, and the field ends in one near its start. Other mixings found no lower state
  than the lowest of the random starts. Labels of such cells therefore take the lowest
  of several starts: of eight, on average 0.2 and 1.4 meV per atom above the lowest
  found, at 8 and 12 %.
- **Time.** A random start took 12 to 29 minutes on a GH200, the median of each volume.

!!! quote "Please cite"
    The protocol and the all-electron data: [Bosoni et al. (2024)](../reference/references.md#bosoni2024);
    the pseudopotentials: [van Setten et al. (2018)](../reference/references.md#vansetten2018).

## A fixed total moment

With [`total_magnetization`](fixed-moment.md) each spin holds its own number of electrons
at its own Fermi level. The tests check, each time they run, on the same grids as
`pw.x` 7.6 with `tot_magnetization` where it is the reference (hartree, bohr):

| What | Against | Agreement |
|---|---|---|
| the electrons of each spin, four smearings | (N ± M) / 2 | 1e-12 |
| half the difference of the levels of bcc iron at 1.5, 2.0 and 2.5 Bohr magnetons, Gaussian and Fermi–Dirac | dF/dM by differences of its own energy, extrapolated | 6e-11 to 5e-10 hartree per Bohr magneton |
| the same with an ultrasoft pseudopotential, DFT+U, r2SCAN, Methfessel–Paxton and Marzari–Vanderbilt | the same | 4e-9 |
| the same with PAW | the same | 4e-10 with the local density, 8e-8 with PBE |
| held at the moment of the free field | the free field | energy 4e-14, the two levels the free one to 1e-8 |
| two atoms of iron held at 4.4 Bohr magnetons | differences of its own energy | forces 2e-10 hartree/bohr, dE/dε 1e-7 |
| without `total_magnetization` | the same computation before the option existed | every array equal bit for bit, eight kinds of field |
| bcc iron, sheared, norm-conserving, at 1.5, 2.0 and 2.5 | `pw.x` | energy 2e-8, levels 1e-7, bands 4e-7, stress 1e-7 of 0.045 |
| the same with PAW | `pw.x` | energy 1.4e-8, levels 4e-8, bands 1e-7, stress 3e-9 on the diagonal, 7e-7 of 0.06 in the shears |
| triplet O<sub>2</sub> in a box, with a smearing and with whole bands | `pw.x` | energy 4e-7 per atom, bands 8e-6, forces 3e-6 of 0.01, stress 6e-8; as with the moment free |
| O<sub>2</sub> held at zero | `pw.x` | energy 9e-9 per atom, levels 3e-9, forces 3e-8, stress 6e-10 |
| neutral substitutional nitrogen in diamond held at 1 Bohr magneton, 64 atoms at Γ | `pw.x` | energy 1e-12 per atom, bands 4e-8, forces 7e-8 of 0.05, stress 1e-9 |
| the same in the cell of 8 atoms, 2 × 2 × 2 k-points | `pw.x` | energy 2e-9 per atom, bands 5e-7, forces 4e-8, stress 1.4e-9 |
| iron of PAW held at 2 Bohr magnetons on two pools and on a band group of three processes | one process | energy 1e-10, levels and forces within 1e-8 |

- **The levels are the derivatives.** dF/dM = (μ↑ − μ↓) / 2 holds to the digits the
  differences give. With PAW and PBE it holds to 1e-5 of its value: the one-center
  potentials of a gradient correction on the radial grids are not the derivative of the
  one-center energy to the last digits, with or without a fixed moment, and with the local
  density, exact there, the two agree. The stress of PAW with PBE lies within 1.5e-7
  hartree/bohr³ of the differences of the energy for the same reason, and within 3e-9 with
  the local density.
- **pw.x.** Its spin-polarized PBE takes a rounded constant in the correlation, which
  the comparison of the energies takes out; it moves the stress by 3e-9. In the shears of
  the stress of PAW the two programs part by up to 7e-7 hartree/bohr³ at a fixed moment
  and 8e-8 with the moment free, where the differences of MDAPY's energy lie within 9e-8
  of MDAPY's stress. The triplet of oxygen differs by the same 4e-7 hartree per atom with
  the moment free: the two programs treat the density of a single spin far from the
  molecule differently.
- **Zero moment.** A moment of zero is two spins of as many electrons each, as every
  other moment and as `pw.x` runs it. In a crystal its energy is that of the computation
  without spin (silicon: equal to 1e-15 hartree); around a molecule the two differ in the
  gradient corrections of the thin density, which the computation without spin leaves
  out below a higher density: 2e-4 hartree for O<sub>2</sub> in a box of 5 Å with PBE,
  1e-14 with the local density.
- **Gaps.** Where a spin has a gap, any level inside it holds the electrons, and the two
  programs give different ones (oxygen and nitrogen in diamond with a narrow smearing);
  the tests check there that the level lies in the gap. With whole bands both give the
  highest filled band of each spin.

## Spin spirals

A [spin spiral](spin-spirals.md) of a wave vector **q** that is a fraction 1/M of a
reciprocal lattice vector describes the same crystal as the supercell M times as long
with its moments turned by hand, which MDAPY computes without a spiral. The tests run
both on the same grid and density cutoff, norm-conserving iron (PseudoDojo), and
check, each time they run:

| Spiral | Against | Agreement |
|---|---|---|
| its Hamiltonian at several k | the dense matrix of NumPy | 1e-10 hartree |
| its bands, **q** = **b**₃/2 and **b**₃/3 | those of the supercell, unfolded | 1e-9 hartree |
| moments along z, one atom | plain spinors on the mesh moved by **q**/2 | energy 1e-14 hartree, dE/dε 2e-9 |
| flat, **q** = **b**₃/3, two atoms of iron, one off its site; LDA and PBE | the supercell three times as long | energy 2e-12 hartree per cell; forces 1e-7 hartree/bohr and dE/dε 2e-7 at the tolerances of the test, 5e-9 and 3e-9 converged further |
| flat, **q** = **b**₃/2, one atom | the collinear antiferromagnet of the cell twice as long | energy 6e-14 hartree, dE/dε 5e-9 |
| flat, **q** = 0.137 **b**₃, two atoms, PBE | central differences of its own energy | forces 7e-8 hartree/bohr, dE/dε 1.1e-7 |
| the same | the spiral of −**q** with its moments mirrored | energy 2e-13 hartree, forces 1e-14 hartree/bohr, dE/dε 1e-13 |
| flat, **k** and −**k** as one | the whole mesh of k-points | energy 1e-13 hartree, forces 7e-13 hartree/bohr, dE/dε 2e-12; `exchange` 5e-10 meV |

The energy of a spiral and of its supercell agree to the last digits once the supercell
takes the density cutoff of the spiral, about (√(8 E<sub>cut</sub>) + |**q**|)²/2,
instead of its own 4 E<sub>cut</sub>: the cores of the pseudopotentials, cut on the
smaller sphere, differ by 8e-5 hartree. The forces and the stress are of first order in
what the field lacks of convergence, and the moments of a supercell turn slowly towards
the spiral: at an energy tolerance of 1e-12 hartree they differ by 1e-7, at 1e-14, in
four times the steps of the supercell, by 5e-9. Of PBE the gradients of the
magnetization in the frame that turns are those of the crystal turned into it, and the
energy of the spiral is that of its supercell to 1e-13 hartree.

## Hot electrons

[Electrons at a temperature of their own](hot-electrons.md) are checked in three
parts: the integrals over a density of states against closed forms and against the
tables of [Lin et al. (2008b)](../reference/references.md#lin2008b) on the densities of
states that the authors distribute with them; the calculator against its own
derivatives and identities; and the two together against the same tables. The tests
download the files of the authors when they run and check, each time:

| What | Against | Agreement |
|---|---|---|
| the heat capacity and the chemical potential of free electrons | Sommerfeld's expansion at 1000 and 3000 K; the classical gas with its first quantum correction at 10⁶ K | 2e-4 and 2e-3; 0.5 % and 1e-3 k<sub>B</sub>T |
| the coupling integral of free electrons, of a flat density of states and of one with a step | their closed forms | 1e-5, 1e-8 and 1e-4 |
| the coupling over that at 300 K, on the densities of states of the authors: aluminum, copper, nickel | their tables up to 25 000, 20 000 and 15 000 K | 0.5 % |
| the heat capacity on the same | their tables, per volume: the volume of an atom they imply | constant within 1.5 %, the volume of the lattice constant within 0.5 % |
| the force on an atom off its site, k<sub>B</sub>T of 2 and 5 eV, aluminum and silicon, LDA | central differences of the free energy | 2e-5 eV/Å of 0.36 eV/Å; 3e-6 eV/Å in silicon |
| the pressure of the same, 16.476 and 77.445 GPa in aluminum, −0.649 and 21.742 GPa in silicon | central differences by a strain of 0.2 % with the same plane waves | 0.001 GPa |
| four atoms of aluminum moving for 60 steps of 2 fs with their electrons at 2 eV | the free energy and the kinetic energy kept | within 1.8 meV, while −TS changes by 111 meV |
| the free energy of an `electron_temperature` | that of `smearing="fermi-dirac"` with `sigma` of k<sub>B</sub>T and the same bands | 1e-7 eV |
| the heat capacity of aluminum from the energies of the fields, 1 to 4.5 eV | that from their entropies | 5e-6 at 1 eV, 1e-4 at 4.5 eV |
| the heat capacity and the pressure of aluminum at 2 eV with at most 1e-5 in the highest band, 12 bands | with at most 1e-7, 18 bands | 3e-5 and 3e-6 |
| the self-consistent heat capacity of aluminum at 3000 and 6000 K | that of the density of states of the ground state | 2.8 % and 0.4 % |
| the heat capacity of the density of states of MDAPY (PBE), aluminum and copper at 5000 to 20 000 K | the tables of the authors (VASP, PW91) | aluminum 1.6 %; copper 10 % at 5000 K, 1 % at 10 000 and 20 000 K |

The coupling of the tables is given over its value at 300 K, which takes the density
of states at the Fermi level itself. That of aluminum the authors distribute has 0.33
states per eV there, in a dip 0.3 eV wide, and their coupling rises by 42 % from 300 K
to 5000 K. The density of states of MDAPY has such a dip on a mesh of 16 wave vectors
along each reciprocal lattice vector, where its coupling rises by 38 %; on meshes of
24, 32 and 48 it has 0.38 to 0.39 states per eV and the coupling rises by 5 to 7 %.
The tables of MDAPY and of the authors therefore differ at low temperatures by what a
mesh leaves of the density of states at the Fermi level, and from 5000 K upward, where
the occupations average over it, they agree: at 10 000 and 20 000 K the coupling of aluminum over
that at 5000 K is 1.010 and 1.025, against 1.035 and 1.056 in the tables. The default mesh of `hot_electrons`
is finer than any of these, 54 wave vectors for aluminum. Of copper the coupling rises
steeply once the d band is reached, as exp(−Δ/k<sub>B</sub>T) of the depth Δ of its
edge below the Fermi level, so that 0.1 eV of difference between two calculations of
the bands is a quarter of the coupling at 5000 K: from 5000 to 10 000 K it rises 1.95 times in MDAPY
and 2.52 times in the tables, from 10 000 to 20 000 K 1.12 and 1.22 times.

Nickel loses its moment: 0.69 Bohr magnetons at 1500 K and none at 12 000 K, with the
heat capacity from the energies and that from the entropies within 1e-4 at both. The calculator's forces and stress at an electron
temperature are those of every smearing, checked with the rest of the calculator
[against Quantum ESPRESSO](#the-calculator-against-quantum-espresso); what this
section adds is that they remain the derivatives of the free energy with tens of bands
partly filled.

The free gas of the [electrons above the bands](hot-electrons.md#electrons-above-the-bands),
in tests:

| What | Against | Agreement |
|---|---|---|
| the free energy and −TS of the free electrons above the lowest 90 and 160 levels of a box | the sums over its plane waves on a mesh of k-points | 3 % of them |
| −TS and the pressure of the gas | differences of its free energy by the temperature and the volume | 1e-6 |
| two equal spins; spinors | the gas without spin | the last bit; 1e-9 |
| energy and pressure at 20 eV, carbon at 8.5 g/cm³, aluminum at 5.4 and copper at 17.9 | bands to an occupation of 1e-7 | 30 meV per atom and 0.05 %, and less than a fifth of what is left without the gas |

By hand, at 20 eV: the forces on an atom and the pressure of carbon at 3.515 and 8.5 g/cm³ and of aluminum against
differences of the whole free energy, within 0.002 eV/Å and 0.014 %; with 2 × 2 × 2 k-points and moments fixed at 4 and 8 the electrons above
1e-4 against bands to 1e-7, within 14 meV per atom and 0.014 %; without a moment the free energy with spin is that without, 3e-9 eV.

## Exchange and correlation of hot electrons

The [free energies of exchange and correlation](functionals.md#free-energies-for-hot-electrons)
are checked at points, in the field, against another code and against published pressures.

*At points*, over r<sub>s</sub>, T over the Fermi temperature and the polarization:

| What | Against | Agreement |
|---|---|---|
| `"lda_gdsmfb"` | the program that the authors distribute | 1.1e-15 |
| the same without spin and fully polarized | libxc, whose constants of the exchange have other digits | 2e-7 |
| `"kdt16"` | the published equations with Fermi–Dirac integrals done numerically, in place of the fits that the functional takes | 6e-4 |
| `"kdt16"` of cold electrons | PBE with the uniform gas of `"kdt16"` in its correlation | 1e-11 hartree |
| the potentials and the derivative by T, both functionals | central differences | 1e-6 and 1e-7 |

Between no and full polarization libxc 7.0 is up to 0.34 % away from the program of the authors: it
interpolates with constants of [Karasiev et al. (2014)](../reference/references.md#karasiev2014) in place of
those of [Groth et al. (2017)](../reference/references.md#groth2017). MDAPY follows the paper.

Negative densities, which Fourier series leave in a vacuum, take the free energy of the opposite ones
with its sign, as in the functionals of cold electrons and with their one cut. Where the densities of the two spins have
opposite signs, energy and potentials go on from those of one spin alone without a step.

*In the field*, two atoms of aluminum off their sites, −TS against T dF/dT at fixed volume:

| Functional | k<sub>B</sub>T (eV) | `entropy_term` (eV) | T dF/dT (eV) | of exchange and correlation (eV) |
|---|---|---|---|---|
| `"lda_gdsmfb"` | 0.5 | −0.819652 | −0.819645 | −0.002866 |
| | 4 | −34.587212 | −34.586960 | +2.720614 |
| `"kdt16"` | 0.5 | −0.853911 | −0.853903 | −0.038320 |
| | 4 | −34.336211 | −34.335995 | +2.967157 |

The forces agree with differences of the free energy within 4e-5 eV/Å, and the trace of the virial, 0.6 to 31 eV, with
those of strained cells within 1.1 meV. Ferromagnetic bcc iron at 3000 K, `"lda_gdsmfb"`: −TS is T dF/dT within the 0.2 % of the test,
spinors along an axis give the energy of collinear spins within 2e-6 eV, and mixed precision that of
double precision within 1e-6 eV.

*Against [ABACUS](https://abacus.ustc.edu.cn) 3.10.1* with libxc 7.0, the same pseudopotential, 40 and 160 Ry, FFT grid,
3 × 3 × 3 k-points and 44 bands, the same two atoms:

| | MDAPY | ABACUS |
|---|---|---|
| `"lda_gdsmfb"`, 2 eV: F (eV) | −131.205955 | −131.205894 |
| pressure (GPa) | 16.5743 | 16.5749 |
| a force component (eV/Å) | −0.246388 | −0.246390 |
| −TS of the occupations (eV) | −10.506518 | −10.506529 |
| `"lda_gdsmfb"`, 0.5 eV: F (eV) | −126.080742 | −126.080674 |
| pressure (GPa) | 1.5585 | 1.5591 |
| `"lda_pw"`, 2 eV: F (eV) | −131.324875 | −131.324812 |
| pressure (GPa) | 17.1596 | 17.1602 |

The difference, 61 to 68 μeV per cell, is there with the functional of cold electrons too. ABACUS does
not give the entropy of exchange and correlation.

*Against published pressures.* fcc aluminum at 3.0 g/cm³, 800 eV, 12 × 12 × 12 k-points (1000 eV and 16 × 16 × 16
move the pressure by 0.013 GPa at 10 000 K and below 0.001 GPa at 100 000 K), with two
pseudopotentials made with PBE. The change of the pressure that the temperature in the functional makes, in GPa,
and that of [Karasiev et al. (2018)](../reference/references.md#karasiev2018), read off the file of their figure:

| T (K) | LDA, norm-conserving | LDA, ultrasoft | LDA, published | GGA, norm-conserving | GGA, ultrasoft | GGA, published |
|---|---|---|---|---|---|---|
| 10 000 | 0.31 | | 0.53 | 0.58 | | 0.55 |
| 20 000 | −0.08 | −0.06 | 0.11 | 0.43 | 0.19 | 0.22 |
| 30 000 | −1.56 | | −1.72 | −1.25 | | −1.58 |
| 50 000 | −5.56 | −5.50 | −6.06 | −6.48 | −7.11 | −7.21 |
| 70 000 | −9.02 | −8.96 | −9.37 | −11.05 | −12.14 | −12.37 |
| 100 000 | −12.32 | −12.29 | −12.48 | −15.69 | −17.55 | −17.92 |

LDA is `"lda_gdsmfb"` less `"lda_pw"`, and GGA `"kdt16"` less `"pbe"`. The published ones are with PAW, and the
LDA is another fit of the uniform gas ([Karasiev et al. 2014](../reference/references.md#karasiev2014), corrected). The
ultrasoft pseudopotential, GBRV's, gives the published change of the GGA to about 2 % from 50 000 K on; the norm-conserving one, PseudoDojo's, a
change 10 to 12 % smaller, 1 % of the pressure itself. In LDA the two agree within 0.06 GPa. The change that a
GGA makes thus depends on the pseudopotential, more than that of an LDA.

## The Hugoniot of a shock

[Shocks and warm dense matter](warm-dense-matter.md) rest on the internal energy of hot
electrons, on dynamics that use it, and on
[`shock_hugoniot`](../properties/shock-hugoniot.md). The tests check, each time:

| What | Against | Agreement |
|---|---|---|
| the conserved quantity of [`"nphug"`](../simulation/hugoniostat.md) with electrons whose free energy is a closed form of the volume and of T, 6.2 eV of heat exchanged | a constant | drifts by 0.011, 0.0025 and 0.0008 eV at steps of 4, 2 and 1 fs, by a factor of 4.5 and 3.0 for half the step |
| the mean temperature of the same run | the one where the internal energy is on the Hugoniot | 5 K; with the free energy in its place it would be 604 K away |
| the states of `shock_hugoniot` on series drawn from a closed equation of state | the root of that equation | within the errors given: over many draws the deviations over the errors have a standard deviation of 1.04 in the temperature and 1.03 in the pressure |

The entropy term itself is a derivative of the free energy, −TS = T dF/dT at fixed volume.
Eight atoms of carbon off their sites, 1000 eV, central differences in T:

| T (K) | `entropy_term` (eV) | T dF/dT (eV) | bands |
|---|---|---|---|
| 10 000 | −0.38810 | −0.38817 | 28 |
| 20 000 | −4.01258 | −4.01321 | 33 |
| 50 000 | −55.81123 | −55.81128 | 57 |

Copper with an EAM potential, the [example of the page](../properties/shock-hugoniot.md), from 19
to 87 GPa: `shock_hugoniot` on two runs of 20 ps at each volume, against the mean of three
runs of 120 ps with `"nphug"` at the pressures it found. The temperatures differ by 1.1, 1.7,
1.0 and 0.3 K, with errors of 0.8, 1.0, 1.5 and 2.6 K of both together, and the volumes by at most 1e-4.

**Overlapping cores.** Two pseudopotentials of carbon with four electrons, PBE, against one with all six and
a core radius of 0.7 bohr, made for this with [ONCVPSP](https://github.com/oncvpsp/oncvpsp) and
converged at 10 000 eV (0.01 GPa from 12 000 eV): the norm-conserving one of PseudoDojo (NC, radius 1.31 bohr,
2500 eV) and `C.pbe-n-kjpaw_psl.1.0.0` (PAW, 1.58 bohr, 1600 eV). Cold diamond, 6 × 6 × 6 k-points,
the energy from that at 3.515 g/cm³:

| Density (g/cm³) | P, six electrons (GPa) | NC | PAW | E, six electrons (eV per atom) | NC | PAW |
|---|---|---|---|---|---|---|
| 3.515 | 2.91 | −1.03 | −0.81 | 0 | 0 | 0 |
| 4.174 | 106.70 | −1.67 | −0.73 | 0.270 | −0.007 | −0.004 |
| 5.000 | 295.06 | −2.52 | +0.05 | 1.205 | −0.017 | −0.006 |
| 6.458 | 785.54 | −4.87 | +3.32 | 4.032 | −0.037 | +0.001 |
| 7.500 | 1257.96 | −6.99 | +8.39 | 6.715 | −0.054 | +0.015 |
| 8.500 | 1803.81 | −7.18 | +18.99 | 9.668 | −0.067 | +0.041 |
| 10.333 | 3040.25 | −8.42 | +51.51 | 15.789 | −0.088 | +0.125 |

Eight atoms off their sites by 0.08 and 0.14 Å in each direction, electrons at 10 000 K, 3 × 3 × 3
k-points; the errors of the forces are root mean squares over that of the forces:

| Density (g/cm³) | Closest pair (Å) | Overlap, NC | Forces | Pressure | Overlap, PAW | Forces | Pressure |
|---|---|---|---|---|---|---|---|
| 4.174 | 1.317 | 0.05 | 0.2 % | −1.2 % | 0.21 | 0.2 % | −0.5 % |
| 4.174 | 1.149 | 0.17 | 0.3 % | −0.7 % | 0.31 | 0.5 % | −0.1 % |
| 6.458 | 1.095 | 0.21 | 0.5 % | −0.5 % | 0.35 | 1.1 % | +0.6 % |
| 8.500 | 0.944 | 0.32 | 0.8 % | −0.2 % | 0.44 | 2.8 % | +1.6 % |
| 8.500 | 0.941 | 0.32 | 0.5 % | −0.3 % | 0.44 | 2.5 % | +1.4 % |
| 6.458 | 0.864 | 0.38 | 0.8 % | −0.6 % | 0.48 | 2.7 % | +1.3 % |

**Shocked diamond.** 64 atoms of carbon, PBE, the norm-conserving pseudopotential of PseudoDojo, 1000 eV, Γ,
Langevin dynamics of 3000 steps of 0.5 fs (0.25 fs above 20 000 K), the first 500 left out, the electrons at the
temperature of the thermostat. On 26 frames of each run the energy and the pressure were computed again with
2 × 2 × 2 k-points and with 1600 eV, and the mean differences added. E₀ is the energy at 3.515 g/cm³ with the
vibrations at 300 K, 0.186 eV per atom, P₀ zero. Three temperatures at each density, their parabola within 40 K of the line:

| Density (g/cm³) | T (K) | P (GPa) | U<sub>s</sub> (km/s) | u<sub>p</sub> (km/s) |
|---|---|---|---|---|
| 5.5, diamond | 4570 ± 60 | 471.5 ± 0.2 | 19.28 | 6.96 |
| 7.5, liquid | 16 750 ± 80 | 1365.9 ± 2.2 | 27.04 ± 0.02 | 14.37 |
| 8.0, liquid | 31 830 ± 90 | 1827.9 ± 7.7 | 30.46 ± 0.06 | 17.07 |
| 8.5, liquid | 50 830 ± 80 | 2418.5 ± 4.6 | 34.25 ± 0.03 | 20.09 |

These errors are of the length of the runs. At 5.5 g/cm³ two of the three runs are only 16 and 18 correlation times
long, and theirs may be larger. What else moves the states:

| | 5.5 | 7.5 | 8.0 | 8.5 g/cm³ |
|---|---|---|---|---|
| the frames of Γ weighted as 2 × 2 × 2 would | +25 K, +0.2 GPa | −150 K, −6 GPa | +10 K, −4 GPa | 0 K, −1 GPa |
| the errors of the pseudopotential on cold diamond, above | −40 K, +3 GPa | +130 K, +9 GPa | +200 K, +12 GPa | +240 K, +14 GPa |
| E₀ without vibrations | −850 K, −6 GPa | −1370 K, −19 GPa | −1490 K, −25 GPa | −1350 K, −27 GPa |

Not checked are larger cells and longer runs. In the runs at 50 000 and 56 000 K the closest atoms overlap by up to 0.44 and 0.50,
beyond the 0.38 to which the pseudopotential was measured.

*Against measurements.* [Gregor et al. (2017)](../reference/references.md#gregor2017), diamond along ⟨110⟩, the table of the paper:

| u<sub>p</sub> (km/s) | U<sub>s</sub> (km/s) | P (GPa) | Density (g/cm³) |
|---|---|---|---|
| 15.98 ± 0.16 | 28.47 ± 0.10 | 1600 ± 16 | 8.02 ± 0.11 |
| 16.85 ± 0.16 | 29.56 ± 0.10 | 1751 ± 17 | 8.17 ± 0.12 |
| 20.00 ± 0.16 | 33.84 ± 0.06 | 2379 ± 19 | 8.59 ± 0.10 |
| 20.16 ± 0.15 | 34.07 ± 0.06 | 2415 ± 18 | 8.61 ± 0.10 |

On the line between the neighboring measurements, U<sub>s</sub> of MDAPY is 2.0 % higher at u<sub>p</sub> = 17.07 km/s, about
2.5 of the measured errors, and 0.8 % higher at 20.09 km/s, about one. The calculated Hugoniot is the stiffer one.

*Against FPEOS*, the tables of [Militzer et al. (2021)](../reference/references.md#militzer2021), made with DFT molecular dynamics
at these temperatures; energies per atom from diamond at rest without vibrations:

| Density (g/cm³), T (K) | P, FPEOS (GPa) | P, MDAPY | E, FPEOS (eV) | E, MDAPY |
|---|---|---|---|---|
| 6.46, 10 000 | 819.7 | 848.9 ± 1.6 | 8.36 | 8.74 |
| 8.50, 10 000 | 1715.3 | 1768.0 ± 1.7 | 13.31 | 13.85 |
| 8.50, 50 000 | 2398.3 | 2402.1 ± 4.8 | 25.36 | 25.02 |

The pressures at 10 000 K are 3 to 4 % higher here. The tables do not say whether carbon was computed with LDA or
PBE. On the same frames LDA is 9 to 10 GPa lower than PBE, a third of the difference at 6.46 g/cm³ and a fifth
at 8.50. The rest is not explained, nor is the energy between 10 000 and 50 000 K, 12.0 eV there and 11.2 eV here. A line
between their points at 10 000 and 50 000 K crosses the Hugoniot of 8.50 g/cm³ at 46 200 K and 2334 GPa, with their own E₀.

*Where it melts.* At 6.46 g/cm³ there is no state of one phase. The energy less that of the Hugoniot is −1.04 eV per atom at 7000 K and
−0.14 ± 0.05 eV at 10 000 K in the solid, which melted by itself at 11 000 K, and +1.22 and +1.70 eV in the liquid
at 8000 and 10 000 K. The equilibrium state is a mixture of the two if diamond melts there below about 10 000 K.
MDAPY's runs do not give the melting temperature. [Eggert et al. (2010)](../reference/references.md#eggert2010) measured the melting on
the Hugoniot from 650 ± 60 GPa and 9000 ± 800 K to 1090 ± 50 GPa and 8400 ± 800 K; the runs at this density are at 830 to 870 GPa, between the two.
The atoms of every run called liquid moved apart without end, and those of every solid but the one that melted stayed at their sites.

## Electronic stopping

The electrons in real time of [`electronic_stopping`](electronic-stopping.md) are
checked against what is known without another program, in the tests, each time they
run:

| What | Against | Agreement |
|---|---|---|
| a step of a fixed Hamiltonian, local potential and projectors of l from 0 to 3, forwards and backwards | the exponential of its dense matrix in NumPy | 2e-11 of the bands |
| four atoms of aluminum and one of hydrogen in their ground state, 40 steps of 4.8 as | the energy, the density and the bands of the self-consistent field | 5e-10 hartree; 4e-10 of the density |
| the same after the hydrogen is moved by 0.15 bohr at once, all atoms at rest for 0.6 fs, 0.059 hartree above the ground state | the energy kept | 5e-4 hartree with steps of 2.4 and 4.8 as, 7e-6 with one correction |
| the hydrogen moving at 0.95 atomic units for 30 steps and back in time | the first energy and bands | 1.5e-7 hartree with one correction, 6e-10 with three, 2e-5 without |
| the error of the step, path of 6.9 bohr | steps of 0.006 Å | falls as the square of the step: 0.7, 0.17 and 0.04 % of the energy gained with steps of 0.1, 0.05 and 0.025 Å |
| the work of the hydrogen on the same path, 1.86 hartree | the energy gained | 0.19, 0.07 and 0.02 % apart with steps of 0.1, 0.05 and 0.025 Å |
| a hydrogen atom that carries its electron along at 1 atomic unit | the atom at rest and v²/2 (Galilei) | 1.7e-4 hartree of 0.5 with the plane waves of 25 hartree, 3.8e-5 at 0.23 atomic units; 5.4e-4 without the phase of the motion in the projectors |
| two hydrogen atoms pulled from 1.6 to 2 bohr at 0.08, 0.04, 0.02 and 0.01 atomic units | the energy of the ground state where they are | a rest of 0.9 to 1.3 v² hartree: 9e-5 hartree of 0.017 at the slowest |
| a run stopped and gone on | the run | 4e-12 of the bands |

The step of a real run, 32 atoms of aluminum and one of hydrogen along the middle of a
[100] channel, 8.1 Å, (2×2×2) k-points, LDA; the stopping power in eV/Å from the
energy gained and from the work of the hydrogen
([how it is defined](electronic-stopping.md#how-it-is-computed)):

| Speed (atomic units) | step 0.1 Å | 0.05 Å | 0.025 Å | 0.0125 Å |
|---|---|---|---|---|
| 0.5 | | 5.7340, 5.7441 | 5.7404, 5.7428 | 5.7419, 5.7425 |
| 1 | 12.235, 12.302 | 12.2834, 12.3022 | 12.2959, 12.3009 | 12.2990, 12.3003 |
| 2 | 11.3219, 11.3655 | 11.3532, 11.3654 | 11.3623, 11.3657 | 11.3649, 11.3658 |

The two approach each other with the square of the step, to 0.01 %. The value from the
force hardly moves; what the step changes is the energy, by 0.1 % at the default 0.05 Å.

### Hydrogen in aluminum { #hydrogen-in-aluminium }

[Schleife et al. (2015)](../reference/references.md#schleife2015) computed the same with
`Qbox`: 256 atoms of aluminum (a = 4.05 Å), Γ, plane waves to 25 hartree, LDA,
the [100] channel. In the same cell with the same cutoff, but the pseudopotentials of
PseudoDojo, MDAPY gives (hartree/bohr):

| Speed (atomic units) | 0.5 | 0.75 | 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|---|
| published, 3 electrons per Al | 0.1139 | 0.1775 | 0.2285 | 0.2463 | 0.2062 | 0.1252 |
| MDAPY | 0.1134 | 0.1753 | 0.2396 | 0.2574 | 0.2148 | 0.1291 |
| difference | −0.4 % | −1.2 % | +4.9 % | +4.5 % | +4.2 % | +3.1 % |

The published values are read from the vector graphics of the paper, to 0.0002: the
integral of the curve of its Fig. 1 over the two lattice constants that the paper
averages gives 0.2284 at 1 and 0.2061 at 2, as its Fig. 3 does. Averaging the runs of
MDAPY over the same two lattice constants gives 0.2398 at 1, not less. Where the difference at 1
atomic unit comes from, in the cell of 32 atoms unless said:

| Changed | Stopping at 1 (hartree/bohr) | Change |
|---|---|---|
| nothing: (2×2×2) k-points, 25 hartree, PseudoDojo, LDA | 0.2389 | |
| the cell of 256 atoms, Γ | 0.2396 | +0.3 % |
| (3×3×3), (4×4×4) k-points | 0.2391, 0.2371 | +0.1, −0.7 % |
| plane waves to 37 hartree | 0.2392 | +0.1 % |
| aluminum of 3 electrons by von Barth and Car | 0.2344 | −1.9 % |
| aluminum of 11 electrons instead of 3, both with PBE (SG15, 51 hartree) | 0.2377 for 0.2410 | −1.4 % |
| hydrogen by von Barth and Car, by Hartwigsen, Goedecker and Hutter (66 hartree) | 0.2364, 0.2399 | −1.0, +0.4 % |
| PBE (functional and pseudopotentials) | 0.2410 | +0.9 % |

The pseudopotentials are the largest of them. The 256 atoms with both of von Barth and
Car give 0.1133 at 0.5, 0.2346 at 1 and 0.2065 at 2, −0.5, +2.7 and +0.1 % from the
published values. The
paper does not give its pseudopotentials, so the remaining 2.7 % at 1 atomic unit stay
unexplained. They are of the size of the errors of the published runs: in the
[output files of the authors](https://doi.org/10.18126/uy0k-bwkq), which hold the runs
with 11 electrons per aluminum, the energy gained at 1 atomic unit is 6.681 hartree and the work of
the hydrogen 6.529, 2.3 % apart, where the two are the same quantity (0.2 % apart at 2).

Those files hold a line off the channels too, along (0.232, 0.651, 0.723) at 1 atomic
unit. On the same line from the same start MDAPY, with 3 electrons per aluminum, gives
a mean of 0.2513 hartree/bohr between 5 and 25.6 bohr, the files 0.2483. The two
part at the one close encounter, 3 bohr from the start, where the cores of the
pseudopotentials overlap.

These are lines, not an average over directions. The stopping power
[SRIM](http://www.srim.org) fits to measurements, 0.117, 0.213 and 0.237 hartree/bohr at
0.5, 1 and 2 atomic units as the paper shows it, is that of ions in all directions and is not
the value of a channel; a comparison with it needs the average over many lines with
the 2s and 2p electrons of aluminum, which has not been made here.

### Slow projectiles

In a metal the stopping power of a slow projectile is proportional to its speed, and in
an insulator it falls faster, as an electron cannot take less than the gap. The
published S/v of aluminum is 0.218 at 0.1 and 0.230 at 0.35 atomic units:

| Speed (atomic units) | 0.1 | 0.2 | 0.25 | 0.4 | 0.5 | 0.6 | 0.75 | 1 |
|---|---|---|---|---|---|---|---|---|
| S/v in aluminum, 256 atoms (hartree/bohr per atomic unit) | | | 0.219 | | 0.227 | | 0.234 | 0.240 |
| S/v in lithium fluoride, 96 atoms | 0.024 | 0.038 | | 0.124 | | 0.149 | | 0.114 |

The lithium fluoride is a test of the trend, not of the threshold: its cell and path were
not converged.

## Laser pulses

[`laser_excitation` and `kick_spectrum`](laser-pulses.md) follow the electrons as [electronic
stopping](#electronic-stopping) does, in a vector potential. The tests check, each time they run:

| What | Against | Agreement |
|---|---|---|
| the Hamiltonian at **k** in a constant **A** | that at **k** + **A**, on the plane waves both have | 1e-11 |
| the operator of the current | differences of the Hamiltonian, also at Γ | 2e-6, the tables of the projectors |
| the momentum of the electrons, and what the energy depends on the velocity of an atom | differences of the energy | 2e-7 and 1e-7 atomic units |
| 40 steps with jumps of **A** | the exponentials of the dense matrices in NumPy | 4e-8 of the bands |
| the energy that silicon gains | the work of the field on the current | 2e-4 of the gain with steps of 5 as; falls with the square of the step |
| the mesh reduced by the symmetry, for linear and circular light | the whole mesh | 2e-5 eV |
| the current after a kick of independent electrons in silicon, Γ in the mesh | the sum over the bands of [`dielectric_function`](dielectric-function.md) | 5e-3 of the largest value with 90 bands; by hand, on 8 × 8 × 8 k-points at 400 eV with 80 bands, 3e-4 of 14.67 at 0.1 eV and 3e-3 of 67 at the peak |
| silicon with moving atoms in a pulse | the work of the field, on the ions too | 1e-3 of the gain with steps of 10 as |
| slow atoms without a field | the energy of the ground state where they are | 3 % of their kinetic energy |

ABACUS 3.11.0-beta15 follows electrons in a vector potential with plane waves too. The
same pseudopotentials, cutoffs, k-points and pulses of 3 fs give, as the largest
difference of the energy during the run in hartree:

| Case | Energy gained | steps of 9.1 as | 4.5 as |
|---|---|---|---|
| silicon, PBE, linear light | 0.1585 | 5.2e-5 | 1.3e-5 |
| silicon, LDA, circular light | 0.2115 | 7.4e-6 | 1.9e-6 |
| hot aluminum, LDA, k<sub>B</sub>T = 0.05 hartree | 0.0861 | 1.0e-5 | 1.8e-6 |

The two programs step differently, and the difference falls four to six times when the step
is halved. The currents agree to 5e-5 of their largest value at the shorter step. Silicon with
moving atoms of 1 u was compared in two steps: MDAPY with a NumPy program of the same
equations, and that program with ABACUS. The largest differences of the energy are 8e-6 and
1.0e-5 hartree of 0.165 gained, with steps of 4.5 as.

## Exact exchange and RPA energies

[`rpa`](rpa.md) is compared with formulas written out in NumPy, with the electron gas and with
ABINIT 10.0.3. The largest differences that the tests find are:

| Quantity | Compared with | Difference |
|---|---|---|
| response at **q** ≠ 0, its determinant and trace, exchange; one and two spins, partly filled bands | NumPy, for random potentials in a skewed cell | 1e-11 relative |
| long waves of the response at **q** = 0 | NumPy, with the velocities from differences of the Hamiltonian | 1.4e-8 relative |
| strength of the free electrons from the sum rule | NumPy, second differences of the Hamiltonian | 1.3e-3 relative |
| exchange and correlation of electrons without a potential, on a mesh of wave vectors | NumPy, from plane waves | 2e-12 relative |
| the formulas in NumPy themselves: correlation of the uniform electron gas, r<sub>s</sub> = 1, 2 and 5 | Perdew and Wang's fit of RPA | 6e-5, 4e-6 and 2e-5 hartree per electron |
| all bands of silicon | the iterative eigensolver | 2e-11 eV |
| dielectric tensor of silicon at imaginary frequencies, without local fields | the Kramers-Kronig integral of [`dielectric_function`](dielectric-function.md) | 3e-4 relative |
| silicon with and without its symmetry | each other | 4e-7 eV |
| silicon without spin and with two equal spins, self-consistent to 1e-10 | each other | 5e-7 eV |

**ABINIT** computed silicon with the same pseudopotential, a lattice constant of 10.26 bohr, a
cutoff of 10 hartree, 200 bands and the same plane waves of the response up to 5 hartree. All
energies are in hartree per cell:

| | 2 × 2 × 2: MDAPY | ABINIT | 4 × 4 × 4: MDAPY | ABINIT |
|---|---:|---:|---:|---:|
| exact exchange | −2.188975 | −2.188975 | −2.133911 | −2.133910 |
| correlation, **q** ≠ 0 | −0.367710 | −0.367702 | −0.420921 | −0.420920 |
| correlation, **q** = 0 without its long waves | −0.039326 | −0.039326 | −0.004807 | −0.004807 |
| long waves at **q** = 0 | −0.157176 | not included | −0.007679 | not included |

The last row is the remaining difference between the two programs. At **q** = 0 the
Coulomb interaction diverges, and MDAPY adds the contribution of the dielectric tensor there, which
ABINIT leaves out of this energy. It vanishes with the mesh, so both have the same limit: with a cutoff
of 4 hartree the correlation energy is −0.5460, −0.4232, −0.4221 and −0.4225 with it on 2, 4, 6
and 8 wave vectors along each direction, and −0.3952, −0.4155, −0.4206 and −0.4219 without.
Two settings matter for such a comparison. The printed exchange energy of ABINIT is right only
with `ixc_sigma 40`; otherwise it is 999 times too large. ABINIT also chooses the plane waves of the
response by |**G**|, and MDAPY by |**q** + **G**|, so for the table MDAPY was given the plane waves of
ABINIT.

**Aluminum** was compared at three lattice constants, with 18 hartree, Fermi-Dirac smearing of
0.005 hartree and the occupations of PBE in both programs. The exchange here is the one with the product
of the occupations, which ABINIT computes, not the smaller of the two that `rpa` uses:

| | 7.45 bohr: MDAPY | ABINIT | 7.63 bohr: MDAPY | ABINIT | 7.81 bohr: MDAPY | ABINIT |
|---|---:|---:|---:|---:|---:|---:|
| exact exchange, 6 × 6 × 6 | −0.690208 | −0.690208 | −0.673145 | −0.673038 | −0.657122 | −0.657079 |
| correlation, **q** ≠ 0, 4 × 4 × 4 | −0.172668 | −0.172666 | −0.171391 | −0.171260 | −0.170204 | −0.170124 |

The differences of up to 1.3e-4 hartree come from small terms that are missing in the numbers of ABINIT.
When MDAPY leaves out the occupations below 0.005 in the exchange, the two agree to 5e-6 hartree, and
when it leaves out the pairs of bands whose occupations differ by less than 0.01 in the correlation, to
3e-7 hartree.

**The long waves of a metal** can be treated in three ways: with the strength of the free electrons
from the sum rule, as `rpa` does, with their strength from the Fermi surface, or not at all. For
aluminum with 500 eV, the cubic lattice constant in Å is, before the extrapolation to no smearing:

| mesh | smearing | sum rule | Fermi surface | left out |
|---|---:|---:|---:|---:|
| 6 × 6 × 6 | 0.15 eV | 4.0030 | 4.0037 | 4.0007 |
| 8 × 8 × 8 | 0.15 eV | 4.0027 | 4.0027 | 4.0018 |
| 10 × 10 × 10 | 0.1 eV | 4.0031 | 4.0036 | 4.0027 |

Leaving the long waves out changes the energy by 35, 15 and 7.5 meV on the three meshes. An
`encut` of 800 eV moves the lattice constant by less than 0.0001 Å.

**The 2s and 2p electrons of aluminum** explain why this is shorter than the published 4.037 Å
([Harl, Schimka and Kresse 2010](../reference/references.md#harl2010)). The same calculation was
made with a pseudopotential of SG15 that has them in the valence, with 1600 eV, a response
up to 800 eV, and the same mesh, smearing and volumes. The lattice constants in Å, extrapolated to no smearing, are:

| | 3 electrons | 11 electrons |
|---|---:|---:|
| PBE | 4.036 | 4.043 |
| exact exchange alone, 6 × 6 × 6 | 4.072 | 4.163 |
| exact exchange alone, 8 × 8 × 8 | 4.072 | 4.155 |
| exact exchange and RPA, 6 × 6 × 6 | 4.001 | 4.034 |
| published, PAW, exact exchange and RPA | 4.037 | 4.033 |

The value of PBE with 11 electrons is the same from 1100 to 1900 eV. The cutoff of the response leaves an
uncertainty of 0.19 eV in the correlation energy, but it changes by only 1 meV over the volumes:
the largest cutoff without the extrapolation gives 4.036 Å.

With 11 electrons the exchange can be divided into that of the 2s2p states, that of the valence
electrons and that between the two. If only the part between the two is exact and the rest is PBE,
the lattice constant becomes 0.005 to 0.007 Å shorter, so this part does not cause the
difference. If only the part of the valence electrons is exact, it is 4.162 and 4.155 Å on the two
meshes, which is nearly all of the change. For these rows, the field was made self-consistent on the mesh of the
exchange. Exact
exchange alone is then longer than the published 4.104 Å, and the cause of that is not known.
Silicon was not tested in this way.

The tests of `rpa` pass on an NVIDIA V100 and on an AMD MI250X.

## Quasiparticle energies with GW

[`gw`](gw.md) is compared with formulas written out in NumPy, with ABINIT 10.0.3 and with published values.
The largest differences that the tests find or allow are:

| Quantity | Compared with | Difference |
|---|---|---|
| exchange and correlation part of a state | NumPy: all poles of the response, found as eigenvalues, so that the self-energy is a plain sum; random potentials in a skewed cell, with three directions of **q** at Γ | 1e-9 and 1e-6 hartree |
| the sum over the frequencies for a model with known poles | the sum over the poles | 1e-7 hartree at the edges of the gap |
| response and screened interaction at complex frequencies, in each state | NumPy, for random potentials; one and two spins | 1e-7 relative |
| the sum over the lattice in the metric of a dielectric tensor | the integral and the sum written out | 1e-8 relative |
| solutions of the equation for the energy | a self-energy with one pole, which has three solutions | all three found |
| silicon with and without its symmetry | each other | 2e-6 eV |
| silicon without spin and with two equal spins | each other | 1e-4 eV |
| silicon as 2 atoms with a mesh of 2 and as 16 atoms with Γ alone | each other | 2e-3 eV |
| silicon at wave vectors of the mesh, computed as if the mesh did not contain them | the usual way | 2e-6 eV |
| silicon at a wave vector off the mesh, with and without the symmetry | each other | 2e-6 eV |
| random potentials, at wave vectors between those of the mesh | NumPy: all poles, as above | 1e-9 and 1e-6 hartree |
| Γ alone in real arithmetic: response, screened interaction and elements for random potentials; the energies of silicon | complex arithmetic | 1e-9 hartree, 1e-7 eV |
| silicon stretched along one axis, with a mesh of 2 × 2 × 1, and the same crystal turned in space | each other | 1e-3 eV |

**ABINIT** computed silicon by the same method, contour deformation, with the same pseudopotential, LDA, a lattice constant of
10.26 bohr, a cutoff of 10 hartree, a 4 × 4 × 4 mesh and a response up to 5 hartree. ABINIT used 380 bands
and MDAPY all bands, about 410. For this table MDAPY was given the plane waves of the response and the constant of ABINIT at
**q** = 0, and no limit of the cutoff was taken. All values are in eV:

| State | exchange: MDAPY | ABINIT | correlation: MDAPY | ABINIT |
|---|---:|---:|---:|---:|
| Γ, lowest band | −16.986 | −16.986 | 6.266 | 6.313 |
| Γ, highest occupied | −12.533 | −12.533 | 0.604 | 0.590 |
| Γ, lowest empty | −5.661 | −5.661 | −4.183 | −4.190 |
| Γ, next empty | −5.772 | −5.772 | −4.838 | −4.847 |
| X, lowest band | −15.504 | −15.504 | 4.252 | 4.269 |
| X, highest occupied | −12.939 | −12.939 | 1.703 | 1.693 |
| X, lowest empty | −5.098 | −5.098 | −3.753 | −3.759 |

The exchange-correlation potential of the valence electrons, −11.230 eV in the highest occupied state, is also the same to 0.001 eV.
The direct gap at Γ is 3.159 eV with MDAPY and 3.165 eV with ABINIT.

- *Near the gap*, 0.005 to 0.015 eV remain in the correlation part, and the cause is not known. The frequencies alone
  are not the cause, because a prototype of MDAPY and ABINIT differ by as much when both use a plasmon pole. Within the contour deformation of
  ABINIT, the number of points on the imaginary axis, 20 to 160, changes the values by 0.008 eV, and another
  kind of mesh there by 0.04 eV. Its real frequencies, its broadening and the wings of the response at **q** = 0 change them by less than
  0.004 eV. ABINIT was available in single precision only, and double precision was not tested.
- *For the lowest band*, 12 eV below the gap, the self-energy changes quickly with the energy. In MDAPY it changes by up to 0.1 eV, and the
  quasiparticle energy by 0.025 eV, with the distance and the broadening of the real frequencies. In ABINIT it changes by 0.03 eV. The two
  agree within that. The real frequencies must reach beyond the depth of the band. With a limit of 10.9 eV, ABINIT gave
  a correlation part 0.27 eV lower.

**MgO** with PBE, a cutoff of 20 hartree, a 4 × 4 × 4 mesh and a response up to 6 hartree was compared in the same way. The parts of the
self-energy in eV, with ABINIT's broadening of the real frequencies, 0.1 eV, in both programs, are:

| State | exchange: MDAPY | ABINIT | correlation: MDAPY | ABINIT |
|---|---:|---:|---:|---:|
| Γ, 2s of oxygen | −30.195 | −30.182 | 9.046 | 9.120 |
| Γ, highest occupied | −24.814 | −24.801 | 3.413 | 3.392 |
| Γ, lowest empty | −8.660 | −8.674 | −3.587 | −3.579 |
| X, 2s of oxygen | −31.505 | −31.499 | 8.779 | 8.756 |
| X, highest occupied | −23.927 | −23.914 | 3.550 | 3.540 |
| X, lowest empty | −3.860 | −3.868 | −4.065 | −4.065 |

- The correction of the direct gap is 2.075 eV with MDAPY and 2.095 eV with ABINIT. ABINIT solves the equation for the energy with a line through
  the energy of the band. With the same line MDAPY also gives 2.095 eV.
- *The 2s states*, 18 eV below the gap, depend on the broadening. With 1 eV in both programs, their correlation part at Γ
  is 8.64 eV with MDAPY and 8.68 eV with ABINIT, and with 0.4 eV 8.82 and 8.84 eV. MDAPY normally takes a broadening that grows with the frequency, and its energies of these states then
  change by 0.06 eV. The energies of the two programs differ by 0.2 to 0.3 eV. Here the line of ABINIT is a poor approximation: in MDAPY it changes
  the energy at Γ by 0.5 eV.
- The gap of PBE itself is 4.285 eV with MDAPY and with pw.x 7.6, and 4.219 eV with ABINIT. A finer grid does not change this in
  ABINIT or in pw.x, and the cause is not known.

**The limit of the cutoff** is an extrapolation, so it was tested with larger cutoffs. The corrections at Γ in eV with a 2 × 2 × 2 mesh are:

| Crystal | `encut` | `cutoff` | highest occupied | lowest empty | gap | largest of `errors` |
|---|---:|---:|---:|---:|---:|---:|
| Si | 300 | 150 | −0.978 | −0.195 | 0.783 | 0.006 |
| Si | 450 | 225 | −0.973 | −0.203 | 0.770 | 0.004 |
| Si | 600 | 300 | −0.969 | −0.203 | 0.766 | 0.001 |
| C | 800 | 400 | −1.170 | 0.445 | 1.615 | 0.006 |
| C | 1200 | 600 | −1.177 | 0.436 | 1.613 | 0.002 |
| C | 1600 | 800 | −1.173 | 0.434 | 1.607 | 0.002 |
| MgO | 800 | 400 | −1.737 | 0.247 | 1.984 | 0.016 |
| MgO | 1200 | 600 | −1.789 | 0.217 | 2.007 | 0.006 |
| MgO | 1600 | 800 | −1.803 | 0.206 | 2.009 | 0.003 |
| GaAs, 3s3p3d | 1200 | 600 | −0.884 | −0.391 | 0.493 | 0.017 |
| GaAs, 3s3p3d | 1633 | 816 | −0.893 | −0.361 | 0.532 | 0.008 |
| GaAs, 3s3p3d | 2000 | 1000 | −0.900 | −0.357 | 0.543 | 0.003 |

So `errors` shows the size of the uncertainty, but the true change can be larger: up to three times for the gaps, and four times for the
highest occupied state of MgO, 0.066 eV against 0.016 eV.

**Wave vectors off the mesh** converge smoothly with the mesh, whether it contains them or not. The corrections of the gap in silicon in eV, from
the highest occupied to the lowest empty band at each wave vector, with `encut` 200 eV, are:

| `mesh` | Γ | X = (0.5, 0, 0) | (0.42, 0, 0) | (0.1, 0.05, 0.2) | (0.15, 0.4, −0.3) |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.724 | 0.641 | 0.623 | 0.584 | 0.527 |
| 4 | 0.722 | 0.644 | 0.624 | 0.607 | 0.582 |
| 5 | 0.722 | 0.653 | 0.644 | 0.625 | 0.615 |
| 6 | 0.722 | 0.657 | 0.646 | 0.637 | 0.634 |
| 7 | 0.723 | 0.659 | 0.650 | 0.644 | 0.641 |
| 8 | 0.723 | 0.661 | 0.650 | 0.648 | 0.644 |

X belongs to the meshes of 4, 6 and 8 and not to the others. No step between the two is seen.

**Published values.** [Klimeš, Kaltak and Kresse (2014)](../reference/references.md#klimes2014) computed the same approximation with PAW
potentials made for GW, the limit of the cutoff and a mesh of 6. The [page of `gw`](gw.md#how-good-the-energies-are) lists the gaps. The
highest occupied state moves as follows, in eV:

| | C | SiC | Si | MgO |
|---|---:|---:|---:|---:|
| MDAPY | −1.21 | −1.03 | −0.85 | −2.01 |
| published | −1.22 | −1.05 | −0.72 | −2.16 |

The highest occupied state of silicon differs by 0.13 eV and its gaps by 0.02 to 0.10 eV. In MgO the highest occupied state differs by 0.15 eV and the gap
at Γ by 0.22 eV. The causes are not known. The pseudopotentials differ, and their effect was not tested.

**An incomplete shell.** GaAs was computed by ABINIT with two pairs of pseudopotentials of PseudoDojo, both at 60 hartree and with a mesh
of 4, in the plasmon-pole approximation. With 3d, 4s and 4p in the valence, the 3d states of gallium move up by 2.7 eV. With 3s and 3p as
well, they move down by 1.9 eV, towards the published position. The highest occupied state moves by −0.94 eV and −0.57 eV. So MDAPY refuses the
first kind of file.

**Zinc oxide**, in the zinc blende structure with ABINIT, shows how a small renormalization depends on the mesh. From a mesh of 4 to one of 6, the
renormalization of the states beside the gap rises from 0.58 to 0.71 and from 0.62 to 0.77, and the correction of the gap from
0.58 to 0.88 eV.

The tests of `gw` pass on an NVIDIA V100 and on an AMD MI250X.

## Energy loss at finite momentum

[`energy_loss`](energy-loss.md) is compared with formulas written out in NumPy, with free electrons and
with `turbo_eels.x` of Quantum ESPRESSO 7.6. The largest differences that the tests allow are:

| Quantity | Compared with | Difference |
|---|---|---|
| 1/ε of a metal of two spins in different potentials, at a momentum outside the first zone, with the GGA kernel | NumPy, all pairs of bands in both orders and the inverse of the whole matrix | 2e-3 of the largest \|1/ε − 1\|, from the spacing of the energies |
| the sum rule of this metal | NumPy | 1e-7 relative |
| 1/ε and the sum rule of electrons without a potential | sums over plane waves; the number of electrons | 2e-3 of the largest value; 1e-5 relative |
| bands solved at **k** + **q** | the same bands from the mesh | 1e-8 relative |
| silicon with and without its symmetry, and with two equal spins | each other | 1e-5 |
| aluminum: 1/ε at zero energy and the integral of the loss, by Kramers and Kronig | each other | 1e-3 |
| aluminum: the integral of energy times loss | `f_sum` | 5e-3 relative |
| ultrasoft and PAW: 1/ε of two spins in different potentials | NumPy, all pairs of bands and the whole matrices of the projectors | 2e-4 of the largest \|1/ε − 1\| |
| ultrasoft and PAW: the sum rule | NumPy | 1e-7 relative |
| diamond, aluminum and iron, ultrasoft and PAW: the lowest 8 of all bands | the bands of the field | 1e-9 hartree |
| diamond and iron, PAW: 1/ε with and without the symmetry | each other | 2e-5 |

**`turbo_eels.x`** solves the same equations by another method, a chain of Lanczos steps without empty bands. Both programs
computed the field and the loss with the same pseudopotential, a cutoff of 10 hartree and a broadening of 0.04 Ry.
Here the response of MDAPY has a cutoff of 200 eV, and
`turbo_eels.x` made 4000 steps, for silicon at 1.74 1/Å 1600. The table lists the largest difference of the loss function at
any energy up to 60 eV:

| | momentum, 1/Å | peak | RPA | adiabatic |
|---|---:|---:|---:|---:|
| Al, LDA, 8 × 8 × 8 | 0.78 | 8.0 | 3.2e-4 | 5.5e-4 |
| Al, LDA | 2.09 | 0.6 | 4.6e-5 | 6.7e-5 |
| Al, PBE | 0.78 | 8.0 | 3.0e-4 | 1.5e-3 |
| Al, PBE | 2.09 | 0.6 | 4.3e-5 | 2.5e-4 |
| Al, LDA, electrons at 39 500 K | 0.78 | 5.2 | 5.3e-3 | 4.2e-3 |
| Al, LDA, electrons at 39 500 K | 2.09 | 0.5 | 3.7e-5 | 6.2e-5 |
| Si, LDA, 6 × 6 × 6 | 1.74 | 0.9 | 2.3e-4 | 3.6e-4 |
| Si, LDA, a momentum that does not fit the mesh | 0.58 | 2.8 | 2.8e-3 | 3.4e-3 |

Two rows agree less well. At 0.78 1/Å the plasmon of the hot electrons lies 1 meV higher in MDAPY. The
cause is not known: 8000 steps instead of 4000, 20 or 28 bands instead of 24 and no symmetry in
`turbo_eels.x` change nothing, and neither does a finer spacing of the energies in MDAPY. For silicon at 0.58 1/Å,
the difference changes its sign from one energy to the next, and its cause is not known either.

Two settings of `turbo_eels.x` matter for such a comparison. The chain needs many steps: for aluminum at 2.09 1/Å,
1200 steps leave differences of 2.6e-3 and 4000 steps 4.6e-5. The symmetry has to be switched off with
`nosym` and `noinv` in `pw.x`. With it, version 7.6 gives another spectrum for silicon at **q** = (1, 1, ½) 2π/*a*, with a
negative loss at some energies, while the energies of the two fields are the same.

`turbo_eels.x` does not compute magnetic crystals. The loss with two different spins is therefore compared
with NumPy only.

**Ultrasoft pseudopotentials and PAW.** For a momentum close to zero, 1/ε at zero energy must give the
static dielectric constant that [`dielectric`](dielectric.md) computes in another way and that agrees with `ph.x`. For
silicon with PBE, a mesh of 6 and an `encut` of 45 Ry, `energy_loss` was extrapolated from 0.02 and 0.01 1/Å to zero:

| Pseudopotential | `dielectric` | `cutoff` 120 eV | 250 eV | 400 eV | 610 eV |
|---|---:|---:|---:|---:|---:|
| norm-conserving | 16.2501 | 16.2539 | 16.2516 | 16.2513 | 16.2508 |
| ultrasoft | 16.2418 | 16.2246 | 16.2322 | 16.2366 | 16.2408 |
| PAW | 16.2339 | 16.2167 | 16.2241 | 16.2285 | 16.2328 |

With PAW and without the response inside the atoms, the constant would be larger by 0.02.

`turbo_eels.x` takes ultrasoft pseudopotentials but no PAW datasets. It has two algorithms, Lanczos and Sternheimer,
which should give the same result. We used both for a momentum of (½, 0, 0) 2π/*a*, with PBE and a broadening of 0.04 Ry.
The table lists the largest differences of the loss at 5, 10, ... 45 eV, with the largest `cutoff` that we used in MDAPY:

| | largest loss | kernel | MDAPY − Sternheimer | Lanczos − Sternheimer |
|---|---:|---|---:|---:|
| Al, norm-conserving | 1.0 | RPA | 8e-5 | 6e-5 |
| Al, norm-conserving | 1.3 | adiabatic | 5e-4 | 1e-4 |
| Al, ultrasoft (pslibrary) | 1.0 | RPA | 4e-3 | 3e-3 |
| Al, ultrasoft | 1.5 | adiabatic | 6e-3 | 5e-3 |
| Si, ultrasoft (pslibrary) | 1.9 | RPA | 2e-3 | 2e-3 |
| Si, ultrasoft | 1.8 | adiabatic | 2e-3 | 2e-3 |
| Ni, ultrasoft (GBRV) | 0.9 | RPA | 6e-3 | 5e-3 |
| Ni, ultrasoft | 0.9 | adiabatic | 1e-2 | 5e-3 |

With ultrasoft pseudopotentials, the two algorithms differ from each other about as much as MDAPY differs from them.
More Lanczos steps, a higher `ecutrho` or a field without symmetry do not change that.
The limit of a small momentum shows more. For silicon at 0.012 1/Å and 0.1 eV with an `encut` of 30 Ry,
1/ε of the adiabatic kernel gives these dielectric constants:

| Pseudopotential | `dielectric`, at zero | MDAPY | `turbo_eels.x`, Sternheimer |
|---|---:|---:|---:|
| norm-conserving | 16.24 | 16.23 | 16.20 |
| ultrasoft | 16.24 | 16.22 | 16.49 |

So a part of the difference belongs to `turbo_eels.x` with ultrasoft pseudopotentials. Its cause is not known.

**The sum rule with semicore electrons.** For aluminum with 11 electrons `f_sum` is far from 11. The same number
follows without any empty band from the commutator of the Hamiltonian with exp(i**q**·**r**) in the
occupied states. An independent NumPy program gives 15.898 with a mesh of 2 and 30 hartree, and
`energy_loss` 15.900. So the large value belongs to the nonlocal part of this pseudopotential.

With ultrasoft pseudopotentials and PAW, `f_sum` is a property of the pseudopotential too. In the model of the tests, NumPy gives the same number.

MDAPY was not compared with a measured spectrum yet. The tests of `energy_loss` pass on an NVIDIA
V100 and on an AMD MI250X.

## STM images

[`local_dos` and `stm`](stm.md) add up the states between two energies. The tests check, each
time they run:

| What | Against | Agreement |
|---|---|---|
| the integral of `local_dos`; norm-conserving, ultrasoft and PAW, with spin, spin-orbit coupling, r2SCAN, DFT+U, HSE06 | the number of states that the energies of the bands give | 2e-6 of a state |
| the same field with the symmetry of the crystal | the whole mesh without symmetry | 2e-6 of the largest value, 5e-8 for most; with DFT+U 5e-6, as the two fields are converged |
| all electrons of silicon | `density()` | 1e-5 of the largest value |
| empty states up to 1 eV of aluminum, ultrasoft and PAW, of iron with spin and of a slab of aluminum, norm-conserving | `pp.x` with `plot_num = 10` on the same input | ultrasoft, PAW and iron 1e-7 of the largest value; a slab of aluminum with LDA 1e-5 |
| the scan of Al(111) up to 2.5 Å | `local_dos` at the same points | 1e-5 |
| the continued density far out, at Γ | exp(−2κz) from the energy of the highest state below the vacuum level | 2.72246 1/Å both |
| one side of aluminum with oxygen on the other, with the dipole correction | the other side of the slab mirrored | 2e-3 of the largest value at each height |
| spinors with moments along z or x | collinear spins | 5e-3 of the largest value |
| the continuation alone; the symmetric image | constant and changing barriers in closed form; the sum over the operations point by point | 1e-9 |

**The sign of the voltage** is that of `sample_bias` in `pp.x`: negative for filled
states. For them `pp.x` with `plot_num = 5` gives the density of a slab of aluminum
between −1 V and the Fermi level, within 1e-5 of the largest value with a smearing of 0.05
eV. At a positive `sample_bias` it gives a field that no weights of the states by their
energy reproduce, and we do not know what it contains. `plot_num = 10` with the same
limits agrees with MDAPY there too. For this slab with PBE instead of LDA the two programs
differ by 4e-4 of the largest value, however far both are converged, and their Fermi
levels by 0.1 meV: the gradient correction in the vacuum makes their fields differ.

**From 2.5 Å on** the states are continued. The reference is the density from plane waves of the
largest cutoff, which is free of noise up to about 5 Å. The table gives the average density at
each height divided by that of the reference, and in brackets the largest difference of the
pattern, each image divided by its average. The voltage is −1 V:

| Surface | Cutoff (eV) | 3 Å | 4 Å | 5 Å | 6 Å | Reference (eV) |
|---|---:|---:|---:|---:|---:|---:|
| Al(111), plane waves | 300 | 0.998 (0.02) | 1.009 (0.05) | 0.997 (0.09) | 1.060 (0.40) | 1200 |
| Al(111), continued | 300 | 1.002 (0.01) | 1.004 (0.00) | 1.004 (0.00) | 0.993 (0.00) | 1200 |
| graphene, plane waves | 600 | 0.958 (0.18) | 1.07 (6.8) | 15.6 (4.5) | 933 (1.8) | 1600 |
| graphene, continued | 600 | 0.981 (0.03) | 0.984 (0.02) | 1.012 (0.08) | 1.021 (0.76) | 1600 |
| Al(111), r2SCAN, continued | 400 | 0.995 (0.01) | 0.995 (0.00) | 0.996 (0.00) | 1.005 (0.01) | 1200 |
| graphene, r2SCAN, continued | 800 | 1.011 (0.02) | 1.011 (0.01) | 1.020 (0.04) | 1.026 (0.45) | 1600 |
| iron sheet, continued | 1000 | 0.999 (0.00) | 0.999 (0.00) | 1.000 (0.00) | 1.011 (0.00) | 2000 |
| iron sheet, U = 5 eV, continued | 1000 | 1.002 (0.00) | 1.005 (0.00) | 1.009 (0.00) | 1.035 (0.00) | 2000 |
| an atom on Al(111), continued | 500 | 0.977 (0.11) | 0.964 (0.16) | 0.965 (0.13) | 0.960 (0.09) | 1000 |

The large differences of graphene at 6 Å are noise of the reference. Its continued pattern has
a corrugation (half of the largest minus the smallest value, over the average) of 0.750, the
3/4 that three waves of equal size at K give exactly. At 6 and 7 Å the vacuum of 16 Å
matters: with 24 Å, the ratio of Al(111) changes from 0.986 to 0.999 and from 0.82 to 0.98.

**An atom on the surface** is the hardest case, because at 2.5 Å above it the potential depends
on the place as well. For one aluminum atom on 2 × 2 cells of Al(111) the tip at 4 Å rises by
0.78 Å. It is 0.04 Å too low on the atom and 0.04 Å too high beside it, and at most 0.05 Å off.

Three surfaces that experiments know well, with PBE:

- **Si(001)** with tilted dimers in zigzag. At −2 and −1 V the upper atom of each dimer is
  bright and at +0.6 V the lower one. At +1.2 and +1.5 V the tip is again 0.3 Å higher over the
  upper one. [Okada et al. (2001)](../reference/references.md#okada2001) computed the same order,
  with a symmetric zigzag at +1.2 V. At the density that they give, 8.2e-5 e/Å³, our tip is
  0.7 to 1.0 Å closer to the surface. This difference is not explained.
- **Graphite.** At small voltages only the atoms of the top layer without an atom right
  beneath them are bright, as experiments see it. The asymmetry, the difference of the
  densities at the two atoms over their sum, falls from 0.91 at −0.1 V to 0.14 at −0.6 V
  and 0.06 at −1 V, at 4 Å with 36 × 36 wave vectors. That it falls with the voltage is
  the finding of [Tománek et al. (1987)](../reference/references.md#tomanek1987) and of
  [Tománek and Louie (1988)](../reference/references.md#tomanek1988). Near ±0.3 V it still
  changes by up to a quarter between 24 and 36 wave vectors.
- **Al(111).** The atoms are bright. The corrugation at a constant current is 0.09 to 0.11 Å at a
  height of 3 Å, 0.04 Å at 4 Å and 0.015 Å at 5 Å, at ±0.5 V. Experiments have seen up to 0.3 Å.
  [Wintterlin et al. (1989)](../reference/references.md#wintterlin1989) conclude that the electrons
  near the Fermi level cannot explain so much, and this calculation agrees.

## Exchange interactions

[Exchange interactions](exchange.md) are sums over the energies of spin spirals, which
the sections above check. What is new is checked in three steps: the sums against
classical Heisenberg models of known J, in the tests; the plane waves of a spiral of small
**q**, which decide the stiffness; and bcc iron against the mesh of k-points and against
published values.

### The sums

The energies of the spirals of a model, ΔE(**q**) = Σ J(**R**) (1 − cos **q** · **R**), go
through the same functions as those of the DFT:

| Model | What comes back | Agreement |
|---|---|---|
| bcc, three shells of J, mesh 6 × 6 × 6 | the three J, zero for every other star | 1e-12 meV |
| the ten shells of iron of [Pajda et al. (2001)](../reference/references.md#pajda2001) on a mesh 4 × 4 × 4, too coarse for them | of each star the sum of J over its images by the supercell of the mesh; the sum of all J | 1e-12 of it |
| the same on 8 × 8 × 8 | the Curie temperature of the mean field, 1414 K in their Table II | 2 K |
| nearest neighbors of the simple, body-centered and face-centered cubic lattices | the ratio of the Curie temperatures of the mean field and the random phase approximation, the Watson integrals 1.516386, 1.393204 and 1.344661 | 1e-5 |
| nearest neighbors of bcc | D = 4 J a²/m along [100] and [110], and a diagonal tensor | 1e-5 |
| a calculator of two shells of bcc in place of the DFT, through `exchange` | J, D = (2/3m) Σ J R², the spirals that run and their log | J 1e-9 meV, D 1e-4 |

### The plane waves of a spiral of small q

By the generalized Bloch theorem the spin up of a spiral lies at **k** − **q**/2 and the
spin down at **k** + **q**/2. With each spin on the plane waves within the cutoff at its
own wave vector, a spiral whose **q**/2 is a k-point has, over the mesh, the plane waves
of the ferromagnet, and it is its supercell to 1e-11 hartree
([Spin spirals](#spin-spirals)). The spirals of the mesh of `exchange` are of this kind.
For any other **q** those plane waves are not the ones of the ferromagnet. Three ways to
the energy of such a spiral were measured on bcc iron (a = 2.84 Å, PBE, `Fe_std` of
PseudoDojo, Gaussian smearing of 0.1 eV, 8 × 8 × 8 k-points), for **q** along [100]:

| Cutoff (eV) | E of the ferromagnet above that at 1500 eV (meV) | q (1/Å) | own plane waves, against the ferromagnet | own plane waves, against the moments along z | plane waves of **k**, against the ferromagnet |
|---:|---:|---:|---:|---:|---:|
| 680 | 9553 | 0.078 | −36.997 | +2.773 | +3.516 |
| 1000 | 125.7 | 0.078 | +0.512 | | +1.433 |
| 1200 | 1.26 | 0.078 | +1.288 | +1.968 | +1.282 |
| 1500 | 0 | 0.078 | +1.278 | | +1.278 |
| 680 | 9553 | 0.313 | −33.135 | +24.884 | +51.800 |
| 1000 | 125.7 | 0.313 | +13.671 | | +16.630 |
| 1200 | 1.26 | 0.313 | +14.218 | +23.274 | +14.270 |
| 1500 | 0 | 0.313 | +14.204 | | +14.206 |

Energies of the spiral in meV per atom.

- **Own plane waves, against the ferromagnet.** Each plane wave that crosses the cutoff
  as **q** grows moves the energy by what the ferromagnet lacks of convergence there.
  The energy of the spiral is then not smooth in **q**: wrong by tens of meV at 680 eV,
  by 0.8 meV at 1000 eV, more than half of what the spiral costs, and still by 0.8 % at 1200 eV.
- **Own plane waves, against the same spiral with every moment along z.** That run is
  the ferromagnet on the k-points moved by **q**/2, to 1e-14 hartree, with the plane
  waves of the spiral, so the jumps cancel. But in the frame that turns with a flat
  spiral, its bands are those of the ferromagnet at the k-points of the mesh itself,
  joined by −**q** · **p** σ<sub>z</sub>/2. The difference therefore holds the change of the
  ferromagnet from one mesh to the other, which is 0.7 to 15 meV on this mesh, and the
  energy of the spiral comes out half as large again.
- **Both spins on the plane waves of k, against the ferromagnet.** The spiral then has
  the plane waves and the k-points of the ferromagnet at every **q**, and its energy is
  smooth: at a hundredth of a reciprocal lattice vector it is four times that at half of
  it, to 2 %, in the tests, even at 18 hartree. `exchange` takes this for the spirals of
  the stiffness, and `spiral_energies` wherever **q**/2 is not a k-point. What the plane
  waves lack still shows, but smoothly, as a term in q² that falls with the cutoff. A
  spiral turns the closed shells too, which costs q²/8 hartree per electron less the
  response of the bands, and the two cancel only as far as the plane waves hold that
  response. At 1000 eV, where the energy of iron lacks 126 meV, the stiffness is 12 %
  too large; at 1200 eV, where it lacks 1.3 meV, 0.3 to 0.4 %.

At 1500 eV the first and the third way agree to 0.005 meV at every **q** up to 0.47 1/Å.
The energies are the same on a GH200 and on a V100: 1.282223 meV at 0.078 1/Å, to all
digits printed.

With 16 × 16 × 16 k-points at 1200 eV, the spirals of the stiffness with each spin on
its own plane waves lie 0.5 to 0.6 % below those on the plane waves of **k**.

### Iron against the k-points

bcc iron as above (a = 2.84 Å, PBE, `Fe_std`, 1200 eV, Gaussian smearing of 0.1 eV, a
tolerance of 1e-8 eV), `exchange` on a mesh of 4 × 4 × 4 spirals, seven of which the
operations of the crystal do not relate, and twelve spirals for the stiffness. Their
energies in meV per atom, and the moment of the sphere:

| Spiral (fractions of the reciprocal lattice vectors) | Moment with 24³ (μ<sub>B</sub>) | 16³ k-points | 24³ | 32³ |
|---|---:|---:|---:|---:|
| ferromagnet | 2.33 | 0 | 0 | 0 |
| (0, 0, ¼) | 2.21 | 79.00 | 77.96 | 78.19 |
| (0, 0, −½), N | 1.84 | 240.82 | 240.46 | 240.54 |
| (0, ¼, ¼) | 1.96 | 202.83 | 202.54 | 202.63 |
| (−¾, ¼, ¼) | 1.79 | 192.58 | 193.36 | 193.36 |
| (¼, ¼, −¼) | 2.10 | 174.73 | 173.22 | 173.61 |
| (¼, −½, ½) | 1.79 | 328.05 | 327.55 | 327.62 |
| (−½, −½, ½), H | 1.34 | 504.36 | 504.56 | 504.57 |

The spirals of the mesh are converged to 1.5 meV with 16³ k-points and to 0.4 meV
with 24³, and so are the exchange interactions and the Curie temperatures that are sums
over them. The last line is the example of [Exchange interactions](exchange.md) and its
picture, with 29 spirals of a mesh of 8 × 8 × 8:

| Spirals | k-points | J₁ | J₂ | J₃ | J₄ | D along [100] | D along [110] | D | T<sub>C</sub>, mean field | T<sub>C</sub>, RPA | m |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4³ | 16³ | 31.23 | 0.11 | −0.91 | 0.10 | 210 ± 3 | 222 ± 34 | 216 ± 34 | 1588 | 832 | 2.276 |
| 4³ | 24³ | 31.28 | 0.23 | −1.00 | 0.08 | 204 ± 2 | 196 ± 19 | 200 ± 19 | 1584 | 815 | 2.261 |
| 4³ | 32³ | 31.27 | 0.22 | −0.98 | 0.09 | 205 ± 4 | 197 ± 21 | 201 ± 21 | 1585 | 819 | 2.257 |
| 8³ | 16³ | 30.38 | 0.30 | −0.56 | 0.55 | 210 ± 3 | 222 ± 34 | 216 ± 34 | 1583 | 862 | 2.276 |

J in meV, D in meV Å², T<sub>C</sub> in K, m the magnetization in Bohr magnetons per
atom. The moment falls by 43 % from the ferromagnet to H, the antiferromagnet; `exchange`
warns of it, and J₁ is set by that energy, 16 J₁ of a model of nearest neighbors. The
finer mesh of spirals resolves more stars: the largest beyond the first is the fifth,
twice the nearest neighbor along [111], with −4.0 meV. It leaves the mean field as it
is and raises the Curie temperature of the random phase approximation by 4 %.

The stiffness asks more of the k-points than anything else here, because the energies
it rests on are the smallest, 0.7 meV at the first spiral. The spin-wave energy over q²,
4 ΔE / (m q²) in meV Å², whose limit at small q is D:

| q (1/Å) | 0.078 | 0.156 | 0.235 | 0.313 | 0.391 | 0.469 |
|---|---:|---:|---:|---:|---:|---:|
| [100], 8³ k-points | 355.3 | 298.5 | 271.2 | 247.1 | 220.7 | 204.5 |
| [100], 16³ | 201.1 | 207.2 | 209.0 | 208.4 | 207.6 | 208.8 |
| [100], 24³ | 193.8 | 200.6 | 206.2 | 208.0 | 207.8 | 208.8 |
| [100], 32³ | 202.1 | 202.6 | 207.9 | 210.7 | 210.7 | 211.2 |
| [110], 16³ | 204.2 | 211.2 | 199.1 | 184.3 | 179.0 | 183.8 |
| [110], 24³ | 191.0 | 192.0 | 184.2 | 178.0 | 177.2 | 182.4 |
| [110], 32³ | 196.9 | 190.3 | 184.3 | 179.3 | 177.8 | 184.4 |

With 16³ k-points the spirals along [100] beyond 0.3 1/Å are within 1.5 % of those
with 32³, but those along [110] are up to 11 % too high. From 24³ to 32³ all change by
1.5 % at most beyond 0.2 1/Å; the two smallest still move by up to 4 %, up and down, and
weigh little in the fit. In a cubic crystal D is one number, and the two directions
must meet at small q: at the first spiral they are 3 to 5 meV Å² apart, near 203 with
16³, 192 with 24³ and 200 with 32³ k-points. D is 216, 200 and 201 meV Å²: converged
from 24³ k-points on, and 8 % too high with 16³. `stiffness_error` holds how the fits
and the directions differ, mostly the bend of the spin waves along [110], and not
what the k-points lack: read D as 200 ± 20 meV Å².

The smearing and the functional move it by less. With 16³ k-points, for the spirals
at 0.235 and 0.391 1/Å along [100]:

| | m (μ<sub>B</sub>) | 4 ΔE / (m q²) at 0.235 1/Å | at 0.391 1/Å |
|---|---:|---:|---:|
| Gaussian, 0.05 eV | 2.271 | 216.9 | 210.1 |
| Gaussian, 0.1 eV | 2.276 | 209.0 | 207.6 |
| Gaussian, 0.2 eV | 2.278 | 200.1 | 205.8 |
| Marzari–Vanderbilt, 0.1 eV | 2.268 | 222.9 | 215.8 |
| Gaussian, 0.1 eV, LDA with the same pseudopotential | 2.203 | 215.6 | 212.9 |

### Against published values

Iron is a hard case: the published calculations of its stiffness spread over 50 to
100 % ([Šipr et al. (2020)](../reference/references.md#sipr2020)), and the exchange
interactions depend on how far the moments turn.

| Source | Method | J₁, J₂ (meV) | D (meV Å²) | T<sub>C</sub>, mean field (K) | T<sub>C</sub>, RPA (K) |
|---|---|---:|---:|---:|---:|
| MDAPY, 32³ k-points | PBE, plane waves, a = 2.84 Å, flat spirals whose moments relax | 31.3, 0.2 | 201 ± 21 | 1585 | 819; 862 with 8³ spirals and 16³ k-points |
| [Daglum et al. (2026)](../reference/references.md#daglum2026), *Phys. Rev. B*, Table I and text | LDA, plane waves (VASP), a = 2.87 Å, cones of 30° held by constraints | 21, 5 | 220 (see below) | 1194 | 820 |
| [Durhuus et al. (2023)](../reference/references.md#durhuus2023), *J. Phys.: Condens. Matter*, Table I and the text of its results | LDA, plane waves with PAW (GPAW), a from experiment, force theorem; D from the fit of D q² below 0.22 1/Å with 36³ k-points, rounded to 10 | | 220 | 1020 | 676 |
| [Pajda et al. (2001)](../reference/references.md#pajda2001), *Phys. Rev. B*, its tables | LDA, TB-LMTO in the atomic sphere approximation, Green functions of the ferromagnet | 19.5, 11.1 | 250 ± 7 | 1414 | 950 ± 2 |
| [Šipr et al. (2020)](../reference/references.md#sipr2020), *Phys. Rev. B* | PBE, KKR in the atomic sphere approximation, a = 2.830 Å: fit of flat spirals, sum of J R², integral over the zone | | 302 ± 2, 279 ± 2, 262 ± 3 | | |
| Rosengaard and Johansson (1997), van Schilfgaarde and Antropov (1999), Kübler (2000), as Šipr et al. tabulate them | | | 247, 280, 355 | | |
| Experiment | magnetization at 4.2 K and neutrons, as Pajda et al. cite them; six measurements from 1964 to 1984, as Šipr et al. tabulate them | | 280 and 330; 270 to 350 | 1044 | |

J in the convention of [Exchange interactions](exchange.md#definition), which is that
of Pajda et al. and of Daglum et al.; D and T<sub>C</sub> as each source prints them.
Daglum et al. write the spin-wave energy as 2/M times J(0) − J(**q**) (their Eq. 5),
half of the relation used here for the same Hamiltonian. Whether their D holds that
factor could not be told from the article, so it is quoted as printed and nothing
below rests on it; their Curie temperatures do not depend on it. The values of Rosengaard and Johansson,
of van Schilfgaarde and Antropov and of Kübler, and the measurements, are second hand,
as marked. The spin-wave energy of Durhuus et al. is 2/M times their J(0) − J(**q**) with
a Hamiltonian that counts each pair once, the relation used here.

What agrees and what does not:

- **The Curie temperature of the random phase approximation**, 819 to 862 K, is near
  that of the other plane-wave calculation with spirals, 820 K, and 9 to 14 % below
  that of the Green functions. All lie below the measured 1044 K.
- **The stiffness**, 200 ± 20 meV Å², agrees within its error with the 220 of the
  plane waves of Durhuus et al., who also find that the spin waves of small q
  oscillate with the k-points. Both lie below the calculations in the atomic sphere
  approximation and the measurements: ours 20 % below Pajda et al., a third below the
  fit of flat spirals of Šipr et al. with the same functional, and 25 to 45 % below
  the measurements. Šipr et al. find 5 to 10 %
  between methods in one code; here 16³ k-points leave 8 %, a smaller smearing
  raises D by 1 to 4 %, and LDA raises it by 3 %. None of these closes the gap to
  the calculations in the atomic sphere approximation. That two plane-wave
  calculations agree suggests that the gap lies between the two kinds of method, but
  this page does not show it. Durhuus et al. quote 250 meV Å² from the linear response
  of time-dependent DFT of Buczek et al. (2011), second hand here.
- **The exchange interactions and the mean field** differ by what they are. A flat
  spiral at H is the antiferromagnet, 504 meV above the ferromagnet with a moment of
  1.3 μ<sub>B</sub>, and that energy sets J₁ at 31 meV and the mean of all the energies
  at 1585 K. Moments turned a little out of the ferromagnet, by Green functions or in
  cones of 30° held by constraints, give 20 meV, a second neighbor of 5 to 11 meV
  where the flat spirals have none, and about 1200 and 1400 K. `exchange` computes
  the first kind only; cones and held moments are not computed.

### Iron with other pseudopotentials, and with Elk

The norm-conserving iron of PseudoDojo has too large a moment
([Iron with moments](functionals.md#iron-with-moments)). What this does to a spiral was
measured on **q** = ¼ of [001], bcc iron, two atoms in the cubic cell, 16 × 16 × 16 k-points,
Gaussian smearing of 0.1 eV. The files `spin_spiral` does not take, PAW and ultrasoft, ran as
explicit noncollinear cells four times as long, and so did the others. Elk 10.2.4 took the
spiral by the generalized Bloch theorem. "Small radii" is a norm-conserving file made for
this check with all radii near 1.0 bohr, whose moment is that of PAW. Energies above the
collinear ferromagnet, in meV per atom, at a = 2.84 Å; the PBE files serve for LDA too:

| | LDA | PBE, multi-collinear | PBE, on \|**m**\| | m with PBE (μ<sub>B</sub>) |
|---|---:|---:|---:|---:|
| Elk, all-electron | 37.3 to 37.5 | | 50.8 | 2.18 |
| PAW, pslibrary 1.0.0 | 37.8 | 38.5 | | 2.18 |
| norm-conserving, small radii | 38.3 | 39.0 | 49.5 | 2.18 |
| norm-conserving, PseudoDojo standard | 39.2 | 37.7 | 51.1 | 2.26 |
| ultrasoft, GBRV 1.5 | | 36.5 | 48.4 | 2.24 |

- **The code.** With LDA no gradient enters, and the two codes compute the same thing: PAW
  is within 1.2 % of Elk, the file of small radii within 2.7 %. The two values of Elk are
  those from its collinear and its noncollinear ferromagnet, which are one state with LDA.
- **The form of PBE.** For turned moments MDAPY's PBE is the multi-collinear one and Elk's
  is on |**m**| ([Noncollinear magnetism](noncollinear.md)); with that form in MDAPY too, in
  a build for this comparison only, the file of small radii is 2.5 % below Elk.
- **The moment of the pseudopotential.** With multi-collinear PBE the energy of the spiral
  with PseudoDojo is within 2 % of that with PAW, and it stays there at other volumes: 38.9 and
  39.3 meV at 11.37 Å³ per atom, 31.8 and 31.9 at 12.05 Å³, where the moments are 2.46 and
  2.26 μ<sub>B</sub>. The stiffness, 4 ΔE / (m q²), is divided by the moment and
  is 5 to 8 % too low for it. The interactions J and the Curie temperatures are made of
  the energies alone, but also of shorter spirals, up to the antiferromagnet, which were not
  compared.

### Reproducing it

```bash
export MDAPY_PSEUDO_DIR=pseudo  # holds Fe_std.upf of PseudoDojo (PBE, scalar relativistic, standard)
python benchmarks/dft_exchange.py planewaves results 8 1200  # the three ways, also 680, 1000, 1500
python benchmarks/dft_exchange.py iron results 4 16          # also 4 24, 4 32 and 8 16
python benchmarks/dft_exchange.py report results
```

The runs of `iron` took 2.6 hours on a V100 (4³ spirals, 16³ k-points), 4.9 hours on
an H100 (4³, 24³) and 5.5 hours on a V100 (8³, 16³). With 32³ k-points a field takes
30 to 40 minutes: the spirals of the mesh ran in one job on an H100 and those of the
stiffness two to a job on six GH200, each job with its own ferromagnet, whose energies
agree to 1e-5 meV. The smearings and the LDA of the
last table were run apart, with the same settings but for the one named.

## Exchange between all magnetic atoms

[`pair_exchange`](pair-exchange.md) computes the energy of small turns of the moments from the response of the bands. MDAPY can
compute the same energy in another way: as a noncollinear calculation in which
[`constrain_moments`](constraints.md) holds the moments at an angle. That calculation uses spinors and a
new density and potential for each angle, so the two ways share little code.

The tests also check these points:

| Quantity | Compared with | Difference |
|---|---|---|
| the response for any operators and random potentials, also with the projections of +U | sums over all pairs of bands in NumPy | 1e-9 relative |
| the energy of a turn of all moments together, with all bands | zero, in model potentials | 1e-7 of J |
| the change of the field of a functional with gradients | a functional whose change is known | 1e-7 relative |
| crystals with and without their symmetry | each other | 5e-4 relative |
| a crystal with one atom in the cell and the same crystal with two | each other | 1 % of the largest J in iron |
| J of bonds that symmetry makes equivalent, before they are averaged | each other | 1e-4 relative |
| bonds and spin waves of known J(**q**) | each other | 1e-12 and 1e-3 relative |

### Against moments held at an angle

Two energies of each crystal were computed, with all moments along the axis and with some of them turned by a small angle. Both methods used the same
cell, k-points and spheres, and `pair_exchange` its default settings. The k-points are few, so these are not converged values of J.

| Crystal | What is turned | Angle of each moment | Held moments | `pair_exchange` |
|---|---|---:|---:|---:|
| Fe, LDA | every second plane (002) to and fro | 6° | 117.3 | 116.1 |
| | | 12° | 119.3 | |
| Fe, PBE | the same | 6° | 112.8 | 110.4 |
| | | 12° | 114.0 | |
| Fe, LDA | a wave of four planes: the first and third turned, opposite to each other | 6° | 9.5 | 8.8 |
| Fe, PBE | the same | 6° | 30.1 | 30.6 |
| Fe, PBE | the corner against the center | 5° | 77.9 | 77.1 |
| | | 10° | 83.3 | |
| MnO, PBE with U = 4 eV | the two sublattices against each other, oxygen held at zero | 5° | −67.5 | −69.8 |
| | | 10° | −68.0 | |
| NiO, PBE with U = 5 eV | the same | 5° | −98.8 | −99.3 |
| | | 10° | −99.6 | |
| | | 20° | −102.7 | |

The values are in meV: for the waves in iron Σ<sub>b</sub> J<sub>1b</sub>(0) − J<sub>11</sub>(**q**), at **q** = (0 0 ½) of the cubic cell, and for the wave of four planes at (0 0 ¼) of the primitive cell, where 400 bands give 9.2 and 31.3; for the others J<sub>12</sub>(0), the sum
of J between an atom and the other sublattice. The energies of the held moments change with the angle, and `pair_exchange` is their limit for small angles. For this table
the moment of oxygen was held too, as `constrain_moments` does. `pair_exchange` itself lets oxygen follow, and then finds −40.9 meV for MnO and −62.0 meV for NiO.

`J_bare` gives for the same quantities of iron, from the top, 126.2, 138.0, 26.3, 55.5 and 113.2 meV. For the waves of every second
plane and for the corner against the center, these are 8 to 45 % above the energies of the held moments. For the waves of four planes they are 2.8 times the energy with LDA and 1.8 times with PBE.

### Against other magnetic orders

The energies of the ferromagnet and of two antiferromagnets of MnO with U = 4 eV, on 4 × 4 × 4 k-points, give J₁ = −3.41 and J₂ = −3.18 meV, and −39.5 meV for J<sub>12</sub>(0) = 6 (J₁ + J₂).
`pair_exchange` of the antiferromagnetic ground state gives −40.9 meV. In NiO with U = 5 eV the orders give −69.5 meV and `pair_exchange` −62.0 meV. The moments are turned over completely in such a comparison, so the two need not agree.
The table above shows how the energy of NiO departs from that of small angles.

### How the defaults were chosen

J of the nearest neighbors in meV, with bands from few to many. The default is 160 bands for iron and 210 for MnO:

| Bands | Fe, PBE: J₁ | J₂ | Bands | MnO + U: J₁, same sublattice | J₁, other sublattice | J₂ |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 10.04 | 15.35 | 60 | −3.94 | −4.13 | −2.64 |
| 160 | 10.19 | 15.32 | 210 | −3.74 | −4.01 | −2.80 |
| 400 | 10.27 | 15.30 | 400 | −3.74 | −4.01 | −2.81 |
| 800 | 10.32 | 15.30 | 800 | −3.75 | −4.02 | −2.82 |

The angle by which the electrons of an atom turn may vary inside the atom, and is described with spherical harmonics up to l = 4. Up to l = 6, J₁ and J₂ of iron become 10.07 and 15.42 meV, those of MnO
−3.77, −3.96 and −2.79 meV, and those of FeCo change by 0.01 meV. Without the odd l, J<sub>11</sub> of a wave of moments is wrong: 123.3 meV instead of 117.3 in the first row of the table above.

### Against published values and experiment

The papers use other functionals, other values of U and other ways to divide the space among the atoms, so only the size and the sign
can be expected to agree. All values are in the convention of `pair_exchange`, in meV.

| Crystal | Source | J₁ | J₂ |
|---|---|---:|---:|
| iron, LDA | `J` | 14.3 | 11.4 |
| | `J_bare` | 15.2 | 8.7 |
| | [Pajda et al. (2001)](../reference/references.md#pajda2001), force theorem | 19.5 | 11.1 |
| MnO | `J`, U = 4 eV | −3.5 and −4.2 | −2.8 |
| | `J_bare`, U = 4 eV | −2.8 and −3.7 | −3.1 |
| | [Jacobsson et al. (2013)](../reference/references.md#jacobsson2013), from energies with U = 6.9 eV | −2.6 and −3.1 | −3.0 |
| | fit to neutron data, cited there | −2.0 and −2.7 | −2.6 |
| | [dos Santos et al. (2026)](../reference/references.md#dossantos2026), from energies with U = 4.3 eV | −2.3 and −2.9 | −3.7 |
| | the same paper, force theorem | −5.2 and −7.7 | −6.4 |

MnO has two values of J₁, first for neighbors with parallel moments, then for those with opposite moments. With U = 4 eV, J₁ of MDAPY is about 1.6 times the fit to the neutron data. dos Santos et al. find that the spin waves
from energies of magnetic orders agree with the measured ones in NiO and MnO, while those from their force theorem are up to 25 meV too high in MnO.
They say that this may come from details of the implementation.

## Dzyaloshinskii–Moriya interaction

The [Dzyaloshinskii–Moriya interaction](dmi.md) is the first order of the spin-orbit
coupling on flat spin spirals. The checks run on a small crystal of iron and platinum, 3.1 × 3.1 × 4.2 Å with
the platinum off the center, in the tests: LDA, 20 hartree, 2.7 to 3.1 μ<sub>B</sub> per iron in every
field. It is a test crystal, not a material; platinum makes the coupling strong.

### The supercell with the whole coupling

A spiral of **q** = 1/3 fits a cell three times as long. There ordinary spinors carry the moments,
turning about x, y or z, and the whole λ **L** · **S** enters the self-consistent field; the
generalized Bloch theorem and the first order are not used. The interaction is the part of the energy that is odd in the
sense of the moments. The table holds that part, also odd in λ, over λ times the first order
**n** · **A** of the spiral, which is 0.0155, 0.2560 and −0.0858 meV per cell. No symmetry is left in the crystal:

| λ | About x, y, z at the density of the spiral | Self-consistent |
|---:|---|---|
| 0.02 | 0.9999, 0.9999, 0.9999 | 0.9999, 0.9999, 1.0000 |
| 0.05 | 0.9998, 0.9996, 0.9996 | 0.9997, 0.9996, 0.9999 |
| 0.25 | 0.995, 0.991, 0.991 | 0.992, 0.990, 0.996 |
| 1 | 0.93, 0.86, 0.85 | 0.90, 0.85, 0.93 |

Value and sign agree for all three axes, and at the density of the spiral what is left falls as λ².
**At the full coupling, λ = 1, the first order is 7 to 18 % larger than the supercell.**
That is the limit of a first-order method in a crystal with platinum; it was not measured for
other crystals. The self-consistent fields are read at their eighth step. With λ the spiral is no
stationary state, and after about ten steps some of them drift from it, by up to 1.6 %.

The part odd in λ alone would not do: it holds a term λ³ of −0.12 eV per cell, the same for the
three axes, from the coupling of platinum without regard to the moments.

### Symmetry and the k-points

| Check | Result |
|---|---|
| **A**(−**q**) = −**A**(**q**), at ±1/3 along x with the symmetry 4mm | ±0.337726 meV about y, equal to 1e-4 of it; none about x and z |
| the mirror image of the crystal; the crystal with inversion | −**A**; zero, to 1e-4 of **A** |
| no moments, six k-points along **q** | 1e-11 and 1e-10 hartree at q = 1/3 and 1/6, 1e-5 at q = 0.1, no k-point: an artefact of the mesh |
| the pass at a fixed density against the field, on the same k-points | 1e-4 of **A** |
| k and −k as one: energy, forces, density; `exchange` | 1e-13 hartree, 1e-12, 4e-11; 5e-10 meV |

### FeGe

PBE, a = 4.670 Å with iron at u = 0.134 and germanium at 0.842, the cell and positions relaxed by
[Grytsiuk et al. (2019)](../reference/references.md#grytsiuk2019) with a GGA; fully
relativistic pseudopotentials of PseudoDojo (standard), 40 hartree, a Fermi-Dirac smearing of
0.05 eV, a tolerance of 1e-8 eV. The spirals run along [001], the coupling is summed over
16 × 16 × 24 k-points:

| k-points of the field | A<sub>z</sub> at q = 0.112, 0.224, 0.336 1/Å (meV per cell) | D (meV Å per cell) | D/V (mJ/m²) | Stiffness (meV Å² per cell) |
|---|---|---:|---:|---:|
| 8 × 8 × 24 | −0.6063, −1.2785, −2.1052 | −5.32 ± 0.04 | −0.836 ± 0.007 | 424 ± 7 |
| 12 × 12 × 24 | −0.6101, −1.2814, −2.1042 | −5.36 ± 0.05 | −0.843 ± 0.008 | 427 ± 6 |

The ± is that of the fit in q alone, `error` for D and found in the same way for the stiffness. With the coupling
summed on the k-points of the field alone, D is −5.36 and −5.38. Both meshes agree within 1 %, and the moment of
iron is 1.28 μ<sub>B</sub> at the first spiral and 1.31 at the third.

The k-points along the spirals were doubled for the first spiral and the ferromagnet, 8 × 8 × 48 for 8 × 8 × 24, both
self-consistent: the energy of the spiral above the ferromagnet is 5.227 meV per cell for 5.228, and
A<sub>z</sub>, summed on the k-points of the field, −0.6097 meV for −0.6098. The two longer wave vectors were not
repeated.

Not varied for D: the smearing. How far the first order is from the whole coupling was not measured
for FeGe. The cutoff is below what the authors of the iron file advise, 41 to 53 hartree, but the moment
is the same at 40 and 60 hartree.

**The stiffness against an all-electron code.** Elk 10.2.4, with neither pseudopotentials nor an axis fixed in the
atoms, on the same crystal; E(**q**)/q² of one spiral in meV Å² per cell:

| Functional | **q** | k-points, smearing | MDAPY | Elk |
|---|---|---|---:|---:|
| LDA | (0, 0, 1/12), 0.112 1/Å | 8 × 8 × 24, 580 K | 447 | 445 ± 10 |
| PBE, multi-collinear | the same | the same | 416 to 419 | |
| PBE on \|**m**\| | the same | the same | | 495 ± 10 |
| LDA | (0, 0, 1/12) | 24 × 24 × 24, 100 K | | 511 ± 10 |
| LDA | (1, 1, 1)/12, 0.194 1/Å | 24 × 24 × 24, 580 K | | 417 ± 8 |
| LDA | the same | 24 × 24 × 24, 100 K | | 491 ± 8 |

The ± is the scatter of Elk's energy between steps. With LDA, where the two codes compute the same thing, they agree
within that. With PBE they do not take the same functional for turned moments
([Noncollinear magnetism](noncollinear.md)). The last two lines are a spiral of Grytsiuk et al. on
their k-points: from 580 to 100 K the smearing alone raises its stiffness by 18 %, and at 100 K the two directions
of **q** are 4 % apart. The values of MDAPY are at 580 K; at lower temperatures it was not run. At their shorter **q**, (1, 1, 1)/24, Elk gives 427 at 100 K and about 330 at 580 K: there the two
spins, at **k** ± **q**/2, fall between the k-points of the ferromagnet, and an energy of 3 to 4 meV is not
converged on this mesh.

**The published values**, all as energies per cell of four formula units. In mJ/m² they are
16.0218 D/a³, D in meV Å and a in Å of each work; where a work names the experimental lattice
constant without a number, 4.69 Å. D is taken from the table of Grytsiuk et al., who collect the
others, and the settings from the articles themselves. The stiffness S is that of E = S q² per cell, 4 Fe and
4 Ge; an exchange stiffness A in pJ/m is 1.602 S/a³:

| Work | Method | Functional | a (Å) | Size of D (meV Å) | D/V (mJ/m²) | S (meV Å²) |
|---|---|---|---:|---:|---:|---:|
| MDAPY | spirals, D to first order, plane waves | PBE, multi-collinear | 4.670 | 5.4 | 0.84 | 427 |
| Grytsiuk et al. (2019) | spirals, D to first order, FLAPW (FLEUR) | GGA | 4.670, relaxed | 5.9 | 0.93 | 654 |
| | | LDA | 4.670 | 4.5 | 0.71 | 563 |
| | Green functions, small rotations (KKR) | LDA | 4.670 | 4.5 | 0.71 | 529 |
| | Berry phase | GGA; LDA | 4.670 | 6.5; 5.3 | 1.02; 0.83 | |
| [Gayles et al. (2015)](../reference/references.md#gayles2015) | spirals, first order, FLAPW | PBE | experimental | 4.7 | 0.73 | |
| Spencer et al. (2018) | spirals, FLAPW | PBE | not clear from the text | 6.5 | | |
| Kikuchi et al. (2016) | spin currents, ultrasoft plane waves | PBE | experimental | 7 | 1.09 | |
| [Koretsune et al. (2018)](../reference/references.md#koretsune2018) | spirals, PAW plane waves (VASP) | PBE | experimental | | | about 680, read from its Fig. 5 |
| Mankovsky et al. (2018) | Green functions (KKR) | LDA | not found in the text | 9 | | |
| Koretsune et al. (2015) | spin susceptibility | GGA | experimental | 10.1 | 1.57 | |
| [Kashin et al. (2018)](../reference/references.md#kashin2018) | Green functions on Wannier functions | PBE | 4.700 | | | 249 to 272, printed as 844 to 922 (see below) |
| [Borisov et al. (2021)](../reference/references.md#borisov2021) | Green functions, sum over pairs | PBE | 4.700, u = 0.1352, 0.8419 | 1.17 | 0.18 | 512 |
| [Siegfried et al. (2017)](../reference/references.md#siegfried2017) | measured: neutrons at small angles, 225 to 278 K, extrapolated to 0 K | | | | | 190 |

Grytsiuk et al. list the value of Gayles et al. under LDA; the article says PBE. They also list
5.5 for spirals by Kikuchi et al. and 1 for the susceptibility by Koretsune et al. (2018).

- **The spirals with a GGA** give 4.7 to 6.5 meV Å; MDAPY is among them, 9 % below Grytsiuk et al. at
  the same lattice constant and positions. A wider smearing, if theirs is narrower, acts in that direction.
- **The stiffness of Grytsiuk et al. is higher than that of MDAPY, and part of it is explained.** With LDA it is 563
  against 447 here and 445 of Elk, with a GGA 654 against 427. Three causes were
  measured. The smearing: at 100 K, below which Grytsiuk et al. see no more change, Elk gives 491 to 511 with LDA for
  417 to 445 at 580 K. They themselves find a small change with a GGA, and of the other sign, which is not
  explained. The atoms: in FLEUR the exchange field has one axis inside the sphere of each atom, as
  [Hardrat et al. (2012)](../reference/references.md#hardrat2012) describe the code; the same constraint within
  2.2 bohr of iron, in a build of MDAPY for this comparison only, raises LDA from 447 to 483, 8 %, at 580 K. The
  functional: with a GGA the form on |**m**| gives a stiffness 19 % higher, 495 in Elk against 416 to 419 here. The
  first two together come to about 550 with LDA, near the 563; the three were not computed together. Kikuchi et al. (650, by the
  table of Grytsiuk et al.) and Koretsune et al. are as high; how VASP treats the gradient and the
  spheres in their spirals was not examined.
- **The moment is too large, but does not set the stiffness.** The ferromagnet has 1.12 μ<sub>B</sub> per formula unit
  with PseudoDojo's iron, for 1.05 with PAW and 1.048 in Elk
  ([Iron with moments](functionals.md#iron-with-moments)); a norm-conserving file of smaller radii gives 1.06. With LDA
  the stiffness agrees with Elk all the same. The 1.16 of Grytsiuk et al. is most likely the moment of the iron sphere,
  1.161 in Elk in one of 2.15 bohr, as germanium and the space between the atoms are opposite. Borisov et al. give 1.1 in
  total and 1.19 for iron, at a larger lattice constant. What the moment does to D was not measured.
- **The values of Kashin et al.** are four times those their own exchange interactions give: their Table 1 in their
  Eq. 9 adds up to 231 where they print 922. The row has the printed values over four, as S = D M/4
  of the spin-wave stiffness D they give, with M four times their 1.18 μ<sub>B</sub> per iron atom.
- **The measured stiffness** is that of spin waves, 194 ± 10 meV Å² = 4 S/M, with the measured moment of 0.98 μ<sub>B</sub> per iron
  atom. Every calculation is above it, by 1.3 to 3.6 times.
- **D depends on the lattice.** Grytsiuk et al. find that it grows with the lattice constant, and
  by 6.5 % when the iron atoms move to shorten the bond to germanium by 1 %. The rows are
  not one crystal, and part of their spread is that.

**Compare the sizes, not the signs.** Their crystal has iron at (u, u, u),
(½ − u, −u, ½ + u) and so on with u = 0.134 and germanium with 0.842; the mirror image has the
opposite sign. Their equations leave the sign open: the energy of a helix that turns
counterclockwise along **q** is −D q in their Eqs. 11 and 12, but D q in the text on their
Fig. 2 and in the wave vector of least energy, −D/2A. Here it is +D q: a negative D favours the helix
**e** = (cos qz, sin qz, 0) with q > 0, a right-handed screw.

**The value of Borisov et al. is a factor of 4.7 below MDAPY and 5.2 below Grytsiuk et al., which is not
explained here.** The definitions do not make it. Their Hamiltonian lacks the factor ½ of
Grytsiuk et al., their sum over the pairs, Σ **D**<sub>ij</sub> ⊗ **R**<sub>ij</sub>, has twice the
prefactor, and the two cancel. Nor do the settings: the functional is the same, the lattice constant
0.6 % larger, and D grows with it. A count per formula unit would be a factor of 4, but the
exchange stiffness of the two works, 10 and 7.9 pJ/m, leaves no room for that.

Experiment gives the pitch of the helix, 700 Å, which is 4πS/D, whatever the units and the cell. The spirals of
Grytsiuk et al. give 1390 to 1560 Å and those here 1000 Å. With the measured stiffness 700 Å asks for a D of
3.4 meV Å, less than any of the spirals in the table give: they have both the stiffness and D too large.

## Charged cells

[A cell with a charge](charged-cells.md) is checked in four ways, in the tests.

**Against `pw.x` with `tot_charge`**, on the same input and grids: the vacancy in the
cubic cell of diamond (seven atoms, moved off their sites) and of silicon at Γ, with
spin, one electron more and one less. V⁻ of diamond is the quartet of 3 Bohr magnetons
in both programs, V⁺ the doublet.

| Cell | charge | energy (hartree) | forces (hartree/bohr) | stress (kbar) | occupied levels (hartree) |
|---|---|---|---|---|---|
| diamond, norm-conserving | −1 | 1.3e-7 | 7e-8 | 0.010 | 3e-8 |
| | +1 | 1.3e-7 | 5e-8 | 0.006 | 4e-8 |
| diamond, PAW | −1 | 6e-10 | 2e-8 | 0.024 | 3e-8 |
| | +1 | 6e-10 | 1e-7 | 0.007 | 6e-8 |
| silicon, ultrasoft | −1 | 4e-9 | 8e-8 | 0.017 | 3e-8 |
| | +1 | 4e-9 | 3e-8 | 0.005 | 3e-8 |

In each cell the difference of the energies is that of the Ewald energies, to 1e-10
hartree: 1.272e-7 (norm-conserving), 5.8e-10 (PAW) and 3.7e-9 hartree (ultrasoft), the same
at both charges, as the Ewald energy is that of the ions in a background of their own
charge, whatever the electrons. It is the Ewald sum of `pw.x` that is not converged. For
the norm-conserving cell, sums in NumPy converged at three splittings give
−41.615882998230 hartree, MDAPY's value to 3e-14. The sum with the choices of `pw.x`, a
splitting of α = 1.8 bohr⁻² for its density cutoff, the reciprocal vectors within that
cutoff and the neighbors within 4/√α, gives −41.615883125409 hartree, which is what
`pw.x` prints, to 5e-14. Of the 1.272e-7 hartree between the two, 1.255e-7 come from the
neighbors left out beyond 4/√α and 2e-9 from the reciprocal vectors. The energies above allow for the rounded constant of the
spin-polarized PBE of `pw.x`
([see above](#the-calculator-against-quantum-espresso)), on the plane waves and, with PAW,
in the sphere of each of the seven atoms.

With HSE06, the quartet of V⁻ at Γ with `exxdiv_treatment =
'none'` and `x_gamma_extrapolation = .false.`: what the exact exchange adds to PBE,
−1.7142287991 hartree, agrees to 1e-12 hartree, the occupied levels to 5e-8 hartree and
the forces to 3e-7 hartree/bohr.

With [`total_magnetization`](fixed-moment.md) M in a cell of the charge q, each spin holds
(N − q ± M) / 2 electrons, N the valence of the atoms: 16 and 13 in the quartet of V⁻,
15 and 12 in that of V⁺, which the free field does not take. Both agree with `tot_charge`
and `tot_magnetization` of `pw.x` within 5e-6 hartree in the energy and 2e-6 in the
occupied levels and the forces (hartree/bohr); the moment of the free field of V⁻, held,
gives that field to 1e-8 hartree, and −dE/dq at a fixed moment is the mean of the two
Fermi levels within 2e-5 hartree.

**Against the Madelung energy.** Be²⁺ (norm-conserving) and Li⁺ (ultrasoft), the 1s
shell alone, in cubes of 10 to 24 bohr: a fit E(L) = E∞ + a/L + c/L³ gives a over
−αq²/2 of a point charge in its background, with α = 2.8372975, as 0.99999 and
0.99998, and c within 0.2 % of 2πqQ/3, with Q the second moment of the charge of the
electrons in the largest cube ([Makov and Payne 1995](../reference/references.md#makov1995)).
The pressure of the largest cube is that of the Madelung energy, −αq²/(6L⁴), within
0.4 % and 0.8 %. The same α comes from the Ewald sum of one point charge, to 1e-12.

**Against differences of the energy**, in the quartet of V⁻ of diamond,
norm-conserving and PAW: the forces and the strain derivative, of the energy at the
charge of the cell with the background following the volume, within 2e-6 hartree/bohr
and 2e-6 hartree.

**The Fermi level as the derivative by the charge.** At a charge that is not a whole
number, −dE/dq of the free energy is the Fermi level (Janak's theorem) only if every
term that holds the electrons follows their number and the zero of the potential is that
of the levels. It holds within 2e-5 hartree, by central differences of ±0.02 e at the
charges 0.3 and −0.2, for each kind of field: norm-conserving, ultrasoft and PAW; with
symmetry; collinear and noncollinear spin, spin-orbit coupling and a spin spiral; DFT+U;
held moments; an electron temperature; r2SCAN; HSE06; mixed precision. In each the
occupations and the density hold the electrons of the cell. With `charge=0` the field is
that of a neutral cell bit for bit, and every atom of a charged cell moved by a step of
the grid leaves the energy within 1e-10 hartree.

## Excited states

[A cell with orbitals of given occupations](excited-states.md) is checked in the tests on
small molecules in boxes, where the levels are few and lie apart.

**Against differences of the energy.** In carbon monoxide with an electron taken from its
highest level to the two π* orbitals, a half in each, and in a dimer of silicon, both far
from equilibrium: the forces and the strain derivative follow the energy of the excited
state within 3e-7 hartree/bohr and 9e-7 hartree with norm-conserving pseudopotentials (PBE,
LDA, DFT+U), and within 2e-6 and 6e-6 with PAW, whose ground state misses its own
differences by as much. r2SCAN is checked on the hydrogen molecule with half an electron
moved (1e-6); with a whole one, which leaves the spin a single orbital with a node, the forces miss
the differences by 2e-5, as those of the triplet of the molecule do. With a part x of the electron moved, dE/dx is the difference of
the two levels (Janak's theorem) within 1e-7 hartree, with PAW 2e-6 and r2SCAN 1e-6, and so it is in
formaldehyde with HSE06.

**Against states known otherwise.** The occupations of the ground state given by name give
the ground state. The electron of a hydrogen atom turned over is the same atom with the
spins exchanged, and one electron of a hydrogen molecule moved to the other spin is the
field of `total_magnetization=2`, within 1e-9 hartree (LDA).

**The orbitals followed.** Of two hydrogen molecules side by side, one of a longer bond, an
electron is excited from the higher level, that of the longer molecule. The level emptied
sinks below that of the other molecule. Followed, the hole stays where it was, from any
first guess of the bands, with the same energy in mixed precision, with other mixing and
over several processes; the band of the same place instead ends in a hole shared by
both, more than half an electron volt lower.

**Against `pw.x`** with `occupations = 'from_input'`, which fills bands by their place and so
takes cases whose levels keep their order: carbon monoxide, norm-conserving and PAW, and the
silicon dimer, ultrasoft. The energy agrees within 2e-6 hartree, the levels within 2e-5, the
forces within 1e-5 hartree/bohr and the stress within 0.15 kbar. The density cutoff is eight
times that of the bands for the norm-conserving molecule too, where the energies agree to
8e-9 hartree. At four times they differ by 3e-5 hartree in the excited state, and by 1e-8 in
the ground state, whose density has no spin: the partial core charge, cut off there, swings
below zero in the vacuum, where the programs treat the exchange and correlation of a
spin-polarized density differently.

## Zero-field splitting

[The zero-field splitting](zero-field-splitting.md) is checked on orbitals made of
Gaussians, without a field, in the tests:

| Orbitals | Against | Agreement |
|---|---|---|
| two electrons 3.6 Å apart, along no axis of the box | point dipoles, D = −(3/2) C/R³ with C/h = 52.04 GHz Å³ | 1e-5 of D |
| p<sub>x</sub> and p<sub>y</sub> of one atom | the integral by hand, ⟨K<sub>zz</sub>⟩ = 8π/(15 (2π)<sup>3/2</sup> s³) for exp(−r²/2s²) | 1e-5 |
| three up and one down, four and one, two and four, any combinations of five Gaussians at any places, in a triclinic box | the sum over all pairs of occupied orbitals with the closed form of each integral of four Gaussians | 6e-7 at 309 eV, 2e-7 at 461 eV |
| p<sub>x</sub>, p<sub>y</sub> and p<sub>z</sub> of one atom, S = 3/2 | zero | 2e-5 of the D of two of them |

The trace is zero to rounding; mixing the occupied orbitals of a spin by any unitary matrix
or moving the atoms across the faces of the box changes nothing (1e-7), and turning them
turns the tensor. The four levels of two spins under $C\,\mathbf s_1\cdot K\cdot\mathbf s_2$
are those of $\mathbf S\cdot\mathbf D\cdot\mathbf S$ and a singlet at zero. As the box grows
the value reaches that of free space faster than any power, to 1e-6 in a cube of 8 Å for two
Gaussians 1.5 Å apart; the sum over the images comes near it as 1/L⁵ in cubes.

**The contamination.** In exact spin algebra, 2S unpaired spins polarize a closed pair by
exchange and act on it by the dipolar interaction. To first order, the exact ground state
has (2S − 1)/(2S) of what the determinant has where all spins are equivalent (S = 1, 3/2 and
2), and nothing where one spin both polarizes and is acted on, as
[the page](zero-field-splitting.md#the-unpaired-electrons-and-the-others) says.

**Against PyZFS** 2.5 ([Ma et al. 2020](../reference/references.md#ma2020)) on the same orbitals,
in an environment of its own: with its sum over the periodic images, the tensors agree to
4e-8 for O₂ and for Gaussians of spin 1, the difference of the constants. MDAPY's own value differs from both by what the images add,
0.07 % for O₂ in a cube of 8 Å, 0.9 % in a box of 7 × 7 × 12 Å; MDAPY's own values in these two
and in a cube of 10 Å are within 2e-4 of each other. For spin 3/2 PyZFS prints three times the tensor: it takes the factor
1/(2S(2S − 1)) of S = 1 for every spin.

**Molecules**, with PBE and PseudoDojo pseudopotentials at 1000 eV in a cube of 8 Å, in
cm⁻¹:

| | unpaired electrons | all occupied orbitals | others |
|---|---|---|---|
| O₂, 1.2075 Å, D | 1.303 | 1.618 | spin-spin part: 1.51 to 1.52 of the restricted Hartree–Fock determinant, 1.37 to 1.42 with configuration interaction ([Gilka 2008](../reference/references.md#gilka2008)), 1.44 of Vahtras et al. and 1.52 to 1.59 of Sinnecker and Neese as cited there |
| CH₂, 1.0753 Å and 133.93°, D | 0.757 | 0.877 | measured 0.7784 ([Sears et al. 1982](../reference/references.md#sears1982)) |
| CH₂, E | 0.0406 | 0.0488 | measured 0.0399 |

At 1400 eV D changes by 0.001 cm⁻¹ or less, at 700 eV by 0.05 (O₂) and 0.01 (CH₂); in a cube of 6 Å by 0.006
and 0.009. The value of the unpaired electrons of O₂ is that of the restricted determinants less what the
pseudo-orbitals lose: of the interaction of 2p<sub>x</sub> and 2p<sub>y</sub> of the free oxygen atom,
the PseudoDojo orbital keeps 87 % of the all-electron one of a PAW dataset, for carbon 97 %,
and 0.87 × 1.52 is 1.32.

**NV⁻ in diamond**, the cell of the page, PBE and PseudoDojo pseudopotentials, relaxed at
800 eV to 0.02 eV/Å, D in MHz:

| Atoms | encut, eV | unpaired electrons | all occupied orbitals | the same, with the images |
|---|---|---|---|---|
| 63 | 600 | 2084 | 3068 | 3002 |
| 63 | 800 | 2098 | 3097 | 3031 |
| 63 | 1100 | 2103 | 3102 | 3036 |
| 215 | 600 | 2116 | 2945 | 2926 |

The cell of 215 atoms takes over the displacements of the smaller one around the vacancy and is not
relaxed further (the largest force is 0.68 eV/Å), so its row shows the effect of the size alone, roughly.
E is below 0.01 MHz and the axis along the line from the vacancy to nitrogen in all of them.
On the orbitals of 63 atoms at 600 eV, PyZFS gives 3002.44 where MDAPY with the images gives 3002.43: the pairs of
natural orbitals whose eigenvalues have a product below 1e-5 are left out. Biktagirov et al. have 3160 for all occupied orbitals and 2721 without
the spurious part, with PAW and 512 sites ([2020](../reference/references.md#biktagirov2020)); measured are 2872
([Felton et al. 2009](../reference/references.md#felton2009)).

## Hyperfine tensors

[The hyperfine tensors](hyperfine.md) are the sum of a part on the plane waves, one of the
spheres and one of the core, each checked by itself in the tests, without a GPU:

| Part | Against | Agreement |
|---|---|---|
| the plane waves | the density and the dipolar field of Gaussians in a triclinic box, in closed form | 1e-6 and 2e-5 atomic units |
| the constants | the 1s electron of hydrogen, 1422.8 MHz without the corrections of quantum electrodynamics; two spins 1 Å apart | rounding |
| the spheres | sums over directions of the products of the partial waves | 3e-4 |
| the finite elements of the core | the energies of the hydrogen-like atoms of Schrödinger and, for silicon and gold, of Dirac; the density at the nucleus | 2e-6; 1e-4 |
| the exact exchange of the core | ⟨1s1s\|1s1s⟩ = 5Z/8 and ⟨1s2p\|2p1s⟩ = 112Z/6561 | 1e-6 |
| the polarized core of a model atom, LDA, PBE and HSE06 | solvers of the tests in Laguerre functions and in linear elements | 0.6 % of the sum of the shells |
| the core densities of the datasets of N and Fe | those the files hold | 0.05 % at the nucleus |

The trace of the dipolar part is zero to rounding. A field with the spin down gives the
same tensors, and turning a molecule by any angles turns them, to 0.13 MHz of 166 for CH₃ at
800 eV, which is what the grid changes.

**Atoms.** The 1s shell of the free nitrogen atom, polarized by three 2p electrons,
contributes −47.97 MHz; an all-electron radial calculation with PBE −47.66 MHz, and `ld1.x` of Quantum
ESPRESSO 7.6 the same density to 2e-4 bohr⁻³. The valence contributes 38.8 MHz where the
all-electron atom has 46.4, GPAW 40.3: inside the sphere the two s partial waves do not span
the change of the orbital with the spin, while outside the density is that of the atom to
1e-3. A dataset with a smaller sphere (0.9 bohr) gives 40.8. As the parts cancel, the sum is
−9.2 for −1.2 MHz. Hydrogen, one 1s electron, has 1459 MHz of 1469.

**Radicals** with PBE, the datasets of pslibrary 1.0.0 at 800 eV in a cube of 8 Å, against all-electron calculations
without relativity by PySCF 2.15 ([Sun et al. 2020](../reference/references.md#sun2020)) in uncontracted aug-cc-pCVTZ with
tight s functions, in MHz. The dipolar value is the principal one of largest size:

| | contact | all-electron | dipolar | all-electron |
|---|---|---|---|---|
| CH₃, ¹³C | 66.5 | 68.2 | 165.4 | 166.3 |
| CH₃, ¹H | −65.0 | −64.3 | −40.4 | −40.3 |
| CH₃ bent to 109.5°, ¹³C | 334.4 | 334.0 | 148.3 | 149.4 |
| NH₂, ¹⁴N | 18.5 | 20.5 | 92.2 | 91.4 |
| NH₂, ¹H | −57.4 | −57.5 | 59.3 | 59.6 |
| CH₂, ¹³C | 215.1 | 217.8 | −80.4 | −80.6 |
| CH₂, ¹H | −16.1 | −16.1 | 37.4 | 37.5 |
| CN, ¹³C | 496.8 | 505.0 | 120.8 | 122.7 |
| CN, ¹⁴N | −15.2 | −12.3 | 44.5 | 43.9 |
| NO₂, ¹⁴N | 142.4 | 144.7 | 38.9 | 37.7 |
| NO₂, ¹⁷O | −46.2 | −52.2 | −109.7 | −108.9 |

The contact of ¹³C in CH₃ is 65.8, 66.9, 66.5, 66.1 and 66.0 MHz at 500, 600, 800, 1000 and
1200 eV, and 67.7, 66.5, 66.4 and 66.4 MHz in cubes of 6, 8, 10 and 12 Å.

**Other PAW programs.** Without the core, so that only the valence is compared, in MHz:

| | MDAPY | `gipaw.x` 7.6 | GPAW 26.11 |
|---|---|---|---|
| CH₃, ¹³C, contact; dipolar | 163.0; 165.4 | 166.1; 166.1 | 165.4; 163.8 |
| NH₂, ¹⁴N | 62.8; 92.2 | 64.6; 92.3 | 63.9; 91.7 |
| CN, ¹³C | 561.9; 120.8 | 568.0; 120.4 | 567.9; 120.9 |
| CN, ¹⁴N | −0.6; 44.5 | −0.5; 44.2 | −0.4; 43.9 |
| CH₂, ¹³C | 302.6; −80.4 | 306.8; −80.7 | |

`gipaw.x` reads the same files but projects on their partial waves with projectors of its
own, GPAW has its own datasets. For the bent CH₃ GPAW has 339.6 MHz with its core, MDAPY 334.4.
`gipaw.x` gives twice the values above for the triplet CH₂, as it does not divide by 2S. The
core of `gipaw.x` cannot be compared: with these files it finds the 1s level of carbon
near −10⁷ Ry and a core part of +9 or −2988 MHz, by its method, where the others have −97 and −93.

**HSE06**, for the same molecules in the same cube of 8 Å at 800 eV, on a Tesla V100,
gives 66.4 MHz for ¹³C in CH₃, 215.2 in CH₂ and 609.6 in CN, the all-electron HSE06 74.8,
225.1 and 599.5. PBE0, of the same exact exchange without a screening, has 82.2, 231.9 and
606.2: hybrids that differ in the exchange far from the nucleus alone are 8 MHz apart. The
core of MDAPY takes the exact exchange as unscreened (the screening length is 9 bohr) with
valence orbitals of the PBE datasets.

**Measured.** ¹⁴N in CN has −13.86 MHz and 40.3 MHz of the dipolar part along the bond (b =
−33.99, c = 60.39 MHz in the
[tables of NIST](https://physics.nist.gov/PhysRefData/MolSpec/Diatomic/Html/Tables/CN.html)),
computed −15.2 and 44.5. ¹³C in CH₃ has 38.3 G, 107 MHz
([Fessenden 1967](../reference/references.md#fessenden1967)), of a molecule whose vibrations
add 44 % to the value at rest ([Adam et al. 2015](../reference/references.md#adam2015)).

**NV⁻ in diamond**, PBE at 600 eV, each cell relaxed to 0.02 eV/Å (that of 63 atoms with
norm-conserving pseudopotentials), A∥ and A⊥ in MHz:

| | ¹⁴N | ¹³C beside the vacancy | the same without the core |
|---|---|---|---|
| 63 atoms | −2.41, −2.34 | 148.8, 68.0 | 179.5, 98.7 |
| 215 atoms | −1.81, −2.17 | 166.8, 87.0 | 196.1, 116.3 |
| 511 atoms | −1.66, −2.07 | 169.6, 90.1 | 198.6, 119.1 |
| [Szász et al. 2013](../reference/references.md#szasz2013), PBE, 512 sites | −1.71, −2.12 | | 199.8, 119.8 |
| the same, HSE06 | −2.38, −2.79 | 228.8, 144.5 | |
| measured ([Felton et al. 2009](../reference/references.md#felton2009)) | −2.14, −2.70 | 199.7, 120.3 | |

The values of Szász et al. are those that [Körner et al.
(2021)](../reference/references.md#korner2021) cite, who say that those of PBE are without
the core. HSE06 in the cell of 63 atoms, at the same structure, 600 eV and Γ, on a Tesla
V100, gives 161.1 and 76.4 MHz for ¹³C, 8 to 12 % more than PBE, and −3.30 and −3.26 for
¹⁴N.

## Electric field gradients

[The gradient](field-gradients.md) is the sum of a part on the plane waves, an Ewald sum over the
ions and a part of the sphere of the atom. Each is checked by itself in the tests, without a GPU:

| Part | Against | Agreement |
|---|---|---|
| the ions | a direct sum over neutral cells inside a sphere of about 20 cell lengths | 3e-7 |
| the ions | a cell repeated 2 × 1 × 3; fcc, where the gradient is zero | rounding |
| the plane waves | second differences of the potential of a random density | 5e-7 |
| the plane waves and the ions | neutral atoms of Gaussian charges in a triclinic box, which feel nothing of each other | rounding |
| the sphere | integrals over r, θ and φ of the densities, written out with the harmonics, for the datasets of N and Fe | 3e-9 |

In the DFT, rutile without symmetry has the same gradients as with it, and a shifted and turned
cell differs by 2e-3 V/Å². η is zero on every threefold, fourfold and sixfold axis, and the gradient is
zero at the cubic oxygen site of Cu₂O (below 5e-4 V/Å²).

All the comparisons below use PBE, measured or published structures, and the same cells and k-points in
both programs.

**ABINIT** 10.0.3 reads the JTH 1.1 datasets, which exist for both programs, and prints the parts of the
gradient. With its settings `pawxcdev 0` and `usexcnhat 1`, which treat exchange and correlation in the
spheres as MDAPY does, V<sub>zz</sub> in V/Å² is:

| | plane waves, without the compensation charges | ions | spheres |
|---|---:|---:|---:|
| Al in Al₂O₃: ABINIT; MDAPY | 4.021; 4.024 | −3.714; −3.714 | 5.413; 5.412 |
| O in Al₂O₃ | 7.052; 7.082 | −16.530; −16.530 | −24.782; −24.783 |
| Ti in TiO₂ | −15.607; −15.609 | 20.932; 20.932 | −25.970; −25.967 |
| O in TiO₂ | −25.987; −26.009 | 53.860; 53.860 | 14.469; 14.470 |
| N₂ | −149.234; −149.181 | 108.968; 108.968 | −57.066; −57.064 |

The total that this version of ABINIT prints differs from MDAPY's: 42.34 against 22.75 V/Å² for
oxygen in TiO₂. The plane-wave part that it prints equals MDAPY's when the compensation
charges are left out of MDAPY's density, while its part of the spheres subtracts these charges. With
their contribution added (−19.57 V/Å² here, computed by MDAPY), the totals agree to 0.1 %. So this one
term is not checked by ABINIT. It is checked by the tests above and by the all-electron
values below, which are near the totals that include it. The source of ABINIT was not read.

**All-electron.** Elk 10.2.4 has no datasets. V<sub>zz</sub> in V/Å², and η where it is not zero by symmetry:

| | MDAPY, pslibrary 1.0.0 | Elk | MDAPY, changed dataset | what was changed |
|---|---:|---:|---:|---|
| Ti, hcp | 18.95 | 17.66 | 17.69 | a third p projector |
| Zn, 24 × 24 × 12 | 34.22 | 36.79 | 36.46 | 3s and 3p in the valence |
| Zn, 36 × 36 × 18 | 34.91 | 37.29 | 37.14 | the same |
| Cd, 36 × 36 × 18 | 70.51 | 76.58 | | |
| Mg | 0.175 | 0.214 | | |
| Ti in TiO₂ | −25.28; 0.326 | −22.65; 0.318 | −22.30; 0.326 | a third p projector, and d of O |
| O in TiO₂ | 22.48; 0.904 | 24.27; 0.931 | 23.92; 0.932 | two d projectors of O |
| Al in Al₂O₃ | 5.74 | 6.43 | 6.17 | 2s and 2p in the valence |
| O in Al₂O₃ | −37.48; 0.505 | −39.44; 0.517 | −39.06; 0.513 | d of O |
| Si in SiO₂ | 7.46; 0.942 | 7.53; 0.943 | 7.53; 0.940 | d of O |
| O in SiO₂ | 87.39; 0.203 | 93.75; 0.197 | 93.13; 0.195 | d of O |
| Cu in Cu₂O | −49.81 | −54.71 | −56.20 | 3s and 3p in the valence |
| Fe in FeSi | 48.18 | 46.18 | 46.39 | JTH datasets |
| Si in FeSi | −29.05 | −30.31 | −30.40 | JTH datasets |
| Fe in FeS₂ | −33.28 | −33.68 | | |
| S in FeS₂ | 143.61 | 144.61 | | |

The changed datasets were made with `ld1.x` of Quantum ESPRESSO from the inputs of pslibrary, one
change at a time. The unchanged input gives the value of the pslibrary file. For cadmium, 8 % from Elk,
no dataset with 4p in the valence was made, and the cause is not known. In magnesium the parts nearly
cancel.

**Molecules** in a cube of 8 Å, against PySCF with the uncontracted basis aug-cc-pCVQZ, in V/Å²:

| | pslibrary | with two d projectors for C, N, O | PySCF, 1s frozen | PySCF |
|---|---:|---:|---:|---:|
| N₂ | −119.68 | −114.30 | −113.36 | −111.28 |
| CO, C | −101.82 | −98.91 | −95.84 | −93.77 |
| CO, O | −74.78 | −69.92 | −71.23 | −70.29 |
| H₂O, O | −167.51 | −171.11 | −168.54 | −163.87 |
| NH₃, N | −81.96 | −86.67 | −85.46 | −82.80 |
| H₂S, S | −244.92 | | | −245.51 |
| HCl, Cl | 335.71 | | | 335.66 |

Two causes of the differences are therefore known: the missing projectors for l = 2, and the frozen 1s
orbital, which changes the gradient by 1 to 3 %. The good agreement of H₂O and NH₃ with pslibrary comes
from a cancellation of the two.

**`gipaw.x`** 7.6 with the same pslibrary files differs from MDAPY by 0.3 to 18 %: 18.42 V/Å² for Ti, 29.01
for Zn, 66.15 for Cd, −45.17 for Cu₂O, −22.94 and 21.39 in TiO₂. The total energies are the same. `gipaw.x`
makes projectors of its own, whose radii are two thirds of those of the PAW dataset. It was not shown that
this is the cause.

**Published values** of WIEN2k with PBE are 17.3 for Ti, 34.9 for Zn, 75.4 for Cd and −55.4 V/Å² for Cu₂O
([Doumont et al. 2022](../reference/references.md#doumont2022)). For iron in FeSi, [Wright et al.
(2016)](../reference/references.md#wright2016) give 27.9 V/Å² with WIEN2k, where MDAPY, Elk and `gipaw.x` find 46
to 48. The published value differs, and the reason is not known.

**The nitrogen of NV⁻**, at 600 eV and relaxed, has P = −5.38 MHz with 63 atoms and −5.24 MHz with 215. VASP with PBE gives −5.37 MHz
([Thiering and Gali 2025](../reference/references.md#thiering2025)) and −5.02 ± 0.19 MHz, and the measured value is
−4.945 MHz ([Pfender et al. 2017](../reference/references.md#pfender2017) for both). The dataset with
d projectors gives −5.55 MHz. It was not found out which of the two is nearer to the limit of PBE.

## Charged defects

The [correction of a charged defect](../properties/charged-defects.md) needs no DFT, and the
tests check it where its result is known.

**The lattice of point charges.** The Madelung constants of the simple, body- and
face-centered cubic lattices, 2.8372975, 3.639233 and 4.584862, to 1e-6; those of NaCl and
CsCl to 1e-12; the energy of the Wigner crystal on the hexagonal close-packed lattice to
the digits published. In a medium with a tensor, the alternating charges of NaCl summed
one by one, without Ewald's splitting, to 1e-6. The result does not depend on the
splitting (1e-14), scales as 1/L, and stays when the cell and the tensor turn together.

**A charge whose energy is known.** A Gaussian charge in a dielectric medium has an energy
in the periodic cell, a sum over the reciprocal vectors, and one alone, an integral. In a
cube and in a cell without right angles with a tensor, the corrected energy of the first is
the second to 1e-6 eV, for charges of −2 and +1, where the raw energies are off by 1.3
and 0.3 eV. A constant added to the potential of either cell, with the energy and the
valence band maximum that go with it, another origin, other images and another order of the
atoms leave the formation energy within 1e-10 eV.

**Defects of diamond and the k-points**, 64 sites, atoms at their sites, PseudoDojo at 700 eV, a
dielectric constant of 5.78 and the valence band maximum of the primitive cell; formation
energies in eV with the Fermi level there, the chemical potential that of the perfect crystal
in the same cell with the same k-points, those of the nitrogen relative to its last value:

| Defect | | Γ | 2 × 2 × 2 | 3 × 3 × 3 |
|---|---|---:|---:|---:|
| N⁺ | as computed | −0.408 | −0.446 | −0.446 |
| N⁺ | corrected | 0.047 | 0.000 | 0 |
| V⁻, three unpaired electrons | as computed | 7.400 | 8.038 | 8.041 |
| V⁻ | corrected | 8.181 | 8.795 | 8.798 |
| V, neutral, two unpaired electrons | as computed | 6.259 | 7.118 | 7.167 |

Γ alone is wrong by 0.6 eV for V⁻ in this cell and by 0.9 eV for the neutral vacancy, which with
a level partly filled still moves by 0.05 eV from 2 × 2 × 2 to 3 × 3 × 3. The error of the k-points
has to be removed before that of the size is looked at: in 216 sites Γ alone is still wrong by
0.083 eV for V⁻, more than what the correction leaves there.

**Defects of diamond and the size of the cell**, the same settings, each cell with its own
chemical potential; the nitrogen again relative to its corrected value in 64 sites:

| Defect | | 64 sites, 4 × 4 × 4 | 216 sites, 2 × 2 × 2 | 512 sites, Γ |
|---|---|---:|---:|---:|
| V⁻ | as computed | 8.041 | 8.388 | 8.505 |
| V⁻ | point charges only | 8.536 | 8.718 | 8.753 |
| V⁻ | corrected | 8.798 | 8.799 | 8.787 |
| N⁺ | as computed | −0.446 | −0.297 | −0.216 |
| N⁺ | point charges only | 0.050 | 0.033 | 0.032 |
| N⁺ | corrected | 0 | 0.022 | 0.027 |
| V, neutral | as computed | 7.183 | 7.279 | 7.288 |

From 64 to 216 sites the energy of V⁻ changes by 0.347 eV as computed, by 0.182 eV with the point
charges alone and by 0.001 eV with the whole correction. Γ in 512 sites is not converged: its
error for V⁻, 0.617 eV in 64 sites and 0.083 eV in 216, falls by a factor of 7 from one to the
next, which would leave about 0.01 eV. N⁺ keeps 0.02 eV between 64 and 216 sites. Half of it is the
alignment, −0.050 eV in 64 sites where that of 216, scaled with the volume, gives −0.038 eV: the
atoms outside the sphere are still too near the defect in the small cell.

The neutral vacancy has no charge to correct and still moves by 0.10 eV. Its upper level holds two
electrons in three states, and in a small cell it is a band, 0.87 eV wide in 64 sites and
0.19 eV in 216: the electrons fill its lower part. Their energy against that of the same electrons at
the mean of the band is −0.182 and −0.054 eV, a change of 0.13 eV; between 2 × 2 × 2 and
4 × 4 × 4 in 64 sites it changes by 0.058 eV and the formation energy by 0.065 eV. In V⁻ the band is
full and this part is zero.

The site potentials of the PAW and of the norm-conserving pseudopotential of carbon give
the alignment of V⁻ in 64 sites at Γ within 0.2 meV, 0.2850 and 0.2848 eV. Averages with a
Gaussian of 0.3, 0.5 and 0.7 Å change the alignment by up to 14 meV in 64 sites and 3 meV in 216:
the more atoms are far from the defect, the less their surroundings count.

**A hole that is not a defect's.** The perfect crystal of 64 sites with one electron removed:
the potential at the atoms does not follow a point charge at all, `localization` is 0.00,
`band_filling` counts one hole, and both warn.

**Against [pydefect](https://github.com/kumagai-group/pydefect) 0.10.1**, the program of the
authors of the scheme, on the same potentials: the point-charge term agrees to 1e-6 eV in
every case, also in cells without right angles and with a tensor; the alignment to 1e-6 eV
in the cubes of 216 sites. Two choices differ elsewhere. In the cube of 64 sites three atoms
lie on the sphere itself, and rounding puts them inside or outside: MDAPY leaves them out,
pydefect counts them here, which moves the alignment by 5 to 11 meV. And in a cell that is
not a cube pydefect takes the sphere from the largest distance between the faces of the
cell, MDAPY, as the paper, the one that touches the Wigner–Seitz cell. For a Gaussian charge in a
medium of constants 5, 7.5 and 3.2, in a cell of 2 × 3 × 4 cubes, the energy alone is known: the
corrected one misses it by 0.021 eV with the sphere of the paper and by 0.034 eV with the
larger one, for a width of 0.7 Å, and by 0.057 and 0.097 eV for 1.2 Å.

## Electron-phonon coupling

The [coupling of the electrons to the phonons](electron-phonon.md) is checked from its
matrix elements up: they are derivatives of energy levels, which displaced crystals give
without any perturbation theory; the sums over them have closed forms in two limits; and
Quantum ESPRESSO's `ph.x` 7.6 gives the coupling of each phonon. The tests check each
time, with aluminum at 272 eV unless said otherwise:

| What | Against | Agreement |
|---|---|---|
| the elements between k and k + **q**, **q** = L | half the splitting per displacement of the two levels in a doubled cell with the wave frozen in, 1.8 eV/bohr | 1e-6 hartree/bohr |
| the elements of a level with itself at Γ, two atoms off their sites | the derivative of the level from the Fermi level, by differences | 1e-7 hartree/bohr |
| a translation of the crystal | no element between a level and itself; the others an energy difference times a momentum | 1e-6 of 1e-2 hartree/bohr |
| the squares summed over a degenerate level | the same with other random numbers in the eigensolver, which change each element | 1e-8 |
| λ of the six phonons of two wave vectors of two atoms, four broadenings each, 6 × 6 × 6 wave vectors | `ph.x` with the same cutoff, mesh and Gaussians | 1e-4 + 2e-4 of the largest |
| the sum over pairs of states of free electrons | π / 2q, its closed form | 3 % on 40 × 40 × 40 |
| G with one matrix element for every state | the expression of [`hot_electrons`](hot-electrons.md#the-coupling); Allen's constant at 300 K | 1e-5; 1e-4 |
| Σ λω² over the phonons | the trace that needs no phonon, at the Fermi level | 0.2 % |
| with the operations of the crystal, each star from one wave vector | every wave vector by itself, on a mesh of its own | within the error of the mesh |

`ph.x` prints λ with four decimals. It takes its double sum with two Gaussians, but the
density of states that divides it, and the Fermi level, with the first order of
[Methfessel and Paxton (1989)](../reference/references.md#methfessel1989), whatever its
output says; the test does the same with the levels of MDAPY and finds its density of
states to 1e-4. Two processes give the coupling of one.

**The width of the Gaussians.** Each of the two delta functions is a Gaussian as wide as
0.7 times what its argument changes over a step of the mesh. The factor is chosen by
convergence alone. H(ε<sub>F</sub>), which G at low temperature is proportional to, in µeV with
4<sup>3</sup> wave vectors of the phonons:

| Metal | Factor | `mesh` 8 | 12 | 16 | 24 |
|---|---|---|---|---|---|
| aluminum | 0.7 | 33.7 | 33.2 | 34.1 | 34.4 |
| | 1.0 | 35.7 | 35.1 | 35.1 | 34.5 |
| copper | 0.7 | 4.73 | 4.22 | 4.04 | |
| | 1.0 | 6.43 | 5.15 | 4.49 | 4.09 |

Both factors go to one limit, 34.4 in aluminum and 4.0 to 4.1 in copper; 0.7 is within
5 % of it from 12<sup>3</sup> on in both. With 1.0 the Gaussians of copper reach its d bands,
1.5 eV below the Fermi level, and the error at 12<sup>3</sup> is 26 %. Narrower ones than 0.7 lose
the smooth sum first in aluminum, 8 % low at 12<sup>3</sup> with 0.5.

**The meshes** of the phonons and the electrons are converged on
[the page](electron-phonon.md#convergence): with PBE G at 300 K is
5.6 × 10<sup>17</sup> W/(m³ K) in aluminum, 0.90 in copper and 0.21 in gold, each within 5 %,
and λ 0.45 ± 0.03, 0.12 ± 0.01 and 0.15 ± 0.01.

**Other first-principles values.** G in
10<sup>17</sup> W/(m³ K); those of [Brown et al. (2016)](../reference/references.md#brown2016) are read
from the curves of their Fig. 7, to about 1 %, not from a table:

| Metal | T<sub>e</sub> (K) | MDAPY | Brown et al. |
|---|---|---|---|
| aluminum | 1000 | 5.62 | 5.56 |
| | 5000 | 5.63 | 5.74 |
| | 7900 | 5.66 | 5.80 |
| copper | 1000 | 0.89 | 1.08 |
| | 5000 | 1.62 | 1.51 |
| | 7900 | 2.73 | 2.64 |
| gold | 1000 | 0.21 | 0.26 |
| | 5000 | 0.28 | 0.31 |
| | 7900 | 0.49 | 0.49 |

They take the same expansion in matrix elements with spin-orbit coupling, PBEsol, and a U on
the d electrons of the noble metals; MDAPY here PBE without spin-orbit coupling or U.
The lower values at 1000 K in copper and gold, by a fifth, are beyond the error of the meshes, and which of these
differences makes them was not separated. The LDA values of λ of
[Savrasov and Savrasov (1996)](../reference/references.md#savrasov1996), 0.44 for aluminum
and 0.14 for copper, are 0.45 and 0.12 here. The first-principles coupling of aluminum
of [Waldecker et al. (2016)](../reference/references.md#waldecker2016) is 5.1 to 5.9.
The tables of [Lin et al. (2008b)](../reference/references.md#lin2008b) hold 2.5 for
aluminum at 300 K: their λ⟨ω²⟩ comes from an experiment, in which, as
[Brown et al.](../reference/references.md#brown2016) argue, the electrons were still coming to
one temperature among themselves. For copper at 10 000 K they hold 5.3, with one matrix element for
all states, against 3.3 with those of each energy.

## Luminescence of defects

The [bands of a defect with its phonons](../properties/luminescence.md) are mathematics on
given structures and force constants, and the tests check them where the answer is known.

**Bands in closed form.** The quantum and the factor of a molecule of two atoms by hand in SI
units. One mode at 0 K gives the Poisson weights e<sup>−S</sup>S<sup>n</sup>/n!, for S of 0.02 to
12; at 80 to 900 K the lines of one mode with modified Bessel functions; two modes all pairs of
their lines; each within 1e-6 of the peak. For twelve random modes, with and without `smearing`,
at 0 and 400 K, the band has the norm 1, the mean Σ S E and the variance Σ S (E² + σ²) coth(E/2kT),
to what the ends of the Lorentzians take.

**Overlaps of two oscillators**, displaced by a factor of up to 30 and with quanta up to 7.5
times apart: the recursion of the ladder operators with 120 digits, within 2e-13. In double
precision that recursion is wrong by any amount between high levels, so MDAPY sums over a
grid. Integrals with NumPy's Hermite polynomials and the Laguerre form for equal
quanta agree as well, and the sum over 500 levels is 1 within 1e-12. The mean of a band of two
oscillators with other quanta, at 0 and 500 K, is that of the difference of the two parabolas.
With equal quanta at 0 K the band is that of one mode by the generating function.

**Displacement and forces.** In a harmonic crystal without symmetry both give the same factor for each
mode within 1e-12, and the energy of the springs; a shift by more than half the box, other images,
another cell of the same lattice and another order of the atoms change nothing. In a Lennard-Jones
crystal with a vacancy whose neighbors are pushed, the two part by 1.1 % for a small force and
by 2.3 % for twice the force: a difference in proportion to the displacement, that of the third
derivatives of the energy.

**Against other programs**, on one harmonic crystal of 16 atoms. nonrad 1.2
([Turiansky et al. 2021](../reference/references.md#turiansky2021)): the overlaps of the first 12 and 6
levels within 4e-14, ΔQ within 1e-5, the difference of the tables of masses, once the common
translation is taken out of the structures, which it leaves in. PyPhotonics 0.2.1
([Tawfik and Russo 2022](../reference/references.md#tawfik2022)): S of 7.4965 against 7.4967, each
mode within 2e-5, with the atoms in the files in the order in which it sorts them. The constant of
its Fourier transform, 2π on a range of 5 eV, weights the coupling by 2π/5: its band is that of
MDAPY for factors 1.257 times as large, within 1e-3 of the peak, and not for the factors
themselves.

**The nitrogen-vacancy center of diamond**, 63 atoms, PBE, half an electron in each e orbital. The
force constants, from 78 displacements, and the energies of nine structures on the path are
separate computations: the quantum along the path is 78.38 meV from the first and 78.43 meV from the second
with a polynomial of degree 4, the energy given to the phonons 0.1258 and 0.1256 eV. The factor
is 1.503 from the displacement and 1.476 from the forces at the excited structure. From those at the
ground structure it is 1.884, as the excited state is 10 % stiffer along the path (its quantum is
82.3 meV): 1.503 times the square of that ratio is 1.83. The two modes that couple most
have 58.0 and 76.3 meV; published for the same cell are 60.4 and 77.8 meV
([Alkauskas et al. 2014](../reference/references.md#alkauskas2014)).

With 215 atoms in the same way, 250 displacements: the quantum along the path is 65.59 meV from the
force constants and 65.63 meV from the energies, the energy given to the phonons 0.1705 and
0.1681 eV, 1.4 % apart by the anharmonicity over the longer path. The factor is 2.46 from the
displacement, 2.35 from the forces at the excited structure and 3.09 from those at the ground
structure, where the stiffness of the excited state, 12.7 % larger, lets one expect 3.13. ΔQ is
0.414 amu<sup>1/2</sup> Å in the smaller cell and 0.576 in the larger one, S 1.50 and 2.46; the
published values of PBE are 0.62 with 512 sites and 2.78 converged.

## Orbital-free DFT

[`OrbitalFreeDFT`](orbital-free.md) is checked in three steps: whether it computes the
equations, whether other programs find the same numbers, and how far the kinetic functionals
are from Kohn-Sham DFT. The first two are about MDAPY, the third is about the functionals and
is on [the page of the calculator](orbital-free.md#what-each-functional-is-good-for).

*The equations*, on the processor and on a GPU, in hartree atomic units:

| What | Against | Agreement |
|---|---|---|
| the kinetic, electrostatic and external energies of a density in an oblique cell, on grids of even and odd numbers of points | sums over all points and waves written with NumPy | 1e-9, the external energy and the ions 2e-6 (hartree) |
| the potential of every functional | differences of energies | 3e-8, relative |
| the forces and the six components of the virial at the minimum | differences of energies | 1e-7 hartree/bohr; 3e-6 hartree |
| the second derivative of `"wt"`, `"ext-wt"` and `"wgc"` with a small wave in the uniform gas | Lindhard's response at four wave lengths | 2e-6, relative |
| the kinetic energy of `"ext-wt"` for a density and for the same density shrunk to 0.7 of its size | the exact scaling with the inverse square of the size | 1e-12, relative |
| the nonlocal energy of `"wgc"` | a sum over all pairs of points with the kernel at the density of each pair | what differs is of the third order in the density, as the expansion leaves out |
| the free energy and the entropy of the uniform gas, for k<sub>B</sub>T from 1e-4 to 1e4 hartree | Fermi integrals summed numerically | 1e-7 and 1e-5, relative |
| −TS of a crystal at its minimum | T times the difference of free energies of two temperatures | 1e-6, relative |

The virial of `"wt"` cannot be compared with differences where a wave of the grid lies at twice the
Fermi wave vector of the reference density. The slope of the kernel is infinite there.

*Other programs.* A program for these equations in NumPy, written before MDAPY's, agrees with
DFTpy 2.2.0 to 2e-7 eV per atom and 7e-5 GPa for `"wt"`, `"lkt"` and `"tf-vw"`, for a perfect and a
distorted crystal of aluminum. MDAPY agrees with this program to 2e-6 eV in the energy of a
distorted cell of four atoms.

ABACUS 3.11.0-beta15 also has `"wt"` and `"ext-wt"`. We ran both programs with the same pseudopotential,
functional and grid for a perfect and a distorted crystal of aluminum with four atoms. The energies
agree to 1e-7 eV for both functionals, and the forces to 1e-5 eV/Å. ABACUS has no stress for
`"ext-wt"`, so the virial rests on the differences of energies alone.

For one atom in a large cube, `"wt"` agrees to 1e-7 eV again, but **`"ext-wt"` does not**: in cubes
of 10, 12, 16 and 20 Å the energy of MDAPY is lower by 0.04, 0.17, 0.01 and 0.02 eV. The functional
is the same, because MDAPY computes ABACUS's energy to 1e-7 eV from the density that ABACUS found (10
and 12 Å). So ABACUS stops at a density that is not the minimum. In MDAPY the minimum is the same from three
different starting densities. We do not know why ABACUS stops there.

*Published numbers* of `"wt"` for aluminum with the same pseudopotential, from [Qiu et al.
(2017)](../reference/references.md#qiu2017) and [Shao et al.
(2020)](../reference/references.md#shao2020):

| fcc aluminum, `"wt"` | MDAPY | Published |
|---|---:|---:|
| lattice constant (Å) | 3.9850 | 3.9849 (Qiu) |
| volume per atom (Å³) | 15.821 | 15.819 (Shao) |
| bulk modulus (GPa) | 85.1 | 85.0 (Shao) |
| vacancy, 107 atoms, relaxed at constant volume (eV) | 1.342 | 1.3456 (Qiu) |

They took the parametrization of Perdew and Zunger for the correlation of the electron gas, MDAPY
that of Perdew and Wang. This moves the energy of the crystal by 0.027 eV per atom, and the lattice
constant and the bulk modulus by no more than 1e-4 Å and 0.1 GPa.

For `"wgc"`, Qiu et al. give a vacancy of 0.7947 eV, and MDAPY 0.793 eV with 107 atoms.
**The lattice constants differ**: theirs is 3.9725 Å, that of MDAPY 3.9690 Å. We do not know
why. In MDAPY the volume of zero pressure is that of least energy. A finer grid, another γ
between 2.2 and 3.2 and a fixed reference density do not give their number. It is found when
the virial leaves out how the expansion about the reference density changes with the volume,
but the vacancy at that lattice constant is then 0.800 eV, farther from theirs.

## A dislocation core in aluminum

The core of the 1/2⟨110⟩ screw dislocation of aluminum, relaxed with a [flexible
boundary](../properties/flexible-boundary.md), is compared with that of [Woodward et al.
(2008)](../reference/references.md#woodward2008), who used the same kind of boundary. This is a
comparison with published numbers. No other program was run on the same input.

| | MDAPY | Woodward et al. |
|---|---|---|
| functional, pseudopotential | PBE, norm-conserving | PW91, ultrasoft |
| cutoff (eV) | 450 | 192 |
| k-points | 1 × 1 × 20 | 1 × 1 × 8 |
| smearing (eV) | Marzari-Vanderbilt, 0.2 | Methfessel-Paxton, 1 |
| atoms, those whose forces vanish | 218, 80 | 437, 129 |
| largest force left (eV/Å) | 2.5e-3 | 5e-3 |
| lattice constant (Å) | 4.034 | 4.041 |
| C11, C12, C44 (GPa) | 118, 59, 34 | 109, 57, 31 |
| **distance of the partials, Nye tensor (Å)** | 4.9 | 5.0 |
| **distance of the partials, displacements (Å)** | 7.3 | 7.5 |

*The Nye tensor.* The distance is that between the two extrema of the edge component, as in the
paper. It says little about the core. In elastic fields whose partials are 2.5, 5 and 7.5 Å
apart, it is 4.7, 4.8 and 5.4 Å. The tensor is known only at the atoms, and between them it was
smoothed with a Gaussian of 1.2 Å. With 0.8 to 2 Å the distance in the relaxed core is 4.8 to
5.7 Å.

*The displacements.* The two numbers have different definitions. That of MDAPY is the `width` of
the [disregistry](../analysis/dislocation-cores.md), from a quarter to three quarters of the
Burgers vector. The paper takes the distance between two groups of three atoms whose arrows turn
one way in the map of the differential displacements. The rows of atoms are 2.47 Å apart along
the glide plane, so its 5.0 and 7.5 Å are two and three rows. The width does follow the core: in
the same three elastic fields it is 3.8, 5.7 and 7.9 Å. The relaxation began at 5.7 Å and ended
at 7.3 Å.

So the core agrees with the published one within the resolution of the two measures, about a row
of atoms. Three things were not tested: another start, a larger cylinder, and how much the
remaining [forces of the surface](../properties/flexible-boundary.md#choose-the-cell), about
0.01 eV/Å, change the core.

## Images of electron microscopes

[`bonding_potential`](../analysis/electron-microscopy.md#bonds) takes the electrons of a crystal
less those of free atoms into the images of an electron microscope. Its structure factors were
compared as those for X-rays, F in electrons, which count the same density. All calculations use
PBE.

**The free atoms.** For B, C, O, Si, Fe, Ni and Cu the all-electron atom of MDAPY has the form
factor of the atom in the PAW file within 0.004 electrons up to 2 1/Å, and for Pt within 0.017.
About 130 files of the libraries that MDAPY reads were compared outside the core: the density of
their atoms is that of MDAPY's atom within 0.052 electrons. A file that is more than 0.06 away
is refused.

**Silicon.** 14 reflections up to (800), F per atom. The all-electron values of WIEN2k and the
measured ones are from the supplement of [Tran, Ehsan and Blaha
(2018)](../reference/references.md#tran2018), and the displacements of the atoms, B = 0.4632 Å²,
from [Lu, Zunger and Deutsch (1993)](../reference/references.md#lu1993). Root mean square
differences, and the largest:

| From | free atoms | norm-conserving | ultrasoft | PAW |
|---|---:|---:|---:|---:|
| WIEN2k | 0.080 (0.183) | 0.0023 (0.0055) | 0.0081 (0.0112) | 0.0081 (0.0113) |
| the experiment | 0.084 (0.185) | 0.0092 (0.0173) | 0.0077 (0.0161) | 0.0077 (0.0161) |

**Copper and MgB<sub>2</sub>.** F against Elk 10.2.4, which has no pseudopotentials, per atom of
Cu and per cell of MgB<sub>2</sub>. For MgB<sub>2</sub> the PAW values contain the one-center
terms, which `bonding_potential` leaves out; in Cu these are 0.0002 electrons:

| Reflection | Elk | PAW | norm-conserving |
|---|---:|---:|---:|
| Cu 111 | 21.730 | 21.729 | 21.721 |
| Cu 200 | 20.409 | 20.407 | 20.401 |
| Cu 220 | 16.708 | 16.703 | 16.710 |
| Cu 311 | 14.788 | 14.782 | 14.797 |
| MgB<sub>2</sub> 001 | 2.196 | 2.194 | 2.190 |
| MgB<sub>2</sub> 100 | 5.797 | 5.796 | 5.793 |
| MgB<sub>2</sub> 101 | 10.756 | 10.755 | 10.757 |
| MgB<sub>2</sub> 002 | 11.906 | 11.904 | 11.911 |
| MgB<sub>2</sub> 110 | 10.751 | 10.750 | 10.755 |

[Wu et al. (2004)](../reference/references.md#wu2004) measured 2.17 ± 0.03 for 001 and 11.80 ±
0.15 for 002. Their own table from WIEN2k has 2.19, 5.78, 10.68 and 11.79 for the first four
reflections. The last two are 0.08 and 0.12 below Elk and MDAPY. The cause was not tested.

**What the spheres leave out.** The one-center terms of PAW change the structure factors for
electrons by 0.06 % in Si, 0.25 % in BN, 0.04 % in graphene, 0.07 % in MgO and 0.2 % in
MgB<sub>2</sub>, and by 0.4 and 0.6 % at the weak reflections 100 and 001 of MgB<sub>2</sub>.
Norm-conserving files differ from PAW with these terms by at most 0.010 electrons, which is 0.6
% for 111 of MgO.

**One sheet of graphene.** The ratio of the intensities of the spots (110) and (100) is 1.10,
and 0.89 from free atoms. [Susi et al. (2019)](../reference/references.md#susi2019) have 1.10
from a DFT density of GPAW, 0.89 from free atoms, and measured 1.04 at 80 kV. For h-BN it is
1.13, and 0.92 from free atoms.

**The wave behind a sheet of h-BN.** abTEM 1.0.9 takes the potential of an all-electron density
from GPAW 24.6.0. Both programs used PBE, 80 kV and atoms at rest. Amplitudes of the exit wave,
times 1000, of abTEM on 240 × 416 points with slices of 0.25 Å, and of MDAPY with
norm-conserving files:

| Beam | abTEM, free atoms | MDAPY, free atoms | abTEM with GPAW | MDAPY with bonds |
|---|---:|---:|---:|---:|
| 100 | 11.211 | 11.176 | 10.198 | 10.179 |
| 110 | 10.548 | 10.543 | 10.703 | 10.678 |
| 200 | 4.296 | 4.297 | 4.535 | 4.525 |
| 210 | 2.631 | 2.635 | 2.646 | 2.642 |

With the bonds the two differ by at most 0.3 %. Slices of 1 Å change the values of abTEM with
GPAW by up to 0.4 %. The free atoms of the two programs are different tables of scattering
factors.

**Atoms that move.** Cells with random displacements were calculated by DFT as they are, and
their change of the potential compared with that of the crystal at rest whose parts move with
the atoms. Root mean square error relative to the change itself, at the waves up to 3 1/Å across
the beam; 1 would be free atoms:

| Cell | displacement along each axis | at the reflections | between them |
|---|---:|---:|---:|
| h-BN sheet, 32 atoms | 0.070 Å | 0.05 | 0.69 |
| MgO, 64 atoms | 0.065 Å | 0.08 | 0.37 |
| Si, 64 atoms | 0.077 Å | 0.26 | 0.82 |

So the change at the reflections is right within 5 % in h-BN, 8 % in MgO and 26 % in Si. Between
them it is right only in part: there, bonds that stretch and bend would need a DFT calculation of
each frame. That part is small against the scattering of the atoms themselves, 2 % in Si, 8 % in
MgO and 10 % in h-BN.
