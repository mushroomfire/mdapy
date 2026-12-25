# The DFT calculator

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

`DFT` computes the energy, the forces and the virial of a periodic cell by Kohn–Sham
density functional theory in plane waves, on a GPU. It is a
[calculator](../simulation/potentials/calculators.md), as the potentials of MDAPY are:
labels of training sets, relaxations, molecular dynamics and properties take it as they
take EAM or NEP. Use it for cells of up to a few hundred atoms where no potential is
known or trusted. [A first calculation](first.md) starts from installing it; this page
lists what it takes and gives.

<!-- skip-test -->
```python
from pathlib import Path

from mdapy.calculators import DFT
from mdapy.io import read, write

dft = DFT(
    600.0,  # eV, the cutoff of the plane waves
    pseudopotentials="pseudo-dojo/nc-sr-04_pbe_standard",  # Al.upf, Ni.upf, ...
    kspacing=0.2,  # 1/Å
    smearing="marzari-vanderbilt",
    sigma=0.1,  # eV
    magmoms={"Ni": 0.6},
)
frames = []
for path in sorted(Path("structures").glob("*.xyz")):
    system = read(path)
    frames.append(dft.compute(system, ("energy", "forces", "virial")).attach(system))
write("train.xyz", frames)  # the energy, virial, forces and parameters of each frame
```

The bands of a crystal at any wave vectors and its density of states follow from its
self-consistent field, as the [electronic structure](electronic-structure.md). The DFT
needs the GPU part of MDAPY, `pip install "mdapy[cuda12]"` on an NVIDIA GPU: see
[Installation](../getting-started/installation.md#on-a-gpu) for AMD GPUs and for
NVIDIA's libraries. Without it, `DFT` raises an error that says what to install.

## Parameters

```text
DFT(encut, *, ecutrho=None, pseudopotentials=None, kpoints=None, kspacing=0.25,
    smearing="gaussian", sigma=0.1, electron_temperature=None, charge=0.0,
    magmoms=None, total_magnetization=None, excitation=None, hubbard=None,
    spin_orbit=False, spin_spiral=None, functional=None, tolerance=1e-6,
    max_iterations=100, mixing=None, magnetic_mixing=1.0, kerker=1.5,
    preconditioner="kerker", bands=None, seed=0, gpu=None,
    restart=False, symmetry=None, moment_radius=None, hirshfeld=False, bader=False,
    hessian=False,
    basis_correction=False, constrain_moments=False, relax_moments=False,
    rescue=False, constraint_strength=1.0, dipole_correction=None, precision="double",
    kernels="mdapy", bands_on_host=False, comm=None, log=None, start=None)
```

### The basis and the sampling

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `encut` | float64 | | eV | the kinetic energy cutoff of the plane waves, as VASP's ENCUT |
| `ecutrho` | float64 | 4 `encut`, 8 with ultrasoft or PAW pseudopotentials | eV | the cutoff of the density, as QE's ecutrho |
| `pseudopotentials` | mapping or path | `$MDAPY_PSEUDO_DIR` | | UPF files by element, or a folder with `{element}.upf` or one `{element}_*.upf` of each element |
| `kpoints` | (3,) int32 | `None` | | a Gamma-centered mesh of k-points |
| `kspacing` | float64 | 0.25 | 1/Å | without `kpoints`, the largest spacing of the mesh, 2π included, as VASP's KSPACING |
| `smearing` | str | `"gaussian"` | | `"gaussian"`, `"fermi-dirac"`, `"methfessel-paxton"` (first order; not with `functional="hse"`), `"marzari-vanderbilt"`, or `"fixed"` for insulators |
| `sigma` | float64 | 0.1 | eV | the width of the smearing |
| `electron_temperature` | float64 | `None` | K | the temperature of the electrons: Fermi-Dirac occupations of the width k<sub>B</sub>T, with the bands they need; `smearing` and `sigma` are left out ([hot electrons](hot-electrons.md)) |
| `charge` | float64 | `0.0` | e | the charge of the cell, positive with electrons removed: the valence electrons less the charge, in a uniform background that makes the cell neutral; the energy is that of the cell as it is, without a correction for its size ([charged cells](charged-cells.md)) |
| `bands` | int32 | `None` | | bands per k-point and spin; by default, for fixed occupations, the occupied ones and 10 % more, at least four more; else the larger of 1.2 N/2 and N/2 + 4 for N electrons, with first `magmoms` of collinear spins at least the number of electrons of the larger spin plus 4, and more where electrons belong above them (`electrons_above`), as with a wide smearing (not with HSE06) |
| `symmetry` | bool | `None` | | the symmetry of the crystal, found by [spglib](https://spglib.readthedocs.io): the irreducible k-points alone, the density, the occupations of the projectors, the forces and the stress made symmetric; with vectors of the moments or spin-orbit coupling that of the magnetic group; the default `None` means `True` |
| `basis_correction` | bool or float64 | `False` | eV per atom | add the Pulay stress to the virial: `True` estimates dE/dln(`encut`) at each computation from two more fields at cutoffs a little higher and lower, a number gives it ([the Pulay stress](convergence.md#the-pulay-stress)) |

### The functional, the spins and the corrections

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `functional` | str | that of the pseudopotentials, as Quantum ESPRESSO takes it | | `"pbe"`, `"pbe_pw"`, `"pbesol"`, `"pbesol_pw"`, `"lda_pw"`, `"lda_pw_mod"`, `"r2scan"` ([the r2SCAN meta-GGA](functionals.md#the-r2scan-meta-gga)) `"hse"` ([the HSE06 hybrid](functionals.md#the-hse06-hybrid)) or, with an `electron_temperature`, `"lda_gdsmfb"` or `"kdt16"` ([free energies for hot electrons](functionals.md#free-energies-for-hot-electrons)) |
| `magmoms` | mapping or (N,) float64 or (N, 3) float64 | `None` | Bohr magneton | the first magnetic moments, by element or one per atom; with numbers the spins are collinear, with vectors noncollinear ([noncollinear magnetism](noncollinear.md#noncollinear-magnetism)); the magnetization stays theirs for the first steps, while the density settles ([the first moments and the magnetic state](magnetism.md#the-first-moments-and-the-magnetic-state)) |
| `total_magnetization` | float64 | `None` | Bohr magneton | hold the magnetic moment of the cell at this value: collinear spins with (N + M) / 2 of the N electrons of spin up and (N − M) / 2 of spin down, each spin with its own Fermi level; `magmoms` still give the first moments; by default the moment is free ([fixed total moment](fixed-moment.md)) |
| `excitation` | mapping of (str, int32) to float64 | `None` | electrons | an excited state: the change of the occupation of orbitals, each a spin and a place counted from the highest occupied band of that spin, such as `{("down", 0): -1, ("down", 1): 1}`; with `smearing="fixed"`, `total_magnetization` and `kpoints=(1, 1, 1)` ([excited states of defects](excited-states.md)) |
| `spin_orbit` | bool | `False` | | spin-orbit coupling on spinors, with fully relativistic pseudopotentials ([spin-orbit coupling](noncollinear.md#spin-orbit-coupling)) |
| `spin_spiral` | (3,) float64 | `None` | | the wave vector **q** of a spin spiral, fractions of the reciprocal lattice vectors: the moments of the cell, `magmoms` of vectors, turned by 2π **q** · **R** about z in the cell at **R** ([spin spirals](spin-spirals.md)) |
| `hubbard` | mapping of str to (str, float64) | `None` | eV | DFT+U: for an element the label of one of its pseudo-orbitals, such as `"3d"`, and U |
| `dipole_correction` | int32 or str | `None` | `0`, `1`, `2`, `"x"`, `"y"`, `"z"` | for a slab, or a molecule, with vacuum along that cell vector: a sawtooth potential cancels the field of the dipoles of its periodic images ([slabs and the dipole correction](slabs.md#slabs-and-the-dipole-correction)) |

### The self-consistent field

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `tolerance` | float64 | 1e-6 | eV | the self-consistent field stops when the energy changes by less, the Hartree energy of the change of the density is below it, and the energies of the input and the output density agree within it (`energy_difference`); forces and virial are corrected for the change left |
| `max_iterations` | int32 | 100 | | the steps of the self-consistent field before it fails |
| `mixing` | float64 | None | | the share of the residual of the density taken at each step; None for 0.7 without spin, as Quantum ESPRESSO, and 0.4 with it |
| `magnetic_mixing` | float64 | 1.0 | | with spin, the share of the residual of the magnetization taken at each step, as VASP's AMIX_MAG |
| `kerker` | float64 | 1.5 | 1/Å | the wave vector of Kerker's preconditioner of the mixing, 0 for none; 3.0 converges large cells of magnetic metals in fewer steps (54 atoms of iron in half), and molecules and slabs, with their vacuum, in more |
| `preconditioner` | str | `"kerker"` | `"kerker"`, `"ldos"` | of the mixing of the total density: `"ldos"` from the local density of states at the Fermi level of each step ([Herbst and Levitt 2021](../reference/references.md#herbst2021)), which screens the metal and not the vacuum or the insulator of a cell: slabs, surfaces, and magnetic alloys whose moments Kerker's lets wander or fall |
| `seed` | int32 | 0 | | seed of the random first bands |
| `restart` | bool or str | `False` | `True`, `"atomic"`, `"second_order"` | start each computation from the bands and the density of the last, as the steps of a relaxation or of molecular dynamics may; `"second_order"` extrapolates the density from the last three computations ([Arias et al. 1992](../reference/references.md#arias1992)), fewer iterations along molecular dynamics; labels of a training set should start cold |
| `start` | path | `None` | | a ground state that `save` wrote, which the first computation starts from ([the ground state in a file](logs.md#the-ground-state-in-a-file)) |

### Moments and charges of the atoms

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `moment_radius` | float64 | `None` | Å | with spin, the radius of the spheres within which the magnetic moment of each atom is integrated; by default half the shortest distance between two atoms of the cell, their periodic images included, the same for all atoms, so that the spheres do not overlap; with `constrain_moments`, the outer radius of the spheres of the constraint |
| `constrain_moments` | bool or str | `False` | `True`, `"exact"`, `"penalty"` | with `magmoms`, hold the moment of each atom, that of a sphere around it, at its value in `magmoms`: `True` or `"exact"` to 1e-4 Bohr magneton, `"penalty"` by the energy `constraint_strength` (M − m)² alone, which leaves M short of m, as Quantum ESPRESSO's `constrained_magnetization = "atomic"`; of noncollinear spins and spin-orbit coupling the vectors ([constrained moments](constraints.md)) |
| `constraint_strength` | float64 | 1.0 | eV per Bohr magneton² | λ, the strength of the constraint |
| `relax_moments` | bool | `False` | | with `magmoms` of collinear spin, relax the moments of a field that does not converge ([relaxing the moments of a field that does not converge](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge)) |
| `rescue` | bool | `False` | | where a field does not converge, start it again with other settings, one after another, until one converges: at the defaults up to 400 steps in place of 100, and with collinear moments that nothing holds up to 4500 ([rescuing a field](scf.md#rescuing-a-field)) |
| `hirshfeld` | bool | `False` | | also Hirshfeld's charge of each atom, and with spin its moment (of magnetized spinors a vector), as the columns `hirshfeld_charge` and `hirshfeld_moment` of a result ([charges and moments of the atoms](charges.md#charges-and-moments-of-the-atoms)) |
| `bader` | bool | `False` | | also Bader's charge, volume and with spin moment of each atom (of magnetized spinors a vector), as the columns `bader_charge`, `bader_volume` and `bader_moment` of a result ([charges and moments of the atoms](charges.md#charges-and-moments-of-the-atoms)) |
| `hessian` | bool | `False` | | also the second derivatives of the energy with the positions of the atoms, and with collinear `magmoms` the change of each moment with them, as the entries `hessian` and `moment_response` of `info`; with spin it needs `moment_radius` ([Hessian labels](hessian-labels.md)) |

### The GPU, the processes and the log

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `gpu` | int32 | `None` | | the GPU of this process, by its index among those it sees; by default the first |
| `precision` | str | `"double"` | `"double"`, `"mixed"`, `"auto"` | `"mixed"` runs the first steps in single precision, for GPUs of little double precision; `"auto"` chooses by the GPU ([precision and kernels](gpus.md#precision-and-kernels)) |
| `kernels` | str | `"mdapy"` | `"mdapy"`, `"vendor"` | whose kernels run on the GPU: MDAPY's own, or the libraries of the vendor; the results agree to rounding ([precision and kernels](gpus.md#precision-and-kernels)) |
| `bands_on_host` | bool | `False` | | keep the bands of every k-point in the memory of the host, each copied to the GPU while it is solved: for many k-points whose bands do not fit on the GPU; the same results, at the cost of the copies; not with `"hse"` or band groups ([bands on the host](gpus.md#bands-on-the-host)) |
| `comm` | mpi4py communicator | `None` | | processes that compute each configuration together, one GPU each, sharing its k-points and spins, and where they are more than those, the plane waves of the bands of each ([many GPUs](gpus.md#many-gpus)); every process calls `compute` with the same system and gets the whole result; without `gpu` each takes the GPU of its rank on its machine |
| `log` | path or stream | `None` | | where every step of the self-consistent field of each computation is written, with the parameters it took ([the log and the parameters of each computation](logs.md#the-log-and-the-parameters-of-each-computation)) |

## Results

| Attribute or method | Meaning |
|---|---|
| `cutoff` | 0: the calculator needs no neighbor list |
| `compute(system, properties, *, neighbors=None)` | the free energy in eV, the forces in eV/Å and, when asked, the virial in eV; `neighbors` is not used |
| `last` | a dict that describes the last computation: see below |
| `log`, `start` | the log and the ground state given |
| `save(path)` | writes the ground state of the last computation ([the ground state in a file](logs.md#the-ground-state-in-a-file)) |

The keys of `last`:

| Key | Type | Unit | Meaning |
|---|---|---|---|
| **Always** | | | |
| `iterations` | int32 | | the steps of the self-consistent field |
| `davidson` | int32 | | the iterations of the eigensolver, summed over the steps, k-points and spins |
| `restarted` | bool | | whether it started from the last computation |
| `fermi` | float64 | eV | the Fermi level; with `total_magnetization` the mean of the two levels, with `smearing="fixed"` the higher of them |
| `charge` | float64 | e | the charge of the cell ([charged cells](charged-cells.md)) |
| `electrons` | float64 | | the electrons of the cell, the valence of its atoms less the charge |
| `top_occupation` | float64 | | the largest occupation of the highest band at any k-point, a fraction of a full band; `electrons_above` tells whether the bands are too few |
| `electrons_above` | float64 | | the electrons of the cell that belong in the bands above the highest: they are held below it, and the energy is too high by about `sigma` for each, or some times that; NaN where those bands are not looked for (vectors of the moments, spin-orbit coupling, HSE06, processes that share the plane waves); there an occupation of the highest band above about 1e-3 says that there may be too few bands |
| `energy_difference` | float64 | eV | the energy of the output density of the last step less that of its input. Where all but this meets `tolerance`, the field goes on for at most 15 steps, not into the last 15 of `max_iterations` (with HSE06, where each costs an exact exchange, for none); if the two still differ by more, the result stands, a warning names the difference, once for a calculator, and the energy may be off by some times as much |
| `bands` | int32 | | the bands of each k-point and spin; of spinors, of each k-point |
| `entropy` | float64 | eV | −TS of the occupations: the free energy that `compute` gives less the energy ([hot electrons](hot-electrons.md)) |
| `core_overlap` | float64 | | how deep the cores of the closest two atoms overlap, 1 − d/(r₁ + r₂) of their distance and the radii where the projectors of their pseudopotentials end; 0 where none do ([shocks and warm dense matter](warm-dense-matter.md#pseudopotentials)) |
| `net_force` | (3,) float64 | eV/Å | the mean force on the atoms, which the forces given have had taken off |
| `kpoints` | (3,) int32 | | the mesh of k-points |
| `grid` | (3,) int32 | | the points of the grid of the density along a, b and c |
| `gpu_memory` | dict of float64 | MiB | the [memory of the GPU](gpus.md#memory-of-the-gpu) at its peak: `in_use`, `reserved` and `device` |
| `provenance` | dict | | what makes labels comparable, below |
| `calculation` | int32 | | its number among the computations of the calculator |
| `parameters` | dict | | every parameter it took ([the log and the parameters of each computation](logs.md#the-log-and-the-parameters-of-each-computation)) |
| `single_steps` | int32 | | with `precision="mixed"`, the steps in single precision |
| `basis_derivative` | float64 | eV per atom | with `basis_correction`, dE/dln(`encut`) ([the Pulay stress](convergence.md#the-pulay-stress)) |
| `basis_correction` | (3, 3) float64 | eV | with `basis_correction`, the virial added |
| `hybrid_steps` | int32 | | with `functional="hse"`, the exact exchanges made ([the HSE06 hybrid](functionals.md#the-hse06-hybrid)) |
| `exchange_energy` | float64 | eV | with `functional="hse"`, the share of the exact exchange |
| **With spin** | | | |
| `magnetization`, `absolute_magnetization` | float64; noncollinear, `magnetization` (3,) float64 | Bohr magneton | of the whole cell |
| `magnetic_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | the magnetization density, spin up minus spin down, within a sphere of `moment_radius` around each atom, in the order of the atoms |
| `moment_radius` | float64 | Å | the radius used |
| `sphere_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | the moments within the spheres of `moment_radius`, also with `constrain_moments`, whose `magnetic_moments` are those of its own spheres |
| `held_steps` | int32 | | the first steps whose magnetization stayed that of `magmoms` |
| `moments_lost` | bool | | whether the moments it started with are gone ([the first moments and the magnetic state](magnetism.md#the-first-moments-and-the-magnetic-state)) |
| **With `spin_spiral`** | | | ([spin spirals](spin-spirals.md)) |
| `spin_spiral` | (3,) float64 | | the wave vector |
| **With `total_magnetization`** | | | ([fixed total moment](fixed-moment.md)) |
| `total_magnetization` | float64 | Bohr magneton | the moment held |
| `fermi_levels` | (2,) float64 | eV | the Fermi levels of spin up and of spin down; NaN of a spin without electrons |
| **With `excitation`** | | | ([excited states](excited-states.md#how-an-orbital-is-followed)) |
| `excitation` | list of dict | | of each orbital: `spin`, `orbital`, `change`, `occupation`, `band`, `energy` (eV) and `overlap` |
| `ground_energy`, `excitation_energy` | float64 | eV | the energy of the ground state at the same positions and that of the excited state above it, where the ground state was computed too |
| **With `constrain_moments`** | | | ([constrained moments](constraints.md)) |
| `magnetic_moments` | | Bohr magneton | those of the spheres of the constraint |
| `constraint_radii` | (N,) float64 | Å | the outer radii of the spheres |
| `constraint_energy` | float64 | eV | the energy of the constraint |
| `constraint_fields` | (N,) float64; noncollinear (N, 3) float64 | eV per Bohr magneton | the fields that hold the moments |
| `constraint_steps` | int32 | | the self-consistent fields run until the moments are held, 1 with `"penalty"` |
| **With `relax_moments`**, after a relaxation | | | |
| `moment_relaxation` | dict | | the largest field of each held field (eV per Bohr magneton), their strengths (eV per Bohr magneton²), their steps and those of the free field |
| **With `rescue`**, after a rescue | | | ([rescuing a field](scf.md#what-the-label-tells)) |
| `rescue` | dict | | the remedy, the steps of each attempt, what the remedy changed and what became of the moments |
| **With `hirshfeld` or `bader`** | | | |
| `hirshfeld_charges`, `bader_charges` | (N,) float64 | elementary charge | the charge of each atom |
| `hirshfeld_moments`, `bader_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | with spin, the moment of each atom |
| `bader_volumes` | (N,) float64 | Å³ | the volume of each atom |
| **With `dipole_correction`** | | | |
| `dipole` | float64 | e·Å | the dipole of the cell across the vacuum, the ions positive |
| **With `hubbard`** | | | ([DFT+U](functionals.md#dftu)) |
| `hubbard_energy` | float64 | eV | the energy of U |
| `hubbard_occupations` | list of (S, 2l + 1, 2l + 1) float64 | | the occupations of the orbitals of each atom with U, a spin channel each; of noncollinear spins (2, 2, 2l + 1, 2l + 1) complex128, the blocks of each pair of spins |

The system must be periodic along a, b and c and have an `element` column. The
energy is the free energy of the smearing, VASP's TOTEN. `provenance` holds
what makes the labels of a set comparable: the SHA-256 of each pseudopotential,
the cutoff, the mesh, the smearing and its width, the functional, the spins, the
grid and the bands. Labels of a set should share them. It also holds the
`kernels`, which changes the results by rounding alone ([precision and kernels](gpus.md#precision-and-kernels)).

The magnetic moments are those of the smooth density on the grid, with the
augmentation charges of ultrasoft and PAW pseudopotentials but not the one-center
corrections of PAW, within spheres that do not overlap: they depend on the radius, and
their sum is less than `magnetization`, which counts the whole cell. Compare them across
labels of a set only with the same `moment_radius`.

## The results in the system

`attach` writes the results into the system, as the results of the
[analyses](../analysis/index.md) go into it: what each atom has becomes a column of its
table, what the cell has an entry of `info`. [Extended XYZ](../reference/formats/extxyz.md)
and [MDAPY](../reference/formats/mdapy.md) files keep both:

<!-- skip-test -->
```python
dft = DFT(600.0, magmoms={"Fe": 2.5}, hirshfeld=True)
frame = dft.compute(cell, ("energy", "forces", "virial")).attach(cell)
frame.table  # element, positions, forces, hirshfeld_charge, hirshfeld_moment, magmoms
frame.info["energy"], frame.info["fermi"], frame.info["magnetization"]
```

| Column | Type | Unit | Computed |
|---|---|---|---|
| `forces` | (3,) float64 | eV/Å | always |
| `magmoms` | float64; noncollinear (3,) float64 | Bohr magneton | with spin: `magnetic_moments` of `last` |
| `mforces` | float64; noncollinear (3,) float64 | eV per Bohr magneton | with `constrain_moments`, and zero with `hessian`: the force on each moment ([labels of the moments](constraints.md#labels-of-the-moments)) |
| `sphere_moment` | float64; noncollinear (3,) float64 | Bohr magneton | with spin: `sphere_moments` of `last`, the same as `magmoms` without `constrain_moments` |
| `hirshfeld_charge`, `hirshfeld_moment` | float64; the moments of spinors (3,) float64 | elementary charge, Bohr magneton | with `hirshfeld`, the moment with spin |
| `bader_charge`, `bader_volume`, `bader_moment` | float64; the moments of spinors (3,) float64 | elementary charge, Å³, Bohr magneton | with `bader`, the moment with spin |

| Entry of `info` | Unit | Computed |
|---|---|---|
| `energy` | eV | always; with `constrain_moments="penalty"` less `constraint_energy` |
| `virial` | eV | when asked |
| `charge` | elementary charge | always: that of the cell, 0 when neutral |
| `fermi` | eV | always |
| `fermi_levels` | eV | with `total_magnetization` |
| `magnetization`, `absolute_magnetization` | Bohr magneton | with spin |
| `constraint_energy` | eV | with `constrain_moments` |
| `hubbard_energy` | eV | with `hubbard` |
| `exchange_energy` | eV | with `functional="hse"` |
| `dipole` | e·Å | with `dipole_correction` |
| `hessian`, `hessian_projected`, `moment_response` | eV/Å², —, Bohr magneton/Å | with `hessian`, the last with spin ([Hessian labels](hessian-labels.md#results)) |
| `rescue` | | with `rescue=True`: `"none"` where the field converged by itself, or the remedy, `"mixing"`, `"preconditioner"` or `"moments"` ([what the label tells](scf.md#what-the-label-tells)) |
| `dft` | | always: [every parameter of the computation](logs.md#what-each-label-keeps), how its field ended and what its moments are |

What tells of the run and not of the cell, such as its steps and the memory of the GPU, is
in `last` alone. Columns and entries the system already had and the computation does not give stay
as they were. The [Bader charges](charges.md#bader-charges-of-a-ground-state), the
[populations](projections.md) and the [Born charges](dielectric.md) of an
`ElectronicStructure` go into a system the same way, by `system.with_columns(result)`.

## Errors

| Raised by | Error | When |
|---|---|---|
| `DFT` | `InvalidParameter` | a cutoff, width, tolerance or mesh that is not positive; an unknown smearing, or `"methfessel-paxton"` with `functional="hse"`; a folder that does not exist |
| `compute` | `InvalidParameter` | a box that is not periodic along a, b and c; an element without a pseudopotential; a moment for each atom of the wrong number |
| | `ValueError` | a Hubbard orbital that is not in the file |
| | `MissingProperty` | no `element` column |
| | `MemoryError` | the GPU runs out of memory; the message gives the memory the bands of every k-point and spin take at most, the memory of the device that is free once the run has stopped and what other processes on the GPU take, and what brings it down: a larger `kspacing`, a lower `encut`, several GPUs sharing the k-points through `comm`, or fewer calculations sharing the GPU |
| | [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed) | the self-consistent field does not converge, the message with its last energies; or with spin it converges to more absolute magnetization than there are electrons, a state no density can have, where its steps ran away (seen with the semicore datasets of nickel of pslibrary in cells of several atoms at the default mixing; 0.2 and 0.3 keep them); `rescue=True` tries [other settings](scf.md#rescuing-a-field) before it raises |

## Sections that moved

This page held the whole DFT until the documentation became parts. Its sections are
now pages of their own:

- [How the results compare with Quantum ESPRESSO](verification.md#the-calculator-against-quantum-espresso){#how-the-results-compare-with-quantum-espresso}
- [What it computes](functionals.md#definition){#what-it-computes}
- [The r2SCAN meta-GGA](functionals.md#the-r2scan-meta-gga){#the-r2scan-meta-gga}
- [The HSE06 hybrid](functionals.md#the-hse06-hybrid){#the-hse06-hybrid}
- [The Pulay stress](convergence.md#the-pulay-stress){#the-pulay-stress}
- [When the self-consistent field does not converge](scf.md){#when-the-self-consistent-field-does-not-converge}
- [The log and the parameters of each computation](logs.md#the-log-and-the-parameters-of-each-computation){#the-log-and-the-parameters-of-each-computation}
- [What each label keeps](logs.md#what-each-label-keeps){#what-each-label-keeps}
- [The ground state in a file](logs.md#the-ground-state-in-a-file){#the-ground-state-in-a-file}
- [In molecular dynamics](logs.md#in-molecular-dynamics){#in-molecular-dynamics}
- [Many GPUs](gpus.md#many-gpus){#many-gpus}
- [Memory of the GPU](gpus.md#memory-of-the-gpu){#memory-of-the-gpu}
- [The first moments and the magnetic state](magnetism.md#the-first-moments-and-the-magnetic-state){#the-first-moments-and-the-magnetic-state}
- [Moments held by a constraint](constraints.md){#moments-held-by-a-constraint}
- [A fixed total moment](fixed-moment.md){#a-fixed-total-moment}
- [Excited states of defects](excited-states.md){#excited-states-of-defects}
- [Relaxing the moments of a field that does not converge](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge){#relaxing-the-moments-of-a-field-that-does-not-converge}
- [Noncollinear magnetism](noncollinear.md#noncollinear-magnetism){#noncollinear-magnetism}
- [Spin-orbit coupling](noncollinear.md#spin-orbit-coupling){#spin-orbit-coupling}
- [Charges and moments of the atoms](charges.md){#charges-and-moments-of-the-atoms}
- [Slabs and the dipole correction](slabs.md#slabs-and-the-dipole-correction){#slabs-and-the-dipole-correction}
