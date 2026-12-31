# The DFT calculator

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

`DFT` computes the energy, the forces and the virial of a periodic cell on a GPU, by
Kohn–Sham density functional theory in plane waves. It is a
[calculator](../simulation/potentials/calculators.md) like the potentials of MDAPY, so
training sets, relaxations, molecular dynamics and properties use it just as they use EAM
or NEP. It suits cells of up to a few hundred atoms for which there is no potential, or
none you trust.

If you have not used it yet, start with [A first calculation](first.md), which begins with
the installation. This page is the reference: it lists all parameters, results and errors.
The example labels a folder of structures for a training set:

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

For the bands and the density of states of a crystal, pass the calculator to
[`electronic_structure`](electronic-structure.md). The DFT needs the GPU part of MDAPY,
which [Installation](../getting-started/installation.md#on-a-gpu) explains for NVIDIA and
AMD GPUs. If it is missing, `DFT` raises an error that says what to install.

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
| `encut` | float64 | | eV | the kinetic energy cutoff of the plane waves, ENCUT in VASP |
| `ecutrho` | float64 | 4 `encut`, 8 with ultrasoft or PAW pseudopotentials | eV | the cutoff of the density, `ecutrho` in Quantum ESPRESSO |
| `pseudopotentials` | mapping or path | `$MDAPY_PSEUDO_DIR` | | a UPF file or a [local psp8 file](functionals.md#local-pseudopotentials) for each element, or a folder with one file for each element, named `{element}.upf`, `{element}_*.upf`, `{element}.*.upf` or `{element}-*.upf` in upper or lower case |
| `kpoints` | (3,) int32 | `None` | | a Gamma-centered mesh of k-points |
| `kspacing` | float64 | 0.25 | 1/Å | used if `kpoints` is not given: the largest spacing of the mesh, 2π included, KSPACING in VASP |
| `smearing` | str | `"gaussian"` | | `"gaussian"`, `"fermi-dirac"`, `"methfessel-paxton"` (first order; not with `functional="hse"`), `"marzari-vanderbilt"`, or `"fixed"` for insulators |
| `sigma` | float64 | 0.1 | eV | the width of the smearing |
| `electron_temperature` | float64 | `None` | K | the temperature of the electrons. The occupations are then Fermi-Dirac with the width k<sub>B</sub>T, as many bands are used as they need, and `smearing` and `sigma` are left out ([hot electrons](hot-electrons.md)) |
| `charge` | float64 | `0.0` | e | the charge of the cell, positive if electrons are removed. A uniform background keeps the cell neutral. The energy is not corrected for the size of the cell ([charged cells](charged-cells.md)) |
| `bands` | int32 | `None` | | bands per k-point and spin. The default with fixed occupations is the occupied bands and 10 % more, at least four more. Otherwise it is the larger of 1.2 N/2 and N/2 + 4 for N electrons, and with collinear starting `magmoms` at least the number of electrons of the larger spin plus 4. Except with HSE06, MDAPY adds bands if electrons belong above them (`electrons_above`), as with a wide smearing |
| `symmetry` | bool | `None` | | whether to use the symmetry of the crystal, which [spglib](https://spglib.readthedocs.io) finds. MDAPY then solves only the irreducible k-points and makes the density, the occupations of the projectors, the forces and the stress symmetric. With noncollinear moments or spin-orbit coupling it uses the magnetic group. The default `None` means `True` |
| `basis_correction` | bool or float64 | `False` | eV per atom | add the Pulay stress to the virial. It follows from dE/dln(`encut`): `True` estimates this in each calculation from two more self-consistent fields at slightly higher and lower cutoffs, a number sets it directly ([the Pulay stress](convergence.md#the-pulay-stress)) |

### The functional, the spins and the corrections

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `functional` | str | the functional of the pseudopotentials, as in Quantum ESPRESSO | | `"pbe"`, `"pbe_pw"`, `"pbesol"`, `"pbesol_pw"`, `"lda_pw"`, `"lda_pw_mod"`, `"r2scan"` ([the r2SCAN meta-GGA](functionals.md#the-r2scan-meta-gga)), `"hse"` ([the HSE06 hybrid](functionals.md#the-hse06-hybrid)) or, with an `electron_temperature`, `"lda_gdsmfb"` or `"kdt16"` ([free energies for hot electrons](functionals.md#free-energies-for-hot-electrons)) |
| `magmoms` | mapping or (N,) float64 or (N, 3) float64 | `None` | Bohr magneton | the starting magnetic moments, by element or one per atom. Numbers make the spins collinear, vectors make them noncollinear ([noncollinear magnetism](noncollinear.md#noncollinear-magnetism)). The magnetization is kept at these moments for the first steps, while the density settles ([the first moments and the magnetic state](magnetism.md#the-first-moments-and-the-magnetic-state)) |
| `total_magnetization` | float64 | `None` | Bohr magneton | hold the magnetic moment M of the cell at this value. Of the N electrons, (N + M) / 2 then have spin up and (N − M) / 2 spin down, collinear, and each spin has its own Fermi level. `magmoms` still sets the starting moments. By default the moment is free ([fixed total moment](fixed-moment.md)) |
| `excitation` | mapping of (str, int32) to float64 | `None` | electrons | compute an excited state by changing the occupation of orbitals. Each orbital is named by its spin and its place counted from the highest occupied band of that spin, as in `{("down", 0): -1, ("down", 1): 1}`. Needs `smearing="fixed"`, `total_magnetization` and `kpoints=(1, 1, 1)` ([excited states of defects](excited-states.md)) |
| `spin_orbit` | bool | `False` | | include spin-orbit coupling, with fully relativistic pseudopotentials; the bands are then spinors ([spin-orbit coupling](noncollinear.md#spin-orbit-coupling)) |
| `spin_spiral` | (3,) float64 | `None` | | the wave vector **q** of a spin spiral, in fractions of the reciprocal lattice vectors. The moments of the cell, given as vectors in `magmoms`, are turned about z by 2π **q** · **R** in the cell at **R** ([spin spirals](spin-spirals.md)) |
| `hubbard` | mapping of str to (str, float64) | `None` | eV | DFT+U: for each element, the label of one of its pseudo-orbitals, such as `"3d"`, and the value of U ([DFT+U](functionals.md#dftu)) |
| `dipole_correction` | int32 or str | `None` | `0`, `1`, `2`, `"x"`, `"y"`, `"z"` | for a slab or a molecule with vacuum along this cell vector: add a sawtooth potential that cancels the field of the periodic images of its dipole ([slabs and the dipole correction](slabs.md#slabs-and-the-dipole-correction)) |

### The self-consistent field

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `tolerance` | float64 | 1e-6 | eV | when the self-consistent field stops. The energy must change by less than this, the Hartree energy of the change of the density must be below it, and the energies of the input and the output density must agree within it (`energy_difference`). Forces and virial are corrected for the small change that is left |
| `max_iterations` | int32 | 100 | | the most steps of the self-consistent field; if it has not converged by then, `compute` raises `CalculationFailed` |
| `mixing` | float64 | None | | the share of the residual of the density that each step adds. None means 0.7 without spin, as in Quantum ESPRESSO, and 0.4 with spin |
| `magnetic_mixing` | float64 | 1.0 | | with spin, the share of the residual of the magnetization that each step adds, AMIX_MAG in VASP |
| `kerker` | float64 | 1.5 | 1/Å | the wave vector of the Kerker preconditioner of the mixing, 0 for none. With 3.0, large cells of magnetic metals converge in fewer steps (54 atoms of iron in half as many), but molecules and slabs, which have vacuum, need more |
| `preconditioner` | str | `"kerker"` | `"kerker"`, `"ldos"` | the preconditioner for the mixing of the total density. `"ldos"` uses the local density of states at the Fermi level in each step ([Herbst and Levitt 2021](../reference/references.md#herbst2021)), so it screens the metal in a cell but not the vacuum or the insulator. It helps with slabs and surfaces, and with magnetic alloys whose moments wander or fall with `"kerker"` |
| `seed` | int32 | 0 | | the seed of the random numbers in the starting bands |
| `restart` | bool or str | `False` | `True`, `"atomic"`, `"second_order"` | start each calculation from the bands and the density of the previous one, which suits the steps of a relaxation or of molecular dynamics. `"second_order"` extrapolates the density from the last three calculations ([Arias et al. 1992](../reference/references.md#arias1992)) and saves iterations in molecular dynamics. Leave it off for the labels of a training set |
| `start` | path | `None` | | a file written by `save`; the first calculation starts from the ground state in it ([the ground state in a file](logs.md#the-ground-state-in-a-file)) |

### Moments and charges of the atoms

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `moment_radius` | float64 | `None` | Å | with spin, the radius of the sphere around each atom in which its magnetic moment is integrated. The default is half the shortest distance between two atoms, counting periodic images. It is the same for all atoms, so the spheres do not overlap. With `constrain_moments` this is the outer radius of the spheres of the constraint |
| `constrain_moments` | bool or str | `False` | `True`, `"exact"`, `"penalty"` | hold the moment M of each atom, integrated in a sphere around it, at its value m in `magmoms`. `True` or `"exact"` reaches it to 1e-4 Bohr magneton. `"penalty"` only adds the energy `constraint_strength` (M − m)², so M stays short of m, as with `constrained_magnetization = "atomic"` in Quantum ESPRESSO. With noncollinear spins or spin-orbit coupling the whole vectors are held ([constrained moments](constraints.md)) |
| `constraint_strength` | float64 | 1.0 | eV per Bohr magneton² | λ, the strength of the constraint |
| `relax_moments` | bool | `False` | | if a self-consistent field with collinear `magmoms` does not converge, relax its moments ([relaxing the moments of a field that does not converge](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge)) |
| `rescue` | bool | `False` | | if a self-consistent field does not converge, start it again with other settings, one after another, until one converges. At the defaults this takes up to 400 steps instead of 100, or up to 4500 with collinear moments that are not held ([rescuing a field](scf.md#rescuing-a-field)) |
| `hirshfeld` | bool | `False` | | also compute the Hirshfeld charge of each atom and with spin its moment, which is a vector for noncollinear moments. The result has them as the columns `hirshfeld_charge` and `hirshfeld_moment` ([charges and moments of the atoms](charges.md#charges-and-moments-of-the-atoms)) |
| `bader` | bool | `False` | | also compute the Bader charge and volume of each atom and with spin its moment, which is a vector for noncollinear moments. The result has them as the columns `bader_charge`, `bader_volume` and `bader_moment` ([charges and moments of the atoms](charges.md#charges-and-moments-of-the-atoms)) |
| `hessian` | bool | `False` | | also compute the second derivatives of the energy with respect to the positions of the atoms, and with collinear `magmoms` how each moment changes with them. They become the entries `hessian` and `moment_response` of `info`. With spin this needs `moment_radius` ([Hessian labels](hessian-labels.md)) |

### The GPU, the processes and the log

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `gpu` | int32 | `None` | | the index of the GPU to use, among those that this process sees; by default the first |
| `precision` | str | `"double"` | `"double"`, `"mixed"`, `"auto"` | `"mixed"` runs the first steps in single precision, which helps on GPUs that are slow in double precision. `"auto"` chooses for your GPU ([precision and kernels](gpus.md#precision-and-kernels)) |
| `kernels` | str | `"mdapy"` | `"mdapy"`, `"vendor"` | whether MDAPY's own kernels or the libraries of the GPU vendor run. The results agree to rounding ([precision and kernels](gpus.md#precision-and-kernels)) |
| `bands_on_host` | bool | `False` | | keep the bands of all k-points in the memory of the host and copy each to the GPU only while it is solved. Use it if the bands of many k-points do not fit on the GPU. The results are the same, only the copies take time. Not with `"hse"` or band groups ([bands on the host](gpus.md#bands-on-the-host)) |
| `comm` | mpi4py communicator | `None` | | processes that compute each configuration together, with one GPU each ([many GPUs](gpus.md#many-gpus)). They share the k-points and spins, and if there are more processes than those, also the plane waves of the bands. Every process calls `compute` with the same system and gets the whole result. Without `gpu`, each takes the GPU that matches its rank on its machine |
| `log` | path or stream | `None` | | where to write the steps of every self-consistent field, with the parameters of each calculation ([the log and the parameters of each computation](logs.md#the-log-and-the-parameters-of-each-computation)) |

## Results

| Attribute or method | Meaning |
|---|---|
| `cutoff` | 0, because the calculator needs no neighbor list |
| `compute(system, properties, *, neighbors=None)` | the free energy in eV, the forces in eV/Å and, if you ask for it, the virial in eV; `neighbors` is not used |
| `last` | a dict that describes the last calculation, listed below |
| `log`, `start` | the log and the ground state that you passed |
| `save(path)` | writes the ground state of the last calculation to a file ([the ground state in a file](logs.md#the-ground-state-in-a-file)) |

The keys of `last`:

| Key | Type | Unit | Meaning |
|---|---|---|---|
| **Always** | | | |
| `iterations` | int32 | | the number of steps of the self-consistent field |
| `davidson` | int32 | | the iterations of the eigensolver, summed over the steps, k-points and spins |
| `restarted` | bool | | whether it started from the previous calculation |
| `operations` | int32 | | the number of symmetry operations that were used, 1 without symmetry |
| `fermi` | float64 | eV | the Fermi level; with `total_magnetization` the mean of the levels of the two spins, or with `smearing="fixed"` the higher one |
| `charge` | float64 | e | the charge of the cell ([charged cells](charged-cells.md)) |
| `electrons` | float64 | | the number of electrons in the cell: the valence electrons of its atoms minus the charge |
| `top_occupation` | float64 | | the largest occupation of the highest band at any k-point, as a fraction of a full band. Whether there are too few bands, `electrons_above` tells better |
| `electrons_above` | float64 | | how many electrons belong into bands above the highest one computed. They are kept in lower bands instead, which makes the energy too high by about `sigma` for each, or by a few times that. It is NaN if MDAPY does not look for those bands: with noncollinear moments, spin-orbit coupling, HSE06, or processes that share the plane waves. In these cases a `top_occupation` above about 1e-3 means that there may be too few bands |
| `energy_difference` | float64 | eV | the energy of the output density of the last step minus that of its input density. If everything else already meets `tolerance`, the calculation goes on for at most 15 more steps to bring this below it too, but not into the last 15 steps of `max_iterations`, and with HSE06, where each step costs an exact exchange, not at all. If the two still differ by more, the result is kept and a warning, shown once per calculator, gives the difference. The energy may then be wrong by a few times as much |
| `bands` | int32 | | the number of bands for each k-point and spin; with spinors, for each k-point |
| `entropy` | float64 | eV | −TS of the occupations, which is the free energy that `compute` returns minus the internal energy ([hot electrons](hot-electrons.md)) |
| `xc_entropy` | float64 | eV | the part of `entropy` that comes from exchange and correlation, with a [functional that depends on the temperature](functionals.md#free-energies-for-hot-electrons); otherwise 0 |
| `core_overlap` | float64 | | how far the cores of two atoms overlap: 1 − d/(r₁ + r₂), with their distance d and the radii r₁ and r₂ at which the projectors of their pseudopotentials end, for the pair that overlaps most; 0 if none do ([shocks and warm dense matter](warm-dense-matter.md#pseudopotentials)) |
| `net_force` | (3,) float64 | eV/Å | the mean force on the atoms, which MDAPY has subtracted from the forces |
| `kpoints` | (3,) int32 | | the mesh of k-points |
| `grid` | (3,) int32 | | the number of points of the density grid along a, b and c |
| `gpu_memory` | dict of float64 | MiB | the peak use of [GPU memory](gpus.md#memory-of-the-gpu): `in_use`, `reserved` and `device` |
| `provenance` | dict | | what two labels must share to be comparable, see below |
| `calculation` | int32 | | the number of this calculation, counted from the first of the calculator |
| `parameters` | dict | | every parameter it used ([the log and the parameters of each computation](logs.md#the-log-and-the-parameters-of-each-computation)) |
| `single_steps` | int32 | | with `precision="mixed"`, the number of steps in single precision |
| `basis_derivative` | float64 | eV per atom | with `basis_correction`, dE/dln(`encut`) ([the Pulay stress](convergence.md#the-pulay-stress)) |
| `basis_correction` | (3, 3) float64 | eV | with `basis_correction`, the virial that was added |
| `hybrid_steps` | int32 | | with `functional="hse"`, how often the exact exchange was built ([the HSE06 hybrid](functionals.md#the-hse06-hybrid)) |
| `exchange_energy` | float64 | eV | with `functional="hse"`, the part of the energy that is exact exchange |
| **With spin** | | | |
| `magnetization`, `absolute_magnetization` | float64; noncollinear, `magnetization` (3,) float64 | Bohr magneton | the integrals of the magnetization and of its absolute value over the whole cell |
| `magnetic_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | the moment of each atom: the magnetization density, spin up minus spin down, integrated in a sphere of `moment_radius` around it |
| `moment_radius` | float64 | Å | the radius that was used |
| `sphere_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | the moments in the spheres of `moment_radius`. They differ from `magnetic_moments` with `constrain_moments` and with `hessian`, which use spheres of their own |
| `held_steps` | int32 | | for how many steps at the start the magnetization was kept at `magmoms` |
| `moments_lost` | bool | | whether the starting moments have vanished ([the first moments and the magnetic state](magnetism.md#the-first-moments-and-the-magnetic-state)) |
| **With `electron_temperature`** | | | ([hot electrons](hot-electrons.md#electrons-above-the-bands)) |
| `free_gas` | dict | | what the electrons above the bands add to the energy, the entropy and the pressure; `None` where they are left out |
| **With `spin_spiral`** | | | ([spin spirals](spin-spirals.md)) |
| `spin_spiral` | (3,) float64 | | the wave vector |
| **With `total_magnetization`** | | | ([fixed total moment](fixed-moment.md)) |
| `total_magnetization` | float64 | Bohr magneton | the moment that was held |
| `fermi_levels` | (2,) float64 | eV | the Fermi levels of spin up and spin down; NaN for a spin without electrons |
| **With `excitation`** | | | ([excited states](excited-states.md#how-an-orbital-is-followed)) |
| `excitation` | list of dict | | for each orbital: `spin`, `orbital`, `change`, `occupation`, `band`, `energy` (eV) and `overlap` |
| `ground_energy`, `excitation_energy` | float64 | eV | the energy of the ground state at the same positions, and how far the excited state lies above it; only if the ground state was computed too |
| **With `constrain_moments`** | | | ([constrained moments](constraints.md)) |
| `magnetic_moments` | | Bohr magneton | the moments in the spheres of the constraint |
| `constraint_radii` | (N,) float64 | Å | the outer radii of the spheres |
| `constraint_energy` | float64 | eV | the energy of the constraint |
| `constraint_fields` | (N,) float64; noncollinear (N, 3) float64 | eV per Bohr magneton | the fields that hold the moments |
| `constraint_steps` | int32 | | how many self-consistent fields were needed to reach the moments; 1 with `"penalty"` |
| **With `relax_moments`**, after a relaxation | | | |
| `moment_relaxation` | dict | | a record of the relaxation. For each calculation with held moments it has the largest constraint field (eV per Bohr magneton), the strength of the constraint (eV per Bohr magneton²) and the number of steps, and at the end the steps of the calculation with free moments |
| **With `rescue`**, after a rescue | | | ([rescuing a field](scf.md#what-the-label-tells)) |
| `rescue` | dict | | the remedy that worked, the steps of each attempt, what the remedy changed and what became of the moments |
| **With `hirshfeld` or `bader`** | | | |
| `hirshfeld_charges`, `bader_charges` | (N,) float64 | elementary charge | the charge of each atom |
| `hirshfeld_moments`, `bader_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | with spin, the moment of each atom |
| `bader_volumes` | (N,) float64 | Å³ | the volume of each atom |
| **With `dipole_correction`** | | | |
| `dipole` | float64 | e·Å | the dipole of the cell across the vacuum, with the ions counted as positive |
| **With `hubbard`** | | | ([DFT+U](functionals.md#dftu)) |
| `hubbard_energy` | float64 | eV | the energy of U |
| `hubbard_occupations` | list of (S, 2l + 1, 2l + 1) float64 | | for each atom with U, the occupations of its orbitals in each spin channel; with noncollinear spins (2, 2, 2l + 1, 2l + 1) complex128, one block for each pair of spins |

The system must have an `element` column. Plane waves repeat the box in every direction. Along a
vector that is not periodic, for a sheet, a slab or a molecule, the atoms must therefore leave
at least 10 Å empty, and one k-point is used. The energy is the
free energy of the smearing, called TOTEN in VASP.

The labels of a training set are comparable only if they were computed alike. `provenance`
contains what they should share: the SHA-256 of each pseudopotential, the cutoff, the
mesh, the smearing and its width, the functional, U, the spins, the grid and the bands. It
also contains the `kernels`, but these change the results only by rounding ([precision and
kernels](gpus.md#precision-and-kernels)).

The magnetic moments come from the smooth density on the grid. For ultrasoft and PAW
pseudopotentials it includes the augmentation charges, but not the one-center corrections
of PAW. The moments depend on the radius of the spheres. The spheres do not fill the cell,
so the sum of the moments differs from `magnetization`, which counts the whole cell.
Compare moments between the labels of a set only if they share the same `moment_radius`.

## The results in the system

`attach` writes the results into the system, just as the [analyses](../analysis/index.md)
do. A value for each atom becomes a column of the table, and a value for the whole cell
becomes an entry of `info`. If you write the system to an [extended
XYZ](../reference/formats/extxyz.md) or [MDAPY](../reference/formats/mdapy.md) file, both
are kept:

<!-- skip-test -->
```python
dft = DFT(600.0, magmoms={"Fe": 2.5}, hirshfeld=True)
frame = dft.compute(cell, ("energy", "forces", "virial")).attach(cell)
frame.table  # element, positions, forces, hirshfeld_charge, hirshfeld_moment, magmoms
frame.info["energy"], frame.info["fermi"], frame.info["magnetization"]
```

| Column | Type | Unit | Present |
|---|---|---|---|
| `forces` | (3,) float64 | eV/Å | always |
| `magmoms` | float64; noncollinear (3,) float64 | Bohr magneton | with spin: `magnetic_moments` of `last` |
| `mforces` | float64; noncollinear (3,) float64 | eV per Bohr magneton | the force on each moment: with `constrain_moments`, and zero with `hessian` ([labels of the moments](constraints.md#labels-of-the-moments)) |
| `sphere_moment` | float64; noncollinear (3,) float64 | Bohr magneton | with spin: `sphere_moments` of `last`, equal to `magmoms` unless `constrain_moments` or `hessian` is set |
| `hirshfeld_charge`, `hirshfeld_moment` | float64; the moments of spinors (3,) float64 | elementary charge, Bohr magneton | with `hirshfeld`; the moment only with spin |
| `bader_charge`, `bader_volume`, `bader_moment` | float64; the moments of spinors (3,) float64 | elementary charge, Å³, Bohr magneton | with `bader`; the moment only with spin |

| Entry of `info` | Unit | Present |
|---|---|---|
| `energy` | eV | always; with `constrain_moments="penalty"`, `constraint_energy` is subtracted |
| `virial` | eV | if you asked for it |
| `entropy_term` | eV | with `electron_temperature`: −TS of the electrons, `entropy` of `last` |
| `charge` | elementary charge | always: the charge of the cell, 0 if it is neutral |
| `fermi` | eV | always |
| `fermi_levels` | eV | with `total_magnetization` |
| `magnetization`, `absolute_magnetization` | Bohr magneton | with spin |
| `constraint_energy` | eV | with `constrain_moments` |
| `hubbard_energy` | eV | with `hubbard` |
| `exchange_energy` | eV | with `functional="hse"` |
| `dipole` | e·Å | with `dipole_correction` |
| `hessian`, `hessian_projected`, `moment_response` | eV/Å², —, Bohr magneton/Å | with `hessian`; the last only with spin ([Hessian labels](hessian-labels.md#results)) |
| `rescue` | | with `rescue=True`: `"none"` if the calculation converged by itself, otherwise the remedy, `"mixing"`, `"preconditioner"` or `"moments"` ([what the label tells](scf.md#what-the-label-tells)) |
| `dft` | | always: [every parameter of the calculation](logs.md#what-each-label-keeps), how it converged and how its moments are defined |

Values that describe the run rather than the cell, such as the number of steps and the GPU
memory, are only in `last`. Columns and entries that the system already had stay as they
were unless the calculation computes them. The [Bader
charges](charges.md#bader-charges-of-a-ground-state), the [populations](projections.md)
and the [Born charges](dielectric.md) of an `ElectronicStructure` also go into a system,
with `system.with_columns(result)`.

## Errors

| Raised by | Error | When |
|---|---|---|
| `DFT` | `InvalidParameter` | a cutoff, width, tolerance or mesh that is not positive; an unknown smearing, or `"methfessel-paxton"` with `functional="hse"`; a folder that does not exist |
| `compute` | `InvalidParameter` | less than 10 Å of vacuum along a vector that is not periodic, or several `kpoints` along it; an element without a pseudopotential; a list of moments whose length is not the number of atoms |
| | `ValueError` | the pseudopotential does not contain the orbital named in `hubbard` |
| | `MissingProperty` | the system has no `element` column |
| | `MemoryError` | the GPU runs out of memory. The message says how much the bands take at most, how much is free after the run has stopped and how much other processes use. It also says what helps: a larger `kspacing`, a lower `encut`, sharing the k-points among several GPUs with `comm`, or running fewer calculations on the same GPU |
| | [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed) | the self-consistent field does not converge; the message contains the last energies. With spin also if the steps ran away and the absolute magnetization is larger than the number of electrons, which no density can have. This was seen with the semicore datasets of nickel from pslibrary in cells of several atoms at the default mixing, and a `mixing` of 0.2 or 0.3 prevents it. `rescue=True` tries [other settings](scf.md#rescuing-a-field) before it raises the error |

## Sections that moved

This page once contained the whole documentation of the DFT. If an old link brought you
here, its sections are now on these pages:

- [How the results compare with Quantum
  ESPRESSO](verification.md#the-calculator-against-quantum-espresso){#how-the-results-compare-with-quantum-espresso}
- [What it computes](functionals.md#definition){#what-it-computes}
- [The r2SCAN meta-GGA](functionals.md#the-r2scan-meta-gga){#the-r2scan-meta-gga}
- [The HSE06 hybrid](functionals.md#the-hse06-hybrid){#the-hse06-hybrid}
- [The Pulay stress](convergence.md#the-pulay-stress){#the-pulay-stress}
- [When the self-consistent field does not
  converge](scf.md){#when-the-self-consistent-field-does-not-converge}
- [The log and the parameters of each
  computation](logs.md#the-log-and-the-parameters-of-each-computation){#the-log-and-the-parameters-of-each-computation}
- [What each label keeps](logs.md#what-each-label-keeps){#what-each-label-keeps}
- [The ground state in a
  file](logs.md#the-ground-state-in-a-file){#the-ground-state-in-a-file}
- [In molecular dynamics](logs.md#in-molecular-dynamics){#in-molecular-dynamics}
- [Many GPUs](gpus.md#many-gpus){#many-gpus}
- [Memory of the GPU](gpus.md#memory-of-the-gpu){#memory-of-the-gpu}
- [The first moments and the magnetic
  state](magnetism.md#the-first-moments-and-the-magnetic-state){#the-first-moments-and-the-magnetic-state}
- [Moments held by a constraint](constraints.md){#moments-held-by-a-constraint}
- [A fixed total moment](fixed-moment.md){#a-fixed-total-moment}
- [Excited states of defects](excited-states.md){#excited-states-of-defects}
- [Relaxing the moments of a field that does not
  converge](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge){#relaxing-the-moments-of-a-field-that-does-not-converge}
- [Noncollinear magnetism](noncollinear.md#noncollinear-magnetism){#noncollinear-magnetism}
- [Spin-orbit coupling](noncollinear.md#spin-orbit-coupling){#spin-orbit-coupling}
- [Charges and moments of the atoms](charges.md){#charges-and-moments-of-the-atoms}
- [Slabs and the dipole
  correction](slabs.md#slabs-and-the-dipole-correction){#slabs-and-the-dipole-correction}
