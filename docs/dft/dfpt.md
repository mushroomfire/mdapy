# Phonons by perturbation theory

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

`phonons` gives the harmonic [phonons](../properties/phonons.md) of the crystal without a supercell:
the response of the bands of the self-consistent field to a displacement of the atoms
that turns from cell to cell with a wave vector **q**, which the cell itself holds
whatever **q** is. The second derivatives of the energy by such displacements, the
dynamical matrix at **q**, are found at every wave vector that a supercell repeats,
and their Fourier sum is the force constants of that supercell, the same that
[`phonons`](../properties/phonons.md) finds by displacing atoms in it. This `phonons` is a
method of an `ElectronicStructure`, the result of [`electronic_structure(system, dft)`](electronic-structure.md); `structure` below is one.

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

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
| `symmetry` | `True` | use the symmetry of the crystal and time reversal: the dynamical matrices only at the wave vectors they do not relate to others, and each of them from the wave vectors of the electrons and the atoms that the operations keeping it do not relate |

The result is a [`Phonons`](../properties/phonons.md#results), as displaced atoms give it: its force
constants are made symmetric in the two atoms and sum to zero over the atoms, so that
a translation of the crystal costs nothing. A metal takes its smearing: the occupations
of its bands respond too, and at Γ the Fermi level with them. A polar crystal takes
the non-analytic correction from its dielectric response, both from the same bands:

<!-- skip-test -->
```python
silicon_carbide = primitive_cell(
    build_crystal("zincblende", 4.36, elements=["Si", "C"])
)
structure = electronic_structure(silicon_carbide, dft)
response = structure.dielectric(10)
polar = structure.phonons(4).with_dielectric(response.epsilon, response.born_charges)
```

The density of the self-consistent field stays fixed, and what it lacks enters the force
constants to first order, where the energy feels it only to second. So `phonons` first
goes on with the field from its density until the density changes by less than 1e-12 eV,
whatever the `tolerance` of the calculator is; the structure keeps that field for all
that is asked of it afterwards. The steps are few, 0.3 to 3 s for two atoms. The wave
vectors of the electrons are those of `mesh` and, for each **q**, those moved by **q**.
For a metal the `mesh` must be a multiple of `supercell`, else the two meshes differ and
can turn frequencies imaginary, of which `phonons` warns
([Convergence](electron-phonon.md#convergence)). With `symmetry` the operations of the
crystal that keep **q**, its [small group](../reference/glossary.md), and those that
take it to −**q**, which time reversal brings back, leave only the wave vectors of the
electrons that they do not relate, and only the atoms that they do not relate are
displaced, each in its three directions: at Γ of silicon 8 wave vectors of a 4 × 4 × 4
mesh instead of 64, and one atom instead of two. The perturbations are solved together
where the memory of the GPU holds them.

A magnetic crystal takes its collinear spins, the `magmoms` of the calculator as numbers:
each spin responds in its own potential, both to the change of the whole density and
of the magnetization, and the Fermi level of a metal is one for the two. Of the
operations of the crystal those that take every atom to an atom of the same first
moment are used, so that an antiferromagnet keeps the lower symmetry of its moments:

<!-- skip-test -->
```python
iron = primitive_cell(build_crystal("bcc", 2.87, elements="Fe"))
dft = DFT(
    1200.0,
    kpoints=(12, 12, 12),
    smearing="marzari-vanderbilt",
    sigma=0.2,
    magmoms={"Fe": 3.0},
    tolerance=1e-9,
)
vibrations = electronic_structure(iron, dft).phonons(4)
```

With ultrasoft pseudopotentials and PAW datasets the density takes its own cutoff
(`ecutrho` of the calculator) and the bands respond on their smooth grid; `symmetry`
then reduces the wave vectors of the phonons alone: the dynamical matrix of each still
comes from the whole mesh of the electrons and every atom, which costs more and gives
the same. At Γ it comes from half of the mesh, one of $\mathbf k$ and $-\mathbf k$, whose
bands are complex conjugates.

### Molecules and surfaces

In a vacuum the response needs a density that does not swing through zero: where it
does, the second derivatives of exchange and correlation, which grow as $|n|^{-2/3}$, do not
describe a displacement of any size. The partial core charge of oxygen does this at a low
density cutoff ([Forces and the grid of the density](convergence.md#forces-and-the-grid-of-the-density)).
For triplet O₂ at 544 eV the matrix at Γ is off from differences of the forces by

| `ecutrho` | LDA (eV/Å²) | PBE (eV/Å²) |
|---|---|---|
| 4 `encut` | 1.0 | 3 to 5 |
| 6 `encut` | 0.1 | 0.2 to 0.3 |
| 8 `encut` | 1e-4 | 4e-3 |
| 12 `encut` | 6e-5 | 2e-4 |

`phonons` warns when more than 0.05 eV/Å² of the response of exchange comes from points
where the density of a spin is negative or changes its sign as an atom moves by 0.01 Å.
Raise `ecutrho` then, to eight times `encut` or more.

The same response gives the matrix elements between the electrons and the phonons of a
metal: [Electron-phonon coupling](electron-phonon.md).

With a calculator of several processes (`comm`, started by `mpirun`, a GPU each) the
wave vectors of the phonons that the symmetry does not relate are shared among them:
each process finds the dynamical matrices of its turn, and every process gets the same
`Phonons`. See [The electronic structure on several GPUs](gpus.md#the-electronic-structure-on-several-gpus).

For now the response takes norm-conserving and ultrasoft pseudopotentials and PAW
datasets, LDA or GGA functionals, without spin or with collinear spins, and a box
periodic in every direction. It refuses, by name and before anything is computed,
spinors (noncollinear `magmoms`, `spin_orbit` or `spin_spiral`), r2SCAN, HSE06, DFT+U
(`hubbard`), `constrain_moments`, `total_magnetization`, `excitation`, `charge` and
`dipole_correction`. The phonons of [displaced atoms](../properties/phonons.md) take any
setting that gives forces.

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

## Definition

The phonons by perturbation theory follow
[Baroni et al. (2001)](../reference/references.md#baroni2001) and, for metals,
[de Gironcoli (1995)](../reference/references.md#degironcoli1995), as Quantum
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
linear in it: the exact second derivatives of the functional by the density and by
$\sigma = |\nabla n|^2$ at every point of the grid, with the gradients of a function of wave
vector $\mathbf q$. $\Delta n^p$ and $\Delta V^p_\mathrm{Hxc}$ depend on each other and are
iterated to self-consistency with mixing, as the field is. The perturbations, the Hartree potential and
the gradients hold the plane waves with $\mathbf q + \mathbf G$ within the cutoff of the
density, those of the supercell that $\mathbf q$ fits. `ph.x` cuts at $\mathbf G$, the
same only at a converged `ecutrho`: cut that way, a matrix of iron at the zone boundary, of up to
60 eV/Å² with a hard core charge at 544 eV, was off from that supercell by 0.93 eV/Å² with
`ecutrho` at 4 times the cutoff and by 0.004 with 6 times
([compared with forces](verification.md#a-wave-vector)). Then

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
of the displacements that the operations mix are mixed as one vector.

With collinear spins each spin has its bands, its $\Delta n^p_\sigma$ and its
$\Delta V^p_{\mathrm{Hxc},\sigma}$: the Hartree potential of the two changes together and
the change of the exchange-correlation potential of each spin by both, with half the
change of the core charge in each; the factor 4 above is 2 for each spin, and at
$\mathbf q = 0$ one shift of the Fermi level keeps the electrons of the two.

With ultrasoft pseudopotentials the bands are orthonormal with the overlap $S$, and the
response follows [Dal Corso (2001)](../reference/references.md#dalcorso2001): $S$ stands
beside $\varepsilon$ and in the projectors of the equations above, the changed bands keep
the bands orthonormal as $S$ moves with the atom, the change of the density takes the
augmentation charges of the changed bands and those that move with the atom, and the
strengths of the projectors change with $\Delta V^p_\mathrm{Hxc}$. With PAW datasets
([Dal Corso, 2010b](../reference/references.md#dalcorso2010b)) the one-center strengths
change too, linearly with the occupations of the pairs of projectors, by the derivatives
of the one-center strengths of the field, central differences along each occupation.

The force constants of the supercell of $N_q$ cells are

$$
C_{Ia,Jb}(\mathbf R) = \frac{1}{N_q} \sum_{\mathbf q} D_{Ia,Jb}(\mathbf q)\, e^{-i\mathbf q\cdot\mathbf R}.
$$
