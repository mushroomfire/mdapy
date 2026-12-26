# Phonons by perturbation theory

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

`phonons` computes the harmonic [phonons](../properties/phonons.md) of a crystal without
building a supercell. It uses density-functional perturbation theory: a displacement of
the atoms with wave vector **q**, whose phase changes from cell to cell, changes the
bands, and this response can be computed in the cell itself for any **q**.

The response gives the dynamical matrix at **q**, the second derivatives of the energy
with respect to such displacements. `phonons` computes it at every wave vector that fits
into the supercell you name. The Fourier sum of these matrices is the force constants of
that supercell, the same that [displaced atoms](../properties/phonons.md) in it would
give.

`phonons` is a method of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns, called `structure`
below.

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

*Phonon bands (left) and phonon density of states (right) of silicon with PBE. They come
from the dynamical matrices at 8 wave vectors, to which symmetry reduces the 64 of
4 × 4 × 4 cells.*

| Parameter | Default | Meaning |
|---|---|---|
| `supercell` | — | repeats of the cell along its vectors, one count or three; the dynamical matrices are computed at the wave vectors (i/n₁, j/n₂, k/n₃), and the force constants are those of this supercell |
| `mesh` | the mesh of the self-consistent calculation | wave vectors of the electrons along each reciprocal lattice vector, one count or three, on a mesh through Γ |
| `symmetry` | `True` | use the symmetry of the crystal and time reversal, so that only wave vectors and atoms that no operation relates to each other are computed |

The result is a [`Phonons`](../properties/phonons.md#results), the same object that
displaced atoms give. Its force constants are symmetric in the two atoms and sum to zero
over the atoms, so that a translation of the whole crystal costs no energy.

A metal keeps its smearing: the occupations of its bands respond to the displacement too,
and so does the Fermi level at Γ. For a polar crystal, add the non-analytic correction.
The dielectric tensor and the Born charges that it needs come from the same `structure`:

<!-- skip-test -->
```python
silicon_carbide = primitive_cell(
    build_crystal("zincblende", 4.36, elements=["Si", "C"])
)
structure = electronic_structure(silicon_carbide, dft)
response = structure.dielectric(10)
polar = structure.phonons(4).with_dielectric(response.epsilon, response.born_charges)
```

## How the response is computed

**A tighter density first.** An error of the density enters the force constants in first
order, but the energy only in second. `phonons` therefore first continues the
self-consistent calculation until the density changes by less than 1e-12 eV, whatever the
`tolerance` of the calculator is. This takes few steps, 0.3 to 3 s for two atoms, and
`structure` keeps the improved density for everything you ask of it afterwards.

**The mesh of the electrons.** The response needs the bands at the wave vectors of `mesh`
and, for each **q**, at the same wave vectors shifted by **q**. For a metal, choose a
`mesh` that is a multiple of `supercell`. Otherwise the two sets are different meshes,
which can turn frequencies imaginary, and `phonons` warns
([Convergence](electron-phonon.md#convergence)).

**Symmetry.** At each **q**, `phonons` uses the operations of the crystal that keep **q**,
its [small group](../reference/glossary.md), and those that take it to −**q**, combined
with time reversal. Only wave vectors of the electrons that these operations do not relate
are computed, and only atoms that they do not relate are displaced, each in three
directions. For silicon at Γ, this leaves 8 of the 64 wave vectors of a 4 × 4 × 4 mesh,
and one atom instead of two. With `symmetry=False`, every atom is displaced on the whole
mesh. Only at Γ is half of the mesh enough, one of $\mathbf k$ and $-\mathbf k$, because
their bands are complex conjugates. As many displacements are solved together as the
memory allows.

## Crystals with spin

For a magnetic crystal with collinear spins, give the calculator `magmoms` as numbers.
Each spin then responds in its own potential, which follows the change of both the density
and the magnetization. The two spins of a metal share one Fermi level. `phonons` only uses
the operations of the crystal that take every atom to an atom with the same starting
moment, so that an antiferromagnet has the lower symmetry of its moments:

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

## Ultrasoft pseudopotentials and PAW

Ultrasoft pseudopotentials and PAW datasets work too. The density then has its own cutoff,
the `ecutrho` of the calculator, and the bands respond on their own smooth grid. The
symmetry of the crystal reduces the computation as with norm-conserving pseudopotentials.

## Molecules and surfaces

In a cell with vacuum, the default `ecutrho` of four times `encut` can be too low for the
response. At a low `encut`, it cuts off the compact partial core charge of an atom such as
oxygen, and the density then oscillates around zero where there should be only vacuum
([Forces and the grid of the density](convergence.md#forces-and-the-grid-of-the-density)).
The second derivatives of exchange and correlation grow as $|n|^{-2/3}$ there, and no
longer describe a displacement of any size.

For triplet O₂ with an `encut` of 544 eV, the matrix at Γ differs from differences of the
forces by

| `ecutrho` | LDA (eV/Å²) | PBE (eV/Å²) |
|---|---|---|
| 4 `encut` | 1.0 | 3 to 5 |
| 6 `encut` | 0.1 | 0.2 to 0.3 |
| 8 `encut` | 1e-4 | 4e-3 |
| 12 `encut` | 6e-5 | 2e-4 |

`phonons` warns when more than 0.05 eV/Å² of the response of exchange comes from points
where the density of a spin is negative, or changes its sign when an atom moves by 0.01 Å.
Raise `ecutrho` then, to eight times `encut` or more.

## What the response supports

The response takes norm-conserving and ultrasoft pseudopotentials and PAW datasets, LDA
and GGA functionals, and collinear spins or none. The box must be periodic in every
direction. The following settings are not supported yet, and `phonons` refuses them before
the response is computed:

- spinors, that is, noncollinear `magmoms`, `spin_orbit` or `spin_spiral`;
- r2SCAN, HSE06 and the functionals that depend on the electron temperature;
- DFT+U (`hubbard`);
- `constrain_moments` and `total_magnetization`;
- `excitation` and `charge`;
- `dipole_correction`.

For these, use the phonons of [displaced atoms](../properties/phonons.md), which take any
setting that gives forces.

For a metal, the same response also gives the matrix elements between electrons and
phonons, see [Electron-phonon coupling](electron-phonon.md).

On several GPUs, with a calculator that has a `comm`, the processes share the wave vectors
of the phonons, and every process gets the same `Phonons`. See [The electronic structure
on several GPUs](gpus.md#the-electronic-structure-on-several-gpus).

## Time { #phonon-times }

The cost grows with the number of phonon wave vectors that symmetry does not relate. For
an fcc crystal these are 3 for 2 × 2 × 2 cells, 8 for 4 × 4 × 4 and 16 for 6 × 6 × 6, where
displaced atoms need supercells of 8, 64 and 216 cells.

The table lists seconds on one Tesla V100 after the self-consistent calculation. The
displaced atoms use the k-points that correspond to the same mesh in their supercell,
given in brackets:

| Crystal | Cells | Wave vectors | Perturbation theory | Displaced atoms |
|---|---|---|---|---|
| silicon, 450 eV, electrons on 6 × 6 × 6 | 2 × 2 × 2 | 3 | 3.2 | 1.2 (3 × 3 × 3) |
| | 3 × 3 × 3 | 4 | 8.9 | 8.5 (2 × 2 × 2) |
| | 4 × 4 × 4 | 8 | 19 | — |
| | 6 × 6 × 6 | 16 | 57 | — |
| silicon, 218 eV, 4 × 4 × 4 | 2 × 2 × 2 | 3 | 0.7 | 0.6 (2 × 2 × 2) |
| aluminum, 218 eV, 6 × 6 × 6, smearing | 2 × 2 × 2 | 3 | 1.0 | 0.3 (3 × 3 × 3) |
| 3C-SiC, 327 eV, 4 × 4 × 4 | 2 × 2 × 2 | 3 | 0.9 | 1.2 (2 × 2 × 2) |

The silicon at 450 eV is the example above (`tolerance=1e-9`). There the frequencies of
the two methods differ by 1e-3 THz, because displacements of 0.01 Å contain an anharmonic
part. Two entries are missing because no k-points of 4 × 4 × 4 cells correspond to the 6 ×
6 × 6 mesh, and because the 432 atoms of 6 × 6 × 6 cells did not fit into the memory of
the node.

For a small supercell of a small cell, displaced atoms are often faster. The advantage of
perturbation theory grows with the supercell.

## Definition

The equations are those of
[Baroni et al. (2001)](../reference/references.md#baroni2001) and, for metals,
[de Gironcoli (1995)](../reference/references.md#degironcoli1995), as in Quantum
ESPRESSO's `ph.x`. Atom $J$ of the cell at the lattice vector $\mathbf R$ moves by
$u_{Jb}\, e^{i\mathbf q\cdot\mathbf R}$. The dynamical matrix is the second derivative of
the energy of a cell,

$$
D_{Ia,Jb}(\mathbf q) = \frac{\partial^2 E}{\partial u^*_{Ia}\, \partial u_{Jb}}
= \sum_{\mathbf R} C_{Ia,Jb}(\mathbf R)\, e^{i\mathbf q\cdot\mathbf R},
$$

which is the Fourier sum of the force constants $C$.

### The response of the bands

A displacement of atom $J$ in direction $b$, written $p = (J, b)$, changes the local
potential, the projectors and the core charge of the atom. These are perturbations
$\Delta V^p_\mathrm{bare}$ and $\Delta n^p_c$ of wave vector $\mathbf q$, which add to a
band $\psi_{\mathbf k v}$ a change $\Delta\psi^p_{\mathbf k v}$ of wave vector
$\mathbf k + \mathbf q$:

$$
(H_{\mathbf k+\mathbf q} - \varepsilon_{\mathbf k v} + \alpha P_{\mathbf k+\mathbf q})\,
\Delta\psi^p_{\mathbf k v} = -\left(\tilde\theta_{\mathbf k v} - P_{\mathbf k v}\right)
\left(\Delta V^p_\mathrm{bare} + \Delta V^p_\mathrm{Hxc}\right) \psi_{\mathbf k v},
\qquad
\Delta n^p = \frac{4}{\Omega} \sum_{\mathbf k} w_{\mathbf k} \sum_v
u^*_{\mathbf k v}\, \Delta u^p_{\mathbf k v},
$$

where $u$ is the periodic part of a band.

- In an insulator, $\tilde\theta = 1$, and $P_{\mathbf k v}$ is the projector on the
  occupied bands at $\mathbf k + \mathbf q$.
- With a smearing, $\tilde\theta_{\mathbf k v}$ is the occupation of the band, and
  $P_{\mathbf k v} = \sum_m \beta_{vm} |\psi_{\mathbf k+\mathbf q, m}\rangle\langle\psi_{\mathbf k+\mathbf q, m}|$
  with de Gironcoli's weights $\beta$ between each pair of bands. The bands near the Fermi
  level then change their occupations, and no small difference of energies appears in a
  denominator.
- At $\mathbf q = 0$ in a metal, the Fermi level shifts by
  $-\int\Delta n^p / N(\varepsilon_F)$. This adds the local density of states at the Fermi
  level times the shift to $\Delta n^p$ and keeps the number of electrons.

### The change of the potential

$\Delta V^p_\mathrm{Hxc}$ has two parts. One is the Hartree potential of $\Delta n^p$,
$4\pi\Delta n^p(\mathbf q+\mathbf G)/|\mathbf q+\mathbf G|^2$. The other is the change of the
exchange-correlation potential due to $\Delta n^p + \Delta n^p_c$, to first order. It uses the exact
second derivatives of the functional with respect to the density and to $\sigma = |\nabla n|^2$ at
every point of the grid, with the gradients of a function of wave vector $\mathbf q$.
$\Delta n^p$ and $\Delta V^p_\mathrm{Hxc}$ depend on each other, so they are iterated to
self-consistency with mixing, like the density of the ground state.

The perturbations, the Hartree potential and the gradients contain the plane waves whose
$\mathbf q + \mathbf G$ lies within the cutoff of the density, which are the plane waves
of the supercell into which $\mathbf q$ fits. `ph.x` applies the cutoff to $\mathbf G$
instead, which is the same only at a converged `ecutrho`. With the cutoff on $\mathbf G$,
a matrix of iron at the zone boundary, with elements of up to 60 eV/Å² for a hard core
charge at 544 eV, differed from the supercell by 0.93 eV/Å² with `ecutrho` at 4 times the
cutoff and by 0.004 with 6 times ([compared with forces](verification.md#a-wave-vector)).

### The dynamical matrix

From the changes of the bands follows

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

where the last term is the second derivative of the Ewald energy of the ions.

### Symmetry between and within wave vectors

Of the wave vectors of the supercell that operations of the crystal or time reversal
relate, only one matrix is computed. $D(S\mathbf q)$ follows from $D(\mathbf q)$ when the
atoms and the directions are turned by $S$, and $D(-\mathbf q) = D(\mathbf q)^*$. Where
several images meet at one wave vector, they are averaged.

For one wave vector, the operations $S$ with $S\mathbf q = \mathbf q + \mathbf G_0$ form a
group together with those with $S\mathbf q = -\mathbf q + \mathbf G_0$, combined with time
reversal. The sums over $\mathbf k$ run only over wave vectors of the mesh that this group
does not relate, where $\mathbf k$ and $\pm S\mathbf k$ count as one, each with the weight
of its star. The change of the density must then be symmetrized at every step. Let $C$ be
the rotation of $S$ on Cartesian vectors and $\mathbf t$ its translation, and let $S$ take
atom $J$ to atom $I$ of the cell moved by $\mathbf L$. Then

$$
\Delta n^{Ia}(\mathbf G) = \frac{1}{N_S} \sum_S e^{i\mathbf q\cdot\mathbf L}\,
e^{-i(\mathbf q+\mathbf G)\cdot\mathbf t} \sum_b C_{ab}\,
\Delta n^{Jb}\!\left(C^{-1}(\mathbf G - \mathbf G_0)\right),
$$

and with time reversal the conjugate of $\Delta n^{Jb}(-C^{-1}(\mathbf G + \mathbf G_0))$,
the same symmetrization as in Quantum ESPRESSO.

Quantum ESPRESSO displaces the atoms along the irreducible representations of the group.
MDAPY instead displaces the atoms that the group does not relate, each with the operations
that keep that atom, so that these operations mix only its three displacements. The rows
of $D$ of these atoms are then carried to the other atoms in the same way as the matrices
between wave vectors. The potentials of displacements that the operations mix are mixed as
one vector in the iteration.

### Spin, ultrasoft pseudopotentials and PAW

With collinear spins, each spin has its own bands, $\Delta n^p_\sigma$ and
$\Delta V^p_{\mathrm{Hxc},\sigma}$. The latter consists of the Hartree potential of both
changes together and the change of the exchange-correlation potential of this spin due to
both, with half the change of the core charge in each spin. The factor 4 above becomes 2
for each spin. At $\mathbf q = 0$, one common shift of the Fermi level keeps the number of
electrons of the two.

With ultrasoft pseudopotentials, the bands are orthonormal with the overlap $S$, and the
response follows [Dal Corso (2001)](../reference/references.md#dalcorso2001). The equations
change in four places:

- $S$ appears next to $\varepsilon$ and in the projectors of the equations above;
- the changed bands stay orthonormal while $S$ moves with the atom;
- the change of the density includes the augmentation charges of the changed bands and
  those that move with the atom;
- the strengths of the projectors change with $\Delta V^p_\mathrm{Hxc}$.

With PAW datasets ([Dal Corso, 2010b](../reference/references.md#dalcorso2010b)), the
one-center strengths change too, linearly with the occupations of the pairs of projectors.
Their derivatives are central differences along each occupation at the ground state.

### The force constants

For the supercell of $N_q$ cells, the force constants are

$$
C_{Ia,Jb}(\mathbf R) = \frac{1}{N_q} \sum_{\mathbf q} D_{Ia,Jb}(\mathbf q)\, e^{-i\mathbf q\cdot\mathbf R}.
$$
