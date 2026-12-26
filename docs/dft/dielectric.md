# Dielectric response

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

An electric field shifts the electrons of an insulator and pulls on its ions. `dielectric`
computes both effects for a homogeneous field:

- the high-frequency dielectric tensor ε∞, which describes the response of the electrons
  while the ions stay fixed;
- the Born effective charge of each atom, which is the force on the atom per unit of field.

It uses density-functional perturbation theory. The field changes the bands, the bands
change the density, and the density changes the potential, which acts on the bands again.
MDAPY iterates until they agree. `dielectric` is a method of the `ElectronicStructure`
that [`electronic_structure(system, dft)`](electronic-structure.md) returns:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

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
| `epsilon` | (3, 3) float64 | ε∞; the row is the direction of the polarization, the column that of the field |
| `born_charges` | (N, 3, 3) float64 | the Born effective charge of each atom in e; the row is the direction of the field, the column that of the force |
| `mesh` | (3,) int32 | the numbers of wave vectors along the reciprocal lattice vectors |

`silicon_carbide.with_columns(response)` adds the column `born_charges`.

## The mesh of wave vectors

`dielectric` first converges the density of the self-consistent calculation to 1e-12 eV, as
[`phonons`](dfpt.md) does. It then solves the bands at this fixed density on a mesh of its
own, where the bands at −k follow from those at k. Both tensors converge slowly with this
mesh, because they are sums over the occupied bands at every wave vector.

`mesh` is one number or three. By default it is the same number along all three vectors, the
smallest that leaves at most 0.25 1/Å between neighboring wave vectors along each of them.
This is 9 × 9 × 9 for silicon. For the cell of 3C-SiC above it is 12 × 12 × 12, because its
reduced vectors make angles of 60°, 90° and 120°, and the longest of its reciprocal vectors
decides the number.

**Use the same number along all three vectors of a primitive cell.** Such a mesh has the
symmetry of the crystal, whichever vectors the cell has, and so do the tensors. Different
numbers along vectors that the symmetry relates break it. For 3C-SiC in the cell above, a
mesh of 12 × 10 × 10 changes ε∞ by 0.02.

**The charges need a higher `encut` than the energy,** because each wave vector has its own
plane waves. With PAW datasets, the charge of carbon in 3C-SiC is wrong by 0.002 at 760 eV
and by less than 1e-4 from 1200 eV on. The charges of all atoms add up to zero only in the
limit of a dense mesh and a high cutoff. In the example, their sum is −0.007.

## What it works with

`dielectric` works for insulators, with norm-conserving and ultrasoft pseudopotentials and
PAW datasets, also mixed in one cell, and with LDA and GGA functionals. For a metal it
raises `CalculationFailed`.

With collinear spin, the bands of each spin must be completely full or empty, as in a
magnetic insulator. A small smearing in the self-consistent calculation finds the moment.
One spin may have no electrons at all, as in isolated hydrogen atoms.

The following are not supported yet. `dielectric` raises an `InvalidParameter` that names
them, before it computes anything:

- spinors, that is noncollinear `magmoms`, `spin_orbit` or `spin_spiral`;
- r2SCAN, HSE06 and the
  [functionals of hot electrons](functionals.md#free-energies-for-hot-electrons);
- DFT+U (`hubbard`);
- `constrain_moments` and `total_magnetization`;
- `excitation`, `charge` and `dipole_correction`.

## Definition

The method is that of
[Baroni et al. (2001)](../reference/references.md#baroni2001) and
[Gonze and Lee (1997)](../reference/references.md#gonze1997). The equations are in hartree
atomic units. $f$ is the occupation of a full band: 2 without spin, and 1 with spin, where
the sums over the bands also run over the spins.

In a crystal, the position operator $r_a$ enters through its commutator with the
Hamiltonian, $[H, r_a] = -i\, \partial H_k / \partial k_a$. This is the derivative of the
kinetic energy and of the projectors of the pseudopotentials with respect to the wave
vector. For each occupied band $\psi_v$ with the energy $\varepsilon_v$, the equation

$$
(H - \varepsilon_v + \alpha P_v)\, x^a_v = P_c\, [H, r_a]\, \psi_v,
$$

yields $x^a_v = P_c\, r_a \psi_v$. Here $P_v$ and $P_c = 1 - P_v$ project on the occupied
and on the empty bands, and $\alpha$ is twice the width of the occupied bands. A field
$E_b$ adds $E_b r_b$ to the potential of the electrons, and the bands change by
$\Delta\psi^b_v$:

$$
(H - \varepsilon_v + \alpha P_v)\, \Delta\psi^b_v = -\left(x^b_v + P_c\, \Delta V^b \psi_v\right),
\qquad
\Delta n^b = 2 \sum_k w_k \sum_v f\, \mathrm{Re}\left(\psi_v^* \Delta\psi^b_v\right),
$$

where $\Delta V^b$ is the change of the potential caused by $\Delta n^b$. It consists of
the change of the Hartree potential, without its average, and of the exchange-correlation
potential of each spin. The latter is the derivative of the exchange-correlation potential
along $\Delta n^b$. At each point, MDAPY computes how the derivatives of the energy
density change with the densities (including the core charge) and with their gradients.
This is a central difference with a step of 1e-4 of the size of these quantities at the
point. The gradients and the divergence are then the same as for the potential itself.

The equations are solved by preconditioned conjugate gradients, and the potential is mixed
by Anderson's method until $\Delta V^b$ changes by less than 1e-10 hartree (root mean
square over the grid). With $\Omega$ the volume of the cell, the tensors are

$$
\varepsilon^\infty_{ab} = \delta_{ab} - \frac{8\pi}{\Omega} \sum_k w_k \sum_v f\,
\mathrm{Re} \langle x^a_v | \Delta\psi^b_v \rangle,
\qquad
Z^*_{I,ab} = Z_I\, \delta_{ab} - \int \Delta n^a \frac{\partial V_\mathrm{loc}}{\partial u_{Ib}}
- 2 \sum_k w_k \sum_v f\, \mathrm{Re}\langle \Delta\psi^a_v | \frac{\partial
  V_\mathrm{nl}}{\partial u_{Ib}} | \psi_v \rangle
- \int \Delta V^a_\mathrm{xc} \frac{\partial n_\mathrm{core}}{\partial u_{Ib}},
$$

where $Z_I$ is the charge of the ion of atom $I$ and $u_{Ib}$ its displacement. $Z^*$ is
thus the derivative of the force on the atom with respect to the field.

### Ultrasoft pseudopotentials and PAW

With these pseudopotentials, the bands are orthonormal with respect to the overlap
operator $S = 1 + \sum_{ij} |\beta_i\rangle q_{ij} \langle\beta_j|$. Each pair of
projectors of an atom at $\tau$ has an augmentation charge $Q_{ij}(r)$, whose integral is
$q_{ij}$ and whose dipole about the atom is
$d^a_{ij} = \int (r - \tau)_a\, Q_{ij}(r)\, dr$. The matrix elements of the position
between the bands then follow [Tóbik and Dal Corso
(2004)](../reference/references.md#tobik2004):

$$
(H - \varepsilon_v S + \alpha S P_v S)\, x^a_v = -i\, P_c^\dagger
\left(\frac{\partial H_k}{\partial k_a} - \varepsilon_v \frac{\partial S_k}{\partial k_a}\right) \psi_v,
\qquad
b^a_v = P_c^\dagger \left(S x^a_v + C_a \psi_v\right),
$$

$$
C_a = \sum_{ij} |\beta_i\rangle \left( i\, q_{ij} \left\langle \frac{\partial \beta_j}{\partial k_a} \right|
+ d^a_{ij} \langle\beta_j| \right),
$$

where $P_c^\dagger = 1 - S P_v$, and the derivatives of the projectors are taken at a
fixed phase of their atom. In the equation of $\Delta\psi_v$, whose left side becomes that
of $x^a_v$ here, and in ε∞, $b^a_v$ replaces $x^a_v$.

Two terms are added. The change of the density includes the augmentation charges that
belong to $\Delta\rho_{ij}$, the change of the occupations of the projectors. The change
of the potential includes the change of the projector strengths,
$\Delta D_{ij} = \int \Delta V Q_{ij}$. With PAW, there is also the change of the
one-center strengths $\Delta D^1_{ij}$, a central difference along $\Delta\rho$. The
strengths too are converged to 1e-10 hartree (root mean square), or to 1e-7 of their own
root mean square where this is larger, as for heavy elements. Since the field does not
change $S$, the changes of the bands contain only empty bands.

The Born effective charges are the derivative of the polarization with respect to the
displacement of the atom. Let $\partial_b$ be the derivative with respect to $u_{Ib}$,
which moves the projectors of the atom, their derivatives and its charges, and
$n_\mathrm{aug}$ the augmentation charge. Then

$$
\begin{aligned}
Z^*_{I,ab} = Z_I\, \delta_{ab}
&- \sum_k w_k \sum_v f \Big\{ 2\, \mathrm{Re} \langle \Delta\psi^a_v | \partial_b H - \varepsilon_v \partial_b S | \psi_v \rangle
+ \mathrm{Re} \langle \psi_v | \partial_b S | x^a_v \rangle + \mathrm{Re} \langle \psi_v | \partial_b C_a | \psi_v \rangle \\
&\qquad - \mathrm{Re} \sum_w \langle \psi_v | \partial_b S | \psi_w \rangle \langle \psi_w | C_a + \Delta V^a + \Delta D^a | \psi_v \rangle \Big\} \\
&- \int \Delta V^a\, \partial_b n_\mathrm{aug} - \sum_{ij} \Delta D^{1,a}_{ij}\, \partial_b \rho_{ij}
- \int \Delta V^a_\mathrm{xc}\, \partial_b n_\mathrm{core},
\end{aligned}
$$

where $w$ runs over the occupied bands. $\partial_b H$ is taken at a fixed potential of the
electrons, and the last three terms at fixed bands. Without an overlap operator, this is the
expression above.
