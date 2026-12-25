# Dielectric response

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

`dielectric` gives the high-frequency dielectric tensor of an
insulator, ε∞, that of the electrons with the ions held fixed, and the Born effective
charge of each atom, the force on it per unit of a homogeneous electric field, by
density-functional perturbation theory: the response of the bands of the
self-consistent field to the field, which changes the density, which changes the
potential, until the two agree. It is a method of an `ElectronicStructure`, the result
of [`electronic_structure(system, dft)`](electronic-structure.md); `structure` below is one.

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
| `epsilon` | (3, 3) float64 | ε∞, the polarization along the rows and the field along the columns |
| `born_charges` | (N, 3, 3) float64 | the Born effective charge of each atom in e, the field along the rows and the force along the columns |
| `mesh` | (3,) int32 | the wave vectors of the mesh along each reciprocal lattice vector |

`silicon_carbide.with_columns(response)` adds the column `born_charges`.

The density of the self-consistent field, which `dielectric` first converges to 1e-12 eV
as [`phonons`](dfpt.md) does, stays fixed for the bands, which are solved on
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
(−0.007 above). The charges want a higher `encut` than the energy, as each wave vector
has its own plane waves: with PAW datasets that of carbon in 3C-SiC is off by 0.002 at
760 eV and by less than 1e-4 from 1200 eV.

With collinear spins each spin's bands must be full or empty, as in a magnetic insulator,
and a small smearing finds the moment. One spin may hold no electron, as in hydrogen atoms
apart from one another. The response takes norm-conserving and ultrasoft
pseudopotentials and PAW datasets, together in one cell too, with LDA or GGA functionals.
It refuses for now, by name and before anything is computed, spinors (noncollinear `magmoms`,
`spin_orbit` or `spin_spiral`), r2SCAN, HSE06, the
[functionals of hot electrons](functionals.md#free-energies-for-hot-electrons), DFT+U
(`hubbard`), `constrain_moments`, `total_magnetization`, `excitation`, `charge` and
`dipole_correction`.

## Definition

The dielectric response follows
[Baroni et al. (2001)](../reference/references.md#baroni2001) and
[Gonze and Lee (1997)](../reference/references.md#gonze1997), in hartree atomic units,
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

### Ultrasoft pseudopotentials and PAW

The bands of these are orthonormal in the overlap
$S = 1 + \sum_{ij} |\beta_i\rangle q_{ij} \langle\beta_j|$, and each pair of projectors
of an atom at $\tau$ carries the augmentation charge $Q_{ij}(r)$, whose integral is
$q_{ij}$ and whose dipole about the atom is
$d^a_{ij} = \int (r - \tau)_a\, Q_{ij}(r)\, dr$. The position between the bands then
follows [Tóbik and Dal Corso (2004)](../reference/references.md#tobik2004):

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

$P_c^\dagger = 1 - S P_v$, the derivatives of the projectors at a fixed phase of their
atom. $b^a_v$ takes the place of $x^a_v$ in the equation of $\Delta\psi_v$, whose left side
is that of $x^a_v$, and in ε∞. The change of the density gains the augmentation charges of
the change of the occupations of the projectors, $\Delta\rho_{ij}$, and the change of the
potential the strengths $\Delta D_{ij} = \int \Delta V Q_{ij}$, with PAW also the change of
the one-center strengths $\Delta D^1_{ij}$, by a central difference along $\Delta\rho$;
these converge to 1e-10 hartree too (root mean square), or to 1e-7 of their own root mean
square where that is more, as with heavy elements. The
field does not enter $S$, so the changes of the bands stay in the empty ones.

The charges are the derivative of the polarization by the displacement. With
$\partial_b$ the derivative by $u_{Ib}$, which moves the projectors of the atom, their
derivatives and its charges, and $n_\mathrm{aug}$ the augmentation charge,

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

$w$ over the occupied bands, $\partial_b H$ at a fixed potential of the electrons and
the last three terms at fixed bands. Without an overlap this is the expression above.
