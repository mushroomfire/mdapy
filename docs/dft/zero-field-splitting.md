# Zero-field splitting

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#zero-field-splitting)</p>

The levels of a spin of 1 or more split without any magnetic field: the triplet of the
negative nitrogen-vacancy centre of diamond by 2.87 GHz, the frequency its use as a
magnetometer and a qubit rests on. `zero_field_splitting` computes the splitting that
comes from the magnetic dipoles of the unpaired electrons acting on each other, from the
occupied orbitals of a self-consistent field: the tensor **D** of the spin Hamiltonian
$\mathbf S\cdot\mathbf D\cdot\mathbf S$, its D and E in MHz and its principal axes. It is
a method of an `ElectronicStructure`, the result of
[`electronic_structure(system, dft)`](electronic-structure.md).

The centre in the cubic cell of 64 sites, a nitrogen atom beside a vacancy, with one
electron more than the neutral cell and a moment of 2 Bohr magnetons, the triplet:

<!-- skip-test -->
```python
import numpy as np

from mdapy import System
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.simulation import minimize
from mdapy.visualization import render

diamond = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))  # 64 atoms
distance = np.linalg.norm(diamond["positions"] - 3.567, axis=1)  # from the middle atom
cell = diamond.filter(distance > 0.1)  # 63 atoms around a vacancy
near = np.flatnonzero(distance[distance > 0.1] < 1.6)  # its four neighbors
elements = ["C"] * 63
elements[near[0]] = "N"
center = System(cell["positions"], cell.box, elements=elements)
moments = np.zeros(63)
moments[near[1:]] = 0.7  # on the dangling bonds of the three carbon atoms
dft = DFT(
    800.0, kpoints=(1, 1, 1), smearing="fixed",
    charge=-1, total_magnetization=2, magmoms=moments,
)  # fmt: skip
relaxed = minimize(center, dft, max_force=0.02).system
result = electronic_structure(relaxed, dft)
zfs = result.zero_field_splitting()
zfs.D, zfs.E  # 3097 and 0.00 MHz
zfs.axes[2]  # along [1, -1, -1], from the vacancy to the nitrogen atom, or against it
zfs.spin, zfs.spin_squared  # 1.0, 2.010
m = result.magnetization()  # μB/Å³
render(
    relaxed,
    "images/zero-field-nv.png",
    radius=0.25,
    mesh=m.isosurface(0.06),
    mesh_color="#d32b48",
)
```

![Spin density of the negative nitrogen-vacancy centre of diamond](images/zero-field-nv.png){ width="60%" }

*Where the magnetization of the centre is 0.06 μB/Å³: the two unpaired electrons share the
dangling bonds of the three carbon atoms around the vacancy, and the nitrogen atom (blue) has
next to none.*

E is zero by the threefold axis. The measured D is 2872 MHz
([Felton et al. 2009](../reference/references.md#felton2009)); 3097 MHz is above it because
the spin polarization counts too much in a single determinant
([below](#the-unpaired-electrons-and-the-others)). The cell of 63 atoms is an example, not a converged
one: in 215 atoms D is 4 % smaller and that of the unpaired electrons 1.6 % larger. Compare cells
of growing size before comparing with an experiment. The cutoff matters less: 1100 eV adds
0.2 %.

The orbitals are solved once more, all occupied bands at Γ, which takes about as long as the
field itself, and up to twice as long in a cell of hundreds of atoms.

## Results

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `tensor` | (3, 3) float64 | MHz | **D** in Cartesian coordinates, symmetric and of trace zero |
| `D` | float64 | MHz | 3/2 of the principal value of the largest size, that along z |
| `E` | float64 | MHz | half the difference of the principal values along x and y, of the sign of `D`, at most a third of it; zero with an axis of threefold or higher symmetry |
| `axes` | (3, 3) float64 | | the principal axes x, y, z in rows, a right-handed set of unit vectors |
| `unpaired` | (3, 3) float64 | MHz | the tensor of the unpaired electrons alone ([below](#the-unpaired-electrons-and-the-others)) |
| `spin` | float64 | | S, half the difference of the electrons of the two spins |
| `spin_squared` | float64 | | the expectation value of S² of the occupied orbitals |

1 cm⁻¹ is 29 979 MHz. The levels of a triplet are at D/3 + E, D/3 − E and −2D/3.

## What it takes

- Γ alone, `kpoints=(1, 1, 1)`: a defect in a large cell or a molecule in a box.
- Collinear spins with N↑ − N↓ of 2 or more, and bands that are full or empty:
  [`total_magnetization`](fixed-moment.md) with `smearing="fixed"` holds both. A
  [charge](charged-cells.md) of the cell changes the orbitals only; the background that
  makes it neutral has no spin.
- Norm-conserving pseudopotentials. The smooth orbitals of ultrasoft and PAW ones lack a
  part of the charge near the atoms, just where two electrons of one atom act on each other
  most: for the 2p electrons of carbon they give 24 % too little, and are refused.

## The box

Each electron acts on those within half the least thickness of the box; what lies beyond,
the images of the defect among it, does not count. The result is then that of the
defect alone, as soon as the spin density spans less than half the box, and the error of
a smaller box falls faster than any power of its size. Other programs sum over all the
images without the term of G = 0
([Rayson and Briddon 2008](../reference/references.md#rayson2008)), which leaves the field
of the other cells in the result, a term that falls as 1/L³ in general and as 1/L⁵ in
cubes. In both, the orbitals themselves still change with the size of the cell.

## The unpaired electrons and the others

`tensor` is the expectation value in the determinant of all occupied orbitals, the value
that calculations with Kohn-Sham orbitals usually quote. It has two parts. One is that of
the N↑ − N↓ unpaired electrons, `unpaired`. The other comes from the paired electrons: the
unpaired ones pull the orbitals up and down of each pair slightly apart, and the spin
density this leaves on them acts on the unpaired electrons too.

The second part is overestimated. A determinant whose orbitals up and down differ is not
a state of one spin but holds some of the spin S + 1 (`spin_squared` is above S (S + 1)),
and to first order in the polarization this *spin contamination* adds the dipolar
interaction of an electron with the polarization it caused itself, which a spin 1/2 does
not have ([Jost and van Wüllen 2013](../reference/references.md#jost2013)). Where the
unpaired electrons polarize the others alike, (2S − 1)/(2S) of the second part is
real: half for a triplet. Where they sit far apart, as in a biradical, none of it is. So
the splitting lies between the two values as a rule, near the middle for the triplet of a compact defect or
molecule:

<!-- skip-test -->
```python
def principal(tensor):  # D of a tensor
    values = np.linalg.eigvalsh(tensor)
    return 1.5 * values[np.argmax(np.abs(values))]


principal(zfs.unpaired)  # 2098 MHz
principal(0.5 * (zfs.tensor + zfs.unpaired))  # 2597 MHz, the middle
```

[Sinnecker and Neese (2006)](../reference/references.md#sinnecker2006) take the unpaired
natural orbitals, as `unpaired` does;
[Biktagirov et al. (2020)](../reference/references.md#biktagirov2020) remove the spurious
part with further fields of M = S − 1, to the same first order.

## What it leaves out

- Spin-orbit coupling, which splits the levels in second order. It is small for the light
  atoms of a carbon defect; in O₂ it is the larger part, 2.5 of the 3.96 cm⁻¹ measured,
  and with heavier atoms it dominates.
- The atomic cores. Pseudo-orbitals are smooth where the true ones peak. The interaction
  of two 2p electrons of one atom is 3 % too small for carbon and 13 % for oxygen with the
  PseudoDojo pseudopotentials.
- The motion of the atoms: the value is that of the structure given, at 0 K without
  zero-point motion.

## Definition

The dipolar interaction of the electrons,

$$
\hat H = C\sum_{i<j}\hat s_{ia}\,K_{ab}(\mathbf r_i-\mathbf r_j)\,\hat s_{jb},\qquad
K_{ab}(\mathbf r)=\frac{\delta_{ab}r^2-3r_ar_b}{r^5},\qquad
C=\frac{\mu_0}{4\pi}(g_e\mu_B)^2,
$$

has in the determinant of the occupied orbitals $\phi_n$, of spins $\sigma_n=\pm1$, the
expectation value of $\mathbf S\cdot\mathbf D\cdot\mathbf S$ with

$$
D_{ab}=\frac{C}{2S(2S-1)}\sum_{n<m}\sigma_n\sigma_m\iint K_{ab}(\mathbf r-\mathbf r')
\left[|\phi_n(\mathbf r)|^2|\phi_m(\mathbf r')|^2
-\phi_n^*(\mathbf r)\phi_m(\mathbf r)\phi_m^*(\mathbf r')\phi_n(\mathbf r')\right],
$$

the direct and the exchange part. Pairs of opposite spin enter both with a minus sign, the
exchange part through the spin flips $s_xs_x+s_ys_y$ and the trace of $K$, which is zero. The
sum depends on the difference of the density matrices of the two spins alone and is taken over its
eigenvectors, the natural orbitals: the unpaired ones with the weight 1, and two for each
pair with the weights $\pm\sin\theta$, $\cos\theta$ the overlap of its orbitals up and down,
$S^2=S(S+1)+\sum\sin^2\theta$. The integrals are sums over the reciprocal lattice of the
transform

$$
K_{ab}(\mathbf G)=4\pi\left(\frac{G_aG_b}{G^2}-\frac{\delta_{ab}}3\right)
\left[1-\frac{3j_1(GR)}{GR}\right],
$$

$R$ half the least thickness of the box and $j_1$ the spherical Bessel function: the kernel
without its part beyond $R$, which vanishes at G = 0.

## Errors

`zero_field_splitting` raises `InvalidParameter` for a field without collinear spin, on
other k-points than Γ, with ultrasoft or PAW pseudopotentials, with a band that is neither
full nor empty (an occupation more than 1e-3 from 0 and 1), or with a spin below 1, which
has no splitting; and `CalculationFailed` when a band does not converge.
