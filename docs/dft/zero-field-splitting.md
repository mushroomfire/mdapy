# Zero-field splitting

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#zero-field-splitting)</p>

The levels of a spin of 1 or more split even without a magnetic field. In the triplet of
the negative nitrogen-vacancy center of diamond, the splitting is 2.87 GHz. The use of
this center as a magnetometer and as a qubit is based on this frequency.

`zero_field_splitting` computes the splitting that arises because the magnetic dipoles of
the unpaired electrons act on each other. It uses the occupied orbitals of a
self-consistent calculation and returns the tensor **D** of the spin Hamiltonian
$\mathbf S\cdot\mathbf D\cdot\mathbf S$, the parameters D and E in MHz, and the principal
axes. It is a method of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns.

The example computes the nitrogen-vacancy center, a nitrogen atom beside a vacancy, in the
cubic cell of 64 sites. The cell has one electron more than the neutral one. Its moment of
2 Bohr magnetons makes the state a triplet:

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

![Spin density of the negative nitrogen-vacancy center of diamond](images/zero-field-nv.png){ width="60%" }

*The surface on which the magnetization is 0.06 μB/Å³. The two unpaired electrons share
the dangling bonds of the three carbon atoms around the vacancy. The nitrogen atom (blue)
has almost no magnetization.*

E is zero because the center has a threefold axis. The computed D of 3097 MHz is larger
than the measured 2872 MHz ([Felton et al. 2009](../reference/references.md#felton2009)),
because a single determinant overestimates the effect of the spin polarization ([see
below](#the-unpaired-electrons-and-the-others)).

The cell of 63 atoms is an example and not converged. In 215 atoms, D is about 4 %
smaller, and the D of the unpaired electrons alone is about 1.5 % larger. Compare cells of
growing size before you compare with an experiment. The cutoff matters less: 1100 eV adds
0.2 %.

`zero_field_splitting` solves all occupied bands at Γ once more. This takes about as long
as the self-consistent calculation, and up to twice as long in a cell of hundreds of
atoms.

## Results

`zero_field_splitting` returns a `ZeroFieldSplitting`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `tensor` | (3, 3) float64 | MHz | **D** in Cartesian coordinates, symmetric and with trace zero |
| `D` | float64 | MHz | 3/2 of the principal value with the largest absolute value, which is the one along z |
| `E` | float64 | MHz | half the difference of the principal values along x and y, with the same sign as `D` and at most a third of its size; zero if there is an axis of threefold or higher symmetry |
| `axes` | (3, 3) float64 | | the principal axes x, y, z in rows, a right-handed set of unit vectors |
| `unpaired` | (3, 3) float64 | MHz | the tensor of the unpaired electrons alone ([see below](#the-unpaired-electrons-and-the-others)) |
| `spin` | float64 | | S, half the difference between the numbers of electrons of the two spins |
| `spin_squared` | float64 | | the expectation value of S² for the occupied orbitals |

1 cm⁻¹ is 29 979 MHz. The levels of a triplet are at D/3 + E, D/3 − E and −2D/3.

## What it works with { #what-it-takes }

- **k-points.** Only Γ, `kpoints=(1, 1, 1)`: a defect in a large cell or a molecule in a
  box.
- **Spin.** The spins must be collinear with N↑ − N↓ of 2 or more, and every band must be
  full or empty. Set [`total_magnetization`](fixed-moment.md) and `smearing="fixed"` to
  ensure both.
- **Charge.** The cell may have a [charge](charged-cells.md). It affects the result only
  through the orbitals, because the background that neutralizes the cell has no spin.
- **Pseudopotentials.** They must be norm-conserving. The smooth orbitals of ultrasoft and
  PAW pseudopotentials lack a part of the charge near the atoms, where two electrons of
  the same atom interact most strongly. For the 2p electrons of carbon, the result would
  be 24 % too small, so these pseudopotentials raise an error.

## The box

Each electron interacts only with the electrons within half the smallest thickness of the
box. Everything beyond this distance is left out, including the periodic images of the
defect. Once the spin density extends over less than half the box, the result is that of
the defect alone. The error of a smaller box falls faster than any power of its size.

Other programs sum over all images without the term at G = 0 ([Rayson and Briddon
2008](../reference/references.md#rayson2008)). Their result then contains the field of the
other cells, a contribution that falls as 1/L³ in general and as 1/L⁵ in cubes. With both
methods, the orbitals themselves still change with the size of the cell.

## The unpaired electrons and the others

`tensor` is the expectation value for the determinant of all occupied orbitals. This is
the value that calculations with Kohn-Sham orbitals usually quote. It has two parts:

- the contribution of the N↑ − N↓ unpaired electrons, which is `unpaired`;
- the contribution of the paired electrons. The unpaired electrons pull the spin-up and
  the spin-down orbital of each pair slightly apart. The resulting spin density of the
  pairs also interacts with the unpaired electrons.

**The second part is overestimated.** If the spin-up and spin-down orbitals differ, the
determinant is not a pure state of spin S. It also contains some of the spin S + 1, and
`spin_squared` is larger than S (S + 1). To first order in the polarization, this *spin
contamination* adds an interaction of each electron with the polarization that it caused
itself. A spin 1/2 does not have such an interaction ([Jost and van Wüllen
2013](../reference/references.md#jost2013)).

**How much of it is real** depends on the unpaired electrons. If they all polarize the
other electrons in the same way, (2S − 1)/(2S) of the second part is real, which is half
of it for a triplet. If they are far apart, as in a biradical, none of it is real. As a
rule, the true splitting therefore lies between the two values. For the triplet of a
compact defect or molecule, it lies near the middle:

<!-- skip-test -->
```python
def principal(tensor):  # D of a tensor
    values = np.linalg.eigvalsh(tensor)
    return 1.5 * values[np.argmax(np.abs(values))]


principal(zfs.unpaired)  # 2098 MHz
principal(0.5 * (zfs.tensor + zfs.unpaired))  # 2597 MHz, the middle
```

[Sinnecker and Neese (2006)](../reference/references.md#sinnecker2006) use the unpaired
natural orbitals, as `unpaired` does. [Biktagirov et al.
(2020)](../reference/references.md#biktagirov2020) remove the spurious part with
additional self-consistent calculations of M = S − 1, to the same first order.

## What it leaves out

- **Spin-orbit coupling,** which splits the levels in second order. It is small for the
  light atoms of a defect in diamond. In O₂ it is the larger part, 2.5 of the measured
  3.96 cm⁻¹, and with heavier atoms it dominates.
- **The atomic cores.** Pseudo-orbitals are smooth where the true orbitals have a peak.
  With the PseudoDojo pseudopotentials, the interaction of two 2p electrons of one atom is
  3 % too small for carbon and 13 % too small for oxygen.
- **The motion of the atoms.** The value belongs to the given structure at 0 K, without
  zero-point motion.

## Definition

The dipolar interaction of the electrons is

$$
\hat H = C\sum_{i<j}\hat s_{ia}\,K_{ab}(\mathbf r_i-\mathbf r_j)\,\hat s_{jb},\qquad
K_{ab}(\mathbf r)=\frac{\delta_{ab}r^2-3r_ar_b}{r^5},\qquad
C=\frac{\mu_0}{4\pi}(g_e\mu_B)^2.
$$

For the determinant of the occupied orbitals $\phi_n$ with the spins $\sigma_n=\pm1$, its
expectation value is that of $\mathbf S\cdot\mathbf D\cdot\mathbf S$ with

$$
D_{ab}=\frac{C}{2S(2S-1)}\sum_{n<m}\sigma_n\sigma_m\iint K_{ab}(\mathbf r-\mathbf r')
\left[|\phi_n(\mathbf r)|^2|\phi_m(\mathbf r')|^2
-\phi_n^*(\mathbf r)\phi_m(\mathbf r)\phi_m^*(\mathbf r')\phi_n(\mathbf r')\right],
$$

where the first term is the direct part and the second the exchange part. Pairs of
opposite spin enter both parts with a minus sign. In the exchange part, this sign comes
from the spin flips $s_xs_x+s_ys_y$ and from the trace of $K$, which is zero.

The sum depends only on the difference of the density matrices of the two spins. MDAPY
therefore evaluates it over the eigenvectors of this difference, the natural orbitals. The
unpaired orbitals have the weight 1. Each pair contributes two orbitals with the weights
$\pm\sin\theta$, where $\cos\theta$ is the overlap of its spin-up and spin-down orbitals.
The expectation value of the squared spin is $S^2=S(S+1)+\sum\sin^2\theta$.

The integrals are sums over the reciprocal lattice with the transform

$$
K_{ab}(\mathbf G)=4\pi\left(\frac{G_aG_b}{G^2}-\frac{\delta_{ab}}3\right)
\left[1-\frac{3j_1(GR)}{GR}\right],
$$

where $R$ is half the smallest thickness of the box and $j_1$ the spherical Bessel
function. This is the kernel without its part beyond $R$, and it vanishes at G = 0.

## Errors

`zero_field_splitting` raises `InvalidParameter` when:

- the self-consistent calculation has no collinear spin;
- it uses k-points other than Γ;
- a pseudopotential is ultrasoft or PAW;
- a band is neither full nor empty, that is, its occupation differs from 0 and 1 by more
  than 1e-3;
- the spin is below 1, because such a spin has no splitting.

It raises `CalculationFailed` when a band does not converge.
