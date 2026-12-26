# Hyperfine tensors

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#hyperfine-tensors)</p>

The unpaired electrons of a defect or a radical have a spin, and this spin acts on the
magnetic moments of the nuclei around it. The interaction splits the lines of the magnetic
resonance spectrum. Each nucleus has its own hyperfine tensor **A**, defined by the term
$\mathbf S\cdot\mathbf A\cdot\mathbf I$ of the spin Hamiltonian. The tensors tell which
atoms carry the spin, and this is how a defect is recognized in a measured spectrum.

`hyperfine` computes the tensors of all nuclei from the spin density of a self-consistent
calculation with PAW datasets. It is a method of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns.

The example is the negative nitrogen-vacancy center of diamond, a triplet, in the cubic
cell of 216 sites:

<!-- skip-test -->
```python
import numpy as np

from mdapy import System
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.simulation import minimize
from mdapy.visualization import render

diamond = build_crystal("diamond", 3.567, elements="C", repeat=(3, 3, 3))  # 216 atoms
distance = np.linalg.norm(diamond["positions"] - 3.567, axis=1)  # from one atom
cell = diamond.filter(distance > 0.1)  # 215 atoms around a vacancy
near = np.flatnonzero(distance[distance > 0.1] < 1.6)  # its four neighbors
elements = ["C"] * 215
elements[near[0]] = "N"
center = System(cell["positions"], cell.box, elements=elements)
moments = np.zeros(215)
moments[near[1:]] = 0.7  # on the dangling bonds of the three carbon atoms
files = {
    "C": "C.pbe-n-kjpaw_psl.1.0.0.UPF",  # PAW, of pslibrary
    "N": "N.pbe-n-kjpaw_psl.1.0.0.UPF",
}
dft = DFT(
    600.0, pseudopotentials=files, kpoints=(1, 1, 1), smearing="fixed",
    charge=-1, total_magnetization=2, magmoms=moments,
)  # fmt: skip
relaxed = minimize(center, dft, max_force=0.02).system
a = electronic_structure(relaxed, dft).hyperfine()
a.principal[near[0]]  # 14N: −2.18, −2.18, −1.83 MHz
a.principal[near[1]]  # 13C beside the vacancy: 87.1, 86.8, 166.8 MHz
a.isotropic[near[1]], a.core[near[1]]  # 113.6 MHz, of which the core −29.3
size = np.abs(a.isotropic)
render(
    relaxed.filter(size > 1.0),  # the 52 nuclei above 1 MHz
    "images/hyperfine-nv.png",
    radius=0.45,
    bonds=1.8,
    color=np.log10(size[size > 1.0]),
    view=(1.0, -0.35, 0.25),
)
```

![Isotropic hyperfine couplings of the carbon atoms around the nitrogen-vacancy center](images/hyperfine-nv.png){ width="60%" }

*The 52 nuclei with an isotropic coupling above 1 MHz. The color shows the size of the
coupling on a logarithmic scale, from 1 MHz (dark) to 113.6 MHz (yellow). The three carbon
atoms beside the vacancy have the largest coupling.*

The table compares the values along and across the axis of each tensor with the
measurement of [Felton et al. (2009)](../reference/references.md#felton2009):

| MHz | ¹⁴N, along | ¹⁴N, across | ¹³C beside the vacancy, along | ¹³C, across |
|---|---:|---:|---:|---:|
| PBE, 215 atoms | −1.83 | −2.18 | 166.8 | 87 |
| PBE, 63 atoms | −2.41 | −2.34 | 149 | 68 |
| measured | −2.14 | −2.70 | 199.7 | 120.3 |

PBE spreads the spin over too many atoms, so too little of it is on the nearest ones.
[HSE06](functionals.md#the-hse06-hybrid) keeps it closer to the vacancy. The tensors also
change with the size of the cell and with the structure. Compare cells of growing size,
and relax each of them.

## Isotopes

By default, each tensor is that of the most abundant isotope of the element that has a
nuclear spin, such as ¹H, ¹³C, ¹⁴N, ¹⁷O, ²⁹Si or ³¹P. The isotopes used are in
`a.isotopes`. To choose another isotope, or a g factor of your own, name it for the
element:

<!-- skip-test -->
```python
s = electronic_structure(relaxed, dft)
s.hyperfine({"N": "15N"}).principal[near[0]]  # 3.06, 3.06, 2.56 MHz
s.hyperfine({"C": 1.4048})  # the g factor μ / (μ_N I) of the nucleus
```

The nuclear moments, up to bismuth, are those recommended by [Stone
(2025)](../reference/references.md#stone2025). For heavy nuclei, different tables of
moments differ by up to 0.7 %. The tensors of two isotopes of an element have the same
ratio as their g factors.

## Results

`hyperfine(isotopes=None)` returns a `HyperfineTensors`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `tensor` | (N, 3, 3) float64 | MHz | **A** of each nucleus in Cartesian coordinates, symmetric |
| `isotropic` | (N,) float64 | MHz | the Fermi contact, a third of the trace, including the contribution of the core |
| `core` | (N,) float64 | MHz | the part of `isotropic` that comes from the polarized core electrons |
| `dipolar` | (N, 3, 3) float64 | MHz | the rest of the tensor, with trace zero |
| `principal` | (N, 3) float64 | MHz | the principal values along x, y, z; the value along z is the farthest from `isotropic`, the one along x the nearest |
| `axes` | (N, 3, 3) float64 | | the principal axes x, y, z in rows, right-handed sets of unit vectors |
| `g_factors` | (N,) float64 | | the g factors of the nuclei |
| `isotopes` | tuple of str | | the isotopes, such as `"13C"`; only the element if you gave a g factor |
| `spin` | float64 | | S, half the difference between the numbers of electrons of the two spins |

`columns()` returns `hyperfine_iso`, `hyperfine_x`, `hyperfine_y` and `hyperfine_z` as
columns for the atoms of a `System`. For an axial tensor, A∥ is the value along z, and A⊥
the other two values. To convert a coupling from MHz to mT for g = 2.0023, divide it by
28.025.

## What it works with { #what-it-takes }

- **Spin.** The spins must be collinear, with at least half an unpaired electron. For a
  molecule or a defect, set [`total_magnetization`](fixed-moment.md) and
  `smearing="fixed"` to fix the spin.
- **Pseudopotentials.** Every element needs a PAW dataset. The contact is the spin density
  at the nucleus itself, where a pseudo-orbital differs completely from the true orbital.
  Only PAW datasets contain both orbitals, so norm-conserving and ultrasoft
  pseudopotentials raise an error.
- **Functionals and k-points.** LDA, PBE, PBEsol, HSE06 and DFT+U work, with any k-points.
  r2SCAN is not supported yet.
- **Cutoff.** For light atoms, whose datasets contain only the valence electrons, 500 to
  600 eV is enough. The tensors of ¹³C have then converged to 1 MHz.
- **Time.** `hyperfine` takes little time compared with the self-consistent calculation:
  10 to 20 s for 215 and 511 atoms.

## How good it is

**The datasets.** For small radicals, the tensors were compared with all-electron
calculations that use the same functional ([the
numbers](verification.md#hyperfine-tensors)). The dipolar part agrees within 1 to 3 %. The
contact agrees within:

- 1 MHz for ¹H;
- 3 MHz for ¹⁴N;
- 0.4 to 8 MHz for ¹³C, where the 8 MHz belong to a contact of 505 MHz;
- 6 MHz for ¹⁷O.

The remaining difference comes from the PAW datasets. Polarization changes the true
orbital near the nucleus, and the two s orbitals of a dataset cannot describe this change
completely. The error matters most when the contact comes from polarization alone and its
parts cancel. In the free nitrogen atom, for example, the contact is −9 MHz, while the
all-electron value is −1 MHz. With HSE06 the difference is larger, up to 10 MHz for ¹³C,
because the datasets are made with PBE.

**The functional** matters more. In the contact of a carbon atom, PBE and hybrids differ
by 4 to 20 %.

**Vibrations.** A measured value belongs to moving atoms. In CH₃, whose planar carbon atom
has a contact only through polarization, the vibrations add 44 % to it ([Adam et al.
2015](../reference/references.md#adam2015)).

## The core

In a PAW dataset, the core orbitals are frozen and have no spin. In the real atom, the
unpaired electrons make the core orbitals of spin up and spin down slightly different.
This matters at the nucleus, where the density of the 1s shell is large. For ¹³C in CH₃,
the core contributes −97 MHz and the valence +163 MHz.

`hyperfine` therefore solves the core orbitals of each spin around each nucleus, in the
spherical part of the valence spin density, and adds their contribution. With HSE06, a
quarter of the exchange of the core orbitals is exact exchange.

Some published values with PBE leave out the core. This omission cancels a part of the
error of the functional ([Körner et al. 2021](../reference/references.md#korner2021),
after Szász et al. 2013). To compare with them, use `isotropic - core`.

## The box

The dipolar part belongs to the periodic crystal, so every nucleus also feels the spins in
the other cells. A spin 1/2 at a distance of 10 Å contributes 0.16 MHz for ¹H along the
line to it, and 0.04 MHz for ¹³C.

In a cubic box, these fields cancel for an atom near the spin. They matter for atoms near
the border of the cell, whose own tensors are just as small. Compute the tensors of
distant nuclei in a larger cell, or from point dipoles.

## What it leaves out

- **The orbital part,** which comes from spin-orbit coupling. It is small for light atoms,
  but not for transition metals or heavier elements.
- **The effect of relativity on the dipolar part.** The contact is scalar-relativistic,
  with a point nucleus.
- **The non-spherical polarization of the core,** and the effect of the polarized core on
  the valence electrons. The latter is below 1 % of the contact in nitrogen.
- **The motion of the atoms.**

## Definition

Let $m=n_\uparrow-n_\downarrow$ be the spin density around a nucleus at the origin, and
$2S=N_\uparrow-N_\downarrow$. The tensor is

$$
A_{ab}=\frac{\mu_0}{4\pi h}\,\frac{g_e\mu_B\,g_N\mu_N}{2S}\int m(\mathbf r)\left[
\frac{8\pi}3\delta_{ab}\,\delta_T(\mathbf r)+\frac{3r_ar_b-\delta_{ab}r^2}{r^5}\right]
\mathrm d\mathbf r .
$$

At a point nucleus, the density of a relativistic s electron diverges. $\delta_T$ is
therefore the δ function spread out by relativity ([Blügel et al.
1987](../reference/references.md#blugel1987)),

$$
\delta_T(r)=\frac1{4\pi r^2}\,\frac{r_T/2}{(r+r_T/2)^2},\qquad r_T=\frac{Z}{c^2}
$$

in hartree units. For carbon, $r_T$ is 0.0003 bohr. If the dataset was made without
relativity, the value at the nucleus is used instead.

The integral has three parts:

- **The plane waves.** The smooth spin density with the compensation charges contributes
  −4π (G<sub>a</sub>G<sub>b</sub>/G² − δ<sub>ab</sub>/3) m(**G**).
- **The spheres.** Inside each sphere, MDAPY adds the all-electron density of the partial
  waves and subtracts their pseudo density, both with the occupations of the partial waves
  ([Blöchl 2000](../reference/references.md#blochl2000)).
- **The core.** The core orbitals of each spin follow from the scalar-relativistic
  equation of [Koelling and Harmon (1977)](../reference/references.md#koelling1977), in
  the exchange-correlation potential of the valence and the core together. The equation is
  solved repeatedly until the spin density of the core no longer changes. [Yazyev et al.
  (2005)](../reference/references.md#yazyev2005) and [Bahramy et al.
  (2007)](../reference/references.md#bahramy2007) showed to first order that the core
  matters with pseudopotentials.

## Errors

`hyperfine` raises `InvalidParameter` when:

- the self-consistent calculation has no spin, noncollinear spins or spin-orbit coupling;
- there is less than half an unpaired electron;
- a pseudopotential is not a PAW dataset;
- the functional is r2SCAN;
- `isotopes` names an element that the system does not contain, or an isotope that MDAPY
  does not know;
- a g factor is not finite;
- the table of moments has no isotope with a spin for an element, such as argon or cerium,
  and you gave no g factor.

It raises `CalculationFailed` when the spin density of the core of an element does not
converge.
