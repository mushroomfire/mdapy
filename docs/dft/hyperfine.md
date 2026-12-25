# Hyperfine tensors

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#hyperfine-tensors)</p>

The spin of the unpaired electrons of a defect or a radical acts on the magnetic moments
of the nuclei around it and splits the lines of its magnetic resonance spectrum. Each
nucleus has a tensor **A** of its own, in the spin Hamiltonian
$\mathbf S\cdot\mathbf A\cdot\mathbf I$, and their pattern tells which atoms carry the
spin: it is how a defect is recognized. `hyperfine` computes the tensors of all nuclei
from the spin density of a self-consistent field with PAW datasets. It is a method of an
`ElectronicStructure`, the result of
[`electronic_structure(system, dft)`](electronic-structure.md).

The negative nitrogen-vacancy centre of diamond, a triplet, in the cubic cell of 216
sites:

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

![Isotropic hyperfine couplings of the carbon atoms around the nitrogen-vacancy centre](images/hyperfine-nv.png){ width="60%" }

*The 52 nuclei with an isotropic coupling above 1 MHz, colored by its size on a
logarithmic scale from 1 MHz (dark) to 113.6 MHz (yellow), the three carbon atoms beside the
vacancy.*

Measured are −2.14 and −2.70 MHz for ¹⁴N along and across the axis of the centre, and
199.7 and 120.3 MHz for ¹³C ([Felton et al. 2009](../reference/references.md#felton2009)).
PBE spreads the spin over too many atoms and gives too little on the nearest ones;
[HSE06](functionals.md#the-hse06-hybrid) holds it closer. The tensors change with the size
of the cell and with the structure: in 63 atoms the carbon beside the vacancy has
149 and 68 MHz. Compare cells of growing size, each relaxed.

## Isotopes

A tensor is that of the most abundant isotope with a spin of each element, `a.isotopes`:
¹H, ¹³C, ¹⁴N, ¹⁷O, ²⁹Si, ³¹P. Another one, or a g factor, by element:

<!-- skip-test -->
```python
s = electronic_structure(relaxed, dft)
s.hyperfine({"N": "15N"}).principal[near[0]]  # 3.06, 3.06, 2.56 MHz
s.hyperfine({"C": 1.4048})  # the g factor μ / (μ_N I) of the nucleus
```

The moments are those recommended by [Stone (2025)](../reference/references.md#stone2025),
up to bismuth; tables differ by up to 0.7 % for heavy nuclei. The tensors of all isotopes
of an element are in the ratio of their g factors.

## Results

`hyperfine(isotopes=None)` returns a `HyperfineTensors`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `tensor` | (N, 3, 3) float64 | MHz | **A** of each nucleus in Cartesian coordinates, symmetric |
| `isotropic` | (N,) float64 | MHz | the Fermi contact, a third of the trace, that of the core included |
| `core` | (N,) float64 | MHz | the part of `isotropic` that comes from the polarized core electrons |
| `dipolar` | (N, 3, 3) float64 | MHz | the rest of the tensor, of trace zero |
| `principal` | (N, 3) float64 | MHz | the principal values along x, y, z; z is the farthest from `isotropic`, x the nearest |
| `axes` | (N, 3, 3) float64 | | the principal axes x, y, z in rows, right-handed sets of unit vectors |
| `g_factors` | (N,) float64 | | the g factors of the nuclei |
| `isotopes` | tuple of str | | the isotopes, `"13C"` |
| `spin` | float64 | | S, half the difference of the electrons of the two spins |

`columns()` gives `hyperfine_iso`, `hyperfine_x`, `hyperfine_y` and `hyperfine_z` for the
atoms of a `System`. For an axial tensor, A∥ is the z value and A⊥ the other two. A
coupling in MHz divided by 28.025 is in mT, for g = 2.0023.

## What it takes

- Collinear spins with half an unpaired electron or more. For a molecule or a defect,
  [`total_magnetization`](fixed-moment.md) with `smearing="fixed"` holds the spin.
- PAW datasets for every element. The contact is the spin density at the nucleus itself,
  where a pseudo-orbital has nothing of the true one; the datasets hold both.
  Norm-conserving and ultrasoft files do not, and are refused.
- LDA, PBE, PBEsol or HSE06, DFT+U, any k-points. The time is small beside that of the
  field: 10 to 20 s for 215 and 511 atoms.
- Datasets with the valence of light atoms converge at 500 to 600 eV, to 1 MHz for ¹³C.

## How good it is

Against all-electron calculations with the same functional on small radicals ([the
numbers](verification.md#hyperfine-tensors)), the dipolar part agrees to 1 to 3 %, and the
contact to 1 MHz for ¹H, 3 MHz for ¹⁴N, 0.4 to 8 MHz for ¹³C (the 8 MHz on a contact of 505 MHz) and 6 MHz
for ¹⁷O. What remains is of the PAW datasets: their two s orbitals do not span how the
polarization changes the true orbital near the nucleus. It weighs most where the contact
is all polarization and the parts cancel, as in the free nitrogen atom (−9 MHz where the all-electron value is −1 MHz).
With HSE06 the difference is larger, up to 10 MHz for ¹³C, as the datasets are made with
PBE.

The functional matters more. PBE and hybrids differ by 4 to 20 % in the contact of a
carbon atom. And a value measured is one of moving atoms: in CH₃, whose planar carbon has
a contact by polarization alone, the vibrations add 44 % to it ([Adam et al.
2015](../reference/references.md#adam2015)).

## The core

The core orbitals of a dataset are frozen without spin. In the field of the unpaired
electrons those of spin up and down differ slightly, and at the nucleus, where the density
of the 1s shell is large, this counts: −97 MHz of ¹³C in CH₃, against +163 of the valence.
`hyperfine` solves the core orbitals of each spin about each nucleus, in the spherical
part of the spin density of the valence, and adds them. Some published values with PBE
leave this part out, which cancels a part of the error of the functional ([Körner et al.
2021](../reference/references.md#korner2021), after Szász et al. 2013); `isotropic - core`
is that value. With HSE06 the core has a quarter of the exact exchange.

## The box

The dipolar part is that of the periodic crystal: every nucleus also sees the spins of the
other cells. A spin 1/2 at a distance of 10 Å gives ¹H 0.16 MHz along the line to it
and ¹³C 0.04 MHz. In a cubic box these fields cancel for an atom near the spin and
matter for far atoms, near the border of the cell, whose own tensors are as small. Take
the tensors of far nuclei from a larger cell, or from point dipoles.

## What it leaves out

- The orbital part, by spin-orbit coupling: small for light atoms, not for transition
  metals or heavier ones.
- The change of the dipolar part by relativity. The contact is scalar-relativistic, with
  the nucleus a point.
- The non-spherical polarization of the core, and what the polarized core does to the
  valence (below 1 % of the contact in nitrogen).
- The motion of the atoms.

## Definition

With $m=n_\uparrow-n_\downarrow$ about a nucleus at the origin and
$2S=N_\uparrow-N_\downarrow$,

$$
A_{ab}=\frac{\mu_0}{4\pi h}\,\frac{g_e\mu_B\,g_N\mu_N}{2S}\int m(\mathbf r)\left[
\frac{8\pi}3\delta_{ab}\,\delta_T(\mathbf r)+\frac{3r_ar_b-\delta_{ab}r^2}{r^5}\right]
\mathrm d\mathbf r .
$$

The density of a relativistic s electron diverges at a point nucleus, and $\delta_T$ is
the δ function spread by relativity ([Blügel et al.
1987](../reference/references.md#blugel1987)),

$$
\delta_T(r)=\frac1{4\pi r^2}\,\frac{r_T/2}{(r+r_T/2)^2},\qquad r_T=\frac{Z}{c^2}
$$

in hartree units, 0.0003 bohr for carbon; for a dataset made without relativity it is the
value at the nucleus. The integral is that of the smooth spin density on the plane waves,
with the compensation charges, −4π (G<sub>a</sub>G<sub>b</sub>/G² − δ<sub>ab</sub>/3)
m(**G**), plus inside each sphere the all-electron less the pseudo density of the partial
waves with their occupations ([Blöchl 2000](../reference/references.md#blochl2000)). To
this comes the spin density of the core, of the scalar-relativistic equation of [Koelling
and Harmon (1977)](../reference/references.md#koelling1977) for each spin, solved until it
stands still in the exchange-correlation potential of the valence and of itself. That the
core counts was shown for pseudopotentials by [Yazyev et al.
(2005)](../reference/references.md#yazyev2005) and [Bahramy et al.
(2007)](../reference/references.md#bahramy2007), to first order.

## Errors

`hyperfine` raises `InvalidParameter` for a field without spin, with noncollinear spins or
spin-orbit coupling, with less than half an unpaired electron, with a pseudopotential that
is not a PAW dataset, for `isotopes` of an element the system does not have or of an
isotope it does not know, for a g factor that is not finite, and for an element without a
nuclear spin in its table (argon, cerium) whose g factor is not given. It raises
`CalculationFailed` when the spin density of the core of an element does not converge.
