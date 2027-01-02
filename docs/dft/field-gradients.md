# Electric field gradients

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#electric-field-gradients)</p>

Many nuclei, such as ¹⁴N, ¹⁷O, ²⁷Al and ⁶³Cu, are not spheres. They have an electric quadrupole
moment, and the gradient of the electric field at the nucleus splits their levels. Nuclear
magnetic resonance (NMR), nuclear quadrupole resonance and Mössbauer spectroscopy measure this
splitting. It depends strongly on the nearest neighbors of the atom, so it tells sites and
structures apart.

`field_gradients` computes the gradient at every nucleus from the density of a self-consistent
calculation with PAW datasets. It is a method of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns.

The example is rutile, TiO₂:

<!-- skip-test -->
```python
import numpy as np

from mdapy import System
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.transform import replicate
from mdapy.visualization import render

u = 0.305
sites = np.array([
    [0, 0, 0], [0.5, 0.5, 0.5],  # Ti
    [u, u, 0], [1 - u, 1 - u, 0], [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5],
])  # fmt: skip
cell = np.diag([4.594, 4.594, 2.959])
rutile = System(sites @ cell, cell, elements=["Ti"] * 2 + ["O"] * 4)
files = {
    "Ti": "Ti.pbe-spn-kjpaw_psl.1.0.0.UPF",  # PAW, of pslibrary
    "O": "O.pbe-n-kjpaw_psl.1.0.0.UPF",
}
dft = DFT(600.0, pseudopotentials=files, kpoints=(4, 4, 6), smearing="fixed")
structure = electronic_structure(rutile, dft)
v = structure.field_gradients()
v.principal[0], v.asymmetry[0]  # Ti: 8.8, 16.7, −25.4 V/Å² and 0.31
v.principal[2], v.asymmetry[2]  # O: −1.2, −21.4, 22.6 V/Å² and 0.89
v.isotopes[0], v.coupling[0]  # 47Ti, −18.6 MHz
v.isotopes[2], v.coupling[2]  # 17O, −1.40 MHz

# a stick along z of each tensor, its length after V_zz and its color after the sign
gray = np.repeat([[0.35] * 3, [0.8] * 3] * 2, [2, 4] * 2, axis=0)  # Ti dark, O light
half = np.tile(0.04 * np.abs(v.principal[:, 2])[:, None] * v.axes[:, 2], (2, 1))
double = replicate(rutile, (1, 1, 2))  # two cells along c
render(
    double,
    "images/field-gradients-rutile.png",
    radius=([0.35] * 2 + [0.25] * 4) * 2,
    color=gray,
    bonds=2.1,
    bond_radius=0.06,
    lines=np.stack([double["positions"] - half, double["positions"] + half], axis=1),
    line_radius=0.12,
    line_color=["#d32b48" if z > 0 else "#015ba6" for z in v.principal[:, 2]] * 2,
    view=(1.0, -0.35, 0.3),
)
```

![Rutile with the main axis of the field gradient at each nucleus](images/field-gradients-rutile.png){ width="60%" }

*The main axis of the gradient at each nucleus of rutile, in two cells. Titanium is dark and oxygen
light. The length of a stick is proportional to the size of V<sub>zz</sub>; blue means a negative and red a
positive value. At titanium the axis is along c, which is vertical here. At oxygen it is perpendicular
to c, along the bond to one of its three titanium neighbors.*

The tensor at a nucleus has three principal values along perpendicular axes. Their sum is zero, so
two numbers describe it: the value V<sub>zz</sub> of the largest size and the asymmetry
η = (V<sub>xx</sub> − V<sub>yy</sub>)/V<sub>zz</sub>, which is between 0 and 1. By symmetry, η is zero
on a threefold, fourfold or sixfold axis, and the whole tensor is zero at a cubic site.

## A nucleus of a defect

The nitrogen atom of the nitrogen-vacancy center of diamond has a nuclear spin of 1. In the
literature on this center, the quadrupole term of the Hamiltonian is written as
P I<sub>z</sub>², with P = 3C<sub>Q</sub>/4. The center is that of the page on [hyperfine
tensors](hyperfine.md), here in a smaller cell. The atoms are relaxed:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.simulation import minimize

diamond = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))  # 64 atoms
distance = np.linalg.norm(diamond["positions"] - 3.567, axis=1)  # from one of them
cell = diamond.filter(distance > 0.1)  # the 63 atoms around the vacancy
near = np.flatnonzero(distance[distance > 0.1] < 1.6)  # its four neighbors
elements = ["C"] * 63
elements[near[0]] = "N"
center = System(cell["positions"], cell.box, elements=elements)
moments = np.zeros(63)
moments[near[1:]] = 0.7  # the dangling bonds of the three carbon atoms
files = {"C": "C.pbe-n-kjpaw_psl.1.0.0.UPF", "N": "N.pbe-n-kjpaw_psl.1.0.0.UPF"}
dft = DFT(
    600.0, pseudopotentials=files, kpoints=(1, 1, 1), smearing="fixed",
    charge=-1, total_magnetization=2, magmoms=moments,
)  # fmt: skip
relaxed = minimize(center, dft, max_force=0.02).system
v = electronic_structure(relaxed, dft).field_gradients()
v.coupling[near[0]]  # −7.17 MHz, η = 0
0.75 * v.coupling[near[0]]  # P = −5.38 MHz
```

| MHz | P |
|---|---:|
| PBE, 63 atoms, the dataset of pslibrary for nitrogen | −5.38 |
| PBE, 63 atoms, a dataset with two more projectors, for l = 2 | −5.55 |
| PBE, 215 atoms, the dataset of pslibrary | −5.24 |
| PBE, 511 atoms, VASP ([Thiering and Gali 2025](../reference/references.md#thiering2025)) | −5.37 |
| measured ([Pfender et al. 2017](../reference/references.md#pfender2017)) | −4.945 |

PBE overestimates the coupling by 6 to 12 %. The two cells differ by 3 %, and so do the two datasets. It is
not known here which dataset is closer to the exact result of PBE.

## Isotopes

By default, each coupling is that of the most abundant isotope of the element that has a quadrupole
moment. The isotopes used are in `v.isotopes`. To choose another isotope, or a moment of your own in
barn, name it for the element:

<!-- skip-test -->
```python
structure.field_gradients({"Ti": "49Ti"}).coupling[0]  # −15.2 MHz
structure.field_gradients({"O": -0.026}).coupling[2]  # −1.42 MHz
```

The nuclear moments are those recommended by [Stone (2021)](../reference/references.md#stone2021). Some
of them are uncertain by several percent, and recommended values change, so compare the moment
that was used before you compare a coupling with a published one. Elements whose natural isotopes all have
a spin of 0 or 1/2, such as carbon, silicon and phosphorus, have a gradient but no coupling.

For iron and tin, the moment is that of the excited state of the Mössbauer line: 14.4 keV of ⁵⁷Fe and
23.9 keV of ¹¹⁹Sn. `splitting` contains the distance of the two lines in mm/s.

## Results

`field_gradients(isotopes=None)` returns a `FieldGradients`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `tensor` | (N, 3, 3) float64 | V/Å² | the second derivatives of the potential at each nucleus in Cartesian coordinates, symmetric, with trace zero |
| `principal` | (N, 3) float64 | V/Å² | V<sub>xx</sub>, V<sub>yy</sub> and V<sub>zz</sub>, from the smallest to the largest in size |
| `axes` | (N, 3, 3) float64 | | the principal axes x, y, z in rows, right-handed sets of unit vectors |
| `asymmetry` | (N,) float64 | | η; 0 where V<sub>zz</sub> is below 1e-3 V/Å² |
| `coupling` | (N,) float64 | MHz | the quadrupole coupling constant C<sub>Q</sub> = eQV<sub>zz</sub>/h; NaN for an element without a moment |
| `splitting` | (N,) float64 | mm/s | the quadrupole splitting of the Mössbauer line of iron and tin, with the sign of QV<sub>zz</sub>; NaN for other elements |
| `quadrupole_moments` | (N,) float64 | barn | Q of the nuclei; NaN without one |
| `isotopes` | tuple of str | | the isotopes, such as `"17O"`; only the element if you gave a moment or if it has none |

`columns()` returns `field_gradient` (V<sub>zz</sub>), `asymmetry` and `quadrupole_coupling` as columns
for the atoms of a `System`. One V/Å² is 10²⁰ V/m², and one atomic unit is 97.17 V/Å².

**The sign.** MDAPY computes the derivatives of the electrostatic potential, as VASP does, so a positive
charge on the z axis makes V<sub>zz</sub> positive. Gaussian and CP2K, among others, use the opposite
sign ([Derevianko et al. 2026](../reference/references.md#derevianko2026)). Many experiments measure only
the size.

## Choosing the datasets { #datasets }

The PAW dataset often limits the accuracy. The gradient weights the density by 1/r³, so it depends on how
well the partial waves of a dataset describe the orbitals close to the nucleus. The total energy
hardly notices this. The table compares V<sub>zz</sub> in V/Å² for the datasets of pslibrary 1.0.0, for the
same calculations with changed datasets, and for the all-electron code Elk:

| Nucleus | pslibrary | what was changed | changed datasets | Elk |
|---|---:|---|---:|---:|
| O in TiO₂ | 22.48 | two d projectors for O | 23.92 | 24.27 |
| Ti in TiO₂ | −25.28 | the same, and a third p projector for Ti | −22.30 | −22.65 |
| Ti, hcp | 18.95 | a third p projector | 17.69 | 17.66 |
| Zn, hcp | 34.22 | 3s and 3p in the valence | 36.46 | 36.79 |
| Cu in Cu₂O | −49.81 | 3s and 3p in the valence | −56.20 | −54.71 |

Therefore:

- take a dataset that has the shell below the valence among its electrons, such as `spn` or `spnl` in the
  names of pslibrary;
- prefer datasets with projectors for the angular momentum above the valence, which is d for carbon,
  nitrogen and oxygen;
- repeat the calculation with a dataset from another library. The difference between the two shows the
  uncertainty.

## What it works with { #what-it-takes }

- **Pseudopotentials.** Every element needs a PAW dataset. Norm-conserving and ultrasoft
  pseudopotentials raise an error, because they do not contain the true orbitals near the nucleus.
- **Spin.** Calculations without spin, with collinear spins, and with noncollinear spins or spin-orbit
  coupling work.
- **Functionals.** LDA, PBE, PBEsol, r2SCAN, HSE06 and DFT+U work. The functional matters: for copper in Cu₂O,
  PBE gives about half of the measured gradient.
- **k-points and cutoff.** Metals need many k-points. In zinc, V<sub>zz</sub> changes by 2 % from 24 × 24 × 12 to
  36 × 36 × 18 k-points. Between 600 and 1200 eV, the values of rutile and zinc change by less than 1 %.
- **Structure.** The gradient changes quickly with the positions of the neighbors. Use measured positions, or
  relax the atoms.
- **Charged cells.** The uniform background of a charged cell adds nothing to the gradient.
- **Time.** The call takes less than a second for the examples on this page, and a few seconds for 500 atoms.

## What it leaves out

- **The response of the core.** The core orbitals are frozen as in the free atom. In molecules of carbon,
  nitrogen and oxygen, this changes the gradient by 1 to 3 %.
- **The motion of the atoms,** which averages the gradient and makes it depend on the temperature.

## Definition

Let $V$ be the electrostatic potential around a nucleus at the origin, without the potential of the
nucleus itself. With the electron density $n$ and the other nuclei $Z_J$ at $\mathbf R_J$,

$$
V_{ab}=\frac{e}{4\pi\varepsilon_0}\left[\sum_J Z_J\frac{3R_{J,a}R_{J,b}-\delta_{ab}R_J^2}{R_J^5}
-\int n(\mathbf r)\,\frac{3r_ar_b-\delta_{ab}r^2}{r^5}\,\mathrm d\mathbf r\right].
$$

A nucleus of spin $I$ has the Hamiltonian

$$
H=\frac{eQ}{2I(2I-1)}\,\mathbf I\cdot\mathbf V\cdot\mathbf I
=\frac{hC_Q}{4I(2I-1)}\left[3I_z^2-I(I+1)+\eta\,(I_x^2-I_y^2)\right].
$$

Without a magnetic field, a spin of 1 therefore has lines at $C_Q(3\pm\eta)/4$ and $C_Q\eta/2$, and a spin of 3/2
has one line at $\tfrac12C_Q\sqrt{1+\eta^2/3}$. The Mössbauer lines split by the same energy, and the speed of the
source is $c/E_\gamma$ times this energy.

The gradient has three parts:

- **The plane waves.** The smooth density with the compensation charges contributes
  4π (G<sub>a</sub>G<sub>b</sub>/G² − δ<sub>ab</sub>/3) n(**G**).
- **The ions.** The other nuclei with their frozen cores are spheres, so they act as point charges. Their
  contribution is an Ewald sum.
- **The spheres.** Inside the sphere of the atom, MDAPY adds the all-electron density of the partial waves and
  subtracts their pseudo density with the compensation charges.

[Petrilli et al. (1998)](../reference/references.md#petrilli1998) introduced field gradients with the PAW method.

## Errors

`field_gradients` raises `InvalidParameter` when:

- a pseudopotential is not a PAW dataset;
- `isotopes` names an element that the system does not contain, or an isotope that is not in the table of
  moments;
- a quadrupole moment is not finite.
