# Charged defects

These functions turn the energies of cells with a charged point defect into formation
energies and transition levels:

- `finite_size_correction` corrects the energy of a charged defect for the finite size of
  its cell.
- `defect_formation_energy` gives the formation energy as a function of the Fermi level.
- `charge_transition_levels` finds the Fermi levels at which the stable charge of the defect
  changes.

They take energies and potentials from the [DFT](../dft/charged-cells.md) of MDAPY or from
any other program. Vacancies in metals need no such correction, see [Defect
energies](defect-energies.md).

The example is a vacancy in diamond with one extra electron, in the cubic cell of 64 sites.
The DFT computes the energy and the electrostatic potential at the atoms, for the perfect
crystal and for the cell with the defect, both with the same settings:

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.io import read, write
from mdapy.properties.electronic import electronic_structure

crystal = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))
vacancy = read("relaxed.xyz")  # its 63 atoms relaxed with this charge
near = np.linalg.norm(vacancy["positions"] - 3.567, axis=1) < 2.0  # the four around it


def ground(name, system, **options):
    dft = DFT(700.0, kpoints=(2, 2, 2), sigma=0.02, **options)
    structure = electronic_structure(system, dft)
    potential = structure.electrostatic_potential().at(system["positions"])
    dft.save(f"{name}.npz")  # the energy and the bands
    energy = float(np.load(f"{name}.npz")["energy"])
    system = system.with_columns(potential=potential).with_info(energy=energy)
    write(f"{name}.xyz", system)


ground("crystal", crystal)
quartet = dict(magmoms=np.where(near, 0.75, 0.0), total_magnetization=3)
ground("vacancy-1", vacancy, charge=-1, **quartet)
```

The rest runs on any computer from the two files this writes,
[`crystal.xyz`](charged-defects/crystal.xyz) and
[`vacancy-1.xyz`](charged-defects/vacancy-1.xyz). The correction also needs the dielectric
constant. Here it is 5.79, from [`dielectric`](../dft/dielectric.md) for the primitive cell
with 12 × 12 × 12 k-points:

<!-- files: charged-defects -->
```python
from mdapy.io import read
from mdapy.properties.defects import finite_size_correction
from mdapy.visualization import plot

crystal, vacancy = read("crystal.xyz"), read("vacancy-1.xyz")
correction = finite_size_correction(
    crystal, vacancy, -1, 5.79, crystal["potential"], vacancy["potential"]
)
correction.point_charge, correction.alignment  # 0.495 and 0.261 eV
correction.energy  # 0.755 eV, to add to the energy of the cell
correction.scatter, correction.localization  # 0.024 eV and 0.72

with plot.style():
    fig, ax = plot.figure("single")
    plot.site_potentials(correction, ax=ax)
    plot.save(fig, "images/charged-defects-potential", formats=("png",))
```

![Potential at the atoms around the negative vacancy in diamond against their distance from it](images/charged-defects-potential.png){ width="60%" }

*Potential energy of an electron at the atoms around the vacancy, minus that in the perfect
crystal (blue). The same for point charges in the dielectric medium (orange), and the
difference of the two (green). Beyond the dashed line the difference scatters around its
mean, the black line. This mean shows by how much the potentials of the two cells are
shifted against each other.*

The other charge states come from the files
[`vacancy+1.xyz`](charged-defects/vacancy+1.xyz),
[`vacancy+0.xyz`](charged-defects/vacancy+0.xyz) and
[`vacancy-2.xyz`](charged-defects/vacancy-2.xyz), each relaxed with its own charge and spin.
The formation energies also need the valence band maximum and the band gap of the crystal,
and the chemical potential of the removed atom, here that of diamond:

```python
from mdapy.properties.defects import charge_transition_levels, defect_formation_energy

vbm, gap = 13.38, 4.18  # eV, of the primitive cell
energy = crystal.info["energy"]
states = []
for charge in (1, 0, -1, -2):
    cell = read(f"vacancy{charge:+d}.xyz")
    correction = finite_size_correction(
        crystal, cell, charge, 5.79, crystal["potential"], cell["potential"]
    )
    states.append(
        defect_formation_energy(
            crystal, cell, energy, cell.info["energy"], {"C": energy / 64},
            vbm=vbm, correction=correction,
        )
    )  # fmt: skip
levels = charge_transition_levels(states, gap)
levels.level(1, 0), levels.level(0, -1), levels.level(-1, -2)  # 0.81, 1.78 and 3.77 eV
states[2].energy, states[2].at(2.0)  # 8.26 and 6.26 eV, of V⁻

with plot.style():
    fig, ax = plot.figure("single")
    plot.formation_energies(levels, ax=ax)
    plot.save(fig, "images/charged-defects-levels", formats=("png",))
```

![Formation energies of the vacancy in diamond against the Fermi level](images/charged-defects-levels.png){ width="60%" }

*Formation energy of the vacancy in diamond in its charge states, for Fermi levels from the
valence to the conduction band of PBE. As the Fermi level rises, the stable state changes
from V⁺ to V⁰, V⁻ and V²⁻.*

These numbers are not converged. The atoms were relaxed with Γ alone, and with 2 × 2 × 2
k-points forces of up to 0.6 eV/Å remain. V⁰ is computed with two unpaired electrons.
Without unpaired electrons, and relaxed on its own, it lies 0.23 eV higher in PBE.

## What to give

**The dielectric constant** is a number or a (3, 3) tensor. Which one is right depends on
whether the atoms can relax:

- Around a defect with relaxed atoms, the ions screen the charge as well as the electrons.
  Use the static tensor, which is the sum of both parts.
  [`dielectric`](../dft/dielectric.md) gives the part of the electrons. The part of the ions
  is zero in diamond and silicon, whose atoms carry no Born effective charge. In oxides and
  nitrides it can be the larger one.
- With the atoms held at the sites of the perfect crystal, only the electrons screen. Use
  their part alone. The same holds for a vertical transition in which a neutral defect gains
  or loses a charge.
- A vertical transition from a charged state is screened by both, the first charge by ions
  and electrons and the change by the electrons only. It needs a correction of its own
  ([Gake et al. 2020](../reference/references.md#gake2020)), which MDAPY does not have.

**The potentials** are the electrostatic potential energy of an electron at each atom in eV,
without exchange and correlation. Compute both cells with the same program and settings. In
MDAPY, `electrostatic_potential().at(positions)` averages the potential around each atom
with a Gaussian of 0.5 Å, with any kind of pseudopotential. If another program gives the
potential of a positive charge, change the sign.

**The valence band maximum** must be on the energy scale of these potentials. When all bands
are full or empty, `fermi` of the perfect crystal is the highest occupied level on its mesh
of k-points. That is the maximum only if the mesh contains the k-point of the maximum. For
diamond and most semiconductors this is Γ, which every mesh of the DFT contains. Otherwise
compute the bands along a path, `bands = structure.band_structure("auto")`. For n electrons
in the cell and no spin, the maximum is
`bands.energies[0, :, n // 2 - 1].max() + bands.fermi`. An error of the maximum enters the
formation energy multiplied by the charge.

Bands along a path have a small error of their own when the cutoff lies just above the
energy of a shell of plane waves, because this shell then drops out of the basis from one
k-point to the next. In diamond at 700 eV the maximum along the path lies 6 meV above Γ. At
720 eV it is at Γ itself.

**The energies** are the computed ones, for the same cell, cutoffs, k-points and functional.
The chemical potentials are on the same scale, for example the energy per atom of the
crystal of an element. For a compound, [`phase_stability`](phase-stability.md) finds the
potentials at which it is stable.

## Parameters

| Function | Parameters |
|---|---|
| `finite_size_correction(perfect, defect, charge, epsilon, perfect_potential, defect_potential, *, position=None)` | `perfect` and `defect` are the perfect crystal and the cell with the defect, `System`s in the same box with an `element` column. `charge` in e is positive when electrons are removed. `epsilon` is the dielectric constant or tensor. The two potentials are those of an electron at each atom in eV. `position` is that of the defect in Å. By default it is the middle of the vacancies, interstitials and foreign atoms that are found |
| `defect_formation_energy(perfect, defect, perfect_energy, defect_energy, chemical_potentials, *, vbm=None, correction=None)` | `perfect` and `defect` are the two cells, whose atoms are counted. Their energies are in eV. `chemical_potentials` is a dict with the chemical potential in eV of each element that was added or removed. `vbm` is the valence band maximum in eV. `correction` is the `FiniteSizeResult`, which also holds the charge. Leave it out for a neutral defect |
| `charge_transition_levels(states, gap)` | `states` are the `DefectFormationResult`s of all charges. For several states of one charge, for example with different spins, the lowest counts. `gap` is the band gap in eV |
| `band_filling(eigenvalues, occupations, weights, vbm, cbm, *, shift=0.0)` | the first three are the bands of the cell with the defect, as the [file of a ground state](../dft/logs.md#the-ground-state-in-a-file) holds them. `vbm` and `cbm` are the band edges of the perfect crystal in eV. `shift` is that of the `FiniteSizeResult` |

## Results

| Attribute | Type | Meaning |
|---|---|---|
| **`FiniteSizeResult`** | | |
| `energy` | float64 | the correction in eV, `point_charge + alignment`, to be added to the energy of the cell |
| `point_charge`, `alignment` | float64 | its two parts in eV |
| `shift` | float64 | how much higher the bands of the crystal lie in the cell with the defect, in eV. The alignment is the charge times this shift |
| `scatter` | float64 | the standard deviation in eV of the difference over the atoms far from the defect |
| `localization` | float64 | how much of the potential of a point charge the cell shows, see [below](#when-it-holds) |
| `charge`, `epsilon`, `position`, `radius` | | the charge, the (3, 3) tensor, the position of the defect, and the distance in Å beyond which the site of an atom counts as far |
| `atoms`, `sites` | (M,) int64 | the atoms that keep a site of the crystal, and these sites |
| `distance`, `difference`, `model`, `far` | (M,) float64, `far` bool | for each of these atoms, its distance from the defect in Å, its potential minus that in the crystal in eV, the potential of the point charges there in eV, and whether it is far |
| **`DefectFormationResult`** | | |
| `energy`, `at(fermi)` | float64 | the formation energy in eV with the Fermi level at the valence band maximum, and `fermi` eV above it |
| `defect`, `perfect`, `chemical`, `reference`, `point_charge`, `alignment` | float64 | its parts in eV: `defect - perfect + chemical + reference + point_charge + alignment` |
| `charge`, `added` | | the charge, and how many atoms of each element were added (+) or removed (−) |
| **`TransitionLevelsResult`** | | |
| `charges`, `energies`, `states` | (Q,) | each charge, its lowest formation energy with the Fermi level at the valence band maximum, and the index of the state that has it |
| `levels`, `level(q1, q2)` | (Q, Q) float64 | the level between two charges in eV above the valence band maximum |
| `stable`, `transitions` | (T + 1,), (T,) float64 | the charges that are stable in the gap as the Fermi level rises, and the levels at which they change |
| `energy(fermi)` | float64 | the lowest formation energy at `fermi` eV above the valence band maximum |
| **`BandFillingResult`** | | |
| `electrons`, `holes` | float64 | the electrons of the cell above the conduction band minimum and the holes below the valence band maximum. States up to 0.1 eV inside the gap count as well |

## When it holds

The correction assumes that the charge stays near the defect, and that the crystal around it
responds like a medium with the given dielectric tensor. Two numbers show whether this is
true.

**`scatter`** is what remains of the potential far from the defect, after the potential of
the point charges and the mean are subtracted. The uncertainty of the alignment is about the
charge times `scatter` divided by the square root of the number of far atoms. The choice of
these atoms adds to it.

**`localization`** is the slope of the potential against that of the point charges, over the
atoms beyond half of `radius`. It is near 1 when the cell holds the charge, and 0 when the
charge is spread over the cell. The function warns below 0.1. Two examples show what the
values mean:

- A Gaussian charge with a width of half of `radius` gives about 0.5, and its corrected
  energy is wrong by less than 2 % of q²/(εR), where R is `radius`. With a width of 0.8 of
  `radius` the slope is 0.07.
- In a small cell the potential of the neutral defect also contributes to the slope, with
  the sign of the charge. The vacancy above gives 0.72 as V⁻ and 0.20 as V⁺. After the
  potential of V⁰ is subtracted, those of V⁺ and V⁻ are mirror images within 0.02 eV, so
  both hold their charge.

**Cell and k-points.** The corrected energy still depends on both
([Verification](../dft/verification.md#charged-defects)). For diamond with unrelaxed atoms
and one charge, the energies of 64 and 216 sites agree within 0.001 eV for V⁻ and within
0.02 eV for N⁺, once the k-points of each cell are converged. The smaller difference is
partly due to errors that cancel, so take 0.02 eV as the accuracy with 64 sites. With Γ
alone the energy of V⁻ is wrong by 0.6 eV with 64 sites and by 0.08 eV with 216. Converge
the k-points of the smaller cell first, and only then compare cells.

**Partly filled levels.** In a small cell such a level forms a band, and its electrons gain
energy from this. This has nothing to do with the charge, and the correction does not remove
it. The neutral vacancy changes by 0.10 eV between the same two cells for this reason.

**Carriers in the bands.** An electron in the conduction band or a hole in the valence band
does not belong to the defect. No correction of this kind turns its energy into that of a
localized state. `band_filling` counts such carriers, with the band edges moved by `shift`,
and warns above 0.01. It does not correct the energy for the filling of the bands ([Lany and
Zunger 2008](../reference/references.md#lany2008)):

<!-- skip-test -->
```python
from mdapy.properties.defects import band_filling

state = np.load("vacancy-1.npz")
filling = band_filling(
    state["eigenvalues"], state["occupations"], state["weights"], vbm, vbm + gap,
    shift=correction.shift,
)  # fmt: skip
filling.electrons, filling.holes  # 0.0 and 0.0: the levels of V⁻ lie in the gap
```

**Slabs and anisotropic crystals.** The correction is made for a crystal that fills its box.
Slabs, wires and molecules in vacuum are refused, because the charge is then not surrounded
by a uniform medium. In a strongly anisotropic crystal part of the error remains. In tests
with a Gaussian charge and dielectric constants from 3.2 to 7.5 it was 0.02 eV of 1.1 eV.

**Stress.** The stress of a charged cell is not corrected, see [Charged
cells](../dft/charged-cells.md#forces-and-stress).

## For a training set

Train a potential on the energies as they were computed. The computed forces are the
derivatives of these energies, not of the corrected ones. The two parts of the correction
behave differently. `point_charge` is the same for all frames with one charge in one cell.
`alignment` depends on the defect and its charge, −0.52 eV for the V⁺ above and +0.26 eV for
V⁻, and it changes a little when the atoms move.

To compare formation energies later, keep `point_charge`, `alignment` and its `scatter` with
each frame, and the valence band maximum of the perfect crystal in the same cell. They are
plain numbers, so `System.info` or the comment line of a file can hold them.

## Errors

`finite_size_correction` raises `InvalidParameter` when

- the two cells have different boxes, or are not of the same crystal;
- the crystal is not periodic in every direction, or has an empty layer thicker than 6 Å;
- the dielectric tensor is not symmetric or has an eigenvalue below 1;
- a potential does not have one finite value for each atom;
- no atom lies beyond `radius`;
- `position` is not given and cannot be found. This happens when the defect only moves
  atoms, as a trapped charge does, or when the cells differ at several distant places.

`defect_formation_energy` raises it when the chemical potential of an added or removed
element is missing, when a charged defect has no `vbm`, or when an energy is not finite.
`charge_transition_levels` raises it when there are no states, when the states differ in
their atoms, or when the gap is not positive. `band_filling` raises it when the shapes of
the arrays do not match, or `cbm` is not above `vbm`. Cells without an `element` column
raise `MissingProperty`.

## Definition

The formation energy of a defect with charge $q$ is

$$
E_f = E_\text{defect} - E_\text{perfect} - \sum_i n_i \mu_i
+ q\,(E_\text{VBM} + E_F) + E_\text{corr},
$$

where $n_i$ is the number of atoms of element $i$ that were added, $\mu_i$ is their chemical
potential, and $E_F$ is the Fermi level above the valence band maximum. Two charges $q$ and
$q'$ are equally stable at the level $\varepsilon(q/q') = [E_f(q) - E_f(q')]/(q' - q)$, with
both energies taken at $E_F = 0$.

The correction $E_\text{corr}$ is that of [Kumagai and Oba
(2014)](../reference/references.md#kumagai2014). They extended the method of [Freysoldt et
al. (2009)](../reference/references.md#freysoldt2009) to dielectric tensors and to
potentials at the atoms. It uses the potential $v(\mathbf r)$ of unit point charges, one in
each cell of volume $\Omega$, in a medium with the dielectric tensor $\epsilon$. A uniform
background makes the cell neutral, and the mean of $v$ is zero. In Gaussian units it is

$$
v(\mathbf r) = \sum_{\mathbf R} \frac{\operatorname{erfc}(\gamma s_{\mathbf R})}
{\sqrt{\det\epsilon}\; s_{\mathbf R}}
+ \frac{4\pi}{\Omega} \sum_{\mathbf G \neq 0}
\frac{e^{-\mathbf G \epsilon \mathbf G / 4\gamma^2}}{\mathbf G \epsilon \mathbf G}\,
e^{i \mathbf G \cdot \mathbf r} - \frac{\pi}{\Omega \gamma^2},
\qquad s_{\mathbf R}^2 = (\mathbf r + \mathbf R)\, \epsilon^{-1} (\mathbf r + \mathbf R).
$$

The sums run over the lattice vectors $\mathbf R$ and the reciprocal lattice vectors
$\mathbf G$. The result does not depend on $\gamma$. With $v_M$, the same potential at a
point charge without its own contribution, the correction is

$$
E_\text{corr} = -\tfrac12 q^2 v_M + q\, \big\langle U_\text{defect}(\mathbf r_i)
- U_\text{perfect}(\mathbf r_i) + q\, v(\mathbf r_i) \big\rangle_\text{far},
$$

where $U$ is the potential energy of an electron, and $-q v$ is the part of it that comes
from the point charges.

**The first part** is the energy of the point charges and their background. In a cube of
side $L$ and an isotropic medium it is $\alpha q^2 / (2 \epsilon L)$ with $\alpha = 2.8373$.

**The second part** accounts for the difference between the defect and a point charge. The
mean of the potential over the cell is always zero. A short-ranged part near the defect
therefore shifts the potential everywhere else, and the background interacts with this
shift.

**The far atoms** are those whose sites lie outside the largest sphere around the defect
that fits into the Wigner–Seitz cell of the box. Its radius is half the shortest distance
between two images. Because the sites decide and not the positions, a relaxation or another
charge does not change which atoms count. A site exactly on the sphere is not far.

**The zero of the potential** is arbitrary in a periodic cell. The energy of a charged cell,
the valence band maximum and the potentials all depend on it, but their sum above does not.
A constant $c$ added to the potential of the cell with the defect changes its energy by
$-qc$ and the alignment by $+qc$.

!!! quote "Please cite"

    [Kumagai and Oba (2014)](../reference/references.md#kumagai2014) and [Freysoldt et al.
    (2009)](../reference/references.md#freysoldt2009) for the correction. [Komsa et al.
    (2012)](../reference/references.md#komsa2012) and [Freysoldt et al.
    (2011)](../reference/references.md#freysoldt2011) explain and compare such schemes.
