# Charged defects

`finite_size_correction` corrects the energy of a charged point defect for the size of its
cell, `defect_formation_energy` gives its formation energy against the Fermi level, and
`charge_transition_levels` the levels where one charge state gives way to another. They
take the energies and potentials of the [DFT](../dft/charged-cells.md) or of any other
program; the vacancies of metals need none of this
([Defect energies](defect-energies.md)).

The vacancy of diamond with one electron more, in the cubic cell of 64 sites. The DFT
gives the energies of the perfect crystal and of the cell with the defect and the
electrostatic potential at their atoms, with the same settings for both. The correction
needs these and the dielectric constant, 5.79 from [`dielectric`](../dft/dielectric.md)
of the primitive cell with 12 × 12 × 12 wave vectors:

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

From these files, [`crystal.xyz`](charged-defects/crystal.xyz) and
[`vacancy-1.xyz`](charged-defects/vacancy-1.xyz), on any computer:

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

![Potential around the negative vacancy of diamond](images/charged-defects-potential.png){ width="60%" }

*The potential energy of an electron at the atoms around the vacancy, less that in the
perfect crystal; the same of point charges in the dielectric medium; and the difference
of the two. Beyond the dashed line the difference scatters about its mean, the full line,
which aligns the two cells.*

The other charge states, [`vacancy+1.xyz`](charged-defects/vacancy+1.xyz),
[`vacancy+0.xyz`](charged-defects/vacancy+0.xyz) and
[`vacancy-2.xyz`](charged-defects/vacancy-2.xyz), come in the same way, each relaxed at
its charge and spin. With
the energies and corrections of all, the valence band maximum and the gap of the
crystal, and the chemical potential of the atom taken out, that of diamond:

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

![Formation energies of the vacancy of diamond](images/charged-defects-levels.png){ width="60%" }

*The formation energy of the vacancy of diamond in its charge states against the Fermi
level, from the valence to the conduction band of PBE: V⁺, V⁰, V⁻ and V²⁻ follow each other
as it rises.*

The example is not a converged result: the atoms were relaxed with Γ alone, and forces of
up to 0.6 eV/Å are left at 2 × 2 × 2; V⁰ is the state of two unpaired electrons; that
without them, relaxed on its own, lies 0.23 eV higher in PBE.

## What to give

**The dielectric constant.** A number or the (3, 3) tensor. Around a defect whose atoms
relax, the ions screen the charge as well as the electrons do: take the static tensor,
the part of the electrons, which [`dielectric`](../dft/dielectric.md) gives, plus that of
the ions. In diamond and silicon the atoms carry no Born effective charge and the part of
the ions is zero; in oxides and nitrides it can be the larger one. With the atoms held at the sites
of the perfect crystal only the electrons screen: take their part alone, as for the
vertical transition of a neutral defect that takes up or gives a charge. A vertical
transition from a charged state is screened by both, the first charge by ions and
electrons and the change by the electrons, and needs a correction of its own
([Gake et al. 2020](../reference/references.md#gake2020)), which is not here.

**The potentials.** The electrostatic potential energy of an electron at each atom in eV,
without exchange and correlation, in both cells by the same program and settings.
`electrostatic_potential().at(positions)` averages that of the DFT around each atom with a
Gaussian of 0.5 Å, with any kind of pseudopotential. A program that gives the potential
of a positive charge needs the other sign.

**The valence band maximum.** On the scale of the same potentials. With whole bands
`fermi` of the perfect crystal is the highest occupied level of its mesh of k-points,
which is the maximum only if the mesh holds its wave vector: Γ, in every mesh of the DFT,
for diamond and most semiconductors. Otherwise take the bands along a path,
`bands = structure.band_structure("auto")` and, with n electrons in the cell and no spin,
`bands.energies[0, :, n // 2 - 1].max() + bands.fermi`. An error of the maximum enters
the formation energy times the charge. Bands on a path have a small error of their own where the
cutoff lies just above the energy of a shell of plane waves, which then leaves the basis from one
k-point to the next: at 700 eV the maximum along the path in diamond lies 6 meV above Γ, at 720 eV
it is Γ itself.

**The energies.** As computed, of the same cell, cutoffs, k-points and functional. The
chemical potentials are on the same scale, such as the energy per atom of the crystal of
an element.

## Parameters

| Function | Parameters |
|---|---|
| `finite_size_correction(perfect, defect, charge, epsilon, perfect_potential, defect_potential, *, position=None)` | the perfect crystal and the cell with the defect, `System`s in the same box with `element`; the `charge` in e, positive with electrons removed; the dielectric constant or tensor; the potential energy of an electron at each atom of each cell in eV; the `position` of the defect in Å, by default the middle of the vacancies, interstitials and atoms of another element found |
| `defect_formation_energy(perfect, defect, perfect_energy, defect_energy, chemical_potentials, *, vbm=None, correction=None)` | the two cells, whose atoms are counted; their energies in eV; a dict of the chemical potential in eV of each element exchanged; the valence band maximum in eV; the `FiniteSizeResult`, which holds the charge, none for a neutral defect |
| `charge_transition_levels(states, gap)` | the `DefectFormationResult` of each charge, several of one charge such as its spin states, of which the lowest counts; the band gap in eV |
| `band_filling(eigenvalues, occupations, weights, vbm, cbm, *, shift=0.0)` | the bands of the cell with the defect, as the [file of a ground state](../dft/logs.md#the-ground-state-in-a-file) holds them; the band edges of the perfect crystal in eV; the `shift` of the `FiniteSizeResult` |

## Results

| Attribute | Type | Meaning |
|---|---|---|
| **`FiniteSizeResult`** | | |
| `energy` | float64 | the correction in eV, `point_charge + alignment` |
| `point_charge`, `alignment` | float64 | its two parts in eV |
| `shift` | float64 | how much higher the bands of the crystal lie in the cell of the defect, in eV; the alignment is the charge times it |
| `scatter` | float64 | the standard deviation in eV of the difference over the atoms far from the defect |
| `localization` | float64 | the part of the potential of a point charge that the cell shows ([below](#when-it-holds)) |
| `charge`, `epsilon`, `position`, `radius` | | the charge, the (3, 3) tensor, the position of the defect and the radius in Å beyond which the site of an atom is far |
| `atoms`, `sites` | (M,) int64 | the atoms that keep a site of the crystal, and that site |
| `distance`, `difference`, `model`, `far` | (M,) float64, `far` bool | of each: its distance from the defect in Å, the potential less that of the crystal and that of the point charges in eV, and whether it is far |
| **`DefectFormationResult`** | | |
| `energy`, `at(fermi)` | float64 | the formation energy in eV with the Fermi level at the valence band maximum, and at `fermi` eV above it |
| `defect`, `perfect`, `chemical`, `reference`, `point_charge`, `alignment` | float64 | its parts in eV: `defect - perfect + chemical + reference + point_charge + alignment` |
| `charge`, `added` | | the charge, and the atoms added (+) or removed (−) of each element |
| **`TransitionLevelsResult`** | | |
| `charges`, `energies`, `states` | (Q,) | each charge, its lowest formation energy at the valence band maximum, and which of the states given has it |
| `levels`, `level(q1, q2)` | (Q, Q) float64 | the level between two charges in eV above the valence band maximum |
| `stable`, `transitions` | (T + 1,), (T,) float64 | the charges that are stable in the gap as the Fermi level rises, and the levels between them |
| `energy(fermi)` | float64 | the lowest formation energy at `fermi` |
| **`BandFillingResult`** | | |
| `electrons`, `holes` | float64 | those of the cell above the conduction band minimum and below the valence band maximum |

## For a training set

A potential is best trained on the energies as computed: the correction belongs to the
cell, not to the positions of its atoms, and the forces need none. Each frame can hold the
parts, to be added when formation energies are compared: `point_charge`, which is
the same for every frame of one charge in one cell; `alignment`, with the `scatter`; and
the valence band maximum of the perfect crystal in the same cell, which enters with the
charge. They are plain numbers, so `System.info` or the comment line of a file takes them.

## When it holds

The charge has to be held within the cell, and the crystal around it has to respond as
its dielectric tensor. Two numbers tell:

- `scatter` is what is left of the potential far away when that of the point charges and
  the mean are taken off. The alignment is known to about the charge times it over the
  root of the number of far atoms, and to what the choice of these atoms changes.
- `localization` is the slope of the potential against that of the point charges over
  the atoms beyond half of `radius`: near 1 for a charge the cell holds, 0 for one spread
  over it. A Gaussian charge whose width is half the radius gives about 0.5, and its
  corrected energy is off by less than 2 % of q²/(εR); one of 0.8 of the radius 0.07, and
  the correction warns below 0.1. In a small cell the potential of the neutral defect adds to
  the slope, with the sign of the charge: the vacancy of 64 sites above gives 0.72 as V⁻
  and 0.20 as V⁺. The potentials of these less that of V⁰ mirror each other within 0.02 eV:
  both hold their charge.

What is left depends on the cell and on the k-points
([Verification](../dft/verification.md#charged-defects)). In diamond, unrelaxed and with one charge,
the corrected energies of 64 and 216 sites agree within 0.001 eV for V⁻ and 0.02 eV for N⁺, once the
k-points of each are converged. Take the 0.02 eV as the accuracy in 64 sites: errors of that size
cancel in part for V⁻. Γ alone is wrong by 0.6 eV for V⁻ in 64 sites and by 0.08 eV in 216.
Converge the k-points of the smaller cell first, and compare cells only then. A level that is
partly filled is a band in a small cell, and the energy its electrons gain in it is no matter of the
charge: the neutral vacancy moves by 0.10 eV between the same two cells, and the correction does
not touch it.

An electron in the conduction band or a hole in the valence band is not a charge of the
defect, and no correction of this kind makes its energy that of a localized state.
`band_filling` counts them, with the edges moved by `shift`, and warns; the filling of
the bands ([Lany and Zunger 2008](../reference/references.md#lany2008)) is not corrected:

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

The correction is that of a crystal in every direction. A slab, a wire or a molecule in a
vacuum is refused, as the medium around its charge is not one dielectric. In a crystal
whose tensor is far from isotropic a compact charge is not a sphere of the medium, and
part of the error stays: in tests with a Gaussian charge and constants of 3.2 to 7.5,
0.02 eV of 1.1 eV. The stress of a charged cell gets no correction
([Charged cells](../dft/charged-cells.md#forces-and-stress)).

## Errors

`finite_size_correction` raises `InvalidParameter` for two cells in different boxes or
of different crystals, a crystal that is not periodic or has a layer of 6 Å without atoms,
a tensor that is not symmetric or below 1, potentials of the wrong number, no atom beyond
`radius`, and a position that is not given and cannot be found: a defect that only moves
atoms, such as a trapped charge, or sites that differ in several places.
`defect_formation_energy` raises it without the chemical potential of an element
exchanged and for a charge without `vbm`, and `charge_transition_levels` without states,
for states of different atoms and for a gap that is not positive. `MissingProperty` is
raised for cells without `element`.

## Definition

The formation energy of a defect of charge $q$ is

$$
E_f = E_\text{defect} - E_\text{perfect} - \sum_i n_i \mu_i
+ q\,(E_\text{VBM} + E_F) + E_\text{corr},
$$

$n_i$ the atoms of element $i$ added, $\mu_i$ their chemical potential and $E_F$ the Fermi
level above the valence band maximum. Two charges are as stable at
$\varepsilon(q/q') = [E_f(q) - E_f(q')]/(q' - q)$, the energies at $E_F = 0$.

The correction is that of
[Kumagai and Oba (2014)](../reference/references.md#kumagai2014), who extended that of
[Freysoldt et al. (2009)](../reference/references.md#freysoldt2009) to tensors and to
the potentials at the atoms. With $v(\mathbf r)$ the potential of unit point charges, one
in each cell of volume $\Omega$, in the medium of the dielectric tensor $\epsilon$ with
the background that makes them neutral, its mean zero,

$$
v(\mathbf r) = \sum_{\mathbf R} \frac{\operatorname{erfc}(\gamma s_{\mathbf R})}
{\sqrt{\det\epsilon}\; s_{\mathbf R}}
+ \frac{4\pi}{\Omega} \sum_{\mathbf G \neq 0}
\frac{e^{-\mathbf G \epsilon \mathbf G / 4\gamma^2}}{\mathbf G \epsilon \mathbf G}\,
e^{i \mathbf G \cdot \mathbf r} - \frac{\pi}{\Omega \gamma^2},
\qquad s_{\mathbf R}^2 = (\mathbf r + \mathbf R)\, \epsilon^{-1} (\mathbf r + \mathbf R),
$$

whatever $\gamma$, and $v_M$ the same at a charge without its own term, the two parts are

$$
E_\text{corr} = -\tfrac12 q^2 v_M + q\, \big\langle U_\text{defect}(\mathbf r_i)
- U_\text{perfect}(\mathbf r_i) + q\, v(\mathbf r_i) \big\rangle_\text{far},
$$

$U$ the potential energy of an electron, $-q v$ that from the point charges. In a cube of
side $L$ and an isotropic medium the first part is $\alpha q^2 / (2 \epsilon L)$ with
$\alpha = 2.8373$. The second holds what is not a point charge: the potential averages to
zero over the cell, so a short-ranged part of it near the defect shifts all the rest, with
which the background interacts. The atoms far from the defect are those outside the
sphere that touches the Wigner–Seitz cell of the box, its `radius` half the shortest vector
between two images; the site of an atom decides, so that a relaxation and the other charges
keep the same atoms, and a site on the sphere is not one of them.

The energy of a charged cell, the valence band maximum and the potentials all move with the
zero of the potential, and only the sum above does not: a constant $c$ on the potential of
the defect's cell changes its energy by $-qc$ and the alignment by $+qc$.

!!! quote "Please cite"

    [Kumagai and Oba (2014)](../reference/references.md#kumagai2014) and
    [Freysoldt et al. (2009)](../reference/references.md#freysoldt2009) for the
    correction; [Komsa et al. (2012)](../reference/references.md#komsa2012) and
    [Freysoldt et al. (2011)](../reference/references.md#freysoldt2011) explain and
    compare such schemes.
