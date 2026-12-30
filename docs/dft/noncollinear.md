# Noncollinear magnetism and spin-orbit coupling

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

With collinear spins, every moment points up or down along one axis. Two options go beyond
this. `magmoms` given as vectors let the moments point in any direction, and
`spin_orbit=True` couples the spin of the electrons to their motion. In both cases the
bands become spinors, each with a spin-up and a spin-down part, and each band contains one
electron instead of two.

## Noncollinear magnetism

Give `magmoms` as vectors to compute magnetic orders such as spirals, and the triangular
and canted orders of frustrated magnets. The magnetization is then a vector field whose
direction can change from point to point:

<!-- skip-test -->
```python
import numpy as np

from mdapy.calculators import DFT

# triangle: a System of three atoms of a triangular lattice, periodic along a, b and c;
# their moments at 120 degrees in the plane
moments = 2.0 * np.array(
    [[np.cos(t), np.sin(t), 0.0] for t in np.radians([0, 120, 240])]
)
dft = DFT(800.0, kpoints=(6, 6, 8), magmoms=moments)
result = dft.compute(triangle, ("energy", "forces", "virial"))
dft.last["magnetization"]  # the vector of the cell, near zero
dft.last["magnetic_moments"]  # (3, 3): the vector of each atom
```

In a mapping by element, a number among the vectors stands for a moment along z.
[Vibrations and magnetic
structures](../analysis/visualization/vibrations-and-moments.md#magnetic-structures) shows how to
draw the moments as arrows.

Turning moments relax slowly in the self-consistent calculation. Start from moments near
the state you look for.

- **Direction.** Without spin-orbit coupling, the energy depends only on the angles between
  the moments. If all moments start parallel, the energy, the forces, the stress and
  the levels are those of the collinear calculation.
- **Symmetry.** The starting moments determine the magnetic group, which reduces the
  k-points. It contains the operations of the crystal that keep the moments, and those
  that reverse them, combined with time reversal. The calculation cannot reach a state
  that breaks this symmetry. With `symmetry=False`, the moments can turn freely.
- **Pseudopotentials.** Norm-conserving, ultrasoft and PAW ones work. HSE06 needs
  norm-conserving ones.
- **Other options.** [DFT+U](functionals.md#dftu), `precision="mixed"` and `start` work as
  with collinear spins, and `hirshfeld` and `bader` give the moments as vectors, (N, 3).
  The functionals `"r2scan"` and `"kdt16"` do not support noncollinear spins. Of the
  [electronic structure](electronic-structure.md), `cohp` and the responses to fields and
  displacements do not support them.

### Exchange and correlation of turning moments

At each point, exchange and correlation are computed from the densities (n ± |**m**|)/2
along the local magnetization, as in Quantum ESPRESSO. With LDA, the two programs
therefore agree.

The gradient correction of exchange in PBE, PBEsol and HSE06 is different. The gradient of
(n ± |**m**|)/2 has a kink where **m** vanishes. Where |**m**| is small compared with n,
MDAPY therefore uses the multi-collinear approach ([Pu et al.
2023](../reference/references.md#pu2023)), which averages the collinear correction over
all directions. With PBE and moments that are not parallel, the energies consequently
differ from those of Quantum ESPRESSO.

The difference is not small. In a spiral of bcc iron, the moments turn by 45° from one
plane of atoms to the next. MDAPY finds this spiral 39 meV per atom above the collinear
ferromagnet. With the gradient of |**m**|, the value is 50 to 51 meV, both in MDAPY and in
the all-electron code Elk ([the
check](verification.md#iron-with-other-pseudopotentials-and-with-elk)).

Part of this difference exists however little the moments turn. Between the atoms the
magnetization changes sign, and |**m**| has kinks there. As a result, Elk finds even the
noncollinear calculation of the ferromagnet 6.5 meV per atom above the collinear one.
Relative to the noncollinear ferromagnet, the form with |**m**| still raises the spiral of
iron by 14 %, and the stiffness of [FeGe](verification.md#fege) by 19 %.

Therefore, compare energies of turned moments only within one form, and do not mix the two
forms in a training set.

## Spin-orbit coupling

`spin_orbit=True` couples the spin of the electrons to their motion around the nuclei.
This splits the levels of heavy elements by tenths of an eV to eV, for example the 6p
levels of lead or the 5d levels of gold and tungsten. It also ties the direction of the
magnetization to the crystal.

The calculation needs fully relativistic pseudopotentials, such as the FR sets of
PseudoDojo. Each of their projectors belongs to an angular momentum l and a total angular
momentum j = l ± 1/2.

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.phonons import primitive_cell

gold = primitive_cell(build_crystal("fcc", 4.08, elements="Au"))
iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
dft = DFT(800.0, kpoints=(8, 8, 8), spin_orbit=True, pseudopotentials="pd-fr")
result = dft.compute(gold, ("energy", "forces", "virial"))  # no magnetization

dft = DFT(1200.0, kpoints=(12, 12, 12), spin_orbit=True,
          magmoms=[[0.0, 0.0, 2.5]], pseudopotentials="pd-fr")  # fmt: skip
dft.compute(iron)  # magnetized along z; along x gives another energy
```

- **Without `magmoms`**, the magnetization is held at zero, as with `domag = .false.` in
  Quantum ESPRESSO. Use this for a nonmagnetic crystal.
- **With `magmoms`**, as numbers along z or as vectors, the energy depends on the
  direction of the magnetization. The difference between two directions is the magnetic
  anisotropy energy. It is only micro- to millielectronvolts and needs dense meshes of
  k-points. The [force theorem](magnetic-anisotropy.md) computes it from one collinear
  calculation.
- **Pseudopotentials.** Fully relativistic norm-conserving, ultrasoft and PAW ones work,
  such as the `rel-pbe` datasets of pslibrary. You can combine them with
  scalar-relativistic ones, which act in the same way on both spins.
- **Fully relativistic files without `spin_orbit`.** Norm-conserving ones are averaged to
  scalar-relativistic ones, as in Quantum ESPRESSO. Ultrasoft and PAW ones are refused, so
  use their scalar-relativistic files.
- **Other options.** The same options work as with noncollinear spins, except that
  DFT+U needs norm-conserving pseudopotentials.

### How it is computed

The projectors act on the states of total angular momentum j
([Theurich and Hill 2001](../reference/references.md#theurich2001)). With ultrasoft and
PAW pseudopotentials, the augmentation charges are included
([Dal Corso and Mosca Conte 2005](../reference/references.md#dalcorso2005),
[Dal Corso 2010](../reference/references.md#dalcorso2010)).

With PBE and moments that all start parallel, the gradient correction uses the sign of
**m** along their direction. Spin-orbit coupling can turn **m** by more than 90° from this
direction at some points, where the sign jumps, and the calculation of `pw.x` then does
not settle. MDAPY uses a smooth sign instead, so that iron with PAW converges in about 20
steps. The magnetic anisotropy energy is within 1 % of the value of `pw.x`, and the moment
is 0.01 to 0.04 μB smaller.
