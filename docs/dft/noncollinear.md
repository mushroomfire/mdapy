# Noncollinear magnetism and spin-orbit coupling

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

Moments given as vectors make the spins noncollinear, and `spin_orbit=True` couples the spin of the electrons to their motion; both make the bands spinors.

## Noncollinear magnetism

With `magmoms` of vectors the spins are noncollinear: each band is a spinor of a spin-up
and a spin-down part and holds one electron, and the magnetization is a vector field
that turns from point to point, as in the spirals, the triangular and the canted orders of
frustrated magnets:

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

A number among vectors in a mapping by element stands along z. A state the field reaches
only by turning moments converges slowly, as the angle relaxes over the steps: start from
moments near the state you look for.

- **Direction**: without spin-orbit coupling the energy depends only on the angles between
  the moments. Moments that all start parallel give the energy, the forces, the stress and
  the levels of the collinear computation.
- **Symmetry**: the first moments decide the magnetic group, and with it the k-points: the
  operations of the crystal that keep the moments, and those that reverse them, joined with
  time reversal. A state that breaks it stays out of reach; `symmetry=False` lets the
  moments turn freely.
- **Pseudopotentials**: norm-conserving, ultrasoft and PAW.
- **With other options**: [DFT+U](functionals.md#dftu), `precision="mixed"`, `start`, and the
  [electronic structure](electronic-structure.md) take noncollinear spins as they take
  collinear ones; `hirshfeld` and `bader` give the moments as vectors, (N, 3).

Exchange and correlation take the densities (n ± |**m**|)/2 along the local magnetization,
as Quantum ESPRESSO does. The gradient correction of exchange of PBE, PBEsol and HSE06
differs: where |**m**| is small against n it is that of the multi-collinear approach
([Pu et al. 2023](../reference/references.md#pu2023)), the collinear correction averaged
over all directions, as that of (n ± |**m**|)/2 has a kink where **m** vanishes. With PBE
and moments that are not parallel the energies therefore differ from those of Quantum
ESPRESSO; with LDA they agree.

The difference is not small. In bcc iron a spiral whose moments turn by 45° from one plane
of atoms to the next lies 39 meV per atom above the collinear ferromagnet, and 50 to 51 meV with
the gradient of |**m**|, in MDAPY and in the all-electron code Elk
([the check](verification.md#iron-with-other-pseudopotentials-and-with-elk)). Part of that is there
however little the moments turn: once its spins are noncollinear, Elk has the ferromagnet
itself 6.5 meV per atom above the collinear one, as |**m**| has its kinks between the atoms, where
the magnetization changes sign. Counted from the noncollinear ferromagnet
the form on |**m**| still raises that spiral of iron by 14 %, and the stiffness of
[FeGe](verification.md#fege) by 19 %. Compare energies of turned moments, and train on them,
within one form.

## Spin-orbit coupling

`spin_orbit=True` couples the spin of the electrons to their motion around the nuclei, which
splits the levels of heavy elements by tenths of an eV to eV, as the 6p of lead or the 5d
of gold and tungsten, and ties the direction of a magnetization to the crystal. The bands are
spinors, as for noncollinear spins, and the pseudopotentials are fully relativistic: each
projector belongs to l and to a total angular momentum j = l ± 1/2, PseudoDojo's FR sets.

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

- **Without `magmoms`** the magnetization is held at zero, as with `domag = .false.` of
  Quantum ESPRESSO: a nonmagnetic crystal.
- **With them**, numbers along z or vectors, the direction of the magnetization changes the
  energy. The difference between two directions is the energy of magnetic anisotropy, micro-
  to millielectronvolts, which needs dense meshes of k-points; the
  [force theorem](magnetic-anisotropy.md) gives it from one collinear field.
- **Pseudopotentials**: fully relativistic norm-conserving, ultrasoft and PAW ones, such as
  the `rel-pbe` datasets of pslibrary. Scalar-relativistic ones may stand beside them and act
  alike on both spins.
- **Without `spin_orbit`** fully relativistic norm-conserving ones act through their
  scalar-relativistic average, as in Quantum ESPRESSO; ultrasoft and PAW ones are refused:
  take their scalar-relativistic files.
- **With other options** it takes what noncollinear spins take.

The projectors act through the states of total angular momentum j
([Theurich and Hill 2001](../reference/references.md#theurich2001)), those of ultrasoft and
PAW pseudopotentials with their augmentation charges
([Dal Corso and Mosca Conte 2005](../reference/references.md#dalcorso2005),
[Dal Corso 2010](../reference/references.md#dalcorso2010)).

With PBE and moments that all start parallel, the gradient correction takes the sign of **m**
along their direction, which jumps where spin-orbit coupling turns **m** past 90° from it: the
field of `pw.x` then does not settle. MDAPY takes a smooth sign there, so that iron with PAW
converges in about 20 steps; its energy of magnetic anisotropy is within 1 % of that of
`pw.x`, and its moment 0.01 to 0.04 μB smaller.
