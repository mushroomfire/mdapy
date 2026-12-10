# Noncollinear magnetism and spin-orbit coupling

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · under development: see [How it was checked](verification.md)</p>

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

A number among vectors in a mapping by element stands along z. Without spin-orbit coupling
the energy does not depend on the direction of the magnetization as a whole, only on the
angles between its parts: moments that all start parallel to one direction give the energy,
the forces, the stress and the levels of the collinear computation, the magnetization along
that direction. Exchange and correlation take the densities of spin up and down along the
local magnetization, (n ± |**m**|)/2, as Quantum ESPRESSO does; with PBE, |**m**| takes the
sign of **m** along the first moments when they all start parallel (Quantum ESPRESSO's
`lsign`), so that a magnetization that changes sign keeps the collinear energy. The first
bands start up and down along that direction (along z otherwise), the first moments are held
as for collinear spins. A state the field reaches only by turning moments, as two moments
started at an angle that is not a stationary one, converges slowly: the angle relaxes over
the steps.

The symmetry is that of the magnetic group, as in Quantum ESPRESSO: the operations of the
crystal that take the moment of each atom, an axial vector, to that of the atom it moves to,
and those that reverse it, joined with time reversal. The k-points are the irreducible ones
of those operations, without time reversal by itself, which turns the moments over; the
magnetization is made symmetric as an axial vector. Iron in its cubic cell of two atoms,
magnetized along z, keeps 16 of the 48 rotations of the crystal and 16 more joined with time
reversal, each with and without the translation to the body centre: 75 of the 512 k-points
of an 8 × 8 × 8 mesh, against 35 without spin. The first moments decide the group: a state the
field would reach only by breaking it stays out of reach, as with collinear spins;
`symmetry=False` lets the moments turn freely.

Noncollinear spins take norm-conserving, ultrasoft and PAW pseudopotentials, as Quantum
ESPRESSO does: the occupations of the projectors come in four parts, of the charge and of
the three components of the magnetization, each with its augmentation charges, and the
strengths of the projectors on each spinor block hold the integrals of V and of **B** over
those charges. The one-center terms of PAW take LDA of (n ± |**m**|)/2 on the directions
of the quadrature and, with PBE, the gradient correction of the spin densities expanded
again in harmonics, as Quantum ESPRESSO's. Not DFT+U, for now;
`precision="mixed"` solves their first steps in single precision as it does collinear
bands. `hirshfeld` and `bader` give magnetized spinors vector moments, (N, 3), and `start`
takes their density of four functions. The
[electronic structure](electronic-structure.md) takes them, and spin-orbit
coupling, as it takes collinear spins.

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

The projectors of l and j act through the states of total angular momentum j, as in
Quantum ESPRESSO ([Theurich and Hill 2001](../reference/references.md#theurich2001)):
D_ij of the file times the projector on those states, on both spins at once. Without
`magmoms` the magnetization is held at zero, the charge density alone, as Quantum ESPRESSO's
`domag = .false.`: a nonmagnetic crystal, its levels in Kramers pairs, whose k-points
reduce by every operation of the crystal and by time reversal. With them, numbers
along z or vectors, the magnetization follows the moments as for noncollinear spins, and its
direction now changes the energy: the difference between two directions is the energy of
magnetic anisotropy, micro- to millielectronvolts, which needs dense meshes of k-points;
the [force theorem](magnetic-anisotropy.md) gives it from one collinear field.
Scalar-relativistic pseudopotentials may stand beside fully relativistic ones and act alike
on both spins. Without `spin_orbit`, fully relativistic ones act through their
scalar-relativistic average, the projectors of j = l ± 1/2 of each l weighted by 2j + 1,
as Quantum ESPRESSO averages them. Spin-orbit takes
norm-conserving pseudopotentials only, for now, and otherwise what noncollinear spins take.
