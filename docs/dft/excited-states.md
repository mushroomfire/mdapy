# Excited states of defects

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#excited-states)</p>

A colour centre absorbs and emits light by moving an electron between two of its levels in
the gap. `DFT(excitation=...)` computes the cell with that electron moved, by delta-SCF:
the occupations of the orbitals named are given, the density and the bands are made
self-consistent with them, and the energy, the forces and the virial are those of the
excited state. From them come the energies of absorption and emission, the structure the
defect relaxes to after it has absorbed, and the zero-phonon line.

## Naming the hole and the electron

`excitation` maps orbitals to the change of their occupation. An orbital is a spin and a
place, counted from the highest occupied band of that spin in the ground state:

| Orbital | Band |
|---|---|
| `("down", 0)` | the highest occupied of spin down |
| `("down", 1)`, `("down", 2)` | the lowest empty one, and the next |
| `("down", -1)` | the one below the highest occupied |

`{("down", 0): -1, ("down", 1): 1}` takes the electron of spin down from the highest
occupied band to the lowest empty one. The changes add up to zero, and each orbital holds
from 0 to 1 electrons after them. An electron moved between `"down"` and `"up"` changes the
moment by two.

The ground state is the one of `smearing="fixed"` and `total_magnetization=M`, which fills
the lowest bands of each spin ([fixed total moment](fixed-moment.md)); both are needed, as
without them no band is the highest occupied one of its spin. `total_magnetization` stays
the moment of the ground state, and `last["magnetization"]` gives that of the excited one.

## The nitrogen-vacancy centre

The negative nitrogen-vacancy centre of diamond has a triplet ground state. In the gap, a
level a₁ is full and a twofold level e holds two electrons of spin up; the light moves the
electron of spin down from a₁ to e. In the cubic cell of 64 sites, with one electron more
([charged cells](charged-cells.md)):

<!-- skip-test -->
```python
import numpy as np

from mdapy import System
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.simulation import minimize

diamond = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))  # 64 atoms
distance = np.linalg.norm(diamond["positions"] - 3.567, axis=1)  # from the middle atom
crystal = diamond.filter(distance > 0.1)  # 63 atoms
near = np.flatnonzero(distance[distance > 0.1] < 1.6)  # around the vacancy
elements = np.full(len(crystal), "C")
elements[near[0]] = "N"
center = System(crystal["positions"], crystal.box, elements=list(elements))
moments = np.zeros(len(center))
moments[near[1:]] = 0.7  # on the three carbon atoms around the vacancy

options = dict(
    kpoints=(1, 1, 1),
    smearing="fixed",
    charge=-1,
    total_magnetization=2,
    magmoms=moments,
    restart=True,
)
ground = DFT(800.0, **options)
at_ground = minimize(center, ground, max_force=0.01).system
lowest = ground.compute(at_ground).energy

halves = {("down", 0): -1, ("down", 1): 0.5, ("down", 2): 0.5}
excited = DFT(800.0, excitation=halves, **options)
excited.compute(at_ground)
excited.last["excitation_energy"]  # 1.887 eV, the vertical absorption

at_excited = minimize(at_ground, excited, max_force=0.01).system
highest = excited.compute(at_excited).energy
highest - lowest  # 1.750 eV, the zero-phonon line
highest - ground.compute(at_excited).energy  # 1.624 eV, the vertical emission
```

![Levels and energies of the nitrogen-vacancy centre](images/excited-states-nv.png)

The energy of both states along the line from the relaxed ground state (0) to the relaxed
excited one (0.41 Å amu<sup>1/2</sup>, each atom weighted by the root of its mass). The
light is absorbed at the first structure and emitted at the second.

| PBE, eV | absorption | zero-phonon line | emission |
|---|---|---|---|
| 63 atoms, a half in each e orbital | 1.887 | 1.750 | 1.624 |
| 63 atoms, the electron in one e orbital | 1.914 | 1.747 | 1.599 |
| cell of 512 sites ([Gali et al. 2009](../reference/references.md#gali2009)) | 1.910 | 1.706 | 1.534 |
| measured, as given there | 2.180 | 1.945 | 1.760 |

The cell of 64 sites is an example that runs in a minute, not a converged result: the
relaxation around the defect and its image reach across it, and the published cell, eight
times as large, gives values lower by 0.04 eV for the line and 0.09 eV for the emission.

The zero-phonon line here is the difference of the two minima of the energy. The
measured line holds the difference of the zero-point energies of the two states as well,
which is not computed. The bands around the line, with the phonons, are on the page
[Luminescence of defects](../properties/luminescence.md).

## The two partners of a degenerate level

An electron moved into a twofold level can sit in either partner. Two ways of writing it
answer two questions:

- **A half in each**, `{("down", 0): -1, ("down", 1): 0.5, ("down", 2): 0.5}`: the density
  keeps the symmetry of the defect, and nothing depends on which partners the bands
  happen to be. This is the state at the symmetric structure, for the vertical absorption
  and for a relaxation that keeps the symmetry.
- **One in one of them**, `{("down", 0): -1, ("down", 1): 1}`: the density has less
  symmetry than the defect, and the atoms follow it, the Jahn-Teller distortion. At the
  symmetric structure itself the direction is arbitrary; move the atoms slightly off it
  before the relaxation. In the cell above the distortion lowers the energy by 31 meV.

The orbitals named with the same occupation are followed as one space, so a rotation of the
partners into each other changes nothing.

With one electron in one partner the two levels lie close, and cross as the atoms move,
where the bands turn into each other at the slightest change. Within 0.14 eV (0.005 hartree) of an
orbital followed MDAPY therefore holds the direction it had, lets the density settle, and
turns it further, until it no longer turns; the energy falls to that of the best partner.
At the symmetric structure this takes some forty steps, where a half in each partner takes
ten, and hardly more than the halves in the later steps of a relaxation.

## How an orbital is followed

An emptied level sinks, and a filled one rises, by the energy an electron feels from
itself, a good part of an electron volt for a localized level. The order of the bands
changes with it, so that "the band of the same place" may be another orbital in the next
step, and the hole hops. MDAPY carries the occupations with the orbitals instead: in each
step the bands with the largest overlap with the orbitals of the start hold the
occupations given, and the other electrons fill the lowest of the remaining bands. This is
the maximum overlap method with fixed references
([Gilbert et al. 2008](../reference/references.md#gilbert2008);
[Barca et al. 2018](../reference/references.md#barca2018)) for the orbitals named.

The references are the bands of the ground state at the same positions, which `compute`
finds first. With `restart=True` a second computation of the same excitation, such as the
next step of a relaxation or a path, takes the orbitals of the last one and leaves the
ground state out. If its field does not converge from them, an atom is more than 0.25 Å from
where it was, or the cell has changed, it starts from the ground state again.

`last["excitation"]` tells what became of each orbital:

| Key | Type | Unit | Meaning |
|---|---|---|---|
| `spin`, `orbital`, `change` | str, int32, float64 | | as given |
| `occupation` | float64 | | what it holds, from 0 to 1 |
| `band` | int32 | | its band at the end, counted from 0 |
| `energy` | float64 | eV | the energy of that band |
| `overlap` | float64 | | the weight of the band in the orbitals followed, 1 at most |

An overlap above one half can belong to one band only. Below it MDAPY warns: the hole or the
electron has mixed with other bands, such as those of the valence band the level has sunk
into, and the state is no longer the one named. A larger cell, or HSE06, which holds the
levels in a wider gap, can bring it back.

With HSE06, where the hole and the electron share the same few atoms and their levels come
close, the exact exchange made from the last bands can overshoot, so that the field swings
between two states. MDAPY then takes only a part of each new exchange, as much as the last two
changes ask for ([Irons and Tuck 1969](../reference/references.md#irons1969)); at the end the
exchange is that of the bands themselves, as in every other field. Such a field takes more
steps: 30 to 277 for the negative nitrogen-vacancy centre in 63 atoms of diamond with a whole
electron in one of the two e orbitals, the most at the symmetric positions of the ground
state, against 16 with half an electron in each. HSE06 may take three times `max_iterations`
steps, 300 by default; raise `max_iterations` where the changes of the density still fall at
the end. Where they do not, the computation ends in `CalculationFailed` whatever
`max_iterations` is. One case is known: the lowest excitation of formaldehyde, whose hole and
electron are 0.26 eV apart, converges near the positions of the ground state, but not with the
C–O bond 0.03 Å longer.

`last["ground_energy"]` and `last["excitation_energy"]` (eV) are there whenever the ground
state was computed too, at the same positions.

## What the energy is

With the occupations f given, the energy is that of the density of the bands filled with
them, and it is stationary, not lowest, at the eigenvectors of the Hamiltonian of that
density. So the forces and the virial are derivatives of the energy as in the ground state,
and dE/df of an orbital is its eigenvalue
([Janak 1978](../reference/references.md#janak1978)).

The state is one determinant. The triplet excited state <sup>3</sup>E of the
nitrogen-vacancy centre with S<sub>z</sub> = 1 is one, and is described; its singlets are
not, as each is a mixture of several, and the energy of an electron with its spin turned
over is in general that of a mixture of a singlet and a triplet. The errors of the
functional remain: PBE places the zero-phonon line of the centre below the measured one,
and HSE06 close to it ([Gali et al. 2009](../reference/references.md#gali2009)).

The number of bands follows the highest orbital named, with a margin; give `bands` for
more. In a small cell the defect repeats at a distance of a few bonds, and its levels
broaden into bands of which Γ is one point: check the energies against a larger cell.

## What it takes and what it refuses

Norm-conserving, ultrasoft and PAW pseudopotentials; LDA, PBE, r2SCAN and HSE06; DFT+U;
`charge`; mixed precision; several GPUs. The symmetry of the crystal is not used, as the
excited state may have less of it. Refused, each with `InvalidParameter` and its reason:

- a `smearing` other than `"fixed"`, an `electron_temperature`, or no
  `total_magnetization`, and with it noncollinear spins, spin-orbit coupling, spin spirals
  and constrained moments;
- more than one k-point: a mesh stands for a crystal of cells, and an electron would be
  excited in every one of them;
- `symmetry=True`;
- `basis_correction=True`, whose fields at other cutoffs would not follow the orbitals; the
  derivative of the ground state can be given as a number;
- changes that do not add up to zero, or that leave an orbital with less than none or more
  than one electron. An electron taken out of the cell is a [charge](charged-cells.md).

Of the [electronic structure](electronic-structure.md) of an excited state, `cohp` is
refused, whose integrals fill the bands to one level.
