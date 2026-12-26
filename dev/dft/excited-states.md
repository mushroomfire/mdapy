# Excited states of defects

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#excited-states)</p>

A color center is a defect that absorbs and emits light: an electron moves between two of
its levels in the band gap. `DFT(excitation=...)` computes the cell with this electron
moved, using the delta-SCF method. You choose the orbitals and their occupations. MDAPY
then makes the density and the bands self-consistent with these occupations and returns
the energy, forces and virial of the excited state.

From them you can get the energies of absorption and emission, the structure to which the
defect relaxes after absorption, and the zero-phonon line.

## Naming the hole and the electron

`excitation` is a dictionary from orbitals to the changes of their occupations. An orbital
is written as a spin and a number, counted from the highest occupied band of this spin in
the ground state:

| Orbital | Band |
|---|---|
| `("down", 0)` | the highest occupied band of spin down |
| `("down", 1)`, `("down", 2)` | the lowest empty band and the next one |
| `("down", -1)` | the band below the highest occupied one |

`{("down", 0): -1, ("down", 1): 1}` moves the spin-down electron from the highest occupied
band to the lowest empty one. The changes must add up to zero, and afterwards each orbital
must have an occupation between 0 and 1. Moving an electron between `"down"` and `"up"`
changes the moment by two.

The numbers count from a ground state in which each spin fills its lowest bands. You
therefore have to set `smearing="fixed"` and `total_magnetization=M` ([fixed total
moment](fixed-moment.md)). `total_magnetization` remains the moment of the ground state.
The moment of the excited state is in `last["magnetization"]`.

## The nitrogen-vacancy center { #the-nitrogen-vacancy-centre }

The negative nitrogen-vacancy center of diamond has a triplet ground state. In the gap, it
has a full level a₁ and a twofold level e with two spin-up electrons. Light moves the
spin-down electron from a₁ to e. The example uses the cubic cell of 64 sites with one
additional electron ([charged cells](charged-cells.md)):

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

![Levels and energies of the nitrogen-vacancy center](images/excited-states-nv.png)

*The energy of both states along the line from the relaxed ground state (0) to the relaxed
excited state (0.41 Å amu<sup>1/2</sup>, where each atom is weighted by the square root of
its mass). Light is absorbed at the first structure and emitted at the second.*

| PBE, eV | absorption | zero-phonon line | emission |
|---|---|---|---|
| 63 atoms, half an electron in each e orbital | 1.887 | 1.750 | 1.624 |
| 63 atoms, the electron in one e orbital | 1.914 | 1.747 | 1.599 |
| cell of 512 sites ([Gali et al. 2009](../reference/references.md#gali2009)) | 1.910 | 1.706 | 1.534 |
| measured, as given there | 2.180 | 1.945 | 1.760 |

The cell of 64 sites is an example that runs in a minute; its results are not converged.
The relaxation around the defect and around its periodic image meet in it. In the
published calculation, the cell is eight times as large, and the zero-phonon line is lower
by 0.04 eV and the emission by 0.09 eV.

The zero-phonon line here is the difference between the two energy minima. The measured line
also contains the difference between the zero-point energies of the two states, which is not
computed here. For the phonon bands next to the line, see
[Luminescence of defects](../properties/luminescence.md).

## The two partners of a degenerate level

A twofold level consists of two orbitals of the same energy, its partners. You can place the
electron in two ways, which answer different questions:

- **Half an electron in each partner**,
  `{("down", 0): -1, ("down", 1): 0.5, ("down", 2): 0.5}`. The density keeps the symmetry
  of the defect, and the result does not depend on which combination of the partners the
  bands happen to be. Use this at the symmetric structure for the vertical absorption, and
  for a relaxation that keeps the symmetry.
- **The whole electron in one partner**, `{("down", 0): -1, ("down", 1): 1}`. The density
  then has less symmetry than the defect, and the atoms follow it: this is the Jahn-Teller
  distortion. At the symmetric structure itself, its direction is arbitrary, so displace
  the atoms slightly before the relaxation. In the cell above, the distortion lowers the
  energy by 31 meV.

Orbitals with the same occupation are followed together as one space. Mixing the partners
with each other therefore changes nothing.

With the whole electron in one partner, the two levels are close and cross as the atoms
move. Near the crossing, small changes of the potential mix the two bands, and the density
can change strongly from step to step. For bands within 0.14 eV (0.005 hartree) of a
followed orbital, MDAPY therefore keeps the orbital's direction fixed, lets the density
settle, and then turns it further, until it no longer turns. In this way, the energy falls
to that of the best partner. At the symmetric structure this takes about forty steps,
compared with ten for half an electron in each partner. In the later steps of a
relaxation, it takes hardly more steps than with half an electron in each.

## How an orbital is followed

**Why it is needed.** When a level is emptied, its energy falls, and when it is filled,
its energy rises. The reason is the interaction of an electron with itself, which is a
good part of an electronvolt for a localized level. The order of the bands changes with
it. The band with the same number can then be another orbital in the next step, and the
hole would jump between orbitals.

**What MDAPY does.** It ties the occupations to the orbitals instead. In each step, the
bands with the largest overlap with the starting orbitals get the occupations you chose,
and the other electrons fill the lowest remaining bands. This is the maximum overlap
method with fixed references ([Gilbert et al.
2008](../reference/references.md#gilbert2008); [Barca et al.
2018](../reference/references.md#barca2018)), applied to the orbitals you named.

**Where the references come from.** `compute` first calculates the ground state at the
same positions and uses its bands. With `restart=True`, the next calculation of the same
excitation, for example in a relaxation or along a path, uses the orbitals of the last one
and skips the ground state. It starts from the ground state again if the cell has changed,
if an atom has moved by more than 0.25 Å, or if the calculation does not converge from the
last orbitals.

`last["excitation"]` is a list with one dictionary for each orbital:

| Key | Type | Unit | Meaning |
|---|---|---|---|
| `spin`, `orbital`, `change` | str, int32, float64 | | as in `excitation` |
| `occupation` | float64 | | its occupation, from 0 to 1 |
| `band` | int32 | | the index of its band at the end, from 0 |
| `energy` | float64 | eV | the energy of that band |
| `overlap` | float64 | | the weight of the band in the followed orbitals, at most 1 |

For a single followed orbital, only one band can have an overlap above one half. If the
overlap falls below this value, MDAPY warns you. The hole or the electron has then mixed
with other bands, for example with the valence band into which its level has fallen, and
the state is no longer the one you named. A larger cell can help, and so can HSE06, which
has a wider gap around the levels.

**More steps with HSE06.** If hole and electron share the same few atoms and their levels
are close, the exact exchange from the last bands can overshoot, and the calculation then
alternates between two states. MDAPY therefore applies only a part of each new exchange,
which it estimates from the last two changes ([Irons and Tuck
1969](../reference/references.md#irons1969)). At the end, the exchange is that of the
final bands, as in every other calculation.

Such a calculation takes more steps. For the negative nitrogen-vacancy center in 63 atoms
of diamond, it took 30 to 277 steps with a whole electron in one of the two e orbitals,
the most at the symmetric positions of the ground state, and 16 with half an electron in
each. HSE06 may therefore use three times `max_iterations` steps, 300 by default. If the
changes of the density are still falling at the end, raise `max_iterations`.

If they are not falling, the calculation ends with `CalculationFailed` whatever
`max_iterations` is. We know of one case, the lowest excitation of formaldehyde, whose
hole and electron are 0.26 eV apart. It converges near the positions of the ground state,
but not with a C–O bond that is 0.03 Å longer.

`last` also contains `ground_energy` and `excitation_energy` (eV) whenever the ground
state at the same positions was computed in the same call.

## What the energy is

The energy is that of the density which the bands form with the chosen occupations f. At the
eigenvectors of the Hamiltonian of this density, the energy is stationary, though not a
minimum. The forces and the virial are therefore derivatives of the energy, as in the ground
state, and dE/df of an orbital is its eigenvalue
([Janak 1978](../reference/references.md#janak1978)).

Keep three limits in mind:

- **One determinant.** The method describes states that are a single determinant, such as
  the triplet excited state <sup>3</sup>E of the nitrogen-vacancy center with
  S<sub>z</sub> = 1. It cannot describe the singlets of this center, because each is a
  mixture of several determinants. If you flip the spin of the electron, the energy is in
  general that of a mixture of a singlet and a triplet.
- **The functional.** Its errors remain. PBE places the zero-phonon line of the center below
  the measured one, and HSE06 close to it
  ([Gali et al. 2009](../reference/references.md#gali2009)).
- **The cell.** In a small cell, the defect and its images are only a few bonds apart. Its
  levels broaden into bands, of which Γ is only one point. Check the energies with a
  larger cell.

MDAPY chooses the number of bands from the highest orbital you name, with a margin. Set
`bands` if you need more.

## What it works with { #what-it-takes-and-what-it-refuses }

`excitation` works with norm-conserving, ultrasoft and PAW pseudopotentials, with LDA,
PBE, r2SCAN and HSE06, and with DFT+U, `charge`, mixed precision and several GPUs. The
symmetry of the crystal is not used, because the excited state may have less symmetry.

The following raise `InvalidParameter` with the reason:

- a `smearing` other than `"fixed"`, an `electron_temperature`, or no `total_magnetization`;
- noncollinear spins, spin-orbit coupling, spin spirals and constrained moments, which do
  not work with `total_magnetization`;
- more than one k-point. A mesh describes a crystal of many cells, and an electron would be
  excited in each of them;
- `symmetry=True`;
- `rescue`, because a calculation that is started again may follow other orbitals;
- `basis_correction=True`, because the calculations at other cutoffs would not follow the
  orbitals. You can set the derivative from the ground state as a number instead;
- changes that do not add up to zero, or that leave an orbital with an occupation below 0 or
  above 1. To remove an electron from the cell, use [`charge`](charged-cells.md).

You can compute the [electronic structure](electronic-structure.md) of an excited state,
but some of its methods raise `InvalidParameter`: `cohp`, `mesh_error`, `dielectric`,
`dielectric_function`, `phonons` and `electron_phonon`. The [Hessian
labels](hessian-labels.md) and [electronic stopping](electronic-stopping.md) do not
support excited states either.
