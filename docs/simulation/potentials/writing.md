# Writing a calculator

A calculator of your own works with everything in MDAPY that takes one: it subclasses
`mdapy.calculators.Calculator`, sets `cutoff`, `elements` and `implemented`, and defines
`compute`, which must accept `neighbors=`. The members and the units of its results are
those of [the calculator interface](calculators.md#the-calculator-interface).

A pair potential of soft spheres, which passes every check of `check_calculator` below:

```python
import numpy as np

from mdapy import NeighborList
from mdapy.build import build_crystal
from mdapy.calculators import Calculator, CalculatorResult
from mdapy.calculators.testing import check_calculator


class SoftSpheres(Calculator):
    """Each pair closer than the cutoff r_c adds epsilon (1 - r/r_c)²."""

    implemented = frozenset({"energy", "forces", "virial"})
    elements = None  # any element

    def __init__(self, epsilon=0.1, cutoff=3.0):
        self.epsilon, self.cutoff = epsilon, cutoff  # eV, Å

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        wanted = self._check_properties(properties)
        if neighbors is None:
            neighbors = NeighborList.build(system, self.cutoff)
        close = neighbors.distances < self.cutoff  # a given list may reach farther
        i = neighbors.i[close]
        r, d = neighbors.vectors[close], neighbors.distances[close]
        x = 1.0 - d / self.cutoff
        g = 2.0 * self.epsilon * x / (self.cutoff * d)
        forces = np.zeros((len(system), 3))
        np.add.at(forces, i, -g[:, None] * r)  # each pair is listed from both atoms
        return CalculatorResult(
            energy=0.5 * self.epsilon * float(np.sum(x * x)),
            forces=forces,
            virial=0.5 * np.einsum("p,pa,pb->ab", g, r, r)
            if "virial" in wanted
            else None,
            volume=system.box.volume,
        )


crystal = build_crystal("fcc", 4.0, elements="Ar", repeat=(3, 3, 3))
rng = np.random.default_rng(1)
system = crystal.with_columns(
    positions=crystal["positions"] + rng.normal(0, 0.05, (len(crystal), 3))
)
check_calculator(
    SoftSpheres(), system
)  # raises AssertionError at the first failed check
SoftSpheres().compute(system, ("energy", "forces", "virial")).stress  # GPa
```

The neighbor list is a full list: each pair appears once from each of its atoms, so the
energy and the virial take half of its sum. A calculator that runs in
[molecular dynamics](../running.md) needs `forces`, and the `virial` under a barostat.

## Checking a calculator

`mdapy.calculators.testing.check_calculator(calculator, system)` checks an
implementation on a small system and raises `AssertionError` naming the first
failed check and its largest deviation. It checks that atomic energies and
atomic virials sum to the energy and the virial; that forces and the virial
agree with finite differences of the energy; that translation, rotation and
reordering of the atoms change nothing beyond rotating and reordering
vectors; that a cell doubled along **a** has twice the energy; and that a
neighbor list given with a larger cutoff changes nothing.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `calculator` | `Calculator` | | | the calculator to check |
| `system` | `System` | | | a few dozen atoms the calculator handles |
| `displacement` | float64 | 1e-4 | Å | step of the finite differences, also used as strain |
| `rtol`, `atol` | float64 | 1e-6 | | relative and absolute tolerances of the forces and the virial against finite differences; the other comparisons have fixed ones |
| `num_atoms` | int32 | 3 | | number of atoms whose forces are checked by finite differences |
| `seed` | int32 | 0 | | seed of the random rotation, translation and choice of atoms |
