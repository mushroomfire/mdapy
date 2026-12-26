# Writing a calculator

If you have a model that MDAPY does not know, write a small class around it. Everything in
MDAPY that accepts a calculator then works with your model, for example minimization,
molecular dynamics and the properties. For a model written in PyTorch, use
[`Torch`](torch.md) instead, and for one with an ASE calculator, use
[`from_ase_calculator`](ase-calculators.md).

Your class inherits from `mdapy.calculators.Calculator`. It needs:

- the attributes `cutoff`, `elements` and `implemented`;
- the method `compute`, which must accept `neighbors=`. If it returns a virial, it must also
  return the `volume` of the box, from which MDAPY computes the stress.

[The calculator interface](calculators.md#the-calculator-interface) explains these members
and the units of the results.

The example is a pair potential of soft spheres. Its last lines check it with
`check_calculator`, which is described [below](#checking-a-calculator):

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

The neighbor list is a full list: each pair appears twice, once from each of its atoms. The
energy and the virial are therefore half of the sums over the list.

[Molecular dynamics](../running.md) needs the `forces`, and with a barostat also the
`virial`.

## Checking a calculator

It is easy to make a mistake in the forces or in the sign of the virial.
`mdapy.calculators.testing.check_calculator(calculator, system)` finds such mistakes on a
small system. It raises `AssertionError` at the first check that fails, with the name of the
check and the largest deviation. It checks that:

- every property in `implemented` is returned and has the right shape;
- `volume` is the volume of the box, if there is a virial;
- the energies and virials of the atoms add up to the total energy and virial;
- the forces and the virial agree with finite differences of the energy;
- the results stay the same when the atoms are translated, rotated or reordered, apart from
  the rotation and the new order of the vectors;
- a cell doubled along **a** has twice the energy, if the box is periodic along **a**;
- the energy does not change when `compute` receives a neighbor list with a larger cutoff.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `calculator` | `Calculator` | | | the calculator to check |
| `system` | `System` | | | a few dozen atoms that the calculator can compute |
| `displacement` | float64 | 1e-4 | Å | the step of the finite differences. The same number is the strain for the virial |
| `rtol`, `atol` | float64 | 1e-6 | | the relative and absolute tolerances of the comparisons with finite differences. The other checks have fixed tolerances of 1e-8 or smaller |
| `num_atoms` | int32 | 3 | | the number of atoms whose forces are compared with finite differences |
| `seed` | int32 | 0 | | the seed of the random rotation, translation, order and choice of atoms |
