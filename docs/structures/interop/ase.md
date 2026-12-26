# ASE

`to_ase` turns a `System` into an `ase.Atoms`, and `from_ase` turns an `ase.Atoms` into a
`System`. Both are in `mdapy.interop`. Velocities, charges, constraints and the results of
a calculation are converted along with the atoms.

```python
from ase.build import bulk
from ase.constraints import FixAtoms
from mdapy.interop import from_ase, to_ase

atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat(2)
atoms.set_constraint(FixAtoms(indices=[0, 1]))
system = from_ase(atoms)  # 32 atoms in a 7.23 Å box
system.table["movable"]  # False for the first two atoms
back = to_ase(system)
back.constraints  # [FixAtoms(indices=[0, 1])]
```

Both functions need ASE, which `pip install "mdapy[ase]"` installs. Calculators can also
be used across the two packages, as [ASE
calculators](../../simulation/potentials/ase-calculators.md) describes.

## Parameters

| Function | Argument | Returns |
|---|---|---|
| `to_ase(system)` | a `System` | a new `ase.Atoms` |
| `from_ase(atoms)` | an `ase.Atoms` | a new `System` |

The result is a new object, and changing it does not change the original.

## Results

| System | ase.Atoms |
|---|---|
| `positions` | positions |
| `box.matrix`, `box.pbc` | cell, pbc |
| `box.origin` | cell displacement (`celldisp`) |
| `element` | chemical symbols; `X` without an element column |
| `mass` | masses; `from_ase` takes them only if they are set on the atoms |
| `velocities` (Å/ps) | momenta, with time in the unit of ASE, Å·(amu/eV)<sup>1/2</sup> |
| `charge` | initial charges |
| `magmoms` (μB) | an array of the same name, and the initial magnetic moments: one number for each atom if all moments are along z, vectors otherwise |
| `movable` | `FixAtoms` for atoms that cannot move at all, `FixCartesian` for atoms that are fixed along some axes |
| other numeric columns | arrays of the same name |
| `info` | `info` |
| `info["energy"]`, `forces`, `info["stress"]` (GPa) or `info["virial"]` (eV) | a single-point calculator with the energy, forces and stress (eV/Å³) |

**Stress.** ASE gives the stress in eV/Å³, in the order xx, yy, zz, yz, xz, xy. MDAPY
keeps it as a (3, 3) array in GPa. Both are positive under tension. If a system has both
`stress` and `virial`, `to_ase` uses `stress`. `from_ase` always returns `stress`, never
`virial`.

**Results of a calculator.** `from_ase` takes the energy, forces and stress of a calculator
only if they belong to the atoms as they are now, as ASE itself judges. It leaves them out if
the atoms have moved since, or if a calculator that several `Atoms` share has computed others
last. Compute them again before converting, for example with `atoms.get_forces()`. If the
calculator gives forces and a `free_energy`, this becomes the `energy`, because the forces are
its derivatives.

**Magnetic moments.** `from_ase` gives the column `magmoms`, (N, 3) in Bohr magnetons, which
the [magnetic models](../../simulation/potentials/mirap.md) of MDAPY read. It takes the moments
of the calculator, or else the array `magmoms` of the atoms, or else their initial moments. A
moment that is a single number is along z.

**Atoms without a cell.** `from_ase` puts atoms without a cell in a box that encloses them
and is not periodic. If only some cell vectors are zero, for example the one across a
slab, the box gets a vector there that spans the atoms with 1 Å to spare on each side.

Columns of strings, such as `type_label`, and the topology are not converted.

## Errors

`from_ase` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) when

- the atoms have constraints other than `FixAtoms` and `FixCartesian`;
- the atoms are periodic along a cell vector of zero length;
- one cell vector is zero and the other two are parallel.

## See also

- The [ase.Atoms](https://wiki.fysik.dtu.dk/ase/ase/atoms.html) object.
