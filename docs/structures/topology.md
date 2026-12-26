# Topology

A `Topology` contains the bonds, angles, dihedrals and impropers of a molecular system.
You get one when you read a file that stores bonds, such as a LAMMPS data file, or you
give one when you make a system. A system without bonds needs none.

```python
import polars as pl
import mdapy as mp

water = mp.System(
    positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    box=mp.Box(10.0),
    elements=["O", "H", "H"],
    topology=mp.Topology(bonds=[[0, 1], [0, 2]], angles=[[1, 0, 2]]),
)
water.topology.bonds  # a polars DataFrame of two bonds
len(water.topology)  # 3 terms in all
```

## Terms

A topology has four tables, `bonds`, `angles`, `dihedrals` and `impropers`, with 2, 3, 4
and 4 atoms per term. You can give each one as an (M, k) array of atom indices; all terms
then have type 1. To set the types, give a polars DataFrame with these columns:

| Column | Type | Meaning |
|---|---|---|
| `atoms` | (k,) int64 | The atoms of the term, as rows of the system's table, from 0. |
| `type` | int32 | The type of the term, from 1. Without this column, every type is 1. |
| `type_label` | str, optional | The name of the type, for example `"O-H"`. |

You can add further columns, and MDAPY keeps them. The order of the atoms follows LAMMPS:
the second atom of an angle is the central one, the atoms of a dihedral follow the chain,
and the order in an improper depends on the improper style of LAMMPS.

```python
labelled = mp.Topology(
    bonds=pl.DataFrame(
        {"atoms": [[0, 1], [0, 2]], "type": [1, 1], "type_label": ["O-H", "O-H"]}
    ),
    angles=[[1, 0, 2]],
)
labelled.bonds["type_label"].to_list()  # ['O-H', 'O-H']
```

| Name | Meaning |
|---|---|
| `bonds`, `angles`, `dihedrals`, `impropers` | one of the tables, as a copy that shares its columns |
| `tables()` | a dictionary of the four tables |
| `len(topology)` | the total number of terms of all kinds |
| `max_atom_index()` | the largest atom index in any term, or -1 if there are no terms |
| `remap(mapping)` | a topology with the atoms renumbered. `mapping[old]` is the new index of an atom, or -1 if the atom is removed; its terms are then dropped |

## Topology follows the atoms

A topology refers to atoms by their row in the table, so it has to change when the rows
change. [`filter`, `gather` and `sort`](selecting.md) do this for you. They renumber the
terms whose atoms are all kept and drop the others:

```python
oxygen = water.filter(element="O")
len(oxygen.topology)  # 0: both bonds and the angle lost a hydrogen
reordered = water.gather([2, 1, 0])
reordered.topology.bonds["atoms"].to_list()  # [[2, 1], [2, 0]]
```

Like a system, a topology never changes. `remap` returns a new
topology, and the methods of a system return a new system.

## Errors

`Topology` raises
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) when

- a table has the wrong shape or type, or missing values;
- an atom index is negative, or a term contains the same atom twice;
- a type is below 1.

A system raises it when the topology refers to an atom that the system does not have.
