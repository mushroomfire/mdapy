# Structures

This part is about the object every other part takes: a `System`, one configuration of
atoms. It is a table with one row per atom (positions, elements and any other column), a
[simulation box](box.md) and a few global values such as the energy. Systems come from
files, from the builders of MDAPY or from other programs; they are cut, combined and
transformed; and they go on to the calculators, the simulations and the analyses of the
other parts.

**Start here:** [Systems](system.md) and [Reading and writing files](io.md); lessons
[1](../getting-started/learn/table.md) and [4](../getting-started/learn/your-files.md)
teach both step by step.

## Where systems come from and where they go

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart LR
    F["<b>files</b><br/>LAMMPS · VASP · XYZ · CIF · PDB"] -- read --> S
    B["<b>builders</b><br/>crystals · alloys · defects<br/>dislocations · polycrystals"] --> S
    O["<b>other programs</b><br/>ASE · OVITO · pymatgen · freud"] -- from_… --> S
    S["<b>System</b><br/>a table of atoms, a box, info"]
    S -- "filter · slice · replicate<br/>affine · combine" --> S
    S --> C["calculators<br/>and simulations"]
    S --> A["analyses<br/>and pictures"]
    S -- write --> F
```

A system never changes: every operation returns a new one. Its table is a
[polars](https://pola.rs) DataFrame and its columns are NumPy arrays, so any NumPy or
polars code works on it.

## What it can do

| To | Use | Page |
|---|---|---|
| **The system** | | |
| make a system from positions, elements and a box | `System`, `Box` | [Systems](system.md), [Simulation box](box.md) |
| select atoms by a condition, sort and reorder them | `filter`, `sort`, masks | [Selecting and ordering atoms](selecting.md) |
| add, change or remove columns and atoms | `with_columns`, `with_info` | [Changing a system](changing.md) |
| keep the bonds, angles and dihedrals of molecules | `Topology` | [Topology](topology.md) |
| **Files and trajectories** | | |
| read and write LAMMPS data and dump, POSCAR, OUTCAR, extended XYZ, CIF, PDB | `read`, `write` | [Reading and writing files](io.md) |
| go through the frames of a long trajectory without holding them all | `read_trajectory` | [Trajectories](trajectory.md) |
| **Building** | | |
| crystals of any lattice, orientation and size | `build_crystal` | [Crystals](build/crystals.md) |
| random alloys and special quasirandom structures | `random_alloy`, `sqs_alloy` | [Random alloys](build/alloys.md), [SQS](build/sqs.md) |
| vacancies, interstitials, substitutions, stacking faults, surfaces | `add_vacancies`, `slip`, `add_vacuum` | [Point defects](build/defects.md), [Slip systems](build/slip-systems.md) |
| dislocations: edge, screw, dipoles and quadrupoles | `edge_dislocation`, `insert_dislocation` | [Dislocations](build/dislocations.md) |
| polycrystals, gradient grains and twin lamellae | `build_polycrystal`, `twin_lamellae` | [Polycrystals and twins](build/polycrystals.md) |
| bicrystals with a coincidence boundary, and the list of these boundaries | `build_bicrystal`, `coincidence_boundaries` | [Grain boundaries](build/grain-boundaries.md) |
| graphene on the grain boundaries of a polycrystal | `add_graphene` | [Graphene on grain boundaries](build/graphene.md) |
| **Transforming** | | |
| periodic copies, wrapping and unwrapping | `replicate`, `wrap`, `unwrap` | [Periodic copies and images](build/transform.md) |
| an orthogonal cell of a triclinic crystal | `orthogonal_cell` | [Orthogonal cells](build/orthogonal-cell.md) |
| strain, rotate or shear a system | `affine` | [Affine transformation](build/affine.md) |
| cut a slab, a sphere or a region | `slice` | [Slices](build/slice.md) |
| join systems side by side or into one box | `combine` | [Combining systems](build/combine.md) |
| bonds between near atoms, by a cutoff or covalent radii | `create_bonds` | [Creating bonds](build/bonds.md) |
| grow a selection by the neighbors of its atoms | `expand_selection` | [Expanding a selection](expand-selection.md) |
| find atoms that clash where structures meet, to delete them | `find_overlapping` | [Overlapping atoms](overlapping.md) |
| **Neighbors and threads** | | |
| the neighbors of each atom within a cutoff, or the nearest k | `NeighborList` | [Neighbor lists](neighbor.md) |
| how many threads MDAPY takes | `set_num_threads` | [Parallelism](parallelism.md) |
| **With other programs** | | |
| exchange systems with ASE, OVITO, pymatgen and freud | `to_ase`, `from_ovito`, … | [ASE](interop/ase.md), [OVITO](interop/ovito.md), [pymatgen](interop/pymatgen.md), [freud](interop/freud.md) |
| what goes between MDAPY and LAMMPS, VASP or GPUMD | | [LAMMPS](interop/lammps.md), [VASP](interop/vasp.md), [GPUMD](interop/gpumd.md) |

## What comes out

A system goes to a [calculator](../simulation/potentials/calculators.md) for its energy
and forces, to [minimization](../simulation/minimize.md) and
[molecular dynamics](../simulation/index.md), to the [DFT](../dft/index.md), to the
[analyses](../analysis/index.md) and [pictures](../analysis/visualization/rendering.md),
and back to files that other programs read.
