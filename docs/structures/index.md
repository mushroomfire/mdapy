---
hide:
  - toc
---

# Structures

This part is about the object every other part takes: a `System`, one configuration of
atoms. It is a table with one row per atom, a [simulation box](box.md) and a few global
values such as the energy. Systems come from files, from the builders of MDAPY or from
other programs, and go on to the calculators, the simulations and the analyses.

**Start here:** [Systems](system.md) and [Reading and writing files](io.md); lessons
[1](../getting-started/learn/table.md) and [4](../getting-started/learn/your-files.md)
teach both step by step.

<div class="grid cards overview" markdown>

-   [![Atoms selected from a crystal: every fourth atom, a cylinder, a sphere and a slab](images/selecting.png)](#the-system)

    **[The system](#the-system)**

    Atoms, box and bonds in one object; atoms selected and changed.

-   [![Half of a copper cluster at 300, 900 and 1500 K, colored by structure](../examples/images/cluster-melting-atoms.png)](#files-and-trajectories)

    **[Files and trajectories](#files-and-trajectories)**

    LAMMPS, VASP, XYZ, CIF and PDB files, and long trajectories frame by frame.

-   [![Three polycrystals: the grains, their boundaries alone, and columnar grains from above](build/images/polycrystals.png)](#building)

    **[Building](#building)**

    Crystals, alloys, defects, dislocations, polycrystals and grain boundaries.

-   [![A gold cluster above a copper slab, two systems combined in one box](build/images/combine.png)](#transforming)

    **[Transforming](#transforming)**

    Repeat, rotate, strain, cut and join systems; make bonds.

-   [![An atom in red and its twelve nearest neighbors in orange, in a triclinic box](images/neighbor.png)](#neighbors-and-threads)

    **[Neighbors and threads](#neighbors-and-threads)**

    The neighbors of each atom, and the threads of MDAPY.

-   [![A slice through a void in copper, run in LAMMPS and drawn by MDAPY](../examples/images/mpi.png)](#with-other-programs)

    **[With other programs](#with-other-programs)**

    Systems to and from ASE, OVITO, pymatgen and freud; files of LAMMPS, VASP, GPUMD.

</div>

## The system

<div class="features" markdown>

- **[Systems](system.md)** Positions, elements and any other column, one row per atom,
  with a box and global values. `System`
- **[Simulation box](box.md)** Three vectors of any shape, periodic or not along each.
  `Box`
- **[Selecting and ordering atoms](selecting.md)** By any condition on the columns.
  `filter`, `where`, `sort`
- **[Changing a system](changing.md)** Columns and values added, changed or removed, in a
  new system. `with_columns`, `with_info`
- **[Topology](topology.md)** The bonds, angles, dihedrals and impropers of molecules.
  `Topology`

</div>

## Files and trajectories

<div class="features" markdown>

- **[Reading and writing files](io.md)** The format found from the name, compressed files
  too. `read`, `write`
- **[Trajectories](trajectory.md)** Frames read when they are used, so that a long file
  need not fit in memory. `read_trajectory`

</div>

## Building

<div class="features" markdown>

- **[Crystals](build/crystals.md)** Of one element or ordered compounds, along any
  directions. `build_crystal`
- **[Random alloys](build/alloys.md)** Elements placed at random, in exact numbers.
  `random_alloy`
- **[Special quasirandom structures](build/sqs.md)** Small cells whose near pairs are
  those of a random alloy. `sqs_alloy`
- **[Point defects, stacking faults and surfaces](build/defects.md)** Vacancies,
  interstitials, substitutions, slip and vacuum. `add_vacancies`, `slip`, `add_vacuum`
- **[Surfaces and slip systems](build/slip-systems.md)** The orientations of the common
  ones, in tables.
- **[Dislocations](build/dislocations.md)** One in a crystal, in a cylinder, or a periodic
  quadrupole. `insert_dislocation`, `dislocation_quadrupole`
- **[Polycrystals and twins](build/polycrystals.md)** Grains that fill a periodic box, and
  twin lamellae. `build_polycrystal`, `twin_lamellae`
- **[Grain boundaries](build/grain-boundaries.md)** Coincidence boundaries of cubic and
  hexagonal crystals, listed and built. `coincidence_boundaries`, `build_bicrystal`
- **[Graphene on grain boundaries](build/graphene.md)** Sheets of graphene along the
  boundaries of a polycrystal. `add_graphene`

</div>

## Transforming

<div class="features" markdown>

- **[Periodic copies and images](build/transform.md)** Repeat the box, wrap atoms into it,
  or follow them out of it. `replicate`, `wrap`, `unwrap`
- **[Orthogonal cells](build/orthogonal-cell.md)** A box of right angles for the same
  crystal. `orthogonal_cell`
- **[Affine transformation](build/affine.md)** Move, rotate, shear or scale. `affine`
- **[Slices](build/slice.md)** Keep one side of a plane, or a slab about it. `slice`
- **[Combining systems](build/combine.md)** Add the atoms of one system to another.
  `combine`
- **[Creating bonds](build/bonds.md)** Between near atoms, by a cutoff or by covalent
  radii. `create_bonds`
- **[Expanding a selection](expand-selection.md)** By the neighbors or the bonded atoms of
  those selected. `expand_selection`
- **[Overlapping atoms](overlapping.md)** Atoms that clash where structures meet, to
  delete them. `find_overlapping`

</div>

## Neighbors and threads

<div class="features" markdown>

- **[Neighbor lists](neighbor.md)** Within a cutoff, the nearest k, or the neighbors by
  Voronoi cells. `NeighborList`
- **[Parallelism](parallelism.md)** The number of threads, progress reports, and stopping a
  computation. `set_num_threads`

</div>

## With other programs

<div class="features" markdown>

- **[ASE](interop/ase.md)** `to_ase`, `from_ase`
- **[OVITO](interop/ovito.md)** `to_ovito`, `from_ovito`
- **[pymatgen](interop/pymatgen.md)** `to_pymatgen`, `from_pymatgen`
- **[freud](interop/freud.md)** Box and points. `to_freud`, `from_freud`
- **[MDAPY and LAMMPS](interop/lammps.md)** Data and dump files, and LAMMPS run from
  Python.
- **[MDAPY and VASP](interop/vasp.md)** POSCAR and OUTCAR files, and VASP run as a
  calculator.
- **[MDAPY and GPUMD](interop/gpumd.md)** Extended XYZ files, NEP models and training
  sets.

</div>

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

## What comes out

A system goes to a [calculator](../simulation/potentials/calculators.md) for its energy
and forces, to [minimization](../simulation/minimize.md) and
[molecular dynamics](../simulation/index.md), to the [DFT](../dft/index.md), to the
[analyses](../analysis/index.md) and [pictures](../analysis/visualization/rendering.md),
and back to files that other programs read.
