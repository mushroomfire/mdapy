---
hide:
  - toc
---

# Structures

Almost everything in MDAPY starts from a `System`, one configuration of atoms. It is a
table with one row per atom, together with a [simulation box](box.md) and a few global
values such as the energy. You read a system from a file, build it with MDAPY or take it
from another program, and then pass it on to a calculator, a simulation or an analysis.

**Start here:** read [Systems](system.md) and [Reading and writing files](io.md). Lessons
[1](../getting-started/learn/table.md) and [4](../getting-started/learn/your-files.md)
teach the same step by step.

<div class="grid cards overview" markdown>

-   [![Atoms selected from a crystal: every fourth atom, a cylinder, a sphere and a slab](images/selecting.png)](#the-system)

    **[The system](#the-system)**

    Keep atoms, box and bonds in one object, select some of the atoms and change them.

-   [![Half of a copper cluster at 300, 900 and 1500 K, colored by structure](../examples/images/cluster-melting-atoms.png)](#files-and-trajectories)

    **[Files and trajectories](#files-and-trajectories)**

    Read LAMMPS, VASP, XYZ, CIF and PDB files, write most of these formats, and go through
    a long trajectory frame by frame.

-   [![Three polycrystals: the grains, their boundaries alone, and columnar grains from above](build/images/polycrystals.png)](#building)

    **[Building](#building)**

    Build crystals, alloys, defects, dislocations, polycrystals and grain boundaries.

-   [![A gold cluster above a copper slab, two systems combined in one box](build/images/combine.png)](#transforming)

    **[Transforming](#transforming)**

    Repeat, rotate, strain, cut and join systems, or create bonds between their atoms.

-   [![An atom in red and its twelve nearest neighbors in orange, in a triclinic box](images/neighbor.png)](#neighbors-and-threads)

    **[Neighbors and threads](#neighbors-and-threads)**

    Find the neighbors of each atom, and choose how many threads MDAPY uses.

-   [![A slice through a void in copper, run in LAMMPS and drawn by MDAPY](../examples/images/mpi.png)](#with-other-programs)

    **[With other programs](#with-other-programs)**

    Exchange systems with ASE, OVITO, pymatgen and freud, and work with the files of
    LAMMPS, VASP and GPUMD.

</div>

## The system

<div class="features" markdown>

- **[Systems](system.md)** Store positions, elements and any other column, one row per
  atom, with a box and global values. `System`
- **[Simulation box](box.md)** Describe the box by three vectors of any shape, each
  direction periodic or not. `Box`
- **[Selecting and ordering atoms](selecting.md)** Choose atoms by any condition on the
  columns, or sort them. `filter`, `where`, `sort`
- **[Changing a system](changing.md)** Add, change or remove columns and global values,
  and get a new system. `with_columns`, `with_info`
- **[Topology](topology.md)** Describe the bonds, angles, dihedrals and impropers of
  molecules. `Topology`

</div>

## Files and trajectories

<div class="features" markdown>

- **[Reading and writing files](io.md)** MDAPY recognizes the format from the file name,
  and compressed files work too. `read`, `write`
- **[Trajectories](trajectory.md)** Each frame is read only when you use it, so a long
  file does not have to fit in memory. `read_trajectory`

</div>

## Building

<div class="features" markdown>

- **[Crystals](build/crystals.md)** Build elements and ordered compounds, with the crystal
  turned along any directions. `build_crystal`
- **[Random alloys](build/alloys.md)** Place the elements at random, in exact numbers.
  `random_alloy`
- **[Special quasirandom structures](build/sqs.md)** Find a small cell whose near pairs
  are distributed as in a random alloy. `sqs_alloy`
- **[Ordered structures and magnetic orders](build/enumerate.md)** List every different way
  to put elements, or moments up and down, on a lattice. `ordered_structures`,
  `magnetic_orders`
- **[Point defects, stacking faults and surfaces](build/defects.md)** Add vacancies,
  interstitials and substitutional atoms, slip half of a crystal, or add vacuum.
  `add_vacancies`, `slip`, `add_vacuum`
- **[Surfaces and slip systems](build/slip-systems.md)** Look up how to orient a crystal
  for the common surfaces and slip systems.
- **[Dislocations](build/dislocations.md)** Insert one dislocation in a crystal or a
  cylinder, or build a periodic quadrupole. `insert_dislocation`, `dislocation_quadrupole`
- **[Dislocation loops, voids and precipitates](build/loops-and-precipitates.md)** Build the
  defects of irradiated and aged metals. `insert_dislocation_loop`, `insert_particle`
- **[Polycrystals and twins](build/polycrystals.md)** Fill a periodic box with grains, or
  build twin lamellae. `build_polycrystal`, `twin_lamellae`
- **[Grain boundaries](build/grain-boundaries.md)** List the coincidence boundaries of
  cubic and hexagonal crystals and build them. `coincidence_boundaries`, `build_bicrystal`
- **[Graphene on grain boundaries](build/graphene.md)** Put sheets of graphene along the
  boundaries of a polycrystal. `add_graphene`
- **[Nanoparticles and nanowires](build/nanoparticles.md)** Cut particles of the Wulff shape
  and wires out of a crystal, or build icosahedra. `WulffShape`, `build_nanowire`,
  `build_icosahedron`
- **[Nanotubes](build/nanotubes.md)** Roll graphene or boron nitride into single-walled
  tubes by their chiral indices. `build_nanotube`
- **[Interfaces and twisted layers](build/matched-interfaces.md)** Find a cell that fits two
  different crystals, or two layers turned on each other, and build them in it.
  `match_lattices`, `commensurate_twists`, `build_interface`
- **[Packing molecules](build/molecules.md)** Fill a box or a part of it with water or other
  molecules, also around a surface or a solute. `pack_molecules`
- **[Nanoporous structures](build/porous.md)** Cut pores out of a solid, as in a dealloyed
  metal. `build_porous`

</div>

## Transforming

<div class="features" markdown>

- **[Periodic copies and images](build/transform.md)** Repeat the box, wrap atoms into it,
  or follow atoms that cross its faces. `replicate`, `wrap`, `unwrap`
- **[Orthogonal cells](build/orthogonal-cell.md)** Describe the same crystal by a box with
  right angles. `orthogonal_cell`
- **[Affine transformation](build/affine.md)** Move, rotate, shear or scale a system.
  `affine`
- **[Bending and twisting](build/bending.md)** Wrap a sheet onto a cylinder, or twist a
  tube or wire. `bend`, `twist`
- **[Slices](build/slice.md)** Keep the atoms on one side of a plane, or those in a slab
  around it. `slice`
- **[Combining systems](build/combine.md)** Add the atoms of one system to another.
  `combine`
- **[Creating bonds](build/bonds.md)** Bond atoms that are close to each other, by a
  cutoff or by covalent radii. `create_bonds`
- **[Expanding a selection](expand-selection.md)** Add the neighbors of the selected
  atoms, or the atoms bonded to them. `expand_selection`
- **[Overlapping atoms](overlapping.md)** Find the atoms that are too close where two
  structures meet, so that you can delete them. `find_overlapping`

</div>

## Neighbors and threads

<div class="features" markdown>

- **[Neighbor lists](neighbor.md)** Find the neighbors within a cutoff, the k nearest
  ones, or those that share a face of the Voronoi cells. `NeighborList`
- **[Parallelism](parallelism.md)** Set the number of threads, follow the progress of a
  computation, or stop it. `set_num_threads`

</div>

## With other programs

<div class="features" markdown>

- **[ASE](interop/ase.md)** `to_ase`, `from_ase`
- **[OVITO](interop/ovito.md)** `to_ovito`, `from_ovito`
- **[pymatgen](interop/pymatgen.md)** `to_pymatgen`, `from_pymatgen`
- **[freud](interop/freud.md)** Exchange the box and the positions. `to_freud`,
  `from_freud`
- **[MDAPY and LAMMPS](interop/lammps.md)** Read and write data and dump files, and run
  LAMMPS from Python.
- **[MDAPY and VASP](interop/vasp.md)** Read and write POSCAR files, read OUTCAR files,
  and run VASP as a calculator.
- **[MDAPY and GPUMD](interop/gpumd.md)** Share extended XYZ files, NEP models and
  training sets.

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
    S -- write --> W["<b>files</b><br/>LAMMPS · POSCAR · XYZ · MDAPY"]
```

A system never changes: every operation returns a new one. Its table is a
[polars](https://pola.rs) DataFrame and its columns are NumPy arrays, so any NumPy or
polars code works on it.

## What you can do with a system { #what-comes-out }

Give the system to a [calculator](../simulation/potentials/calculators.md) or the
[DFT](../dft/index.md) to get its energy and forces, or start a
[minimization](../simulation/minimize.md) or [molecular dynamics](../simulation/index.md)
from it. You can also [analyze](../analysis/index.md) it, draw
[pictures](../analysis/visualization/rendering.md) of it, or write it to a file that other
programs read.
