# The LAMMPS calculator

`LAMMPS` makes any interaction of LAMMPS a calculator of MDAPY. Use it for a potential that
MDAPY does not have itself. You describe the interaction with the commands of LAMMPS, and
name the element of each atom type:

<!-- skip-test -->
```python
from mdapy.calculators import LAMMPS

calculator = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * CuNi.eam.alloy Cu Ni",
    elements=["Cu", "Ni"],
)
calculator.compute(system, ("energy", "forces", "virial"))
calculator.close()
```

The calculator needs the Python module of LAMMPS. The [LAMMPS
documentation](https://docs.lammps.org/Python_install.html) explains how to install it.

[Molecular dynamics](../running.md) with this calculator runs in LAMMPS as a whole. [In
LAMMPS](../in-lammps.md) describes this, and how MDAPY can move the atoms instead.

!!! warning "Metal units only"
    LAMMPS runs in metal units, the same as those of MDAPY: Å, eV, ps and amu. The commands
    in `pair` must define the interaction in metal units. Potentials written for other
    units, such as real or si, give wrong results.

## Parameters

`LAMMPS(pair, elements, *, commands="", cmdargs=(), cutoff=None, comm=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `pair` | str | | | the LAMMPS commands that define the interaction in metal units, such as `pair_style` and `pair_coeff` |
| `elements` | sequence of str | | | the element of each LAMMPS atom type, from type 1 |
| `commands` | str | `""` | | LAMMPS commands to run before `pair`, such as `newton on` |
| `cmdargs` | sequence of str | `()` | | command-line arguments of LAMMPS, such as `["-k", "on", "t", "4", "-sf", "kk"]` for Kokkos with four threads |
| `cutoff` | float64 | `None` | Å | the largest cutoff of the interaction. By default LAMMPS reports it. Versions older than 30 Sep 2026 cannot do this, so pass it for them |
| `comm` | mpi4py communicator | `None` | | the processes on which LAMMPS computes, by default all of `MPI.COMM_WORLD`. With `MPI.COMM_SELF` each process has a LAMMPS of its own: see [On many processes](../processes.md#a-simulation-on-each-process) |

| Attribute or method | Meaning |
|---|---|
| `elements` | the element of each atom type |
| `cutoff` | the largest cutoff of the interaction in Å |
| `comm` | the processes on which LAMMPS computes, or `None` |
| `compute(system, properties, *, neighbors=None)` | always computes every property. LAMMPS searches for the neighbors itself, so `neighbors` is not used |
| `close()` | closes LAMMPS. The next computation starts it again |

## How it acts

**One LAMMPS for many computations.** Starting LAMMPS takes time, so the calculator keeps it
running between two computations. This works as long as the atoms, their elements and the
periodic directions stay the same, for example during [`minimize`](../minimize.md). The box
may change. For other atoms, elements or periodic directions the calculator starts a new
LAMMPS. With Kokkos, LAMMPS is shut down when Python exits.

**The box.** You can use any box. The calculator rotates it to the restricted triclinic form
that LAMMPS needs, and rotates the forces and virials back. Along directions that are not
periodic, LAMMPS has fixed boundaries around the atoms.

## Errors

`LAMMPS` raises `InvalidParameter` for:

- commands that LAMMPS rejects; the error contains the message of LAMMPS;
- a name in `elements` that is not a chemical symbol;
- a `cutoff` that is not positive, or no `cutoff` when LAMMPS cannot report it;
- a `comm` with several processes on which LAMMPS cannot run, for example because it was
  built without MPI.

It raises `ImportError` without the Python module of LAMMPS. `compute` raises
`InvalidParameter` for an atom of an element that no atom type has, and `MissingProperty`
when the system has no `element` column.

!!! quote "Please cite"
    [Thompson et al. (2022)](../../reference/references.md#thompson2022), and the paper of
    the potential.
