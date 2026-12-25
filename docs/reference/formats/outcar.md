# VASP OUTCAR

MDAPY reads the OUTCAR files of VASP, but does not write them. Whether the file comes from a
single point, a relaxation or molecular dynamics, each ionic step becomes a frame with its
forces, its energy and its virial. `read` recognizes the format `outcar` by a file name that starts
with `OUTCAR`, or by the extension `.outcar`.

<!-- skip-test -->
```python
from mdapy.io import read, read_trajectory

steps = read_trajectory("OUTCAR")  # one frame per ionic step
last = read("OUTCAR", frame=-1)
last["forces"]  # (N, 3) eV/Å
last.info["energy"]  # eV, the free energy TOTEN
last.info["virial"]  # (3, 3) eV
last.info["converged"]  # whether the electronic loop reached EDIFF
```

## Reading

| In the OUTCAR | In MDAPY |
|---|---|
| `POTCAR:` lines, each written twice, and `ions per type` | `element`; a type of no ions is allowed |
| `direct lattice vectors`, the last before the positions of a step | `box.matrix`; periodic in all directions |
| `POSITION ... TOTAL-FORCE (eV/Angst)` | `positions` (Å) and `forces` (eV/Å) |
| `Total` of `FORCE on cell =-STRESS` (eV), when VASP computed the stress tensor (ISIF ≥ 2) | `info["virial"]`, (3, 3) |
| `free  energy   TOTEN` | `info["energy"]` (eV), the free energy; the forces are its negative gradient |
| `aborting loop because EDIFF is reached` in the step | `info["converged"]` |

MDAPY reads every ionic step, also one whose electronic loop did not converge. You therefore
still get the atoms of a single point that failed. `info["converged"]` tells you which steps
reached EDIFF, and a training set should keep only those (see
[Training sets from VASP](../../mlip/vasp.md)).

A step ends at its line `FREE ENERGIE OF THE ION-ELECTRON SYSTEM`. MDAPY does not count the lines
of the machine-learned force field of VASP 6, which start with `ML`, and leaves out a step that is
cut short at the end of the file. When VASP writes two numbers without a space between them, as in
`-10293.69148-10013.02274`, MDAPY separates them.

**The stress.** To get the stress in GPa, compute `-virial / volume * units.EV_PER_A3_TO_GPA` with
[`mdapy.units`](../units.md#conversion-factors). It is the stress that ASE takes from the line in
kB. With ISIF = 1, VASP computes only the trace of the stress, and the components in the file are
not reliable. MDAPY then leaves out `virial` and warns you. If the file does not state ISIF, MDAPY
reads `virial` and warns you that it could not check this.

**The energy.** VASP writes two energies. MDAPY reads the free energy TOTEN, the one that belongs
to the forces. In ASE this is `get_potential_energy(force_consistent=True)`, whereas
`get_potential_energy()` returns the energy extrapolated to zero smearing.

## Errors

When a file cannot be read, `read` raises
[`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)
and names the line. This happens in these situations:

- before the first step, there is no line of ions per type, or MDAPY cannot read it;
- the POTCAR lines do not match the ions per type, or name an unknown element;
- a step lacks its lattice vectors, its positions and forces, or its free energy;
- a step has fewer atoms than the ions per type say, or a line has too few numbers.

## See also

- [Training sets from VASP](../../mlip/vasp.md)
- [VASP](../../structures/interop/vasp.md) and the [VASP calculator](../../simulation/potentials/vasp.md)
