# VASP vasprun.xml

MDAPY reads the vasprun.xml files of VASP, but does not write them. Each ionic step of a single
point, a relaxation or molecular dynamics becomes a frame with its forces, energy and virial, under
the same names and units as from an [OUTCAR](outcar.md). `read` recognizes the format `vasprun` by a
file name that contains `vasprun` and ends in `.xml`; for other names pass `format="vasprun"`.

<!-- skip-test -->
```python
from mdapy.io import read, read_trajectory

steps = read_trajectory("vasprun.xml")  # one frame per ionic step
last = read("vasprun.xml", frame=-1)
last["forces"]  # (N, 3) eV/Å
last.info["energy"]  # eV, the free energy e_fr_energy
last.info["virial"]  # (3, 3) eV
last.info["converged"]  # whether the electronic loop stopped before NELM
```

## Reading

| In the vasprun.xml | In MDAPY |
|---|---|
| `atominfo`, the array `atoms` | `element` |
| `structure` of each step: `basis` and `positions` | `box.matrix`, periodic in all directions, and `positions` (Å) |
| `varray` `forces` | `forces` (eV/Å) |
| `energy` of each step, `e_fr_energy` | `info["energy"]` (eV) |
| `varray` `stress` (kB, positive under pressure) | `info["virial"]` (eV), as the virial from an OUTCAR |
| the number of `scstep` of the step, against NELM | `info["converged"]` |

**Energy.** MDAPY returns the free energy that belongs to the forces, TOTEN in an OUTCAR. With
PSTRESS, the energy in vasprun.xml includes the pressure times the volume, and MDAPY takes it off.

**Convergence.** vasprun.xml does not say whether the electronic loop reached EDIFF. MDAPY reports a
step as converged when it needed fewer steps than NELM, so a step that converged exactly at the last
one counts as not converged.

**Stress.** With ISIF = 1, VASP computes only the trace of the stress. MDAPY then leaves out `virial`
and warns you.

**Large files.** MDAPY finds each step in the text and parses it on its own, so the memory does not
grow with the length of the run. It passes over eigenvalues, densities of states and k-points.

A file of a running or killed job gives the complete steps. Steps without electronic steps, those of
the machine-learned force field, are left out. To make a training set, keep the converged steps (see
[Training sets from VASP](../../mlip/vasp.md)).

## Errors

When a file cannot be read, `read` raises
[`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError) in these situations:

- the XML is damaged, before the first step or inside a step;
- there are no atoms, or an element is unknown;
- a step lacks its structure, forces or free energy, or a row does not hold three numbers;
- NELM, ISIF or PSTRESS is not a number.

## See also

- [VASP OUTCAR](outcar.md) and [VASP XDATCAR](xdatcar.md)
- [VASP](../../structures/interop/vasp.md) and the [VASP calculator](../../simulation/potentials/vasp.md)
