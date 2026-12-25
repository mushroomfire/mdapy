# The VASP calculator

`VASP` starts VASP for every configuration that MDAPY asks for, so that you can use DFT with
VASP in [`minimize`](../minimize.md), [elastic
constants](../../properties/elastic-constants.md) or [defect
energies](../../properties/defect-energies.md) like any other calculator. Run the Python
script inside the job script of your cluster:

<!-- skip-test -->
```python
from mdapy.calculators import VASP
from mdapy.simulation import minimize

vasp = VASP(
    {"ENCUT": 520, "EDIFF": 1e-6, "ISMEAR": 1, "SIGMA": 0.1, "NCORE": 8},
    kpoints=(4, 4, 4),
    setups={"Ni": "Ni_pv"},
    command="srun vasp_std",  # as the job script of the cluster runs VASP
    directory="relax",
)
result = vasp.compute(system, ("energy", "forces", "virial"))
relaxed = minimize(system, vasp, max_force=0.01).system
```

For each computation, the calculator writes the files POSCAR, INCAR and POTCAR to
`directory`, and with `kpoints` also KPOINTS. It then runs `command` there, and reads the
energy, the forces and the stress from the OUTCAR. The next computation overwrites these
files. Without `kpoints`, it deletes a KPOINTS file that is already there.

To read calculations that are already finished, see [Training sets from
VASP](../../mlip/vasp.md).

## Parameters

`VASP(incar=None, *, kpoints=None, potcars=None, setups=None, command=None, directory="vasp", restart=True)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `incar` | mapping | `None` | | the tags of the INCAR. `NSW`, `IBRION` and `ISIF` are not allowed, because the calculator sets them so that VASP computes a single point with its stress |
| `kpoints` | (3,) int32 | `None` | | a mesh of k-points centered at Gamma, along the lattice vectors of the box. This also holds for a left-handed box, whose **b** and **c** are [swapped in the POSCAR](../../reference/formats/poscar.md#writing). Without `kpoints`, VASP uses `KSPACING` of the INCAR |
| `potcars` | path | `$VASP_PP_PATH` or its `potpaw_PBE` | | the folder of the POTCARs. It contains one folder per element or setup |
| `setups` | mapping | `None` | | the POTCAR of each element whose folder is not called like the element, such as `{"Ti": "Ti_sv"}` |
| `command` | str | `$MDAPY_VASP_COMMAND`, `$ASE_VASP_COMMAND` or `"vasp_std"` | | the command that runs VASP in the directory, such as `"mpirun -np 128 vasp_std"` |
| `directory` | path | `"vasp"` | | the folder in which VASP runs. It is created if it does not exist |
| `restart` | bool | `True` | | whether to keep WAVECAR and CHGCAR between two computations, so that each starts from the wave functions of the last one |

| Attribute or method | Meaning |
|---|---|
| `cutoff` | 0, because VASP needs no neighbor list |
| `compute(system, properties, *, neighbors=None)` | the free energy (TOTEN) in eV, the forces in eV/Å and the virial in eV. `neighbors` is not used |

## The input files

**The order of the atoms.** VASP needs the atoms of each element together. The calculator
therefore sorts them in the POSCAR and writes the elements in the order in which they first
appear in the system. The POTCAR has the same order. The forces that `compute` returns are
again in the order of your system.

**INCAR values.** You can use Python values: `True` and `False` become `.TRUE.` and
`.FALSE.`, and a sequence becomes numbers separated by spaces. The calculator does not sort
such a list. If you pass a `MAGMOM` with one value per atom, write it in the order of the
POSCAR.

## Errors

`VASP` raises `InvalidParameter` for `NSW`, `IBRION` or `ISIF` in the INCAR, and for
`kpoints` that are not three positive integers.

`compute` raises:

- `InvalidParameter` when it does not know the folder of the POTCARs, or finds no POTCAR for
  an element;
- `MissingProperty` when the system has no `element` column;
- [`CalculationFailed`](../../reference/api/utilities.md#mdapy.errors.CalculationFailed)
  when VASP stops with an error or its electronic steps do not converge. The error contains
  the last lines that VASP printed.

!!! quote "Please cite"
    [Kresse and Furthmüller (1996)](../../reference/references.md#kresse1996).
