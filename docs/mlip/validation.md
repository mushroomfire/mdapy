# Validation

`Validation` compares potentials with a reference in the properties of crystals: phases,
equation of state, elastic constants, vacancy, interstitials, surfaces, stacking faults and
phonons, with a tolerance for each. A low [error of the forces](errors.md) on test frames
does not tell whether these are right. The reference is any calculator, normally the
[DFT](../dft/dft.md) that made the labels, or known numbers; it is computed once and kept.

Two potentials of copper, an [EAM](../simulation/potentials/eam.md) and a
[Morse](../simulation/potentials/pair-potentials.md) pair potential, against a
[MIRAP](../simulation/potentials/mirap.md) model, which takes the place of a DFT here so
that the example runs in seconds
([`mirap-m-unep16.txt.xz`](../examples/high-throughput/mirap-m-unep16.txt.xz)):

<!-- files: ../examples/high-throughput -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP, Morse
from mdapy.mlip import Validation

validation = Validation(
    "copper",  # the folder that holds everything
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
)
result = validation.run(
    {
        "EAM": EAM.zhou(["Cu"]),
        "Morse": Morse({"Cu": (0.3429, 1.3588, 2.866)}, cutoff=8.0),
    }
)
print(result)
result.failed  # the rows that did not pass, a polars table
result.report("copper/report.html")  # one file with pictures, to send around
```

```text
EAM: 10 passed, 14 failed, 0 without a verdict
  crystal  check              quantity        value           reference  error    within  verdict
  fcc      phase_order        bcc             37.74 meV/atom  38.96      -1.22    5       passed
  fcc      phase_order        hcp             2.691 meV/atom  11.99      -9.3     5       FAILED
  fcc      equation_of_state  volume          11.81 Å³/atom   12         -0.19    0.12    FAILED
  fcc      equation_of_state  bulk_modulus    135.4 GPa       138.2      -2.79    13.82   passed
  ...
```

```python
import numpy as np
from mdapy.visualization import plot

table = result.table
names = table.filter(table["potential"] == "EAM").select("check", "quantity").rows()
place = np.arange(len(names))[::-1]
with plot.style():
    fig, ax = plot.figure("double", 130)
    ax.axvspan(-1, 1, color="0.9", lw=0)
    for name, marker in (("EAM", "o"), ("Morse", "s")):
        rows = table.filter(table["potential"] == name)
        ax.plot(rows["error"] / rows["tolerance"], place, marker, label=name)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([-10, -1, 0, 1, 10], ["−10", "−1", "0", "1", "10"])
    ax.set_yticks(place, [f"{c}: {q}".replace("_", " ") for c, q in names])
    ax.set_xlabel("error / tolerance")
    ax.legend()
    plot.save(fig, "images/validation", formats=("png",))
```

![Errors of an EAM and a Morse potential of copper in 24 properties](images/validation.png)

*The error of each number over its tolerance; in the gray band it passes. The energies of
the vacancy and the surfaces of the Morse potential are about three times those of the
reference, as a pair potential does not see that the bonds that are left grow stronger.*

The same script goes on where it was stopped: what the reference has given is read
from the folder. A potential may also be a function that gives the calculator,
`{"new": lambda: MIRAP("model.pt")}`.

Where the reference cannot run, as a DFT on a machine without a GPU, copy the folder there
and take what is stored:

```python
stored = Validation(
    "copper", {"fcc": build_crystal("fcc", 3.6, elements="Cu")}, reference="stored"
)
again = stored.run({"EAM": EAM.zhou(["Cu"])})
again.settings["reference"]  # the calculator of the numbers, and when each was made
```

Nothing is computed with the reference then: a number that is not there has no verdict. A
folder with numbers of two calculators, or of two settings of one, is refused.

## Checks

The default is `checks.METALS`, in this order:

| Check | Numbers | Tolerance |
|---|---|---|
| `phase_order` | energies of the other two of fcc, bcc and hcp above the crystal, relaxed | 5 meV/atom |
| `equation_of_state` | `volume`, `bulk_modulus`, from ±6 % of the volume | 1 %; 5 GPa or 10 % |
| `compression` | pressures at 90, 80, 70 and 60 % of the volume | 1 GPa or 5 % |
| `elastic` | C11, C12, C44; of hcp also C13 and C33 | 5 GPa or 10 % |
| `vacancy` | formation energy | 0.1 eV |
| `interstitial` | formation energies: <100> dumbbell and octahedral site of fcc; <110> and <111> dumbbells of bcc; octahedral sites of hcp, between the planes and in the basal one | 0.2 eV or 5 % |
| `surface` | (100), (110), (111); of hcp (0001) and (10-10) | 10 % |
| `stacking_fault` | `unstable` and `intrinsic` on (111) or the basal plane; of bcc `unstable` on {110} along <111> | 15 mJ/m² or 15 % |
| `phonons` | lowest and highest at X and L, at H and N, or at Γ, M and A; `lowest` of all | 0.2 THz or 5 % |

Of two limits the larger counts. They are a judgment of what is good enough for common uses;
change them for yours. In `phase_order` the sign counts too: a phase that is lower than the
crystal where the reference has it higher, or the other way round, fails even within the
tolerance if the reference and the error are beyond 1 meV/atom (`sign` of a `Check`).

Crystals of several elements, or in another structure, get all 21 elastic constants, slabs
across the three box vectors and the extremes of the phonon frequencies; checks that do not
apply say so. To choose checks and change their settings:

```python
from mdapy.mlip import checks

some = Validation(
    "copper",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
    checks=[
        *checks.METALS,
        checks.compression((0.95, 0.9, 0.85)),  # takes the place of the one in METALS
    ],
    tolerances={"vacancy": 0.2, "elastic": {"C44": 10.0}},
)
```

The options of each are in the [API](../reference/api/mlip.md#checks-of-a-validation). The
phases of a compound are given: `checks.phase_order({"B2": cell})`. 

With a DFT the defects cost the most: relaxations of about 108 atoms in fcc, 54 to 128 in
bcc and 64 to 96 in hcp, one for the vacancy and two for the interstitials. They are in eV
per defect, the surfaces in J/m² and the faults in mJ/m². To leave the interstitials out:
`checks=[c for c in checks.METALS if c.name != "interstitial"]`.

## A check of your own

A check is a function of a calculator and the crystal relaxed by it, with a name, a unit and
a tolerance. It gives a number, or a dict of numbers by name. The built-in checks are made
the same way.

```python
from mdapy.build import add_vacancies
from mdapy.mlip import checks
from mdapy.mlip.checks import Check
from mdapy.simulation import minimize
from mdapy.transform import replicate

def divacancy(calculator, crystal):  # the binding of two vacancies side by side
    bulk = replicate(crystal, (3, 3, 3))
    energy = calculator.compute(bulk, ("energy",)).energy / len(bulk)

    def formation(atoms):
        cell = add_vacancies(bulk, atoms=atoms)
        return minimize(cell, calculator, max_force=0.01).energy - energy * len(cell)

    return 2 * formation([0]) - formation([0, 1])

own = Validation(
    "copper",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
    checks=[*checks.METALS, Check("divacancy", divacancy, unit="eV", tolerance=0.05)],
)
own.run({"EAM": EAM.zhou(["Cu"])})
```

- `reference=0.0` in `Check` gives what the number must be; `None` leaves the check to
  `values`.
- A number with noise is a `Quantity(value, error)`, `error` its standard error.
- Raise `version` when the function gives other numbers than before, so that stored
  references are computed again. A changed function of the same version gives a warning.
- An option `max_force` or `max_steps` of None in `options` becomes that of the
  `Validation`.

## Known numbers and test frames

`values` holds numbers that take the place of the reference, which is not asked for them;
`test`, labelled frames that were never trained on, adds their root mean square errors, of
all and by `config_type`:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.mlip.checks import Quantity

validation = Validation(
    "copper",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: DFT(800.0, pseudopotentials={"Cu": "Cu.upf"}, kspacing=0.12),
    values={"fcc": {"vacancy": Quantity(1.28, 0.05, source="experiment")}},
    test="test.xyz",
    tolerances={"errors": {"energy": 3.0, "forces": 60.0}},  # meV/atom, meV/Å
    atom_energies={"Cu": -1234.5},  # taken off the labels for the training, in eV
)
```

Two of the test frames are computed again with the reference. Where their forces differ from
the labels by more than 10 meV/Å, or the energy between them by more than 1 meV per atom,
`run` raises `InvalidParameter`: the potential would be blamed for the difference of two
methods. Give the calculator of the labels as `label` if it is another on purpose, such as
one with a sparser mesh of k points.

## Parameters

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `folder` | str | | Folder of the log, the table and the references. |
| `crystals` | dict of System | | The crystals by name, near their lattice constants. |
| `reference` | Calculator, callable or str | None | The reference, a function of nothing that gives it, or `"stored"`. |
| `label` | Calculator or callable | None | What made the labels of `test`, if not `reference`. |
| `values` | dict | None | Known numbers, `{crystal: {check: {quantity: number}}}`. |
| `test` | path or System list | None | Labelled frames never trained on. |
| `checks` | sequence of Check | `METALS` | The checks; of two of one name the later counts. |
| `tolerances` | dict | None | `{check: number}` or `{check: {quantity: number}}`. |
| `atom_energies` | dict | None | Energy of each element taken off the labels, in eV. |
| `references` | str | None | Folder of the reference's numbers, to share it. |
| `max_force` | float64 | 0.01 | Convergence of all relaxations, in eV/Å. |
| `max_stress` | float64 | 0.05 | Convergence of the crystals, in GPa. |
| `max_steps` | int32 | 500 | Most steps of each relaxation. |

Potential and reference relax with the same limits. Forces of 0.01 eV/Å are what the field
of a DFT supports; a hundred times less changes the numbers of an EAM of aluminium by less
than a tenth of their tolerances.

## Results

`run` gives a `ValidationResult`; `table` has a row for each potential, crystal and number:

| Column | Type | Meaning |
|---|---|---|
| `potential`, `check`, `crystal`, `quantity`, `unit` | String | What was computed. |
| `level` | Int32 | 0 for the test frames, 1 for the crystals. |
| `value`, `value_error` | Float64 | The number of the potential and its standard error. |
| `reference`, `reference_error` | Float64 | The same of the reference. |
| `source` | String | The calculator, or the source of a known number. |
| `error`, `tolerance` | Float64 | Value less reference; the largest that passes. |
| `passed` | Boolean | The verdict, null for none. |
| `became` | String | What the structure turned into. |
| `note` | String | Why a check failed or has no verdict. |
| `seconds` | Float64 | Time of the potential for the check. |

- With noise, a number passes if its error and twice the standard error are within
  the tolerance, fails if the error less twice the standard error is beyond it, and has no
  verdict between.
- A structure that turns into another is not compared. `became` names it: a crystal of
  another symmetry, atoms that left their places at a vacancy or a surface, an interstitial
  that changed its site, a crystal with imaginary frequencies. The check fails where the
  reference stays, and has no verdict where the reference changes too.
- A potential that cannot compute a check fails it; where the reference cannot, there is no
  verdict. The other checks go on.
- `result.report(path)` writes one HTML file: how many numbers of each check passed, the
  errors over their tolerances, what failed, what has no verdict, and `result.settings`,
  with which everything was made.
- There is no score: weights would decide the ranking, and they depend on the use.

The folder holds `table.csv`, `log.txt` and `references`, a file for each check and crystal.
A file is used only for the same crystal, options, version of the check and settings of the
reference; of a calculator other than a DFT, a shaken crystal is computed in addition, to
tell potentials of the same settings. A file that was cut short is made again, and several
processes may share a folder of references.

## Magnetic crystals

Iron, cobalt and nickel need their moments: without them a DFT puts the phases of iron in
the wrong order. The column `magmoms` holds the initial moments in Bohr magnetons, (N,) or
(N, 3), and goes with the atoms into every supercell, slab and phase, for a `DFT`, whose own
`magmoms` it replaces, and for a magnetic `MIRAP`:

<!-- skip-test -->
```python
iron = build_crystal("bcc", 2.83, elements="Fe")
iron = iron.with_columns(magmoms=[2.3] * len(iron))
```

- The other phases start ferromagnetic, with the same moment. Give phases of another order
  by `checks.phase_order`; the table does not hold the moments to which the reference
  converges.
- Where atoms have different moments, as in an antiferromagnet, the crystal is used as it is
  given: slabs are cut across its box vectors, vacancies made at every atom, and there are
  no phases, interstitials and faults. A cell with an odd number of layers may then have a
  net moment.
- The `VASP` calculator does not read the column.

## Limits

- **Under strong compression a pseudopotential DFT is only as good as its cores.** At 60 %
  of the volume the cores of neighbors may overlap, and semicore electrons matter: take
  pseudopotentials with hard, small cores, or fewer points, `checks.compression((0.9,
  0.8))`. The shape of the cell is held, c/a of hcp too.
- A crystal at rest by its symmetry stays there even where it is unstable; `phonons` tells.
- `vacancy` and `interstitial` are for elements.
- All numbers are those of crystals at rest, at 0 K.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | A parameter is wrong, a check gives something else than numbers, the labels of the test frames are not those of the calculator, or `label` and `reference` are DFT calculators that differ in more than the mesh of k points. |
