# Validation

`Validation` compares potentials with a reference in the properties of crystals: phases,
equation of state, elastic constants, vacancy, interstitials, surfaces, stacking faults and
phonons, and in molecular dynamics at temperatures and pressures, with a tolerance for each.
A low [error of the forces](errors.md) on test frames does not tell whether these are right.
The reference is any calculator, normally the [DFT](../dft/dft.md) that made the labels, or
known numbers; it is computed once and kept.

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
EAM: 9 passed, 13 failed, 2 without a verdict
  crystal  check              quantity        value           reference  error    within  verdict
  fcc      phase_order        bcc             37.74 meV/atom  38.96      -1.22    -       -  no tolerance
  fcc      phase_order        hcp             2.691 meV/atom  11.99      -9.3     -       -  no tolerance
  fcc      equation_of_state  volume          11.81 Å³/atom   12         -0.19    0.12    FAILED
  fcc      equation_of_state  bulk_modulus    135.4 GPa       138.2      -2.79    13.82   passed
  ...
no states were given, so these did not run: dynamics, frames
```

```python
import numpy as np
from mdapy.visualization import plot

table = result.table.drop_nulls("tolerance")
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

![Errors of an EAM and a Morse potential of copper in 22 properties](images/validation.png)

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
| `phase_order` | energies of the other two of fcc, bcc and hcp above the crystal, relaxed | none, but the order |
| `equation_of_state` | `volume`, `bulk_modulus`, from ±6 % of the volume | 1 %; 5 GPa or 10 % |
| `compression` | pressures at 90, 80, 70 and 60 % of the volume | 1 GPa or 5 % |
| `elastic` | C11, C12, C44; of hcp also C13 and C33 | 5 GPa or 10 % |
| `vacancy` | formation energy | 0.1 eV |
| `interstitial` | formation energies: <100> dumbbell and octahedral site of fcc; <110> and <111> dumbbells of bcc; octahedral sites of hcp, between the planes and in the basal one | 0.2 eV or 5 % |
| `surface` | (100), (110), (111); of hcp (0001) and (10-10) | 10 % |
| `stacking_fault` | `unstable` and `intrinsic` on (111) or the basal plane; of bcc `unstable` on {110} along <111> | 15 mJ/m² or 15 % |
| `phonons` | lowest and highest at X and L, at H and N, or at Γ, M and A; `lowest` of all | 0.2 THz or 5 % |
| `dynamics` | at each state: `volume`, and the `drift` of the energy in 10 ps | 0.5 %; 1 meV/atom |
| `frames` | at each state: errors of `forces` and `energy` in the potential's own dynamics; `volume`; `melting_shift` | 15 %; none; 0.5 %; 50 K |

Of two limits the larger counts. They are a judgment of what is good enough for common uses;
change them for yours. In `phase_order` the order alone counts: a phase that is lower than
the crystal where the reference has it higher, or the other way round, fails if the
reference and the error are beyond 1 meV/atom (`sign` of a `Check`). How far the energies may
be off depends on the system, so they have no tolerance unless you give one, such as
`tolerances={"phase_order": 5.0}` in meV/atom.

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

### k-points of a DFT reference

A potential judged against a DFT that is not converged fails for the errors of the DFT. The
elastic constants of a metal ask for the densest mesh. Those of fcc aluminium in GPa, PBE at
400 eV with Marzari-Vanderbilt smearing:

| `sigma` (eV) | `kspacing` (1/Å) | Mesh of the cubic cell | C11 | C12 | C44 |
|---|---|---|---|---|---|
| 0.25 | 0.3 | 6 × 6 × 6 | 145 | 45 | −6 |
| 0.25 | 0.15 | 11 × 11 × 11 | 80 | 79 | 28 |
| 0.25 | 0.1 | 16 × 16 × 16 | 140 | 49 | 29 |
| 0.25 | 0.065 | 24 × 24 × 24 | 120 | 58 | 33 |
| 0.5 | 0.1 | 16 × 16 × 16 | 124 | 57 | 35 |
| 0.5 | 0.065 | 24 × 24 × 24 | 117 | 60 | 36 |

The defaults of `DFT`, `kspacing=0.25` with a Gaussian of 0.1 eV, give C11 = 51 below
C12 = 89, a crystal that would not hold. Before the first validation, make `kspacing`
smaller until C11, C12 and C44 change by less than their tolerances: one mesh that looks
right may be so by chance. The large cells of defects need no such mesh; give `elastic` a
`Validation` of its own then, in another folder.

Where the crystal is unstable under a small strain with the reference, as with the defaults
here, its elastic constants give no verdict, and `note` tells it. The other numbers are
still compared, and are as doubtful if the mesh is the reason.

## Semiconductors and alloys

`checks.SEMICONDUCTORS` is for silicon, germanium and other elements in the diamond
structure: `phase_order` compares hexagonal diamond, β-tin and simple cubic, `interstitial`
the <110> split, tetrahedral and hexagonal ones, and `vacancy` starts also from neighbors
drawn together in pairs, which it takes where they are lower. There are no surfaces and
faults: the surfaces of these crystals reconstruct, which a check of your own can hold. All
defects are neutral, as a potential knows no charge.

A random alloy has no perfect crystal. `checks.ALLOYS` takes a cell that stands for it, such
as one of [`sqs_alloy`](../structures/build/sqs.md), and `formation` the crystals of the elements:

```python
from mdapy.build import sqs_alloy

parent = build_crystal("fcc", 3.85, elements="Cu", repeat=2)
elements = {
    "Cu": build_crystal("fcc", 3.61, elements="Cu"),
    "Au": build_crystal("fcc", 4.08, elements="Au"),
}
alloys = Validation(
    "copper-gold",
    {
        "Cu3Au": build_crystal("l1_2", 3.75, elements=("Cu", "Au")),
        "random": sqs_alloy(parent, {"Cu": 0.75, "Au": 0.25}, seed=1),
    },
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
    checks=[*checks.ALLOYS, checks.formation(elements)],
)
alloys.run({"EAM": EAM.zhou(["Cu", "Au"])})
```

| Check | Numbers | Tolerance |
|---|---|---|
| `elastic(average=True)` | C11, C12, C44, averaged over the three axes; the box along those of the cubes | 5 GPa or 10 % |
| `vacancy(sites=10)` | `mean` over the elements by their shares, `scatter` from site to site | 0.1 eV |
| `swap` | the energy when two unlike neighbors trade places, for 20 pairs | 0.05 eV |
| `formation` | energy of a compound or alloy less that of its elements | none, but the sign |

None of them depends on the energy that a calculator gives a single atom of each element.

## More checks

These are in none of the lists:

| Check | Numbers | Tolerance |
|---|---|---|
| `vacancy_migration` | barrier for a neighbor to jump into a vacancy, of fcc, bcc and hcp | 0.1 eV |
| `quasi_harmonic` | volume and thermal expansion at temperatures, from [phonons](../properties/quasi-harmonic.md) | 0.5 %; 15 % |
| `grain_boundary` | energies of [grain boundaries](../properties/grain-boundary-energy.md) | 10 % |
| `approach` | energy to push an atom at its neighbor, down to 40 % of their distance; `fall`, a hole on the way | 0.2 eV or 10 %; 0.01 eV |
| `hugoniot` | volume and temperature behind [shocks](../simulation/hugoniostat.md) | 1 %; 5 % |
| `melting_point` | [melting point](../properties/melting-point.md) by coexistence, an hour on a GPU | 50 K |

The last two run long dynamics: they are compared with `values`, or with
`reference="compute"` with another potential, but not with a DFT.

```python
from mdapy.build import GrainBoundary

sigma5 = GrainBoundary(axis=(0, 0, 1), sigma=5, plane=(3, 1, 0))
more = Validation(
    "copper-more",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
    checks=[
        checks.vacancy_migration(),
        checks.approach(),
        checks.grain_boundary({"Σ5 (310)": sigma5}),
    ],
)
more.run({"EAM": EAM.zhou(["Cu"])})
```

## Temperature and pressure

`dynamics` and `frames` run at the states of `states`, each a temperature in K and a
pressure in GPa, and of the liquid if a third entry says so; without states they do not run.

<!-- skip-test -->
```python
hot = Validation(
    "copper-hot",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
    states=[(300, 0), (1000, 0), (1000, 0, "liquid")],
    checks=[checks.dynamics(), checks.frames()],
)
print(hot.run({"EAM": EAM.zhou(["Cu"])}))
```

```text
EAM: 3 passed, 3 failed, 10 without a verdict
  crystal                    check     quantity       value                         reference     error      within   verdict
  fcc 300 K, 0 GPa           dynamics  volume         12.13 ± 0.002 Å³/atom         -             -          -        -  no reference
  fcc 300 K, 0 GPa           dynamics  drift          2.309e-05 ± 0.0002 meV/atom   0             +2.31e-05  1        passed
  ...
  fcc 300 K, 0 GPa           frames    forces         17.66 ± 0.3 %                 0             +17.7      15       FAILED
  fcc 300 K, 0 GPa           frames    energy         0.4636 ± 0.08 meV/atom        0             +0.464     -        -  no tolerance
  fcc 300 K, 0 GPa           frames    volume         12.12 Å³/atom                 12.14 ± 0.03  -0.0228    0.06072  -  the noise is too large to tell
  ...
```

- **`dynamics`** needs no reference: whether the potential runs, whether the crystal stays
  what it is, the mean volume and the drift of the energy without a thermostat. Where the
  reference is fast, as another potential, `checks.dynamics(reference="compute")` runs the
  same dynamics with it, of the same length and seed, and compares the volumes; a volume
  from an experiment goes into `values`.
- **`frames`** is for a DFT, which cannot run so long: it computes ten frames of the
  potential's own dynamics, of about 100 atoms each. `forces` is the root mean square error
  in percent of the size of the forces of the reference; `energy` the standard deviation of
  the error of the energy. From the errors of energies and pressures follows, to first
  order, the volume that the reference has at the temperature. The number of DFT
  computations is `count` times the states times the potentials.
- **`melting_shift`** appears where a crystal and its liquid are at the same temperature and
  pressure: the melting point of the potential less that of the reference, from how far the
  labels shift the free energies of the two against one another. Take a temperature near the
  melting point of the potential, from
  [`melting_point`](../properties/melting-point.md). For an EAM of copper against the same
  EAM with a weak pair potential added, in place of a DFT, it gives −57 ± 6 K with 108 atoms
  and −64 ± 5 K with 256 atoms (4×4×4, `length=13`), from 20 frames of each phase; the melting points of
  the two by coexistence, 1183 ± 2 K and 1244 ± 1 K, differ by −61 K.

The volume and the shift are given only where the second order of the free energies is below
1 meV per atom; a potential beyond it is too far from the reference for the estimate, and
the errors of the forces tell so. The errors after ± are standard errors: from blocks of a
run, or, of `frames`, by leaving out one frame at a time. Runs with other seeds scatter up
to one and a half times as much.

The crystal is heated from 300 K in 5 ps and held for 5 ps; the liquid is held at twice the
temperature for 5 ps, cooled in 5 ps and held for 5 ps. Where the crystal melts or changes,
or the liquid freezes, `became` tells it.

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
- With `states=True` the function is called at each state, which it finds in `crystal.info`
  as `temperature`, `pressure` and `phase`. The `values` of such a check are given by state:
  `{"fcc": {"dynamics": {(300, 0): {"volume": 11.9}}}}`.
- With `reference="frames"` it gives a list of Systems instead of numbers, which the
  reference computes: a slab, a grain boundary or a crack in the potential's dynamics. The
  check then has `forces` and `energy`.
- An option `max_force` or `max_steps` of None in `options` becomes that of the
  `Validation`.

## Known numbers and test frames

`values` holds numbers that take the place of the reference, which is not asked for them;
`test`, labelled frames that were never trained on, adds their root mean square errors, of
all and by `config_type`, that of the virial over its six independent components as in the
log of the training. A potential that gives no finite number for one of them has an infinite
error and fails:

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

## On a cluster

With `slurm` the numbers are computed as jobs. The script runs on the login node, submits
them and waits; each job runs the same script and computes its share:

<!-- skip-test -->
```python
from mdapy.mlip import Slurm

validation = Validation(
    "copper",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: DFT(800.0, pseudopotentials={"Cu": "Cu.upf"}, kspacing=0.12),
    slurm=Slurm(explore="gpu.sh", label="gpu.sh", tasks={"explore": 1, "label": 4}),
)
validation.run({"new": lambda: MIRAP("model.txt")}).report("report.html")
```

- `explore` is the job script of the potentials, which come first, and `label` that of the
  reference; `tasks` is how many jobs share the work of each. The scripts hold a line
  `{command}`, as those of [active learning](active-learning.md#on-a-cluster); that of the
  training is not needed. The unit of work is one check of one crystal at one state, or one labelled
  frame.
- Give potentials and reference as functions: the script on the login node has no GPU and
  makes none of them.
- Stopped and started again, the script goes on with the jobs that are there. A number whose
  job died three times counts as failed, with a note. After a change of a model file or a
  check while the script was stopped, delete the folder `jobs` in `folder`.
- After its end, the same script submits jobs again, as only they can tell whether the
  calculators are still the same; they read what is stored.

## Parameters

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `folder` | str | | Folder of the log, the table and all numbers. |
| `crystals` | dict of System | | The crystals by name, near their lattice constants. |
| `reference` | Calculator, callable or str | None | The reference, a function of nothing that gives it, or `"stored"`. |
| `label` | Calculator or callable | None | What made the labels of `test`, if not `reference`; it computes the frames of `frames` too. |
| `values` | dict | None | Known numbers, `{crystal: {check: {quantity: number}}}`. |
| `test` | path or System list | None | Labelled frames never trained on. |
| `states` | sequence of tuple | () | Temperatures in K and pressures in GPa, `(300, 0)` or `(1000, 0, "liquid")`. |
| `checks` | sequence of Check | `METALS` | The checks, such as `SEMICONDUCTORS` or `ALLOYS`; of two of one name the later counts. |
| `tolerances` | dict | None | `{check: number}` or `{check: {quantity: number}}`. |
| `atom_energies` | dict | None | Energy of each element taken off the labels, in eV, for every element of `test`. |
| `references` | str | None | Folder of the reference's numbers, to share it. |
| `max_force` | float64 | 0.01 | Convergence of all relaxations, in eV/Å. |
| `max_stress` | float64 | 0.05 | Convergence of the crystals, in GPa. |
| `max_steps` | int32 | 500 | Most steps of each relaxation. |
| `slurm` | Slurm | None | The job scripts, to compute as jobs of a cluster. |

Potential and reference relax with the same limits. Forces of 0.01 eV/Å are what the field
of a DFT supports; a hundred times less changes the numbers of an EAM of aluminium by less
than a tenth of their tolerances.

## Results

`run` gives a `ValidationResult`; `table` has a row for each potential, crystal and number:

| Column | Type | Meaning |
|---|---|---|
| `potential`, `check`, `crystal`, `quantity`, `unit` | String | What was computed. |
| `state` | String | Temperature, pressure and phase, null at rest. |
| `level` | Int32 | 0 for the test frames, 1 for crystals at rest, 2 for dynamics. |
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
  that changed its site, a crystal with imaginary frequencies or one unstable under a
  small strain. The check fails where the
  reference stays, and has no verdict where the reference changes too.
- A potential that cannot compute a check fails it; where the reference cannot, there is no
  verdict. The other checks go on.
- `result.report(path)` writes one HTML file: how many numbers of each check passed, the
  errors over their tolerances, what failed, what has no verdict, and `result.settings`,
  with which everything was made.
- There is no score: weights would decide the ranking, and they depend on the use.

The folder holds `table.csv`, `log.txt`, `references` and `potentials`, with a file for each
check, crystal and state. A file is used only for the same crystal, options, version of the
check and settings of the calculator; of one other than a DFT, a shaken crystal is computed
in addition, to tell potentials of the same settings. A file that was cut short is made
again, and several processes may share a folder of references.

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
- `interstitial` is for elements, and so is `vacancy` without `sites`.
- Without `states` all numbers are those of crystals at rest, at 0 K.
- `dynamics` and `frames` hold the shape of the box: a cubic crystal and a liquid change
  only their volume, others the three lengths. Nuclei are classical, so below about the
  Debye temperature the volume is not that of an experiment; potential and reference err
  alike.
- In 20 ps a crystal of 100 atoms may stay far above its melting point: that it stays does
  not tell that it is stable. `melting_shift` does.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | A parameter is wrong, a check gives something else than numbers, the labels of the test frames are not those of the calculator, or `label` and `reference` are DFT calculators that differ in more than the mesh of k points. |
