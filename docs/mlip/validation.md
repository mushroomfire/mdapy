# Validation

A potential can have a low [force error](errors.md) on test frames and still give a wrong
elastic constant or a wrong surface energy. `Validation` checks such properties directly. It
computes them for a crystal with your potentials and with a reference, and tells you for
each number whether the two agree within a tolerance. The checks include the order of the
phases, the equation of state, elastic constants, vacancies, interstitials, surfaces,
stacking faults, phonons, and molecular dynamics at temperatures and pressures that you
choose.

The reference can be any calculator, or numbers that you know. Normally it is the
[DFT](../dft/dft.md) that made the labels. MDAPY computes its numbers once and keeps them,
so testing the next potential takes only the time of that potential.

The example tests two potentials of copper, an [EAM](../simulation/potentials/eam.md) and a
[Morse](../simulation/potentials/pair-potentials.md) pair potential. To let it run in
seconds, a [MIRAP](../simulation/potentials/mirap.md) model
([`mirap-m-unep16.txt.xz`](../examples/high-throughput/mirap-m-unep16.txt.xz)) takes the
place of DFT as the reference:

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

The next lines draw the errors of all numbers that have a tolerance:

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

*The error of each number divided by its tolerance. Numbers in the gray band pass. The Morse
potential gives about three times the vacancy and surface energies of the reference. When a
bond is cut, the remaining bonds of a metal become stronger, and a pair potential cannot
describe this.*

If the script was stopped, run it again: it reads from the folder what is already computed
and continues. You can also give a potential as a function that makes the calculator, such
as `{"new": lambda: MIRAP("model.pt")}`.

The reference may be unable to run where you test the potentials, for example a DFT on a
machine without a GPU. Copy the folder to that machine and use the stored numbers:

```python
stored = Validation(
    "copper", {"fcc": build_crystal("fcc", 3.6, elements="Cu")}, reference="stored"
)
again = stored.run({"EAM": EAM.zhou(["Cu"])})
again.settings["reference"]  # the calculator of the numbers, and when each was made
```

MDAPY then computes nothing with the reference, and a number that is not stored gets no
verdict. Here the folder must contain the numbers of a single calculator with one set of
settings. Otherwise `run` raises `InvalidParameter`, because it cannot know which numbers to
take.

## Checks

By default `Validation` runs the checks of `checks.METALS`, in this order:

| Check | Numbers | Tolerance |
|---|---|---|
| `phase_order` | energies of the other two of fcc, bcc and hcp relative to the crystal, all relaxed | only the order counts |
| `equation_of_state` | `volume` and `bulk_modulus`, from volumes within ±6 % | 1 %; 5 GPa or 10 % |
| `compression` | pressures at 90, 80, 70 and 60 % of the volume | 1 GPa or 5 % |
| `elastic` | C11, C12 and C44; for hcp also C13 and C33 | 5 GPa or 10 % |
| `vacancy` | formation energy | 0.1 eV |
| `interstitial` | formation energies. fcc: <100> dumbbell and octahedral site. bcc: <110> and <111> dumbbells. hcp: octahedral sites between the planes and in the basal plane | 0.2 eV or 5 % |
| `surface` | energies of (100), (110) and (111); for hcp of (0001) and (10-10) | 10 % |
| `stacking_fault` | `unstable` and `intrinsic` on (111) or on the basal plane; for bcc `unstable` on {110} along <111> | 15 mJ/m² or 15 % |
| `phonons` | lowest and highest frequency at X and L (fcc), at H and N (bcc), or at Γ, M and A (hcp); `lowest` of all | 0.2 THz or 5 % |
| `dynamics` | at each state: `volume`, and the `drift` of the energy in 10 ps | 0.5 %; 1 meV/atom |
| `frames` | at each state: errors of `forces` and `energy` in the potential's own dynamics, `volume`, `melting_shift` | 15 %; none; 0.5 %; 50 K |

Where the table gives two limits, the larger one counts. The tolerances are our judgment of
what is good enough for common uses, so change them if your use needs others.

`phase_order` has no tolerance, because how large an error of these energies matters depends
on the material. The check fails only if the order is wrong: a phase lies below the crystal
with the potential and above it with the reference, or the other way round. Differences up
to 1 meV/atom are ignored here (`sign` of a `Check`). To limit the error of the energies as
well, give a tolerance in meV/atom, such as `tolerances={"phase_order": 5.0}`.

For crystals of several elements, or in a structure other than fcc, bcc, hcp and diamond,
the checks compute all 21 elastic constants, slabs cut across the three box vectors, and the
lowest and highest phonon frequency. A check that does not apply to a crystal says so in the
table.

You can choose the checks and change their settings:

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

The [API](../reference/api/mlip.md#checks-of-a-validation) lists the options of each check.
For a compound you give the other phases yourself: `checks.phase_order({"B2": cell})`.

With a DFT reference, the defects take most of the time. Each needs the relaxation of a
large cell, one for the vacancy and two for the interstitials, with about 108 atoms in fcc,
54 to 128 in bcc and 64 to 96 in hcp. To leave the interstitials out, write
`checks=[c for c in checks.METALS if c.name != "interstitial"]`. The energies of defects are
in eV per defect, those of surfaces in J/m² and those of faults in mJ/m².

### k-points of a DFT reference

If the DFT is not converged, a good potential fails because of the errors of the DFT. The
elastic constants of a metal need the densest k-point mesh of all checks. The table shows
them for fcc aluminum in GPa, computed with PBE, a cutoff of 400 eV and Marzari-Vanderbilt
smearing:

| `sigma` (eV) | `kspacing` (1/Å) | Mesh of the cubic cell | C11 | C12 | C44 |
|---|---|---|---|---|---|
| 0.25 | 0.3 | 6 × 6 × 6 | 145 | 45 | −6 |
| 0.25 | 0.15 | 11 × 11 × 11 | 80 | 79 | 28 |
| 0.25 | 0.1 | 16 × 16 × 16 | 140 | 49 | 29 |
| 0.25 | 0.065 | 24 × 24 × 24 | 120 | 58 | 33 |
| 0.5 | 0.1 | 16 × 16 × 16 | 124 | 57 | 35 |
| 0.5 | 0.065 | 24 × 24 × 24 | 117 | 60 | 36 |

The defaults of `DFT`, `kspacing=0.25` with a Gaussian smearing of 0.1 eV, even give C11 =
51 below C12 = 89, and a real crystal with these values would be unstable. So before the
first validation, reduce `kspacing` until C11, C12 and C44 change by less than their
tolerances. Compare several meshes, because a single one can give good values by chance.

The large cells of the defects do not need such a dense mesh. To save time, run `elastic` in
a `Validation` of its own, with another folder.

If the reference finds the crystal unstable under a small strain, as with the defaults here,
its elastic constants get no verdict, and `note` says why. The other numbers are still
compared. If the mesh is the reason, do not trust them either.

## Semiconductors and alloys

`checks.SEMICONDUCTORS` is for silicon, germanium and other elements in the diamond
structure:

- `phase_order` compares hexagonal diamond, β-tin and simple cubic with the crystal.
- `compression` goes only to 95, 90 and 85 % of the volume.
- `interstitial` computes the <110> split, the tetrahedral and the hexagonal interstitial.
- `vacancy` also starts from a vacancy whose neighbors are drawn together in pairs, and
  takes this structure if its energy is lower.
- Surfaces and stacking faults are not included. The surfaces of these crystals reconstruct,
  and you can test a reconstruction with a [check of your own](#a-check-of-your-own).
- All defects are neutral, because a potential does not know about charges.

A random alloy has no perfect crystal, so for `checks.ALLOYS` you give a cell that
represents the alloy, such as one made by [`sqs_alloy`](../structures/build/sqs.md). The
check `formation` also needs the crystals of the elements:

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
| `elastic(average=True)` | C11, C12 and C44, averaged over the three cubic axes, which must lie along the box vectors | 5 GPa or 10 % |
| `vacancy(sites=10)` | `mean`, the average over the elements, weighted by their shares; `scatter`, the spread from site to site | 0.1 eV |
| `swap` | change of the energy when two different neighbors trade places, for 20 pairs | 0.05 eV |
| `formation` | energy of a compound or an alloy relative to its elements | only the sign counts |

Calculators can assign different energies to a single atom of an element. These numbers do
not depend on that choice.

## More checks

The following checks are not in any of the lists. Add them when you need them:

| Check | Numbers | Tolerance |
|---|---|---|
| `vacancy_migration` | energy barrier for a neighbor to jump into a vacancy, for fcc, bcc and hcp | 0.1 eV |
| `quasi_harmonic` | volume and thermal expansion at given temperatures, computed from [phonons](../properties/quasi-harmonic.md) | 0.5 %; 15 % |
| `grain_boundary` | energies of [grain boundaries](../properties/grain-boundary-energy.md) | 10 % |
| `approach` | energy to push an atom toward its nearest neighbor, down to 40 % of their distance; `fall`, how far the energy drops on the way, which should be zero | 0.2 eV or 10 %; 0.01 eV |
| `hugoniot` | volume and temperature behind [shocks](../simulation/hugoniostat.md) | 1 %; 5 % |
| `melting_point` | [melting point](../properties/melting-point.md) from the coexistence of crystal and liquid, which takes about an hour on a GPU | 50 K |

The last two run molecular dynamics that are too long for DFT. Compare them with known
numbers in `values`, or use another potential as the reference and give the check
`reference="compute"`.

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

The checks `dynamics` and `frames` run at the temperatures and pressures that you give in
`states`, in K and GPa. A third entry `"liquid"` asks for the liquid instead of the crystal.
Without `states` these two checks do not run.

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

- **`dynamics`** needs no reference. It tells you whether the potential runs, whether the
  crystal stays what it is, what the mean volume is, and how much the energy drifts without
  a thermostat. To compare the volume with an experiment, give it in `values`. If the
  reference is fast, such as another potential, `checks.dynamics(reference="compute")` runs
  the same dynamics with it and compares the volumes.
- **`frames`** is for a DFT reference, which cannot run such long dynamics. The potential
  runs, and the DFT computes ten frames of this run with about 100 atoms each. `forces` is
  the root mean square error of the forces, in percent of the size of the DFT forces.
  `energy` is the standard deviation of the energy error. From the errors of the energies
  and pressures MDAPY also estimates, to first order, the `volume` that the DFT would have
  at this temperature. The number of DFT calculations is `count` times the number of states
  times the number of potentials.
- **`melting_shift`** is the melting point of the potential minus that of the reference.
  `frames` gives it when `states` contains the crystal and the liquid at the same
  temperature and pressure. MDAPY estimates it from how much the labels shift the free
  energy of one phase relative to the other. Choose a temperature near the melting point of
  the potential, which [`melting_point`](../properties/melting-point.md) computes.

As a test of `melting_shift` without DFT, we compared an EAM potential of copper with the
same EAM plus a weak pair potential. By coexistence, their melting points are 1183 ± 2 K and
1244 ± 1 K, a difference of −61 K. From 20 frames of each phase, `melting_shift` gives −57 ±
6 K with 108 atoms and −64 ± 5 K with 256 atoms (4×4×4 cells, `length=13`).

If the potential is too far from the reference, the first-order estimate no longer holds.
MDAPY therefore gives the reference volume and the melting shift only where the second-order
term of the free energy is below 1 meV per atom. Where it is not, the force errors already
show how far the potential is off.

The numbers after ± are standard errors. Those of `frames` are found by leaving out one
frame at a time, and the others from blocks of the run. If you repeat a run with another
seed, the results can scatter up to one and a half times as much.

Before the measurement, the crystal is heated from 300 K in 5 ps and held for 5 ps. The
liquid is held at twice the temperature for 5 ps, cooled in 5 ps and held for 5 ps. If the
crystal melts or changes, or the liquid freezes, the column `became` says so.

## A check of your own

You can test any other property. Write a function that takes a calculator and the crystal,
which `Validation` has already relaxed with that calculator, and returns a number or a dict
of numbers by name. Put it into a `Check` with a name, a unit and a tolerance. The built-in
checks are made in the same way.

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

A `Check` can do more:

- **An exact value.** With `reference=0.0` the number is compared with this value. With
  `reference=None` it is only compared with `values`.
- **Noise.** Return a `Quantity(value, error)` with the standard error if the number has
  one.
- **A changed function.** Raise `version` when the function gives other numbers than before,
  so that stored numbers are computed again. If you change the function and not the version,
  you get a warning.
- **Temperature and pressure.** With `states=True` the function is called for each state and
  finds `temperature`, `pressure` and `phase` in `crystal.info`. In `values` you then give
  the numbers by state: `{"fcc": {"dynamics": {(300, 0): {"volume": 11.9}}}}`.
- **Frames instead of numbers.** With `reference="frames"` the function returns a list of
  Systems, which the reference then computes. They can come from the potential's dynamics of
  a slab, a grain boundary or a crack. The check gives the errors `forces` and `energy`.
- **Relaxations.** If `max_force` or `max_steps` in `options` is None, the function receives
  the value of the `Validation`.

## Known numbers and test frames

If you know a number, for example from an experiment, give it in `values`. It takes the
place of the reference, which then does not compute this number. You can also pass labeled
frames that the potential was never trained on as `test`. The table then contains their root
mean square errors, for all frames together and for each `config_type`. The error of the
virial is over its six independent components, as in the log of the training. If the
potential gives a number that is not finite for one of these frames, the error is infinite
and the potential fails the check:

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

To make sure that the labels and the reference belong together, MDAPY computes two of the
test frames again. `run` raises `InvalidParameter` if the forces differ from the labels by
more than 10 meV/Å (root mean square), or the energy difference between the two frames by
more than 1 meV per atom. Otherwise the potential would be blamed for the difference between
two methods. If the labels were made with another calculator on purpose, such as one with a
sparser k-point mesh, give that calculator as `label`.

## On a cluster

With `slurm` the numbers are computed as jobs. You start the script on the login node, where
it submits the jobs and waits for them. Each job runs the same script and computes its
share:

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

- **Job scripts.** `explore` is the job script for the potentials, which are computed first,
  and `label` that for the reference. Both need a line `{command}`, as for [active
  learning](active-learning.md#on-a-cluster). A script for training is not needed.
- **Number of jobs.** `tasks` is the number of jobs that share the work. The work is divided
  into single checks, each for one crystal at one state, and single labeled frames.
- **Functions instead of calculators.** Give the potentials and the reference as functions,
  as here. The script on the login node has no GPU and does not call them.
- **Stopping.** If you stop the script and start it again, it finds its jobs and continues.
  If you changed a model file or a check in the meantime, first delete the folder `jobs` in
  `folder`.
- **Failures.** If the job of a number died three times, a number of the potential counts as
  failed, and one of the reference as missing. A note says so.
- **Running the finished script again.** It submits jobs once more, because only a job can
  tell whether the calculators are still the same. These jobs read the stored numbers.

## Parameters

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `folder` | str | | The folder for the log, the table and all numbers. |
| `crystals` | dict of System | | The crystals by name, with lattice constants close to the right ones. |
| `reference` | Calculator, callable or str | None | The reference: a calculator, a function without arguments that makes it, or `"stored"`. |
| `label` | Calculator or callable | None | The calculator that made the labels of `test`, if it is not `reference`. It also computes the frames of the check `frames`. |
| `values` | dict | None | Known numbers, `{crystal: {check: {quantity: number}}}`. |
| `test` | path or System list | None | Labeled frames that were never used for training. |
| `states` | sequence of tuple | () | Temperatures in K and pressures in GPa, such as `(300, 0)` or `(1000, 0, "liquid")`. |
| `checks` | sequence of Check | `METALS` | The checks, for example `SEMICONDUCTORS` or `ALLOYS`. If two have the same name, the later one is used. |
| `tolerances` | dict | None | Your own tolerances, `{check: number}` or `{check: {quantity: number}}`. |
| `atom_energies` | dict | None | The energy of each element in eV that was subtracted from the labels before the training. It must contain every element of `test`. |
| `references` | str | None | Another folder for the numbers of the reference, so that several validations can share them. |
| `max_force` | float64 | 0.01 | The force in eV/Å at which relaxations stop. |
| `max_stress` | float64 | 0.05 | The stress in GPa at which the relaxation of a crystal stops. |
| `max_steps` | int32 | 500 | The largest number of steps of each relaxation. |
| `slurm` | Slurm | None | The job scripts, to compute the numbers as jobs of a cluster. |

The potentials and the reference relax with the same limits. The default of 0.01 eV/Å is a
common limit for relaxations with DFT. A limit a hundred times smaller changes the numbers
of an EAM potential of aluminum by less than a tenth of their tolerances.

## Results

`run` returns a `ValidationResult`. Its `table` has a row for each potential, crystal and
number:

| Column | Type | Meaning |
|---|---|---|
| `potential`, `check`, `crystal`, `quantity`, `unit` | String | What was computed. |
| `state` | String | Temperature, pressure and phase; null for crystals at rest. |
| `level` | Int32 | 0 for the test frames, 1 for crystals at rest, 2 for dynamics. |
| `value`, `value_error` | Float64 | The number of the potential and its standard error. |
| `reference`, `reference_error` | Float64 | The number of the reference and its standard error. |
| `source` | String | Where the reference number comes from: the calculator, or the source you gave. |
| `error`, `tolerance` | Float64 | Value minus reference, and the largest error that passes. |
| `passed` | Boolean | The verdict; null if there is none. |
| `became` | String | What the structure turned into, if it changed. |
| `note` | String | Why a check failed or has no verdict. |
| `seconds` | Float64 | The time that the potential took for the check. |

How a verdict is reached:

- **Noise.** If a number has a standard error, it passes when even its error plus twice the
  standard error is within the tolerance. It fails when the error minus twice the standard
  error is still beyond it. In between there is no verdict.
- **A structure that changes** is not compared. `became` says what happened: the crystal got
  another symmetry or became unstable under a small strain, atoms left their places at a
  vacancy or a surface, an interstitial moved to another site, or a phonon frequency is
  imaginary. The check fails if the structure stays the same with the reference. If it
  changes with the reference, there is no verdict, whatever the potential does.
- **A calculation that fails.** If the potential cannot compute a check, the check fails. If
  the reference cannot, there is no verdict. The other checks still run.
- **No total score.** To add up the checks you would have to weight them, and the right
  weights depend on what you use the potential for.

To pass the results on, `result.report(path)` writes a single HTML file. It shows how many
numbers of each check passed, the errors relative to their tolerances, what failed and what
has no verdict. It also contains `result.settings`, the settings with which everything was
computed.

The folder contains `table.csv`, `log.txt` and the folders `references` and `potentials`,
which have a file for each check, crystal and state. MDAPY uses a stored number only if the
crystal, the options and version of the check, the limits of the relaxations, and the
settings of the calculator are the same. Two potentials can have the same settings and still
differ, so for every calculator other than a DFT it also compares the energy and forces of a
distorted crystal. An incomplete file is computed again. Several processes can use the same
folder of references at the same time.

## Magnetic crystals

For iron, cobalt and nickel, give the magnetic moments. Without them, DFT puts the phases of
iron in the wrong order. Store the initial moments in Bohr magnetons in the column
`magmoms`, as (N,) or (N, 3):

<!-- skip-test -->
```python
iron = build_crystal("bcc", 2.83, elements="Fe")
iron = iron.with_columns(magmoms=[2.3] * len(iron))
```

The moments stay with their atoms in every supercell, slab and phase. A magnetic `MIRAP`
uses them, and so does `DFT`, where they replace its own `magmoms`. The `VASP` calculator
does not read this column.

- The other phases of `phase_order` start ferromagnetic, with the same moment. To compare
  phases with another magnetic order, pass them to `checks.phase_order`. The table does not
  show to which moments the reference converged.
- If the atoms have different moments, as in an antiferromagnet, MDAPY uses the crystal
  exactly as you give it. Slabs are cut across its box vectors, and a vacancy is computed
  for every atom. Phases, interstitials and faults are left out. If the cell has an odd
  number of layers, its slabs can have a net moment.

## Limits

- **Strong compression needs suitable pseudopotentials.** At 60 % of the volume the cores of
  neighboring atoms may overlap, and the semicore electrons matter. Use pseudopotentials
  with small, hard cores, or compress less with `checks.compression((0.9, 0.8))`. The shape
  of the cell stays fixed during the compression, for hcp also c/a.
- **An unstable crystal can look stable.** The forces on a crystal at rest can vanish by
  symmetry although the crystal is unstable. `phonons` detects this.
- **Interstitials are for elements only**, and so is `vacancy` without `sites`.
- **Without `states` everything is at 0 K**, for crystals at rest.
- **The angles of the box stay fixed** in `dynamics` and `frames`. For a cubic crystal and a
  liquid only the volume changes, for other crystals the three lengths.
- **The nuclei are classical.** Below about the Debye temperature, the volume therefore
  differs from the measured one, with the potential and the reference alike.
- **Superheating.** Within 20 ps, a crystal of 100 atoms may survive far above its melting
  point. That it survives in `dynamics` does not prove that it is stable there. Use
  `melting_shift` for this question.

## Errors

`InvalidParameter` is raised when

- a parameter is not valid;
- a check returns something other than numbers;
- the calculator does not reproduce the labels of the test frames;
- `label` and `reference` are DFT calculators that differ in more than the k-point mesh;
- the folder of a stored reference is empty or contains the numbers of two calculators.

With `slurm`, `run` raises `CalculationFailed` when a job ended with an error, or when three
jobs in a row did nothing. The message contains the error or the end of the output.
