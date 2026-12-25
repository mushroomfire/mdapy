# Screening alloys in many processes

Some questions do not need one large system but many small ones, for example hundreds of
alloys that are each relaxed separately. This way of working is called high-throughput
computing. A program builds the structures, computes them all and writes every result into
a table, so nobody has to look at each structure. A cheap test comes first, and only the
few candidates that pass it get the expensive calculations.

This page screens the binary alloys of seven fcc metals. It relaxes 189 random alloys,
compares their energies with those of the pure metals, and computes the elastic constants
of the five alloys with the lowest energy of mixing.

!!! note "Cite the model and the data"

    The MIRAP models for 16 metals and their alloys were trained with
    [mirap](https://github.com/mushroomfire/mirap) on the data of [Song et al.
    (2024)](../reference/references.md#song2024). When you use them, cite that paper and
    MIRAP, as [mirap's README](https://github.com/mushroomfire/mirap#citation) asks.

<!-- files: high-throughput -->

Download the model [`mirap-s-unep16.txt.xz`](high-throughput/mirap-s-unep16.txt.xz) into
the working directory. It is the fastest of the MIRAP models for the 16 metals and comes
from the releases of [MIRAP_models](https://github.com/mushroomfire/MIRAP_models).

## The script

Save this script as `screen.py` and run it with `python screen.py`. Each structure is one
job, and each process computes one job at a time on one core. Each result becomes one row
of `results.csv`:

<!-- script: screen.py -->
```python
import os

# one thread for each library in each process, before they are imported
os.environ["MDAPY_NUM_THREADS"] = "1"
os.environ["POLARS_MAX_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import csv
import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import MIRAP
from mdapy.errors import MdapyError
from mdapy.simulation import minimize

POTENTIAL = MIRAP("mirap-s-unep16.txt.xz")  # each process reads it once, when it starts
LATTICE = {
    "Cu": 3.61,
    "Ag": 4.09,
    "Au": 4.08,
    "Ni": 3.52,
    "Pd": 3.89,
    "Pt": 3.92,
    "Al": 4.05,
}
FIELDS = ["a", "b", "x", "seed", "energy", "lattice", "error"]
RESULTS = Path("results.csv")


def relax(job):
    """One alloy relaxed at zero pressure: a job in, a row of the table out."""
    a, b, x, seed = job
    row = dict(zip(FIELDS, job))
    fractions = {a: x, b: 1 - x} if a != b else {a: 1.0}
    guess = sum(LATTICE[element] * part for element, part in fractions.items())
    sites = build_crystal("fcc", guess, repeat=(3, 3, 3))
    system = random_alloy(sites, fractions, seed=seed)
    try:
        result = minimize(
            system, POTENTIAL, cell="isotropic", max_stress=1e-4, max_force=1e-3
        )
    except MdapyError as error:
        return {**row, "error": str(error)}
    if not result.converged:
        return {**row, "error": "did not converge"}
    row["energy"] = result.energy / len(system)
    row["lattice"] = result.system.box.matrix[0, 0] / 3
    return row


if __name__ == "__main__":
    pure = [(element, element, 1.0, 1) for element in LATTICE]
    alloys = [
        (a, b, x, seed)
        for a, b in itertools.combinations(LATTICE, 2)
        for x in (0.25, 0.5, 0.75)
        for seed in (1, 2, 3)
    ]
    finished = set()
    if RESULTS.exists():
        with RESULTS.open(newline="") as file:
            for row in csv.DictReader(file):
                finished.add((row["a"], row["b"], float(row["x"]), int(row["seed"])))
    jobs = [job for job in pure + alloys if job not in finished]

    processes = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    context = multiprocessing.get_context("spawn")
    with (
        RESULTS.open("a", newline="") as file,
        ProcessPoolExecutor(processes, mp_context=context) as pool,
    ):
        table = csv.DictWriter(file, FIELDS)
        if not finished:
            table.writeheader()
        for future in as_completed([pool.submit(relax, job) for job in jobs]):
            table.writerow(future.result())
            file.flush()
```

The 196 relaxations (189 alloys and 7 pure metals) take about 20 s on the ten cores of an
Apple M5. Three details of the script matter more than they seem to:

- **A failed job writes a row and does not stop the run.** If MDAPY refuses a structure,
  or if a relaxation does not converge, the reason goes into the column `error` and the
  other jobs continue.
- **Each row is written as soon as it is ready.** If a time limit or a crash stops the
  script, run it again, and it computes only what is missing. One case needs your help: a
  job that kills its process, which no error of MDAPY does, ends the run with
  `BrokenProcessPool`. It would do so again each time until you take this job out.
- **The jobs are small.** A job consists of four numbers and strings and contains no
  system, so little data has to travel between processes. If a job has to carry a system,
  the system can be [pickled](../structures/changing.md#other-processes).

## One thread in each process

By default, MDAPY uses all the CPUs, and every process would start that many threads. Ten
processes on ten cores would then have a hundred threads, which compete for the cores. The
table shows the times for 100 relaxations of 108 atoms with this model:

| Processes | Threads of MDAPY | Threads of polars | Apple M5, 10 cores | Intel i5-12600K, 16 threads |
|---|---|---|---|---|
| 1 | 1 | 1 | 44.7 s | 67.7 s |
| 1 | all | all | 19.0 s | 61.5 s |
| 10 | all | all | **49.3 s** | **58.1 s** |
| 10 | 1 | all | 10.9 s | 9.8 s |
| 10 | 1 | 1 | 10.9 s | 9.5 s |

The energies agree in every row and on both machines to the 5 decimals that were compared.
Without a limit on the threads, ten processes take about as long as one process with a
single thread, and 4.5 to 6 times as long as ten processes with one thread each.

The threads of MDAPY cause the delay. After each piece of work, they keep checking for
more work for a moment. This is [the right behavior in one
process](../structures/parallelism.md#working-with-pytorch-and-lammps), but with many
processes they check while other threads wait for the core. The threads of polars cost no
time here, because they sleep in such small jobs. They still count as threads, so limit
them too, because a cluster may count them.

On the i5, one process with all 16 threads was hardly faster than one thread, because
another program kept one of the logical CPUs busy the whole time. In a second measurement
next to that program, the same process took 17.3 s with 12 threads and 69.1 s with all 16.
Threads that wait for each other lose the most when one of them has to share its core.
When other programs are running, leave a CPU free or set `MDAPY_NUM_THREADS`.

Other libraries in a job have their own settings. For the linear algebra of NumPy, these
are `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS`. For a PyTorch model, call
`torch.set_num_threads(1)` at the start of the job.

Set the environment variables at the very top of the script, as above, because polars
reads its variable only when it is first imported, and MDAPY also reads its own at import.

Use one process for each logical CPU, as the script does, even if two logical CPUs share a
core. On the i5, 200 relaxations ran at 7.5 times the speed of one process in 10
processes, and at 8 times in 16. Each process needs about 100 MB here.

## Start the processes with spawn

On Linux before Python 3.14, a `ProcessPoolExecutor` starts its processes with fork unless
you choose another method. This does not work with polars. A forked process inherits the
state of polars' threads but not the threads themselves. Once the parent has used them, as
`build_crystal` does, a worker that needs them waits forever without a message. MDAPY
warns in every forked process.

`spawn` starts each process afresh on every system. This costs one import, a fraction of a
second. Each new process imports the script itself, so put everything that starts the jobs
under `if __name__ == "__main__":`, and leave what every process needs, such as the model,
at the top. See [Parallelism](../structures/parallelism.md#many-processes).

## When many processes pay

Many processes pay off for small systems, because one such job is too short for threads to
share it well. For larger systems, the difference shrinks. On the M5, 10 relaxations of
4000 atoms took 37.3 s in ten processes and 40.7 s in one process with all its threads. On
the i5, they took 42.1 s and 46.2 s. From some thousands of atoms on, one process with all
its threads is nearly as fast and much simpler.

## Reading the results

The table is an ordinary CSV file. The energy of mixing compares an alloy with its pure
metals, and the three seeds show how much the random arrangement matters:

```python
import polars as pl

results = pl.read_csv("results.csv").filter(pl.col("error").is_null())
pure = results.filter(pl.col("a") == pl.col("b")).select("a", energy_a="energy")
x = pl.col("x")
mixing = pl.col("energy") - x * pl.col("energy_a") - (1 - x) * pl.col("energy_b")
alloys = (
    results.filter(pl.col("a") != pl.col("b"))
    .join(pure, on="a")
    .join(pure.rename({"a": "b", "energy_a": "energy_b"}), on="b")
    .with_columns(mixing=1000 * mixing)
    .group_by("a", "b", "x")
    .agg(
        mixing=pl.col("mixing").mean(),
        spread=pl.col("mixing").std(),
        lattice=pl.col("lattice").mean(),
    )
    .sort("mixing")
)
shown = alloys.head(5).with_columns(pl.col("mixing", "spread").round(1))
print(shown.with_columns(pl.col("lattice").round(3)))
```

```text
shape: (5, 6)
┌─────┬─────┬──────┬────────┬────────┬─────────┐
│ a   ┆ b   ┆ x    ┆ mixing ┆ spread ┆ lattice │
│ --- ┆ --- ┆ ---  ┆ ---    ┆ ---    ┆ ---     │
│ str ┆ str ┆ f64  ┆ f64    ┆ f64    ┆ f64     │
╞═════╪═════╪══════╪════════╪════════╪═════════╡
│ Pt  ┆ Al  ┆ 0.5  ┆ -748.8 ┆ 10.6   ┆ 3.946   │
│ Pd  ┆ Al  ┆ 0.5  ┆ -655.9 ┆ 7.1    ┆ 3.927   │
│ Pt  ┆ Al  ┆ 0.75 ┆ -561.1 ┆ 4.7    ┆ 3.941   │
│ Pd  ┆ Al  ┆ 0.75 ┆ -533.1 ┆ 6.5    ┆ 3.921   │
│ Pt  ┆ Al  ┆ 0.25 ┆ -473.6 ┆ 4.4    ┆ 3.962   │
└─────┴─────┴──────┴────────┴────────┴─────────┘
```

The energies are in meV per atom, the lattice constants in Å. These are random alloys on
fcc sites, not the ordered compounds that such elements form. A large negative energy
shows that the elements bind strongly, but it does not say which phase appears.

This figure compares all 21 alloys with equal parts of both elements:

```python
from mdapy.visualization import plot

equal = alloys.filter(pl.col("x") == 0.5).sort("mixing", descending=True)
names = [f"{a}–{b}" for a, b in equal.select("a", "b").iter_rows()]
with plot.style():
    fig, ax = plot.figure("single", 95.0)
    ax.barh(names, equal["mixing"], color="#55534e", height=0.62)
    ax.axvline(0.0, color="#1c1b19", linewidth=0.8)
    ax.set_xlabel("Energy of mixing (meV/atom)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#deddd9", linewidth=0.6)
    ax.set_axisbelow(True)
    plot.save(fig, "images/high_throughput", formats=("png",))
```

![The energy of mixing of 21 alloys](images/high_throughput.png)

*The energy of mixing of the fcc alloys with equal parts. Each value is the mean over
three random arrangements of 108 atoms.*

## The costly step for the few

The first step took a fraction of a second for each alloy, so it could cover all of them.
Elastic constants cost more, and they matter only for the promising alloys, so the script
computes them for the five best. Five alloys are few enough to run one after another in
this process, on all its threads:

```python
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import MIRAP
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

potential = MIRAP("mirap-s-unep16.txt.xz")
rows = []
for a, b, x, lattice in alloys.head(5).select("a", "b", "x", "lattice").iter_rows():
    sites = build_crystal("fcc", lattice, repeat=(3, 3, 3))
    system = random_alloy(sites, {a: x, b: 1 - x}, seed=1)
    relaxed = minimize(system, potential, cell="full", max_stress=1e-4).system
    elastic = elastic_constants(relaxed, potential)
    rows.append(
        {
            "a": a,
            "b": b,
            "x": x,
            "bulk": round(elastic.bulk_modulus(), 1),
            "shear": round(elastic.shear_modulus("voigt"), 1),
        }
    )
print(pl.DataFrame(rows))
```

```text
shape: (5, 5)
┌─────┬─────┬──────┬───────┬───────┐
│ a   ┆ b   ┆ x    ┆ bulk  ┆ shear │
│ --- ┆ --- ┆ ---  ┆ ---   ┆ ---   │
│ str ┆ str ┆ f64  ┆ f64   ┆ f64   │
╞═════╪═════╪══════╪═══════╪═══════╡
│ Pt  ┆ Al  ┆ 0.5  ┆ 127.1 ┆ 36.5  │
│ Pd  ┆ Al  ┆ 0.5  ┆ 123.2 ┆ 40.5  │
│ Pt  ┆ Al  ┆ 0.75 ┆ 206.1 ┆ 50.3  │
│ Pd  ┆ Al  ┆ 0.75 ┆ 150.9 ┆ 47.4  │
│ Pt  ┆ Al  ┆ 0.25 ┆ 105.3 ┆ 33.7  │
└─────┴─────┴──────┴───────┴───────┘
```

The moduli are in GPa. Drawn side by side, they show how the candidates differ:

```python
moduli = pl.DataFrame(rows)
names = [
    f"{a}$_{{{x:g}}}${b}$_{{{1 - x:g}}}$"
    for a, b, x in moduli.select("a", "b", "x").iter_rows()
]
with plot.style():
    fig, axes = plot.figure("double", 60.0, ncols=2, sharey=True)
    for ax, column, label in zip(
        axes, ("bulk", "shear"), ("Bulk modulus (GPa)", "Shear modulus (GPa)")
    ):
        bars = ax.barh(names, moduli[column], color="#55534e", height=0.62)
        ax.bar_label(bars, fmt="%.0f", padding=3)
        ax.set_xlabel(label)
        ax.margins(x=0.12)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#deddd9", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    plot.save(fig, "images/high_throughput_elastic", formats=("png",))
```

![The moduli of the five candidates](images/high_throughput_elastic.png)

*The bulk and shear moduli of the five alloys with the lowest energy of mixing, in the
order of the table. Each alloy is one relaxed random arrangement of 108 atoms.*

A real screening goes on in this way. Each step costs more than the one before and covers
fewer candidates, and the last step may be a first-principles calculation.

## On a cluster

The job script asks for the cores, and `screen.py` reads their number:

```bash
#!/bin/bash
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
python screen.py
```

A job that reaches its time limit loses only the structures that were in progress. Submit
it again, and it continues from `results.csv`. If you need more than one node, or a record
of how each number was computed, use a workflow manager such as
[AiiDA](https://www.aiida.net) or [jobflow](https://github.com/materialsproject/jobflow),
which can run functions like `relax` as jobs.

## See also

- [Parallelism](../structures/parallelism.md).
- [Random alloys](../structures/build/alloys.md) and [Energy
  minimization](../simulation/minimize.md).
- [Elastic constants](../properties/elastic-constants.md) and
  [MIRAP](../simulation/potentials/mirap.md).

Next: [Sharing neighbor lists](neighbor-lists.md).
