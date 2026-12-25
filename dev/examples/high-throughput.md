# Screening alloys in many processes

Some questions need no large system, but many small ones: hundreds of
alloys, each relaxed by itself. Working this way is called high-throughput
computing. A program makes the structures and computes them all, nobody looks
at each one, every result goes into a table, and the costly calculations are
spent only on the few candidates that pass a cheap test first.

This page screens the binary alloys of seven fcc metals: it relaxes 189 random
alloys, compares their energies with the pure metals, and computes elastic
constants of the five with the lowest energy of mixing.

!!! note "Cite the model and the data"

    The MIRAP models for 16 metals and their alloys were trained with
    [mirap](https://github.com/mushroomfire/mirap) on the data of
    [Song et al. (2024)](../reference/references.md#song2024). Cite that paper and
    MIRAP, as [mirap's README](https://github.com/mushroomfire/mirap#citation) asks,
    when you use them.

<!-- files: high-throughput -->

Download the model [`mirap-s-unep16.txt.xz`](high-throughput/mirap-s-unep16.txt.xz),
the fastest of the MIRAP models of the 16 metals, from the releases of
[MIRAP_models](https://github.com/mushroomfire/MIRAP_models), into the working
directory.

## The script

Save this as `screen.py` and run it with `python screen.py`. Each structure is
one job, each process computes one job at a time on one core, and each result
is one row of `results.csv`:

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

The 196 relaxations take about 20 s on the ten cores of an Apple M5. Three things
in it matter more than they seem to:

- **A failed job gives a row, not an end.** A structure that MDAPY refuses or
  that does not converge writes its reason in `error`, and the others go on.
- **Each row is written as soon as it is ready.** Run the script again after
  it was stopped, by a time limit or by a crash, and it computes only what is
  missing. A job that kills its process, which no error of MDAPY does, ends the
  run with `BrokenProcessPool`, and would do so again until it is taken out.
- **The jobs are small.** A job holds four numbers and strings, not a system,
  so little has to travel between processes. Systems can be
  [pickled](../structures/changing.md#other-processes) when a job has to carry one.

## One thread in each process

MDAPY uses all the CPUs by default, and every process would start as many
threads: ten processes on ten cores make a hundred threads, which take the
cores from each other. For 100 relaxations of 108 atoms with this model:

| Processes | Threads of MDAPY | Threads of polars | Apple M5, 10 cores | Intel i5-12600K, 16 threads |
|---|---|---|---|---|
| 1 | 1 | 1 | 44.7 s | 67.7 s |
| 1 | all | all | 19.0 s | 61.5 s |
| 10 | all | all | **49.3 s** | **58.1 s** |
| 10 | 1 | all | 10.9 s | 9.8 s |
| 10 | 1 | 1 | 10.9 s | 9.5 s |

The energies are the same in every row and on both machines, down to the
5 decimals compared. Without a limit the ten processes are no faster than a
single thread, and four to six times slower than they could be. The
threads of MDAPY do the harm: after each piece of work they keep checking for more for a moment,
[as they should in one process](../structures/parallelism.md#working-with-pytorch-and-lammps),
and in many processes they check while others wait for the core. Those of polars
cost no time here, as they sleep in such small jobs, but they are still threads:
limit them too, because a cluster may count them.

On the i5, one process with all 16 threads was hardly faster than one thread:
another program kept one of its logical CPUs busy throughout. Measured again beside
it, the same process took 17.3 s with 12 threads and 69.1 s with all 16. Threads that
wait for each other lose most when one of them shares its core, so leave a CPU free, or
set `MDAPY_NUM_THREADS`, where other programs run.

Other libraries in a job have their own settings: `OPENBLAS_NUM_THREADS` and
`OMP_NUM_THREADS` for NumPy's linear algebra and `torch.set_num_threads(1)` for a
PyTorch model, called at the start of the job.

Set the environment at the very top of the script, as above: polars reads
its variable only when it is first imported, and MDAPY reads its own at import.

Use one process for each logical CPU, as the script does, also where they share
a core: on the i5, 200 relaxations ran 7.5 times faster in 10 processes than in
one, and 8 times faster in 16. A process holds about 100 MB here.

## Start the processes with spawn

On Linux before Python 3.14, a `ProcessPoolExecutor` starts its processes with
fork unless told otherwise. This is a limit of polars: a forked process inherits
the state of its threads, but not the threads, so once the parent has used them, as
`build_crystal` does, a worker that needs them waits forever, without a message.
MDAPY warns in every forked process. `spawn` starts
each process afresh, on every system, and costs an import of a fraction of a
second. Each process then imports the script itself, so everything that runs the
jobs goes under `if __name__ == "__main__":`, and what every process needs, like
the model, stays at the top. See [Parallelism](../structures/parallelism.md#many-processes).

## When many processes pay

Processes pay for small systems, because each job is too short for threads to
share it well. For larger ones the difference shrinks: 10 relaxations of 4000
atoms took 37.3 s in ten processes and 40.7 s in one process with all its threads
on the M5, and 42.1 s and 46.2 s on the i5. From some thousands of atoms on, one
process using all its threads is nearly as fast and much simpler.

## Reading the results

The table is an ordinary file. The energy of mixing compares an alloy with the
pure metals, and the three seeds tell how much the random arrangement matters:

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

The energies are in meV per atom, the lattice constants in Å. These are random
alloys on fcc sites, not the ordered compounds such elements form: a large
negative energy tells that they bind strongly, not which phase appears. The alloys
of equal parts show the whole screen in one figure:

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

*The energy of mixing of the fcc alloys of equal parts, each the mean of three
random arrangements of 108 atoms.*

## The costly step for the few

The first step cost a fraction of a second for each alloy, so it could look at
all of them. Elastic constants cost more and answer a narrower question, so
only the five best get them. These are few enough to run one after another in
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

The moduli are in GPa, and side by side they separate the candidates:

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

*The bulk and shear moduli of the five alloys with the lowest energy of mixing, in the order
of the table: each a random arrangement of 108 atoms, relaxed.*

A real screen goes on like this, step by step: each one costs more than the last and looks
at fewer candidates, and the last of them may be a first-principles calculation.

## On a cluster

A job asks for the cores, and the script reads their number:

```bash
#!/bin/bash
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
python screen.py
```

A job that hits its time limit loses nothing but the structures in progress:
submit it again and it goes on from `results.csv`. For work beyond one node, or
for a record of how each number was made, workflow managers such as
[AiiDA](https://www.aiida.net) and [jobflow](https://github.com/materialsproject/jobflow)
run functions like `relax` as their jobs.

## See also

- [Parallelism](../structures/parallelism.md).
- [Random alloys](../structures/build/alloys.md) and
  [Energy minimization](../simulation/minimize.md).
- [Elastic constants](../properties/elastic-constants.md) and
  [MIRAP](../simulation/potentials/mirap.md).

Next: [Sharing neighbor lists](neighbor-lists.md).
