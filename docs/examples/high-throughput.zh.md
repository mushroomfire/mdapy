# 多进程筛选合金

有些问题需要的不是一个大体系，而是许多小体系，例如几百种合金，每种单独弛豫。这种工作方式叫做高通量计算。程序构建结构，计算全部结构，并把每个结果写入一张表，因此不必有人逐个查看结构。先做廉价的检验，只有通过检验的少数候选才进行昂贵的计算。

本页筛选七种 fcc 金属的二元合金。它弛豫 189 个随机合金，把它们的能量与纯金属的能量比较，并计算混合能最低的五种合金的弹性常数。

!!! note "请引用模型和数据"

    16 种金属及其合金的 MIRAP 模型是用 [mirap](https://github.com/mushroomfire/mirap) 在 [Song 等 (2024)](../reference/references.md#song2024) 的数据上训练的。使用时，请引用该论文，并按 [mirap 的 README](https://github.com/mushroomfire/mirap#citation) 的要求引用 MIRAP。

<!-- files: high-throughput -->

把模型 [`mirap-s-unep16.txt.xz`](high-throughput/mirap-s-unep16.txt.xz) 下载到工作目录。它是 16 种金属的 MIRAP 模型中最快的一个，来自 [MIRAP_models](https://github.com/mushroomfire/MIRAP_models) 的发布页面。

## 脚本 { #the-script }

将下面的脚本保存为 `screen.py`，用 `python screen.py` 运行。每个结构是一个任务，每个进程每次在一个核心上计算一个任务。每个结果成为 `results.csv` 中的一行：

<!-- script: screen.py -->
```python
import os

# 导入各个库之前，让每个进程中每个库只用一个线程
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

POTENTIAL = MIRAP("mirap-s-unep16.txt.xz")  # 每个进程启动时读取一次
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

196 次弛豫（189 个合金和 7 种纯金属）在 Apple M5 的十个核心上约需 20 s。脚本中有三个细节比看上去更重要：

- **失败的任务写出一行，不会中止运行。** 如果 MDAPY 拒绝某个结构，或者弛豫不收敛，原因就写入 `error` 列，其他任务继续。
- **每一行一得到就写出。** 如果脚本因时间限制或崩溃而停止，再运行一次，它只计算缺少的部分。只有一种情况需要自己处理：如果某个任务使它的进程被杀死（MDAPY 的错误都不会这样），运行就以 `BrokenProcessPool` 结束。在剔除这个任务之前，每次运行都会如此。
- **任务很小。** 一个任务由四个数字和字符串组成，不包含体系，因此进程之间只需传递很少的数据。如果任务必须携带体系，体系可以[用 pickle 序列化](../structures/changing.md#other-processes)。

## 每个进程一个线程 { #one-thread-in-each-process }

MDAPY 默认使用全部 CPU，每个进程都会启动同样多的线程。这样，十个核心上的十个进程就有一百个线程，它们争抢核心。下表是用这个模型做 100 次 108 个原子的弛豫所用的时间：

| 进程数 | MDAPY 线程数 | polars 线程数 | Apple M5，10 核 | Intel i5-12600K，16 线程 |
|---|---|---|---|---|
| 1 | 1 | 1 | 44.7 s | 67.7 s |
| 1 | 全部 | 全部 | 19.0 s | 61.5 s |
| 10 | 全部 | 全部 | **49.3 s** | **58.1 s** |
| 10 | 1 | 全部 | 10.9 s | 9.8 s |
| 10 | 1 | 1 | 10.9 s | 9.5 s |

在比较的 5 位小数内，各行和两台机器上的能量都一致。不限制线程数时，十个进程所用的时间与只有一个线程的单个进程差不多，是十个单线程进程所用时间的 4.5 到 6 倍。

延误来自 MDAPY 的线程。每完成一块工作后，它们会继续查看一小会儿是否有新的工作。[在单个进程中这样做是对的](../structures/parallelism.md#working-with-pytorch-and-lammps)，但在多个进程中，它们查看时，别的线程正在等待核心。polars 的线程在这里不耗费时间，因为在这样小的任务中它们处于休眠。但它们仍然算作线程，集群可能会统计它们，所以也要限制。

在 i5 上，使用全部 16 个线程的单个进程几乎不比单线程快，因为另一个程序一直占用着一个逻辑 CPU。在该程序同时运行的情况下再次测量，同一个进程用 12 个线程需要 17.3 s，用全部 16 个线程需要 69.1 s。对于相互等待的线程，其中一个不得不与别的程序共用核心时，损失最大。有其他程序运行时，请留出一个 CPU，或设置 `MDAPY_NUM_THREADS`。

任务中的其他库有各自的设置。对 NumPy 的线性代数，是 `OPENBLAS_NUM_THREADS` 和 `OMP_NUM_THREADS`。对 PyTorch 模型，请在任务开始时调用 `torch.set_num_threads(1)`。

像上面那样，在脚本的最前面设置环境变量，因为 polars 只在第一次导入时读取它的变量，MDAPY 也在导入时读取自己的变量。

像脚本中那样，每个逻辑 CPU 使用一个进程，即使两个逻辑 CPU 共用一个核心也是如此。在 i5 上，做 200 次弛豫时，10 个进程的速度是一个进程的 7.5 倍，16 个进程是 8 倍。这里每个进程约需 100 MB 内存。

## 用 spawn 启动进程 { #start-the-processes-with-spawn }

在 Python 3.14 之前的 Linux 上，如果不选择其他方式，`ProcessPoolExecutor` 用 fork 启动进程。这种方式不能与 polars 一起使用。fork 得到的进程继承了 polars 线程的状态，但没有继承线程本身。一旦父进程用过这些线程（`build_crystal` 就会用到），需要它们的工作进程就会永远等待，而且没有任何提示。MDAPY 在每个 fork 得到的进程中给出警告。

`spawn` 在每种系统上都从头启动每个进程，代价是一次导入，不到一秒。每个新进程都会导入脚本本身，因此启动任务的内容都要放在 `if __name__ == "__main__":` 之下，而每个进程都需要的内容（例如模型）留在脚本开头。见[并行](../structures/parallelism.md#many-processes)。

## 多进程何时划算 { #when-many-processes-pay }

对小体系，多进程是划算的，因为单个任务太短，线程难以很好地分担。体系越大，差别越小。在 M5 上，10 次 4000 个原子的弛豫用十个进程需要 37.3 s，用一个使用全部线程的进程需要 40.7 s。在 i5 上，分别需要 42.1 s 和 46.2 s。从几千个原子起，使用全部线程的单个进程几乎一样快，而且简单得多。

## 读取结果 { #reading-the-results }

结果表是普通的 CSV 文件。混合能把合金与组成它的纯金属比较，三个种子显示随机排布的影响有多大：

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

能量的单位是 meV/atom，晶格常数的单位是 Å。这些是 fcc 格点上的随机合金，而不是这些元素形成的有序化合物。很大的负能量表明元素之间结合很强，但不能说明会出现哪种相。

下图比较了两种元素各占一半的全部 21 种合金：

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

![21 种合金的混合能](images/high_throughput.png)

*两种元素各占一半的 fcc 合金的混合能。每个值是 108 个原子的三种随机排布的平均。*

## 只对少数候选做代价高的计算 { #the-costly-step-for-the-few }

第一步对每个合金只用不到一秒，因此可以覆盖全部合金。弹性常数的计算更昂贵，而且只对有希望的合金有意义，因此脚本只对最好的五种计算。五种合金很少，可以在这个进程中用它的全部线程逐个计算：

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

模量的单位是 GPa。把它们并排画出，可以看出各候选之间的差别：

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

![五个候选的模量](images/high_throughput_elastic.png)

*混合能最低的五种合金的体积模量和剪切模量，顺序与表中相同。每种合金是 108 个原子的一种随机排布，已弛豫。*

真正的筛选就这样继续下去。每一步都比前一步昂贵，覆盖的候选也更少，最后一步可能是第一性原理计算。

## 在集群上 { #on-a-cluster }

作业脚本申请核心，`screen.py` 读取核心的数目：

```bash
#!/bin/bash
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
python screen.py
```

达到时间限制的作业只损失正在计算的结构。再次提交后，它从 `results.csv` 继续。如果需要不止一个节点，或者需要记录每个数值是怎样算出来的，请使用 [AiiDA](https://www.aiida.net) 或 [jobflow](https://github.com/materialsproject/jobflow) 等工作流管理器，它们可以把 `relax` 这样的函数作为作业运行。

## 另见 { #see-also }

- [并行](../structures/parallelism.md)。
- [随机合金](../structures/build/alloys.md)和[能量最小化](../simulation/minimize.md)。
- [弹性常数](../properties/elastic-constants.md)和 [MIRAP](../simulation/potentials/mirap.md)。

下一篇：[共享近邻列表](neighbor-lists.md)。

<!-- translated from 424f861a6837 -->
