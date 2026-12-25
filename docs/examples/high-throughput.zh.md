# 多进程筛选合金

有些问题不需要大体系，而是需要许多小体系：几百种合金，每种各自弛豫。这种做法叫高通量计算。程序生成结构并全部计算，没有人逐个查看，每个结果都进入一张表，昂贵的计算只花在先通过廉价检验的少数候选上。

本页筛选七种 fcc 金属的二元合金：弛豫 189 种随机合金，把它们的能量与纯金属比较，再计算混合能最低的五种合金的弹性常数。

!!! note "请引用模型和数据"

    16 种金属及其合金的 MIRAP 模型是用 [mirap](https://github.com/mushroomfire/mirap) 在 [Song et al. (2024)](../reference/references.md#song2024) 的数据上训练的。使用时请按 [mirap 的 README](https://github.com/mushroomfire/mirap#citation) 的要求引用该论文和 MIRAP。

<!-- files: high-throughput -->

从 [MIRAP_models](https://github.com/mushroomfire/MIRAP_models) 的 releases 下载 16 种金属的 MIRAP 模型中最快的 [`mirap-s-unep16.txt.xz`](high-throughput/mirap-s-unep16.txt.xz) 到工作目录。

## 脚本 { #the-script }

将下面的内容保存为 `screen.py`，用 `python screen.py` 运行。每个结构是一个任务，每个进程每次用一个核心计算一个任务，每个结果是 `results.csv` 中的一行：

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

196 次弛豫在 Apple M5 的十个核心上约需 20 s。脚本中有三点比看上去重要：

- **失败的任务得到一行，而不是终止。** MDAPY 拒绝的结构或不收敛的结构在 `error` 中写下原因，其他任务继续。
- **每一行一就绪就写出。** 被时间限制或崩溃中断后重新运行脚本，它只计算缺少的部分。会杀死进程的任务（MDAPY 的任何错误都不会如此）会使运行以 `BrokenProcessPool` 结束，而且在把它剔除之前每次都会如此。
- **任务很小。** 一个任务保存四个数字和字符串，而不是一个体系，因此进程间传递的内容很少。当任务需要携带体系时，体系可以[被 pickle 序列化](../structures/changing.md#other-processes)。

## 每个进程一个线程 { #one-thread-in-each-process }

MDAPY 默认使用全部 CPU，每个进程都会启动同样多的线程：十个核心上的十个进程就有一百个线程，彼此争抢核心。用这个模型对 108 个原子做 100 次弛豫：

| 进程数 | MDAPY 线程数 | polars 线程数 | Apple M5，10 核 | Intel i5-12600K，16 线程 |
|---|---|---|---|---|
| 1 | 1 | 1 | 44.7 s | 67.7 s |
| 1 | 全部 | 全部 | 19.0 s | 61.5 s |
| 10 | 全部 | 全部 | **49.3 s** | **58.1 s** |
| 10 | 1 | 全部 | 10.9 s | 9.8 s |
| 10 | 1 | 1 | 10.9 s | 9.5 s |

各行、两台机器上的能量相同，比较到 5 位小数一致。不加限制时，十个进程并不比单线程快，比它本可达到的速度慢四到六倍。造成损害的是 MDAPY 的线程：每做完一块工作后，它们会继续查找新工作片刻，[在单进程中本该如此](../structures/parallelism.md#working-with-pytorch-and-lammps)，但在多进程中，它们查找的时候别的线程在等核心。这里 polars 的线程不耗费时间，因为在这样小的任务里它们处于休眠，但它们仍然是线程：也要加以限制，因为集群可能会把它们计数。

在 i5 上，一个进程用全部 16 线程几乎不比单线程快：另一个程序始终占着它的一个逻辑 CPU。在该程序运行的同时重新测量，同一进程用 12 线程需 17.3 s，用全部 16 线程需 69.1 s。相互等待的线程在其中一个与别的程序共享核心时损失最大，因此在有其他程序运行的地方，要空出一个 CPU，或设置 `MDAPY_NUM_THREADS`。

任务中的其他库有各自的设置：NumPy 线性代数用 `OPENBLAS_NUM_THREADS` 和 `OMP_NUM_THREADS`，PyTorch 模型用在任务开始时调用的 `torch.set_num_threads(1)`。

像上面那样，在脚本最开头设置环境变量：polars 只在首次导入时读取它的变量，MDAPY 在导入时读取它自己的变量。

像脚本那样，每个逻辑 CPU 用一个进程，即使它们共享物理核心：在 i5 上，200 次弛豫在 10 个进程中比 1 个进程快 7.5 倍，在 16 个进程中快 8 倍。这里一个进程约占 100 MB。

## 用 spawn 启动进程 { #start-the-processes-with-spawn }

在 Python 3.14 之前的 Linux 上，除非另行指定，`ProcessPoolExecutor` 用 fork 启动进程。这是 polars 的限制：fork 出的进程继承线程的状态，但不继承线程本身，因此一旦父进程用过这些线程（例如 `build_crystal` 就会用），需要它们的工作进程会永远等待，且没有任何提示。MDAPY 在每个 fork 出的进程中给出警告。`spawn` 在任何系统上都全新启动每个进程，代价是不到一秒的导入时间。此时每个进程会自己导入脚本，因此运行任务的所有代码放在 `if __name__ == "__main__":` 之下，而每个进程需要的内容（如模型）留在顶层。见[并行](../structures/parallelism.md#many-processes)。

## 多进程何时划算 { #when-many-processes-pay }

多进程适合小体系，因为每个任务太短，线程难以很好地分担。对较大的体系差别缩小：4000 个原子的 10 次弛豫，在 M5 上十个进程用 37.3 s，单进程用全部线程用 40.7 s；在 i5 上分别为 42.1 s 和 46.2 s。从几千个原子起，一个进程用全部线程几乎一样快，而且简单得多。

## 读取结果 { #reading-the-results }

这张表是普通文件。混合能是把合金与纯金属作比较，三个种子则反映随机排布的影响有多大：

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

能量单位为 meV/原子，晶格常数单位为 Å。这些是 fcc 格点上的随机合金，不是这些元素会形成的有序化合物：很大的负能量说明它们结合很强，但并不说明会出现哪种相。等比例合金的结果用一张图就能展示整个筛选：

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

*等比例 fcc 合金的混合能，每个是 108 个原子的三种随机排布的平均值。*

## 对少数候选做昂贵的一步 { #the-costly-step-for-the-few }

第一步每种合金只花不到一秒，因此可以考察全部合金。弹性常数代价更高，回答的问题更窄，因此只有最好的五种计算它。它们足够少，可以在本进程中用全部线程依次运行：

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

模量单位为 GPa，并排比较即可区分各个候选：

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

*混合能最低的五种合金的体积模量和剪切模量，按上表顺序排列：每个是弛豫后的 108 个原子的一种随机排布。*

真正的筛选就这样一步步进行下去：每一步比上一步代价更高，考察的候选更少，最后一步可能是第一性原理计算。

## 在集群上 { #on-a-cluster }

作业申请若干核心，脚本读取其数目：

```bash
#!/bin/bash
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
python screen.py
```

达到时间限制的作业只丢失正在处理的结构：重新提交，它从 `results.csv` 处继续。超出单节点的工作，或需要记录每个数值是如何得到的，可以用 [AiiDA](https://www.aiida.net) 和 [jobflow](https://github.com/materialsproject/jobflow) 这类工作流管理器把 `relax` 这样的函数作为它们的任务来运行。

## 另见 { #see-also }

- [并行](../structures/parallelism.md)。
- [随机合金](../structures/build/alloys.md)和[能量最小化](../simulation/minimize.md)。
- [弹性常数](../properties/elastic-constants.md)和 [MIRAP](../simulation/potentials/mirap.md)。

下一篇：[共享近邻列表](neighbor-lists.md)。

<!-- translated from dc607a02e6a7 -->
