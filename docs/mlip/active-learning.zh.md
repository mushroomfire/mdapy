# 主动学习 { #active-learning }

`ActiveLearning` 分轮改进一个 [MIRAP](../simulation/potentials/mirap.md) 势函数：它标注构型，用 [`train_mirap`](training.md) 在 NVIDIA GPU 上训练模型，用该模型运行分子动力学，再标注这些运行中的构型。它接收一个脚本中本来就要写的几个函数，可在本进程中执行，也可作为集群作业执行，并能从中断处继续。不需要其他程序；[mirap](#training-with-mirap) 可以代替它做训练。只生成一次、不需要模型的训练集，见[生成结构](generation.md)；从已有构型中挑选，见[挑选构型](selection.md)。

一个铝的势函数，标签来自 MDAPY 的 [DFT](../dft/dft.md)：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT, MIRAP
from mdapy.mlip import ActiveLearning, generate_structures
from mdapy.simulation import MolecularDynamics

box = build_crystal("fcc", 4.04, elements="Al", repeat=3)  # 108 个原子


def label():  # 计算标签的对象
    return DFT(600.0, pseudopotentials={"Al": "Al.upf"}, kspacing=0.15)


def explore(model, start):  # 用模型运行得到的构型
    state = start.info
    with MolecularDynamics(start, MIRAP(model, device="cuda"), timestep=0.002) as md:
        md.velocities(state["temperature"], seed=state["seed"])
        yield from md.iterate(
            50_000,
            save_every=500,
            ensemble="npt",
            temperature=state["temperature"],
            pressure=0.0,
        )


loop = ActiveLearning(
    "al",  # 保存一切内容的文件夹
    initial=lambda: (
        generate_structures("Al", 200, volume=(8.3, 33.2), seed=0).structures
    ),
    starts=[box.with_info(temperature=t) for t in (300, 600, 900, 1500)],
    explore=explore,
    label=label,
    train={"model": {"preset": "M", "mole_experts": False}},
)
loop.run()
print(loop.table)  # 每一轮的误差
potential = MIRAP(loop.model())  # 最后一个模型
```

`train` 保存 `train_mirap` 的 [`settings`](training.md#an-input-file-of-mirap)：包含 `"model"` 和 `"train"` 两个表的 dict，或含有它们的 TOML 文件，如 `mirap train` 的输入文件。不给时循环用默认值训练 M 档。单一元素或少数几种元素时把 `mole_experts` 设为 `False`：否则 MIRAP 的每一档都有 8 个面向不同成分的专家。`train_mirap` 接收的其他内容也放在这里：

<!-- skip-test -->
```python
train = {
    "model": {
        "preset": "M",  # 有 "model" 表时必须给出
        "cutoff_radial": 6.0,
        "cutoff_angular": 5.0,
        "mole_experts": False,
    },
    "train": {"valid_ratio": 0.1, "batch_size": 16, "stage2_start": 0.67},
}
```

训练集和 epoch 数由循环决定。除非 `valid_ratio` 或 `valid_xyz` 另有规定，留出十分之一的构型用于验证误差。

## 一轮做什么 { #what-a-round-does }

1. **标注。** `label` 给出一个计算器，计算每个新构型的能量、力和维里。失败的标注（如自洽场不收敛）被略去并计数；对磁性晶胞请给计算器 [`rescue=True`](../dft/scf.md#rescuing-a-field)。
2. **训练。** 用所有已标注构型训练新模型，每一轮的优化器 `steps` 数相同：`epochs` 由未留出的构型数得出。
3. **探索。** `explore` 从 `starts` 的每一个出发运行。当两个原子比 `closest` 允许的更近、原子温度高于 `hottest`、每原子体积超出起始值一半到两倍的范围，或 MDAPY 抛出错误（如力不是有限值）时，运行提前结束并计为损坏。此前的构型保留。构型在保存时检查：两个保存帧之间出的问题在第二个帧处才看到。冲击或激光加热的物质请提高 `hottest`。要因其他原因结束运行，让 `explore` 返回即可。
4. **挑选。** 从这些构型中随机抽取至多 `labels` 个。用 [mirap](#training-with-mirap) 时，可按外推等级挑选其中一部分。
5. **测量。** 标注挑出的构型，模型在它们（它没有训练过的）上的误差进入[误差表](#the-table)。它们加入下一轮的训练集。

当连续两轮中随机构型上的误差加其标准误差都在 `target` 以内且其间没有运行损坏时；当没有新构型时；或达到 `rounds` 轮后，循环结束，并说明是哪一种。用更大的 `rounds` 或另一个 `target` 再次运行，同一脚本会继续。

最初的构型很重要：只用少量构型训练的模型可能使原子在整个运行中停留在错误状态，距离和温度却看似正常，而这样的构型会被标注。给 `initial` 提供几百个覆盖运行中体积和无序程度的构型，并在第一轮后查看 `chosen.csv` 和新标签中最大的力。

## 在集群上 { #on-a-cluster }

给 `slurm=` 时每一步都变成作业，脚本进程只提交并等待它们。带测试集、自由原子能量和目标：

<!-- skip-test -->
```python
import numpy as np

from mdapy.mlip import Slurm, perturb


def cells(seed):  # 体积为 85 % 到 120 % 的 fcc，以及生成的晶胞
    fcc, frames = build_crystal("fcc", 4.04, elements="Al", repeat=2), []
    for k, v in enumerate(np.linspace(0.85, 1.20, 15)):
        cell = fcc.with_box(fcc.box.matrix * v ** (1 / 3), scale_positions=True)
        frames += perturb(cell, 10, displacement=0.1, strain=0.03, seed=100 * seed + k)
    made = generate_structures("Al", 200, volume=(8.3, 33.2), seed=seed)
    return [*frames, *made.structures]


loop = ActiveLearning(
    "al",
    initial=lambda: cells(0),
    test=lambda: cells(1)[::4],
    starts=[box.with_info(temperature=t) for t in (300, 600, 900, 1500)],
    explore=explore,
    label=label,
    train={"model": {"preset": "M", "mole_experts": False}},
    atom_energies={"Al": -59.64},  # 自由原子的能量，用相同的赝势
    target={"energy": 0.003, "forces": 0.05},  # eV 每原子，eV/Å
    slurm=Slurm(explore="gpu.sh", label="gpu.sh", train="gpu.sh", tasks=4),
)
loop.run()
print(loop.table)
```

`gpu.sh` 是为你的集群写的作业脚本，其中在工作应放置处有一行 `{command}`。运行、标注和训练可以各用一个脚本：

```bash
#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4 --mem=30G --time=04:00:00
source /path/to/envs/mdapy/bin/activate
{command}
```

在能用 `sbatch` 的地方、在其文件所在文件夹中启动脚本，并让它一直运行，如在 `tmux` 中，或在一个 CPU 上的长作业中。它每隔 `poll` 秒查询 `squeue`；除了由它自己计算每一轮的误差外，它既不需要 GPU，也不怎么占 CPU。它可以随时被终止并重新启动。

- **每个作业都会重新运行这个脚本**，一直到 `run()`，它执行作业的那一部分并在那里结束进程。`run()` 之上的内容在每个作业中都执行：耗时计算要放在只运行一次的 `initial` 和 `test` 里面。`run()` 之后的内容（如 `print(loop.table)`）在作业中不会到达。
- `tasks` 个作业以一个作业数组分担一轮的标注或运行。结果一得到就保存，所以到达时间限制的作业只丢掉它正在做的那部分。作业因时间限制、节点故障或抢占而未完成的部分，进入下一个作业。
- 一次训练是一个用一块 GPU 的作业。它在下一个作业中从每个 epoch 后写出的检查点继续，因此时间限制可以短于训练，但不能短于一个 epoch。
- 作业的时间限制应远大于一次运行和一次标注的时间：两者在下一个作业中都从头开始，三次之后被[放弃](#errors)，而运行在结束前不给出任何构型。
- 循环只看它自己命名的作业（`mdapy-` 加其文件夹的一个数字），且不取消任何作业。要停止循环，结束进程并用 `scancel` 取消它的作业。
- 当进程不能存活数天时，从一个短作业或 `cron` 中调用 `loop.step()` 代替 `run()`：它收取作业已完成的内容、提交下一批并返回。

### 铝的各轮 { #the-rounds-of-aluminium }

这个脚本（训练部分除外，训练用 [mirap](#training-with-mirap) 且 `max_grade=10`）三轮后达到目标，含排队等待共 10 小时。中途它被终止两次后重新启动，第二次设 `labels=20`，以减少最后一轮的花费：

| 轮 | 训练构型 | 新标签 | 能量，随机（meV 每原子） | 力，随机（eV/Å） | 力，1500 K（eV/Å） |
|---:|---:|---:|---:|---:|---:|
| 0 | 350 | 60 | 2.4 ± 0.6 | 0.051 ± 0.019 | 0.089 |
| 1 | 410 | 60 | 0.7 ± 0.1 | 0.020 ± 0.006 | 0.042 |
| 2 | 470 | 20 | 0.5 ± 0.1 | 0.027 ± 0.008 | 0.038 |

没有标注失败，没有运行损坏或超过 `max_grade`。前 60 个标签使误差减小超过一半；其后 60 个变化很小。最后一轮全部随机构型的误差甚至上升了，尽管任何一个运行的误差上升都不超过 3 %：它的 20 个构型中恰有 9 个来自 1500 K 的液体（那里力最大），而上一轮 60 个中只有 8 个。

下图由循环的文件生成：

<!-- skip-test -->
```python
from pathlib import Path

import polars as pl

from mdapy.visualization import plot

temperature = pl.DataFrame({"run": [0, 1, 2, 3], "T": [300, 600, 900, 1500]})
colors = ["#86b6ef", "#2a78d6", "#104281"]  # 每轮一色，由浅到深
rms = (pl.col("force_rmse") ** 2).mean().sqrt()

with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    for k, file in enumerate(sorted(Path("al").glob("round-*/chosen.csv"))):
        frames = pl.read_csv(file).join(temperature, on="run")
        runs = frames.group_by("T").agg(rms).sort("T")
        left.plot(
            runs["T"], runs["force_rmse"], "o-", color=colors[k], label=f"round {k}"
        )
        right.plot(frames["grade"], frames["force_rmse"], "o", color=colors[k])
    left.set(xlabel="temperature of the run (K)", ylabel="force error (eV/Å)")
    right.set(xlabel="extrapolation grade", ylabel="force error of a frame (eV/Å)")
    left.set_ylim(0, None)
    right.set_ylim(0, None)
    left.legend()
    plot.save(fig, "images/active-learning", formats=("png",))
```

![三轮的力误差随运行温度和外推等级的变化](images/active-learning.png)

*左：各模型在其自身运行的随机构型上的力误差。右：同样的构型逐个画出。第 0 轮中液体构型位于等级 1 之上，误差最大；这类构型进入训练集后，全部位于 1 之下，在那里等级几乎不能说明误差大小。*

**测试集并没有变好**，它显示出循环学不到什么。它的 38 个 fcc 晶胞和 50 个生成晶胞（43 个致密、7 个周围有真空）上的误差如下（能量单位 meV 每原子，力单位 eV/Å）：

| 轮 | fcc 晶胞 | 致密的生成晶胞 | 带真空 |
|---:|---:|---:|---:|
| 0 | 0.8, 0.006 | 28, 0.21 | 161, 0.47 |
| 1 | 1.1, 0.007 | 28, 0.22 | 160, 0.50 |
| 2 | 1.3, 0.007 | 29, 0.22 | 183, 0.57 |

生成的晶胞堆积方式任意，每原子 8.3 到 33.2 Å³，带真空的是平板或团簇；最后一列的能量误差主要来自一个三原子团簇。从 fcc 出发的零压运行从不访问这样的状态，因此没有哪一轮添加类似的构型。这个模型适用于零压附近的 fcc 铝及其液体；对于冲击、表面或其他相，让运行也从那些状态出发。

**更长的训练也没有帮助。** 最后一个模型在同样构型上用两倍步数重新训练：在 20 个随机构型上为 0.7 meV 每原子和 0.030 eV/Å（原为 0.5 和 0.027），在整个测试集上为 58 meV 每原子和 0.127 eV/Å（原为 55 和 0.133）。每种只训练一次不足以把这样的差别与偶然区分开，但这里 20,000 步已经足够。

循环的作业在 V100 GPU 上共用了 19.0 GPU 小时：最初构型和测试集的 438 个标签（2 到 32 个原子）3.9 小时，108 原子的 140 个标签 13.9 小时，三次训练 0.8 小时，十二次运行、等级计算和启动 0.3 小时。由于几乎全部花费在标注上，`starts` 中使用小晶胞最省时间。

## 参数 { #parameters }

`ActiveLearning(folder, *, ...)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `folder` | str or path | | | 循环的文件夹，不存在时创建 |
| `initial` | function | | | 给出第一次训练的构型；调用一次 |
| `starts` | `System` 序列 | | | 运行的起始结构，每轮各运行一次；`explore` 需要知道的信息（如温度）放在它们的 `info` 中 |
| `explore` | function | | | `explore(model, start)` 给出一次运行的构型，通常写成生成器；`model` 是模型文件的路径，`start` 的 `info` 还包含 `round`、`run` 和 `seed`（一个其他运行都没有的正数） |
| `label` | function | | | 给出标注用的计算器；用函数是因为在没有 GPU 的地方无法构造 DFT |
| `train` | dict, str or path | `None` | | [`train_mirap`](training.md#an-input-file-of-mirap) 的 `settings`，不含 `train_xyz` 和 `epochs`；默认取其自身默认值。用 `mirap` 时是它的[输入文件](#training-with-mirap) |
| `test` | function | `None` | | 给出只标注、从不参与训练的构型；调用一次 |
| `labels` | int32 | 60 | | 每轮最多标注的构型数 |
| `random` | float64 | 1 | | 其中随机抽取的比例；其余[按等级挑选](#the-choice-of-frames)，需要 `mirap` |
| `closest` | float64 | 0.5 | | 两个原子比其共价半径之和的这一比例更近时结束运行，同 [`check_frames`](checks.md) |
| `hottest` | float64 | 10000 | K | 原子温度高于它时结束运行，按构型的 `velocities` 计算（有速度时） |
| `max_grade` | float64 | `None`; 10 with `mirap` | | 运行在第一个超过该等级的构型之后不再给出构型，需要 `mirap`；`None` 仅当 `random=1` 时可用，即[不带等级的循环](#without-grades) |
| `target` | dict | `None` | eV per atom, eV/Å | 循环结束时要求的 `"energy"` 和 `"forces"` 误差，或其中一个；至少需要两个 `starts`，由它们的运行得出误差的可靠程度 |
| `rounds` | int32 | 10 | | 最多轮数 |
| `steps` | int32 | 20000 | | 每次训练的优化器步数 |
| `atom_energies` | dict | `None` | eV | 每种元素的能量，从训练集标签中扣除；文件夹中的标签保持计算值 |
| `weight` | function | `None` | | `weight(frame)` 给出已标注构型在训练中的权重，至多 100；默认各为 1 |
| `mirap` | str | `None` | | mirap 命令（如它在另一环境中的路径），[用它训练](#training-with-mirap) |
| `slurm` | `Slurm` | `None` | | 作业脚本；不给时一切在本进程中依次执行 |

`Slurm(*, ...)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `explore` | str or path | `"gpu.sh"` | | 运行以及 `initial` 和 `test` 的作业脚本 |
| `label` | str or path | `"gpu.sh"` | | 标注的作业脚本 |
| `train` | str or path | `"gpu.sh"` | | 训练以及等级计算的作业脚本 |
| `tasks` | int32 or dict | 1 | | 分担一轮运行或标注的作业数，或按 `"explore"` 和 `"label"` 给出的 dict |
| `poll` | float64 | 300 | s | 两次查询队列之间的时间 |

## 结果 { #results }

| 名称 | 类型 | 含义 |
|---|---|---|
| `run()` | | 把循环运行到结束，或继续它 |
| `step()` | bool | 执行下一步；返回循环是否已结束 |
| `table` | polars.DataFrame | 已结束的各轮，[见下文](#the-table) |
| `rounds_done` | int32 | 轮数 |
| `model(round=-1)` | str | 某一轮的模型文件，默认为最后训练的 |
| `frames(round=None)` | `System` 列表 | 已标注的构型（不含 `test` 的）：全部，或某轮模型训练所用的；它们 `info` 中的 `kind` 为 `"initial"`、`"random"` 或 `"grade"` |

要用各轮计算某个性质，对它们做一个循环即可，如 `[vacancy_formation_energy(box, MIRAP(loop.model(k))) for k in range(loop.rounds_done)]`。

### 误差表 { #the-table }

| 列 | 单位 | 含义 |
|---|---|---|
| `round` | | 轮次，从 0 起 |
| `frames`, `atoms` | | 训练集的构型数和原子数 |
| `random_energy`, `random_forces` | eV per atom, eV/Å | 随机构型上的均方根误差 |
| `random_energy_error`, `random_forces_error` | eV per atom, eV/Å | 它们的标准误差 |
| `chosen_energy`, `chosen_forces` | eV per atom, eV/Å | 按等级挑选的构型上的误差，`random` 小于 1 时有 |
| `test_energy`, `test_forces` | eV per atom, eV/Å | `test` 构型上的误差 |
| `rank` | | 新构型的等级与力误差之间的秩相关系数 |
| `runs`, `broken` | | 运行数，以及提前结束的运行数 |
| `beyond` | | 超过 `max_grade` 的运行数 |
| `cut` | | 出现在超过上述限值的构型之后、因而不从中挑选的构型占全部保存构型的比例 |
| `labels`, `failed` | | 得到标签的新构型，以及标注失败的构型 |

**随机**构型衡量模型：它们是运行在被截断处之前部分的公平样本，而不是整个运行的样本。当 `beyond` 和 `broken` 不为零时，误差对此后发生的事情毫无说明。运行的起始结构不在其中。**挑选**的构型是因为模型对它们没有把握而被选中的，因此它们的误差更大。由于同一运行的构型彼此相似，标准误差按运行数而非构型数计算；运行少时它偏小，15 个运行时约小十分之一，5 个时约小四分之一。

这些误差对 `explore` 访问的状态成立，对其他状态则不成立。循环学错了东西的迹象是：随机误差并不小于挑选误差、`rank` 接近零，以及随机误差下降时测试集误差停滞不前。最终的判断来自用同一 DFT 计算的性质，如[用 MDAPY 的 DFT 得到势函数](../examples/dft-potential.md)。

### 文件夹 { #the-folder }

```text
al/
  initial.xyz  test.xyz  settings.json  calculator.json  loop.log
  round-000/
    to-label.xyz         the frames to label
    labels/00017.xyz     a file for each label, or 00017.failed with the reason
    train/               train.xyz, train.json with the settings, and the folder of train_mirap;
                         the file trained tells that mirap.txt is the final model
    runs/0007.xyz        the frames of a run, and 0007.json with why it ended
    grade/               which frames were chosen, and with mirap their grades
    chosen.csv           the chosen frames: grade, run, closest pair, volume, errors
    errors.json          the row of the table
    jobs/                the job scripts as submitted, and what the jobs printed
  round-001/ ...
```

已经存在的文件是完整的，不会重新计算；要重做某项，删除它的文件以及由它产生的文件。`starts`、`explore`、`labels`、`random`、`max_grade`、`target`、`rounds` 和 `train` 可以在两次启动脚本之间更改，从下一步起生效；已写出第一个检查点的训练保持其设置，除非删除它的文件夹 `train`。计算器、`atom_energies` 以及用来训练的程序（`train_mirap` 或 mirap）不能更改。已标注构型的所有列和 `info` 都保存在训练集中，如磁矩。

## 用 mirap 训练 { #training-with-mirap }

给 `mirap=`（[mirap](https://github.com/mushroomfire/mirap) 程序（`pip install pymirap`）的命令，或它在另一环境中的路径）时，由该程序训练。用它做 `train_mirap` [尚未支持](training.md#what-is-not-there-yet)的事（如 X 档）、微调通用模型（循环把它交给 mirap），以及外推等级。此时 `train` 是它的输入文件，不含 `train_xyz`、`epochs`、`resume` 和 `out_dir`，这些由循环写入：

```toml
[model]
preset = "M"
type_names = ["Al"]
cutoff_radial = 6.0
cutoff_angular = 5.0
mole_experts = false

[train]
valid_ratio = 0.1
batch_size = 16
lr = 1e-3
lr_min = 1e-6
stage2_start = 0.67
compile = true
```

<!-- skip-test -->
```python
loop = ActiveLearning(
    "al-mirap",
    initial=lambda: cells(0),
    starts=[box.with_info(temperature=t) for t in (300, 600, 900, 1500)],
    explore=explore,
    label=label,
    train="input.toml",
    mirap="/path/to/envs/mirap/bin/mirap",
    slurm=Slurm(explore="gpu.sh", label="gpu.sh", train="mirap.sh", tasks=4),
)
```

`mirap.sh` 是激活 mirap 环境的作业脚本，该环境不需要装有 MDAPY。mirap 的其他键原样传递。要微调通用模型而不是训练新模型，在 `[train]` 中给 `init_from = "mirap-m-omat.pt"` 且不给 `[model]` 表：此时每一轮都从该模型开始。

运行结束后，mirap 在单独的作业中给它们的构型打分。一个运行给出直到并包括其第一个超过 `max_grade`（默认 10）的构型：超过它，模型可能把原子带到任何真实材料都不会经历的状态。`labels` 中比例为 `random` 的部分从这些构型中不论等级抽取；其余从最高等级往下取，每个仅当相对此前已取的仍是新的才取。新的构型不够时，标注的就更少。`target` 此时还要求没有运行超过 `max_grade`。

## 构型的挑选 { #the-choice-of-frames }

mirap 的外推等级把一个原子的环境写成训练集中一组环境构成的基（按张成最大体积选取，每种元素分别进行）：不超过 1 表示它位于这组环境之中，大于 1 表示在外，对没有训练原子的元素为无穷大（[Podryabinkin and Shapeev, 2017](../reference/references.md#podryabinkin2017); [Lysogorskiy et al., 2023](../reference/references.md#lysogorskiy2023)）。一个构型的等级是其最差原子的等级。它能分辨新环境；分辨不出已知环境上的错误能量。它的尺度依赖于模型及其训练，因此没有一个 `max_grade` 适用于所有情况：`loop.log` 按等级列出每轮的误差，`chosen.csv` 列出每个构型的误差。当刚超过限值的构型误差仍小时提高限值，当限值以下的构型偏差很大时降低限值。

**随机还是按等级。** `random=0.25` 时四分之三的构型按等级挑选。在我们比较过的情形中，它并没有得到比随机抽取更好的模型：用 [EAM 势函数](../simulation/potentials/eam.md)标注的 Al-Zr-Cu 液体和玻璃，五轮、每轮至多 40 个标签，每种方式做五个共享第一个模型的循环，模型为 S 档，在另外 300 个晶胞上的误差：

| 构型 | 力（eV/Å） | 能量（meV 每原子） |
|---|---:|---:|
| 第一轮之前 | 0.0607 ± 0.0011 | 16.5 ± 3.4 |
| 随机 | 0.0242 ± 0.0005 | 8.1 ± 1.7 |
| 四分之三按等级 | 0.0242 ± 0.0004 | 8.4 ± 2.0 |

因此默认全部随机抽取，这样还能在更多构型上测量误差。但 EAM 势函数的能量面比 DFT 的简单得多，因此这个比较可能显示不出用 DFT 标签时更好的挑选能带来什么。

### 不带等级 { #without-grades }

不用 `mirap` 或 `max_grade=None` 时，没有等级，也没有计算等级的作业：待标注的构型从运行的所有构型中抽取，只有 `closest`、`hottest`、体积和错误会使运行提前结束。此时表中的 `rank`、`beyond` 和 `cut` 为空，日志不按等级列误差，`target` 只要求没有运行损坏。第一个模型较弱时等级限值能起保护作用：在一个从 40 个构型开始的铝循环中，前几个超过等级 10 的构型力误差为 0.6 到 1.4 eV/Å，其中一个运行继续下去体积变为原来的两倍。

## 错误 { #errors }

- `InvalidParameter`：参数无效、作业脚本没有 `{command}`、`train` 中含有由循环决定的键或 `train_mirap` 没有的键、没有 `mirap` 却给了 `max_grade` 或小于 1 的 `random`、没有用于训练的 GPU、计算器或 `atom_energies` 与第一批标签时的不同、用 `train_mirap` 和 mirap 中另一种开始的循环，或另一个进程正在该文件夹中工作。
- `CalculationFailed`：一轮超过五分之一的标注失败、没有运行给出构型、训练以错误结束，或连续三个作业什么也没做。消息包含错误或输出末尾。排除原因后，同一脚本继续运行。
- `MemoryError`：本进程中训练的某一步放不进 GPU 内存；来自作业时以带同样消息的 `CalculationFailed` 抛出。在 `train` 中给更小的 `batch_size` 或 `batch_atoms`，并在该轮的 `train` 文件夹含有 `training.npz` 时删除它。

启动了三次却从未结束的标注或运行会被放弃，视为会使进程崩溃的任务。当 Slurm 按 `#SBATCH --requeue` 的要求把同一作业重新排队时，抢占不计入；作业因抢占被取消时则计入。

!!! quote "请引用"
    等级及按它挑选：[Podryabinkin and Shapeev (2017)](../reference/references.md#podryabinkin2017) 和 [Lysogorskiy et al. (2023)](../reference/references.md#lysogorskiy2023)；MIRAP：[Wu et al. (2026)](../reference/references.md#wu2026mirap)。

<!-- translated from b2f8ea81a233 -->
