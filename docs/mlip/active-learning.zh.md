# 主动学习 { #active-learning }

势函数只对与训练集相似的结构可靠，而在第一次模拟之前，你很少知道会出现哪些结构。`ActiveLearning` 让势函数自己去找这些结构。它在每一轮中训练一个 [MIRAP](../simulation/potentials/mirap.md) 模型，用这个模型运行分子动力学，再计算这些运行中部分构型的标签，通常用 DFT。下一轮的训练也包括这些构型。

你只需写几个函数，例如运行动力学的函数，其余的由 `ActiveLearning` 完成，可以在你自己的计算机上，也可以作为集群上的作业。如果脚本停止了，再启动一次就会接着运行。训练由 [`train_mirap`](training.md) 在 NVIDIA 或 AMD GPU 上完成，所以不需要其他程序。你也可以改用 [mirap](#training-with-mirap) 程序来训练。

另有两个页面可能更适合你的情况。[生成结构](generation.md)介绍怎样不用模型、一次生成整个训练集。[挑选构型](selection.md)介绍怎样从已有的构型中挑选。

下面的例子训练一个铝的势函数，标签由 MDAPY 的 [DFT](../dft/dft.md) 计算：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT, MIRAP
from mdapy.mlip import ActiveLearning, generate_structures
from mdapy.simulation import MolecularDynamics

box = build_crystal("fcc", 4.04, elements="Al", repeat=3)  # 108 个原子


def label():  # 用什么计算标签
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

`train` 中是 `train_mirap` 的 [`settings`](training.md#an-input-file-of-mirap)。它可以是包含 `"model"` 和 `"train"` 两个表的 dict，也可以是含有这两个表的 TOML 文件，例如 `mirap train` 的输入文件。不给出 `train` 时，用默认设置训练 M 档模型。如果只有一种或少数几种元素，请把 `mole_experts` 设为 `False`。否则，各档 MIRAP 都有 8 个专家，那是为许多不同的成分准备的。

`train_mirap` 的其他所有设置也写在这里：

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

训练构型和 epoch 数由循环自己设置。用 `train_mirap` 训练时，循环留出十分之一的构型计算验证误差，除非你给出另一个 `valid_ratio`（在 0 和 1 之间），或者给出 `valid_xyz`。

## 一轮做什么 { #what-a-round-does }

1. **标注。** 由 `label` 给出的计算器计算每个新构型的能量、力和维里。如果计算失败，例如 DFT 没有收敛，就略去这个构型并计数。对磁性晶胞，请给计算器设置 [`rescue=True`](../dft/scf.md#rescuing-a-field)。
2. **训练。** 用所有已标注的构型训练一个新模型。每一轮的优化器步数 `steps` 相同，MDAPY 由它算出 epoch 数。
3. **探索。** 用新模型，从 `starts` 中的每个结构出发各运行一次 `explore`。
4. **挑选。** 从这些运行的构型中随机抽取，最多 `labels` 个。如果你要求，其中一部分改为按[外推等级](#the-choice-of-frames)挑选。
5. **测量。** 标注挑出的构型。模型没有用它们训练过，所以在它们上的误差能说明模型有多好，这些误差记入[表格](#the-table)。到了下一轮，这些构型就成为训练集的一部分。

**运行何时算作损坏。** 差的模型可能把原子带到不可能出现的状态。在以下情况下，运行提前结束，并算作损坏：

- 两个原子之间的距离小于 `closest` 允许的值；
- 原子的温度高于 `hottest`；对于受冲击或激光加热的物质，请提高这个值；
- 每原子体积低于起始值的一半，或高于起始值的两倍；
- MDAPY 抛出错误，例如某个力不是有限值。

在此之前的构型会保留。MDAPY 只检查保存下来的构型，所以要到下一个保存的构型才会发现问题。如果想因为别的原因结束运行，让 `explore` 返回即可。

**循环何时结束。** 循环在 `rounds` 轮之后结束，达到 `target` 时提前结束。达到的条件是，连续两轮中随机构型上的误差加上其标准误差都在 `target` 以内，而且这两轮中没有损坏的运行。使用 `target` 时，`starts` 中至少要有两个结构，因为标准误差来自各次运行之间的比较。同一个结构可以给两次，因为每次运行都有自己的种子。设置 `random=0` 时，如果找不到新的构型，循环也会结束。日志会说明循环为什么结束。要继续循环，用更大的 `rounds` 或另一个 `target` 运行同一个脚本即可。

**最初的构型要仔细选择。** 只用少量构型训练的模型，可能使原子在整个运行中都停留在错误的状态，而原子间距和温度看起来都正常。这样的构型也会被标注。所以请让 `initial` 返回几百个构型，覆盖运行中会出现的体积和无序程度。第一轮之后，请查看 `chosen.csv` 和新标签中最大的力。

## 在集群上运行 { #on-a-cluster }

给出 `slurm` 时，每一步都作为作业运行，你的脚本只负责提交和等待。下面的例子还使用了测试集、自由原子的能量和目标：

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
    target={"energy": 0.003, "forces": 0.05},  # eV/atom，eV/Å
    slurm=Slurm(explore="gpu.sh", label="gpu.sh", train="gpu.sh", tasks=4),
)
loop.run()
print(loop.table)
```

`gpu.sh` 是你平时为集群写的那种作业脚本，在原本写计算命令的地方写一行 `{command}`。动力学运行、标注和训练可以各用一个脚本：

```bash
#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4 --mem=30G --time=04:00:00
source /path/to/envs/mdapy/bin/activate
{command}
```

在能使用 `sbatch` 的机器上，进入脚本所在的文件夹，启动 Python 脚本。让它一直运行，例如在 `tmux` 中，或在一个不用 GPU 的长作业中。它每隔 `poll` 秒用 `squeue` 查询自己的作业。它不需要 GPU，除了计算每一轮的误差时，占用的 CPU 时间也很少。你可以随时停止它，再重新启动。

- **每个作业都会重新运行这个脚本**，直到 `run()` 为止。作业在那里完成自己的部分，然后结束。因此 `run()` 之前的每一行在每个作业中都会执行，请把耗时的计算放进只调用一次的 `initial` 和 `test`。`run()` 之后的行，例如 `print(loop.table)`，在作业中不会执行到。
- **作业数。** 一轮的标注由 `tasks` 个作业分担，动力学运行也是如此，它们以一个作业数组提交。每个结果一得到就保存。如果作业因为时间限制、节点故障或被抢占而提前结束，剩下的部分由下一个作业完成。
- **训练的时间限制。** 训练是一个使用一块 GPU 的作业。它在每个 epoch 之后写一个检查点，下一个作业从那里继续。所以时间限制可以比训练短，但不能比一个 epoch 短。
- **动力学运行和标注的时间限制。** 请把它设得远大于一次运行和一次标注的时间。这两者一旦中断，下一个作业就要从头开始，三次之后就会[放弃](#errors)。中断的运行不提供任何构型。
- **停止循环。** 结束脚本，并用 `scancel` 取消它的作业。循环本身从不取消作业。它的作业名以 `mdapy-` 开头，后面是代表该文件夹的数字；其他作业它一概不碰。
- **如果不允许进程运行几天**，可以在短作业中或用 `cron` 调用 `loop.step()` 来代替 `run()`。它收取已完成的结果，提交接下来的作业，然后返回。

### 铝的各轮结果 { #the-rounds-of-aluminium }

我们用 [mirap](#training-with-mirap) 训练，并设置 `max_grade=10`，运行了这个脚本。它在三轮之后达到目标，包括排队在内用了 10 小时。途中我们把它停止并重新启动了两次，第二次设置了 `labels=20`，以减少最后一轮的花费：

| 轮 | 训练构型 | 新标签 | 能量，随机（meV/atom） | 力，随机（eV/Å） | 力，1500 K（eV/Å） |
|---:|---:|---:|---:|---:|---:|
| 0 | 350 | 60 | 2.4 ± 0.6 | 0.051 ± 0.019 | 0.089 |
| 1 | 410 | 60 | 0.7 ± 0.1 | 0.020 ± 0.006 | 0.042 |
| 2 | 470 | 20 | 0.5 ± 0.1 | 0.027 ± 0.008 | 0.038 |

没有标注失败，没有运行损坏，也没有运行超过 `max_grade`。前 60 个新标签使误差降到一半以下，接下来的 60 个影响很小。最后一轮中，所有随机构型的力误差甚至上升了。这是抽取造成的：20 个构型中碰巧有 9 个来自 1500 K 的液体，那里的力最大，而上一轮的 60 个中只有 8 个。单独看每一次运行，误差的上升都不超过 3 %。

下图由循环的文件画出：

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

![三轮的力误差与运行温度的关系，以及与外推等级的关系](images/active-learning.png)

*左：每个模型在自己的运行中随机抽取的构型上的力误差，按温度给出。右：同样的构型逐个画出，力误差与外推等级的关系。在第 0 轮中，液体的构型等级高于 1，误差也最大。这类构型进入训练集之后，所有等级都低于 1，这时等级几乎不能说明误差的大小。*

**测试集上的误差没有减小。** 这说明了循环学不到什么。测试集有 38 个 fcc 晶胞和 50 个生成的晶胞，后者中 43 个是致密的，7 个周围有真空。表中每一格先给出能量误差，单位 meV/atom，再给出力误差，单位 eV/Å：

| 轮 | fcc 晶胞 | 致密的生成晶胞 | 有真空的 |
|---:|---:|---:|---:|
| 0 | 0.8, 0.006 | 28, 0.21 | 161, 0.47 |
| 1 | 1.1, 0.007 | 28, 0.22 | 160, 0.50 |
| 2 | 1.3, 0.007 | 29, 0.22 | 183, 0.57 |

生成的晶胞有各种堆积方式，每原子体积为 8.3 到 33.2 Å³。有真空的是平板或团簇，它们的能量误差大部分来自一个三原子的团簇。从 fcc 出发、在零压下的运行永远不会到达这样的状态，所以没有哪一轮会加入类似的构型。因此，这个模型适用于零压附近的 fcc 铝及其液体。如果你需要冲击、表面或其他相，请让一些运行从那里出发。

**延长训练也没有用。** 我们用同样的构型、两倍的步数把最后一个模型重新训练了一次。在 20 个随机构型上，误差为 0.7 meV/atom 和 0.030 eV/Å，原来是 0.5 和 0.027。在整个测试集上，误差为 58 meV/atom 和 0.127 eV/Å，原来是 55 和 0.133。每种只训练了一次，这么小的差别可能出于偶然，但可以看出 20,000 步在这里已经足够。

**标签的花费最大。** 所有作业在 V100 GPU 上共用了 19.0 GPU 小时：

- 140 个 108 原子的标签用了 13.9 小时；
- 最初的构型和测试集共 438 个标签，每个有 2 到 32 个原子，用了 3.9 小时；
- 三次训练用了 0.8 小时；
- 十二次运行、等级的计算和启动用了 0.3 小时。

所以，在 `starts` 中使用小晶胞最能节省时间。不过在 GPU 上，盒子必须始终[厚于截断半径加上 1 Å 的 skin](../simulation/gpu.md)，MIRAP 的默认截断半径是 6 Å，所以是 7 Å。晶胞更小时，在 `explore` 中去掉 `device="cuda"`：32 个原子在 CPU 上也跑得很快。

## 参数 { #parameters }

`ActiveLearning(folder, *, ...)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `folder` | str 或路径 | | | 循环的文件夹，不存在时会创建 |
| `initial` | 函数 | | | 返回第一次训练用的构型，只调用一次 |
| `starts` | `System` 的序列 | | | 各次运行的起始结构，每一轮中每个结构运行一次。请把 `explore` 需要知道的内容，例如温度，放进它们的 `info` |
| `explore` | 函数 | | | `explore(model, start)` 给出一次运行的构型，通常写成生成器。`model` 是模型文件的路径。`start` 的 `info` 中还有 `round`、`run` 和 `seed`，最后一个是正数，每次运行都不同 |
| `label` | 函数 | | | 返回计算标签的计算器。之所以用函数，是因为在没有 GPU 的机器上无法创建 DFT 计算器 |
| `train` | dict、str 或路径 | `None` | | [`train_mirap`](training.md#an-input-file-of-mirap) 的 `settings`，不含 `train_xyz` 和 `epochs`；默认使用 `train_mirap` 的默认值。使用 `mirap` 时，是它的[输入文件](#training-with-mirap) |
| `test` | 函数 | `None` | | 返回只标注而从不用于训练的构型，只调用一次 |
| `labels` | int32 | 60 | | 每一轮最多标注多少个构型 |
| `random` | float64 | 1 | | 这些构型中随机抽取的比例。其余的[按等级挑选](#the-choice-of-frames) |
| `closest` | float64 | 0.5 | | 两个原子之间的距离小于共价半径之和的这个比例时，运行结束，与 [`check_frames`](checks.md) 相同 |
| `hottest` | float64 | 10000 | K | 原子的温度高于这个值时，运行结束。如果构型带有 `velocities`，温度就由它计算 |
| `max_grade` | float64 | `None`；用 `mirap` 或 `random` 小于 1 时为 10 | | 一次运行中，出现第一个[等级](#the-choice-of-frames)更高的构型之后，后面的构型不再使用。`None` 表示[不用等级的循环](#without-grades)，只有在 `random=1` 时才可以 |
| `target` | dict | `None` | eV/atom，eV/Å | 循环结束时要达到的 `"energy"` 和 `"forces"` 的误差，也可以只给其中一个。需要至少两个 `starts` |
| `rounds` | int32 | 10 | | 最多运行多少轮 |
| `steps` | int32 | 20000 | | 每次训练的优化器步数 |
| `atom_energies` | dict | `None` | eV | 每种元素的能量，从训练集的标签中减去。文件夹中的标签仍是计算得到的值 |
| `weight` | 函数 | `None` | | `weight(frame)` 返回一个已标注的构型在训练中的权重，大于 0，最大为 100；默认所有权重都为 1 |
| `mirap` | str | `None` | | mirap 命令，例如它在另一个环境中的路径，可以[用它训练](#training-with-mirap) |
| `slurm` | `Slurm` | `None` | | 作业脚本。不给出时，一切都在当前进程中依次运行 |

`Slurm(*, ...)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `explore` | str 或路径 | `"gpu.sh"` | | 动力学运行以及 `initial` 和 `test` 的作业脚本 |
| `label` | str 或路径 | `"gpu.sh"` | | 标注的作业脚本 |
| `train` | str 或路径 | `"gpu.sh"` | | 训练和计算等级的作业脚本 |
| `tasks` | int32 或 dict | 1 | | 分担一轮的运行或标注的作业数，也可以是一个 dict，分别给出 `"explore"` 和 `"label"` 的作业数 |
| `poll` | float64 | 300 | s | 两次查看队列之间的时间 |

## 结果 { #results }

`ActiveLearning` 有以下方法和属性：

| 名称 | 类型 | 含义 |
|---|---|---|
| `run()` | | 把循环运行到结束，或继续运行 |
| `step()` | bool | 执行下一步，并返回循环是否已经结束 |
| `table` | polars.DataFrame | 每个已完成的轮占一行，[见下文](#the-table) |
| `rounds_done` | int32 | 已完成的轮数 |
| `model(round=-1)` | str | 某一轮的模型的路径，默认为最后训练的模型 |
| `frames(round=None)` | `System` 的列表 | 已标注的构型，不包括 `test` 的构型：可以是全部，也可以是训练某一轮的模型所用的那些。它们 `info` 中的 `kind` 为 `"initial"`、`"random"` 或 `"grade"` |

要看某个性质怎样逐轮变化，用每个模型各计算一次即可，例如 `[vacancy_formation_energy(box, MIRAP(loop.model(k))) for k in range(loop.rounds_done)]`。

### 表格 { #the-table }

| 列 | 单位 | 含义 |
|---|---|---|
| `round` | | 第几轮，从 0 数起 |
| `frames`、`atoms` | | 训练集的大小 |
| `random_energy`、`random_forces` | eV/atom，eV/Å | 随机构型上的均方根误差 |
| `random_energy_error`、`random_forces_error` | eV/atom，eV/Å | 它们的标准误差 |
| `chosen_energy`、`chosen_forces` | eV/atom，eV/Å | 按等级挑选的构型上的误差，`random` 小于 1 时才有 |
| `test_energy`、`test_forces` | eV/atom，eV/Å | `test` 的构型上的误差 |
| `rank` | | 新构型的等级与力误差之间的秩相关系数 |
| `runs`、`broken` | | 运行的次数，以及其中提前结束的次数 |
| `beyond` | | 超过 `max_grade` 的运行的次数 |
| `cut` | | 所有保存的构型中，出现在第一个超过限值的构型之后、因而没有使用的构型所占的比例 |
| `labels`、`failed` | | 得到标签的新构型的数目，以及标注失败的数目 |

**看哪些误差。** 衡量模型要看随机构型上的误差，因为这些构型是运行的有代表性的样本。如果有运行损坏或超过 `max_grade`，它们就只是在此之前那一部分的样本，这些误差完全不能说明后来发生的事。运行的起始结构不在这些构型之中。按等级挑选的构型误差更大，因为挑的正是模型没有把握的地方。

**这些误差有多可靠。** 同一次运行的构型彼此相似，所以计算标准误差时，一次运行只算一个样本。运行次数少时，标准误差偏小，15 次运行时约小十分之一，5 次时约小四分之一。

**它们不能说明什么。** 这些误差只对 `explore` 到达过的状态成立。以下情况可能是循环学错了方向的迹象：

- 随机构型上的误差不比按等级挑选的构型上的误差小；
- `rank` 接近零；
- 随机构型上的误差在下降，而测试集上的误差保持不变。

测试集中也可能有一些构型，与 `explore` 到达的一切都相差很远。即使循环一切正常，这些构型上的误差也不会减小，[上面的例子](#the-rounds-of-aluminium)就是这样。

最后的检验始终是用同一个 DFT 比较各种性质，做法见[用 MDAPY 的 DFT 得到势函数](../examples/dft-potential.md)。这项工作可以交给[验证](validation.md)来完成。

### 文件夹 { #the-folder }

```text
al/
  initial.xyz  test.xyz  settings.json  calculator.json  loop.log
  round-000/
    to-label.xyz         the frames to label
    labels/00017.xyz     a file for each label, or 00017.failed with the reason
    train/               train.xyz, train.json with the settings, and the folder of train_mirap;
                         the file trained tells that mirap.txt is the final model;
                         with grades, active-set.npz is the active set
    runs/0007.xyz        the frames of a run, and 0007.json with why it ended
    grade/               which frames were chosen, and their grades if there are any
    chosen.csv           the chosen frames: grade, run, closest pair, volume, errors
    errors.json          the row of the table
    jobs/                the job scripts as submitted, and what the jobs printed
  round-001/ ...
```

只要文件存在，它就是完整的，不会再次计算。要重做某一步，请删除它的文件，以及由这个文件得到的所有文件。

在两次启动脚本之间，可以修改 `starts`、`explore`、`labels`、`random`、`max_grade`、`target`、`rounds` 和 `train`。修改从下一步开始生效。已经写过检查点的训练保持原来的设置，除非删除它的文件夹 `train`。不能修改的是计算器、`atom_energies`，以及用 `train_mirap` 还是用 mirap 训练。

训练集保留已标注构型的所有列和全部 `info`，例如磁矩。

## 用 mirap 训练 { #training-with-mirap }

可以用 [mirap](https://github.com/mushroomfire/mirap) 程序（`pip install pymirap`）代替 `train_mirap` 来训练。在以下三种情况下需要它：

- 训练 `train_mirap` [目前还不能训练](training.md#what-is-not-there-yet)的模型，例如磁性模型；
- 微调通用模型，循环只有借助 mirap 才能做到；
- 计算 MIRAP-X 模型的[外推等级](#the-choice-of-frames)。

请把它的命令作为 `mirap` 传入；如果它在另一个环境中，就传入它的路径。这时 `train` 是 mirap 的输入文件，其中不写 `train_xyz`、`epochs`、`resume` 和 `out_dir`，它们由循环设置：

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

`mirap.sh` 是一个会激活 mirap 环境的作业脚本，那个环境中不必安装 MDAPY。输入文件可以包含 mirap 的其他任何键。要微调通用模型，请在 `[train]` 中写 `init_from = "mirap-m-omat.pt"`，并去掉 `[model]` 表。这样每一轮都从该模型开始。

使用 `mirap` 时，除非设置 `max_grade=None`，循环都会计算等级，而且由 mirap 来计算。

## 构型的挑选 { #the-choice-of-frames }

默认情况下，待标注的构型随机抽取，不计算等级。如果给出 `max_grade`、小于 1 的 `random` 或 `mirap`，循环就计算外推等级：

- **`max_grade`** 限制动力学运行。超过一定的等级，模型可能把原子带到真实材料不会到达的状态。因此，循环只使用一次运行中直到第一个超过 `max_grade` 的构型为止的部分，包括这个构型本身。如果只给出小于 1 的 `random` 或 `mirap`，限值为 10。
- **小于 1 的 `random`** 表示按等级挑选。循环先从这些构型中抽取 `labels` 的一部分，比例为 `random`，不考虑等级。其余的名额由等级最高的构型填补，如果某个构型因为前面已选的构型而不再算新，就跳过它。所以一轮的新构型可能少于 `labels` 个。

使用等级时，只有在没有运行超过 `max_grade` 的情况下，循环才会达到 `target`。等级在动力学运行结束后，由一个单独的作业计算。

外推等级说明一个原子的环境对模型来说有多新。对每种元素，从训练集中选出一组环境，使它们张成的体积尽可能大，这组环境称为活动集。等级不超过 1 的环境位于这组环境之内，大于 1 的位于之外。如果某种元素在训练集中没有原子，等级为无穷大。这种方法见 [Podryabinkin 和 Shapeev 2017](../reference/references.md#podryabinkin2017) 和 [Lysogorskiy 等 2023](../reference/references.md#lysogorskiy2023)。

一个构型的等级是其中所有原子的等级的最大值。它能发现新的环境，但不能发现已知环境的能量有错。不用循环也可以计算等级，见 [`ActiveSet`](uncertainty.md#the-extrapolation-grade)。

**合适的 `max_grade`** 取决于模型和它的训练。要找到它，请查看 `loop.log` 中按等级列出的误差，以及 `chosen.csv` 中每个构型的误差。如果刚超过限值的构型误差仍然很小，就提高限值；如果低于限值的构型误差已经很大，就降低限值。不要把它设得接近 1，因为等级[在 1 附近并不分明](uncertainty.md#the-extrapolation-grade)。

**随机抽取还是按等级挑选？** 我们用 Al-Zr-Cu 的液体和玻璃比较了这两种方式，标签来自一个 [EAM 势](../simulation/potentials/eam.md)。设置 `random=0.25` 时，四分之三的构型按等级挑选。每种方式各运行了五个循环，模型为 S 档，每个循环有五轮，每轮最多 40 个标签。每个循环有各自的初始模型，两种方式使用同样的五个初始模型。下表是在另外 300 个晶胞上的误差，± 后面是五个循环的标准误差：

| 构型 | 力（eV/Å） | 能量（meV/atom） |
|---|---:|---:|
| 第一轮之前 | 0.0607 ± 0.0011 | 16.5 ± 3.4 |
| 随机抽取 | 0.0242 ± 0.0005 | 8.1 ± 1.7 |
| 四分之三按等级挑选 | 0.0242 ± 0.0004 | 8.4 ± 2.0 |

按等级挑选并没有得到更好的模型。因此默认随机抽取所有构型，这样用来测量误差的构型也更多。EAM 势的能量面比 DFT 的简单得多，所以用 DFT 标签时，按等级挑选仍可能有优势，只是这次比较显示不出来。

### 不用等级 { #without-grades }

不给出 `mirap` 时，这是默认情况。给出 `mirap` 时，请设置 `max_grade=None`。这时，待标注的构型从各次运行的所有构型中抽取。能使运行提前结束的只有 `closest`、`hottest`、体积和错误。要达到 `target`，只要没有运行损坏即可。表格中的 `rank`、`beyond` 和 `cut` 为空，日志也不按等级列出误差。

当第一个模型较弱时，等级的限值会有帮助。在一个从 40 个构型开始的铝的循环中，第一批超过等级 10 的构型的力误差为 0.6 到 1.4 eV/Å，其中一次运行继续下去，体积变成了原来的两倍。

## 错误 { #errors }

在以下情况抛出 `InvalidParameter`：

- 某个参数无效，或者作业脚本中没有 `{command}`；
- `train` 中有由循环设置的键，或者有 `train_mirap` 没有的键；
- `random` 小于 1，而 `max_grade` 为 `None`；
- 没有给出 `mirap`，却要计算 MIRAP-X 模型的等级；
- 没有可用于训练的 GPU；
- 计算器或 `atom_energies` 与第一批标签所用的不同；
- 循环是用 mirap 开始的，却要用 `train_mirap` 继续，或者反过来；
- 另一个进程正在这个文件夹中工作。

在以下情况抛出 `CalculationFailed`：

- 一轮的标注中有超过五分之一失败，而且至少有三个；
- 没有任何运行给出构型；
- 训练因错误而结束；
- 连续三个作业什么也没有做。

消息中包含错误内容或输出的末尾。排除原因后再次启动同一个脚本，它就会继续。

如果 GPU 内存放不下一个训练步，抛出 `MemoryError`。如果训练是作为作业运行的，你会得到消息相同的 `CalculationFailed`。请在 `train` 中给出更小的 `batch_size` 或 `batch_atoms`。如果这一轮的文件夹 `train` 中已经有 `training.npz`，请删除这个文件夹。

如果某个标注或某次运行启动了三次都没有完成，循环就会放弃它，因为它很可能会使计算它的进程崩溃。如果 Slurm 把同一个作业重新放回队列，被抢占就不算一次尝试，用 `#SBATCH --requeue` 可以要求 Slurm 这样做。如果 Slurm 取消了作业，则算一次。

!!! quote "请引用"
    外推等级和按它挑选的方法：[Podryabinkin 和 Shapeev (2017)](../reference/references.md#podryabinkin2017) 和 [Lysogorskiy 等 (2023)](../reference/references.md#lysogorskiy2023)；MIRAP：[Wu 等 (2026)](../reference/references.md#wu2026mirap)。

<!-- translated from cc464cf97872 -->
