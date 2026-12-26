# 不确定度与新颖度

无论什么结构，模型都会给出能量和力，哪怕它与训练过的一切都相差很远。有三种度量不需要标签就能找出这样的构型，从中可以选出值得做 DFT 计算的：

- `committee` 计算几个模型对一个构型的预测相差多大。它们可以是用不同随机种子训练的 MIRAP 模型，也可以是不同种类的模型。
- `novelty` 计算一个构型离训练集的所有构型有多远。这里的距离是描述符（例如 [SOAP](soap.md)）之间的距离。
- `ActiveSet` 计算[外推等级](#the-extrapolation-grade)，它说明每个原子对一个 MIRAP 模型来说有多新。这需要训练该模型所用的构型。

<!-- files: ../examples/crconi -->
```python
import numpy as np
from mdapy.calculators import EAM, MIRAP
from mdapy.io import read
from mdapy.mlip import SOAP, committee, novelty, structure_descriptors
from mdapy.visualization import plot

sqs = read("SQS.xyz")  # CrCoNi 的 108 个原子
rng = np.random.default_rng(1)


def shaken(amplitude, missing=0):
    """The alloy with its atoms shaken, and some atoms taken away."""
    moved = sqs.with_columns(
        positions=sqs["positions"] + rng.normal(0, amplitude, (len(sqs), 3))
    )
    keep = np.ones(len(sqs), dtype=bool)
    keep[rng.choice(len(sqs), missing, replace=False)] = False
    return moved.filter(keep)


train = [shaken(a) for a in np.linspace(0.02, 0.08, 20)]
candidates = {
    "shaken as the training set": [shaken(0.05) for _ in range(10)],
    "shaken more": [shaken(a) for a in np.linspace(0.12, 0.2, 10)],
    "with vacancies": [shaken(0.05, missing=4) for _ in range(10)],
}

soap = SOAP(["Cr", "Co", "Ni"], cutoff=5.0, n_max=6, l_max=4)
known = structure_descriptors(train, soap)
models = [MIRAP("mirap.txt.xz"), EAM.zhou(["Cr", "Co", "Ni"])]
with plot.style():
    fig, ax = plot.figure()
    for name, frames in candidates.items():
        distance = novelty(structure_descriptors(frames, soap), known)
        spread = committee(frames, models).max_force  # eV/Å，每个构型的最大值
        ax.scatter(distance, spread, s=10, label=name)
    ax.set_xlabel("distance from the training set (SOAP)")
    ax.set_ylabel("largest spread of the forces (eV/Å)")
    ax.legend()
    plot.save(fig, "images/uncertainty", formats=("png",))
```

![候选构型的新颖度与模型委员会的离散度](images/uncertainty.png)

*CrCoNi 的三十个候选构型。训练集是原子位移为 0.02 到 0.08 Å 的同一合金，模型委员会由一个 MIRAP 和一个 EAM 势函数组成。与训练集相似的构型，两种度量都很小。位移更大的构型，两种度量都更大。含空位的构型离训练集很远，两个模型的预测却很一致。*

含空位的构型说明，一种度量可能漏掉另一种能找出的构型，所以有条件时请两种都用。要在远离训练集的构型中进一步挑选，请用[最远点采样](selection.md)。

## 外推等级 { #the-extrapolation-grade }

MIRAP 模型用一组数描述一个原子的环境，原子的能量对这组数是线性的。`ActiveSet`（活动集）为每种元素从训练集中选出一些环境，使它们在这组数的空间中张成的体积尽可能大。把一个原子的环境用选出的环境来表示，其中最大的系数就是这个原子的等级。等级不超过 1 时，它位于这些环境之内；大于 1 时，位于之外（[Podryabinkin 和 Shapeev 2017](../reference/references.md#podryabinkin2017)；[Lysogorskiy 等 2023](../reference/references.md#lysogorskiy2023)）。

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP
from mdapy.io import read_trajectory
from mdapy.mlip import ActiveSet

model = MIRAP("alloy/mirap.txt", device="cuda")
with read_trajectory("train.xyz") as frames:  # 训练该模型所用的构型
    active = ActiveSet.build(frames, model)
active.save("active-set.npz")  # 用 ActiveSet.load("active-set.npz", model) 读取

with read_trajectory("runs.xyz") as frames:
    runs = list(frames)
print(active.grades(runs).frames)  # 每个构型的等级
new = [runs[k] for k in active.choose(runs, 60)]  # 最多 60 个待标注的构型
```

- **接近 1 的限值并不分明。** 许多组环境张成的体积几乎相同，找到哪一组由 `seed` 和舍入误差决定。用两个这样的活动集计算，同一个构型的等级相差百分之十左右，少数构型相差可达一半左右。请使用比 1 大几倍的限值。
- **它能发现新的环境**，但不能发现已知环境的能量有错。它的尺度因模型而异，所以请先把它与一些已标注构型上的误差作比较。
- **一个活动集只属于一个模型文件。** 请把模型见过的所有构型都交给 `build`。对于微调得到的模型，也包括训练原来那个模型所用的构型。漏掉的构型会被当作新的。

`ActiveSet` 支持不带磁矩的 S、M、L 和 XL 档 MIRAP 模型，在 NVIDIA GPU 上运行，尚未在 AMD GPU 上测试过。对于 MIRAP-X，请用 [mirap](https://mushroomfire.github.io/mirap/) 程序的 `mirap extrapolation`。[主动学习](active-learning.md#the-choice-of-frames)可以在每一轮中使用等级。

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `committee(frames, calculators)` | `frames`：构型。`calculators`：两个或更多模型，可以是任何 MDAPY 计算器 |
| `novelty(points, reference=None)` | `points`：(M, D) 个点，例如构型的描述符。`reference`：作为基准的 (K, D) 个点，例如训练集的描述符。不给出 `reference` 时，计算每个点到其他点的距离，重复的构型距离为零 |
| `ActiveSet.build(frames, model, *, seed=0)` | `frames`：训练构型。`model`：`device="cuda"` 的 `MIRAP`。`seed`：决定从哪些原子开始挑选 |
| `ActiveSet.load(path, model)` | `path`：`save` 写出的文件。`model`：建立它时所用的模型 |

`novelty` 的计算由多个[线程](../structures/parallelism.md)分担。`committee` 对 NEP 模型和 GPU 上的 MIRAP 模型同时处理多个构型，对其他模型逐个处理，与 [`predict`](errors.md) 相同。

## 结果 { #results }

`committee` 返回一个 `CommitteeResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `atoms` | (F,) int64 | | 每个构型的原子数 |
| `energy` | (F,) float64 | eV/atom | 各模型给出的每原子能量的标准差 |
| `forces` | (A,) float64 | eV/Å | 所有构型的每个原子各有一个值，按构型依次排列：各模型的力与它们的平均力之差，对模型取均方根 |
| `max_force` | (F,) float64 | eV/Å | 每个构型中 `forces` 的最大值，DP-GEN 称为模型偏差（model deviation） |

`novelty` 返回 (M,) 的 float64 数组，即每个点到 `reference` 中最近的点的欧几里得距离。

`ActiveSet` 有以下方法和属性：

| 名称 | 类型 | 含义 |
|---|---|---|
| `grades(frames)` | `Grades` | 构型的等级，见下文 |
| `choose(frames, count)` | int32 的列表 | 最多 `count` 个构型的序号，从等级最高的开始。如果把前面已选的构型加入活动集之后，某个构型的等级不再高于 `tolerance`，就跳过它 |
| `save(path)` | | 把活动集写入 `.npz` 文件 |
| `elements` | str 的元组 | 训练构型中的元素 |
| `ranks` | dict | 每种元素选出的环境数 |
| `converged` | bool | 是否所有训练原子的等级都不高于 `tolerance` |
| `tolerance` | float64 | 1.01 |

`Grades` 有以下属性：

| 属性 | 类型 | 含义 |
|---|---|---|
| `frames` | (F,) float64 | 每个构型中原子等级的最大值 |
| `atoms` | (A,) float64 | 所有构型的每个原子的等级，按构型依次排列：取 `inside` 和 `outside` 中较大的一个；如果某种元素在训练集中没有原子，则为无穷大 |
| `inside` | (A,) float64 | 该原子的最大系数 |
| `outside` | (A,) float64 | 环境中训练集完全没有张成的部分，相对于训练原子中这一部分的最大值 |

## 错误 { #errors }

- 模型少于两个或没有构型时，`committee` 抛出 `InvalidParameter`。
- 数组不是 D 相同的 (M, D) 和 (K, D)，或者没有其他点可以作为基准时，`novelty` 抛出 `InvalidParameter`。
- 模型不在 GPU 上或在这里不能计算等级、没有构型，或者文件属于另一个模型时，`ActiveSet` 抛出 `InvalidParameter`。GPU 内存不足时，它抛出 `MemoryError`。

## 另见 { #see-also }

- [模型误差](errors.md)在有标签时比较模型与标签。
- [描述符空间的覆盖度](coverage.md)衡量构型中每个原子有多新，而不是整个构型。
- [主动学习](active-learning.md)一轮一轮地挑选、标注和训练。

!!! quote "请引用"
    外推等级：[Podryabinkin 和 Shapeev (2017)](../reference/references.md#podryabinkin2017) 和 [Lysogorskiy 等 (2023)](../reference/references.md#lysogorskiy2023)。

<!-- translated from 415b57f3b80a -->
