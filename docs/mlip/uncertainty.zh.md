# 不确定度与新颖度

无论什么结构，模型都会给出能量和力，哪怕它与训练过的一切都相差很远。有两种度量不需要标签就能找出这样的构型，从中可以选出值得做 DFT 计算的：

- `committee` 计算几个模型对一个构型的预测相差多大。它们可以是用不同随机种子训练的 MIRAP 模型，也可以是不同种类的模型。
- `novelty` 计算一个构型离训练集的所有构型有多远。这里的距离是描述符（例如 [SOAP](soap.md)）之间的距离。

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

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `committee(frames, calculators)` | `frames`：构型。`calculators`：两个或更多模型，可以是任何 MDAPY 计算器 |
| `novelty(points, reference=None)` | `points`：(M, D) 个点，例如构型的描述符。`reference`：作为基准的 (K, D) 个点，例如训练集的描述符。不给出 `reference` 时，计算每个点到其他点的距离，重复的构型距离为零 |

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

## 错误 { #errors }

- 模型少于两个或没有构型时，`committee` 抛出 `InvalidParameter`。
- 数组不是 D 相同的 (M, D) 和 (K, D)，或者没有其他点可以作为基准时，`novelty` 抛出 `InvalidParameter`。

## 另见 { #see-also }

- [模型误差](errors.md)在有标签时比较模型与标签。
- [描述符空间的覆盖度](coverage.md)衡量构型中每个原子有多新，而不是整个构型。
- [主动学习](active-learning.md)一轮一轮地挑选、标注和训练。

<!-- translated from e4a9a566751d -->
