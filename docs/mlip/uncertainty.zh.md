# 不确定度与新颖度

模型在没有训练过的地方没有把握。有两种度量无需标签即可找出这样的构型，从而挑出值得做 DFT 计算的构型：`committee` 给出若干模型预测的差异有多大，例如用其他随机种子训练的 MIRAP 模型，或其他种类的模型；`novelty` 给出一个构型在描述符（例如 [SOAP](soap.md)）空间中距训练集所有构型有多远。两者都不依赖模型的种类。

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

![候选构型的新颖度与委员会离散度](images/uncertainty.png)

*三十个 CrCoNi 候选构型，对照扰动 0.02 到 0.08 Å 的该合金训练集，委员会由两个模型组成：一个 MIRAP 和一个 EAM。与训练集相似的构型离训练集很近，两个模型在其上一致；扰动更大的构型离得更远，离得越远模型差异越大；含空位的构型离训练集很远，两个模型在其上却仍然一致。每种度量都能找出另一种漏掉的构型。*

有了训练集和候选构型的描述符，接着可以用[最远点采样](selection.md)在远离训练集的构型中挑选。

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `committee(frames, calculators)` | 构型，以及两个或更多模型（任意 MDAPY 计算器） |
| `novelty(points, reference=None)` | (M, D) 个点（例如构型的描述符），以及作为衡量基准的 (K, D) 个点（例如训练集的描述符）；不给出基准时，每个点以其他各点为基准，重复的构型距离为零；在 `get_num_threads()` 个线程上计算 |

## 结果 { #results }

`committee` 给出一个 `CommitteeResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `atoms` | (F,) int64 | | 每个构型的原子数 |
| `energy` | (F,) float64 | eV/atom | 各模型给出的每原子能量的标准差 |
| `forces` | (A,) float64 | eV/Å | 对全部构型依次排列的每个原子，各模型给出的力与其平均力之差的长度在模型间的均方根 |
| `max_force` | (F,) float64 | eV/Å | 每个构型中 `forces` 的最大值，即 DP-GEN 的模型偏差（model deviation） |

`novelty` 给出一个 (M,) float64 数组：每个点到参考点中最近点的欧几里得距离。

## 错误 { #errors }

当模型少于两个或没有构型时，`committee` 抛出 `InvalidParameter`；当数组不是 D 相同的 (M, D) 和 (K, D)，或没有可作基准的点时，`novelty` 抛出该异常。

## 另见 { #see-also }

- 有标签时，见[模型误差](errors.md)。
- [挑选构型](selection.md)。

<!-- translated from 5ec551b19b2e -->
