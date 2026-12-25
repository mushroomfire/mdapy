# 扰动结构

`perturb` 生成体系的副本，并随机地位移原子、对盒子施加应变：这是训练集的第一批构型，围绕一个晶体或任何其他结构，待用 DFT 计算。

```python
from mdapy.build import build_crystal
from mdapy.io import write
from mdapy.mlip import perturb

crystal = build_crystal("bcc", 3.165, elements="W", repeat=(3, 3, 3))
copies = perturb(crystal, 20, displacement=0.1, strain=0.03, seed=1)
write("perturbed.xyz", copies)

# 位移恰好为 0.05 Å，不施加应变
small = perturb(crystal, 5, displacement=0.05, strain=0.0, style="const", seed=2)
```

三种方式在不施加应变时的位移长度：

```python
import numpy as np
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    for style in ("normal", "uniform", "const"):
        frames = perturb(crystal, 20, displacement=0.1, strain=0.0, style=style, seed=3)
        moved = np.concatenate([f["positions"] - crystal["positions"] for f in frames])
        length = np.linalg.norm(moved, axis=1)
        ax.hist(length, bins=50, range=(0, 0.3), histtype="step", label=style)
    ax.set_xlabel("Displacement (Å)")
    ax.set_ylabel("Atoms")
    ax.legend()
    plot.save(fig, "images/perturbation", formats=("png",))
```

![三种方式的位移](images/perturbation.png)

*`displacement=0.1`：均方根长度为 0.1 Å 的高斯位移，有超出该值的拖尾；在半径 0.1 Å 的球内均匀分布的位移，大多靠近球面；以及长度全部恰好为 0.1 Å 的位移。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 被扰动的结构 |
| `count` | int32 | | | 副本数 |
| `displacement` | float64 | 0.05 | Å | 每个原子位移的大小 |
| `strain` | float64 | 0.03 | | 盒子应变的最大分量 |
| `style` | str | `"normal"` | | `"normal"`：高斯分布，`displacement` 为均方根长度；`"uniform"`：在半径为 `displacement` 的球内均匀分布；`"const"`：长度恰好为 `displacement`，方向随机 |
| `seed` | int64 或 `numpy.random.Generator` | `None` | | 随机数种子 |

## 结果 { #results }

包含 `count` 个体系的列表。每个盒子按 $\mathbf{F} = \mathbf{I} + (\mathbf{e} + \mathbf{e}^\mathsf{T})/2$ 变形，$\mathbf{e}$ 的各分量在 ±`strain` 内均匀分布；原子随盒子移动，然后再施加位移。副本保留 `info` 中的每一列和每个值，但 `forces`、`velocities`、`energy`、`virial` 和 `stress` 除外，它们属于扰动之前的体系。

## 错误 { #errors }

当副本数为负数或非整数、位移或应变为负，或方式未知时，`perturb` 抛出 `InvalidParameter`。

<!-- translated from de126351cf7b -->
