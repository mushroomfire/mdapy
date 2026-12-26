# 扰动结构

训练集通常从与研究对象相近的结构开始。`perturb` 把晶体或其他任何结构复制若干份，给每一份的原子加上随机位移，并让盒子发生应变。然后就可以计算这些副本的能量和力，通常用 [DFT](../dft/dft.md)。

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

`style` 决定位移的长短。下面的脚本比较三种方式，不施加应变：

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

*`displacement=0.1` 时位移的长度。`normal` 的位移长度的均方根为 0.1 Å，约五分之二超过这个值。`uniform` 的位移均匀分布在半径 0.1 Å 的球内，大多靠近球面。`const` 的位移全都恰好长 0.1 Å。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 要复制的结构 |
| `count` | int32 | | | 副本数 |
| `displacement` | float64 | 0.05 | Å | 每个原子位移的大小，具体含义见 `style` |
| `strain` | float64 | 0.03 | | 盒子应变的最大分量 |
| `style` | str | `"normal"` | | `"normal"`：高斯分布的位移，长度的均方根为 `displacement`。`"uniform"`：在半径为 `displacement` 的球内均匀分布。`"const"`：长度恰好为 `displacement`，方向随机 |
| `seed` | int64 或 `numpy.random.Generator` | `None` | | 随机数种子 |

## 结果 { #results }

`perturb` 返回由 `count` 个体系组成的列表。每个盒子按 $\mathbf{F} = \mathbf{I} + (\mathbf{e} + \mathbf{e}^\mathsf{T})/2$ 变形，其中 $\mathbf{e}$ 的各分量在 −`strain` 到 +`strain` 之间均匀抽取。原子先随盒子一起变形，再加上位移。

副本保留所有的列和 `info` 中所有的值，只有 `forces`、`velocities`、`energy`、`virial` 和 `stress` 除外，因为它们在扰动后不再有效。

## 错误 { #errors }

`count` 为负或不是整数、`displacement` 或 `strain` 为负，或者 `style` 未知时，`perturb` 抛出 `InvalidParameter`。

<!-- translated from 9f98dc077539 -->
