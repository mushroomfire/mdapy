# 特殊准随机结构

`sqs_alloy` 把元素按给定比例放到完美晶格的位置上，使最近几个近邻壳层的原子对与随机合金一致，即小晶胞对随机合金所能做到的最好近似。

```python
from mdapy.build import build_crystal, sqs_alloy

sites = build_crystal("fcc", 3.6, repeat=(4, 4, 4))
binary = {"Cu": 1, "Ni": 1}
quinary = {"Co": 1, "Cr": 1, "Fe": 1, "Mn": 1, "Ni": 1}
cuni = sqs_alloy(sites, binary, shells=3, seed=1)
cantor = sqs_alloy(sites, quinary, seed=1)
```

```python
import numpy as np
from mdapy.visualization import render, write_png

left = render(cuni, width=600, height=600, legend=True)
right = render(cantor, width=600, height=600, legend=True)
write_png("images/sqs.png", np.hstack([left, right]))
```

![特殊准随机结构](images/sqs.png)

*左：256 个原子的等原子比 CuNi，其前三个壳层的对关联在该晶胞允许的范围内尽可能接近随机合金。右：同一批位置上的 Cantor 合金。*

每对元素逐壳层的 [Warren–Cowley 参数](../../analysis/warren-cowley.md)，与相同原子的随机合金对比：

```python
from mdapy.analysis import WarrenCowley
from mdapy.build import random_alloy
from mdapy.visualization import plot

order = WarrenCowley(num_neighbors=(12, 6, 24, 12, 24))  # fcc 的五个壳层
shell = np.arange(1, 6)
with plot.style():
    fig, axes = plot.figure("double", 62, ncols=2)
    for ax, sqs, fractions in zip(axes, (cuni, cantor), (binary, quinary)):
        random = random_alloy(sites, fractions, seed=1)
        for k, (system, name) in enumerate(((random, "random alloy"), (sqs, "SQS"))):
            alpha = order.compute(system).alpha
            pairs = np.triu_indices(alpha.shape[1])  # 每对元素只取一次
            values = alpha[:, pairs[0], pairs[1]]
            x = np.repeat(shell + 0.15 * (2 * k - 1), values.shape[1])
            ax.plot(
                x, values.ravel(), "o", color=("0.6", plot.COLORS[0])[k], label=name
            )
        ax.axvspan(0.5, 3.5, color="0.93", zorder=0, linewidth=0)
        ax.margins(y=0.15)  # 给阴影壳层的标签留空间
        ax.text(
            2,
            0.98,
            "made random",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
        )
        ax.axhline(0, color="0.3", linewidth=0.5)
        ax.set_xticks(shell)
        ax.set_xlabel("shell of neighbors")
        ax.set_ylabel("Warren–Cowley α of each pair")
        ax.set_title("".join(fractions))
    axes[1].legend()
    plot.save(fig, "images/sqs-warren-cowley", formats=("png",))
```

![随机合金和特殊准随机结构的 Warren–Cowley 参数](images/sqs-warren-cowley.png)

*每个点是某一壳层中一对元素的 Warren–Cowley 参数，无限大的随机合金为 0。在做成随机的三个壳层中，CuNi 的参数为 0，Cantor 合金的参数在 0.03 以内，而 256 个原子的随机合金分别达到 0.016 和 0.35；未做处理的第四、第五壳层并不比随机排布好。*

## 参数 { #parameters }

`sqs_alloy(system, fractions, *, shells=3, weights=None, steps=100000, temperature=1.0, seed=None, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 位置，即完美晶格，例如由 [`build_crystal`](crystals.md) 生成 |
| `fractions` | dict of str to float64 | | 每种元素的比例；各元素数目同 [`random_alloy`](alloys.md) |
| `shells` | int32 | 3 | 做成随机的近邻壳层数，1 到 10 |
| `weights` | float64 序列 | 全为 1 | 偏差中每个壳层的权重 |
| `steps` | int64 | 100000 | 尝试交换的次数 |
| `temperature` | float64 | 1 | 退火的起始温度，以一次交换的典型变化量为单位；0 表示只接受改进 |
| `seed` | int64 或 `numpy.random.Generator` | `None` | 初始合金和交换 |
| `progress`, `cancel` | | `None` | 同[每个分析](../../analysis/index.md#parameters) |

壳层是位置之间由近到远的不同距离，因此晶格必须是完美的。

## 结果 { #results }

带有新 `element` 列的体系，即找到的最佳排布。

## 错误 { #errors }

壳层数超出范围、权重不是每个壳层一个或为负、步数或温度为负，以及 `random_alloy` 的各种错误时，`sqs_alloy` 抛出 `InvalidParameter`；被中止时抛出 `Cancelled`。

## 定义 { #definition }

记 $N^{(s)}_{ab}$ 为壳层 $s$ 中从元素 $a$ 的原子到元素 $b$ 的原子的有序对数，$P_s$ 为壳层 $s$ 的全部原子对数，$x_a$ 为比例，$w_s$ 为壳层 $s$ 的权重（`weights`），则与随机合金的偏差

$$
D = \sum_s w_s \sum_{a,b} \left( \frac{N^{(s)}_{ab}}{P_s} - x_a x_b \right)^2
$$

当每个壳层的 Warren–Cowley 参数 $\alpha^{(s)}_{ab} = 1 - N^{(s)}_{ab} / (x_a x_b P_s)$ 都为零时，它为零。从随机合金出发，不同元素的原子对交换位置：交换使 $D$ 降低时接受，否则以概率 $e^{-\Delta D / T}$ 接受，其中 $\Delta D$ 是交换引起的 $D$ 的变化，$T$ 是退火温度，它在 `steps` 步内从 `temperature` 乘以一次交换的典型变化量线性降到零；返回 $D$ 最低的排布。

!!! quote "请引用"
    [Zunger et al. (1990)](../../reference/references.md#zunger1990)。

<!-- translated from 82ea93a07228 -->
