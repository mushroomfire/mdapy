# 特殊准随机结构

在很小的晶胞里，随机合金其实并不真正随机：总有一些元素对碰巧比别的更多。`sqs_alloy` 寻找这样一种排列，让最近几个近邻壳层里各种原子对出现的比例，和无限大的随机合金一样。这就是特殊准随机结构（special quasirandom structure，SQS）。如果只用得起小晶胞，例如在 DFT 计算中，它可以很好地代表随机合金。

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

*左：等原子比的 CuNi，256 个原子。它前三个壳层的对关联，在这个晶胞允许的范围内最接近随机合金。右：同样位置上的 Cantor 合金。*

下面检验这个结果：逐个壳层计算每对元素的 [Warren–Cowley 参数](../../analysis/warren-cowley.md)，再和成分相同的随机合金比较：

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

*每个点是一对元素在一个壳层中的 Warren–Cowley 参数，在无限大的随机合金里它是 0。在 `sqs_alloy` 优化的三个壳层里，CuNi 的参数是 0，Cantor 合金的在 0.03 以内。而在 256 个原子的随机合金里，它们分别达到 0.016 和 0.35。第四和第五壳层没有优化，结果并不比随机排列好。*

## 参数 { #parameters }

`sqs_alloy(system, fractions, *, shells=3, weights=None, steps=100000, temperature=1.0, seed=None, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 提供原子位置的体系，必须是完美晶格，例如由 [`build_crystal`](crystals.md) 搭建 |
| `fractions` | dict of str to float64 | | 每种元素的比例。各元素的原子数和 [`random_alloy`](alloys.md#results) 一样 |
| `shells` | int32 | 3 | 让多少个近邻壳层变得随机，1 到 10 |
| `weights` | float64 序列 | 全为 1 | 每个壳层在[偏差](#definition)中的权重 |
| `steps` | int64 | 100000 | 随机选取多少对原子来尝试交换。选到同种元素的一对也算一次，所以稀合金需要更多步 |
| `temperature` | float64 | 1 | 退火的起始温度，以一次交换引起的偏差的典型变化为单位。为 0 时，绝不接受使偏差增大的交换 |
| `seed` | int64 或 `numpy.random.Generator` | `None` | 决定初始合金和各次交换 |
| `progress`, `cancel` | | `None` | 和[所有分析](../../analysis/index.md#parameters)一样 |

MDAPY 根据位置之间的距离划分壳层，由近到远。所以晶格必须是完美的：在弛豫过的晶体或高温下的晶体里，同一个壳层中的距离并不相同。

## 结果 { #results }

`sqs_alloy` 返回带有新 `element` 列的体系，元素按找到的最佳方式排列。质量和类型跟着元素改变，和 [`random_alloy`](alloys.md#results) 一样。

## 错误 { #errors }

遇到下面的情况，`sqs_alloy` 会抛出 `InvalidParameter`：

- 体系没有原子；
- `shells` 不在 1 到 10 之间；
- `weights` 不是每个壳层一个数，或者其中有负数；
- `steps` 为负或不是整数，或者 `temperature` 为负；
- `fractions` 是空的，有不认识的元素，或者某个比例不是正数。

取消计算时，它会抛出 `Cancelled`。

## 定义 { #definition }

`sqs_alloy` 要最小化的，是结构与随机合金的偏差：

$$
D = \sum_s w_s \sum_{a,b} \left( \frac{N^{(s)}_{ab}}{P_s} - x_a x_b \right)^2
$$

其中

- $N^{(s)}_{ab}$ 是壳层 $s$ 中由元素 $a$ 的原子指向元素 $b$ 的原子的有序原子对的数目；
- $P_s$ 是壳层 $s$ 中所有原子对的数目；
- $x_a$ 是各元素的比例；
- $w_s$ 是壳层 $s$ 的权重（`weights`）。

如果所有权重都是正数，那么当且仅当每个壳层的 Warren–Cowley 参数 $\alpha^{(s)}_{ab} = 1 - N^{(s)}_{ab} / (x_a x_b P_s)$ 都为零时，$D$ 才为零。

搜索从一个随机合金开始。每一步随机选两个原子，如果它们的元素不同，就尝试交换。设一次交换使 $D$ 改变 $\Delta D$：如果 $D$ 没有增大，就接受这次交换，否则以概率 $e^{-\Delta D / T}$ 接受。温度 $T$ 的初值是 `temperature` 乘以一次交换引起的 $D$ 的典型变化，然后在 `steps` 步内线性降到零。最后返回 $D$ 最小的那个排列。

!!! quote "请引用"
    [Zunger et al. (1990)](../../reference/references.md#zunger1990)。

<!-- translated from 12ffed83c89b -->
