# 描述符空间的覆盖度

模型只对与训练集相似的原子环境可靠。有两个数可以说明一个数据集覆盖了多少，不需要标签，也不需要模型：

- `entropy` 衡量数据集中的环境有多丰富。
- `information_gain` 衡量其他结构的环境对这个数据集来说有多新。

两者都来自 QUESTS 方法。`QUESTS` 计算这个方法所用的描述符，它由每个原子到最近邻的距离和这些近邻之间的距离得到。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.mlip import QUESTS, entropy, information_gain, perturb
from mdapy.visualization import plot

quests = QUESTS()  # 5 Å 内的 32 个最近邻
fcc = build_crystal("fcc", 4.05, elements="Al", repeat=(3, 3, 3))
bcc = build_crystal("bcc", 3.24, elements="Al", repeat=(4, 4, 4))
hcp = build_crystal("hcp", 2.86, elements="Al", repeat=(4, 3, 3))


def descriptors(frames):
    """The descriptors of the atoms of all frames, one after the other."""
    return np.concatenate([quests.descriptors(frame) for frame in frames])


# 三个各含 40 个构型的训练集，经随机扰动并施加至多 3 % 的应变
mixed = zip(
    perturb(fcc, 14, displacement=0.2, seed=2),
    perturb(bcc, 14, displacement=0.2, seed=3),
    perturb(hcp, 14, displacement=0.2, seed=4),
)
sets = {
    "fcc, 0.05 Å": perturb(fcc, 40, displacement=0.05, seed=0),
    "fcc, 0.2 Å": perturb(fcc, 40, displacement=0.2, seed=1),
    "fcc, bcc, hcp, 0.2 Å": [frame for three in mixed for frame in three][:40],
}
# 新结构：扰动 0.1 Å 的 bcc
new = descriptors(perturb(bcc, 5, displacement=0.1, seed=5))

bins = np.arange(-6, 35, 0.5)  # nat
with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    for name, frames in sets.items():
        counts = range(1, len(frames) + 1)
        left.plot(
            counts, [entropy(descriptors(frames[:n])) for n in counts], label=name
        )
        gain = information_gain(new, descriptors(frames))
        right.hist(gain, bins=bins, histtype="step", label=name)
    left.set_xlabel("Frames")
    left.set_ylabel("Entropy (nats)")
    left.legend()
    right.axvline(0, color="0.6", lw=0.8)
    right.set_xlabel("Information gain of the new atoms (nats)")
    right.set_ylabel("Atoms")
    plot.save(fig, "images/coverage", formats=("png",))
```

![三个训练集的熵和新结构的信息增益](images/coverage.png)

*铝的三个训练集，各有 40 个构型，每个构型含 72 到 128 个原子。左：每个训练集前若干个构型的熵。扰动 0.05 Å 的 fcc 在 1.4 nat 附近趋于平稳，因为每个新构型都在重复其他构型的环境。扰动 0.2 Å 的 fcc 达到约 4.7，加入 bcc 和 hcp 后达到 5.3。右：新构型（扰动 0.1 Å 的 bcc）中各原子相对于每个训练集的信息增益。大于零表示这个环境对训练集来说是新的。对两个 fcc 训练集，每个原子都是如此；对含有 bcc 的训练集，没有一个原子是这样。*

## 定义 { #definition }

**描述符。** 在截断半径 r<sub>c</sub> 以内，取原子 i 的 k = `num_neighbors` 个最近邻 j，由近到远排列。它们给出描述符的两部分：

$$
x^{(1)}_j = \frac{w(r_{ij})}{r_{ij}},
\qquad
x^{(2)}_s = \frac{1}{k} \sum_j \left[ \frac{\sqrt{w(r_{ij}) w(r_{il})}}{r_{jl}} \right]_{(s)},
\qquad
w(r) = \left( 1 - \frac{r^2}{r_c^2} \right)^2.
$$

其中 [·]<sub>(s)</sub> 表示对 i 的其他近邻 l 取第 s 大的值，s = 1 … k − 1。如果原子在截断半径内的近邻少于 k 个，缺少的近邻对应的值为零。描述符共有 2k − 1 个值，与元素无关。

**熵和信息增益。** 取 N 个点 x<sub>i</sub>，例如训练集中所有原子的描述符，在每个点上放一个带宽为 h 的高斯函数。数据集的熵 H 和另一个点 y 的信息增益 δH 为

$$
H = -\frac{1}{N} \sum_{i=1}^{N} \ln \left[ \frac{1}{N} \sum_{j=1}^{N} e^{-|x_i - x_j|^2 / 2h^2} \right],
\qquad
\delta H(y) = -\ln \sum_{j=1}^{N} e^{-|y - x_j|^2 / 2h^2}.
$$

**怎样看 H。** 所有的点都相同时，H 为零；任意两个点都不靠近时，H 为 ln N。新的点填入新的区域时 H 增大，落在已有的点之间时 H 趋于平稳。它也可能略微下降，因为在已有的点之间加点会提高那里的密度。

**怎样看 δH。** 落在数据集的点之间时，δH 为负。远离它们时，δH 为正，并随着到最近点的距离的平方增大。QUESTS 的作者发现，环境相对于训练集的 δH 越大，模型的误差越大，所以 δH > 0 说明模型在外推。满足 δH ≤ 0 的原子所占的比例，就是 QUESTS 所说的两个数据集的重叠（overlap）。

**带宽。** 对于截断半径 5 Å、32 个近邻的描述符，QUESTS 选用 0.015 Å⁻¹。其他描述符（例如 [SOAP](soap.md)）单位不同，需要另选带宽。只有描述符和带宽都相同时，熵和信息增益才能互相比较。

## 参数 { #parameters }

`QUESTS(cutoff=5.0, num_neighbors=32)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | 5.0 | Å | 截断半径 r<sub>c</sub>，须大于零 |
| `num_neighbors` | int32 | 32 | | 最近邻个数 k，至少为 1 |

`descriptors(system, *, neighbors=None, progress=None, cancel=None)` 计算体系的描述符。如果已经有[近邻列表](../structures/neighbor.md)，而且范围不小于 `cutoff`，可以直接传入。属性 `dimension` 是每个原子的值的个数，即 2 `num_neighbors` − 1。

`entropy(points, bandwidth=0.015, *, progress=None, cancel=None)` 和 `information_gain(points, reference, bandwidth=0.015, *, progress=None, cancel=None)`：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `points` | (N, D) float64 | | 各个点。对 `entropy` 来说可以是训练集中原子的描述符，对 `information_gain` 来说可以是新结构中原子的描述符 |
| `reference` | (K, D) float64 | | 用来比较的点，例如训练集中原子的描述符 |
| `bandwidth` | float64 | 0.015 | 高斯函数的宽度 h，单位与点相同 |

每个点都要与每个参考点比较，所以 `entropy` 的用时与 N² 成正比，`information_gain` 的用时与 NK 成正比。计算由多个[线程](../structures/parallelism.md)分担。

## 结果 { #results }

| 调用 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `descriptors(system)` | (N, dimension) float64 | Å⁻¹ | 先是 x<sup>(1)</sup> 的 k 个值（由近到远），然后是 x<sup>(2)</sup> 的 k − 1 个值（由大到小） |
| `entropy(points)` | float64 | nat | 这些点的熵 H |
| `information_gain(points, reference)` | (N,) float64 | nat | 每个点相对于参考点的 δH |

这些值与作者的 [QUESTS 程序包](https://github.com/dskoda/quests)相同，但有以下差别：

- **远离所有参考点时**，MDAPY 的 `information_gain` 仍是有限的。如果所有高斯函数都小于最小的双精度数，QUESTS 会给出无穷大。
- **距离相同的近邻。** 在完美晶体中，第 k 个近邻和下一个近邻可能一样远，描述符的第二部分取决于取哪一个。MDAPY 先按原子编号、再按周期镜像选取，QUESTS 则按搜索到的顺序，所以两者的值可能不同。原子有随机位移时不会出现这种情况。
- **只在部分方向上有周期性的盒子。** MDAPY 计入这些方向上的周期镜像，QUESTS 则把这样的盒子当作完全没有周期性。
- **舍入。** QUESTS 把原子的分数坐标舍入到 12 位，MDAPY 不舍入。

## 错误 { #errors }

- `cutoff` 不是大于零的有限数，或 `num_neighbors` 不是大于等于 1 的整数时，`QUESTS` 抛出 `InvalidParameter`。
- 近邻列表是按其他位置建立的，或者范围小于 `cutoff` 时，`descriptors` 抛出 `InvalidParameter`。
- 数组不是至少含一个点的 (N, D) 数组、含有非有限值，或者两个数组的 D 不同时，`entropy` 和 `information_gain` 抛出 `InvalidParameter`。`bandwidth` 不大于零时也会抛出该异常。

!!! quote "请引用"
    [Schwalbe-Koda et al. (2025)](../reference/references.md#schwalbe-koda2025)

## 另见 { #see-also }

- [不确定度与新颖度](uncertainty.md)计算构型到训练集的距离，以及几个模型对它的预测相差多大。
- [挑选构型](selection.md)挑出与数据集差别最大的构型。
- [生成的结构](generation.md)和[扰动结构](perturbation.md)可以生成数据集缺少的结构。

<!-- translated from 6922bb3308f6 -->
