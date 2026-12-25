# 描述符空间的覆盖度

训练集只覆盖其原子可能出现的环境中的一部分，模型只在这些环境之中才可靠。`entropy` 衡量一组环境覆盖了描述符空间的多少，`information_gain` 衡量新结构为它增加了什么：这是 QUESTS 的方法，无需标签，也不依赖模型。`QUESTS` 给出这些方法所针对的描述符：每个原子到其最近邻的距离，以及这些近邻之间的距离。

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

![三个训练集的熵与新结构的信息增益](images/coverage.png)

*三个铝训练集，各含 40 个 72 到 128 个原子的构型。左：各训练集前若干个构型的熵。扰动 0.05 Å 的 fcc 在约 1.4 nat 处趋于平稳，因为每个构型都在重复其他构型的环境；扰动 0.2 Å 时在 4.7 附近趋于平稳；加上 bcc 和 hcp 后达到 5.3。右：扰动 0.1 Å 的 bcc 为每个训练集增加了什么。对 fcc 训练集来说，每个原子都是新的（大于零，越远越新）；对含 bcc 的训练集来说，没有一个是新的。*

## 定义 { #definition }

对原子 i，截断半径 r<sub>c</sub> 内的 k = `num_neighbors` 个最近邻 j（由近到远）给出描述符的两部分：

$$
x^{(1)}_j = \frac{w(r_{ij})}{r_{ij}},
\qquad
x^{(2)}_s = \frac{1}{k} \sum_j \left[ \frac{\sqrt{w(r_{ij}) w(r_{il})}}{r_{jl}} \right]_{(s)},
\qquad
w(r) = \left( 1 - \frac{r^2}{r_c^2} \right)^2
$$

其中 [·]<sub>(s)</sub> 是对 j 的其他近邻 l 取的第 s 大值，s = 1 … k − 1。原子在截断半径内缺少的近邻记为零。描述符有 2k − 1 个值，与元素无关。

N 个点 x<sub>i</sub>（例如训练集中所有原子的描述符）的熵，以及一个点 y 相对于它们的信息增益，是在每个点处放一个带宽为 h 的高斯密度所得到的量：

$$
H = -\frac{1}{N} \sum_{i=1}^{N} \ln \left[ \frac{1}{N} \sum_{j=1}^{N} e^{-|x_i - x_j|^2 / 2h^2} \right],
\qquad
\delta H(y) = -\ln \sum_{j=1}^{N} e^{-|y - x_j|^2 / 2h^2}
$$

当所有点都相同时 H 为零，当任意两点都不靠近时为 ln N。新的点填充新区域时 H 增大，新的点落在已有的点之间时 H 趋于平稳；它可能略有下降，因为加在其他点之间的点会提高该处的密度。位于参考点之间的点 δH 为负，远离参考点的点 δH 为正，并按到最近参考点距离的平方增大。QUESTS 发现，模型的误差随结构中各环境相对于训练集的 δH 增大：δH > 0 标出模型在外推的地方。一个集合中相对于另一个集合的 δH 不大于零的原子所占比例，就是 QUESTS 的重叠度。

带宽 0.015 Å⁻¹ 是 QUESTS 为其描述符在截断半径 5 Å、32 个近邻时选定的值。其他描述符（例如 [SOAP](soap.md)）的点需要以其自身单位给出的带宽。只有描述符和带宽都相同时，熵和增益才能相互比较。

## 参数 { #parameters }

`QUESTS(cutoff=5.0, num_neighbors=32)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | 5.0 | Å | 截断半径 r<sub>c</sub>，须大于零 |
| `num_neighbors` | int32 | 32 | | 最近邻个数 k，至少为 1 |

`descriptors(system, *, neighbors=None, progress=None, cancel=None)` 接受一个体系，并可选地接受一个范围达到 `cutoff` 的[近邻列表](../structures/neighbor.md)。`dimension` 是每个原子的数值个数，即 2 `num_neighbors` − 1。

`entropy(points, bandwidth=0.015, *, progress=None, cancel=None)` 和 `information_gain(points, reference, bandwidth=0.015, *, progress=None, cancel=None)`：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `points` | (N, D) float64 | | 各个点，例如训练集中原子的描述符，对 `information_gain` 则可以是新结构中原子的描述符 |
| `reference` | (K, D) float64 | | 作为衡量基准的点，例如训练集中原子的描述符 |
| `bandwidth` | float64 | 0.015 | 高斯函数的宽度 h，单位与点相同 |

两者都把每个点与每个参考点比较，即 N² 或 NK 个距离，在 `get_num_threads()` 个线程上计算。

## 结果 { #results }

| 调用 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `descriptors(system)` | (N, dimension) float64 | Å⁻¹ | 先是 x<sup>(1)</sup> 的 k 个值（由近到远），然后是 x<sup>(2)</sup> 的 k − 1 个值（由大到小） |
| `entropy(points)` | float64 | nat | 这些点的熵 H |
| `information_gain(points, reference)` | (N,) float64 | nat | 每个点相对于参考点的 δH |

这些值与作者的 [QUESTS 软件包](https://github.com/dskoda/quests)一致，但有以下差异：

- `information_gain` 从最近的参考点起算，因此在远离所有参考点处仍为有限值；QUESTS 则因每个高斯函数都小于最小的双精度数而给出无穷大。
- 当一个原子的第 k 个和下一个近邻距离相同时（例如在完美晶体中），第二部分取决于取了哪一个：MDAPY 按原子、再按周期镜像选取，QUESTS 按其搜索顺序选取，因此两者在这种情况下可能不同。经随机扰动的原子（训练集中即如此）不存在这种简并。
- 对只在部分方向上周期的盒子，MDAPY 沿这些方向计入周期镜像；QUESTS 把并非所有方向都周期的盒子当作非周期处理。
- QUESTS 把原子的分数坐标舍入到 12 位数字。

## 错误 { #errors }

当截断半径不是大于零的有限值，或 `num_neighbors` 不是至少为 1 的整数时，`QUESTS` 抛出 `InvalidParameter`；当近邻列表是为其他位置构建的，或范围小于 `cutoff` 时，`descriptors` 抛出该异常。当点不是至少含一个点的 (N, D) 数组、数值非有限、点与参考点的 D 不同，或带宽不大于零时，`entropy` 和 `information_gain` 抛出该异常。

!!! quote "请引用"
    [Schwalbe-Koda et al. (2025)](../reference/references.md#schwalbe-koda2025)

## 另见 { #see-also }

- [不确定度与新颖度](uncertainty.md)：构型到训练集的距离，以及模型委员会的离散度。
- [挑选构型](selection.md)。
- [扰动结构](perturbation.md)。

<!-- translated from 3e644e872f69 -->
