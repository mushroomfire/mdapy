# SOAP 描述符

要比较原子环境，先要用数字来描述它们。`SOAP`（smooth overlap of atomic positions，原子位置平滑重叠）为每个原子计算一个这样的向量。旋转或平移结构、改变原子的顺序，向量都不变。

SOAP 不需要训练好的模型，所以从一开始就能用来[挑选构型](selection.md)，或者画出数据集的分布图。MIRAP 和 NEP 模型的描述符也有同样的用途。这里的值与 DScribe 用默认的高斯径向函数算出的 SOAP 相同。

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.mlip import SOAP, principal_components, structure_descriptors
from mdapy.visualization import plot

soap = SOAP(["Cu"], cutoff=5.0, n_max=8, l_max=6, sigma=0.5)
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
soap.descriptors(copper).shape  # (108, 252)：每个原子一行
soap.dimension  # 252

# fcc、hcp 和 bcc 铜各二十个构型，经随机扰动并施加应变
rng = np.random.default_rng(0)
cells = {
    "fcc": build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3)),
    "hcp": build_crystal("hcp", 2.556, elements="Cu", repeat=(4, 3, 3)),
    "bcc": build_crystal("bcc", 2.87, elements="Cu", repeat=(4, 4, 4)),
}
frames, names = [], []
for name, cell in cells.items():
    for _ in range(20):
        box = mp.Box(cell.box.matrix @ (np.eye(3) + rng.normal(0, 0.01, (3, 3))))
        strained = cell.with_box(box, scale_positions=True)
        noise = rng.normal(0, rng.uniform(0.05, 0.1), (len(cell), 3))
        frames.append(strained.with_columns(positions=strained["positions"] + noise))
        names.append(name)

points = structure_descriptors(frames, soap)  # 每个构型中各原子的平均值
# SOAP 向量的长度随密度增大；归一化为单位向量后比较的是形状
points /= np.linalg.norm(points, axis=1, keepdims=True)
pca = principal_components(points, count=2)
with plot.style():
    fig, ax = plot.figure()
    for name in cells:
        mine = np.array(names) == name
        ax.scatter(*pca.projection[mine].T, s=8, label=name)
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.legend()
    plot.save(fig, "images/soap", formats=("png",))
```

![三种结构的构型按 SOAP 的分布](images/soap.png)

*铜的六十个构型，三种结构各二十个，画在它们的 SOAP 的前两个主成分上。原子位移为 0.05 到 0.1 Å，盒子应变约 1 %。每个构型的向量是其中各原子的平均值，再除以自身的长度。hcp 构型与其他构型分开，fcc 构型则紧挨着 bcc 构型。*

## 参数 { #parameters }

`SOAP(species, cutoff=5.0, *, n_max=8, l_max=6, sigma=0.5, crossover=True)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `species` | str 序列 | | | 元素。每个原子都必须是其中之一。请列出数据集中的所有元素，这样所有构型的向量才能互相比较 |
| `cutoff` | float64 | 5.0 | Å | 径向函数的截断半径，须大于 1 Å |
| `n_max` | int32 | 8 | | 径向函数的个数 |
| `l_max` | int32 | 6 | | 球谐函数的最高阶数，最大为 20 |
| `sigma` | float64 | 0.5 | Å | 每个近邻上高斯函数的宽度 |
| `crossover` | bool | `True` | | 是否保留两种不同元素的密度的乘积。不保留时，向量长度与元素数成正比；保留时，大约与元素数的平方成正比 |

`descriptors(system, *, neighbors=None, progress=None, cancel=None)` 计算带 `element` 列的体系的描述符。如果已经有[近邻列表](../structures/neighbor.md)，而且范围不小于 `reach`，可以直接传入。

属性 `reach` 等于 `cutoff` 加上 3.72 倍的 `sigma`，后一段是近邻的高斯函数衰减到千分之一的距离。属性 `dimension` 是每个原子的值的个数。

## 结果 { #results }

`descriptors` 返回 (N, `dimension`) 的 float64 数组，即每个原子的功率谱。这些值先按元素对排列，再按阶数 l，最后按径向函数对。元素按原子序数排列，每个元素对只出现一次。在同一种元素内，每个径向函数对也只出现一次。

只有一种元素时，共有 (n_max (n_max + 1) / 2) (l_max + 1) 个值。有 S 种元素时，共有 (S n_max)(S n_max + 1) / 2 (l_max + 1) 个值；如果不用 `crossover`，则是一种元素时的 S 倍。

DScribe 的 `SOAP` 在 `species`、`n_max`、`l_max` 和 `sigma` 相同、`r_cut` 等于 `cutoff` 时给出同样的值，顺序也相同。要对应 `crossover=False`，请给它传入 `compression={"mode": "crossover"}`。

**比较单位向量。** 截断半径内的近邻越多，值就越大，所以结构越密，向量越长。像上面那样把向量除以自身的长度，比较的就是环境的形状。两个这样的向量的点积就是常用的 SOAP 核。

## 错误 { #errors }

以下情况 `SOAP` 抛出 `InvalidParameter`：

- `species` 为空，含有未知元素，或者同一元素出现两次；
- `cutoff` 不大于 1 Å，或 `sigma` 不是正数；
- `n_max` 小于 1，或 `l_max` 不在 0 到 20 之间；
- 截断半径太短而径向函数太多，以至于它们线性相关。

体系没有 `element` 列时，`descriptors` 抛出 `MissingProperty`。有原子的元素不在 `species` 中时，它抛出 `InvalidParameter`。

## 定义 { #definition }

在原子 i 周围，每个元素为 Z 的近邻上都有一个宽度为 σ 的高斯函数。如果原子 i 自己也是这种元素，它上面也有一个。这些高斯函数之和就是该元素的密度：

$$
\rho^Z_i(\mathbf r) = \sum_{j \in Z,\; r_{ij} < r_\text{cut} + 3.72\sigma} e^{-|\mathbf r - \mathbf r_{ij}|^2 / 2\sigma^2}.
$$

求和遍历元素 $Z$ 的原子 $j$，从原子 $i$ 指向它的向量为 $\mathbf r_{ij}$，长度为 $r_{ij}$。$r_\text{cut}$ 是 `cutoff`，$\sigma$ 是 `sigma`。密度用径向函数 $g_{nl}$（$n$ 从 1 到 `n_max`）和阶数 $l$ 不超过 `l_max` 的实球谐函数 $Y_{lm}$ 展开。记 $\hat{\mathbf r}$ 为 $\mathbf r$ 的方向，展开系数为

$$
c^Z_{nlm} = \int g_{nl}(r)\, Y_{lm}(\hat{\mathbf r})\, \rho^Z_i(\mathbf r)\, d\mathbf r.
$$

元素 $Z_1$ 和 $Z_2$、径向函数 $n$ 和 $n'$ 的功率谱为

$$
p^{Z_1 Z_2}_{n n' l} = \pi \sqrt{\frac{8}{2l + 1}} \sum_{m=-l}^{l} c^{Z_1}_{nlm}\, c^{Z_2}_{n'lm}.
$$

每个 $l$ 的径向函数都是 `n_max` 个高斯函数 $r^l e^{-\alpha_k r^2}$ 的组合。从 1 Å 到 `cutoff` 取 `n_max` 个距离，选取指数 $\alpha_k$ 使各高斯函数分别在这些距离上衰减到千分之一。组合系数由 Löwdin 对称正交归一化得到，使径向函数正交归一。这样对 r 的积分有解析表达式，MDAPY 不需要近似计算任何积分。

## 另见 { #see-also }

- [挑选构型](selection.md)在 `structure_descriptors`、`farthest_point_sampling` 和 `principal_components` 中使用这些描述符。
- [NEP](../simulation/potentials/nep.md) 和 [MIRAP](../simulation/potentials/mirap.md) 也有 `descriptors` 方法。

!!! quote "请引用"
    [Bartók, Kondor and Csányi (2013)](../reference/references.md#bartok2013)；这里采用的约定来自 [Himanen et al. (2020)](../reference/references.md#himanen2020)。

<!-- translated from 70156e4da13c -->
