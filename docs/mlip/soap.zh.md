# SOAP 描述符

`SOAP` 给出每个原子的原子位置平滑重叠（smooth overlap of atomic positions）：一个描述其周围环境的向量，对环境经旋转、平移或重新排序后的副本保持相同，与生成结构时用的势函数无关。它是 MDAPY 训练集工具的默认描述符：[构型的挑选](selection.md)和构型分布图使用它的方式，与使用 MIRAP 或 NEP 模型的描述符相同。其数值与 DScribe 采用默认高斯径向函数的 SOAP 一致。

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

![按 SOAP 排布的三种结构的构型](images/soap.png)

*三种结构的六十个铜构型，每个构型受 0.05 到 0.1 Å 的扰动和约 1 % 的应变，按其原子平均 SOAP（归一化为单位向量）的前两个主成分排布：hcp 单独分开，fcc 和 bcc 彼此相邻，各自因应变和扰动而散开。*

## 参数 { #parameters }

`SOAP(species, cutoff=5.0, *, n_max=8, l_max=6, sigma=0.5, crossover=True)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `species` | str 序列 | | | 元素；每个原子都必须是其中之一，使不同成分的体系共用同一种排列方式 |
| `cutoff` | float64 | 5.0 | Å | 径向函数的截断半径，须大于 1 Å |
| `n_max` | int32 | 8 | | 径向函数的个数 |
| `l_max` | int32 | 6 | | 球谐函数的最高阶数，至多为 20 |
| `sigma` | float64 | 0.5 | Å | 每个近邻上高斯函数的宽度 |
| `crossover` | bool | `True` | | 保留两种不同元素密度的乘积；不保留时描述符长度随元素数目增长，而不是随其平方增长 |

`descriptors(system, *, neighbors=None, progress=None, cancel=None)` 接受一个带 `element` 列（元素须在 species 中）的体系，并可选地接受一个范围达到 `reach` 的[近邻列表](../structures/neighbor.md)。属性 `reach` 是近邻的作用范围：`cutoff` 加上近邻的高斯函数衰减到千分之一所经的距离，即 3.72 `sigma`。`dimension` 是每个原子的数值个数。

## 结果 { #results }

一个 (N, `dimension`) float64 数组：对每个原子，按每对元素（按原子序数排列，每对一次）、每个阶数 l、每对径向函数（同一种元素内第二个从第一个起取）给出功率谱。只有一种元素的环境有 (n_max (n_max + 1) / 2) (l_max + 1) 个值；S 种元素有 (S n_max)(S n_max + 1) / 2 (l_max + 1) 个值，不带 `crossover` 时则是单一元素时个数的 S 倍。这些数值及其顺序与 DScribe 的 `SOAP` 一致，条件是采用相同的 species、`n_max`、`l_max` 和 `sigma`，`r_cut` 取 `cutoff`，`crossover=False` 对应 `compression={"mode": "crossover"}`。

数值随截断半径内的近邻数增大，因此更密或受应变的结构向量更长；如上例那样除以各自的长度后，向量比较的是环境的形状，其点积就是两个原子或两个构型之间常用的 SOAP 核。

## 错误 { #errors }

当没有元素、元素未知或重复、`cutoff` 不大于 1 Å、`n_max` 小于 1、`l_max` 不在 0 到 20 之间、`sigma` 不为正，或在很短的截断半径内放了过多径向函数以致它们线性相关时，`SOAP` 抛出 `InvalidParameter`。当没有元素列时，`descriptors` 抛出 `MissingProperty`；当某个原子的元素不在 species 中时，抛出 `InvalidParameter`。

## 定义 { #definition }

原子 i 周围元素 Z 的近邻密度，是在每个近邻上放一个宽度为 σ 的高斯函数，原子自身也包括在内：

$$
\rho^Z_i(\mathbf r) = \sum_{j \in Z,\; r_{ij} < r_\text{cut} + 3.72\sigma} e^{-|\mathbf r - \mathbf r_{ij}|^2 / 2\sigma^2},
$$

求和遍历元素 $Z$ 的原子 $j$，它们相对原子 $i$ 的位置矢量为 $\mathbf r_{ij}$，长度为 $r_{ij}$，$r_\text{cut}$ 为 `cutoff`，$\sigma$ 为 `sigma`。该密度在径向函数 $g_{nl}$（$n$ 从 1 到 `n_max`）和阶数 $l$ 至多为 `l_max` 的实球谐函数 $Y_{lm}$ 上的系数为 $c^Z_{nlm} = \int g_{nl}(r)\, Y_{lm}(\hat{\mathbf r})\, \rho^Z_i(\mathbf r)\, d\mathbf r$，其中 $\hat{\mathbf r}$ 是 $\mathbf r$ 的方向；元素对 $Z_1$、$Z_2$ 和径向函数对 $n$、$n'$ 的功率谱为

$$
p^{Z_1 Z_2}_{n n' l} = \pi \sqrt{\frac{8}{2l + 1}} \sum_{m=-l}^{l} c^{Z_1}_{nlm}\, c^{Z_2}_{n'lm}.
$$

每个 $l$ 的径向函数由 `n_max` 个高斯函数 $r^l e^{-\alpha_k r^2}$ 构成，指数 $\alpha_k$ 使它们分别在从 1 Å 到 `cutoff` 的 `n_max` 个长度处衰减到千分之一，再用 Löwdin 对称正交化使之正交归一；采用这样的函数，对 r 的积分有解析形式，因此没有任何积分是近似计算的。

## 另见 { #see-also }

- [挑选构型](selection.md)，包括 `structure_descriptors`、`farthest_point_sampling` 和 `principal_components`。
- [NEP](../simulation/potentials/nep.md)，它的 `descriptors` 用法相同。

!!! quote "请引用"
    [Bartók, Kondor and Csányi (2013)](../reference/references.md#bartok2013)；这里采用的约定请引用 [Himanen et al. (2020)](../reference/references.md#himanen2020)。

<!-- translated from 7e2394d0dcaf -->
