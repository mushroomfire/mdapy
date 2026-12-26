# 用最远点采样挑选构型

分子动力学很快就能给出成千上万个构型，但它们大多很相似，而用 DFT 逐个标注又很昂贵。值得标注的是与已有构型差别最大的那些。有三个函数帮助找到它们：

- `structure_descriptors` 用一个向量描述每个构型，也就是其中各原子描述符的平均值。描述符可以来自 [MIRAP](../simulation/potentials/mirap.md) 或 NEP 模型，没有模型时可以用 [SOAP](soap.md)。
- `farthest_point_sampling` 挑出远离训练集、彼此也相距很远的构型。
- `principal_components` 把这些向量投影到平面上，便于查看挑选的结果。

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP
from mdapy.io import read_trajectory, write
from mdapy.mlip import (
    farthest_point_sampling,
    principal_components,
    structure_descriptors,
)
from mdapy.visualization import plot

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-s-omat.txt.xz
potential = MIRAP("mirap-s-omat.txt.xz")
train = read_trajectory("train.xyz")
candidates = read_trajectory("md.xyz")

old = structure_descriptors(train, potential)  # (F, D)
new = structure_descriptors(candidates, potential)

# 50 个远离训练集且彼此远离的候选构型
chosen = farthest_point_sampling(new, 50, start=None, selected=old)
write("add.xyz", [candidates[i] for i in chosen])

pca = principal_components(old, count=2)
pca.ratio  # 各主成分上的方差占比
with plot.style():
    fig, ax = plot.figure()
    ax.scatter(*pca.transform(new).T, s=4, color="0.75", label="candidates")
    ax.scatter(*pca.projection.T, s=4, label="train")
    ax.scatter(*pca.transform(new[chosen]).T, s=10, label="chosen")
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.legend()
    plot.save(fig, "images/selection", formats=("png",))
```

![由最远点采样挑选的构型](images/selection.png)

*硅构型的分布图，描述符来自 S 档的通用 MIRAP 模型。训练集（蓝色）由轻微扰动的金刚石晶体组成。200 个候选构型（灰色）分成四组，从上到下原子位移由 0.05 Å 增大到 0.4 Å。第一组因为有应变而向两侧散开。选中的 50 个构型中，有 40 个来自位移最大、离训练集最远的一组，其他三组分别有 5、1 和 4 个。*

使用 NEP 和 SOAP 时，`structure_descriptors` 同时处理多个构型，每个[线程](../structures/parallelism.md)一个。使用其他模型时逐个处理。

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `structure_descriptors(frames, calculator)` | 构型，以及带有 `descriptors(system)` 方法的对象，例如 [MIRAP](../simulation/potentials/mirap.md)、[NEP](../simulation/potentials/nep.md) 或 [SOAP](soap.md) |
| `farthest_point_sampling(points, count, *, start=0, selected=None)` | `points`：(M, D) 个候选点。`count`：挑选多少个。`start`：第一个选中的点的索引，设为 `None` 时取离 `selected` 最远的点。`selected`：已有的 (K, D) 个点 |
| `principal_components(points, count=2)` | `points`：两个或更多点，(M, D)。`count`：保留的主成分数，最大为 D |

传入 `selected` 时，请同时设 `start=None`。否则总会选中第一个候选点，即使它与已有的构型很接近。

这些点可以是构型或原子的描述符，也可以是任何其他特征。

## 结果 { #results }

`structure_descriptors` 返回 (F, D) 数组。`farthest_point_sampling` 返回选中的点的 int64 索引，按选中的先后排列。`principal_components` 返回一个 `PrincipalComponents`：

| 属性 | 含义 |
|---|---|
| `projection` | (M, count) 各点沿主成分的坐标 |
| `components` | (count, D) 按方差递减排列的单位向量，每个向量中绝对值最大的元素取正 |
| `variance` | (count,) 沿每个主成分的方差 |
| `ratio` | (count,) 占总方差的比例 |
| `mean` | (D,) 各点的平均值 |
| `transform(points)` | 其他点沿同样主成分的坐标 |

## 错误 { #errors }

以下情况 `farthest_point_sampling` 抛出 `InvalidParameter`：

- `points` 不是 (M, D)，或者含有非有限值；
- `count` 不在 0 到 M 之间，或 `start` 不是某个点的索引；
- `count` 大于互不相同、也与 `selected` 不同的点的个数；
- 设了 `start=None` 却没有给出 `selected`。

点少于两个、含有非有限值，或 `count` 不在 1 到 D 之间时，`principal_components` 抛出 `InvalidParameter`。

## 定义 { #definition }

选出第一个点之后，最远点采样每次都计算各点到最近的已选点（包括 `selected` 中的点）的距离，选取这个距离最大的点：

$$
i_{k+1} = \arg\max_i \min_{j \in S_k} \lVert \mathbf{x}_i - \mathbf{x}_j \rVert ,
$$

其中 $\mathbf x_i$ 是各个点，$S_k$ 是 $k$ 步之后选中的点加上 `selected`，$i_{k+1}$ 是下一个点。这样选中的点就会散布在整个数据集中。

主成分是 $M$ 个点的协方差矩阵 $\frac{1}{M-1} \sum_i (\mathbf{x}_i - \bar{\mathbf{x}})(\mathbf{x}_i - \bar{\mathbf{x}})^\mathsf{T}$ 的本征矢量，其中 $\bar{\mathbf x}$ 是这些点的平均值。它们按本征值从大到小排列，本征值就是沿该主成分的方差。

<!-- translated from 4c6fbf228e90 -->
