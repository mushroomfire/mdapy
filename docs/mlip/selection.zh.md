# 用最远点采样挑选构型

向训练集加入与已有构型不同的构型，训练集增长得最好。`structure_descriptors` 给出每个构型中原子描述符的平均值，描述符来自 [MIRAP](../simulation/potentials/mirap.md) 或 NEP 模型，或适用于任意结构的 [SOAP](soap.md)；`farthest_point_sampling` 挑选覆盖描述符空间的构型，`principal_components` 把它们投影到平面上以便查看。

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

*使用 S 档通用 MIRAP 模型的硅：由轻微扰动的金刚石晶体组成的训练集（蓝色）和分为四组的 200 个候选构型，其原子位移为 0.05 到 0.4 Å（灰色，自上而下；第一组的应变使它向两侧散开）。最远点采样挑选离训练集最远且彼此最远的构型：在挑出的 50 个中，有 40 个取自位移最大的那一组，其余三组分别为 5、1 和 4 个。*

NEP 模型和 SOAP 的描述符对多个构型同时计算，[`set_num_threads`](../structures/parallelism.md) 的每个线程处理一个构型，每个构型的结果与单独计算时相同；其他模型的描述符则逐个构型计算。

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `structure_descriptors(frames, calculator)` | 构型，以及任何带 `descriptors(system)` 的对象，例如 [MIRAP](../simulation/potentials/mirap.md)、[NEP](../simulation/potentials/nep.md) 或 [SOAP](soap.md) |
| `farthest_point_sampling(points, count, *, start=0, selected=None)` | (M, D) 个候选点、挑选的数目、第一个选中的点（`None`：离 `selected` 最远的点），以及此前已选的 (K, D) 个点 |
| `principal_components(points, count=2)` | (M, D) 个点（两个或更多），以及保留的主成分数（至多为 D） |

这些点可以是构型或原子的描述符，也可以是任何其他特征。

## 结果 { #results }

`structure_descriptors` 返回 (F, D) 数组。`farthest_point_sampling` 按挑选顺序返回选中点的 int64 索引。`principal_components` 返回一个 `PrincipalComponents`：

| 属性 | 含义 |
|---|---|
| `projection` | (M, count) 各点沿主成分的坐标 |
| `components` | (count, D) 按方差递减排列的单位向量，每个向量中绝对值最大的元素取正 |
| `variance` | (count,) 沿每个主成分的方差 |
| `ratio` | (count,) 占总方差的比例 |
| `mean` | (D,) 各点的平均值 |
| `transform(points)` | 其他点沿同样主成分的坐标 |

## 错误 { #errors }

当点不是 (M, D) 形状、数目不在 0 到 M 之内或超过互不相同（且与 `selected` 不同）的点数、起点不在这些点之内，或 `start=None` 而没有 `selected` 时，`farthest_point_sampling` 抛出 `InvalidParameter`。当点少于两个或 `count` 不在 1 到 D 之内时，`principal_components` 抛出该异常。

## 定义 { #definition }

最远点采样在第一个点之后，每次选取到已选点（或 `selected` 中的点）的最近距离最大的那个点：

$$
i_{k+1} = \arg\max_i \min_{j \in S_k} \lVert \mathbf{x}_i - \mathbf{x}_j \rVert ,
$$

其中 $\mathbf x_i$ 是各个点，即描述符的各行，$S_k$ 是 $k$ 步之后选中的点（含 `selected`），$i_{k+1}$ 是下一个点，从而使选中的点分布到整个集合。主成分是这 $M$ 个点的协方差矩阵 $\frac{1}{M-1} \sum_i (\mathbf{x}_i - \bar{\mathbf{x}})(\mathbf{x}_i - \bar{\mathbf{x}})^\mathsf{T}$ 的本征向量，其中 $\bar{\mathbf x}$ 是这些点的平均值；主成分按本征值递减排列，本征值即沿各主成分的方差。

<!-- translated from 089576ccb00e -->
