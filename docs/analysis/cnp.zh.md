# 共近邻参数

`CommonNeighborParameter` 度量每个原子与其近邻的公共近邻排布有多对称：在完美 fcc、bcc 和金刚石中为零，缺陷和表面处大，对任意结构都有定义。

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.identify import CommonNeighborParameter

# 由 4 x 4 x 4 个立方晶胞构成、缺一个原子的 fcc 铜
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
system = crystal.filter(np.arange(len(crystal)) > 0)

result = CommonNeighborParameter(cutoff=3.0).compute(system)
result.cnp.max()  # Å^2，位于空位的近邻处
system = system.with_columns(result)  # 列 'cnp'
```

用于一个多晶，切成两半以显示内部的晶界：

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import render

grains = build_polycrystal(
    build_crystal("fcc", 3.615, elements="Cu"), mp.Box(50.0), 5, seed=4
)
cnp = CommonNeighborParameter(cutoff=3.08).compute(grains).cnp
render(grains, "images/cnp.png", atoms=grains["positions"][:, 0] < 25, color=cnp,
       colormap="plasma", value_range=(0, 20), width=800, height=600, legend="CNP (Å²)")  # fmt: skip
```

![多晶的共近邻参数](images/cnp.png)

*晶粒内部为零（深蓝色），晶界处可达 20 Å² 及更高。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | 近邻和公共近邻的距离小于它 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须达到截断半径。

## 结果 { #results }

返回 `CommonNeighborParameterResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `cnp` | (N,) float64 | Å² | 每个原子的参数，没有近邻的原子为 NaN；对应的列为 `cnp` |

## 错误 { #errors }

截断半径不为正时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常。

## 定义 { #definition }

对有 $N_i$ 个近邻 $j$ 的原子 $i$，$i$ 和 $j$ 的公共近邻 $k$ 是到两者距离都小于截断半径的原子。记 $\mathbf r_{ik} = \mathbf x_i - \mathbf x_k$，

$$
Q_i = \frac{1}{N_i} \sum_{j} \Bigl| \sum_{k} (\mathbf r_{ik} + \mathbf r_{jk}) \Bigr|^2 .
$$

它在完美 fcc、bcc 和金刚石中为零；对晶格常数为 $a$ 的理想 hcp，截断半径取在其第一、第二壳层之间时为 $2a^2/3$。与[中心对称参数](csp.md)不同，它需要的是截断半径而不是近邻数。

!!! quote "请引用"
    [Tsuzuki et al. (2007)](../reference/references.md#tsuzuki2007)。

<!-- translated from 1637b5a179ad -->
