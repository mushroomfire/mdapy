# 共近邻参数

一个原子和它的每个近邻都有一些共同近邻，共近邻参数（CNP）衡量这些共同近邻排列得有多对称。它在完美的 fcc、bcc 和金刚石中为零，在缺陷和表面处很大。在 MDAPY 中它是 `CommonNeighborParameter` 类：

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

下面的例子用这个参数给多晶着色。晶体切成两半，以显示内部的晶界：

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

*由五个晶粒组成的铜多晶的一半，按共近邻参数着色。参数在晶粒内部为零（深蓝色），在晶界处达到 20 Å² 以上。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | 两个原子相距多远以内算作近邻 |

截断半径应该取在两个近邻壳层之间，与[共近邻分析](cna.md#parameters)一样。

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它的截断半径不能小于分析的截断半径。

## 结果 { #results }

`compute` 返回 `CommonNeighborParameterResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `cnp` | (N,) float64 | Å² | 每个原子的参数，也是列 `cnp`；没有近邻的原子为 NaN |

## 错误 { #errors }

如果截断半径不是正数，构造函数会抛出 `InvalidParameter`。如果近邻列表不属于这个体系，或者截断半径不够，`compute` 会抛出该异常。

## 定义 { #definition }

原子 $i$ 在截断半径内有 $N_i$ 个近邻 $j$。如果一个原子到 $i$ 和 $j$ 的距离都小于截断半径，它就是两者的共同近邻 $k$。记 $\mathbf r_{ik} = \mathbf x_i - \mathbf x_k$，参数为

$$
Q_i = \frac{1}{N_i} \sum_{j} \Bigl| \sum_{k} (\mathbf r_{ik} + \mathbf r_{jk}) \Bigr|^2 .
$$

它在完美的 fcc、bcc 和金刚石中为零。对于晶格常数为 $a$ 的理想 hcp，截断半径在第一和第二壳层之间时，它是 $2a^2/3$。

## 另见 { #see-also }

- [中心对称参数](csp.md)需要的是近邻的数目，而不是截断半径。

!!! quote "请引用"
    [Tsuzuki et al. (2007)](../reference/references.md#tsuzuki2007)。

<!-- translated from f5fe520d3e90 -->
