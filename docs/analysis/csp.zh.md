# 中心对称参数

中心对称参数衡量一个原子的近邻偏离两两相对的程度。在完美的 fcc 和 bcc 晶体中，每个近邻的正对面都有另一个近邻，参数为零。在表面、位错芯和层错处，参数很大，所以用它可以很快显示出这些缺陷。在 MDAPY 中它是 `CentroSymmetryParameter` 类：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.identify import CentroSymmetryParameter

# 由 4 x 4 x 4 个立方晶胞构成、缺一个原子的 fcc 铜
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
system = crystal.filter(np.arange(len(crystal)) > 0)

result = CentroSymmetryParameter(num_neighbors=12).compute(system)
result.csp.max()  # Å^2，位于空位的近邻处
system = system.with_columns(result)  # 列 'csp'
```

下面的例子显示弛豫后的刃位错的层错和两个不全位错：

```python
from mdapy.build import build_crystal, edge_dislocation
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import render, write_png

cell = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)]
)
edge = edge_dislocation(cell, (30, 6, 12))
relaxed = minimize(edge, EAM.zhou(["Cu"]), max_force=1e-3, max_steps=3000).system
csp = CentroSymmetryParameter().compute(relaxed).csp

z = relaxed["positions"][:, 2]
shown = (csp > 0.5) & (np.abs(z - z.mean()) < 15)  # 不含自由表面
write_png(
    "images/csp.png",
    render(relaxed, atoms=shown, color=csp, colormap="plasma", value_range=(0, 6),
           view="top", width=1000, height=500, legend="CSP (Å²)"),
)  # fmt: skip
```

![扩展位错周围的中心对称参数](images/csp.png)

*铜中弛豫后的刃位错，从滑移面上方观察。只画出参数大于 0.5 Å² 的原子。层错（黄色，4.6 到 6.5 Å²）位于两个 Shockley 不全位错的芯（紫色，小于 2 Å²）之间。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `num_neighbors` | int32 | 12 | | 最近邻的数目 $N$，必须是偶数：fcc 取 12，bcc 取 8 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它必须包含每个原子的 `num_neighbors` 个最近邻。

## 结果 { #results }

`compute` 返回 `CentroSymmetryResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `csp` | (N,) float64 | Å² | 每个原子的参数，也是列 `csp` |

## 错误 { #errors }

如果 `num_neighbors` 是奇数或小于 2，构造函数会抛出 `InvalidParameter`。遇到下面的情况，`compute` 会抛出该异常：

- 近邻列表不属于这个体系，或者没有包含每个原子的 `num_neighbors` 个最近邻；
- 体系没有周期方向，而且原子数不超过 `num_neighbors`。

## 定义 { #definition }

原子的 $N$ 个最近邻相对它位于 $\mathbf r_1, \dots, \mathbf r_N$。对于其中每一对 $(a, b)$，MDAPY 计算 $|\mathbf r_a + \mathbf r_b|^2$，两个近邻正好相对时它为零。参数是这些值中最小的 $N/2$ 个之和。

在完美的 fcc 和 bcc 中，参数为零。对于晶格常数为 $a$ 的理想 hcp，取十二个最近邻时，参数为 $a^2$。

LAMMPS 的 `compute centro/atom` 用的是同样的定义。按这个定义，一个近邻可以同时属于两对。

## 另见 { #see-also }

- LAMMPS 中同样的分析是 [`compute centro/atom`](https://docs.lammps.org/compute_centro_atom.html)。
- [共近邻参数](cnp.md)需要的是截断半径，而不是近邻的数目。

!!! quote "请引用"
    [Kelchner et al. (1998)](../reference/references.md#kelchner1998)。

<!-- translated from 095258a34502 -->
