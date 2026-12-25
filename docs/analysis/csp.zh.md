# 中心对称参数

`CentroSymmetryParameter` 度量每个原子的近邻偏离成对反向排列的程度：完美 fcc 和 bcc 中为零，表面、位错芯和层错处大。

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

在位错周围，层错和不全位错清晰可见：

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

*铜中弛豫后的刃位错，从滑移面上方观察，只显示参数大于 0.5 Å² 的原子：两个 Shockley 不全位错的芯（紫色，约 1.7 Å²）之间是层错（黄色，约 5.7 Å²）。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `num_neighbors` | int32 | 12 | | 最近邻数 $N$，须为偶数：fcc 取 12，bcc 取 8 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须包含每个原子的 `num_neighbors` 个最近邻。

## 结果 { #results }

返回 `CentroSymmetryResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `csp` | (N,) float64 | Å² | 每个原子的参数；同时是其列 `csp` |

## 错误 { #errors }

`num_neighbors` 为奇数或小于 2 时，构造函数抛出 `InvalidParameter`；近邻列表不包含 `num_neighbors` 个最近邻，或没有周期方向的体系的原子数不超过 `num_neighbors` 时，`compute` 抛出该异常。

## 定义 { #definition }

原子的 $N$ 个最近邻相对它位于 $\mathbf r_1, \dots, \mathbf r_N$ 处，每一对 $(a, b)$ 给出 $|\mathbf r_a + \mathbf r_b|^2$，对反向的近邻它为零。参数是这些值中最小的 $N/2$ 个之和。它在完美 fcc 和 bcc 中为零，对晶格常数为 $a$ 的理想 hcp 的十二个近邻为 $a^2$。

取最小值之和是 LAMMPS `compute centro/atom` 的定义；它可能让一个近邻出现在两对中。

## 另见 { #see-also }

- LAMMPS [`compute centro/atom`](https://docs.lammps.org/compute_centro_atom.html)。

!!! quote "请引用"
    [Kelchner et al. (1998)](../reference/references.md#kelchner1998)。

<!-- translated from 69f91b13a1eb -->
