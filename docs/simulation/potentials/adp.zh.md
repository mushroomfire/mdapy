# ADP

<!-- skip-test -->
```python
from mdapy.calculators import ADP

potential = ADP("Ni.adp")
potential.elements, potential.cutoff
```

使用 LAMMPS 的势函数 [`Ni.adp`](https://github.com/lammps/lammps/blob/develop/potentials/Ni.adp)，放在同一文件夹中。镍在 (111) 面上沿 [11-2] 方向的广义层错能：

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.simulation import minimize
from mdapy.properties.defects import stacking_fault_energy
from mdapy.visualization import plot

cell = build_crystal("fcc", 3.52, elements="Ni")
a = minimize(cell, potential, cell="full", max_stress=1e-4).system.box.matrix[0, 0]
layers = build_crystal(
    "fcc",
    a,
    elements="Ni",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(2, 3, 4),
)
# 在 (111) 上沿 [11-2]，经六分之一处的层错并继续向前
fault = stacking_fault_energy(layers, potential, [a * np.sqrt(6) / 2, 0, 0], points=25)
with plot.style():
    fig, ax = plot.figure("single")
    plot.stacking_fault(fault, ax=ax)
    plot.save(fig, "images/adp", formats=("png",))
```

![ADP 势给出的镍广义层错能](images/adp.png)

*Mishin 等人的 ADP 势给出的镍：本征层错位于路径的三分之一处，即 1/6 [11-2]，能量 137 mJ/m²，接近实测的 125 mJ/m²；它之前的不稳定层错能为 299 mJ/m²。*

`ADP(path)` 读取 LAMMPS `pair_style adp` 的势函数文件，并按 LAMMPS 的方式计算：即[嵌入原子法](eam.md)加上每个原子近邻的偶极和四极项，使能量依赖于键之间的夹角，

$$
E_i = F(\bar\rho_i) + \frac{1}{2} \sum_{j} \phi(r_{ij})
+ \frac{1}{2} \sum_\alpha (\mu_i^\alpha)^2
+ \frac{1}{2} \sum_{\alpha \beta} (\lambda_i^{\alpha\beta})^2
- \frac{1}{6} \nu_i^2,
$$

$$
\mu_i^\alpha = \sum_j u(r_{ij}) r_{ij}^\alpha,
\qquad
\lambda_i^{\alpha\beta} = \sum_j w(r_{ij}) r_{ij}^\alpha r_{ij}^\beta,
\qquad
\nu_i = \sum_\alpha \lambda_i^{\alpha\alpha}.
$$

文件是一个 `eam/alloy` 文件，后接每对元素的 u(r) 表和 w(r) 表，所有表都按 EAM 的表的方式插值。超出表范围时，嵌入能保持其最后一个值（与 LAMMPS 相同），这与 `EAM` 线性延续的做法不同。

## 参数 { #parameters }

| 参数 | 类型 | 含义 |
|---|---|---|
| `path` | str 或类路径对象 | 势函数文件 |
| `device` | str | `"cpu"`，或用 `"cuda"` 在 NVIDIA GPU 上计算：见[在 GPU 上](../gpu.md) |
| `precision` | str 或 `None` | 在 GPU 上为 `"mixed"`（默认）或 `"double"`；CPU 只以双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str | 势函数文件 |
| `elements` | str 元组 | 势函数的元素，按文件中的顺序 |
| `masses` | (E,) float64 | 它们的质量（amu） |
| `cutoff` | float64 | 截断半径，单位 Å |

每对原子的能量及其维里由两个原子平分。其力不沿键方向，因此原子维里不对称；与 LAMMPS 一致，其 xy 分量是各键的 x 分量乘以其力的 y 分量之和。

## 错误 { #errors }

当文件缺少元素数目及名称、表信息行（Nrho drho Nr dr cutoff，其中 Nrho 和 Nr 至少为 5、其余为正），或某元素的原子序数和质量时，`ADP` 抛出 `FileFormatError`；当文件无法读取（文件不存在时该异常同时也是 `FileNotFoundError`）、名称不是元素，或原子的元素没有对应的表时，抛出 `InvalidParameter`。

!!! quote "请引用"
    [Mishin, Mehl and Papaconstantopoulos (2005)](../../reference/references.md#mishin2005)，以及所用势函数的论文。

<!-- translated from ab1a642f5333 -->
