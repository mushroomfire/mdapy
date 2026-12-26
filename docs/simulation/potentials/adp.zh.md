# ADP

角度相关势（angular-dependent potential，ADP）在[嵌入原子法](eam.md)的基础上，增加了与键之间的夹角有关的项。`ADP(path)` 读取 LAMMPS 的 `pair_style adp` 所用的势函数文件，结果与 LAMMPS 相同：

<!-- skip-test -->
```python
from mdapy.calculators import ADP

potential = ADP("Ni.adp")
potential.elements, potential.cutoff
```

文件 [`Ni.adp`](https://github.com/lammps/lammps/blob/develop/potentials/Ni.adp) 是 LAMMPS 自带的，请把它复制到脚本所在的文件夹。下面的例子用它计算镍的广义层错能，也就是让晶体的一半相对于另一半，在 (111) 面上沿 [11-2] 方向滑动所需要的能量：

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
# 在 (111) 上沿 [11-2]，经过 1/6 [11-2] 处的层错并继续向前
fault = stacking_fault_energy(layers, potential, [a * np.sqrt(6) / 2, 0, 0], points=25)
with plot.style():
    fig, ax = plot.figure("single")
    plot.stacking_fault(fault, ax=ax)
    plot.save(fig, "images/adp", formats=("png",))
```

![用 ADP 计算的镍的广义层错能](images/adp.png)

*用 Mishin 等人的 ADP 计算的镍的广义层错能，在 (111) 面上沿 [11-2] 方向。*

第一个极大值是不稳定层错能，为 299 mJ/m²。它后面的极小值在滑移矢量的三分之一处，即 1/6 [11-2]，这是内禀层错，能量为 137 mJ/m²，测量值是 125 mJ/m²。

## 能量 { #the-energy }

ADP 在嵌入原子法的能量上，加上每个原子的近邻形成的偶极 $\mu_i$ 和四极 $\lambda_i$，它们与键之间的夹角有关：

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

势函数文件的前面部分是一个 `eam/alloy` 文件，后面是每个元素对的 u(r) 表和 w(r) 表。所有表的插值方法都与 EAM 相同。只有一点不同：密度超出表的末端时，`ADP` 的嵌入能保持最后一个值，与 LAMMPS 相同，而 `EAM` 的嵌入能会线性延续。

**原子的维里。** 每个原子对的能量和维里平分给两个原子。原子对的力不沿着键的方向，所以原子的维里不对称。与 LAMMPS 一样，它的 xy 分量，是把各个键的 x 分量乘以相应的力的 y 分量，再加起来。

## 参数 { #parameters }

| 参数 | 类型 | 含义 |
|---|---|---|
| `path` | str 或类路径对象 | 势函数文件 |
| `device` | str | `"cpu"`（默认），或者用 `"cuda"` 在 [GPU](../gpu.md) 上计算 |
| `precision` | str 或 `None` | `"mixed"`（GPU 上的默认值）或 `"double"`。CPU 总是用双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str | 势函数文件 |
| `elements` | str 元组 | 势函数的元素，按文件中的顺序 |
| `masses` | (E,) float64 | 各元素的质量（amu） |
| `cutoff` | float64 | 截断半径（Å） |

## 错误 { #errors }

文件无法读取，或者其中的名称不是元素时，`ADP` 抛出 `InvalidParameter`。文件不存在时，这个异常同时也是 `FileNotFoundError`。文件缺少下面的某一项，或者某一项有错时，抛出 `FileFormatError`：

- 元素的个数和名称；
- 表的信息行，即 Nrho drho Nr dr cutoff，其中 Nrho 和 Nr 至少为 5，其他的值必须是正数；
- 某种元素的原子序数和质量；
- 表中的数。文件必须包含所有的数，而且不能有不是数字的内容。

某个原子的元素没有对应的表时，`compute` 抛出 `InvalidParameter`。体系没有 `element` 列时，抛出 `MissingProperty`。

!!! quote "请引用"
    [Mishin、Mehl 和 Papaconstantopoulos (2005)](../../reference/references.md#mishin2005)，以及所用势函数的论文。

<!-- translated from 9fa66c458e95 -->
