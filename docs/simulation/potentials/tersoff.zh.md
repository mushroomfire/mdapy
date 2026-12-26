# Tersoff

```python
from pathlib import Path

from mdapy.calculators import Tersoff

# Tersoff (1989) 的硅，写成 LAMMPS 的 .tersoff 文件中的一行：
# m gamma lambda3 c d cos(theta0) n beta lambda2 B R D lambda1 A
Path("Si.tersoff").write_text(
    "Si Si Si 3.0 1.0 0.0 1.0039e5 16.217 -0.59825 0.78734\n"
    "         1.1e-6 1.7322 471.18 2.85 0.15 2.4799 1830.8\n"
)
potential = Tersoff("Si.tersoff")
potential.elements, potential.cutoff
```

用该势函数计算硅的声子，晶体先经弛豫：

```python
from mdapy.build import build_crystal
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize
from mdapy.visualization import plot

crystal = minimize(
    build_crystal("diamond", 5.43, elements="Si"),
    potential,
    cell="full",
    max_stress=1e-4,
).system
bands = phonons(primitive_cell(crystal), potential).band_structure(
    "fcc", connected=True
)
with plot.style():
    fig, ax = plot.figure("single")
    plot.band_structure(bands, ax=ax)
    plot.save(fig, "images/tersoff", formats=("png",))
```

![Tersoff 势给出的硅声子色散](images/tersoff.png)

*Tersoff 势的硅：金刚石晶体弛豫到 5.432 Å，Γ 点的光学声子达到 16 THz，高于实测的 15.5 THz。*

`Tersoff(path, elements=None)` 读取 LAMMPS `pair_style tersoff` 的势函数文件（metal 单位），并按 LAMMPS 的方式计算。能量是对键求和，每个键是两个原子的排斥加上它们之间被键序削弱的吸引；键序随原子其他近邻的数目及其键角而减小：

$$
E = \frac{1}{2} \sum_i \sum_{j \neq i} f_C(r_{ij}) \left[ f_R(r_{ij}) + b_{ij} f_A(r_{ij}) \right],
\qquad
b_{ij} = \left( 1 + \beta^n \zeta_{ij}^n \right)^{-1/2n},
\qquad
\zeta_{ij} = \sum_{k \neq i, j} f_C(r_{ik}) g(\theta_{ijk}) e^{\lambda_3^m (r_{ij} - r_{ik})^m}
$$

其中 $f_R = A e^{-\lambda_1 r}$，$f_A = -B e^{-\lambda_2 r}$，$g(\theta) = \gamma \left[ 1 + c^2/d^2 - c^2/(d^2 + (\cos\theta - \cos\theta_0)^2) \right]$，截断函数 $f_C$ 在 R − D 和 R + D 之间从 1 降到 0。

## 参数 { #parameters }

| 参数 | 类型 | 含义 |
|---|---|---|
| `path` | str 或类路径对象 | `.tersoff` 文件：每个元素三元组 i、j、k 有 14 个数 m、γ、λ3、c、d、cos θ0、n、β、λ2、B、R、D、λ1、A，占一行或多行 |
| `elements` | str 序列或映射 | 要使用的元素，相当于 LAMMPS `pair_coeff` 中文件名之后的名称；它们的每个三元组都需要有条目。映射把原子的元素对应到文件中的标签，例如对 `SiCGe.tersoff` 的标签用 `{"Si": "Si(D)", "C": "C"}`。默认使用文件中的全部元素 |
| `device` | str | `"cpu"`，或用 `"cuda"` 在 NVIDIA GPU 上计算：见[在 GPU 上](../gpu.md) |
| `precision` | str 或 `None` | 在 GPU 上为 `"mixed"`（默认）或 `"double"`；CPU 只以双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str | 势函数文件 |
| `elements` | str 元组 | 势函数的元素 |
| `cutoff` | float64 | 最大的 R + D，单位 Å |

键 i–j 的两体参数 n、β、λ2、B、R、D、λ1 和 A 取自条目 i j j；ζ<sub>ij</sub> 中原子 k 的三体参数 m、γ、λ3、c、d、cos θ0、R 和 D 取自条目 i j k。在键序固定时，排斥项和吸引项的能量与维里由键的两个原子平分，每个键角的维里由其三个原子分担，与 LAMMPS 的分配方式相同。对 [Green–Kubo](../../properties/green-kubo.md) 和 [HNEMD](../../properties/hnemd.md) 热导率的热流，这种分配会给出错误结果，因此每个键的能量整个归于其中心原子，每个原子的维里取其他原子能量对其位置的导数所给出的维里（[Fan et al. (2015)](../../reference/references.md#fan2015)）；两者之和相同。

**条目不一致时。** 原子对 i–j 的排斥出现在条目 i j j 和 j i i 中。LAMMPS 按原子编号取其中一个，因此当两者不同时其结果依赖于编号，例如 LAMMPS 的 `SiC_1989.tersoff` 和 `SiC_1994.tersoff` 可相差达 1e-3 eV/Å。MDAPY 不论编号都取两者的平均值；当两者一致时（多数文件如此），结果与 LAMMPS 相同。

文件中数值更多的 `tersoff/mod`、`tersoff/mod/c` 和 `tersoff/zbl` 形式，以及 LAMMPS 的 `shift` 关键字不在 `Tersoff` 中。

## 错误 { #errors }

在以下情况下 `Tersoff` 抛出 `InvalidParameter`：文件无法读取（文件不存在时该异常同时也是 `FileNotFoundError`）、单位不是 metal，或数值不是 17 个一组的条目；条目中应为数字处是单词、数值非有限、m 不是 1 或 3、参数为负或 D 大于 R；同一个三元组有两个条目；所用元素缺少某个三元组；元素不在文件中、重复给出，或标签不是元素又没有映射；以及原子的元素没有对应条目。

!!! quote "请引用"
    [Tersoff (1988)](../../reference/references.md#tersoff1988) 和 [Tersoff (1989)](../../reference/references.md#tersoff1989)，以及参数来源的论文。

<!-- translated from e678fcf9e59e -->
