# Tersoff

Tersoff 势用于共价材料，例如硅、碳和它们的化合物。键的强弱取决于周围的环境：一个原子的其他近邻越多，它的每个键就越弱。`Tersoff(path, elements=None)` 读取 LAMMPS 的 `pair_style tersoff` 所用的势函数文件（metal 单位），结果与 LAMMPS 相同：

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

下面的例子先弛豫硅晶体，再计算它的声子：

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

![用 Tersoff 势计算的硅的声子色散](images/tersoff.png)

*用 Tersoff 势计算的硅的声子色散。*

弛豫后，晶体的晶格常数是 5.432 Å。光学声子在 Γ 点达到 16 THz，比测量值 15.5 THz 略高。

## 能量 { #the-energy }

能量是对所有键求和：

$$
E = \frac{1}{2} \sum_i \sum_{j \neq i} f_C(r_{ij}) \left[ f_R(r_{ij}) + b_{ij} f_A(r_{ij}) \right],
\qquad
b_{ij} = \left( 1 + \beta^n \zeta_{ij}^n \right)^{-1/2n},
\qquad
\zeta_{ij} = \sum_{k \neq i, j} f_C(r_{ik}) g(\theta_{ijk}) e^{\lambda_3^m (r_{ij} - r_{ik})^m}.
$$

每个键都有排斥 $f_R = A e^{-\lambda_1 r}$ 和吸引 $f_A = -B e^{-\lambda_2 r}$。键序 $b_{ij}$ 会减弱吸引。原子 $i$ 的其他近邻 $k$ 越多，键序越小。键序还通过 $g(\theta) = \gamma \left[ 1 + c^2/d^2 - c^2/(d^2 + (\cos\theta - \cos\theta_0)^2) \right]$ 与这些近邻的角度有关。截断函数 $f_C$ 在 R − D 和 R + D 之间从 1 降到 0。

## 参数 { #parameters }

| 参数 | 类型 | 含义 |
|---|---|---|
| `path` | str 或类路径对象 | `.tersoff` 文件。每个元素三元组 i、j、k 有 14 个数，即 m、γ、λ3、c、d、cos θ0、n、β、λ2、B、R、D、λ1、A，可以写成一行或多行 |
| `elements` | str 序列或映射 | 使用哪些元素，相当于 LAMMPS 的 `pair_coeff` 中写在文件后面的名称。这些元素的每个三元组，文件中都必须有条目。如果文件中的标签不是元素，就传入从原子的元素到标签的映射，例如 `SiCGe.tersoff` 用 `{"Si": "Si(D)", "C": "C"}`。默认使用文件中的所有元素 |
| `device` | str | `"cpu"`（默认），或者用 `"cuda"` 在 [GPU](../gpu.md) 上计算 |
| `precision` | str 或 `None` | `"mixed"`（GPU 上的默认值）或 `"double"`。CPU 总是用双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str | 势函数文件 |
| `elements` | str 元组 | 势函数的元素 |
| `cutoff` | float64 | 最大的 R + D（Å） |

**使用哪个条目。** 属于键 i–j 的数，即 n、β、λ2、B、R、D、λ1 和 A，取自条目 i j j。ζ<sub>ij</sub> 中与第三个原子 k 有关的数，即 m、γ、λ3、c、d、cos θ0、R 和 D，取自条目 i j k。

**条目不一致时。** 原子对 i–j 的排斥在文件中出现两次，分别在条目 i j j 和 j i i 中。多数文件中两者一致，这时结果与 LAMMPS 相同。有些文件中两者不同，例如 LAMMPS 的 `SiC_1989.tersoff` 和 `SiC_1994.tersoff`。这时 LAMMPS 使用其中一个，用哪一个取决于原子的编号，对这两个文件，力最多会因此相差 1e-3 eV/Å。MDAPY 取两者的平均值，所以结果与原子的编号无关。

**单个原子的值。** 与 LAMMPS 一样，键的排斥，以及键序固定时键的吸引，它们的能量和维里都平分给两个原子。每个夹角的维里分给它的三个原子。但用这样的值计算 [Green–Kubo](../../properties/green-kubo.md) 和 [HNEMD](../../properties/hnemd.md) 的热流，结果是错的。所以计算热流时，MDAPY 把一个键的能量全部算给它的中心原子，每个原子的维里则由其他原子的能量对它的位置的导数得到（[Fan 等 (2015)](../../reference/references.md#fan2015)）。能量和维里的总量不变。

**不支持的功能。** `Tersoff` 不支持 `tersoff/mod`、`tersoff/mod/c` 和 `tersoff/zbl`，它们的文件中有更多的数，也不支持 LAMMPS 的 `shift` 关键字。

## 错误 { #errors }

`Tersoff` 在下面几种情况会抛出 `InvalidParameter`：

- 文件无法读取，单位不是 metal，或者其中的内容不能分成每 17 个值一个的条目。文件不存在时，这个异常同时也是 `FileNotFoundError`；
- 条目中该写数字的地方写了单词，数值不是有限值，m 不是 1 或 3，除 γ、λ3 和 cos θ0 以外的参数是负数，或者 D 大于 R；
- 同一个三元组有两个条目，或者所用的元素缺少某个三元组；
- 某种元素不在文件中，或者写了两次；
- 标签不是元素，却没有传入映射。

某个原子的元素没有对应的条目时，`compute` 抛出 `InvalidParameter`。体系没有 `element` 列时，抛出 `MissingProperty`。

在 GPU 上，每个原子在截断半径以内的近邻数有上限：双精度约 120 个，混合精度约 240 个。硅只有 4 个，只有原子塌缩到一起的结构才会有这么多近邻。这时计算会停止，并抛出 `RuntimeError`，其中写明近邻数。

!!! quote "请引用"
    [Tersoff (1988)](../../reference/references.md#tersoff1988) 和 [Tersoff (1989)](../../reference/references.md#tersoff1989)，以及参数来源的论文。

<!-- translated from a58e12ea0959 -->
