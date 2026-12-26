# MEAM

修正嵌入原子法（modified embedded atom method，MEAM）在[嵌入原子法](eam.md)的基础上，让电子密度还与键之间的夹角有关。`MEAM(library, elements, parameters=None)` 读取 LAMMPS 的 `pair_style meam` 所用的库文件和参数文件，结果与 LAMMPS 相同：

```python
from pathlib import Path

from mdapy.calculators import MEAM

# Baskes (1992) 的铜，写成 LAMMPS 的 MEAM 库文件中的一个条目：
# name lattice z atomic-number mass, alpha b0 b1 b2 b3 alat esub asub,
# t0 t1 t2 t3 rozero ibar
Path("library.meam").write_text(
    "'Cu' 'fcc' 12 29 63.54\n"
    "5.106 3.634 2.20 6.0 2.20 3.62 3.54 1.07\n"
    "1 3.14 2.49 2.95 1.0 3\n"
)
potential = MEAM("library.meam", ["Cu"])
potential.elements, potential.rc, potential.cutoff
```

一种元素的参数是这样确定的：它在参考晶体中的能量，要符合一条已知的曲线，即 Rose 函数。铜的参考晶体是 fcc。下面的例子计算不同晶格常数下的能量，再与这个函数比较：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import plot

lattice = np.linspace(3.3, 4.6, 66)
energy = [
    potential.compute(build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))).energy
    / 108
    for a in lattice
]
astar = 5.106 * (lattice / 3.62 - 1)
rose = -3.54 * (1 + astar) * np.exp(-astar)
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(lattice, rose, color="0.7", lw=3, label="Rose")
    ax.plot(lattice, energy, label="MEAM")
    ax.set_xlabel("Lattice parameter (Å)")
    ax.set_ylabel("Energy (eV/atom)")
    ax.legend()
    plot.save(fig, "images/meam", formats=("png",))
```

![用 MEAM 计算的 fcc 铜的能量和 Rose 函数](images/meam.png)

*fcc 铜每个原子的能量随晶格常数的变化。灰线是库文件的 Rose 函数，蓝线是 MEAM。*

在每个晶格常数下，两条曲线都一致。极小值处的晶格常数是 3.62 Å，内聚能是 3.54 eV，与库文件中的相同。在这个模型中，只有最近邻之间有相互作用，因为次近邻被它们屏蔽了。

## 能量 { #the-energy }

一个原子的能量，等于它在背景密度 $\bar\rho_i$ 中的嵌入能，加上它与每个近邻的对势能的一半：

$$
E_i = F(\bar\rho_i) + \frac{1}{2} \sum_{j} S_{ij} \phi(r_{ij}),
\qquad
\bar\rho_i = \frac{\rho_i^{(0)} G(\Gamma_i)}{\rho_{\text{ref}}},
\qquad
\Gamma_i = \sum_{l=1}^{3} t_i^{(l)} \left( \frac{\rho_i^{(l)}}{\rho_i^{(0)}} \right)^2 .
$$

背景密度由近邻的分密度 $\rho_i^{(0)}$ 到 $\rho_i^{(3)}$ 组成。因子 $S_{ij}$ 表示屏蔽：如果 $i$ 和 $j$ 的连线附近有其他原子，这个原子对的相互作用就会减弱，甚至消失。这种方法见 [Baskes (1992)](../../reference/references.md#baskes1992)，考虑次近邻的形式见 [Lee 和 Baskes (2000)](../../reference/references.md#lee2000)。

## 参数 { #parameters }

| 参数 | 类型 | 含义 |
|---|---|---|
| `library` | str 或类路径对象 | 库文件。每种元素的条目依次包含晶格、配位数、原子序数、质量、α、β0 到 β3、晶格常数、内聚能、A、t0 到 t3、ρ0 和 G 的形式（ibar），可以写成一行或多行 |
| `elements` | str 序列或映射 | 使用库文件中的哪些条目，相当于 LAMMPS 的 `pair_coeff` 中写在文件后面的名称。参数文件中的下标就按这个顺序编号。条目的名称如果是元素，例如 `'Cu'`，就用于这种元素；其他名称，例如 `'AlS'`，则用于它的原子序数对应的元素。想自己指定，就传入从原子的元素到条目的映射，例如 `{"Al": "AlS"}` |
| `parameters` | str、类路径对象或 `None` | 参数文件，每行的形式是 `keyword(indices) = value`。`None` 表示没有参数文件，相当于 LAMMPS 的 `NULL` |
| `device` | str | `"cpu"`（默认），或者用 `"cuda"` 在 [GPU](../gpu.md) 上计算 |
| `precision` | str 或 `None` | `"mixed"`（GPU 上的默认值）或 `"double"`。CPU 总是用双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `library` | str | 库文件 |
| `parameters` | str 或 `None` | 参数文件 |
| `elements` | str 元组 | 原子的元素，按条目顺序 |
| `masses` | (E,) float64 | 各条目的质量（amu） |
| `rc` | float64 | 原子对的截断半径（Å） |
| `cutoff` | float64 | 需要多大半径以内的近邻（Å）。它等于 rc，如果更远的原子能屏蔽某个原子对，就会更大。C<sub>max</sub> 大于 2 时，最大为 rc C<sub>max</sub> / (2 (C<sub>max</sub> − 1)<sup>1/2</sup>) |

参数文件可以使用 LAMMPS 的这些关键字：`Ec`、`alpha`、`rho0`、`delta`、`lattce`、`attrac`、`repuls`、`nn2`、`Cmin`、`Cmax`、`rc`、`delr`、`augt1`、`gsmooth_factor`、`re`、`ialloy`、`mixture_ref_t`、`erose_form`、`zbl`、`emb_lin_neg` 和 `bkgd_dyn`。它们的默认值与 LAMMPS 相同，合金的默认值也是。

单质的参考结构可以是 fcc、bcc、hcp、dia、dim 或 sc，元素对还可以是 b1、b2 或 l12。G 的形式，即 ibar，可以是 0、1、3、4 或 −5。

**单个原子的值。** 一个原子对的能量和维里平分给两个原子。由第三个原子的屏蔽产生的部分，分给这三个原子。与 LAMMPS 一样，原子的维里是对称的。

**rc 以外的屏蔽。** C<sub>max</sub> 大于 2 时，比 rc 更远的原子也能屏蔽一个原子对。MDAPY 按 `cutoff` 搜索近邻，所以总能找到它们。LAMMPS 只有当它们在 rc 加 skin 以内时才能找到。因此，只有 rc 加 skin 不小于 `cutoff` 时，LAMMPS 的结果才与 MDAPY 一致。

**不支持的功能。** `MEAM` 不支持参考结构 c11、ch4、dia3、lin、zig 和 tri，不支持 `theta` 关键字，也不支持 `pair_style meam/ms` 的多态 MEAM，以及样条形式 `meam/spline` 和 `meam/sw/spline`。

## 错误 { #errors }

文件无法读取时，`MEAM` 抛出 `InvalidParameter`；文件不存在时，这个异常同时也是 `FileNotFoundError`。库文件有下面的问题时也会抛出该异常：

- 找不到某个条目，或者同一个条目写了两次；
- 两个条目是同一种元素，却没有传入映射；
- 晶格未知，或者配位数与晶格不符；
- 该写数字的地方写了单词，t0 不是 1，或者 ρ0 不是正数；
- ibar 不是 0、1、3、4 或 −5。

参数文件中，不能有下面的内容：

- 未知的关键字，或者不支持的关键字；
- 下标太少，或者超出范围；
- 值不是数字，或者 ρ0 不是正数；
- 晶格未知，或者不支持；
- `ialloy`、`erose_form` 或 `mixture_ref_t` 超出范围。

某个原子的元素没有对应的条目时，`compute` 抛出 `InvalidParameter`。体系没有 `element` 列时，抛出 `MissingProperty`。

!!! quote "请引用"
    [Baskes (1992)](../../reference/references.md#baskes1992)；考虑次近邻时，还要引用 [Lee 和 Baskes (2000)](../../reference/references.md#lee2000)；以及参数来源的论文。

<!-- translated from eef31060d253 -->
