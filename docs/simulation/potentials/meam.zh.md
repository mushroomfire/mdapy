# MEAM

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

铜在其参考晶体 fcc 中的能量随晶格参数的变化，以及库文件的 Rose 函数：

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

![MEAM 给出的 fcc 铜能量及其 Rose 函数](images/meam.png)

*参考晶体中只计最近邻的铜，其次近邻被屏蔽：在每个晶格参数处 MEAM 都给出库文件的 Rose 能量，其极小值是 3.62 Å 处的内聚能 3.54 eV。*

`MEAM(library, elements, parameters=None)` 读取 LAMMPS `pair_style meam` 的库文件和参数文件，按 LAMMPS 的方式计算该势函数，包括每对原子被其近邻的屏蔽、参考结构以及参数文件中的选项。原子的能量是它在由其近邻的 0 到 3 阶分密度构成的背景密度中的嵌入能，加上它与每个近邻的对函数（经屏蔽）的一半（见 [Baskes (1992)](../../reference/references.md#baskes1992)，次近邻见 [Lee and Baskes (2000)](../../reference/references.md#lee2000)）：

$$
E_i = F(\bar\rho_i) + \frac{1}{2} \sum_{j} S_{ij} \phi(r_{ij}),
\qquad
\bar\rho_i = \frac{\rho_i^{(0)} G(\Gamma_i)}{\rho_{\text{ref}}},
\qquad
\Gamma_i = \sum_{l=1}^{3} t_i^{(l)} \left( \frac{\rho_i^{(l)}}{\rho_i^{(0)}} \right)^2 .
$$

## 参数 { #parameters }

| 参数 | 类型 | 含义 |
|---|---|---|
| `library` | str 或类路径对象 | 库文件：每种元素的晶格、配位数、原子序数、质量、α、β0 到 β3、晶格常数、内聚能、A、t0 到 t3、ρ0 和 G 的形式（ibar），占一行或多行 |
| `elements` | str 序列或映射 | 要使用的库条目，其顺序即参数文件中下标的编号顺序，相当于 LAMMPS `pair_coeff` 中文件名之后的名称。以元素命名的条目（如 `'Cu'`）就是该元素；其他名称（如 `'AlS'`）是其原子序数对应的元素。映射把原子的元素对应到条目，如 `{"Al": "AlS"}` |
| `parameters` | str、类路径对象或 `None` | 参数文件，每行形如 `keyword(indices) = value`；`None` 表示没有，相当于 LAMMPS 中的 `NULL` |
| `device` | str | `"cpu"`，或用 `"cuda"` 在 NVIDIA GPU 上计算：见[在 GPU 上](../gpu.md) |
| `precision` | str 或 `None` | 在 GPU 上为 `"mixed"`（默认）或 `"double"`；CPU 只以双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `library` | str | 库文件 |
| `parameters` | str 或 `None` | 参数文件 |
| `elements` | str 元组 | 原子的元素，按条目顺序 |
| `masses` | (E,) float64 | 各条目的质量（amu） |
| `rc` | float64 | 原子对的截断半径，单位 Å |
| `cutoff` | float64 | 所需近邻的半径（Å）：为 rc，当更远的原子会屏蔽某对原子时更大；C<sub>max</sub> 大于 2 时最大为 rc C<sub>max</sub> / (2 (C<sub>max</sub> − 1)<sup>1/2</sup>) |

参数文件的关键字与 LAMMPS 相同：`Ec`、`alpha`、`rho0`、`delta`、`lattce`、`attrac`、`repuls`、`nn2`、`Cmin`、`Cmax`、`rc`、`delr`、`augt1`、`gsmooth_factor`、`re`、`ialloy`、`mixture_ref_t`、`erose_form`、`zbl`、`emb_lin_neg` 和 `bkgd_dyn`，默认值及合金的默认值也与 LAMMPS 相同。单质的参考结构为 fcc、bcc、hcp、dia、dim 和 sc，原子对还可用 b1、b2 和 l12；G 的形式为 ibar 0、1、3、4 和 −5 对应的形式。

一对原子的能量及其维里由两个原子平分，某个原子产生的屏蔽部分由三个原子分担；原子维里是对称的，与 LAMMPS 一致。屏蔽范围超出 rc 的势函数（C<sub>max</sub> 大于 2）需要 `cutoff` 以内的近邻；LAMMPS 只在其 skin 范围内找到它们，因此当 rc 加 skin 达到 `cutoff` 时，两者结果才一致。

参考结构 c11、ch4、dia3、lin、zig 和 tri、`theta` 关键字、`pair_style meam/ms` 的多态 MEAM，以及样条形式 `meam/spline` 和 `meam/sw/spline` 不在 `MEAM` 中。

## 错误 { #errors }

在以下情况下 `MEAM` 抛出 `InvalidParameter`：文件无法读取（文件不存在时该异常同时也是 `FileNotFoundError`）；条目重复给出、库中没有，或两个同一元素的条目而没有映射；条目的晶格未知、应为数字处是单词、t0 不为 1、ρ0 不为正，或配位数与其晶格不符；参数文件中有未知关键字、下标过少或超出范围、值不是数字、晶格未知；用了上述不支持的参考结构和关键字；ibar 不是 0、1、3、4 或 −5；`ialloy`、`erose_form` 或 `mixture_ref_t` 超出范围；以及原子的元素没有对应条目。

!!! quote "请引用"
    [Baskes (1992)](../../reference/references.md#baskes1992)；使用次近邻时引用 [Lee and Baskes (2000)](../../reference/references.md#lee2000)；以及参数来源的论文。

<!-- translated from c88436adb62a -->
