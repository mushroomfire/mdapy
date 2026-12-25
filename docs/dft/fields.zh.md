# 网格上的密度与势

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

`density`、`magnetization`、`electrostatic_potential`、`kinetic_energy_density` 和 `elf` 给出自洽场在其网格上的各个场，每个都是一个 `VolumetricField`：可对它积分、切出等值面绘图、做面内平均或写入文件。它们是 `ElectronicStructure` 的方法，后者是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果，该函数运行一次自洽场；下面的 `structure` 就是这样一个对象。硅的密度和铁的磁化强度：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.visualization import render

silicon = build_crystal("diamond", 5.431, elements="Si")  # 立方胞
structure = electronic_structure(silicon, DFT(500.0, kspacing=0.2, smearing="fixed"))
density = structure.density()  # e/Å³
density.integral()  # 32 个价电子
surface = density.isosurface(0.45)
blue, red = "#4a92dd", "#d32b48"
render(
    silicon, "images/electronic-density.png", radius=0.45, mesh=surface, mesh_color=blue
)

iron = build_crystal("bcc", 2.83, elements="Fe")
dft = DFT(1200.0, kspacing=0.2, smearing="marzari-vanderbilt", magmoms={"Fe": 2.5})
m = electronic_structure(iron, dft).magnetization()  # μB/Å³
m.integral(), dft.last["magnetization"]  # 两者相同
surface = m.isosurface(1.5)
render(
    iron,
    "images/electronic-magnetization.png",
    radius=0.25,
    mesh=surface,
    mesh_color=red,
)
```

![硅的价电子密度](images/electronic-density.png){ width="49%" }
![铁的磁化强度](images/electronic-magnetization.png){ width="49%" }

*左：硅价电子密度为 0.45 e/Å³ 的位置，在相邻原子之间的键上。右：bcc 铁磁化强度为 1.5 μB/Å³ 的位置，在位于立方胞顶角和体心的原子的 d 壳层中。*

`density` 包含两种自旋，对超软和 PAW 赝势还包含缀加电荷，即自洽场所混合的密度；它积分得到价电子数。`electrostatic_potential` 是该密度的 Hartree 势加上赝势的局域部分，即电子感受到的势，不含交换关联：它是本征值和 `fermi` 所用的势，零点取自洽场的零点（Hartree 势在晶胞上的平均为零）。使用计算器的[偶极修正](slabs.md#slabs-and-the-dipole-correction)时，它还包含锯齿势。

`kinetic_energy_density` 是自洽场能带的 ½ Σ f |∇ψ|²，两种自旋合计；它积分得到这些能带的动能。`elf` 是 [Becke and Edgecombe (1990)](../reference/references.md#becke1990) 的电子局域化函数，采用 [Savin et al. (1992)](../reference/references.md#savin1992) 的形式，在电子成对处（键、孤对电子和壳层）接近 1，在电子像均匀电子气那样自由处为 ½，在壳层之间和金属的间隙中很小（见[下文](#definition)）。两者都基于价电子的赝波函数，与 VASP 和 Quantum ESPRESSO 相同：

<!-- skip-test -->
```python
elf = structure.elf()  # 上面的硅
surface = elf.isosurface(0.85)
render(silicon, "images/electronic-elf.png", radius=0.45, mesh=surface, mesh_color=blue)
```

![硅的电子局域化函数](images/electronic-elf.png){ width="49%" }

*硅的电子局域化函数为 0.85 的位置：每个键的中点处有一对电子，每个原子周围有一个壳层，那里不含芯电子的赝波函数是光滑的。*

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `values` | (n1, n2, n3) float64 | 场在盒子的点 origin + (i/n1) **a** + (j/n2) **b** + (k/n3) **c** 处的值 |
| `box` | `Box` | 体系的盒子 |
| `unit` | str | `"e/Å^3"`、`"muB/Å^3"`、`"eV"`、`"eV/Å^3"` 或 `""` |
| `integral()` | float64 | 在盒子上的积分，即各值的平均乘以体积 |
| `isosurface(level)` | `TriangleMesh` | 场取给定值的曲面，跨周期边界，用于 [`render`](../analysis/visualization/rendering.md)（`mesh=`） |
| `at(positions, width=0.5)` | (P,) float64 | 场在给定点（Å）处的值，在每个点周围用标准差为 `width`（Å）的 Gauss 函数平均，0 表示场本身：即原子的[位点势](../properties/charged-defects.md) |
| `planar_average(axis=2)` | (n,) float64 的元组 | 由另外两个盒子矢量张成的每个网格面的距离（Å），以及场在该面上的平均值 |

## Cube 与 VASP 文件 { #cube-and-vasp-files }

`read_volumetric` 读取 cube 文件（许多程序会写出）以及 VASP 的 CHGCAR、CHG、AECCAR、PARCHG、LOCPOT 和 ELFCAR 中的原子和场。`write_cube` 把一个场写为 cube 文件供其他程序使用。两者都不需要 GPU：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.properties.electronic import VolumetricField, read_volumetric, write_cube
from mdapy.visualization import render

# 一个模型密度：MgO 的每个氧上有含 8 个电子的 Gauss 分布
crystal = build_crystal("rocksalt", 4.21, elements=["Mg", "O"])
points = np.stack(np.meshgrid(*[np.arange(48) / 48] * 3, indexing="ij"), axis=-1)
density, sigma = np.zeros((48, 48, 48)), 0.45
for oxygen in crystal["positions"][crystal["element"] == "O"]:
    apart = points - crystal.box.to_fractional(oxygen[None])[0]
    r = np.linalg.norm((apart - np.rint(apart)) @ crystal.box.matrix, axis=-1)
    density += 8 * np.exp(-(r**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2) ** 1.5
write_cube("mgo.cube", crystal, VolumetricField(density, crystal.box, "e/Å^3"))

system, fields = read_volumetric("mgo.cube")
field = fields["field"]
field.integral()  # 32 个电子
surface = field.isosurface(1.5)
render(
    system,
    "images/volumetric-cube.png",
    radius=0.45,
    mesh=surface,
    mesh_color="#4a92dd",
    mesh_alpha=0.6,
    view=(-3, 6, -2),
)
```

![由 cube 文件得到的 MgO 模型密度](images/volumetric-cube.png){ width="49%" }

*从 cube 读出的模型密度为 1.5 e/Å³ 的位置，在 MgO 的每个氧周围，镁原子位于其间。*

对 VASP 的自旋计算：

<!-- skip-test -->
```python
system, fields = read_volumetric("CHGCAR")
fields["density"].integral()  # 价电子数
fields["magnetization"].integral()  # 晶胞的磁矩，单位 Bohr 磁子

_, fields = read_volumetric("LOCPOT")
z, mean = fields["potential"].planar_average("z")  # eV
```

它返回沿三个矢量均周期的 `System`，以及一个由 `VolumetricField` 组成的 dict：

| 文件 | 场 | 单位 |
|---|---|---|
| cube | `field` | 由 `unit` 决定 |
| CHGCAR、CHG、AECCAR、PARCHG | `density`；有自旋时 `magnetization`（向上减向下）；非共线时沿 `SAXIS` 各轴的 `magnetization_x`、`_y`、`_z` | e/Å³、μB/Å³ |
| LOCPOT | `potential`；有自旋时 `potential_up`、`potential_down`；非共线时 `potential` 和 `field_x`、`_y`、`_z` | eV |
| ELFCAR | `elf`；有自旋时 `elf_up`、`elf_down` | |

VASP 写出的是密度乘以晶胞体积，读取时会除掉。势是 VASP 写出的那个势，含或不含交换关联（`LVTOT`、`LVHAR`）。CHGCAR 中位于各网格之间的缀加电荷占据数和原子磁矩不予保留。

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `path` | str 或路径 | | 文件，也可以是用 gzip、bzip2、xz 或 zstd 压缩的 |
| `format` | str | 由文件名决定 | `"cube"`、`"chgcar"`（也用于 CHG、AECCAR 和 PARCHG）、`"locpot"` 或 `"elfcar"`；根据文件名判定格式时，看扩展名 `.cube` 或 `.cub`、文件名开头（`CHG`、`AECCAR`、`PARCHG`、`LOCPOT`、`ELFCAR`），或 `.chgcar` 这样的扩展名。VASP 的各种网格文件内部格式看起来一样，因此其他文件名需要给出 `format` |
| `unit` | str | `"e/bohr^3"` | cube 文件数值的单位：`"e/bohr^3"`、`"e/Å^3"`、`"muB/bohr^3"`、`"Ha"`、`"Ry"`、`"eV"`、`"Ha/bohr^3"` 或 `""` |
| `repeated` | bool | 由末尾平面判定 | cube 文件每个轴向的最后一个平面是否是第一个平面的重复 |
| `elements` | str 序列 | | VASP 4 的文件中每个原子计数对应的元素 |

cube 文件不说明自己存的是什么，因此做三点假设：

- **单位。** 除非 `unit` 另有说明，数值视为每 bohr³ 电子数的密度；像 Quantum ESPRESSO 写出的以 rydberg 为单位的势需要 `unit="Ry"`。密度换算为 e/Å³ 或 μB/Å³，能量换算为 eV。cube 中的长度单位是 bohr。
- **周期性。** 网格视为划分一个周期性晶胞。盒子中分子的网格也这样读取：其盒子随之周期重复。
- **最后的平面。** 一些程序在每个轴的末尾再写一遍第一个平面。当末尾平面在文件精度内与第一个相等时，将其去掉；不相等时按原网格读取。场不变化的真空中的平面，以及可由其间的镜面解释的相等平面，不能说明任何问题；当没有任何依据，或各轴结论不一致时，抛出 `InvalidParameter` 要求给出 `repeated`。

`write_cube(path, system, field)` 以 bohr 写出原子、原点和网格，数值取六位有效数字，单位为 e/bohr³、μB/bohr³、hartree 或无单位。末尾平面不重复写出。文件的第二行说明这两点，`read_volumetric` 以此为准。

损坏或被截断的文件抛出 `FileFormatError`，并给出行号。恰好在某个网格之后结束的 CHGCAR 会被当作网格较少的文件读入，因为其中没有任何信息说明应有多少个网格。每个点有多个值的 cube、分子轨道 cube 以及点数为负的 cube（各程序对点数为负的含义不一致）会被拒绝，含分子动力学多步密度的 CHG 也会被拒绝。

## 定义 { #definition }

密度 $n = \sum_s n_s$ 及其能带动能密度 $\tau = \frac12\sum_{b} f_b |\nabla\psi_b|^2$ 的电子局域化函数为

$$
\mathrm{ELF} = \frac{1}{1 + \chi^2}, \qquad
\chi = \frac{\tau - \sum_s |\nabla n_s|^2/(8 n_s) + 5\times10^{-6}}
{\frac{3}{10}(6\pi^2)^{2/3}\sum_s n_s^{5/3}},
$$

采用 hartree 原子单位：$|\nabla n_s|^2/(8 n_s)$ 是每种自旋单个轨道的动能密度（von Weizsäcker 动能密度），分母是均匀电子气的动能密度（Thomas–Fermi），无自旋时为 $\frac{3}{10}(3\pi^2)^{2/3} n^{5/3}$。小常数取自 Quantum ESPRESSO，使密度趋于零处该函数接近零；密度非正处函数为零。梯度由密度在其球内的 Fourier 分量求得。

对非共线自旋或带自旋轨道耦合磁矩的磁化旋量，自旋取每点沿磁化强度 $\mathbf m$ 的方向，$n_\pm = (n \pm |\mathbf m|)/2$，von Weizsäcker 项是具有该处密度、磁化强度及其梯度的旋量轨道所能达到的最小动能密度：

$$
\tau_W = \sum_\pm \frac{|\nabla n_\pm|^2}{8 n_\pm}
+ \frac{\sum_a |\nabla m_a|^2 - |\nabla|\mathbf m||^2}{8 n},
$$

即自旋密度矩阵 $(n + \mathbf m\cdot\boldsymbol\sigma)/2$ 的量子 Fisher 信息的八分之一（[Braunstein and Caves 1994](../reference/references.md#braunstein1994)），正如 $|\nabla n|^2/(8n)$ 是经典 Fisher 信息的八分之一。其最后一项来自 $\mathbf m$ 方向的转动，当 $\mathbf m$ 方向不变时为零：此时 ELF 就是沿该方向的共线自旋的 ELF，整体旋转全部自旋不改变它。该动能密度从不超过 $\tau$：对单个旋量轨道，$\tau - \tau_W$ 只是其电流的能量。

<!-- translated from c6a23596aee8 -->
