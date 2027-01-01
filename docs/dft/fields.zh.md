# 网格上的密度与势

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

自洽计算得到每个格点上的电子密度和势。本页说明怎样把这样的标量场画出来、求积分、在平面内求平均，以及怎样写入文件和从文件读取。

`ElectronicStructure` 有六个方法返回标量场，都是 `VolumetricField`：

| 方法 | 标量场 |
|---|---|
| `density()` | 价电子的密度 |
| `magnetization()` | 自旋向上减自旋向下；非共线自旋时为沿某个方向的分量 |
| `electrostatic_potential()` | 电子的静电势能 |
| `kinetic_energy_density()` | 能带的动能密度 |
| `elf()` | 电子局域化函数 |
| `local_dos(low, high)` | 两个能量之间的态的密度（[详见](stm.md#the-local-density-of-states)） |

[`electronic_structure(system, dft)`](electronic-structure.md) 做一次自洽计算，返回 `ElectronicStructure`，下文称为 `structure`。下面的例子画出硅的电子密度和铁的磁化密度：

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
![铁的磁化密度](images/electronic-magnetization.png){ width="49%" }

*左：硅的价电子密度为 0.45 e/Å³ 的等值面，包围着相邻原子之间的键。右：bcc 铁的磁化密度为 1.5 μB/Å³ 的等值面，包围着立方晶胞顶角和中心原子的 d 壳层。*

## 每种标量场包含什么 { #what-each-field-contains }

**密度。** `density` 包含两种自旋，使用超软和 PAW 赝势时还包含缀加电荷。它的积分等于价电子数。

**磁化密度。** `magnetization` 的积分等于晶胞的磁矩。非共线自旋时，它返回沿 `direction` 的分量，默认取晶胞磁化强度的方向。

**静电势。** `electrostatic_potential` 是密度的 Hartree 势加上赝势的局域部分，即电子感受到的势，不含交换关联。它的零点与本征值和 `fermi` 相同：Hartree 势在晶胞中的平均值为零。如果计算器使用了[偶极修正](slabs.md#slabs-and-the-dipole-correction)，其中还包含锯齿势。

这是赝势对应的势，不是真实样品的势。计算电子显微镜的像时，请用 `bonding_potential`，它返回[化学键](../analysis/electron-microscopy.md#bonds)对原子势的改变。

**动能密度。** `kinetic_energy_density` 是能带的 ½ Σ f |∇ψ|²，两种自旋之和。它的积分等于能带的动能。

**电子局域化函数。** `elf` 显示电子在哪里成对。它是 [Becke 和 Edgecombe (1990)](../reference/references.md#becke1990) 提出的函数，采用 [Savin 等 (1992)](../reference/references.md#savin1992) 的形式，[定义见下文](#definition)：

- 电子成对的地方接近 1，例如化学键、孤对电子和电子壳层；
- 电子像在均匀电子气中那样自由的地方为 ½，铝等简单金属的原子之间也大约是这个值；
- 电子壳层之间，以及过渡金属的原子之间，数值很小。

动能密度和 ELF 由价电子的赝波函数计算，与 VASP 和 Quantum ESPRESSO 相同：

<!-- skip-test -->
```python
elf = structure.elf()  # 上面的硅
surface = elf.isosurface(0.85)
render(silicon, "images/electronic-elf.png", radius=0.45, mesh=surface, mesh_color=blue)
```

![硅的电子局域化函数](images/electronic-elf.png){ width="49%" }

*硅的电子局域化函数为 0.85 的等值面，每个键的中央有一对电子。每个原子周围还有一层壳，这是因为赝波函数在那里是平滑的，而且不包含芯电子。*

## 使用标量场 { #working-with-a-field }

`VolumetricField` 有以下属性和方法：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `values` | (n1, n2, n3) float64 | 盒子中各点的值，位置为原点 + (i/n1) **a** + (j/n2) **b** + (k/n3) **c** |
| `box` | `Box` | 体系的盒子 |
| `unit` | str | `"e/Å^3"`、`"muB/Å^3"`、`"eV"`、`"eV/Å^3"` 或 `""` |
| `integral()` | float64 | 在盒子中的积分，即平均值乘以体积 |
| `isosurface(level)` | `TriangleMesh` | 值为 `level` 的等值面，跨越周期性边界保持连续，供 [`render`](../analysis/visualization/rendering.md) 使用（`mesh=`） |
| `at(positions, width=0.5)` | (P,) float64 | 给定位置（Å）处的值，用标准差为 `width`（Å）的高斯函数在周围求平均；`width=0` 时为该点本身的值；取在原子处，就得到[格点势](../properties/charged-defects.md) |
| `planar_average(axis=2)` | (n,) float64 的元组 | 由另外两个盒子矢量张成的各个网格平面的距离（Å），以及标量场在每个平面上的平均值 |

## Cube 文件与 VASP 文件 { #cube-and-vasp-files }

`read_volumetric` 从文件中读取原子和标量场，支持许多程序都能写出的 cube 文件，以及 VASP 的 CHGCAR、CHG、AECCAR、PARCHG、LOCPOT 和 ELFCAR。`write_cube` 把标量场写成 cube 文件，供其他程序使用。两者都不需要 GPU：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.properties.electronic import VolumetricField, read_volumetric, write_cube
from mdapy.visualization import render

# 一个模型密度：MgO 的每个氧上有含 8 个电子的高斯分布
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

![从 cube 文件读取的 MgO 模型密度](images/volumetric-cube.png){ width="49%" }

*从 cube 文件读取的模型密度为 1.5 e/Å³ 的等值面。它包围着 MgO 的每个氧原子，镁原子位于它们之间。*

读取考虑自旋的 VASP 计算：

<!-- skip-test -->
```python
system, fields = read_volumetric("CHGCAR")
fields["density"].integral()  # 价电子数
fields["magnetization"].integral()  # 晶胞的磁矩，单位为 Bohr 磁子

_, fields = read_volumetric("LOCPOT")
z, mean = fields["potential"].planar_average("z")  # eV
```

`read_volumetric` 返回一个沿三个矢量都有周期性的 `System`，以及一个 `VolumetricField` 的字典，键名如下：

| 文件 | 标量场 | 单位 |
|---|---|---|
| cube | `field` | 由 `unit` 指定 |
| CHGCAR、CHG、AECCAR、PARCHG | `density`；有自旋时还有 `magnetization`，即自旋向上减自旋向下；非共线时为 `magnetization_x`、`_y`、`_z`，沿 `SAXIS` 的各轴 | e/Å³、μB/Å³ |
| LOCPOT | `potential`；有自旋时为 `potential_up`、`potential_down`；非共线时为 `potential` 和 `field_x`、`_y`、`_z` | eV |
| ELFCAR | `elf`；有自旋时为 `elf_up`、`elf_down` | |

VASP 写出的是密度乘以晶胞体积，`read_volumetric` 会除以体积。势就是 VASP 写出的势，可能包含交换关联（`LVTOT`），也可能不包含（`LVHAR`）。CHGCAR 中还有缀加电荷的占据数和原子的磁矩，这些不会保留。

参数如下：

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `path` | str 或路径 | | 文件，也可以是用 gzip、bzip2、xz 或 zstd 压缩的文件 |
| `format` | str | 由文件名确定 | `"cube"`、`"chgcar"`（也用于 CHG、AECCAR 和 PARCHG）、`"locpot"` 或 `"elfcar"`。默认根据扩展名 `.cube` 或 `.cub`、文件名的开头（`CHG`、`AECCAR`、`PARCHG`、`LOCPOT`、`ELFCAR`）或 `.chgcar` 这样的扩展名判断。几种 VASP 文件的内容看起来一样，所以文件名不同时必须设置 `format` |
| `unit` | str | `"e/bohr^3"` | 用于 cube 文件，数值的单位：`"e/bohr^3"`、`"e/Å^3"`、`"muB/bohr^3"`、`"Ha"`、`"Ry"`、`"eV"`、`"Ha/bohr^3"` 或 `""` |
| `repeated` | bool | 由平面判断 | 用于 cube 文件，沿每个轴的最后一个平面是否重复第一个平面 |
| `elements` | str 的序列 | | 用于 VASP 4 的文件，其中没有元素名称，需要为每个原子数指定元素 |

### Cube 文件没有说明的内容 { #what-a-cube-file-leaves-open }

Cube 文件没有说明自己存的是什么，所以 MDAPY 做三个假设：

- **单位。** 没有设置 `unit` 时，数值当作以电子/bohr³ 为单位的密度。Quantum ESPRESSO 写出的势以 rydberg 为单位，需要设置 `unit="Ry"`。密度换算成 e/Å³ 或 μB/Å³，能量换算成 eV。文件中的长度以 bohr 为单位。
- **周期性。** 网格当作周期性晶胞的网格。盒子中的分子也是如此，它的盒子会周期性重复。
- **最后的平面。** 有些程序会在每个轴的末尾再写一遍第一个平面。如果最后的平面与第一个平面在文件的精度内相同，就去掉最后的平面；如果不同，就保持网格不变。有时无法由平面判断：标量场在那里可能没有变化，例如在真空中；两个平面之间也可能有镜面，使它们相同。如果每个轴都无法判断，或者各轴的判断不一致，`read_volumetric` 会抛出 `InvalidParameter`，这时需要你设置 `repeated`。

`write_cube(path, system, field)` 写出原子、原点和网格，单位为 bohr；数值保留六位数字，单位为 e/bohr³、μB/bohr³、hartree、hartree/bohr³，或者没有单位。它不重复最后的平面。文件的第二行记录单位，并注明没有重复的平面，`read_volumetric` 会读取这一行，所以不需要再设置 `unit` 和 `repeated`。

### 不能读取的文件 { #files-that-are-not-read }

以下文件会抛出 `FileFormatError`，并指出是哪一行：

- 损坏或不完整的文件。例外是正好在一个网格之后结束的 CHGCAR，它会当作网格较少的文件读取，因为文件中没有写明应当有几个网格；
- 每个点有几个数值的 cube 文件，或者含有分子轨道的 cube 文件；
- 网格点数为负的 cube 文件，因为各个程序对负数的解释不同；
- 含有分子动力学多个步的密度的 CHG 文件。

## 定义 { #definition }

设密度为 $n = \sum_s n_s$，能带的动能密度为 $\tau = \frac12\sum_{b} f_b |\nabla\psi_b|^2$，则电子局域化函数为

$$
\mathrm{ELF} = \frac{1}{1 + \chi^2}, \qquad
\chi = \frac{\tau - \sum_s |\nabla n_s|^2/(8 n_s) + 5\times10^{-6}}
{\frac{3}{10}(6\pi^2)^{2/3}\sum_s n_s^{5/3}},
$$

使用 hartree 原子单位。其中 $|\nabla n_s|^2/(8 n_s)$ 是每种自旋只有一个轨道时的 von Weizsäcker 动能密度。分母是均匀电子气的 Thomas–Fermi 动能密度，不考虑自旋时为 $\frac{3}{10}(3\pi^2)^{2/3} n^{5/3}$。式中的小常数与 Quantum ESPRESSO 相同，使函数在密度趋于零的地方接近零。密度不为正的地方，函数取零。梯度由密度在截断能以内的傅里叶分量计算。

对有磁化强度的旋量，即使用非共线自旋，或者考虑自旋轨道耦合且有磁矩时，两种自旋按每一点的磁化方向 $\mathbf m$ 定义，$n_\pm = (n \pm |\mathbf m|)/2$。这时 von Weizsäcker 项是在给定密度、磁化强度及其梯度的条件下，旋量轨道所能具有的最低动能密度：

$$
\tau_W = \sum_\pm \frac{|\nabla n_\pm|^2}{8 n_\pm}
+ \frac{\sum_a |\nabla m_a|^2 - |\nabla|\mathbf m||^2}{8 n},
$$

它等于自旋密度矩阵 $(n + \mathbf m\cdot\boldsymbol\sigma)/2$ 的量子 Fisher 信息的八分之一（[Braunstein 和 Caves 1994](../reference/references.md#braunstein1994)），正如 $|\nabla n|^2/(8n)$ 是经典 Fisher 信息的八分之一。

最后一项描述 $\mathbf m$ 的转动，在 $\mathbf m$ 方向不变的地方为零。那里的 ELF 等于沿这个方向的共线自旋的 ELF，所有自旋一起转动也不会改变它。$\tau_W$ 不会超过 $\tau$。只有一个旋量轨道时，$\tau - \tau_W$ 就是它的电流的能量。

<!-- translated from a9b68893bc31 -->
