# 绘图 { #plots }

`mdapy.visualization.plot` 帮助你用 matplotlib 制作论文插图。它有一种样式，采用期刊的字号、线宽和栏宽，并且对 MDAPY 的每一种结果各有一个函数，例如径向分布函数、声子能带或缺陷形成能。

下面的例子并排画出一种合金的偏径向分布函数和一张 parity 图：

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal, random_alloy
from mdapy.visualization import plot

alloy = random_alloy(
    build_crystal("fcc", 3.6, repeat=(5, 5, 5)), {"Cu": 1, "Ni": 1}, seed=1
)
rdf = RadialDistributionFunction(cutoff=8.0, bins=160).compute(alloy)

with plot.style():
    fig, (left, right) = plot.figure("double", nrows=1, ncols=2)
    plot.rdf(rdf, ax=left, partial=True)
    reference = np.random.default_rng(0).normal(size=500)
    plot.parity(
        reference, reference + 0.02, ax=right, label="test", unit="meV/atom", scale=1000
    )
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    # plot.save(fig, "figure")  # figure.pdf、figure.svg 和 figure.png
    fig.savefig("images/plots.png", dpi=200)
```

![CuNi 合金的偏径向分布函数和一张 parity 图](images/plots.png)

*期刊样式的两张图。a：CuNi 随机合金的偏径向分布函数。b：parity 图，误差写在图例中。*

样式只在 `with plot.style():` 内部有效。对图的所有修改都要在其中进行，保存也在其中进行。在 notebook 中，图在 `with` 代码块结束时出现。

## 原子的列 { #columns-of-the-atoms }

`scatter` 以原子的一列对另一列作图，每个原子一个点。列也可以是分量或表达式。下面的例子取一个铜纳米颗粒，其中的原子像受热那样偏离原位，画出原子的近邻数与它们到颗粒中心的距离的关系：

```python
from mdapy.analysis import CoordinationNumber

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
center = crystal.box.matrix.sum(axis=0) / 2
particle = crystal.filter(np.linalg.norm(crystal["positions"] - center, axis=1) < 12)
rng = np.random.default_rng(1)
particle = particle.with_columns(
    positions=particle["positions"] + rng.normal(0, 0.1, (len(particle), 3))
)
particle = particle.with_columns(
    **CoordinationNumber(cutoff=3.0).compute(particle).columns(),
    distance=np.linalg.norm(particle["positions"] - center, axis=1),
)
with plot.style():
    fig, ax = plot.figure()
    plot.scatter(particle, "distance", "coordination", ax=ax)
    ax.set_xlabel("distance from the center (Å)")
    fig.savefig("images/scatter.png", dpi=200)
```

![纳米颗粒中原子的配位数与到其中心距离的关系](images/scatter.png)

*纳米颗粒中原子的配位数。颗粒内部的原子有 12 个近邻，表面的原子较少，表面距中心约 12 Å。*

## 图和样式 { #figures-and-styles }

| 函数 | 用途 |
|---|---|
| `style(*, font_size=None, line_width=None, colors=None, settings=None)` | 一个上下文，在其中 matplotlib 使用 `STYLE` 和颜色 `COLORS`。`font_size` 是文字的大小，单位为磅（默认 7）；刻度标签和图例为它的 6/7。`line_width` 是数据线的宽度，单位为磅（默认 1）。`colors` 是线和点依次使用的一种或几种颜色。`settings` 按名称设置 matplotlib 的任何其他选项，并优先于前面的选项。[用 MDAPY 绘制图表](../../examples/plotting.md)展示它们的用法 |
| `figure(width="single", height=None, *, nrows=1, ncols=1, **options)` | 创建一张图，宽度为单栏（88 mm）、双栏（180 mm）或 `width` mm。`height` 的单位为 mm，默认每一行为子图宽度的 3/4。`options` 传给 `plt.subplots` |
| `panel_label(ax, text, *, x=-0.12, y=1.02)` | 在子图的左上角加上粗体标号 |
| `save(fig, path, *, formats=("pdf", "svg", "png"))` | 以每种格式保存图；SVG 文件中的文字仍是文字 |

`STYLE` 遵循 Nature 的插图指南：5 到 7 磅的无衬线文字，0.5 到 1 磅的线，没有上边框和右边框，字体以 TrueType 嵌入。`COLORS` 是 Okabe 和 Ito 的颜色，色盲读者也能区分。`MM`、`SINGLE` 和 `DOUBLE` 是一毫米的长度以及两种栏宽，单位为英寸。

## 参数 { #parameters }

下面的每个函数在 `ax` 上作图，默认创建一张新图，并返回坐标轴。带 `options` 的函数把它们传给 `ax.plot`，例如 `label`。

**通用的图**

| 函数 | 画出 |
|---|---|
| `parity(reference, predicted, *, ax=None, label="", unit="", scale=1.0, density=False, color=None)` | 以预测值对参考值作图，并画出对角线。图例显示均方根误差乘以 `scale`。`density` 用六边形密度图代替点。画在同一个 `ax` 上的几组数据共用范围和对角线 |
| `scatter(system, x, y, *, ax=None, atoms=None, max_points=20000, color=None)` | 原子的两列、分量或表达式中一个对另一个，写法与 `system[x]` 相同，用于所有原子，或掩码、索引 `atoms` 选出的原子。只画有限值，至多画 `max_points` 个原子，它们用固定的种子随机选出 |

**结构**

| 函数 | 画出 |
|---|---|
| `rdf(result, *, ax=None, partial=False)` | g(r)，或偏函数 |
| `structure_factor(result, *, ax=None)` | S(q) |
| `warren_cowley(result, *, ax=None, shell=None, vmin=-2.0, vmax=1.0, cmap="GnBu")` | [Warren–Cowley 参数](../warren-cowley.md)的彩色矩阵，数值写在其中，中心元素沿 x，它的近邻沿 y。`shell` 从几个壳层中选一个。无法确定的值显示为 – |
| `bond_angles(result, *, ax=None)` | 键角的密度 |
| `fine_structure(result, *, ax=None, weight=2)` | [吸收边的精细结构](../exafs.md)乘以 k 的 `weight` 次方，或其变换的模 |
| `structure_counts(result, *, ax=None)` | 每种结构类型的原子数，用该类型的颜色 |
| `differential_displacement(result, *, component="screw", scale=1/3, ax=None, color=None)` | 沿位错线看去，位错芯的[微分位移](../dislocation-cores.md)。原子列沿位错线的位置越高，颜色越浅。两个近邻之间的箭头在它们的位移为 Burgers 矢量的 `scale` 倍时正好连接两者。`component="edge"` 画出刃型分量 |
| `disregistry(result, *, ax=None, **options)` | [位错芯](../dislocation-cores.md)沿 Burgers 矢量的错排量除以该矢量的长度，对横穿位错线的位置 |

**运动**

| 函数 | 画出 |
|---|---|
| `msd(result, *, timestep=1.0, ax=None, fit=None)` | 均方位移随时间的变化，时间单位为 ps。`fit=(first, last)` 对这些间隔拟合一条直线，图例显示扩散系数，即斜率除以 6 |
| `velocity_autocorrelation(result, *, ax=None, partial=False)` | [速度自相关](../velocity-autocorrelation.md)除以它在零点的值后随时间的变化；用 `partial` 时还有每种元素的 |
| `vibrational_dos(result, *, ax=None, partial=False)` | 同一结果的振动态密度随频率的变化，标准误差画成色带；用 `partial` 时还有每种元素的 |
| `dynamic_structure_factor(result, quantity="s", *, ax=None, unit="THz", log=False, vmax=None, cmap="viridis")` | [动态结构因子](../dynamic-structure-factor.md)的分布图，或它的 `"incoherent"`、`"longitudinal"` 或 `"transverse"` 谱。对于[磁矩](../spin-structure-factor.md)，是 `"transverse"`、`"longitudinal"` 或 `"total"` 谱。横轴是路径，或波矢的长度或编号。`unit="meV"` 用能量，`log` 使颜色跨越四个数量级，`vmax` 是最后一种颜色对应的值 |
| `van_hove(result, *, ax=None, element=None, gaussian=False)` | [自 Van Hove 函数](../van-hove.md)的位移密度，每个时间一条曲线，用于所有原子或一种 `element`。`gaussian` 加上一条虚线，表示均方位移相同的高斯运动 |

**声子和电子**

| 函数 | 画出 |
|---|---|
| `band_structure(result, *, ax=None, color=None, color_by=None, cmap=None)` | 沿路径的声子频率，或[磁振子](../../properties/spin-waves.md)的能量，标出特殊点；每个声子支一种颜色，或全部用一种颜色。`color_by` 按[模式中是什么在动](vibrations-and-moments.md#bands-colored-by-what-moves)着色，色标从 0 到 1，可以是 `"longitudinal"`、`"participation_ratio"` 或一种元素；计算声子谱时必须用过 `parts=True`。`cmap` 是 matplotlib 的色图，默认从表示 0 的蓝色到表示 1 的橙红色 |
| `phonon_dos(result, *, ax=None, projected=False)` | 声子或磁振子的态密度，频率或能量向上，便于放在能带图旁边；用 `projected` 时还有晶胞中每个原子的 |
| `magnon_spectrum(result, *, ax=None, log=False, vmax=None, cmap="viridis")` | [磁振子的中子散射强度](../../properties/spin-waves.md)的色图，沿路径；对于粉末，横轴是波矢的长度。`log` 使颜色跨越四个数量级，`vmax` 是最后一种颜色对应的值 |
| `unfolded_phonons(result, *, ax=None, frequencies=None, sigma=0.1, element=None, vmax=None, cmap="viridis")` | 超胞的[声子谱函数](../../properties/phonon-unfolding.md)沿小晶胞路径的色图，每个模式用 `sigma` THz 展宽。`element` 只画一种元素的部分，`vmax` 是最后一种颜色对应的值 |
| `phonon_spectral_function(result, *, ax=None, temperature=None, frequencies=None, broadening=0.03, vmax=None, cmap="viridis")` | 晶体在一个温度下的[声子谱函数](../../properties/phonon-line-shapes.md)沿路径的色图，对各模式求和，每条谱线用半宽为 `broadening` THz 的Lorentz 函数展宽。`vmax` 是最后一种颜色对应的值 |
| `phonon_line_shape(result, q, mode, *, ax=None, frequencies=None, broadening=0.0)` | 一个模式在各个温度下的[谱线](../../properties/phonon-line-shapes.md)，点线标出简谐频率。`q` 和 `mode` 是波矢和模式的索引 |
| `electronic_bands(result, *, ax=None, color=None)` | 沿路径的电子能量，相对于费米能级，标出特殊点。有自旋时，自旋向上为实线，向下为虚线 |
| `quasiparticle_bands(result, *, ax=None, color=None)` | 沿路径的 [GW 能量](../../dft/gw.md#bands-along-a-path)，泛函的能带以灰色画在下面，两者都以各自的最高占据能量为零点 |
| `unfolded_bands(result, *, ax=None, color=None, size=4.0)` | 超胞的能带反折叠到原胞的路径上。每个态是一个点，面积为 `size` 乘以它的谱权重，权重低于 1 % 的态略去。有自旋时，向上和向下用两种颜色 |
| `electronic_dos(result, *, ax=None)` | 电子态密度，能量向上，便于放在能带图旁边。有自旋时，向上在右边，向下在左边 |

**力学**

| 函数 | 画出 |
|---|---|
| `stacking_fault(result, *, ax=None, **options)` | 广义层错能，单位为 mJ/m²，每个滑移量一个点，用线连接 |
| `elastic_surface(result, quantity="young_modulus", *, ax=None, extreme=None, points=60, colormap="viridis")` | [弹性常数](../../properties/elastic-constants.md#along-directions)的 `"young_modulus"`、`"linear_compressibility"`、`"shear_modulus"` 或 `"poisson_ratio"` 沿每个方向的值，[画成曲面](#elastic-surfaces-and-sections) |
| `elastic_section(result, quantity="young_modulus", normal=(0, 0, 1), *, ax=None, extreme=None, points=360, color=None, label=None)` | 同一个量沿法向为 `normal` 的平面内各方向的值，[画成曲线](#elastic-surfaces-and-sections) |

**相图**

| 函数 | 画出 |
|---|---|
| `phase_diagram(result, *, ax=None, labels=True)` | [二元合金](../../properties/phase-diagram.md)的相界，坐标为第二种元素的比例和温度；用 `labels` 时，在只有一个相的地方写出该相的名称 |
| `pressure_temperature(result, *, ax=None, labels=True)` | [压力–温度相图](../../properties/pressure-temperature.md)中的相界；用 `labels` 时，在每个相稳定的地方写出它的名称 |

**缺陷**

| 函数 | 画出 |
|---|---|
| `site_potentials(result, *, ax=None)` | [带电缺陷](../../properties/charged-defects.md)周围每个原子处的势随距离的变化，以及点电荷的势和两者之差。虚线以外差值的平均用来对齐晶胞 |
| `formation_energies(result, *, ax=None, **options)` | 缺陷的形成能随费米能级的变化：每个电荷态一条细线，沿稳定的电荷态一条粗线，每个跃迁处一个点 |
| `huang_rhys_factors(result, *, ax=None, smearing=0.006, **options)` | [缺陷](../../properties/luminescence.md)的光学跃迁与声子的耦合，对声子能量：谱函数中每个模式是 `smearing` eV 的高斯峰；每个模式的因子画成一根柱，它的坐标轴在右边 |
| `lineshape(result, *, ax=None, **options)` | 缺陷的发光带或吸收带，对光子能量 |
| `configuration_coordinate(result, *, ax=None)` | 缺陷的两个态沿它们的结构之间的路径的能量，画出给定的点和拟合的曲线 |

`rdf`、`structure_factor`、`bond_angles` 或 `msd` 的曲线不超过 30 个点时，例如只有几帧的均方位移，还会用圆点标出各点。

### 弹性曲面和截面 { #elastic-surfaces-and-sections }

`elastic_surface` 画一个曲面，它沿每个方向到原点的距离就是该方向上的值。颜色也表示这个值。曲面没有明暗，因此可以按色条读出它的颜色。`points` 是从 z 轴到其反方向的方向数，绕 z 轴的方向数是它的两倍。`ax` 必须是三维的，用 `projection="3d"` 创建。

`elastic_section` 画一条曲线，值为负的地方是虚线。横轴是最接近该平面的盒子轴在平面内的投影。纵轴是平面内与它垂直的方向。两者都用晶向指数标出。

剪切模量和 Poisson 比还与第二个方向有关，它垂直于第一个方向。对它们要给出 `extreme`，取 `"min"` 或 `"max"`，画出对第二个方向的最小值或最大值。

## 错误 { #errors }

下面的函数会抛出 `InvalidParameter`：

- `style`：`font_size` 或 `line_width` 不为正，没有给出颜色，或者 matplotlib 不认识某个颜色或设置；其中包含 matplotlib 的消息；
- `figure`：宽度不是 `"single"`、`"double"` 或正数；
- `parity`：两组值的大小不同；
- `scatter`：某一列有几个分量，或者 `max_points` 小于 1；
- `warren_cowley`：结果有几个壳层，而 `shell` 没有给出或不存在；或者结果只有一个壳层，却给出了 `shell`；
- `dynamic_structure_factor`：`quantity` 或 `unit` 未知，或者没有计算这个量；
- `van_hove`：没有原子属于这种 `element`；
- `band_structure`：给出了 `color_by`，但计算声子谱时没有用 `parts=True`，或晶胞中没有这种元素的原子，或同时给出了 `color`；
- `differential_displacement`：`component` 既不是 `"screw"` 也不是 `"edge"`，或者 `scale` 不为正；
- `elastic_surface` 和 `elastic_section`：`quantity` 未知；对剪切模量或 Poisson 比没有给出 `extreme`，或对其他量给出了它；或者 `points` 小于 3；
- `elastic_surface`：matplotlib 不认识色图，或者坐标轴不是三维的；
- `elastic_section`：`normal` 不是三个有限数，或者为零。

<!-- translated from 3bfd3139fb1d -->
