# 绘图 { #plots }

`mdapy.visualization.plot` 把 matplotlib 设置成期刊图件的风格，并绘制 MDAPY 的结果：能量和力的 parity 图、径向分布函数、结构因子、键角、均方位移、层错能、结构计数、声子能带和态密度、晶体沿各方向的模量，以及原子的两列之间的关系图。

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

*a：CuNi 随机合金的偏径向分布函数。b：一张 parity 图，图例中标出其误差。*

在 notebook 中，`with plot.style():` 的图在它结束时显示，因为样式只在其内部有效。请在 `with` 内向图中添加内容并保存。

## 原子的列 { #columns-of-the-atoms }

`scatter` 把原子的两列（分量或表达式）彼此对照画出，每个原子一个点：这里是一个铜纳米颗粒（像受热那样扰动过）中各原子的近邻数与它到颗粒中心距离的关系。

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

*纳米颗粒内部有 12 个近邻，表面（距中心约 12 Å）较少。*

## 参数 { #parameters }

| 函数 | 作用 |
|---|---|
| `style(*, font_size=None, line_width=None, colors=None, settings=None)` | 一个上下文，其中 matplotlib 使用 `STYLE` 和颜色 `COLORS`；`font_size`（磅）设置文字大小，刻度标签和图例为其 6/7（默认 7）；`line_width`（磅）设置数据线宽（默认 1）；`colors` 是线和点依次取用的颜色（一个或几个）；`settings` 按名称设置 matplotlib 的任何其他设置，优先于各选项；[用 MDAPY 绘制图表](../../examples/plotting.md)展示它们的用法 |
| `figure(width="single", height=None, *, nrows=1, ncols=1, **options)` | 一张宽为单栏（88 mm）、双栏（180 mm）或 `width` mm 的图；`height`（mm）默认为每行取子图宽度的 3/4；`options` 传给 `plt.subplots` |
| `panel_label(ax, text, *, x=-0.12, y=1.02)` | 子图左上角的粗体标号 |
| `save(fig, path, *, formats=("pdf", "svg", "png"))` | 以各种格式保存图，SVG 的文字保留为文本 |
| `parity(reference, predicted, *, ax=None, label="", unit="", scale=1.0, density=False, color=None)` | 预测值对参考值作图并画对角线，图例给出均方根误差乘以 `scale`；`density` 画六边形密度图；画在同一 `ax` 上的几组数据共用范围和对角线 |
| `scatter(system, x, y, *, ax=None, atoms=None, max_points=20000, color=None)` | 全部原子（或掩码、索引 `atoms` 指定的原子）的两列（分量或表达式）彼此对照作图，按 `system[x]` 的方式取值，只取有限值的原子；至多 `max_points` 个，用固定种子随机抽取 |
| `rdf(result, *, ax=None, partial=False)` | g(r)，或偏函数 |
| `structure_factor(result, *, ax=None)` | S(q) |
| `warren_cowley(result, *, ax=None, shell=None, vmin=-2.0, vmax=1.0, cmap="GnBu")` | [Warren–Cowley 参数](../warren-cowley.md)的颜色矩阵，数值写在格内，中心元素沿 x，其近邻沿 y；`shell` 从多个壳层中选一个，无法确定的值显示为 – |
| `bond_angles(result, *, ax=None)` | 键角密度 |
| `msd(result, *, timestep=1.0, ax=None, fit=None)` | MSD 随时间（ps）的变化；`fit=(first, last)` 在这些间隔上拟合直线，图例中给出其斜率除以 6 得到的扩散系数 |
| `velocity_autocorrelation(result, *, ax=None, partial=False)` | [速度自相关](../velocity-autocorrelation.md)（除以其零点值）随时间的变化，以及各元素的 |
| `vibrational_dos(result, *, ax=None, partial=False)` | 同一结果的振动态密度随频率的变化（带标准误差色带），以及各元素的 |
| `dynamic_structure_factor(result, quantity="s", *, ax=None, unit="THz", log=False, vmax=None, cmap="viridis")` | [动态结构因子](../dynamic-structure-factor.md)、其 `"incoherent"`、`"longitudinal"` 或 `"transverse"` 谱，或[磁矩](../spin-structure-factor.md)的 `"transverse"`、`"longitudinal"` 或 `"total"` 谱的图，对路径、波矢长度或波矢序号作图；`unit="meV"` 表示能量，`log` 使颜色跨四个数量级，`vmax` 为最后一种颜色对应的值 |
| `van_hove(result, *, ax=None, element=None, gaussian=False)` | [自 Van Hove 函数](../van-hove.md)的位移密度，每个时间一条曲线，全部原子或某个 `element` 的；`gaussian` 用虚线加上相同均方位移的高斯运动的曲线 |
| `stacking_fault(result, *, ax=None, **options)` | 广义层错能（mJ/m²），每个滑移点连成线；`options` 传给 `ax.plot`，如 `label` |
| `differential_displacement(result, *, component="screw", scale=1/3, ax=None, color=None)` | 位错芯沿其位错线的[微分位移](../dislocation-cores.md)：原子列（沿位错线越高越浅），近邻之间画箭头，当位移为 Burgers 矢量的 `scale` 倍时箭头正好连接两列；`component="edge"` 为沿其刃分量的部分 |
| `disregistry(result, *, ax=None, **options)` | [位错芯](../dislocation-cores.md)的错排量沿 Burgers 矢量的分量除以该矢量，对位错线横向位置作图；`options` 传给 `ax.plot`，如 `label` |
| `site_potentials(result, *, ax=None)` | [带电缺陷](../../properties/charged-defects.md)周围每个原子处的势随距离的变化、点电荷的势以及两者之差；虚线以外的差值平均用于对齐晶胞 |
| `formation_energies(result, *, ax=None, **options)` | 缺陷形成能对 Fermi 能级作图：每个电荷一条细线，沿稳定电荷画一条粗线，每个跃迁处一个点；`options` 传给它的 `ax.plot` |
| `huang_rhys_factors(result, *, ax=None, smearing=0.006, **options)` | [缺陷](../../properties/luminescence.md)光学跃迁与声子的耦合：谱函数对声子能量作图（每个模式是一个 `smearing` eV 的高斯），右侧坐标轴上每个模式的因子画一根柱；`options` 传给它的 `ax.plot` |
| `lineshape(result, *, ax=None, **options)` | 缺陷的发光或吸收带对光子能量作图；`options` 传给 `ax.plot`，如 `label` |
| `configuration_coordinate(result, *, ax=None)` | 缺陷两个态沿其结构之间路径的能量、给定的点和拟合的曲线 |
| `structure_counts(result, *, ax=None)` | 每种结构类型的原子数，用该类型的颜色 |
| `band_structure(result, *, ax=None, color=None)` | 沿路径的声子频率，标出特殊点；每一支一种颜色，或全部一种 |
| `phonon_dos(result, *, ax=None, projected=False)` | 声子态密度，频率向上以便与能带图并排；以及晶胞中每个原子的 |
| `electronic_bands(result, *, ax=None, color=None)` | 电子能量沿路径相对 Fermi 能级，标出特殊点；有自旋时向上为实线、向下为虚线 |
| `unfolded_bands(result, *, ax=None, color=None, size=4.0)` | 超胞的能带反折叠到原胞路径上，每个态是一个面积为 `size` 乘其谱权重的点，权重低于 1 % 的略去；有自旋时上下两种颜色 |
| `electronic_dos(result, *, ax=None)` | 电子态密度，能量向上以便与能带图并排；有自旋时向上在右、向下在左 |
| `elastic_surface(result, quantity="young_modulus", *, ax=None, extreme=None, points=60, colormap="viridis")` | [弹性常数](../../properties/elastic-constants.md#along-directions)沿每个方向的 `"young_modulus"`、`"linear_compressibility"`、`"shear_modulus"` 或 `"poisson_ratio"`，画成一个曲面：沿每个方向到原点的距离等于该处数值的大小，颜色表示数值，不加阴影以便按色条读颜色；剪切模量和 Poisson 比还需垂直于第一方向的第二方向，`extreme`（`"min"` 或 `"max"`）画出对第二方向取最小值或最大值的结果；`points` 是从 z 轴到其反方向的方向数，绕轴的数目为其两倍；`ax` 必须是 3D 的，用 `projection="3d"` 创建 |
| `elastic_section(result, quantity="young_modulus", normal=(0, 0, 1), *, ax=None, extreme=None, points=360, color=None, label=None)` | 同上，但沿垂直于 `normal` 的平面内的各方向，画成曲线，数值为负处为虚线；图的轴是最接近该平面的盒子轴（投到平面内）以及平面内垂直于它的方向，按其指数命名 | 

每个绘图函数在 `ax` 上绘制（默认为一张新图），并返回坐标轴。`rdf`、`structure_factor`、`bond_angles` 或 `msd` 的曲线不超过 30 个点时（如少数几帧的 MSD），在线上以圆点显示各点。

## 结果 { #results }

`STYLE` 遵循 Nature 的图件指南：5 到 7 磅的无衬线文字、0.5 到 1 磅的线、去掉上和右边框、字体以 TrueType 嵌入。`COLORS` 是 Okabe 和 Ito 的配色，对色盲友好。`MM`、`SINGLE` 和 `DOUBLE` 以英寸给出毫米和两种栏宽。

## 错误 { #errors }

`font_size` 或 `line_width` 不为正、没有颜色，以及 matplotlib 不认识的颜色或设置时（附 matplotlib 的消息），`style` 抛出 `InvalidParameter`。`element` 没有原子时 `van_hove` 抛出该异常。另一个 `quantity`、未计算的量或另一个 `unit` 时 `dynamic_structure_factor` 抛出 `InvalidParameter`。`figure` 对既非单栏、双栏也非正数的宽度抛出该异常，`parity` 对大小不同的数值抛出该异常，`scatter` 对多分量的列或 `max_points` 小于 1 抛出该异常，`warren_cowley` 在多壳层参数没有给出存在的 `shell`，或对单壳层参数给了它时抛出该异常。`elastic_surface` 和 `elastic_section` 在 `quantity` 是其他值、剪切模量或 Poisson 比没有 `extreme`、其他量给了它，以及 `points` 小于 3 时抛出该异常；`elastic_surface` 对 matplotlib 不认识的色图或非 3D 坐标轴抛出该异常，`elastic_section` 对形状不对、为零或非有限的 `normal` 抛出该异常。

<!-- translated from 07452c991070 -->
