# 空间分箱

空间分箱显示一个性质怎样随空间变化，例如穿过界面时或在表面之下。`SpatialBinning` 沿盒子的一个、两个或三个矢量把盒子分成大小相等的区间，并把每个区间中原子的某个性质归约为一个值，例如平均值、总和、单位体积的总和、最小值或最大值。沿一个矢量得到分布曲线，沿两个得到平面上的分布图，沿三个得到网格。

下面的例子是一块铜晶体，它的上半部分像液体一样无序。例子计算类固体原子的分布曲线和分布图：

```python
import numpy as np
from mdapy.analysis import SpatialBinning, SteinhardtParameters
from mdapy.build import build_crystal

# 上半部分像液体一样无序的铜
rng = np.random.default_rng(0)
melt = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 12))
shaking = np.where(melt["positions.z"] > 22.0, 0.6, 0.1)[:, None]
melt = melt.with_columns(
    positions=melt["positions"] + rng.normal(0, shaking, (len(melt), 3))
)
melt = melt.with_columns(SteinhardtParameters(solid=True).compute(melt))

# 沿 z 的 24 个薄层中类固体原子的比例
profile = SpatialBinning("solid", 24, axes="z").compute(melt)
profile.centers[0]  # 沿 c 的位置（Å），每个薄层的中央
profile.values  # 晶体中为 1，22 Å 以上接近 0
profile.counts  # 每个薄层中的原子数

# x 和 z 上类固体键平均数的分布图
bonds = SpatialBinning("solid_bonds", (16, 24), axes=("x", "z")).compute(melt)
bonds.values.shape  # (16, 24)

# 每个薄层中单位 Å³ 的类固体原子数
density = SpatialBinning("solid", 24, reduction="density").compute(melt)
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    left.plot(profile.centers[0], profile.values, marker="o", markersize=3)
    left.set_xlabel("z (Å)")
    left.set_ylabel("Fraction of solid-like atoms")
    image = right.imshow(
        bonds.values.T,
        origin="lower",
        extent=(0, melt.box.matrix[0, 0], 0, melt.box.matrix[2, 2]),
        aspect="auto",
        vmin=0,
        vmax=12,
    )
    right.set_xlabel("x (Å)")
    right.set_ylabel("z (Å)")
    fig.colorbar(image, ax=right, label="Solid-like bonds")
    plot.save(fig, "images/spatial-binning", formats=("png",))
```

![类固体原子的分布曲线和分布图](images/spatial-binning.png)

*半边无序的铜中的类固体原子。左：它们的比例穿过 22 Å 处的界面时从 1 降到 0。在顶部比例又上升，因为周期边界下方的晶体使第一层变得有序。右：类固体键的平均数在 x 和 z 上的分布。*

## 运动的原子 { #moving-atoms }

在冲击波、飞片或流动中，一个薄层的原子一起运动。如果直接由它们的速度计算温度，这种共同的运动就会被算作热。三种归约可以避免这一点：

- 对速度列用 `"mass_mean"`，得到每个区间的质心速度。
- 对速度列用 `"temperature"`，先减去这个速度。
- 对原子维里列用 `"stress"`，对其中的动能部分也这样做。

下面的例子是 300 K 的铜，它的上半部分以 1 km/s 向下运动：

```python
import numpy as np
from mdapy import units
from mdapy.analysis import SpatialBinning
from mdapy.build import build_crystal
from mdapy.calculators import EAM

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 24))
# 300 K 的速度，上半部分以 10 Å/ps（1 km/s）向下运动
mass = 63.546 * units.AMU_A2_PER_PS2_TO_EV  # eV ps²/Å²
sigma = np.sqrt(units.BOLTZMANN * 300.0 / mass)
v = np.random.default_rng(1).normal(0.0, sigma, (len(crystal), 3))
upper = crystal["positions.z"] > crystal.box.matrix[2, 2] / 2 - 0.5  # 24 个薄层中的 12 个
v[upper, 2] -= 10.0
moving = crystal.with_columns(velocities=v)
moving = copper.compute(moving, ("atomic_virials",)).attach(moving)

velocity = SpatialBinning("velocities", 24, reduction="mass_mean").compute(moving)
temperature = SpatialBinning("velocities", 24, reduction="temperature").compute(moving)
stress = SpatialBinning("atomic_virials", 24, reduction="stress").compute(moving)
# 把运动也计入的每层动能，换算成温度
hot = moving.with_columns(kinetic=mass * (v * v).sum(axis=1) / (3 * units.BOLTZMANN))
naive = SpatialBinning("kinetic", 24).compute(hot)
temperature.values  # 每个薄层约 300 K
stress.values[:, 2, 2]  # GPa，两半都约为 -0.35：整体运动不是应力
```

```python
from mdapy.visualization import plot

z = temperature.centers[0] / 10  # nm
with plot.style():
    fig, (a, b) = plot.figure("double", 60, ncols=2)
    a.plot(z, velocity.values[:, 2], marker="o", markersize=3)
    a.set(xlabel="z (nm)", ylabel="Velocity of the slab along z (Å/ps)")
    b.plot(z, naive.values, marker="o", markersize=3, label="with the motion")
    b.plot(
        z,
        temperature.values,
        marker="o",
        markersize=3,
        label="about the center of mass",
    )
    b.set(xlabel="z (nm)", ylabel="Temperature (K)", yscale="log")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spatial-binning-moving", formats=("png",))
```

![上半部分运动的铜各薄层的速度和温度](images/spatial-binning-moving.png)

*上半部分运动的铜的各薄层。a：每个薄层的质心速度，在下半部分为零，在上半部分为向下 10 Å/ps。b：在运动的那一半中，薄层的总动能相当于约 2900 K。相对于每个薄层的质心，两半都是 300 K。*

原子的维里来自计算器，用 `potential.compute(system, ("atomic_virials",)).attach(system)` 得到。速度来自体系。如果一个薄层的原子有几个共同速度，例如跨越冲击波前的薄层，这些速度之间的差别仍留在温度中。

## 固定的区间 { #fixed-bins }

默认情况下各区间划分盒子，因此盒子变化时它们也随之变化。在[分子动力学](../simulation/running.md#parameters)中，原子沿非周期方向离开盒子时，盒子会随之变长，例如冲击波到达自由表面，晶体卸载或层裂。这时各帧的区间就不同了。

`bounds` 则固定每个轴的范围，这样无论盒子在哪里，每一帧的区间都相同。范围从 (0, 0, 0) 起沿盒子矢量计量，单位为 Å。对于沿 x、y 或 z 的盒子矢量，它就是坐标本身。范围以外的原子不计入。下面的例子从 z = −20 到 120 Å 用 4 Å 的薄层，超出了上面的铜 87 Å 的高度：

```python
fixed = SpatialBinning(
    "velocities", 35, reduction="temperature", bounds=[(-20.0, 120.0)]
).compute(moving)
fixed.centers[0][:3]  # -18, -14, -10 Å
fixed.counts[:5]  # 铜下方没有原子
```

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `column` | str | | | 一列、`positions.z` 这样的分量，或由各列组成的表达式，与 `system[...]` 相同 |
| `bins` | int32 或 int32 的序列 | | | 沿每个轴的区间数，或所有轴共用的一个数 |
| `axes` | int32、str 或它们的序列 | `"z"` | | 沿哪些盒子矢量划分盒子：0、1、2 或 x、y、z 中的一到三个 |
| `reduction` | str | `"mean"` | | `REDUCTIONS` 之一，列在下面 |
| `bounds` | (float64, float64) 的序列或 `None` | `None` | Å | 每个轴沿盒子矢量从 (0, 0, 0) 起的范围 (lo, hi)，或用 `None` 表示盒子，见[固定的区间](#fixed-bins) |

| 归约 | 区间的值 |
|---|---|
| `"mean"`、`"sum"`、`"min"`、`"max"` | 平均值、总和、最小值或最大值 |
| `"density"` | 每 Å³ 的总和 |
| `"mass_mean"` | 以质量加权的平均值 |
| `"temperature"` | 由相对于区间质心的速度得到的温度，单位为 K |
| `"stress"` | 由原子的维里和它们相对于区间质心的速度得到的应力，单位为 GPa，拉伸为正 |

`compute(system)` 接受体系。沿周期性的矢量，先把原子移回盒子内。沿其他矢量，盒子外面的原子不计入。给出 `bounds` 时，在某个轴的范围以外的原子也不计入。

## 结果 { #results }

`compute` 返回 `SpatialBinningResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `values` | (n1[, n2[, n3]]) float64 | 每个区间中归约后的性质。有几个分量的性质在末尾多一个轴，应力多两个轴 (3, 3)。空区间的平均值、最小值和最大值为 NaN，少于两个原子的区间的温度也为 NaN |
| `counts` | (n1[, n2[, n3]]) int64 | 每个区间的原子数 |
| `centers` | 由 (n,) float64 组成的元组 | 对每个轴，各区间中心沿盒子矢量的位置，单位为 Å，从盒子的原点量起；给出 `bounds` 时从 (0, 0, 0) 量起 |

数组的各轴按你给出它们的顺序排列：`values[i, j]` 属于沿第一个轴的第 `i` 个区间和沿第二个轴的第 `j` 个区间。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- 没有给出轴，或多于三个；
- 某个轴未知或重复；
- 某个区间数不是正整数，或者区间数的个数与轴数不符；
- 归约方式未知；
- `bounds` 没有对每个轴给出 `None`，或 lo 小于 hi 的两个有限数。

遇到下面的情况，`compute` 会抛出 `InvalidParameter`：

- 体系没有这个性质；
- 用于温度的列不是 (N, 3)；
- 用于应力的列不是 (N, 3, 3)。

使用 `"mass_mean"`、`"temperature"` 或 `"stress"`，而体系既没有 `mass` 列也没有 `element` 列时，它抛出 `MissingProperty`；使用 `"stress"` 而没有速度时也是这样。

## 定义 { #definition }

**区间。** 原子沿一个盒子矢量所在的区间是 $\lfloor n s \rfloor$。其中 $s$ 是原子沿这个矢量的分数坐标，从 0 到小于 1，$n$ 是沿它的区间数。

**密度。** 它是总和除以一个区间的体积 $V / (n_1 n_2 n_3)$。其中 $V$ 是盒子的体积，$n_1$、$n_2$ 和 $n_3$ 是沿三个盒子矢量的区间数，沿没有划分的矢量为 1。给出 `bounds` 时，这个体积还要乘以每个盒子矢量被范围覆盖的比例。

**温度和应力。** 一个区间有 $N$ 个原子，质量为 $m_i$，速度为 $\mathbf v_i$。它的质心速度是 $\bar{\mathbf v} = \sum_i m_i \mathbf v_i / \sum_i m_i$，并且

$$
T = \frac{\sum_i m_i |\mathbf v_i - \bar{\mathbf v}|^2}{3 (N - 1) k_B}, \qquad
\boldsymbol\sigma = -\frac{1}{V_\mathrm{bin}} \sum_i \left[ \mathsf W_i + m_i
(\mathbf v_i - \bar{\mathbf v}) \otimes (\mathbf v_i - \bar{\mathbf v}) \right],
$$

其中 $k_B$ 是 Boltzmann 常数，$\mathsf W_i$ 是原子 $i$ 的维里，压缩时为正，$V_\mathrm{bin}$ 是区间的体积。温度中是 $N - 1$ 而不是 $N$，因为质心速度占去了 $3N$ 个自由度中的三个。

## 另见 { #see-also }

- OVITO 中相同的分析是 [Spatial binning](https://docs.ovito.org/reference/pipelines/modifiers/spatial_binning.html)。对于空区间的平均值、最小值和最大值，它返回 0，而 `SpatialBinning` 返回 NaN，因为空区间没有值。

<!-- translated from 0cf426bb7321 -->
