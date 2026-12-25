# 空间分箱

`SpatialBinning` 沿盒子的一个、两个或三个矢量把盒子分成大小相等的分箱，并在每个分箱中对原子的某个性质做归约：均值、总和、单位体积的总和、最小值或最大值。穿过界面和表面的分布曲线以及平面上的分布图都由此得到。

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

*左：类固体原子的比例在 22 Å 处的界面两侧从 1 降到 0，在顶部又回升，因为周期边界下方的晶体使第一层有序。右：x 和 z 上类固体键的平均数。*

## 运动的原子 { #moving-atoms }

冲击波、飞片或流动中的原子随所在薄层整体运动，直接用其速度算出的温度会把这种运动当作热。对速度列的归约 `"temperature"` 先扣除每个分箱的质心速度；对每个原子维里列的归约 `"stress"` 对其动能部分做同样处理；`"mass_mean"` 给出质心速度本身。下面是 300 K 的铜，其上半部分以 1 km/s 向下运动：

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

*a：每个薄层的质心速度，下半部分为零，上半部分向下 10 Å/ps。b：直接用薄层动能时，运动的那一半约有 2900 K；相对每个薄层的质心，两半都是 300 K。*

每个原子的维里来自计算器，`potential.compute(system, ("atomic_virials",)).attach(system)`，速度来自体系；包含多种速度的原子薄层（如跨越冲击波前的薄层），其温度中保留这些速度的离散。

## 固定分箱 { #fixed-bins }

分箱划分盒子，因此随盒子变化：沿非周期方向，[分子动力学](../simulation/running.md#parameters)的盒子会随离开它的原子而增大，例如冲击波到达自由表面、晶体卸载或层裂时，于是各帧的分箱不同。`bounds` 改为固定每个轴的范围，以从 (0, 0, 0) 起沿其盒子矢量的 Å 计（盒子矢量沿 x、y 或 z 时即坐标本身），使得无论盒子在哪里，每帧的分箱都相同；范围之外的原子被排除。下面在上面的铜（高 87 Å）之外，从 z = −20 到 120 Å 按 4 Å 分层：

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
| `column` | str | | | 一列、某个分量（如 `positions.z`），或对各列的表达式，与 `system[...]` 接收的相同 |
| `bins` | int32 or sequence of int32 | | | 每个轴上的分箱数，或对所有轴用一个数 |
| `axes` | int32, str or a sequence of them | `"z"` | | 分箱所沿的盒子矢量，取 0、1、2 或 x、y、z 中的一到三个 |
| `reduction` | str | `"mean"` | | `REDUCTIONS` 之一：`"mean"`、`"sum"`、`"density"`（每 Å³ 的总和）、`"min"`、`"max"`、`"mass_mean"`（按质量加权）、`"temperature"`（速度的温度，相对每个分箱的质心）或 `"stress"`（每个原子的维里与相对质心的速度给出的应力，GPa，拉伸为正） |
| `bounds` | sequence of (float64, float64) or `None` | `None` | Å | 每个轴分箱的范围，沿其盒子矢量从 (0, 0, 0) 起的 (lo, hi)，或用 `None` 表示盒子本身：见[固定分箱](#fixed-bins) |

`compute(system)` 接收体系。沿周期矢量方向原子先卷回盒内；沿其他方向，盒外原子被排除。给 `bounds` 时，超出某个轴范围的原子被排除，用于 `"density"` 和 `"stress"` 的分箱体积为盒子体积除以分箱数再乘以各盒子矢量被范围覆盖的部分。

## 结果 { #results }

返回 `SpatialBinningResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `values` | (n1[, n2[, n3]]) float64 | 每个分箱中归约后的性质，性质有多个分量时最后一轴为分量，应力则有两轴 (3, 3)；空分箱的均值、最小值、最大值为 NaN，原子少于两个的分箱的温度为 NaN |
| `counts` | (n1[, n2[, n3]]) int64 | 每个分箱的原子数 |
| `centers` | tuple of (n,) float64 | 每个轴上各分箱中心沿其盒子矢量的位置（Å），从盒子原点起，给 `bounds` 时从 (0, 0, 0) 起 |

分箱按给定轴的顺序编号：`values[i, j]` 是沿第一个轴第 `i` 个、沿第二个轴第 `j` 个分箱。

## 错误 { #errors }

没有轴或超过三个、轴未知或重复、分箱数不是正整数或个数与轴数不符、归约方式未知，以及 `bounds` 不是每个轴一对有限数（lo 小于 hi）或 `None` 时，构造函数抛出 `InvalidParameter`；体系没有该性质、对非 (N, 3) 列求温度、对非 (N, 3, 3) 列求应力时，`compute` 抛出该异常；对没有质量（`mass` 或 `element` 列）的体系做依赖运动的归约，以及没有速度的应力归约，抛出 `MissingProperty`。

## 定义 { #definition }

原子沿某盒子矢量所在的分箱为 $\lfloor n s \rfloor$，其中 $s$ 是其沿该矢量的分数坐标（从 0 到小于 1），$n$ 是沿该矢量的分箱数。密度为总和除以分箱体积 $V / (n_1 n_2 n_3)$，其中 $V$ 为盒子体积，$n_1$、$n_2$、$n_3$ 是沿三个矢量的分箱数，未分箱的矢量取 1。

对含 $N$ 个原子、质量为 $m_i$、速度为 $\mathbf v_i$ 的分箱，记其质心速度为 $\bar{\mathbf v} = \sum_i m_i \mathbf v_i / \sum_i m_i$，相对质心有

$$
T = \frac{\sum_i m_i |\mathbf v_i - \bar{\mathbf v}|^2}{3 (N - 1) k_B}, \qquad
\boldsymbol\sigma = -\frac{1}{V_\mathrm{bin}} \sum_i \left[ \mathsf W_i + m_i
(\mathbf v_i - \bar{\mathbf v}) \otimes (\mathbf v_i - \bar{\mathbf v}) \right],
$$

其中 $k_B$ 为玻尔兹曼常数，$\mathsf W_i$ 是原子 $i$ 的维里（压缩时为正），$V_\mathrm{bin}$ 是分箱体积；分母取 $N - 1$，是因为质心速度占用了 $3N$ 个方向中的三个。

## 另见 { #see-also }

- OVITO [Spatial binning](https://docs.ovito.org/reference/pipelines/modifiers/spatial_binning.html)，它对空分箱的均值、最小值和最大值给出 0，而 `SpatialBinning` 给出 NaN，因为空分箱没有值。

<!-- translated from a3907858ecc8 -->
