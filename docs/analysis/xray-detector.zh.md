# X 射线探测器图像

X 射线束穿过样品，放在样品后面或旁边的平板探测器把散射的光子记录成一幅图像。单晶产生斑点，粉末产生环；层错、应变和细小的晶粒会改变它们的位置和形状。在自由电子激光和同步辐射装置上，可以在样品受冲击、加热或熔化的过程中拍摄这样的图像。

`DetectorDiffraction` 由原子的位置计算这幅图像，这样就可以拿模拟与测量的图像直接比较。它把所有原子散射到每个像素的波相加，再对像素的面积、束流的能量和方向求强度的平均。不需要知道晶体结构和取向。如果只需要粉末的强度随角度的变化，用[粉末衍射](powder-diffraction.md)更快。

下面的例子说明，从图像中能看出变形晶体的哪些信息。光子能量为 10 到 30 keV 的束流穿过一小块铜晶体。晶体有三种状态：静止、沿 [111] 压缩 8 %、含有随机层错：

```python
import numpy as np
from mdapy import Box
from mdapy.analysis.xray import DetectorDiffraction, FlatDetector, XrayBeam
from mdapy.build import build_crystal
from mdapy.visualization import plot

axes = [(1, 1, -2), (1, 1, 1), (-1, 1, 0)]
crystal = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=axes, repeat=(20, 18, 24)
)
x = crystal["positions"]

squeeze = np.diag([1, 0.92, 1])
box = Box(crystal.box.matrix @ squeeze)
compressed = crystal.with_box(box).with_columns(positions=x @ squeeze)

# 每个 (111) 面以 0.1 的概率成为层错：它和它上面的所有面一起移动
plane = np.rint(x[:, 1] / (3.615 / 3**0.5)).astype(int)
faults = np.cumsum(np.random.default_rng(1).random(plane.max() + 1) < 0.1)
moved = x + np.outer(faults[plane], [3.615 / 6**0.5, 0, 0])
faulted = crystal.with_columns(positions=moved)

beam = XrayBeam(spectrum=([10, 30], [1, 1]))  # keV，各能量的光子数相同
detector = FlatDetector(60, 0.625, (160, 160))  # 样品后方的距离（mm）、像素边长（mm）、像素数
laue = DetectorDiffraction(beam, detector, tolerance=0.03)
samples = {"at rest": crystal, "compressed": compressed, "with faults": faulted}

with plot.style():
    fig, panels = plot.figure("double", 62, ncols=3)
    for ax, (name, sample) in zip(panels, samples.items()):
        image = laue.compute(sample)
        ax.imshow(np.log10(image.intensity), cmap="gray_r", vmin=1.3, vmax=4.3,
                  origin="lower")  # fmt: skip
        ax.set(xticks=[], yticks=[], title=name)
        ax.spines[:].set_visible(True)
    plot.save(fig, "images/xray-detector-laue", formats=("png",))
```

![铜晶体静止、压缩和含有层错时的 Laue 图像](images/xray-detector-laue.png)

*89 × 113 × 61 Å 的铜晶体在边长 100 mm 的探测器上的 Laue 图像，强度用对数标度，跨三个数量级。束流沿 [-110] 方向，[111] 朝上。每个斑点是一个反射，它从束流中取用自己需要的能量。压缩使斑点移动，由斑点的间距可以读出应变。层错不影响其中一部分斑点，另一些斑点则由条纹连接起来。这些条纹在倒易空间中沿 [111] 方向，在探测器上显得弯曲。只有 $h+k+l$ 不能被 3 整除的反射才会受晶面位移的影响。*

## 粉末和应变 { #powders-and-strain }

粉末由各种取向的晶体组成。给 `compute` 传入多个体系，它返回这些体系图像的平均。这里用的是同一个小晶体的 240 个随机取向。第二个粉末沿 x 压缩了 5 %，环因此变成椭圆：

```python
from mdapy import System
from mdapy.build import random_rotations

cube = build_crystal("fcc", 3.615, elements="Cu", repeat=(14, 14, 14))
place = cube["positions"] - cube["positions"].mean(axis=0)
place = place[np.linalg.norm(place, axis=1) < 24]  # 含 4900 个原子的小球

beam = XrayBeam(energy=20, bandwidth=0.005)
detector = FlatDetector(60, 0.5, (120, 120))
powder = DetectorDiffraction(beam, detector)


def image_of(strain):
    turned = [place @ r.T * (1 + strain, 1, 1) for r in random_rotations(240, seed=2)]
    return powder.compute([System(x, elements="Cu") for x in turned])


with plot.style():
    fig, (left, right) = plot.figure("double", 75, ncols=2)
    for strain, color in ((0, "C0"), (-0.05, "C1")):
        image = image_of(strain)
        # (111) 环在绕束流各方向上的平均角度；
        # 取平方使背景的权重很小
        ring = (image.two_theta > 15.5) & (image.two_theta < 18.8)
        weight = image.intensity[ring] ** 2
        bins = np.arange(-180, 181, 15)
        total, _ = np.histogram(image.azimuth[ring], bins, weights=weight)
        angle, _ = np.histogram(
            image.azimuth[ring], bins, weights=weight * image.two_theta[ring]
        )
        right.plot(bins[:-1] + 7.5, angle / total, "o", color=color,
                   label=f"strain {strain}")  # fmt: skip
        # 应变后的晶面在哪里反射： |(1 + strain) q_x, q_y, q_z| = 2π / d
        phi = np.radians(np.arange(-180, 181))
        sine = at_rest = beam.wavelength / (2 * 3.615 / 3**0.5)
        for _ in range(20):
            across = ((1 + strain) * np.cos(phi)) ** 2 + np.sin(phi) ** 2
            sine = at_rest / np.sqrt((1 - sine**2) * across + sine**2)
        right.plot(np.degrees(phi), 2 * np.degrees(np.arcsin(sine)), color=color)
    left.imshow(image.intensity, cmap="gray_r", vmax=2e4, origin="lower")
    left.spines[:].set_visible(True)
    left.set(xticks=[], yticks=[], title="strain -0.05")
    right.set(xlabel="Azimuth (degrees)", ylabel="2θ of the (111) ring (degrees)")
    right.legend()
    plot.save(fig, "images/xray-detector-powder", formats=("png",))
```

![压缩后铜粉末的衍射环，以及第一个环的角度随方位角的变化](images/xray-detector-powder.png)

*左：铜的小晶体组成的粉末沿水平方向压缩 5 % 后的衍射环。右：第一个环 (111) 在绕束流各方向上的角度。点由图像得到，线由应变和 Bragg 定律算出。环由一个个斑点组成，因为对粉末来说 240 个晶体很少。*

用 [`build_polycrystal`](../structures/build/polycrystals.md) 构建的多晶，或者模拟得到的多晶，不需要再旋转。如果只有几十个晶粒，环就是不连续的斑点，实验中束流只照到少数晶粒时也是这样。

## 束流和探测器 { #the-beam-and-the-detector }

**方向。** 从样品沿束流方向看，让束流的 `up` 朝上，这时 x 向右，y 向上。不设 `tilt` 和 `rotation` 时，探测器垂直于束流，列沿 x 排列，行沿 y 排列。图像按 [行, 列] 索引，像素 (0, 0) 在左下角，那里的 x 和 y 最小。画图时用 `origin="lower"`。许多仪器的图像从最上面一行开始存储，或者是从探测器背后看到的样子，所以比较斑点之前，要先核对两个轴的方向。

**像素。** 以像素为单位的坐标指像素中心的坐标：像素 (0, 0) 覆盖 -0.5 到 0.5。`center` 是探测器上离样品最近的点所在的列和行。探测器不倾斜时，束流正好打在这一点上。这一点常叫垂直入射点，各种标定程序给它用的单位和起始角不一样。

**倾斜。** `distance` 是样品到探测器平面的垂直距离。`rotation` 先让探测器在自身平面内从 x 向 y 转动，然后 `tilt` 让它绕样品转动，先向上，再向右。放在样品旁边的探测器用 `tilt=(0, 90)`，朝向光源一侧的用 `tilt=(0, 180)`。

**能带。** `bandwidth` 是 Gauss 谱的相对半高全宽：单色器后面约为 1e-4，自由电子激光为 1e-3 到 5e-3，粉红光束为百分之几。实测的能谱用 `spectrum` 传入，Laue 图像所用的宽谱也这样传入。能量不同的波之间不发生干涉。

想在计算之前看看探测器能覆盖哪些范围，用 `detector.angles(beam)`。它返回每个像素的 q、2θ、方位角和立体角。

## 样品的边缘 { #the-edges-of-the-sample }

体系中的每个原子在束流中只出现一次，盒子以外没有重复。因此，周期性模拟的盒子在两个平整的端面处终止。真实样品并不在那里终止，但对原子直接求和会“看到”这些端面，在每个斑点上产生十字形的条纹。

因此，在周期性方向上，原子的权重在端面处为零，向中间平滑地升到最大。这就是 `taper`（渐变权重）。它对图像的影响如下：

- 端面产生的条纹消失。
- 斑点变宽，像是更小的晶体：默认的 `taper=1` 使每个方向宽 1.6 倍。
- 峰值降低，每个周期性方向乘以 0.67，三个方向合起来乘以 0.30。
- 斑点的积分强度不变，因为求和的结果除以权重的平方和，而不是原子数。玻璃的强度、斑点之间热运动产生的强度也不变。

`taper=0` 时所有原子的权重相同，图像就是直接求和的结果。自由表面是真实存在的，任何时候都不加权重：样品在哪个方向终止，就把盒子的那个方向设为非周期性。

```python
plain = DetectorDiffraction(beam, detector, taper=0)
```

## 光子数 { #photons }

`intensity` 是每个原子的强度，单位为电子²。`photons` 根据束流的 `fluence`（样品处每 Å² 的光子数）把它换算成每个像素记录的光子数。如果样品比模拟的体系大，用 `atoms` 指定束流中的原子数。指定 `seed` 时，返回的是随机计数：

```python
# 1e12 个光子照在直径 20 µm 的光斑上，样品是 5 µm 厚的铜箔
area = np.pi * (1e5) ** 2  # Å²
counts = image.photons(1e12 / area, atoms=area * 5e4 * 4 / 3.615**3, seed=1)
```

这里假定样品各处的散射都与模拟的部分相同，并且光子没有被吸收。

## 没有包含的因素 { #what-is-left-out }

每个光子只散射一次，原子的散射按自由的中性原子计算。图像不包含

- 样品和空气的吸收，以及探测器的响应；
- 消光和多次散射，对于大于约一微米的完美晶体，它们很重要；
- Compton 散射，它会增加一个平滑的背景，在轻元素和大角度处最强；
- 束流挡块（beam stop）：直射束附近的像素显示整个样品的相干散射，它取决于样品的形状；
- 反常项 f′ 和 f″ 在束流能带内的变化。

## 参数 { #parameters }

`DetectorDiffraction(beam, detector, *, taper=1.0, anomalous=None, weights=None, tolerance=0.01, method="auto", device="cpu", precision="mixed")`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `beam` | XrayBeam | | | 束流 |
| `detector` | FlatDetector | | | 探测器 |
| `taper` | float64 | 1.0 | | 在一个周期性方向上，两个端面处原子权重上升的区域合起来占样品的比例，从 0 到 1，见[上文](#the-edges-of-the-sample)。0 为直接求和 |
| `anomalous` | dict of str to tuple of float64 | None | 电子 | 某些元素在束流能量处的反常项 f′ 和 f″，加到形状因子上成为 f + f′ + i f″ |
| `weights` | dict of str to float64 | None | 电子 | 代替某些元素形状因子的数 |
| `tolerance` | float64 | 0.01 | | 对像素、能带和发散度求平均的误差，从 1e-6 到 0.1，见[下文](#accuracy) |
| `method` | str | "auto" | | `"direct"` 在每个波矢处对原子逐个求和，`"transform"` 用非均匀快速 Fourier 变换。`"auto"` 对小样品直接求和 |
| `device`, `precision` | str | "cpu", "mixed" | | `device="cuda"` 在 [GPU](../simulation/gpu.md) 上计算，`"mixed"` 时用单精度。CPU 始终用双精度 |

`compute(system, *, progress=None, cancel=None)` 接受一个体系，或者原子数相同的若干帧，返回这些图像的平均。每个体系都需要 `element` 列。`progress` 和 `cancel` 与[其他分析](index.md#parameters)相同。

`XrayBeam(energy=None, *, wavelength=None, bandwidth=0.0, spectrum=None, divergence=0.0, direction=(0, 0, 1), up=None, polarization="unpolarized", polarization_angle=0.0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `energy` | float64 | None | keV | 光子的能量，即能带的中心。`energy`、`wavelength` 和 `spectrum` 中指定一个 |
| `wavelength` | float64 | None | Å | 波长，代替能量 |
| `bandwidth` | float64 | 0.0 | | Gauss 能带的半高全宽除以中心能量，至多 0.36 |
| `spectrum` | 两个数组 | None | keV | 能量，以及单位能量内的相对光子数，两点之间线性插值 |
| `divergence` | float64 或 tuple | 0.0 | mrad | 束流方向分布的半高全宽，两个轴用同一个数，或者分别指定 x 和 y |
| `direction` | tuple of float64 | (0, 0, 1) | | 束流行进的方向，用体系的坐标表示 |
| `up` | tuple of float64 | None | | 对探测器来说朝上的方向。None 为 y，束流沿 y 时为 z |
| `polarization` | str or None | "unpolarized" | | `"unpolarized"`、`"circular"`、`"linear"`，或者用 None 表示不乘偏振因子 |
| `polarization_angle` | float64 | 0.0 | 度 | 线偏振的角度，从 x 向 y 计。同步辐射的偏振方向是水平的 |

`FlatDetector(distance, pixel, shape, *, center=None, tilt=(0.0, 0.0), rotation=0.0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `distance` | float64 | | mm | 样品到探测器平面的垂直距离 |
| `pixel` | float64 或 tuple | | mm | 像素的边长，两个轴用同一个数，或者分别指定 x 和 y |
| `shape` | tuple of int32 | | 像素 | 行数和列数 |
| `center` | tuple of float64 | None | 像素 | 离样品最近的点所在的列和行。None 为正中 |
| `tilt` | tuple of float64 | (0, 0) | 度 | 探测器绕样品转动的角度，先向上，再向右 |
| `rotation` | float64 | 0.0 | 度 | 在此之前探测器在自身平面内转动的角度，从 x 向 y |

### 精度 { #accuracy }

大晶体的斑点很锐，常常远小于一个像素，所以对像素求平均需要很多点。MDAPY 根据样品的大小选取点数，使样品中任意两个原子的干涉在平均后的误差不超过 `tolerance`。用默认的 0.01 时，整幅图像的均方根误差低于 1 %。斑点之间个别很暗的像素可能有约 5 % 的误差，因为在那里所有原子的波几乎相互抵消。如果需要这些像素，请减小 `tolerance`。

样品越大、像素越大、能带和发散度越宽，需要的点就越多。结果的 `nodes` 列出了这些点数。如果一个像素需要的点数超过 20,000，`compute` 会报错，不会一直计算几个小时。

**计算量。** 计算时间随原子数增加，也随像素数与每个像素点数的乘积增加。图像为 1024 × 1024 像素，能量 10 keV，能带 0.3 % 时，用 V100 计算一百万个铜原子需要 1.9 s，一千万个需要 10 s，显存分别占用 0.3 GB 和 0.5 GB。大部分时间花在 CPU 上，用来准备原子数据。

## 结果 { #results }

`compute` 返回 `DetectorImage`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `intensity` | (Y, X) float64 | 各像素中每个原子的强度，单位为电子²，包含偏振因子 |
| `x`, `y` | (X,) 和 (Y,) float64 | 各列和各行的中心到离样品最近的点的距离，单位为 mm |
| `q` | (Y, X) float64 | 平均能量下的散射波数 $4\pi\sin\theta/\lambda$，单位为 1/Å |
| `two_theta`, `azimuth` | (Y, X) float64 | 与束流的夹角，以及绕束流从 x 向 y 的角度，单位为度 |
| `solid_angle` | (Y, X) float64 | 各像素的立体角，单位为球面度 |
| `atoms` | int64 | 原子数 |
| `method` | str | `"direct"` 或 `"transform"` |
| `nodes` | dict of str to int64 | 对 `"pixel_x"`、`"pixel_y"`、`"band"`、`"divergence_x"` 和 `"divergence_y"` 求平均所用的点数 |

| 方法 | 返回值 |
|---|---|
| `photons(fluence, *, atoms=None, seed=None)` | 各像素的光子数，(Y, X) float64。`fluence` 是每 Å² 的光子数，`atoms` 是束流中的原子数，指定 `seed` 时返回随机计数 |
| `profile(bins=500, two_theta=None)` | 2θ 各区间的中心，以及各区间内按立体角加权的平均强度。没有像素的区间为 NaN |
| `ring(two_theta, bins=360)` | 方位角从 -180 到 180 度各区间的中心，以及两个 2θ 之间的环在各区间内的平均强度 |

`FlatDetector.angles(beam)` 返回 `DetectorAngles`，其中的 `q`、`two_theta`、`azimuth` 和 `solid_angle` 与上表相同。

粉末的强度随 2θ 的变化与 [`PowderDiffraction`](powder-diffraction.md) 的结果形状相近，但数值不同。这里的强度是对探测器求的平均，Lorentz 因子由几何关系自然产生；偏振因子是 $(1+\cos^2 2\theta)/2$，而不是 $1+\cos^2 2\theta$。

## 错误 { #errors }

遇到下面几种情况会报 `InvalidParameter`：

- 束流、探测器或图像的参数超出范围，或者 `energy`、`wavelength` 和 `spectrum` 不是恰好指定了一个；
- 某个元素既有权重又有反常项，或者没有形状因子；
- 探测器看到的波矢超出形状因子的范围，即 $\sin\theta/\lambda > 6$ 1/Å；
- 各帧的原子数不同，或者体系中没有原子；
- 样品太大，一个像素需要的点数超过 20,000；
- 用了 `device="cuda"`，但没有 GPU。

体系没有 `element` 列时会报 `MissingProperty`。原子太多、显存不够时会报 `MemoryError`。

## 定义 { #definition }

波数为 $k = 2\pi/\lambda$ 的光子沿 $\mathbf e$ 入射，散射到 $\mathbf n$ 方向，波矢改变 $\mathbf q = k(\mathbf n-\mathbf e)$。一个像素的强度为

$$
I = \Bigg\langle \frac{P}{\sum_j g_j^2}\,\Big|\sum_j g_j\left[f_j(q)+f'_j-i f''_j\right]
e^{-i\mathbf q\cdot\mathbf r_j}\Big|^2 \Bigg\rangle ,
$$

其中的平均对像素的立体角、能谱和束流的方向进行。$f_j$ 是中性原子的形状因子（[Waasmaier 和 Kirfel 1995](../reference/references.md#waasmaier1995)），$f'$ 和 $f''$ 是 `anomalous` 给出的反常项。晶体学中相位的符号相反，那时同样的强度对应 $+if''$。

权重 $g_j$ 是各周期性方向上权重的乘积。设分数坐标为 $u$，到较近端面的距离为 $a=\min(u, 1-u)$，则

$$
g(u) = \tfrac12 - \tfrac12\cos\!\left(\pi\,\min\!\left[1, \frac{2a}{\text{taper}}\right]\right).
$$

偏振因子 $P$ 对非偏振或圆偏振束流是 $(1+\cos^2 2\theta)/2$；对电场沿 $\boldsymbol\epsilon$ 的线偏振束流是 $1-(\mathbf n\cdot\boldsymbol\epsilon)^2$。通量为 $\Phi$ 时，立体角为 $\Delta\Omega$ 的像素记录 $\Phi N r_e^2\,\Delta\Omega\,I$ 个光子，其中 $r_e$ 是经典电子半径，$N$ 是原子数。

例子中应变粉末的环由一个条件得到：应变后晶体的倒格矢落在 Ewald 球上。[Higginbotham 和 McGonegle (2014)](../reference/references.md#higginbotham2014) 对任意变形推导了这个关系。

!!! quote "请引用"
    形状因子引用 [Waasmaier 和 Kirfel (1995)](../reference/references.md#waasmaier1995)，非均匀变换引用 [Barnett、Magland 和 af Klinteberg (2019)](../reference/references.md#barnett2019)。使用反常项时，还要引用数据的来源，例如 [Henke、Gullikson 和 Davis (1993)](../reference/references.md#henke1993)。

## 另见 { #see-also }

- [粉末衍射](powder-diffraction.md)不需要探测器，直接计算粉末的衍射图。
- [漫散射](diffuse-scattering.md)计算倒易空间中某一点周围的强度。
- [冲击压缩](../simulation/shock.md)可以产生适合计算这类图像的样品。
- [衍射衬度](diffraction-contrast.md)显示同样的缺陷在电子显微镜中的样子。

<!-- translated from 02b98e12eda1 -->
