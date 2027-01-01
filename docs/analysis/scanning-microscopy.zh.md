# 扫描透射电子显微术

扫描透射电子显微镜（STEM）把电子会聚成比原子还细的探针，在薄样品上逐点移动。样品后面的探测器记录每一点的散射电子数，这些计数就组成了像。像取决于探测器覆盖的角度。在大角度处，重原子亮，轻原子暗，所以这种像能直接显示合金中重原子的位置。别的探测器可以让轻原子显现出来，或者测量静电势。

`ScanningMicroscopy` 用多片层法从原子坐标计算这些像，包含多次散射。一次计算给出所有探测器的计数，样品厚度可以同时取任意多个。它还能保存每一点的整幅衍射花样，也就是 4D-STEM。它可以在 CPU 上运行，也可以在 [NVIDIA 和 AMD GPU](../simulation/gpu.md) 上运行。

下面的例子在铝中放入一层铜原子，类似时效铝合金中最早出现的析出相（Guinier–Preston 区）。先弛豫原子，再计算两个探测器的像：

```python
import numpy as np
from mdapy.analysis.microscopy import Detector, Lens, ScanningMicroscopy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import plot

alloy = build_crystal("fcc", 4.05, elements="Al", repeat=(10, 10, 8))
x, y, z = alloy["positions"].T
zone = (abs(x - 20.25) < 0.1) & (abs(y - 20.25) < 7)
alloy = alloy.with_columns(element=np.where(zone, "Cu", "Al"))
alloy = minimize(alloy, EAM.zhou(["Al", "Cu"])).system

microscope = ScanningMicroscopy(
    Lens(aperture=20),
    {"HAADF": (50, 100), "ABF": (10, 20)},
    200,
    region=(11, 11, 29, 29),
    slice_thickness=2.025,  # 每层原子一个平面
    vibrations=0.03,
)
scan = microscope.compute(alloy)
scan.signals["HAADF"].shape  # (1, 58, 58)：厚度、y 和 x
images = [scan.image(name, pixel=0.15, blur=0.35) for name in ("HAADF", "ABF")]

with plot.style():
    fig, axes = plot.figure("double", 78, ncols=2)
    for ax, image, name in zip(axes, images, ("HAADF", "ABF")):
        ax.imshow(image.intensity, cmap="gray", origin="lower")
        ax.set(xticks=[], yticks=[], title=name)
    plot.save(fig, "images/scanning-microscopy", formats=("png",))
```

![铝中一层铜原子的 HAADF 像和 ABF 像](images/scanning-microscopy.png)

*厚 32 Å 的铝中有一层宽 14 Å 的铜原子，电压 200 kV，沿 [001] 观察，每幅像宽 18 Å。左：散射到 50 至 100 mrad 的电子（HAADF），铜的原子柱比铝亮得多。右：探针外半圈的电子（ABF），所有原子柱都是暗的，铜的原子柱只是稍暗一些。*

探针依次位于 `scan.x` 和 `scan.y` 给出的各点。点的间距取到不损失信息的最大值，`image` 再严格算出各点之间的数值。显微镜的电子源有一定大小，会使每幅像变模糊，这由 `image` 的 `blur` 给出，不需要重新计算。

## 探测器 { #detectors }

一个探测器就是一对角度，即内角和外角，单位 mrad。选择角度时最好参照透镜的 `aperture`，它是探针的会聚半角：

| 探测器 | 角度 | 能看到什么 |
|---|---|---|
| 明场（BF） | 从 0 到会聚半角的一部分 | 样品的相位，与 HRTEM 像类似 |
| 环形明场（ABF） | 会聚半角的外半部分 | 所有原子柱都是暗的，轻原子也能看到 |
| 环形暗场（ADF、LAADF） | 从会聚半角到约 50 mrad | 还能看到应变和无序 |
| 高角环形暗场（HAADF） | 从会聚半角的三倍左右向外 | 原子是亮的，越重越亮，约为 $Z^{1.7}$ |

每个信号都是探针电子中的份额，经过标定的探测器测到的也是这个量。亮度与角度有关，所以请填写你所用显微镜的角度。

## 样品的相位 { #the-phase-of-the-sample }

原子的电场会使探针稍微偏转。利用这种偏转，可以在重原子旁边看到轻原子；样品很薄时，还能直接得到静电势。有两种结果用到它：

- **质心（iCOM）。** `scan.center_of_mass` 是每一点上电子的平均波矢，`scan.phase()` 对它积分，得到相位像。
- **分区探测器（DPC、iDPC）。** `Detector(inner, outer, segments, rotation)` 把圆环等分成几块，分别计数。`scan.phase(name)` 由各块之差计算相位，与带四分区探测器的显微镜相同。

下面的例子是钛酸锶，它的原子柱有三种：锶、钛和氧、只有氧。这里还保存了衍射花样：

```python
a = 3.905
titanate = build_crystal("perovskite", a, elements=("Sr", "Ti", "O"), repeat=(7, 7, 10))
microscope = ScanningMicroscopy(
    Lens(aperture=25, defocus=20),  # 焦点在样品中间
    {"HAADF": (60, 110), "ABF": (12.5, 25), "quarters": Detector(8, 50, 4, 45)},
    200,
    region=(1.5 * a, 1.5 * a, 3.5 * a, 3.5 * a),
    patterns=50,
    slice_thickness=a / 2,
    vibrations={"Sr": 0.024, "Ti": 0.017, "O": 0.030},
    samples=2,
)
scan = microscope.compute(titanate)
scan.patterns.shape  # (1, 32, 32, 103, 103)：厚度、y、x、ky 和 kx

options = {"pixel": 0.1, "blur": 0.3}
images = [scan.image("HAADF", **options), scan.image("ABF", **options),
          scan.phase("quarters", **options)]  # fmt: skip
row, on = abs(scan.y - 2 * a).argmin(), abs(scan.x - 2 * a).argmin()
beside = abs(scan.x - 2.25 * a).argmin()

with plot.style():
    fig, axes = plot.figure("double", 42, ncols=5)
    for ax, image in zip(axes, images):
        ax.imshow(image.intensity, cmap="gray", origin="lower")
    for ax, column in zip(axes[3:], (on, beside)):
        ax.imshow(scan.patterns[0, row, column] ** 0.5, cmap="gray", origin="lower")
    for ax, title in zip(axes, ("HAADF", "ABF", "iDPC", "on Sr", "beside Sr")):
        ax.set(xticks=[], yticks=[], title=title)
    plot.save(fig, "images/scanning-microscopy-phase", formats=("png",))
```

![钛酸锶的三幅像和两幅衍射花样](images/scanning-microscopy-phase.png)

*沿 [001] 观察的钛酸锶，电压 200 kV，厚 39 Å，每幅像宽两个晶胞。HAADF 显示锶的原子柱（亮）和钛的原子柱（灰），看不到氧的原子柱。在四个分区得到的相位（iDPC）中，它们之间出现了氧的原子柱，在 ABF 中也能隐约看到。右：探针位于锶原子柱上和位于它旁边时的衍射花样，画到 50 mrad，显示的是强度的平方根。*

样品很薄时，相位等于投影势乘以相互作用常数 $\sigma$，再经探针展宽。样品较厚时不再如此，衬度甚至可能反转，所以要比较厚度相同的像。

`patterns` 是要保存的最大角度，单位 mrad。花样上的点是 `window` 的各个波。花样很占内存：在这个例子中，四个晶胞就有 1100 万个数。因此请用较小的 `region`，或较大的 `step`。

## 探针的位置 { #where-the-probe-goes }

默认扫描整个盒子，盒子按周期重复。`region` 依次给出最小的 x 和 y、最大的 x 和 y，从盒子一角算起，单位 Å。区域的像在边缘处用自身的镜像延续，这只影响离边缘约 1 Å 以内的部分，对相位的影响更大一些。

点的间距是 $1/4k_a$ 或再小一点，其中 $k_a$ 是能通过光阑的最大波矢。像中没有超过 $2k_a$ 的波，所以这些点已经包含全部信息。在上面第一个例子中，间距是 0.31 Å。用更大的 `step` 可以节省时间，但这时 `image` 只能返回这些点本身的值。

每个探针只看到它周围的一部分样品，即宽度为 `window` 的正方形。默认宽度至少是 25 Å；如果探针因离焦、像差或样品厚而展得很宽，还会更大。对厚度不超过 200 Å 的金和铜，用默认宽度得到的信号与用整个样品得到的相差约 1 % 或更小，离焦量达到几百埃时也是如此。样品可以任意大，因为计算时间取决于点的数目，与盒子的大小无关。

要从更大的体系中切出样品，或者沿别的方向观察，请用 `specimen`，见[透射电子显微术](electron-microscopy.md#a-sample-for-the-beam)。

## 热运动 { #thermal-motion }

大角度散射有很大一部分来自原子的振动，所以计算 HAADF 像必须考虑振动。可以把模拟的各帧交给 `compute`，也可以给出 `vibrations`（均方位移，单位 Å²）和 `samples`，见[透射电子显微术](electron-microscopy.md#thermal-motion)。样品较厚时，每个原子柱里已经有许多原子参与平均，所以往往只需要几个构型。

## 参数 { #parameters }

`ScanningMicroscopy(lens, detectors, voltage=200.0, *, region=None, step=None, patterns=None, window=None, zone_axis=(0, 0, 1), k_max=None, slice_thickness=1.0, tilt=(0, 0), depths=None, vibrations=None, samples=1, seed=0, bonding=None, device="cpu", precision="mixed")`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `lens` | Lens | | | 形成探针的[透镜](electron-microscopy.md#the-lens)。它的 `aperture` 是会聚半角，`defocus` 是焦点在入射面以下的深度，`focal_spread` 也计算在内。`angular_spread` 必须为 0 |
| `detectors` | dict | | mrad | 每个探测器一个名称，值是它的两个角度，或 `Detector(inner, outer, segments=1, rotation=0.0)` |
| `voltage` | float64 | 200.0 | kV | 加速电压 |
| `region` | tuple of float64 | None | Å | 扫描的区域：先是最小的 x 和 y，再是最大的。None 表示整个盒子 |
| `step` | float64 | None | Å | 点的最大间距。None 表示在不损失信息的前提下取最大间距 |
| `patterns` | float64 | None | mrad | 要保存的衍射花样的最大角度。None 表示不保存 |
| `window` | float64 | None | Å | 一个探针看到的那部分样品的宽度。None 表示根据透镜和厚度选取 |
| `k_max` | float64 | None | 1/Å | 垂直于电子束方向计算到的最大波矢，以 1/d 表示。None 表示取 5 1/Å，如果探测器最大角度的 1.2 倍更大，就取后者 |

`rotation` 是从 x 到第一个分区中线的角度，单位为度。`zone_axis`、`slice_thickness`、`tilt`、`depths`、`vibrations`、`samples`、`seed`、`bonding`、`device` 和 `precision` 与 [`TransmissionMicroscopy`](electron-microscopy.md#parameters) 的相同。

`compute(system, *, progress=None, cancel=None)` 接受一个体系或多帧，体系要有 `element` 列。`progress` 被调用时，参数是已完成的探针数和探针总数。

**精度。** 如果 `k_max` 离探测器的外角太近，探测器计到的电子就会偏少：对于金，`k_max` 取在 125 mrad 时，80 到 125 mrad 的探测器少计 13 %；用默认值时，少计不到 1 %。自己给出的 `k_max` 可以小于默认值，但不能小于探测器的角度。对没有振动的完美晶体，计算用的平面应与原子层重合，因此要把 `slice_thickness` 设为原子层的间距：对于铜，平面间距取 1 Å 会使 HAADF 信号改变 8 %。考虑振动后，差别约为 2 % 或更小。

**计算量。** 时间与点的数目、窗口的面积、`k_max` 的平方以及平面的数目成正比。会聚半角加倍，点的数目就是原来的四倍。如果窗口与整个样品一样宽，每个探针都是同一组平面波的叠加，平面波的数目不多，只需让它们穿过样品一次，就能得到所有的点以及 `focal_spread` 的所有焦点。这样得到的信号相同，速度快几倍。只要平面波比点少，并且内存放得下，程序就会自动这样做。因此，宽 20 到 30 Å 的周期性晶胞很适合作为晶体的样品。

## 结果 { #results }

`compute` 返回 `Scan`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `signals` | dict of (D, Y, X) float64 | 每个探测器在各个厚度、各个点上的电子份额；有 S 个分区的探测器是 (D, S, Y, X) |
| `center_of_mass` | (D, 2, Y, X) float64 | 电子沿 x 和 y 的平均波矢，以 1/d 表示，单位 1/Å；乘以 $\lambda$ 就是平均角度 |
| `x`、`y` | (X,) 和 (Y,) float64 | 探针的位置，从盒子一角算起，单位 Å |
| `size` | (2,) float64 | 扫描区域的宽和高，单位 Å |
| `thickness` | (D,) float64 | 各个厚度，单位 Å |
| `axes` | (2, 3) float64 | x 和 y 在体系中的方向 |
| `patterns` | (D, Y, X, Q, P) float32，或 None | 每个点的衍射花样中，各个波所占的电子份额 |
| `kx`、`ky` | (P,) 和 (Q,) float64，或 None | 花样的波矢，以 1/d 表示，单位 1/Å |
| `detectors` | dict | 各个探测器，按名称存放 |
| `aperture`、`wavelength` | float64 | 探针的最大波矢，单位 1/Å；波长，单位 Å |

`scan.image(detector, *, depth=-1, pixel=None, blur=0.0, dose=None, seed=0)` 和 `scan.phase(detector=None, *, depth=-1, pixel=None, blur=0.0)` 返回 [`Micrograph`](electron-microscopy.md#results)：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `detector` | str | | | 探测器的名称，`image` 会把它的各个分区相加；用于 `phase` 时，是至少有三个分区的探测器的名称，None 表示用质心 |
| `depth` | int32 | -1 | | 用第几个厚度，最后一个最厚 |
| `pixel` | float64 | None | Å | 像素的最大尺寸。None 表示返回扫描的各点 |
| `blur` | float64 | 0.0 | Å | 电子源的大小和样品的移动，以标准差表示 |
| `dose` | float64 | None | 1/Å² | 单位面积的电子数，用来加入计数噪声。None 表示没有噪声 |
| `seed` | int64 | 0 | | 噪声的随机数种子 |

## 错误 { #errors }

遇到下面几种情况，会报 `InvalidParameter`：

- 透镜没有光阑，或者带有 `angular_spread`；
- 探测器、花样或光阑超出了自己给出的 `k_max`；
- `region` 在盒子之外，或者 `step`、`window` 或 `patterns` 不是正数；
- 扫描的 `step` 太大，无法算出各点之间的数值，却给出了 `pixel` 或 `blur`；
- 对分区少于三个的探测器，或者不包含探针边缘的探测器，要求计算 `phase`；
- [透射电子显微术](electron-microscopy.md#errors)中列出的情况。

体系没有 `element` 列时，报 `MissingProperty`。

## 定义 { #definition }

位于 $\mathbf r_0$ 的探针在入射面上的波是

$$
\psi(\mathbf r) \propto \sum_{k<k_a} e^{-i\chi(\mathbf k)}\,
e^{2\pi i\mathbf k\cdot(\mathbf r-\mathbf r_0)},
$$

其中 $\chi$ 是透镜的相位。它穿过样品的过程见[透射电子显微术](electron-microscopy.md#definition)，样品后面的 $|\psi(\mathbf k)|^2$ 就是衍射花样。探测器在它的角度 $\lambda k$ 范围内对花样求和。质心是 $\langle\mathbf k\rangle = \sum\mathbf k|\psi(\mathbf k)|^2/\sum|\psi(\mathbf k)|^2$，相位 $\varphi$ 通过 Fourier 级数，在最小二乘的意义上满足

$$
\nabla\varphi = 2\pi\langle\mathbf k\rangle .
$$

探测器有 $n$ 个分区，方向为 $\mathbf u_s$，信号为 $I_s$ 时，质心换成

$$
\langle\mathbf k\rangle \approx \frac{\pi k_a}{n\sin(\pi/n)}\sum_s I_s\,\mathbf u_s ,
$$

圆盘整体移动时，这个式子成立（[Lazić、Bosch 和 Lazar 2016](../reference/references.md#lazic2016)）。

一个探针的信号与 `ConvergentBeamDiffraction` 在同一位置的结果相同。这些信号与薄样品的弱相位理论、单个原子的类 Rutherford 散射以及 abTEM 比较过。

!!! quote "请引用"
    散射因子引用 [Lobato 等 (2026)](../reference/references.md#lobato2026)，方法引用 [Cowley 和 Moodie (1957)](../reference/references.md#cowley1957)，由探针偏转得到相位引用 [Lazić、Bosch 和 Lazar (2016)](../reference/references.md#lazic2016)。

## 另见 { #see-also }

- [透射电子显微术](electron-microscopy.md)计算 HRTEM 像和衍射花样，并介绍透镜和样品。
- [原子振动](atomic-vibrations.md)从模拟中计算均方位移。
- [多晶](../structures/build/polycrystals.md)和[位错](../structures/build/dislocations.md)介绍如何构建样品。

<!-- translated from 8405ce6ca4e5 -->
