# 透射电子显微术

透射电子显微镜让一束快电子穿过薄样品，再把离开样品的波放大成像。像上能看到原子柱，所以要把模拟得到的晶界、位错、析出相或层错与实验比较，这往往是最直接的办法。不过，像并不是原子的分布图：电子在样品里会散射很多次，透镜又把波的相位变成衬度，而衬度随离焦量和厚度变化。

`TransmissionMicroscopy` 用多片层法（multislice），从原子坐标算出离开样品的波。有了这个波，就能通过 `Lens` 得到高分辨像（HRTEM），也能得到包含多次散射的衍射花样。`ConvergentBeamDiffraction` 计算电子束聚焦在样品一点上时的花样（CBED）。这些计算都可以在 CPU 上做，也可以在 [NVIDIA 和 AMD GPU](../simulation/gpu.md) 上做。

下面的例子构建铜的一个倾转晶界，弛豫后计算四种厚度的样品在像差校正电镜里的像：

```python
import numpy as np
from mdapy.analysis.microscopy import Lens, TransmissionMicroscopy, specimen
from mdapy.build import GrainBoundary, build_bicrystal, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import plot

copper = build_crystal("fcc", 3.615, elements="Cu")
boundary = GrainBoundary((0, 0, 1), 5, (3, 1, 0))
bicrystal = build_bicrystal(copper, boundary, thickness=30)
bicrystal = minimize(bicrystal, EAM.zhou(["Cu"])).system

# 在晶界周围切出 45 x 45 x 100 Å 的块，双晶的倾转轴 x 沿电子束方向
grain, z = bicrystal["grain"], bicrystal["positions"][:, 2]
middle = (z[grain == 0].max() + z[grain == 1].min()) / 2
sample = specimen(bicrystal, (1, 0, 0), (45, 45, 100), center=(0, 0, middle))

microscope = TransmissionMicroscopy(300, depths=[25, 50, 75, 100], vibrations=0.02)
wave = microscope.compute(sample)
lens = Lens(
    defocus=-60, spherical=-1.5e5, aperture=28, focal_spread=30, angular_spread=0.1
)
images = [wave.image(lens, depth=i, pixel=0.2, blur=0.25) for i in range(4)]
images[0].intensity.shape  # (225, 225)，行沿 y，列沿 x
images[0].x[:3]  # 前几个像素的中心：0.1、0.3 和 0.5 Å

with plot.style():
    fig, axes = plot.figure("double", 50, ncols=4)
    for ax, image in zip(axes, images):
        ax.imshow(image.intensity, cmap="gray", origin="lower", extent=(0, 45, 0, 45))
        # 块的边缘会干扰附近的像
        ax.set(xlim=(5, 40), ylim=(5, 40), xticks=[], yticks=[],
               title=f"{image.thickness:.0f} Å")  # fmt: skip
    plot.save(fig, "images/electron-microscopy", formats=("png",))
```

![四种厚度下铜晶界的像](images/electron-microscopy.png)

*铜的 Σ5 (310)[001] 晶界在 300 kV 下的 HRTEM 计算像，沿倾转轴观察，样品厚 25 到 98 Å，每幅像宽 35 Å。样品最薄时，每个亮点就是一个原子柱，晶界上风筝形的结构单元很清楚。样品变厚，原子的位置没有变，原子柱之间的衬度却变了；到 98 Å，像与结构已经没有简单的对应关系。*

四种厚度只需要计算一次，因为 `depths` 会保存每个厚度处的波。换一个透镜也不用重新计算，再调用一次 `wave.image` 即可。因此，很容易算出一张随离焦量和厚度变化的像的表，这也是确定实验像拍摄条件的常用办法。

## 为电子束准备样品 { #a-sample-for-the-beam }

`zone_axis` 是从样品指向电子源的方向，电子束沿相反方向前进，与[电子衍射](electron-diffraction.md)相同。在垂直于电子束的方向，样品随盒子周期重复。为此，要有两个盒子矢量与电子束垂直，并且彼此垂直，多数模拟用的正交盒子就是这样。第三个矢量可以沿任意方向。像的 x 向右，y 向上，这两个方向保存在结果的 `axes` 中。

要沿别的方向观察，用 `specimen(system, zone_axis, size, center=None)` 从体系中切出一块，并把它转到 `zone_axis` 沿 z 的方向。体系有周期性时，会按块的大小自动重复。块的边缘处原子接不上，所以块要比想看的区域宽约 10 Å；样品厚或离焦量大时，还要更宽。

沿电子束方向，如果体系有周期性，样品就是整个盒子；没有周期性，样品就是原子所占的范围。从 H 到 Og 的元素都可以计算。

## 透镜 { #the-lens }

`Lens` 描述显微镜：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `defocus` | float64 或 `"scherzer"` | 0.0 | Å | 焦点在出射面之前的距离，正值为欠焦。`"scherzer"` 表示 $1.2\sqrt{C_S\lambda}$ |
| `spherical` | float64 | 0.0 | Å | 球差 $C_S$，1 mm 等于 10⁷ Å |
| `aperture` | float64 | None | mrad | 物镜光阑的半角，用于会聚束时是会聚半角。None 表示没有光阑 |
| `focal_spread` | float64 | 0.0 | Å | 焦点的标准差，来自电子的能量展宽和电源的噪声 |
| `angular_spread` | float64 | 0.0 | mrad | 照明角度沿每个方向的标准差 |
| `aberrations` | dict | {} | Å、度 | 其他像差 $C_{nm}$，n 最大为 5，每个是一个系数和一个角度，例如像散 `{"C12": (20, 45)}`；`"C21"` 是彗差，`"C23"` 是三重像散，`"C50"` 是五阶球差 |

有了两个展宽，照明就是部分相干的。MDAPY 对焦点和角度求和，把各个像加起来，所以样品很厚时结果也是准确的，而包络函数在这时并不准确。光阑大、像差强时，可能需要几千幅像。

`lens.contrast_transfer(k, voltage)` 返回衬度传递函数，它表示样品在波矢 k 处的弱相位在像中有多强、符号如何。`lens.phase(kx, ky, voltage)` 返回像差的相移 $\chi$。这里和所有结果中的波矢都是 1/d，单位 1/Å，不含因子 2π，与 `ElectronDiffraction` 相同。

`wave.image` 的参数如下：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `lens` | Lens | | | 物镜 |
| `depth` | int32 | -1 | | 用第几个厚度，最后一个最厚 |
| `pixel` | float64 | None | Å | 像素的最大尺寸，每个像素取其面积内的平均强度。None 表示返回各点的强度，点的密度由像本身决定 |
| `blur` | float64 | 0.0 | Å | 曝光期间样品移动的标准差 |
| `dose` | float64 | None | 1/Å² | 单位面积的电子数，用来加入计数噪声。None 表示没有噪声 |
| `seed` | int64 | 0 | | 噪声的随机数种子 |

## 包含多次散射的衍射 { #diffraction-with-multiple-scattering }

`wave.diffraction()` 返回同一个波的衍射花样。[`ElectronDiffraction`](electron-diffraction.md) 计算的是运动学花样，而这里能看到电子在各束之间来回转移，所以强度随厚度变化。用会聚束时，每个斑点展开成一个圆盘，盘内的花纹对厚度、倾转和晶体的对称性都很敏感：

```python
from mdapy.analysis.microscopy import ConvergentBeamDiffraction

gold = build_crystal("fcc", 4.08, elements="Au", repeat=(1, 1, 100))
depths = np.arange(0, 401, 4.08)
beams = TransmissionMicroscopy(300, depths=depths).compute(gold).diffraction()
beams.intensity.shape  # (99, 41, 41)：厚度、ky 和 kx
middle = len(beams.kx) // 2  # 透射束

silicon = build_crystal("diamond", 5.431, elements="Si")
# 沿 [111]；块的宽度决定花样上点的间距
block = specimen(silicon, (1, 1, 1), (53.77, 53.21, 300))
probe = Lens(aperture=5.5)
still = ConvergentBeamDiffraction(probe, 200, k_max=2.0).compute(block)
moving = ConvergentBeamDiffraction(
    probe, 200, k_max=2.0, vibrations=0.018, samples=4
).compute(block)

with plot.style():
    fig, axes = plot.figure("double", 58, ncols=3)
    ax = axes[0]
    for h, k, label in ((0, 0, "000"), (2, 0, "200"), (2, 2, "220"), (4, 0, "400")):
        beam = beams.intensity[:, middle + k, middle + h]
        ax.plot(beams.thickness / 10, beam, label=label)
    ax.set(xlabel="Thickness (nm)", ylabel="Share of the electrons", yscale="log",
           ylim=(1e-4, 1.5))  # fmt: skip
    ax.legend(ncols=2, loc=(0.3, 0.66))
    for ax, pattern, title in zip(axes[1:], (still, moving), ("still", "vibrating")):
        level = np.log10(pattern.intensity[0] / pattern.intensity[0].max() + 1e-9)
        ax.imshow(
            level, cmap="gray", origin="lower", vmin=-4.5, vmax=0, extent=(-2, 2, -2, 2)
        )
        ax.set(xticks=[], yticks=[], title=title)
    plot.save(fig, "images/electron-microscopy-diffraction", formats=("png",))
```

![金的各衍射束随厚度的变化，以及硅的会聚束花样](images/electron-microscopy-diffraction.png)

*左：金晶体沿 [001]、300 kV 下，透射束和三类斑点中各一个斑点所占的电子份额，电子在各束之间来回转移。中、右：硅沿 [111]、200 kV、厚 300 Å 的会聚束花样，范围到 2 1/Å，对数标度。原子像室温下那样振动时，圆盘之间也有散射电子。*

`ConvergentBeamDiffraction(lens, voltage=200, position=None, ...)` 把电子束聚焦在 `position` 上，即该点从盒子一角算起的 x 和 y，单位 Å，默认在正中。透镜的 `aperture` 是会聚半角，`defocus` 是焦点在入射面以下的深度。这里的电子束是相干的，所以两个展宽必须为零。

## 热运动 { #thermal-motion }

在任何温度下，原子都不在理想位置上，这会减弱斑点，并把电子散射到斑点之间。考虑热运动有两种办法：

- **模拟的各帧。** 把盒子相同的若干帧，以列表或轨迹的形式交给 `compute`，例如 NVT 系综模拟的各帧。每一帧单独散射，再平均强度，因为电子穿过样品远比原子移动快。这样也包含了原子之间关联的运动。
- **随机位移。** `vibrations` 是三个方向合计的均方位移 $\langle u^2\rangle$，单位 Å²。它可以是一个数，可以是每种元素一个数的字典，也可以是每个原子一个数的数组，[原子振动](atomic-vibrations.md)计算的就是这个量。`samples` 是参与平均的随机构型数。

像和斑点只需要很少的构型，斑点之间的弱强度则需要更多。

## 参数 { #parameters }

`TransmissionMicroscopy(voltage=200.0, *, zone_axis=(0, 0, 1), k_max=5.0, slice_thickness=1.0, tilt=(0, 0), depths=None, vibrations=None, samples=1, seed=0, device="cpu", precision="mixed")`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `voltage` | float64 | 200.0 | kV | 加速电压 |
| `zone_axis` | tuple of float64 | (0, 0, 1) | | 从样品指向电子源的笛卡尔方向 |
| `k_max` | float64 | 5.0 | 1/Å | 参与计算的最大横向波矢，以 1/d 表示；对应的散射角是 $\lambda k$，在 200 kV 下为 125 mrad |
| `slice_thickness` | float64 | 1.0 | Å | 原子的势集中到一系列平面上，这是平面之间的最大距离 |
| `tilt` | tuple of float64 | (0, 0) | mrad | 电子束与晶带轴之间沿 x 和 y 的夹角，用于稍微偏离晶带轴的样品 |
| `depths` | array_like | None | Å | 保存波的各个厚度，每个取最近的平面。None 表示整个样品 |
| `vibrations` | float64、dict 或 array_like | None | Å² | 随机位移的均方位移，见[热运动](#thermal-motion) |
| `samples` | int32 | 1 | | 每一帧的随机构型数 |
| `seed` | int64 | 0 | | 位移的随机数种子 |
| `device` | str | `"cpu"` | | `"cpu"` 或 `"cuda"`，后者在 [GPU](../simulation/gpu.md) 上计算 |
| `precision` | str | `"mixed"` | | `"mixed"` 或 `"double"` |

`ConvergentBeamDiffraction` 有同样的关键字参数。两者的 `compute(system, *, progress=None, cancel=None)` 接受一个体系或多帧，都需要 `element` 列。

**精度。** 对于 Al、Cu、Au 和 W 晶体，厚度不超过 200 Å、300 kV、带热位移时，`k_max` 和 `slice_thickness` 的默认值各自使一束的电子份额改变至多 0.008。重原子不振动、排成完整的原子柱时要求更高，误差可达 0.03。拿不准时，用 `k_max=8` 和 `slice_thickness=0.5` 再算一次。散射到 `k_max` 以外的电子不再参与计算，所以强度之和略小于 1。混合精度用单精度计算波，对同样的晶体，与双精度相差约 1 × 10⁻⁵。

**计算量。** 所需时间与样品面积乘以 `k_max` 的平方成正比，也与平面数成正比，原子数几乎没有影响。

## 结果 { #results }

`TransmissionMicroscopy.compute` 返回 `ExitWave`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `amplitudes` | (F, D, Y, X) complex64，双精度时为 complex128 | 每一帧、每个厚度下各个波的振幅 |
| `kx`、`ky` | (X,) 和 (Y,) float64 | 波矢，以 1/d 表示，单位 1/Å；正中的零点是透射束 |
| `thickness` | (D,) float64 | 各个厚度，单位 Å |
| `size` | (2,) float64 | 样品的宽和高，单位 Å |
| `axes` | (2, 3) float64 | x 和 y 在体系中的方向 |
| `voltage`、`wavelength` | float64 | 单位分别是 kV 和 Å |
| `device` | str | `image` 在哪里计算 |

它的方法 `wave(frame=0, depth=-1)` 返回出射面上各点的复数波。`image` 返回 `Micrograph`，字段如下：

| 属性 | 类型 | 含义 |
|---|---|---|
| `intensity` | (Y, X) float64 | 强度与没有样品时的电子束强度之比 |
| `x`、`y` | (X,) 和 (Y,) float64 | 像素中心，从盒子一角算起，单位 Å |
| `axes` | (2, 3) float64 | x 和 y 在体系中的方向 |
| `thickness` | float64 | 样品厚度，单位 Å |

`diffraction()` 和 `ConvergentBeamDiffraction.compute` 返回 `DiffractionPattern`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `intensity` | (D, Y, X) float64 | 每个厚度下各个波所占的电子份额 |
| `kx`、`ky` | (X,) 和 (Y,) float64 | 波矢，以 1/d 表示，单位 1/Å |
| `thickness`、`axes`、`wavelength` | | 同上 |

这些波属于盒子。盒子沿 x 有 n 个晶胞时，晶体的斑点每隔 n 列出现一次。

## 错误 { #errors }

遇到下面几种情况，会报 `InvalidParameter`：

- 盒子没有两个既垂直于电子束又彼此垂直的矢量，这时请用 `specimen`；
- 各帧的盒子不同，或者一帧也没有；
- 某个深度超过盒子，或者 `k_max` 不小于 $1/\lambda$；
- 会聚束的透镜没有光阑、带有展宽，或者允许 `k_max` 以外的波通过；
- 透镜的展宽需要超过 20 000 幅相干像，减小光阑可以减少像的数目；
- 参数超出范围，或者用了 `device="cuda"` 但没有 GPU。

体系没有 `element` 列时，报 `MissingProperty`。

## 定义 { #definition }

原子是相互独立的：样品的势等于各个中性原子的势之和，由 [Lobato 等 (2026)](../reference/references.md#lobato2026) 的相对论电子散射因子 $f_e$ 得到，适用于任意散射角。样品分成间距为 $\Delta$ 的平面。原子的势中变化平缓的部分，按原子到上下两个平面的距离由二者分担；原子核附近变化剧烈的部分则放在较近的平面上，否则原子散射到大角度的电子会偏少。势的波矢 $\mathbf k$ 取到 `k_max` 的 2.75 倍。一个平面使波的相位改变，改变量是相互作用常数 $\sigma$ 乘以平面的投影势：

$$
\psi \rightarrow e^{i\sigma v(\mathbf r)}\,\psi, \qquad
\sigma v(\mathbf r) = \frac{\gamma\lambda}{A}\sum_{\mathbf k}\sum_j f_e(k)\,
e^{2\pi i\mathbf k\cdot(\mathbf r-\mathbf r_j)},
$$

其中 $\gamma$ 是电子的相对论质量与静止质量之比，$A$ 是样品的面积。在平面之间，波自由传播：

$$
\psi(\mathbf k) \rightarrow e^{2\pi i\Delta\left(\sqrt{1/\lambda^2-|\mathbf k+\mathbf k_0|^2}
-\sqrt{1/\lambda^2-k_0^2}\right)}\,\psi(\mathbf k),
$$

其中 $\mathbf k_0$ 对应 `tilt`。电子束倾斜 $\theta$ 角时，在每个薄片中走过的路程变为 $1/\cos\theta$ 倍，相位移动也乘以同一因子。这就是 [Cowley 和 Moodie (1957)](../reference/references.md#cowley1957) 的多片层法，只是传播因子用严格的形式，不用小角近似。透镜的相位是

$$
\chi(\mathbf k) = \frac{2\pi}{\lambda}\sum_{nm}\frac{C_{nm}}{n+1}(\lambda k)^{n+1}
\cos\big(m(\phi-\phi_{nm})\big), \qquad C_{10} = -\text{defocus},\quad C_{30} = C_S,
$$

像是 $|\mathcal F^{-1}[e^{-i\chi}\psi]|^2$ 对焦点和照明角度的平均。对运动的原子求平均，用的是 [Loane、Xu 和 Silcox (1991)](../reference/references.md#loane1991) 的冻结声子方法。在样品中损失能量的电子，例如激发了等离激元的电子，没有包括在内。实验像如果没有做能量过滤，这些电子会加上一层平滑的背底。

厚晶体的结果与 Bloch 波比较过，薄晶体的结果与运动学理论比较过，也与 abTEM 比较过。使用同样的散射因子时，abTEM 的网格越细，它的出射波就越接近 MDAPY 的结果。

!!! quote "请引用"
    散射因子引用 [Lobato 等 (2026)](../reference/references.md#lobato2026)，方法引用 [Cowley 和 Moodie (1957)](../reference/references.md#cowley1957)。[Kirkland (2020)](../reference/references.md#kirkland2020) 的书对这种方法有详细讲解。

## 另见 { #see-also }

- [扫描透射电子显微术](scanning-microscopy.md)计算聚焦探针的像，例如 HAADF 像。
- [衍射衬度](diffraction-contrast.md)用一束电子计算大样品中位错和位错环的像。
- [电子衍射](electron-diffraction.md)计算任意形状的周期性盒子的运动学花样。
- [原子振动](atomic-vibrations.md)从模拟中计算均方位移。
- [晶界](../structures/build/grain-boundaries.md)和[位错](../structures/build/dislocations.md)介绍如何构建样品。

<!-- translated from d0d426a56bab -->
