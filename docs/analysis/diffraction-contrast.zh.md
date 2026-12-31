# 衍射衬度

位错、位错环和层错的电子显微照片大多是衍射衬度（diffraction contrast）像。先倾转样品，使晶体的一个反射 $\mathbf g$ 很强，再用光阑只让一束电子通过：让透射束通过得到明场像，让衍射束通过得到暗场像。缺陷附近的晶面是弯曲的，那里衍射的电子更多或更少，缺陷就显示为暗线或亮线。这种像看不到原子，但样品的宽度和厚度可以达到几百纳米。

`DiffractionContrast` 从原子位置计算这种像。它让透射束和几个衍射束穿过样品，并包含多次散射。不需要先识别缺陷，也不需要弹性模型，因为位移直接来自模拟。计算一千万个原子只需几秒。它可以在 CPU 以及 [NVIDIA 和 AMD GPU](../simulation/gpu.md) 上运行。

下面的例子在铁的薄膜中放入两个 Burgers 矢量不同的间隙型位错环，弛豫原子，然后计算四幅像。在显微镜中通常就是这样确定 Burgers 矢量 $\mathbf b$ 的，因为 $\mathbf g\cdot\mathbf b = 0$ 时位错几乎看不见：

```python
import numpy as np
from mdapy import Box
from mdapy.analysis.microscopy import DiffractionContrast, Lens
from mdapy.build import add_interstitials, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import plot

iron = build_crystal("bcc", 2.866, elements="Fe")
foil = build_crystal("bcc", 2.866, elements="Fe", repeat=(64, 32, 36))
foil = foil.with_box(Box(foil.box.matrix, pbc=(True, True, False)))


def add_loop(system, center, burgers, radius=16.0):
    """A disk of atoms added, one to each row of atoms along the Burgers vector."""
    x = system["positions"] - center
    along = x @ burgers / (burgers @ burgers)
    across = np.linalg.norm(x - np.outer(along, burgers), axis=1)
    disk = (abs(along) < 0.5) & (across < radius)
    apart = system["positions"] - np.outer(disk, burgers / 4)
    added = apart[disk] + burgers / 2
    return add_interstitials(system.with_columns(positions=apart), "Fe", positions=added)


foil = add_loop(foil, (45.7, 45.8, 51.3), 1.433 * np.array([1, 1, 1]))
foil = add_loop(foil, (137.6, 45.8, 51.3), 1.433 * np.array([1, -1, 1]))
foil = minimize(foil, EAM.zhou(["Fe"]), max_force=0.003).system

g110 = DiffractionContrast(iron, (1, 1, 0), vibrations=0.02).compute(foil)
other = DiffractionContrast(iron, (1, -1, 0), vibrations=0.02).compute(foil)
weak = DiffractionContrast(iron, (1, 1, 0), excitation_error=0.02, vibrations=0.02)
lens = Lens(aperture=3)
images = {
    "bright field, (1 1 0)": g110.bright_field(lens, pixel=1),
    "dark field, (1 1 0)": g110.dark_field(lens, pixel=1),
    "dark field, (1 -1 0)": other.dark_field(lens, pixel=1),
    "weak beam, (1 1 0)": weak.compute(foil).dark_field(lens, pixel=1),
}
g110.intensity()[0, :2]  # 前两束的电子份额

with plot.style():
    fig, axes = plot.figure("double", 90, nrows=2, ncols=2)
    for ax, (name, image) in zip(axes.flat, images.items()):
        ax.imshow(image.intensity, cmap="gray", origin="lower")
        ax.set(xticks=[], yticks=[], title=name)
    plot.save(fig, "images/diffraction-contrast", formats=("png",))
```

![两个位错环的明场像、暗场像和弱束像](images/diffraction-contrast.png)

*103 Å 厚的铁中两个直径 32 Å 的间隙型位错环，200 kV，沿 [001] 观察：左边的 Burgers 矢量是 ½[111]，右边的是 ½[1-11]。每幅像宽 183 Å。用反射 (110) 成像时，只有左边的环衬度很强，因为 $\mathbf g\cdot\mathbf b$ 对左边的环是 1，对右边的环是 0。用 (1-10) 时正好相反。弱束像按自身的最亮点调整了亮度，左边环的边缘显示为两段亮弧。右边的环没有完全消失，因为它的应变也使晶面略微弯曲。*

## 双束条件 { #the-two-beam-condition }

`reflection` 是在显微镜中选用的反射，用它在 `crystal` 盒子中的指数表示。MDAPY 会倾斜电子束，使这个反射的偏离参量等于给定的 `excitation_error`：

- $s = 0$ 是默认值，即 Bragg 条件。这时反射最强，缺陷的衬度又强又宽。
- $s > 0$，取千分之几 1/Å，常用于明场像。$s$ 是反射到 Ewald 球的距离，反射在球内时为正。
- $s$ 取 0.02 1/Å 或更大，就是弱束法。完美晶体是暗的，只有紧靠位错、弯曲很强的晶面是亮的，所以线宽只有几纳米或更窄。在显微镜中，这个条件常写成 g(ng)：反射的第 $n$ 个倍数满足 Bragg 条件。它对应 $s = (n-1)\lambda g^2/2$。

要只留下一个强反射，还必须让晶体绕 $\mathbf g$ 的方向转动，偏离晶带轴。这个角度就是 `roll`。默认情况下，MDAPY 尝试 60 到 170 mrad 之间的角度，选取其他反射都最弱的那一个。`reflections()` 列出电子束激发的反射，请用它检查所选的反射是否单独很强：

```python
contrast = DiffractionContrast(iron, (1, 1, 0), vibrations=0.02)
contrast.roll, contrast.extinction_distance  # 156 mrad，364 Å
contrast.reflections().head(4)  # 先是 (1 1 0)，然后是有干扰的反射
contrast.beams[:3]  # (0 0 0)、(1 1 0) 和 (-3 -3 0)
```

表中的 `share` 是只有这一个反射时，它最多能从电子束中得到的份额。默认的计算包含这个反射的各个倍数，即*系统列*（systematic row），因为它们总是靠近 Ewald 球。`beams=(0, 1)` 只保留两束，与多数教科书相同。也可以给出任意几束的指数，例如 `reflections()` 中最强的几个。其他反射都忽略，它们的电子留在所包含的各束中。

## 样品 { #the-sample }

`crystal` 是完美晶体的单胞。它只用来定义指数和电子束的方向，程序不会把样品与它比较。如果样品是转过的，请给出与 [`build_crystal`](../structures/build/crystals.md) 相同的 `orientation`，即沿 x、y 和 z 的晶向。这时反射的指数仍然是单胞的指数：

```python
from mdapy.build import insert_dislocation

axes = [(1, 1, 1), (1, 1, -2), (-1, 1, 0)]
rotated = build_crystal("bcc", 2.866, elements="Fe", orientation=axes, repeat=(40, 4, 40))
burgers = (2.866 * 3**0.5 / 2, 0, 0)
edge = insert_dislocation(rotated, burgers, line="y", normal="z", center=(100, 0, 81.3))
contrast = DiffractionContrast(iron, (1, 1, 0), orientation=axes, excitation_error=0.02)
line = contrast.compute(edge).dark_field()
```

反射必须与电子束垂直，即靠近像平面。电子束沿 `zone_axis` 的反方向传播，对盒子的要求与[透射电子显微术](electron-microscopy.md#a-sample-for-the-beam)相同。要从更大的体系中切出一块，请用 `specimen`。样品有多个晶粒时，只有自身反射被激发的晶粒才产生衍射。请给出要显示为亮的那个晶粒的取向。

原子要充分弛豫。离缺陷较远处的应变最后才弛豫好，而像对它很敏感。在第一个例子中，与弛豫到 0.001 eV/Å 相比，只弛豫到 0.01 eV/Å 时弱束像的变化达到其衬度的 40 %，弛豫到 0.003 eV/Å 时为 3 %。

表面也很重要。厚晶体的各束强度取决于准确的厚度，所以请用有自由表面的样品：让盒子沿电子束方向为非周期。在周期性盒子中，因缺陷而移出盒子表面的原子会出现在另一侧，于是表面上有了台阶，在弱束像中可以看到。

在像平面内，位移必须与周期性盒子相容。单个位错做不到这一点，像在盒子边缘会有一条线。这时只看像的中部，或者用一对符号相反的位错。

像是沿电子束方向在出射面上的投影。电子束的倾角最大可达 200 mrad，所以在 1000 Å 厚的样品中，位于中部的缺陷在像中的位置最多会比它在盒子中的位置偏移 100 Å。

## 振动与吸收 { #vibrations-and-absorption }

原子的振动会减弱反射，并把电子散射到大角度，这些电子被光阑挡住。样品较厚时，这种吸收很重要：它使厚度条纹衰减，也使明场像和暗场像不再互补。给出 `vibrations`，即原子的均方位移（单位 Å²），就能同时考虑这两种效应。均方位移可以从模拟中得到，见[原子振动](atomic-vibrations.md)。

```python
crystal = build_crystal("bcc", 2.866, elements="Fe", repeat=(2, 2, 700))
depths = np.arange(0, 2001, 20)

with plot.style():
    fig, axes = plot.figure("double", 55, ncols=2)
    for ax, vibrations in zip(axes, (None, 0.02)):
        thick = DiffractionContrast(iron, (1, 1, 0), depths=depths, vibrations=vibrations)
        wave = thick.compute(crystal)
        bright, dark = wave.intensity()[:, :2].T
        ax.plot(wave.thickness, bright, label="bright field")
        ax.plot(wave.thickness, dark, label="dark field")
        ax.set(xlabel="Thickness (Å)", ylabel="Intensity", ylim=(0, 1.05),
               title="without vibrations" if vibrations is None else "with vibrations")  # fmt: skip
    axes[1].legend()
    plot.save(fig, "images/diffraction-contrast-thickness", formats=("png",))
```

![透射束和衍射束的强度随厚度的变化](images/diffraction-contrast-thickness.png)

*铁在 Bragg 条件下，透射束和 (110) 反射的强度随厚度的变化，200 kV。电子在两束之间来回转移。如果只有这两束，一个周期就是消光距离，约 360 Å；系统列中的其他束把它缩短到约 300 Å，并占去最多 18 % 的电子。考虑振动后，条纹逐渐消失，两束都损失电子。*

如果位置来自分子动力学模拟，原子已经偏离了平衡位置。这时把各帧与 `thermal=True` 一起给出，反射就不会再次减弱，但计算吸收仍然需要 `vibrations`。平均的是各帧的强度，而不是位置。

这里只包含振动引起的散射，不包含因激发等离激元或内壳层而损失能量并离开光阑的电子。因此，除非显微镜做了能量过滤，厚样品的计算像会比实验像亮。

## 内衬度与外衬度 { #inside-and-outside-contrast }

$s$ 不为零时，位错环的亮线略微偏到真实边缘的内侧或外侧。$\mathbf g$ 或 $s$ 变号时，亮线会换到另一侧，由此可以判断环是间隙型还是空位型。对间隙型位错环，让 $\mathbf b$ 沿环的法线指向电子源一侧。$(\mathbf g\cdot\mathbf b)\,s > 0$ 时，像在环的外侧；小于零时，像在环的内侧。对空位型位错环则相反。要比较这两幅像，请用相同的 `excitation_error` 计算 (1 1 0) 和 (-1 -1 0)。

## 参数 { #parameters }

`DiffractionContrast(crystal, reflection, *, orientation=None, excitation_error=0.0, roll=None, beams=None, voltage=200.0, zone_axis=(0, 0, 1), k_max=None, slice_thickness=2.5, depths=None, vibrations=None, thermal=False, device="cpu", precision="mixed")`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | System | | | 完美晶体的单胞，要有 `element` 列 |
| `reflection` | tuple of int32 | | | 反射在 `crystal` 盒子中的指数 |
| `orientation` | 三个方向 | None | | 沿样品 x、y 和 z 的晶向，与 `build_crystal` 相同。None 表示单胞的取向 |
| `excitation_error` | float64 | 0.0 | 1/Å | 反射沿晶带轴到 Ewald 球的距离，绝对值不超过 0.2 |
| `roll` | float64 | None | mrad | 电子束绕反射方向偏离晶带轴的角度。None 表示在 60 到 170 之间选取，使其他反射较弱 |
| `beams` | 序列 | None | | 反射的倍数，如 (0, 1)，或 (B, 3) 的指数，最多 64 束。None 表示系统列：在 Ewald 球经过的那些倍数两侧各再取三个，共 8 到 10 束 |
| `voltage` | float64 | 200.0 | kV | 加速电压 |
| `zone_axis` | tuple of float64 | (0, 0, 1) | | 从样品指向电子源的笛卡尔方向，倾斜之前 |
| `k_max` | float64 | None | 1/Å | 一束的波在像平面内变化的最大波矢，以 1/d 表示。None 表示 0.15；如果各束之间的距离小于 0.3，则更小 |
| `slice_thickness` | float64 | 2.5 | Å | 样品薄片的最大厚度 |
| `depths` | array_like of float64 | None | Å | 要保存的厚度，各取到最近的薄片。None 表示整个样品 |
| `vibrations` | float64 或 dict | None | Å² | 原子的均方位移 ⟨u²⟩，三个方向之和；也可以每种元素一个值。None 表示原子静止，没有吸收 |
| `thermal` | bool | False | | 位置是否已经包含振动 |
| `device`、`precision` | str | "cpu"、"mixed" | | 与[透射电子显微术](electron-microscopy.md#parameters)相同 |

`compute(system, *, progress=None, cancel=None)` 接受一个体系或多帧，体系要有 `element` 列。`progress` 被调用时，参数是已完成的薄片数和薄片总数。

**精度。** `k_max` 把分辨率限制在约 1/`k_max`，默认约 7 Å。这比衍射衬度所用的光阑精细得多：200 kV 时，半角为 3 mrad 的光阑能通过的波矢最大为 0.12 1/Å。对 143 Å 厚、含两个位错环的铁，2.5 Å 的薄片与 0.25 Å 的薄片相比，弱束像的变化小于 0.4 %。更重要的是选取哪些束。对 81 Å 厚的弯曲铁晶体，暗场的振幅与包含所有束的 `TransmissionMicroscopy` 相比，用两束时相差 11 %，用系统列时相差 4 %，用 19 束时相差 3.5 %。

**计算量。** 时间与原子数成正比，另有一部分与像的面积乘以薄片数成正比。在 Apple M5 的十个核上，计算一千万个铁原子（373 × 373 × 860 Å），用两束需要 0.7 s，用系统列需要 2.1 s，占用 0.7 GB 内存。用系统列时，16 GB 的 V100 计算同一样品需要 0.9 s，计算一亿个原子（802 × 802 × 1834 Å）需要 10 s。`vibrations` 使时间增加约 10 % 到 20 %。

## 结果 { #results }

`compute` 返回 `ContrastWave`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `amplitudes` | (F, D, B, Y, X) complex64，双精度时为 complex128 | 每帧、每个厚度上各束的波 |
| `beams` | (B, 3) int32 | 各束的指数：先是透射束，再是所选的反射，然后是其他束 |
| `reflection` | (3,) int32 | 反射的指数 |
| `kx`、`ky` | (X,) 和 (Y,) float64 | 相对于一束中心的波矢，以 1/d 表示，单位 1/Å |
| `thickness` | (D,) float64 | 各个厚度，单位 Å |
| `size` | (2,) float64 | 盒子的宽和高，单位 Å |
| `axes` | (2, 3) float64 | x 和 y 在体系中的方向 |
| `voltage`、`wavelength` | float64 | 单位分别是 kV 和 Å |

`intensity()` 返回每束电子的份额，类型是 (D, B) float64。两种像是

- `bright_field(lens=None, *, depth=-1, pixel=None, blur=0.0, dose=None, seed=0)`
- `dark_field(lens=None, *, beam=None, depth=-1, pixel=None, blur=0.0, dose=None, seed=0)`

两者都返回 [`Micrograph`](electron-microscopy.md#results)，其中的强度以入射束的强度为单位。`lens` 是一个[透镜](electron-microscopy.md#the-lens)（`Lens`），它的轴沿着用来成像的那一束。在显微镜中，正是它的 `aperture` 限制了分辨率。不给透镜时，`k_max` 以内的所有波都参与成像。`beam` 用来选取 `beams` 中的另一束，其他参数与 [`ExitWave.image`](electron-microscopy.md#parameters) 的相同。

如果要对电子束的多个角度取平均，例如会聚束或进动束，请用几个 `excitation_error` 分别计算像，再取平均。

`DiffractionContrast` 本身有属性 `beams`、`roll`、`g`（样品中的反射矢量，单位 1/Å）、`direction`（电子传播方向的单位矢量），以及单位为 Å 的 `extinction_distance` 和 `absorption_distance`。`reflections()` 返回一个表，列为 `h`、`k`、`l`、单位为 1/Å 的 `length` 和 `excitation_error`、单位为 Å 的 `extinction_distance`，以及 `share`。

## 错误 { #errors }

遇到下面几种情况，会报 `InvalidParameter`：

- 晶体没有这个反射，例如铁的 (1 0 0)，或者反射不与电子束垂直；
- 电子束的倾角会超过 200 mrad；
- `beams` 没有同时包含透射束和所选的反射；
- `k_max` 不小于最近两束之间距离的一半；
- 给出了 `thermal` 却没有给 `vibrations`，或者某种元素在 `vibrations` 中没有值；
- 给出的厚度大于样品的厚度；
- [透射电子显微术](electron-microscopy.md#errors)中列出的情况。

晶体或体系没有 `element` 列时，报 `MissingProperty`。

## 定义 { #definition }

电子的波是各束 $\mathbf g$ 之和，

$$
\psi(\mathbf r, z) = \sum_{\mathbf g}\psi_{\mathbf g}(\mathbf r, z)\,
e^{2\pi i(\mathbf k_0+\mathbf g)\cdot\mathbf r},
$$

其中每个 $\psi_{\mathbf g}$ 只包含 $|\mathbf q| <$ `k_max` 的波。样品切成薄片。在一个薄片内，各束交换电子，$\psi \rightarrow e^{iM}\psi$，其中

$$
M_{\mathbf g\mathbf h}(\mathbf r) = \frac{\gamma\lambda}{A\sqrt{\cos\theta_{\mathbf g}\cos\theta_{\mathbf h}}}
\sum_{\mathbf q}\sum_j \left[f_j(k)\,e^{-Bk^2/4} + i f'_j(k)\right]
e^{2\pi i\mathbf q\cdot(\mathbf r-\mathbf r_j)}\,
e^{-2\pi i(\mathbf g-\mathbf h)\cdot\mathbf r_j},\qquad k = |\mathbf g-\mathbf h+\mathbf q| .
$$

求和遍及薄片中的原子 $j$，$f$ 是 [Lobato 等 (2026)](../reference/references.md#lobato2026) 的电子散射因子，$B = 8\pi^2\langle u^2\rangle/3$，$\theta_{\mathbf g}$ 是一束与晶带轴的夹角。原子的位移只通过最后一个相位因子起作用。每次乘以 $M$ 之后，各束重新限制在 `k_max` 以下的波，所以没有振动时不损失电子。在薄片之间，各束自由传播，每个波都有准确的相位，因此没有采用*柱体近似*（column approximation）。[Mason 等 (2024)](../reference/references.md#mason2024) 也只用原子位置，以两束计算了辐照钨的像。对完美晶体，这就是 [Howie 和 Whelan (1961)](../reference/references.md#howie1961) 的动力学理论，其中偏离参量为

$$
s_{\mathbf g} = \sqrt{\lambda^{-2}-|\mathbf k_0+\mathbf g_\perp|^2} - \sqrt{\lambda^{-2}-k_0^2}
+ \mathbf g\cdot\mathbf n
$$

$\mathbf n$ 是晶带轴，消光距离为 $\xi_{\mathbf g} = \pi\sqrt{\cos\theta_0\cos\theta_{\mathbf g}}\,\Omega/\gamma\lambda|F_{\mathbf g}|$，其中 $\Omega$ 是单胞的体积，$F_{\mathbf g}$ 是单胞的结构因子。吸收按各原子独立振动计算（[Hall 和 Hirsch (1965)](../reference/references.md#hall1965)，[Bird 和 King (1990)](../reference/references.md#bird1990)）：

$$
f'(k) = \frac{\gamma\lambda}{2}\int f\!\left(\left|\tfrac{\mathbf k}{2}+\mathbf q\right|\right)
f\!\left(\left|\tfrac{\mathbf k}{2}-\mathbf q\right|\right)
\left[e^{-Bk^2/4}-e^{-B(k^2/8+q^2/2)}\right]d^2q .
$$

$f$ 和 $f'$ 合起来就是通常所用的到势的二阶为止的近似。对 200 kV 下 360 Å 厚的铜，透射束的强度与多片层法对运动原子的平均值相差不超过 0.006。

结果还与另一个独立的实现、完美晶体和层错的双束公式，以及位错环像的运动学理论比较过。[Cockayne、Ray 和 Whelan (1969)](../reference/references.md#cockayne1969) 的弱束法中的亮线，出现在理论给出的那一侧。

!!! quote "请引用"
    散射因子引用 [Lobato 等 (2026)](../reference/references.md#lobato2026)，理论引用 [Howie 和 Whelan (1961)](../reference/references.md#howie1961)；用了 `vibrations` 的像还要引用 [Bird 和 King (1990)](../reference/references.md#bird1990)。

## 另见 { #see-also }

- [透射电子显微术](electron-microscopy.md)用所有的束计算能看到原子柱的像。
- [位错分析](dislocations.md)直接找出位错线和 Burgers 矢量。
- [位错](../structures/build/dislocations.md)介绍如何构建样品。

<!-- translated from cbaf80883e3c -->
