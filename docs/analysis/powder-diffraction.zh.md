# 粉末衍射 { #powder-diffraction }

粉末衍射实验测量由许多小晶体组成的样品在每个角度 2θ 处的散射强度。这个分析计算周期性体系的 X 射线或中子衍射图，这样就可以把模拟与实验比较。完美晶体有尖锐的反射。原子的运动使反射减弱，并使强度分散到反射之间；缺陷、应变和非晶区域也会像在实验中那样改变衍射图。

在 MDAPY 中它是 `PowderDiffraction` 类。它对盒子的每个波矢的散射求和。每个原子以它的形状因子或散射长度作为权重，每个波矢计入粉末对它散射的角度，λ = 2d sin θ。

下面的例子把 300 K 的铜与完美晶体比较：

```python
import numpy as np
from mdapy.analysis import PowderDiffraction
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.visualization import plot

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
with MolecularDynamics(crystal, EAM.zhou(["Cu"]), timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2000, ensemble="npt", temperature=300, pressure=0.0)
    md.run(1000, ensemble="nvt", temperature=300, save_every=100)
    frames = md.frames[1:]

a = frames[-1].box.matrix[0, 0] / 6  # 300 K 时的晶格常数
perfect = build_crystal("fcc", a, elements="Cu", repeat=(6, 6, 6))
# 相对格点位移的 B = 8π²<u²>/3，去掉漂移
u = []
for frame in frames:
    d = frame["positions"] - perfect["positions"]
    d -= np.round(d / (6 * a)) * 6 * a
    u.append(d - d.mean(axis=0))
b = 8 * np.pi**2 * np.mean(np.sum(np.concatenate(u) ** 2, axis=1)) / 3

pattern = PowderDiffraction(two_theta=(30, 140), bins=2200, broadening=0.2)
hot = np.mean([pattern.compute(frame).intensity for frame in frames], axis=0)
still = pattern.compute(perfect)
damped = PowderDiffraction(two_theta=(30, 140), bins=2200, broadening=0.2,
                           debye_waller=b).compute(perfect)  # fmt: skip
print(f"B = {b:.2f} Å²")  # B = 0.64 Å²

with plot.style():
    fig, ax = plot.figure("double", 60)
    ax.plot(still.two_theta, still.intensity / still.intensity.max(),
            color="0.7", label="perfect crystal")  # fmt: skip
    ax.plot(still.two_theta, hot / still.intensity.max(), label="300 K")
    for hkl in (
        (1, 1, 1),
        (2, 0, 0),
        (2, 2, 0),
        (3, 1, 1),
        (2, 2, 2),
        (4, 0, 0),
        (3, 3, 1),
    ):
        angle = 2 * np.degrees(np.arcsin(1.5406 * np.linalg.norm(hkl) / (2 * a)))
        ax.annotate("".join(map(str, hkl)), (angle, 1.03), ha="center")
    ax.set_xlabel("2θ (degrees)")
    ax.set_ylabel("Intensity")
    ax.legend(loc="center right")
    plot.save(fig, "images/powder-diffraction", formats=("png",))
```

![铜的粉末衍射图，完美晶体和 300 K](images/powder-diffraction.png)

*铜对 Cu Kα1 X 射线的衍射图，分别是完美晶体和 300 K 下十帧的平均。每个区间展宽 0.2°。热运动使反射减弱，角度越高减弱越多：(111) 处减弱 7 %，(331) 处减弱 36 %。反射的高度与 Debye–Waller 因子的偏差在 1 % 以内，其中 B = 0.64 Å²，由同一批原子的均方位移得到。反射失去的强度分散在它们周围，成为热漫散射。*

## 参数 { #parameters }

`PowderDiffraction(wavelength=1.5406, two_theta=(10, 90), bins=1600, *, radiation="xray", debye_waller=None, broadening=None, weights=None, anomalous=None, lorentz=True, polarization="unpolarized", method="auto", tolerance=1e-6)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `wavelength` | float64 | 1.5406 | Å | 辐射的波长，默认是 Cu Kα1 的波长 |
| `two_theta` | float64 的元组 | (10, 90) | 度 | 2θ 的范围，在 0 到 180 以内 |
| `bins` | int32 | 1600 | | 2θ 的区间数 |
| `radiation` | str | `"xray"` | | `"xray"` 使用中性原子的形状因子，`"neutron"` 使用相干散射长度 |
| `debye_waller` | float64 | `None` | Å² | 因子 $e^{-2B (\sin\theta / \lambda)^2}$ 中的 B，这个因子乘在强度上；用于没有热运动的晶体。分子动力学中的原子本来就在运动，不要对它们使用 |
| `broadening` | float64 | `None` | 度 | 把每个区间按高斯分布展宽，这是高斯分布的半高全宽；区间的强度保持不变 |
| `weights` | 由 str 到 float64 的字典 | `None` | 电子数或 fm | 某些元素的权重，用来代替辐射本身的权重 |
| `anomalous` | 由 str 到 float64 元组的字典 | `None` | 电子数 | 某些元素的反常散射项 f′ 和 f″，它们的形状因子变为 f(q) + f′ + i f″；只用于 X 射线，并且只用于没有给出权重的元素 |
| `lorentz` | bool | True | | 乘以粉末的 Lorentz 因子 $1 / (\sin^2\theta \cos\theta)$ |
| `polarization` | str | `"unpolarized"` | | `"unpolarized"` 对 X 射线乘以非偏振光束的偏振因子 $1 + \cos^2 2\theta$；`None` 不乘这个因子，适用于偏振方向垂直于散射面的同步辐射 X 射线。中子没有这个因子 |
| `method` | str | `"auto"` | | `"direct"` 在每个波矢处对原子求和；`"nufft"` 使用误差在 `tolerance` 以内的非均匀快速傅里叶变换；`"auto"` 对位于盒子网格上的原子使用快速傅里叶变换，否则使用 `"nufft"`，见[下文](#computation) |
| `tolerance` | float64 | 1e-6 | | 非均匀变换的容差，从 1e-14 到 0.1，相对于位置随机的原子的散射，见[下文](#computation) |
| `lorentz_polarization` | bool | | | 从 2.4 起弃用，改用 `lorentz` 和 `polarization`，并将在 3.0 中移除：`True` 把两者都打开，`False` 把两者都关闭，同时给出 `DeprecationWarning`；使用它时，`lorentz` 和 `polarization` 必须保持默认值 |

`compute(system, *, progress=None, cancel=None)` 的 `progress` 和 `cancel` 与[其他分析](index.md#parameters)相同。体系需要有 `element` 列。盒子可以是任何形状，但在每个方向上都必须是周期性的。

## 结果 { #results }

`compute` 返回 `PowderDiffractionResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `two_theta` | (bins,) float64 | 各区间的中心（度） |
| `intensity` | (bins,) float64 | 每个区间的强度，按每个原子计，单位为电子数² 或 fm²，已乘以所选的因子 |
| `wavelength` | float64 | 波长（Å） |
| `radiation` | str | `"xray"` 或 `"neutron"` |
| `diffuse`、`bragg` | (bins,) float64 或 None | `intensity` 中 Bragg 峰之间的部分和 Bragg 峰内的部分；只有 [`PowderProfile.pattern`](diffuse-scattering.md#powder-patterns) 计算它们，所以在这里为 `None` |

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- 波长、区间数或展宽不是正数；
- 2θ 的范围不是递增的，或者不在 0 到 180 度以内；
- `radiation`、`polarization` 或 `method` 未知；
- `debye_waller` 是负数，或者 `tolerance` 不在 1e-14 到 0.1 之间；
- 反常散射项不是两个有限的数，或者用于中子，或者用于已经给出权重的元素；
- 使用 `lorentz_polarization` 时，`lorentz` 或 `polarization` 不是默认值；
- 对于 X 射线，范围超出了形状因子的数据，即 $\sin\theta / \lambda > 6$ 1/Å。

如果体系没有 `element` 列，`compute` 会抛出 `MissingProperty`。如果盒子不是在每个方向上都有周期性，或者某种元素没有权重，它会抛出 `InvalidParameter`。

## 定义 { #definition }

盒子的波矢是 $\mathbf q = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$，其中 $\mathbf b$ 是盒子的倒易矢量，$h$、$k$ 和 $l$ 是整数。每个满足 $0 < |\mathbf q| \le q_\text{max}$ 的波矢的散射强度为

$$
I(\mathbf q) = \frac{1}{N} \Big| \sum_j w_j(|\mathbf q|)\, e^{i\mathbf q \cdot
\mathbf r_j} \Big|^2 L(\theta) P(\theta)\, e^{-2B s^2},
\qquad \sin\theta = \frac{|\mathbf q| \lambda}{4\pi}, \quad s = \frac{\sin\theta}{\lambda}.
$$

这里 $w_j$ 是原子 $j$ 在 $|\mathbf q|$ 处的权重，即它的形状因子（[Waasmaier and Kirfel 1995](../reference/references.md#waasmaier1995)）或散射长度（[Rauch and Waschkowski 2003](../reference/references.md#rauch2003)）。有反常散射项时，它是 $f(q) + f' + i f''$。$B$ 是 `debye_waller`。使用 `lorentz` 时有因子 $L = 1/(\sin^2\theta\cos\theta)$；对于 X 射线，使用 `polarization` 时有因子 $P = 1 + \cos^2 2\theta$。否则它们为 1。

一个区间的强度是 2θ 落在其中的所有波矢的强度之和。因此，晶体的反射 $(hkl)$ 按它的多重性计入。每个波矢与它的反向波矢合起来的散射强度为

$$
I(\mathbf q) + I(-\mathbf q) = \frac{2}{N} \sum_{s,t} \mathrm{Re}(w_s w_t^*)\,
\mathrm{Re}(\rho_s \rho_t^*)\, L P\, e^{-2Bs^2}, \qquad
\rho_s = \sum_{j \in s} e^{i\mathbf q\cdot\mathbf r_j},
$$

其中求和遍及各对元素。复数权重的虚部在这两个波矢之间互相抵消。

**得到同一衍射图的其他方法。** 也可以用 [`DiffuseScattering`](diffuse-scattering.md#powder-patterns)，由倒易空间中以原点为中心的立方体计算衍射图。它使用各球壳上的平均强度，并把漫散射部分与 Bragg 峰分开。LAMMPS 的 `compute xrd` 对与 MDAPY 相同的波矢求和，但使用国际表（International Tables）的形状因子。两者相差不超过 0.3 %。

## 计算方法 { #computation }

对于任何形状的周期性盒子，波矢是 $\mathbf q = 2\pi\, \mathbf m B$，其中 $\mathbf m$ 是三个整数，$B$ 是盒子矩阵的逆。设原子 $j$ 的分数坐标为 $\mathbf s_j$，则 $\mathbf q \cdot \mathbf r_j = 2\pi\, \mathbf m \cdot \mathbf s_j$。

**直接求和。** `method="direct"` 对 $q_\text{max} = 4\pi \sin(\theta_\text{max}) / \lambda$ 以内半个空间中的每个波矢，对原子求和。体积为 $V$ 的盒子约有 $q_\text{max}^3 V / (12\pi^2)$ 个这样的波矢，每个波矢的用时与原子数成正比。MDAPY 2.3 使用这种方法，结果每一位都相同。

**变换。** 其他方法一次计算许多整数 $\mathbf m$ 处的和。它们把半个空间分成小块，每块沿每个轴最多 191 个整数。超出 $q_\text{max}$ 的波矢不计入。变换有两种：

- **原子位于网格上。** 原子与通过第一个原子的盒子网格的偏差在 $10^{-9}$ 格以内，例如没有位移的晶体的格点。这时，和就是这个网格的离散傅里叶变换。`numpy.fft` 计算它，除舍入误差外是精确的。
- **其他任何位置。** MDAPY 使用第一类非均匀快速傅里叶变换，与[漫散射](diffuse-scattering.md#computation)相同（[Barnett, Magland and af Klinteberg 2019](../reference/references.md#barnett2019)），它的核按 `tolerance` 除以 $\sqrt N$ 设定。

**精度。** 非均匀变换得到的振幅与直接求和相差约在 `tolerance` $\sqrt N$ 以内。在 Bragg 峰之间，原子的散射强度与位置随机的原子大致相同，所以那里每个区间与直接求和的相对偏差在 `tolerance` 的两倍以内。含有峰的区间，偏差在 `tolerance` 的两倍除以 $\sqrt N$ 以内。

**用时和内存。** X 射线的每种元素需要一次变换。如果权重不依赖于 q，整个体系只需要一次。下面的时间对应 65,536 个原子、四种元素，原子偏离格点，使用 8 个线程；X 射线的波长为 0.413 Å，角度从 5 到 40.2°，即 |h| 最大为 5.4 r.l.u.，a = 3.24 Å：

| `method` | 用时 | 内存 |
|---|---|---|
| `"direct"` | 242 s | 2.0 GB |
| `"auto"`，这里是非均匀变换 | 14 s | 1.4 GB |

Bragg 峰之间的区间与直接求和的偏差最多为其强度的 3e-9。

!!! quote "请引用"
    X 射线引用 [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995)，中子引用 [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003)，非均匀变换引用 [Barnett, Magland and af Klinteberg (2019)](../reference/references.md#barnett2019)。使用反常散射项时，还要引用它们所取自的数据表，例如 [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993)。

## 另见 { #see-also }

- [漫散射](diffuse-scattering.md)在倒易空间中显示 Bragg 峰之间的强度。
- [全散射](total-scattering.md)计算玻璃、液体或无序晶体的 S(q) 和对分布函数。
- [电子衍射](electron-diffraction.md)计算电子显微镜的衍射花样。

<!-- translated from 5e740350af51 -->
