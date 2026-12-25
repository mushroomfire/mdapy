# 粉末衍射 { #powder-diffraction }

`mdapy.analysis.PowderDiffraction(wavelength=1.5406, two_theta=(10, 90),
bins=1600, *, radiation="xray", debye_waller=None, broadening=None,
weights=None, anomalous=None, lorentz=True, polarization="unpolarized",
method="auto", tolerance=1e-6)` 给出周期体系的 X 射线或中子粉末衍射图：盒子中每个波矢的散射，每个原子按其形状因子或散射长度加权，落在粉末将它送往的角度 2θ 处，λ = 2d sin θ。晶体给出其反射；运动的原子（如分子动力学中）使反射减弱并在它们之间弥散强度；缺陷、应变和非晶区域在衍射图中的表现与实验中一样。

300 K 的铜与完美晶体比较：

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

![完美铜和 300 K 铜的粉末衍射图](images/powder-diffraction.png)

*Cu Kα1 X 射线下的铜，完美晶体和 300 K 的十帧，每个分箱展宽 0.2°。热运动使反射减弱，角度越高减弱越多：(111) 处 7 %，(331) 处 36 %。它们的高度按 B = 0.64 Å²（由同一批原子的均方位移得到）的 Debye–Waller 因子下降，误差在 1 % 以内；失去的强度以热漫散射的形式弥散在它们周围。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `wavelength` | float64 | 1.5406 | Å | 辐射波长，默认为 Cu Kα1 |
| `two_theta` | float64 元组 | (10, 90) | degrees | 2θ 范围，在 0 到 180 之内 |
| `bins` | int32 | 1600 | | 2θ 的分箱数 |
| `radiation` | str | `"xray"` | | `"xray"`，中性原子的形状因子；或 `"neutron"`，相干散射长度 |
| `debye_waller` | float64 | `None` | Å² | 乘以 $e^{-2B (\sin\theta / \lambda)^2}$，用于没有热运动的晶体；分子动力学的原子自带热运动 |
| `broadening` | float64 | `None` | degrees | 展宽每个分箱所用高斯的半高全宽，强度守恒 |
| `weights` | dict of str to float64 | `None` | electrons or fm | 替换某些元素由辐射给出的权重 |
| `anomalous` | str 到 float64 元组的 dict | `None` | electrons | 某些元素的反常散射项 f′ 和 f″，其形状因子取为 f(q) + f′ + i f″；仅用于 X 射线，且用于没有给定权重的元素 |
| `lorentz` | bool | True | | 乘以粉末的 Lorentz 因子 $1 / (\sin^2\theta \cos\theta)$ |
| `polarization` | str | `"unpolarized"` | | `"unpolarized"`，X 射线乘以非偏振光束的偏振因子 $1 + \cos^2 2\theta$；`None`，不乘，如偏振垂直于散射面的同步辐射 X 射线；中子不乘 |
| `method` | str | `"auto"` | | `"direct"`，在每个波矢处对原子求和；`"nufft"`，容差为 `tolerance` 的非均匀快速傅里叶变换；`"auto"`，原子位于盒子网格上时用快速傅里叶变换，否则用 `"nufft"`。[见下文](#computation) |
| `tolerance` | float64 | 1e-6 | | 非均匀变换相对于随机原子散射的容差，从 1e-14 到 0.1，[见下文](#computation) |
| `lorentz_polarization` | bool | | | 自 2.4 起弃用，请用 `lorentz` 和 `polarization`：`True` 同时设置两者，`False` 两者都不设，并给出 `DeprecationWarning`，且不接受与默认值不同的 `lorentz` 或 `polarization`；它在 3.0 中移除 |

`compute(system, *, progress=None, cancel=None)` 需要 `element` 列和各方向周期的任意形状的盒子。

## 结果 { #results }

返回 `PowderDiffractionResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `two_theta` | (bins,) float64 | 分箱中心（度） |
| `intensity` | (bins,) float64 | 每个分箱的每原子强度（electrons² 或 fm²），带所要求的因子 |
| `wavelength` | float64 | 波长（Å） |
| `radiation` | str | `"xray"` 或 `"neutron"` |
| `diffuse`, `bragg` | (bins,) float64 or None | `intensity` 中 Bragg 峰之间和 Bragg 峰的部分，由 [`PowderProfile.pattern`](diffuse-scattering.md#powder-patterns) 给出；这里为 `None` |

## 错误 { #errors }

波长、分箱数或展宽不为正，2θ 范围超出 0 到 180 或不递增，辐射、偏振或方法未知，`debye_waller` 为负，`tolerance` 超出 1e-14 到 0.1，反常散射项不是两个有限数、属于中子或属于给定了权重的元素，`lorentz_polarization` 与默认值不同的 `lorentz` 或 `polarization` 同用，以及 X 射线范围超出形状因子的适用范围（$\sin\theta / \lambda > 6$ 1/Å）时，`PowderDiffraction` 抛出 `InvalidParameter`；没有 `element` 列时 `compute` 抛出 `MissingProperty`，盒子非周期或某元素没有权重时抛出 `InvalidParameter`。

## 定义 { #definition }

盒子的每个波矢 $\mathbf q = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$（$h$、$k$、$l$ 为整数，$\mathbf b$ 为其倒易矢量，$0 < |\mathbf q| \le q_\text{max}$）的散射为

$$
I(\mathbf q) = \frac{1}{N} \Big| \sum_j w_j(|\mathbf q|)\, e^{i\mathbf q \cdot
\mathbf r_j} \Big|^2 L(\theta) P(\theta)\, e^{-2B s^2},
\qquad \sin\theta = \frac{|\mathbf q| \lambda}{4\pi}, \quad s = \frac{\sin\theta}{\lambda},
$$

其中 $w_j$ 是原子 $j$ 在 $|\mathbf q|$ 处的形状因子（[Waasmaier and Kirfel 1995](../reference/references.md#waasmaier1995)）或其散射长度（[Rauch and Waschkowski 2003](../reference/references.md#rauch2003)），带反常散射项时为 $f(q) + f' + i f''$；开启 `lorentz` 时 $L = 1/(\sin^2\theta\cos\theta)$，设 `polarization` 时对 X 射线 $P = 1 + \cos^2 2\theta$。一个分箱的强度是 2θ 落在其中的矢量之和，每个矢量与其反矢量合起来的散射为

$$
I(\mathbf q) + I(-\mathbf q) = \frac{2}{N} \sum_{s,t} \mathrm{Re}(w_s w_t^*)\,
\mathrm{Re}(\rho_s \rho_t^*)\, L P\, e^{-2Bs^2}, \qquad
\rho_s = \sum_{j \in s} e^{i\mathbf q\cdot\mathbf r_j},
$$

对元素对求和：复权重的虚部在它们之间抵消。因此晶体的一个反射 $(hkl)$ 按其多重度计数。[`DiffuseScattering`](diffuse-scattering.md#powder-patterns) 在原点周围计算的倒易空间立方体，由其球壳平均给出同样的衍射图，并把漫散射部分与 Bragg 峰分开。LAMMPS 的 `compute xrd` 用 International Tables 的形状因子对同样的矢量求和，两者相差在 0.3 % 以内。

## 计算方法 { #computation }

任意周期盒子的波矢为 $\mathbf q = 2\pi\, \mathbf m B$，$\mathbf m$ 为三个整数，$B$ 为盒子矩阵的逆，因此 $\mathbf q \cdot \mathbf r_j = 2\pi\, \mathbf m \cdot \mathbf s_j$，$\mathbf s_j$ 为原子 $j$ 的分数坐标。`method="direct"` 在 $q_\text{max} = 4\pi \sin(\theta_\text{max}) / \lambda$ 以内的半空间中每个矢量处对原子求和，体积 $V$ 的盒子约有 $q_\text{max}^3 V / (12\pi^2)$ 个矢量，每个的代价为原子数；这与 MDAPY 2.3 的做法相同，结果逐位一致。变换方法则取盒子的模式 $\mathbf m$，按沿每个轴至多 191 个的分块覆盖这些矢量所在的半空间，超出 $q_\text{max}$ 的舍去：

- 原子位于以第一个原子为起点的盒子网格的 $10^{-9}$ 个步长以内时（如无位移晶体的格点），由 `numpy.fft` 给出该网格的离散傅里叶变换，在舍入误差内精确；
- 否则用第一类非均匀快速傅里叶变换（与[漫散射](diffuse-scattering.md#computation)相同，[Barnett, Magland and af Klinteberg 2019](../reference/references.md#barnett2019)）求每块的和，其核函数按 `tolerance` 除以 $\sqrt N$ 设置：这样振幅与精确和相差约在 `tolerance` $\sqrt N$ 以内，因此在 Bragg 峰之间（原子的散射与随机时相近）每个分箱与直接求和相差不超过 `tolerance` 的两倍，峰的分箱则不超过 `tolerance` 除以 $\sqrt N$ 的两倍。

X 射线每种元素做一次变换，不依赖于 q 的权重对整个体系只做一次。对四种元素、位置偏移的 65,536 个原子，0.413 Å 的 X 射线从 5 到 40.2°（a = 3.24 Å 时 |h| 至 5.4 r.l.u.），8 个线程上 `"direct"` 需 242 s、2.0 GB，`"auto"`（此处为非均匀变换）需 14 s、1.4 GB，Bragg 峰之间的分箱与直接求和之差在其水平的 3e-9 以内。

!!! quote "请引用"
    X 射线引 [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995)，中子引 [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003)，并引所用的反常散射项表格（如 [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993)），非均匀变换引 [Barnett, Magland and af Klinteberg (2019)](../reference/references.md#barnett2019)。

<!-- translated from 5c10cbbbea6f -->
