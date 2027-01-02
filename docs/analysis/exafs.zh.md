# EXAFS

X 射线光子把原子内壳层的一个电子打出来以后，电子以波的形式向外传播，周围的近邻又把这个波散射回来一部分。所以吸收边以上的吸收系数会随能量振荡，这就是扩展 X 射线吸收精细结构（EXAFS）。它包含近邻的距离、数目和元素种类，每次针对一种元素测量，晶体、玻璃、液体和纳米颗粒都可以测。

`EXAFS` 从原子坐标出发计算精细结构 χ(k)，这样就能把一个结构或一次模拟直接和实测谱对比。计算包括电子经一个、两个和三个原子散射的贡献。热运动来自你传入的各帧，不需要 Debye-Waller 因子，也不需要拟合距离。如果只想看原子之间的距离，用[径向分布函数](rdf.md)。如果想知道 X 射线或中子衍射测到的玻璃平均结构，用[全散射](total-scattering.md)。

下面的例子用十帧分子动力学构型，计算 300 K 下铜的 K 边：

```python
from mdapy.analysis.xray import EXAFS
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.visualization import plot

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))
frames = []
with MolecularDynamics(crystal, EAM.zhou(["Cu"]), timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, ensemble="nvt", temperature=300)
    for _ in range(10):
        md.run(100, ensemble="nvt", temperature=300)
        frames.append(md.system)

result = EXAFS("Cu", absorbers=100).compute(frames)
spectrum = result.transform(weight=2, window=(3, 14))

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    plot.fine_structure(result, ax=left)
    plot.fine_structure(spectrum, ax=right)
    plot.save(fig, "images/exafs", formats=("png",))
```

![300 K 下铜的精细结构随波数的变化，以及它的 Fourier 变换](images/exafs.png)

*左：300 K 下铜的精细结构乘以 k²。右：它的 Fourier 变换的模。最高的峰来自十二个最近邻。它们的距离是 2.56 Å，峰却在 2.2 Å，因为散射会改变电子波的相位。更远的近邻壳层依次排在后面，直到 6 Å 附近的截断半径。*

由于有这个偏移，应当把计算的变换和实测的变换相比，两者用相同的 `weight` 和 `window`，不要从峰位直接读距离。

## 是哪种元素在散射 { #which-element-scatters }

结果的 `partial` 按元素分开，保存只经一个原子散射就返回的波。在氧化镍中，每个镍原子有六个距离 2.1 Å 的氧近邻和十二个距离 3.0 Å 的镍近邻：

```python
import numpy as np

oxide = build_crystal("rocksalt", 4.177, elements=["Ni", "O"], repeat=(4, 4, 4))
noise = np.random.default_rng(1).normal(0, 0.06, (len(oxide), 3))  # Å
oxide = oxide.with_columns(positions=oxide["positions"] + noise)
nickel = EXAFS("Ni", absorbers=50).compute(oxide)

with plot.style():
    fig, ax = plot.figure("single", 60)
    for name, chi in nickel.partial.items():
        ax.plot(nickel.k, nickel.k**2 * chi, label=f"scattered by {name}")
    ax.set(xlabel="k (1/Å)", ylabel="k$^2$ χ(k) (Å$^{-2}$)", xlim=(3, 16))
    ax.legend()
    plot.save(fig, "images/exafs-elements", formats=("png",))
```

![氧化镍的精细结构中镍的部分和氧的部分](images/exafs-elements.png)

*NiO 中镍 K 边的单次散射，分为氧的部分和镍的部分。原子沿每个轴随机偏移 0.06 Å。氧是轻元素，主要在 8 1/Å 以下散射，再往上以镍为主。镍近邻更远，所以它的振荡更快。*

## 和实验对比 { #comparison-with-a-measurement }

计算和实验之间有两个数对不上，而且计算本身预测不准。先测一个结构已知、测量条件相同的标准样品，用它定出这两个数，研究自己的样品时保持不变：

- **振幅因子 S0²。** 原子的其他电子会对空穴作出响应，使整个精细结构减弱，减弱的倍数是常数，通常为 0.7 到 1。`amplitude` 默认为 1，所以算出的 χ 是上限。
- **k = 0 对应的能量。** 数据处理程序把它取在实测吸收边的某一点，取在哪里是人为约定，而计算的 Fermi 能级也有几个 eV 的不确定度。`energy_shift` 移动计算的零点，主要影响小 k 的部分。

下图把两个铜箔的实测谱和计算结果放在一起。实测谱来自 [X-ray Absorption Data Library](https://github.com/XraySpectroscopy/XASDataLibrary)，其中的数据属于公有领域（CC0）：

![10 K 和室温下铜箔的实测与计算精细结构](images/exafs-foil.png)

*10 K 和室温下的铜箔，以及用第一个例子的 EAM 势函数得到的计算结果。左：精细结构乘以 k²。右：其变换的模。每个温度都拟合了 S0²（0.74 和 0.67）和 k = 0 的能量。虚线只包含经一个原子散射的波，4.7 Å 处的峰大部分都缺失了：在 fcc 晶体中，第四近邻正好在一个最近邻的背后，这个最近邻把波聚焦到它上面。*

10 K 的原子带有简谐晶体的零点运动，295 K 的原子来自分子动力学。脚本 [`copper_foil.py`](exafs/copper_foil.py) 从下载的两个文件出发完成全部计算，包括扣除实测谱的背景。

## 各帧构型 { #frames }

结果是对所有帧中该元素的所有原子取平均，无序程度就是这些帧的无序程度。如果用原子没有位移的完美晶体，大 k 处的振荡会强得多，与实际不符。

经典分子动力学没有零点运动，低温下原子动得太少。温度远低于 Debye 温度时，用 [`Phonons.thermal_supercells`](../properties/self-consistent-phonons.md#with-forces-from-another-program) 产生的位移超胞，它是量子的、简谐的，或者用[路径积分](../simulation/pimd.md)的构型。例如 100 K 下的简谐铜晶体，最近邻距离的方差在经典运动中是 0.0025 Å²，在量子运动中是 0.0036 Å²。到了室温，两者几乎相同。

`compute` 只把各帧依次读一遍，所以长轨迹可以用生成器传入。单次散射对该元素的每个原子都计算。多重散射更费时间，因此只从所有帧中随机选出 `absorbers` 个原子来计算，`chi_error` 就是这种抽样给 χ 带来的标准误差。它不包含别的误差：帧数够不够多、彼此是否独立，势函数是否正确，[没有考虑的因素](#what-is-left-out)影响多大，都要你自己判断。把轨迹分成两半，比较各自的结果，可以检验帧数是否足够。

## 截断半径 { #the-cutoff }

`cutoff` 是计入的最远近邻的距离，也是经过多个原子的最长路径的一半长度。在它之前的最后 1 Å 内，所有路径的权重逐渐降到零，那里的近邻壳层因此偏弱。距离超过 `cutoff - 1` 的变换不能和实验对比。

默认值是吸收原子到最近邻平均距离的 2.5 倍，在第一个例子中是 6.1 Å。在这个长度以内，任何路径最多由四段直线组成，MDAPY 全部计入。更长的路径可以经过四个或更多原子，这些没有计入。截断半径明显超过这个长度时，`compute` 会发出警告。

最近邻有时比你关心的近邻壳层近得多，例如金属配合物或氢氧化物中的氧。只要还有别的近邻，确定默认值时就不算氢。对这类材料，应当自己设置 `cutoff`，取你关心的最远壳层的距离再加 1 Å，即使有警告也这样做。实际使用的值保存在结果的 `cutoff` 中。

设 `multiple_scattering=False` 时，只剩下经一个原子散射的波，计算很快。只看第一近邻壳层时这就够了，因为经过两个原子的最短路径至少是最近邻距离的 1.5 倍。

## 没有考虑的因素 { #what-is-left-out }

- **小 k 区。** k 低于约 3 1/Å 时，电子会散射很多次，并受化学键的影响。这是 XANES 的范围，那里的 χ 不可靠。
- **短键。** 短于约 1.5 Å 的键只能定性，例如 N₂、水和碳氢键，因为球对称的势不能描述这些原子之间的电子。氢在金属中散射很弱，键也更长。
- **电荷转移。** 势由中性自由原子的势叠加而成，不计算吸收边的化学位移。
- **同一元素的不同位置。** 一种元素的所有原子用同一个势，它由平均的近邻环境决定。
- **单晶上的偏振光。** 结果对方向取了平均，适用于粉末、玻璃和液体。
- **实验条件。** 结果不包含自吸收、样品厚度、光束线的分辨率，也不包含下一个吸收边，例如 L3 谱到 L2 边就结束了。

## 参数 { #parameters }

`EXAFS(element, edge="K", *, k_max=16.0, cutoff=None, multiple_scattering=True, absorbers=1000, amplitude=1.0, energy_shift=0.0, core_hole_width=None, tolerance=0.01, seed=0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `element` | str | | | 吸收元素，从 Li 到 Lr |
| `edge` | str | "K" | | 光子打空的壳层：`"K"`、`"L1"`、`"L2"` 或 `"L3"`。L 边要求 Na 或更重的元素 |
| `k_max` | float64 | 16.0 | 1/Å | 电子的最大波数，4 到 20 |
| `cutoff` | float64 | None | Å | 最远近邻的距离，也是最长路径的一半长度，1 到 20，见[上文](#the-cutoff)。None 表示取 2.5 倍的平均距离，即第一个含吸收原子的帧中，吸收原子到最近的非氢近邻的平均距离 |
| `multiple_scattering` | bool | True | | 是否计入经过两个和三个原子的路径 |
| `absorbers` | int32 | 1000 | | 计算多重散射的原子数，从所有帧中抽取。总数不足时全部计算 |
| `amplitude` | float64 | 1.0 | | χ 的因子 S0² |
| `energy_shift` | float64 | 0.0 | eV | 加到 k = 0 的能量上的数，-30 到 30 |
| `core_hole_width` | float64 | None | eV | 空穴能级的全宽。None 表示从表中取值 |
| `tolerance` | float64 | 0.01 | | 经过两个和三个原子的路径，如果估计的强度低于单个最近邻散射的这个比例，就略去，0 到 0.1 |
| `seed` | int64 | 0 | | 抽取吸收原子的随机种子 |

`compute(frames, *, progress=None, cancel=None)` 接受一个体系，或由多个体系组成的可迭代对象，它们都要有 `element` 列。`progress` 和 `cancel` 与[所有分析](index.md#parameters)相同。读取各帧时，`progress` 收到已读的帧数，总数为 0。

## 结果 { #results }

`compute` 返回 `EXAFSResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `k` | (K,) float64 | 电子的波数（1/Å），从 0 到 `k_max`，步长 0.05 |
| `chi` | (K,) float64 | 精细结构 χ(k) |
| `chi_error` | (K,) float64 | 抽取吸收原子给 χ 带来的标准误差。该元素的原子全部计算，或者不计多重散射时，它为 0 |
| `single` | (K,) float64 | χ 中单次散射的部分 |
| `partial` | dict of str to (K,) float64 | `single` 按散射元素分开的各部分 |
| `mean_free_path` | (K,) float64 | 电子的平均自由程（Å），已计入空穴的寿命 |
| `element`, `edge` | str | 元素和吸收边 |
| `cutoff` | float64 | 实际使用的截断半径（Å） |
| `num_absorbers`, `num_frames` | int32 | 计算了多重散射的原子数，以及帧数 |

| 方法 | 返回 |
|---|---|
| `transform(weight=2, window=(3.0, 14.0), *, taper=1.0, kind="hanning")` | `EXAFSTransform`，即 $k^n\chi(k)$ 的 Fourier 变换。`weight` 是 k 的幂次 n，0 到 3；`window` 是 k 的范围（1/Å）。`kind` 为 `"hanning"` 时，`taper` 是窗函数两端上升段的宽度（1/Å）；为 `"kaiser-bessel"` 时，`taper` 是这种窗函数的参数，没有单位 |
| `write(path)` | None。把 k、χ、χ 的误差和单次散射写成四列，前面是以 `#` 开头的说明行，EXAFS 分析程序可以读取 |

`EXAFSTransform` 包含：

| 属性 | 类型 | 含义 |
|---|---|---|
| `r` | (R,) float64 | 路径长度的一半（Å），从 0 到 10，步长 0.02 |
| `chi_r` | (R,) complex128 | 变换，单位 Å$^{-(n+1)}$。通常画的是它的模 |
| `k`, `window` | (K,) float64 | 波数，以及窗函数的值，0 到 1 |
| `weight` | int32 | 幂次 n |

两种结果都可以用 [`plot.fine_structure`](visualization/plots.md) 画图。

## 错误 { #errors }

遇到下面几种情况会抛出 `InvalidParameter`：

- 参数超出范围，或者元素没有这个吸收边；
- 所有帧中都没有该元素的原子，或者没有指定 `cutoff`，而这种原子周围 8.5 Å 内没有别的原子；
- 两个原子的距离小于 0.5 Å；
- 调用 `transform` 时，窗口超出 `k` 的范围，或者 `taper` 不是正数，或比窗口还宽。

某一帧没有 `element` 列时，抛出 `MissingProperty`。

## 定义 { #definition }

电子离开原子时的能量 $E$ 高于 Fermi 能级 $E_F$，波数为 $k=\sqrt{2m(E-E_F)}/\hbar$。设同一个原子在没有近邻时的吸收系数为 $\mu_0$，则实际的吸收系数是 $\mu = \mu_0\,[1+\chi(k)]$。精细结构是对所有闭合路径 $\Gamma$ 求和，这些路径都从吸收原子出发再回到它：

$$
\chi(k) = S_0^2\,\Big\langle\,\mathrm{Im}\sum_\Gamma A_\Gamma(k)\,e^{2ip\,r_\Gamma}\Big\rangle .
$$

$r_\Gamma$ 是路径长度的一半，平均是对所有帧中的吸收原子取的。$p$ 是电子在原子之间的复波数，它的虚部是平均自由程的倒数。在 K 边，对于一个很远的原子，$A = -e^{2i\delta}f(\pi)/(pr^2)$，其中 $\delta$ 是吸收原子的相移，$f(\pi)$ 是 180° 散射的振幅。MDAPY 不用这个近似，而用弯曲波的精确表达式。对于两个和三个原子，用的是 [Rehr 和 Albers (2000)](../reference/references.md#rehr2000) 介绍的可分离形式的传播子，取六项。

原子看作恒定势场中的一个个球。球内的势由自由原子的势按结构中的平均距离叠加而成，吸收原子的壳层里有一个空穴，并多一个价电子。在此之上，MDAPY 再加上一个电子在局域密度的电子气中的能量，它可以激发一个等离激元而损失能量。这个能量的虚部是电子损失的主要来源。散射由 Dirac 方程算出。在 L2 和 L3 边，电子以 d 波或 s 波离开，两者都计入。

在 `cutoff - 1` 和 `cutoff` 之间，路径的权重按余弦平方从 1 降到 0。变换定义为

$$
\tilde\chi(R) = \frac{1}{\sqrt\pi}\int k^n\,\chi(k)\,W(k)\,e^{2ikR}\,dk .
$$

Hanning 窗 $W$ 按正弦平方上升，上升段的宽度为 `taper`，中心在 `window` 的第一个值，并在第二个值处以同样的方式下降。

!!! quote "请引用"
    理论综述 [Rehr 和 Albers (2000)](../reference/references.md#rehr2000)。

## 另见 { #see-also }

- [径向分布函数](rdf.md)只计算距离，不涉及散射。
- [全散射](total-scattering.md)计算衍射实验从玻璃或液体中测到的量。
- [X 射线探测器图像](xray-detector.md)计算散射 X 射线形成的图像。
- [声子](../properties/phonons.md)和[分子动力学](../simulation/running.md)可以产生所需的构型。

<!-- translated from 1d0b64d8af42 -->
