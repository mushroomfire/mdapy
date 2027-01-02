# 有限动量的能量损失 { #energy-loss-at-finite-momentum }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#energy-loss-at-finite-momentum)</p>

快电子穿过晶体时，或 X 射线光子在晶体中散射时，可能把能量和动量交给价电子。电子集体振荡时，损失谱出现尖锐的峰，即等离激元（plasmon）；单个电子的激发则形成宽的背景。电子能量损失谱（EELS）和 X 射线非弹性散射测量的就是这种损失。`energy_loss` 在指定的动量转移处计算它。如果需要动量接近零时的损失，请改用 [`dielectric_function`](dielectric-function.md)。

下面的例子计算铝的等离激元怎样随动量变化：

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

aluminum = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
dft = DFT(400.0, kspacing=0.1, smearing="fermi-dirac", sigma=0.1)
structure = electronic_structure(aluminum, dft)
q = np.arange(1, 6)[:, None] / 6 * [2 * np.pi / 4.05, 0, 0]  # 沿 [100]，1/Å
spectra = structure.energy_loss(q)
spectra.loss  # (5, 1000)，0.05 到 50 eV 的 -Im 1/ε
spectra.plasmon_energies  # 15.40、15.89、16.78、18.27、20.18 eV

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    plot.energy_loss(spectra, ax=left)
    left.set_xlim(0, 40)
    right.plot(np.linalg.norm(q, axis=1), spectra.plasmon_energies, "o-")
    right.set(xlabel="momentum transfer (1/Å)", ylabel="plasmon energy (eV)",
              xlim=(0, 1.4))  # fmt: skip
    plot.save(fig, "images/energy-loss", formats=("png",))
```

![铝在五个动量转移下的能量损失和等离激元能量](images/energy-loss.png)

*左：铝沿 [100] 方向的损失函数，采用 PBE，展宽 0.5 eV。右：最高峰的能量。动量越大，等离激元的能量越高。到 1.29 1/Å 时峰明显变宽，因为等离激元这时可以衰变为单个电子的激发。在一块 V100 上，五个动量共需 43 s。*

`energy_loss` 是 [`electronic_structure(system, dft)`](electronic-structure.md) 返回的 `ElectronicStructure` 的方法。它使用自洽计算的密度和全部能带，所以不需要选择能带数。

## 参数 { #parameters }

`energy_loss(q, energies=None, *, mesh=None, broadening=0.5, kernel="adiabatic", cutoff=80.0)`

| 参数 | 默认值 | 含义 |
|---|---|---|
| `q` | 必需 | 动量转移，单位 1/Å，包含因子 2π，(3,) 或 (Q, 3)。采用笛卡尔坐标，可以在第一布里渊区之外 |
| `energies` | 0.05 到 50，步长 0.05 | 能量损失，单位 eV，必须为正 |
| `mesh` | 相邻波矢间距不超过 0.1 1/Å | 沿各倒格矢的波矢数，一个或三个整数，网格经过 Γ 点。如果把波矢数最多再增加一半就能让 `q` [与网格匹配](#momenta-that-do-not-fit-the-mesh)，默认值会相应增加 |
| `broadening` | 0.5 | 每个跃迁的半高半宽，单位 eV |
| `kernel` | `"adiabatic"` | 电子之间怎样相互响应，[见下文](#the-kernel) |
| `cutoff` | 80 | 响应函数的平面波的最大动能，单位 eV，最多为 `encut` |

`cutoff` 的默认值很少需要改。铝在 0.78 1/Å 处，`cutoff` 取 40 或 200 eV，等离激元的变化都不到 0.01 eV。对能量而言合适的 `encut`，在这里也够用：铝用 400 和 800 eV 得到的等离激元相差 0.01 eV。

如果 [`DFT`](hot-electrons.md) 设置了 `electron_temperature`，得到的就是热电子的损失。在 0.78 1/Å 处，铝的等离激元从 16.79 eV 移到 16.89 eV（20 000 K）和 17.23 eV（40 000 K），峰高从 8.5 分别降到 7.5 和 4.9。

### 相互作用核 { #the-kernel }

采用 `"adiabatic"` 时，电子通过库仑相互作用以及泛函的交换关联势的变化相互响应，这就是采用绝热泛函的含时密度泛函理论。采用 `"rpa"` 时，电子只通过库仑相互作用相互响应。对铝而言，`"adiabatic"` 的等离激元能量更低，在 0.26 1/Å 处低 0.03 eV，在 0.78 1/Å 处低 0.32 eV，在 1.29 1/Å 处低 0.83 eV。

两种核都不会把电子和它留下的空穴束缚在一起。因此计算中缺少绝缘体吸收边处最前面的那些峰，即激子。

## 结果 { #results }

`energy_loss` 返回 `EnergyLoss`，其中的数组是只读的：

| 属性 | 类型 | 含义 |
|---|---|---|
| `q`、`energies` | (Q, 3)、(W,) float64 | 动量转移（1/Å）和能量（eV） |
| `inverse_epsilon` | (Q, W) complex128 | 1/ε，即介电函数的倒数，包含局域场 |
| `loss` | (Q, W) float64 | 损失函数 −Im 1/ε |
| `plasmon_energies` | (Q,) float64 | 最高峰的能量，单位 eV。如果损失在 `energies` 的第一个或最后一个值处最高，峰可能在范围之外，此时为 NaN |
| `structure_factor` | (Q, W) float64 | 电子的动态结构因子 S(**q**, E)，每个晶胞，单位 1/eV，即 X 射线非弹性散射测量的量。见[定义](#definition) |
| `f_sum` | (Q,) float64 | [求和规则](#the-sum-rule)计入的每个晶胞的电子数 |
| `volume`、`temperature` | float64 | 晶胞体积（Å³）和电子温度（K）；没有设置 `electron_temperature` 时温度为零 |
| `broadening`、`mesh` | float64、(3,) int32 | 使用的设置 |

`plot.energy_loss(result)` 画出损失函数，每个动量一条曲线。动量很大时不再有等离激元，最高峰只是背景的极大值。把 `plasmon_energies` 当作色散关系之前，请先看曲线。

## 网格和展宽 { #the-mesh-and-the-broadening }

先选展宽。每个峰会因此加宽两倍的展宽值，所以可以先取实验能量分辨率的一半。然后网格要足够密，使相邻波矢的跃迁互相重叠。如果波矢间距大于 `broadening` / (2*q*)，MDAPY 会发出警告；这里间距和 *q* 的单位是 1/Å，展宽的单位是 eV。铝在 0.78 1/Å 处的等离激元显示了波矢太少时的情况，星号表示会发出警告的网格：

| 网格 | 间距，1/Å | 能量，`broadening=0.5` | 峰高 | 能量，`broadening=0.2` | 峰高 |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.39 | 16.78* | 8.64 | 16.64* | 13.7 |
| 12 | 0.26 | 16.80 | 8.58 | 16.82* | 13.9 |
| 16 | 0.19 | 16.78 | 8.94 | 16.75* | 15.7 |
| 20 | 0.16 | 16.80 | 8.55 | 16.89* | 13.1 |
| 24 | 0.13 | 16.77 | 8.75 | 16.75* | 14.7 |
| 28 | 0.11 | 16.79 | 8.73 | 16.79 | 14.4 |
| 36 | 0.09 | 16.78 | 8.74 | 16.78 | 14.6 |

动量较大时，损失来自单个电子。在 2.07 1/Å 处，网格为 12 的铝的损失函数与网格为 48 的相比，展宽 0.5 eV 时最多相差峰高的 10 %，展宽 1 eV 时最多相差 2 %。网格为 24 时分别是 1.1 % 和 0.3 %。

等离激元的宽度包含两倍的展宽。在 0.78 1/Å 处，展宽为 1、0.5 和 0.2 eV 时，半高全宽分别是 2.54、1.54 和 0.90 eV。要得到晶体本身的宽度，请计算几个展宽，再外推到零。

### 与网格不匹配的动量 { #momenta-that-do-not-fit-the-mesh }

如果动量等于网格上两点之差，它就与网格匹配，此时 **k** + **q** 处的能带是已知的。否则 MDAPY 要逐个求解这些能带，速度较慢，对网格的求和也收敛得更慢。所以请尽量选择互相匹配的动量和网格。对铝沿 [100] 的 0.78 1/Å，网格 24 匹配，23 和 25 不匹配。后两者花费两倍的时间，峰的位置变化 0.02 eV，峰高变化 1 %。没有任何对称性的动量花费更多：网格为 12 时，在一块 V100 上需要 9 s，而不是 1.5 s。

### 小动量 { #small-momenta }

动量小于两个网格间距时，MDAPY 会发出警告，因为这样的网格不能很好地描述费米面上的电子。请用更密的网格，或改用 `dielectric_function`，它计算动量为零的极限，并包含金属的自由载流子，但把电子当作独立的，并忽略局域场。对铝，它的损失峰在 14.9 到 15.1 eV，取决于 `sigma`；网格同为 36 时，`energy_loss` 在 0.09 1/Å 处得到 15.24 eV，在 0.17 1/Å 处得到 15.32 eV。

## 损失包含什么 { #what-the-loss-contains }

### 求和规则 { #the-sum-rule }

给定动量下的损失函数满足一个求和规则：以能量为权重对它积分，得到电子数。`f_sum` 就是这个数，由跃迁直接求和得到，不受 `energies` 范围有限的影响。它不等于价电子数，因为赝势对电子的作用取决于电子的角动量，而这个简单的规则只对没有这种依赖的势成立。铝有 3 个价电子，`f_sum` 为 2.95。采用下文的 11 个电子时，它是 16.3。这是赝势的性质，[不是求和的误差](verification.md#energy-loss-at-finite-momentum)。所以不要为了让 `f_sum` 等于电子数而缩放谱线。

### 半芯电子 { #semicore-electrons }

价态以下的满壳层可以极化，会屏蔽电子的振荡。因此，即使峰的能量远低于激发这些电子所需的能量，它们也能使峰移动。铝在 0.78 1/Å 处，网格为 12 时，把 2s 和 2p 电子算作价电子的赝势（SG15 的 `Al_ONCV_PBE-1.0.upf`）给出的等离激元在 16.34 eV，而 3 个电子的赝势给出 16.79 eV，前者的峰高也低 17 %。两个赝势来自不同的赝势库，所以这个差别可能有一部分另有原因。如果要以优于半个 eV 的精度与实验比较，请先与包含半芯态的赝势比较。

## 超软赝势和 PAW { #ultrasoft-pseudopotentials-and-paw }

`energy_loss` 也接受超软赝势和 PAW 数据集，设置相同，对基态足够的 `encut` 在这里也足够。下表是铝在 0.78 1/Å 处、网格为 12 时的等离激元，三个赝势都有 3 个价电子：

| 赝势 | `encut` | 能量 | 峰高 | `f_sum` | 在 V100 上的时间 |
|---|---:|---:|---:|---:|---:|
| 模守恒，PseudoDojo | 408 eV | 16.80 eV | 8.57 | 2.95 | 1.6 s |
| 超软，pslibrary | 408 eV | 16.76 eV | 8.25 | 3.01 | 2.8 s |
| PAW，pslibrary | 408 eV | 16.77 eV | 8.25 | 3.01 | 5.6 s |

不同赝势库之间有这样的小差别是正常的。对包含半芯态的镍，在 10 到 50 eV 之间，采用超软赝势或 PAW 数据集得到的损失最多比模守恒赝势的高 6 %。`f_sum` 的差别可以大得多，[原因见上文](#the-sum-rule)。这里的镍有 18 个电子，这个数在模守恒赝势下是 20.0，在超软赝势下是 12.4，在 PAW 下是 15.0。

动量较大时请优先选择 PAW。超软赝势文件用更平滑的电荷代替原子核附近的电荷，由此产生的误差随动量的平方增长，而 PAW 数据集包含真实的电荷。对铝，两者的峰高在 1.94 1/Å 处仍相差不到 0.3 %。

## 花费 { #cost }

MDAPY 对所有动量只计算一次网格上的全部能带，再对每个动量把跃迁加起来。铝采用 400 eV 的 `encut` 时需要：

| 网格 | V100，第一个动量 | 之后每个动量 | MI250X，第一个动量 | 之后每个动量 |
|---:|---:|---:|---:|---:|
| 12 | 1.5 s | 0.4 s | 1.5 s | 0.4 s |
| 24 | 7.4 s | 1.4 s | 8.2 s | 1.4 s |
| 36 | 27 s | 4 s | 27 s | 4 s |

硅采用 400 eV 的 `encut`、网格为 12 时，三个动量在一块 V100 上需要 17 s。能带的时间随原子数的三次方增长，跃迁的时间随四次方增长，所以这个方法适合小晶胞。如果晶胞放不进 GPU 的显存，`energy_loss` 会在开始之前报错。计算器带有 [`comm`](gpus.md#many-gpus) 时，各进程分担波矢。采用 PAW 和 `kernel="adiabatic"` 时，每次调用都先计算原子内部的电子怎样相互响应，铝需要 4 s，考虑自旋的铁需要 9 s，与动量的个数无关，所以请在一次调用中给出所有动量。

## 适用范围 { #what-it-works-with }

`energy_loss` 适用于绝缘体和金属，不考虑自旋或采用共线自旋，使用模守恒赝势、超软赝势或 PAW 数据集，以及 LDA 或 GGA 泛函。以下情况尚不支持，会在计算之前抛出 `InvalidParameter`：

- 旋量，即非共线的 `magmoms`、`spin_orbit` 或 `spin_spiral`；
- r2SCAN、HSE06、DFT+U（`hubbard`）和依赖电子温度的泛函；
- `constrain_moments`、`total_magnetization`、`excitation`、`charge` 和 `dipole_correction`。

计算不包含芯电子在几百 eV 处的损失，也不包含电子多次损失能量的情况和表面的损失。

## 错误 { #errors }

| 异常 | 何时出现 |
|---|---|
| `InvalidParameter` | `q` 为零，或其动能超过 `cutoff` |
| `InvalidParameter` | `energies`、`broadening`、`mesh` 或 `cutoff` 不是正数，或 `cutoff` 大于 `encut` |
| `InvalidParameter` | `kernel="adiabatic"`，而某个自旋的密度在晶胞中某处低于每 bohr³ 10<sup>−5</sup> 个电子，例如在真空中或在完全极化的晶体中。此时这个核没有极限。请用 `kernel="rpa"` |
| `InvalidParameter` | 采用 Methfessel-Paxton 或 Marzari-Vanderbilt 展宽，它们的占据数随能量时升时降 |
| `InvalidParameter` | [不支持](#what-it-works-with)的设置，或晶胞放不进显存 |
| `InvalidParameter` | 超软赝势或 PAW 数据集的重叠矩阵对 `encut` 以内的全部平面波不是正定的。请换一个 `encut` 或赝势 |

如果网格对展宽来说太稀，或动量小于两个网格间距，会发出 `UserWarning`。

## 定义 { #definition }

采用 hartree 原子单位。$\Omega$ 为晶胞体积，$N_k$ 为波矢数，$f$ 为能带的占据数，取值 0 到 1，$\eta$ 为 `broadening`。不考虑自旋时，独立电子的响应为

$$
\chi^0_{\mathbf G\mathbf G'}(\mathbf q, \omega) = \frac{2}{N_k\Omega} \sum_{\mathbf k nn'}
\frac{(f_{n\mathbf k} - f_{n'\mathbf k + \mathbf q})\,\rho_{nn'}(\mathbf G)\,\rho^*_{nn'}(\mathbf G')}
{\omega + i\eta - \varepsilon_{n'\mathbf k + \mathbf q} + \varepsilon_{n\mathbf k}} ,
\qquad
\rho_{nn'}(\mathbf G) = \langle n\mathbf k | e^{-i(\mathbf q + \mathbf G)\cdot\mathbf r} |
n'\,\mathbf k + \mathbf q\rangle .
$$

电子通过矩阵 $K$ 相互响应，$\mathbf G = 0$ 对应动量 $\mathbf q$ 本身：

$$
\chi = (1 - \chi^0 K)^{-1} \chi^0 ,
\qquad
K_{\mathbf G\mathbf G'} = \frac{4\pi}{|\mathbf q + \mathbf G|^2}\,\delta_{\mathbf G\mathbf G'}
+ f^{xc}_{\mathbf G\mathbf G'} ,
\qquad
\frac{1}{\varepsilon(\mathbf q, \omega)} = 1 + \frac{4\pi}{q^2}\, \chi_{00} .
$$

$f^{xc}$ 是基态交换关联势对密度的导数，采用 `kernel="rpa"` 时为零。对 GGA，它也包含对密度梯度的导数。考虑两个自旋时，$\chi^0$ 对每个自旋各有一块，$K$ 把它们联系起来，$\chi_{00}$ 是两者之和。

采用超软赝势或 PAW 时，能带按赝势的重叠算符 $S$ 正交归一，$\rho_{nn'}(\mathbf G)$ 还要加上位于 $\boldsymbol\tau$ 的每个原子的缀加电荷 $Q_{ab}$，

$$
\sum_{ab} \langle n\mathbf k|\beta_a\rangle \langle\beta_b|n'\,\mathbf k + \mathbf q\rangle
\int Q_{ab}(\mathbf r - \boldsymbol\tau)\, e^{-i(\mathbf q + \mathbf G)\cdot\mathbf r}\, d\mathbf r ,
$$

其中 $\beta_a$ 是该原子的投影函数。采用 PAW 时，$K$ 还通过单中心能量的二阶导数联系每个原子的乘积 $\langle n|\beta_a\rangle\langle\beta_b|n'\rangle$。在 $\chi_{00}$ 中，全电子分波的乘积取代 $Q_{ab}$，因为探针遇到的是真实的电荷。

与 [Yan 等 (2011)](../reference/references.md#yan2011) 一样，MDAPY 只对跃迁求和一次，按能量排列，再由这个谱得到所有频率。每个跃迁分给两个相邻的能量点，点的间距为展宽的二十分之一，这样跃迁的强度和能量都保持不变。

电子温度为 $T$ 时晶胞的动态结构因子，以及求和规则中的电子数为

$$
S(\mathbf q, \omega) = \frac{\Omega\, q^2}{4\pi^2}\,
\frac{-\mathrm{Im}\, \varepsilon^{-1}(\mathbf q, \omega)}{1 - e^{-\omega/k_BT}} ,
\qquad
N = \frac{\Omega}{2\pi^2} \int_0^\infty \omega\, \left[-\mathrm{Im}\, \varepsilon^{-1}(\mathbf q, \omega)\right] d\omega .
$$

两种散射的每晶胞截面都由 $S$ 得到（[Timrov 等 2013](../reference/references.md#timrov2013)）。对非相对论电子和 X 射线，它们分别为

$$
\frac{d^2\sigma}{d\Theta\, d\omega} = \frac{4}{a_0^2 q^4}\, \frac{k'}{k}\, S(\mathbf q, \omega) ,
\qquad
\frac{d^2\sigma}{d\Theta\, d\omega} = r_0^2\, (\mathbf e\cdot\mathbf e')^2\, \frac{\omega_2}{\omega_1}\, S(\mathbf q, \omega) ,
$$

其中 $\Theta$ 是立体角，$k$ 和 $k'$ 是电子损失能量前后的波矢，$r_0$ 是经典电子半径，$\mathbf e$、$\mathbf e'$ 和 $\omega_1$、$\omega_2$ 是光子的偏振和频率。MDAPY 不计算截面。

<!-- translated from dc29c6d3370f -->
