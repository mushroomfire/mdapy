# 自旋螺旋

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#spin-spirals)</p>

在自旋螺旋中，磁矩从一个晶胞到另一个晶胞逐渐转动，转过的角度与距离成正比。计算时，把 `spin_spiral` 设为螺旋的波矢 **q**。**R** 处晶胞的磁矩，就是原点处晶胞的磁矩绕 z 轴转过 2π **q** · **R**。磁矩位于垂直于 z 的平面内时，是平面螺旋；偏离这个平面时，磁矩构成一个锥面，是锥形螺旋。

波矢不必是倒格矢的简单分数。无论什么波矢，计算量都与只含这些原子的一个晶胞差不多。如果用超胞，螺旋转满一圈需要多少个晶胞，超胞就要包含多少个。

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.visualization import plot

# 含两个原子的 bcc 铁立方胞
a = 2.83  # Å
iron = mdapy.System(np.array([[0.0, 0.0, 0.0], [a / 2, a / 2, a / 2]]),
                    mdapy.Box(np.diag([a, a, a])), elements=["Fe", "Fe"])  # fmt: skip
fractional = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])

xi = np.linspace(0.0, 1.0, 11)  # 从 Γ 到 H，沿 z 的 q = ξ 2π/a
energies = []
for value in xi:
    q = np.array([0.0, 0.0, value])
    # 每个磁矩按其原子的 2π q · x 转动：沿 z 的平面螺旋
    angle = 2 * np.pi * fractional @ q
    moments = 2.2 * np.column_stack([np.cos(angle), np.sin(angle), np.zeros(2)])
    # 所有计算用同一个密度截断能：取最大 q 的值
    dft = DFT(800.0, ecutrho=4000.0, kpoints=(14, 14, 14), smearing="marzari-vanderbilt",
              sigma=0.1, magmoms=moments, spin_spiral=q, symmetry=False)  # fmt: skip
    energies.append(dft.compute(iron).energy / 2)  # eV/原子
    print(value, energies[-1], dft.last["magnetic_moments"])

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(xi, 1e3 * (np.array(energies) - energies[0]), "o-")
    ax.set_xlabel("q (2π/a)")
    ax.set_ylabel("energy (meV per atom)")
    plot.save(fig, "images/spin-spirals-iron", formats=("png",))
```

![铁的平面自旋螺旋](images/spin-spirals-iron.png)

*用 PBE 计算的 bcc 铁沿 Γ–H 的平面螺旋的能量，以铁磁态为零点。在 H 点，立方晶胞中两个原子的磁矩相反，这就是 CsCl 结构的反铁磁体。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `spin_spiral` | (3,) float64 | None | **q**，以晶胞倒格矢的分数表示。None 或全为零表示没有螺旋 |
| `magmoms` | (N, 3) float64 | | 原点处晶胞中各原子的磁矩，矢量，单位为 Bohr 磁子 |

**晶胞中只有一个原子。** 如果原子在原点，直接设置它的磁矩：平面螺旋沿 x，锥形螺旋从 z 倾斜一个锥角。

**有多个原子。** 为每个原子设置它在原点处晶胞中的磁矩。如果螺旋的相位跟随原子的位置，如上面的例子，就把 **x** 处原子的磁矩转过 2π **q** · **x**。也可以让晶胞内的原子从别的相位开始。这些相位与没有螺旋的晶胞中一样自由，自洽计算会让它们弛豫。

**等价的螺旋。** **q** 和 −**q** 的螺旋能量相同。给 **q** 加上一个倒格矢，并相应地转动磁矩，能量也不变。如果平面螺旋的 **q** 是半个倒格矢，沿这个方向相邻的晶胞磁矩相反。晶胞中只有一个原子时，这就是两倍长晶胞的共线反铁磁体。

**螺旋的图片。** `mdapy.properties.magnetism` 的 `spiral_supercell(system, q)` 返回含有整个波的磁矩的超胞，可以用它[画图](../analysis/visualization/vibrations-and-moments.md#spin-spirals)，也可以用作[自旋-晶格模拟](../simulation/spin-lattice.md)的初始构型。

## 选择设置 { #choosing-the-settings }

**在相同的密度截断能下比较能量。** 默认的密度截断能随 |**q**| 增大。这样，赝势的芯会在不同的球面上截断，使各个螺旋的能量发生相对移动。应当把所有螺旋的 `ecutrho` 都设为最大的 **q** 所需的值，如上面的例子。默认值为 (√(8 E<sub>cut</sub>) + |**q**|)²/2 hartree，其中 E<sub>cut</sub> 以 hartree 为单位，长度 |**q**| 以 1/bohr 为单位，包含因子 2π。它比没有螺旋的晶胞的 4 倍 `encut` 略高。

**使用同一个密的 k 点网格。** 螺旋之间的能量差是每原子毫电子伏的量级，所以需要的网格与计算磁各向异性时一样密。一般来说，晶体的任何对称操作都不能保持螺旋不变，因此 MDAPY 不用对称性减少网格的点，设置 `symmetry=True` 会报错。只有一个例外：平面螺旋的所有 `magmoms` 都垂直于 z，**k** 和 −**k** 等价，用一半网格就够了。锥形螺旋需要整个网格。

**如果能带在 GPU 上放不下，** 设置 `bands_on_host=True`，[把能带放在主机内存中](gpus.md#bands-on-the-host)，结果相同。在 V100 上，FeGe 的一个螺旋（8 个原子，4 × 4 × 24 个 k 点）这样计算多用 6 % 的时间。

## 适用范围 { #what-it-works-with }

自旋螺旋支持模守恒赝势，支持 LDA、PBE 和 PBEsol，磁矩要用矢量设置。不支持 DFT+U、`"r2scan"`、`"hse"`、`constrain_moments`、`relax_moments`、`total_magnetization` 和 `precision="mixed"`。

**自旋轨道耦合** 也不支持。它随晶格转动，而不随螺旋转动，晶胞就不再是周期性的。它的一阶效应可以作为 [Dzyaloshinskii–Moriya 相互作用](dmi.md)计算。

**铁。** PseudoDojo 的铁赝势[磁矩偏大](functionals.md#iron-with-moments)。不过，对我们比较过的那个螺旋，它用 PBE 得到的能量与 PAW [相差在 2 % 以内](verification.md#iron-with-other-pseudopotentials-and-with-elk)。

## 结果 { #results }

`compute` 返回每个晶胞的能量、原子受力和维里。计算维里时，以倒格矢分数表示的 **q** 保持不变，也就是螺旋随晶胞一起应变。`last` 包含：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `spin_spiral` | (3,) float64 | | 设置的 **q** |
| `magnetic_moments` | (N, 3) float64 | Bohr 磁子 | 原点处晶胞中每个原子的磁矩，即原子周围球内的磁化强度，用以这个原子为中心、随螺旋转动的坐标系表示 |
| `magnetization` | (3,) float64 | Bohr 磁子 | 每个晶胞 (0, 0, M<sub>z</sub>)，因为平面内的分量在整个晶体中相互抵消 |

与没有螺旋时一样，原子的磁矩是磁化强度在原子球内的积分。不过积分之前，MDAPY 先把磁化强度绕 **τ** 处的原子转回 2π **q** · (**r** − **τ**)。用超胞计算同一个螺旋时没有这一步，得到的平面内磁矩就要小一些，相差的因子是 cos(2π **q** · (**r** − **τ**)) 在球内的平均值。

`save` 写出、`start` 读入的密度，是在随螺旋转动的坐标系中的密度。螺旋不能用来计算[电子结构](electronic-structure.md)、声子和介电响应，这样做会抛出 `InvalidParameter`。

## 错误 { #errors }

| 错误 | 何时抛出 |
|---|---|
| `InvalidParameter` | `spin_spiral` 不是三个有限的数，或者 `magmoms` 不是矢量 |
| `InvalidParameter` | `spin_spiral` 与 `spin_orbit`、`hubbard`、`"r2scan"`、`"hse"`、`symmetry=True`、`constrain_moments`、`relax_moments`、`total_magnetization` 或 `precision="mixed"` 同时使用 |
| `InvalidParameter` | 有赝势是超软或 PAW 的 |

## 定义 { #definition }

能带是满足广义 Bloch 定理的旋量（[Sandratskii 1991](../reference/references.md#sandratskii1991)）。对每个波矢 **k**，自旋向上的分量用平面波 **k** − **q**/2 + **G** 展开，自旋向下的分量用 **k** + **q**/2 + **G** 展开，各自以 `encut` 为限。

在随螺旋转动的坐标系中，密度、磁化强度和势都以晶胞为周期。MDAPY 就在这个坐标系中做自洽计算。对 LDA，交换关联是局域的。对 PBE 和 PBEsol，磁化强度的梯度取晶体中的梯度，再变换到转动的坐标系中。能带的乘积在这个坐标系中能达到的最大波矢，它对应的能量就是默认的密度截断能。

在平面螺旋中，**k** 和 −**k** 等价，原因是：时间反演使磁矩反向，再让自旋绕 z 转半圈，磁矩就回到原来的方向。

<!-- translated from 8ea0616de550 -->
