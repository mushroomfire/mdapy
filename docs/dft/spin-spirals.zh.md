# 自旋螺旋

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#spin-spirals)</p>

`spin_spiral` 使晶体的磁矩从原点处的晶胞到 **R** 处的晶胞绕 z 轴转过 2π **q** · **R**：磁矩在垂直于 z 的平面内时是平面螺旋，偏离该平面时是锥形螺旋。任意波矢 **q**（无论是否为倒格矢的分数）的螺旋，计算量都与其原子所在晶胞本身差不多，而超胞则需要螺旋转满一圈所需的那么多个晶胞：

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

*PBE 下 bcc 铁沿 Γ–H 的平面螺旋能量，相对铁磁态；在 H 点，立方胞两个原子的磁矩反向，即 CsCl 结构的反铁磁体。*

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `spin_spiral` | (3,) float64 | None | **q**，以晶胞倒格矢的分数表示；None 或全零表示没有螺旋 |
| `magmoms` | (N, 3) float64 | | 原点处晶胞中原子的磁矩，矢量，单位 Bohr 磁子 |

原点处只有一个原子的晶胞取磁矩本身：平面螺旋沿 x，锥形螺旋则按锥角偏离 z。有多个原子时各取自己的矢量，即它在原点晶胞中的矢量：与原子位置同相的螺旋（如上）把位于 **x** 处原子的磁矩转过 2π **q** · **x**；晶胞中原子间的任何其他相位与没有螺旋的晶胞中一样自由，由自洽场弛豫。**R** 处晶胞的磁矩是这些磁矩绕 z 轴转过 2π **q** · **R**。**q** 与 −**q** 的螺旋能量相同，**q** 与 **q** 加一个倒格矢（磁矩相应转动）也如此；在半个倒格矢处相邻晶胞磁矩反向，即两倍长晶胞的共线反铁磁体。

能带是广义 Bloch 定理（[Sandratskii 1991](../reference/references.md#sandratskii1991)）的旋量：对每个波矢 **k**，自旋向上分量位于平面波 **k** − **q**/2 + **G** 上，自旋向下分量位于 **k** + **q**/2 + **G** 上，各在 `encut` 以内。在随螺旋旋转的坐标架中，密度、磁化强度和各势在晶胞中是周期的，自洽场就在其中进行。LDA 中交换关联是局域的；PBE 和 PBEsol 中磁化强度的梯度是晶体中的梯度转到该坐标架后的值。默认密度截断能为该坐标架中能带乘积所及的范围 (√(8 E<sub>cut</sub>) + |**q**|)²/2（hartree），略高于无螺旋晶胞的 4 倍 `encut`；`ecutrho` 可另行给定。

一般没有晶体操作能保持螺旋不变，因此 k 点取不用晶体对称性的网格上的点；`symmetry=True` 会抛出异常。对平面螺旋（所有 `magmoms` 垂直于 z），**k** 与 −**k** 等价：时间反演把磁矩翻转，再让自旋绕 z 转半圈又转回来，因此只需一半网格。锥形螺旋需要整个网格。不同 **q** 的能量最好在相同网格和相同密度截断能下比较，即把最大 **q** 所需的值作为 `ecutrho` 给所有计算：默认值随 |**q**| 增大，而赝势的芯部在不同的球上被截断，会使各螺旋之间发生相对偏移。螺旋之间的能量差为 meV/原子量级，需要像磁各向异性那样密的网格。当这样的网格下能带放不进 GPU 时，`bands_on_host=True` [把它们存放在主机内存](gpus.md#bands-on-the-host)，结果相同：FeGe 的一个螺旋（8 原子，4 × 4 × 24 k 点）在 V100 上耗时多 6 %。

螺旋支持模守恒赝势、LDA、PBE 和 PBEsol，磁矩以矢量给出。PseudoDojo 的铁赝势给出的[磁矩偏大](functionals.md#iron-with-moments)；所比较的螺旋能量[仍然成立](verification.md#iron-with-other-pseudopotentials-and-with-elk)。自旋轨道耦合随晶格转动，而不随螺旋转动，晶胞就不再是周期的：螺旋不支持 `spin_orbit`。其一阶项是 [Dzyaloshinskii–Moriya 相互作用](dmi.md)。也不支持 DFT+U、`"r2scan"`、`"hse"`、`constrain_moments`、`relax_moments` 或 `precision="mixed"`。

## 结果 { #results }

`compute` 给出每个晶胞的能量、原子上的力和维里，对应以倒格矢分数表示的固定 **q**：螺旋随晶胞一起应变。`last` 保存：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `spin_spiral` | (3,) float64 | | **q**，如输入所给 |
| `magnetic_moments` | (N, 3) float64 | Bohr 磁子 | 原点晶胞中每个原子的磁矩：在以该原子为中心随螺旋旋转的坐标架中，其球内的磁化强度 |
| `magnetization` | (3,) float64 | Bohr 磁子 | 每个晶胞 (0, 0, M<sub>z</sub>)：平面内分量在整个晶体上相互抵消 |

原子磁矩与无螺旋时一样是其球内的磁矩，不过球内磁化强度要先绕该原子按 **q** · (**r** − **τ**) 转动：在螺旋的超胞中，球内磁矩的面内分量要小，因子为 cos(**q** · (**r** − **τ**)) 在球上的平均值。

`save` 写出、`start` 读入的密度是旋转坐标架中的密度。螺旋不计算[电子结构](electronic-structure.md)、声子和介电响应：它们抛出 `InvalidParameter`。

## 错误 { #errors }

| 错误 | 何时 |
|---|---|
| `InvalidParameter` | `spin_spiral` 不是三个有限数；与 `spin_orbit`、`hubbard`、`"r2scan"`、`"hse"`、`symmetry=True`、`constrain_moments`、`relax_moments` 或 `precision="mixed"` 同用；`magmoms` 不是矢量 |
| `InvalidParameter` | 超软或 PAW 赝势 |

<!-- translated from 05acf420c6f0 -->
