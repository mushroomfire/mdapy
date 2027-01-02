<!-- needs: gpu -->

# 在 GPU 上

<p class="runs-on" markdown>**运行环境** NVIDIA 或 AMD GPU，并安装 [MDAPY 的 GPU 部分](../getting-started/installation.md#on-a-gpu)</p>

有了 GPU，几十万到几百万个原子的分子动力学也能算得足够快。创建势函数时加上 `device="cuda"` 就行，脚本其余部分不用改：`MolecularDynamics` 发现势函数在 GPU 上，就会把整个模拟放到 GPU 上运行。用 AMD GPU 时也写 `"cuda"`。

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

potential = EAM.zhou(["Cu"], device="cuda")  # 混合精度
crystal = build_crystal(
    "fcc", 3.615, elements="Cu", repeat=(40, 40, 40)
)  # 256 000 个原子

with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0, thermo=100)
    hot = md.system
```

结果还是从 `thermo`、`frames`、`iterate` 和 `system` 读取，与[在 CPU 上运行](running.md#results)时一样。模拟过程中原子一直留在显存里，只有保存某一帧或者你读取体系时才复制回来。

GPU 默认用混合精度计算，比双精度快。想知道这会不会影响模拟，可以在 NVE 系综下用两种精度各模拟一次铜，比较总能量守恒得好不好：

```python
import numpy as np
from mdapy.visualization import plot

energies = {}
for precision in ("mixed", "double"):
    copper = EAM.zhou(["Cu"], device="cuda", precision=precision)
    with MolecularDynamics(crystal, copper, timestep=0.002) as md:
        md.velocities(600, seed=1)
        md.run(5000, thermo=50)
        thermo = md.thermo
    energies[precision] = (thermo["time"], thermo["total_energy"] / len(crystal))

with plot.style():
    fig, ax = plot.figure("single")
    for precision, (time, energy) in energies.items():
        ax.plot(time, 1e6 * (energy - energy[1]), label=precision)
    ax.set(xlabel="Time (ps)", ylabel="Total energy − at 0.1 ps (µeV/atom)")
    ax.legend()
    plot.save(fig, "images/gpu-energy", formats=("png",))
```

![混合精度和双精度下 NVE 模拟的总能量](images/gpu-energy.png)

*256 000 个铜原子从 600 K 开始做 NVE 模拟，图中是总能量相对 0.1 ps 时的变化。第一皮秒内，两种精度的变化相同，这时原子正离开完美的晶格位置，变化来自 2 fs 时间步长的误差。此后，双精度下每个原子的能量变化保持在 0.2 µeV 以内，混合精度下每个原子每皮秒漂移不到 0.1 µeV。*

## 安装 GPU 部分 { #installing-the-gpu-part }

GPU 上运行的代码是一个单独的包，只需安装一次，不同显卡的安装命令见[安装](../getting-started/installation.md#on-a-gpu)。装好后调用 `mdapy.show_versions()` 检查，`GPU part` 一行会显示这个包和它找到的 GPU。

## 势函数 { #potentials }

下列计算器有 GPU 版本：

| 计算器 | GPU 版本支持什么 |
|---|---|
| [`EAM`](potentials/eam.md)、`EAM.zhou` 及其平均原子 | `eam/alloy` 和 `eam/fs` 文件，以及 `eam` 的 funcfl 文件 |
| [`LennardJones`、`Morse`、`UhlenbeckFord`](potentials/pair-potentials.md) | 全部功能，包括 `shift`，以及混合规则（如果该势函数有） |
| [`ZBL`](potentials/pair-potentials.md) | 全部功能 |
| [`ADP`](potentials/adp.md) | 全部功能 |
| [`Tersoff`](potentials/tersoff.md)、[`StillingerWeber`](potentials/stillinger-weber.md) | 全部功能；每个原子的能量和维里按与 CPU 相同的方式分配 |
| [`MEAM`](potentials/meam.md) | 所有参考结构和参数，包括 rc 以外的屏蔽。即使在混合精度下，原子的电子密度也用双精度 |
| [`NEP`](potentials/nep.md) | NEP4，带不带 ZBL 都可以，球谐函数最高到 l = 8，支持四体和五体项，每类函数最多 20 个。`descriptors` 在 CPU 上计算 |
| [`MIRAP`](potentials/mirap.md) | mirap 的所有模型文件，其中[磁性模型](potentials/mirap.md#magnetic-models)的大小有上限。[MIRAP-X](potentials/mirap.md#mirap-x) 模型只能在 GPU 上运行。`descriptors` 在 CPU 上计算 |
| [`D3`](potentials/d3.md) | 全部功能；它自己查找原子对，不需要近邻列表 |
| [`MeasuredScattering`](structure-refinement.md) | 全部功能，但只能用一个进程；它也自己查找原子对 |
| [`SpinHamiltonian`](spin-lattice.md) | 原子磁矩及其动力学，用双精度 |
| [`Overlay`](potentials/overlay.md) | 以上势函数的叠加，MIRAP 除外。每个势函数都要设 `device="cuda"`，元素和元素顺序也要相同 |

它们都有这两个参数：

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `device` | str | `"cpu"` | `"cpu"` 在 CPU 上计算，`"cuda"` 在 GPU 上计算 |
| `precision` | str | 在 GPU 上为 `"mixed"` | `"mixed"` 是混合精度：每对原子的距离和各项，以及 NEP 和 MIRAP 的网络用单精度，位置、速度和所有求和用双精度，与 LAMMPS 的 GPU 包的混合精度类似。`"double"` 全部用双精度，CPU 上总是如此 |

其他计算器的情况各不相同：[`DFT`](../dft/dft.md) 总在 GPU 上计算，[PyTorch 模型](potentials/torch.md)由它自己的 `device` 决定，`VASP`、`LAMMPS` 和 ASE 计算器由各自的设置决定。

不做模拟，也可以直接调用 GPU 上势函数的 `compute`。它把原子复制到显存，自己建立[近邻列表](../structures/neighbor.md)，算完再把结果复制回来；通过 `neighbors` 传入的列表会被忽略。建立近邻列表时，会在截断半径之外多留 1 Å 的 skin，所以下一个体系如果原子数相同、原子移动又不大，就可以接着用这个列表。

这样单独计算时，盒子可以很小，甚至只有一个原子。如果盒子在某个周期方向上比截断半径加 skin 还薄，MDAPY 会取厚度足够的最小超胞来计算，再换算回一份原来的盒子：每个原子的结果取各个副本的平均，能量和维里除以副本数。

## 精度 { #precision }

下表是两种精度与 CPU 结果的比较：

| | 混合精度 | 双精度 |
|---|---|---|
| 每个原子的力 | 误差约为最大力的 1e-6 以内，Tersoff 和 MEAM 最大为 6e-6 | 只差舍入误差，1e-14 |
| 能量 | 每个原子的误差约为最大原子能量的 2e-6 以内，总能量在 1e-6 以内 | 只差舍入误差 |
| 总维里 | 误差约为最大分量的 1e-5 以内；接近零压时各项互相抵消，相对误差会更大 | 只差舍入误差 |
| 分子动力学 | 在舍入误差积累起来之前，轨迹相同 | 每种系综下，轨迹逐步相同 |

盒子变大，这些误差也不会变大，因为 MDAPY 用单精度保存的是原子相对于近邻列表格子的位置，只有几个 Å。

有两种情况需要留意：

- **势函数在截断处不连续**，例如没有设 `shift` 的 `LennardJones` 和 `Morse`。如果一对原子的距离与截断半径只差舍入误差（约 1e-6 Å），就可能在 GPU 上计入而在 CPU 上不计入，或者反过来。
- **在消费级显卡上用双精度。** 这类显卡的双精度比单精度慢得多，最好用混合精度。

随机力不影响这个比较。`seed` 相同时，Langevin 动力学在 GPU 和 CPU 上用的是同样的随机数。

有些计算需要的有效位数比混合精度更多。[弹性常数](../properties/elastic-constants.md)（包括[压力下](../properties/elastic-pressure.md)和[有限温度下](../properties/thermal-elastic.md)的弹性常数）和[准谐近似](../properties/quasi-harmonic.md)要把原子弛豫到力非常小，还要比较相差很小的晶胞。这些计算不论势函数的 `precision` 是什么，MDAPY 都在同一块 GPU 上用双精度计算势函数；其中的分子动力学仍使用你选的精度。自己调用 [`minimize`](minimize.md) 时，如果 `max_force` 小于约 1e-5 eV/Å，请用 `precision="double"`，因为混合精度可能达不到。

## 分子动力学 { #molecular-dynamics }

使用上表中的势函数时，力和时间积分都在 GPU 上计算。[MDAPY 自带的分子动力学](ensembles.md#how-mdapy-integrates)在 CPU 上能做的，在 GPU 上也都能做，包括所有系综（`"nve"`、`"nvt"`、`"npt"`、`"nph"`、`"nphug"` 和 `"msst"`）、所有恒压器、两种恒温器、`movable` 列和各种[控制项](controls.md)。只有[路径积分](pimd.md)不同，它的力在 GPU 上计算，珠子由 CPU 移动。

其他能用 GPU 的计算器，例如[平面波 DFT](../dft/dft.md) 和 PyTorch 模型，只在 GPU 上计算力，原子由 CPU 来移动。与计算这些力相比，移动原子几乎不花时间。

盒子可以是任意大小，最小可以是只有一个原子的晶胞，结果与 CPU 上相同。当盒子在某个周期方向上比截断半径加 skin 还薄时，GPU 在上面所说的超胞中计算力。模拟过程中，恒压器可以让盒子越过这个界限，变薄或变厚都可以。这样薄的盒子，所用的时间与它的超胞差不多，所以只有几个原子时，CPU 可能更快。使用 `SpinHamiltonian` 的[自旋-晶格 MD](spin-lattice.md) 中，盒子这样薄时，磁矩由 CPU 来转动。[多块 GPU](processes.md#with-a-gpu-each) 不能分担这样的盒子。

## 声子 { #phonons }

计算[声子的热导率](../properties/thermal-conductivity.md#on-a-gpu)不需要模拟，也不需要势函数，只需要力常数。它也可以在 GPU 上运行，有自己的 `device` 参数，默认使用双精度。

## 错误 { #errors }

用 `device="cuda"` 创建势函数时，如果 MDAPY 没有 GPU 部分、找不到 GPU，或者 `device`、`precision` 的值不在上面的表里，就会抛出 `InvalidParameter`。在 CPU 上指定 `"mixed"` 也会抛出这个错误。

运行 `MolecularDynamics` 时，如果位置、能量或力不再是有限值，会抛出 `CalculationFailed`。

显存不够时会抛出 `MemoryError`，并告诉你申请了多少、还剩多少。这时可以减小体系，使用[多块 GPU](processes.md#with-a-gpu-each)；如果原来用的是双精度，还可以改用混合精度。

GPU 上的模拟有多快，见 [GPU 上的分子动力学](../performance/gpu.md)。

<!-- translated from 14b528af21b1 -->
