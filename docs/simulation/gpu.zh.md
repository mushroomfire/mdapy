<!-- needs: gpu -->

# 在 GPU 上

<p class="runs-on" markdown>**运行位置** NVIDIA GPU，或带 ROCm 的 AMD GPU，需要 MDAPY 的 GPU 部分：见[安装](../getting-started/installation.md#on-a-gpu)</p>

MDAPY 的势函数在装有 CUDA 的 NVIDIA GPU 上计算，或在装有 ROCm 的 [AMD GPU](../getting-started/installation.md#potentials-dynamics-and-dft-on-an-amd-gpu) 上计算，使用它们的[分子动力学](running.md)整个都在 GPU 上运行，可处理几十万到几百万原子的体系：`device="cuda"` 把势函数放到 GPU 上，势函数在 GPU 上时 `MolecularDynamics` 就在 GPU 上运行。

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

调用方式与 CPU 上相同，结果也一样：`thermo`、`frames`、`iterate` 和 `system` 给出与 CPU 上相同的内容。原子和它们的近邻列表保存在 GPU 上，积分步骤也在 GPU 上执行；每一步只复制回恒温器和恒压器所需的几个数，当需要某一帧或体系时原子才传回。

600 K 铜在恒定能量下的总能量，混合精度与双精度：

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

![混合精度和双精度下恒定能量运行的总能量](images/gpu-energy.png)

*从 600 K 开始恒定能量运行的 256 000 个铜原子的总能量，以 0.1 ps 时的值为基准。第一皮秒内两种精度相同，这是 2 fs 时间步长的误差，因为原子离开了不受力的完美晶体。之后，双精度把能量保持在每原子 0.2 µeV 以内，混合精度的漂移小于每原子每皮秒 0.1 µeV。*

## 安装 GPU 部分 { #installing-the-gpu-part }

GPU 部分是一个单独的包：NVIDIA GPU 上用 `pip install "mdapy[cuda12]"`，AMD Instinct MI200 和 MI300 系列用 `pip install "mdapy[rocm6]"`；其他 AMD GPU 从源码构建：见[安装](../getting-started/installation.md#on-a-gpu)。`mdapy.show_versions()` 在 `GPU part` 一行给出 GPU 部分及其找到的 GPU。

## 势函数 { #potentials }

| 计算器 | 在 GPU 上 |
|---|---|
| [`EAM`](potentials/eam.md)、`EAM.zhou` 及其平均原子 | `eam/alloy`、`eam/fs` 以及 `eam` 的 funcfl 文件 |
| [`LennardJones`](potentials/pair-potentials.md)、[`Morse`](potentials/pair-potentials.md) | 每对元素，含 `shift` 和混合规则 |
| [`ZBL`](potentials/pair-potentials.md) | 每对元素的屏蔽排斥 |
| [`ADP`](potentials/adp.md) | 每个原子近邻的偶极和四极项 |
| [`Tersoff`](potentials/tersoff.md)、[`StillingerWeber`](potentials/stillinger-weber.md) | 每个元素三元组；需要原子各自的量时，每个三体项的能量和维里按与 CPU 相同的方式分给其原子 |
| [`MEAM`](potentials/meam.md) | CPU 上的每种参考结构和选项，rc 以内和以外的屏蔽；每个原子的密度以双精度保存 |
| [`NEP`](potentials/nep.md) | 带和不带 ZBL 的 NEP4，球谐函数到 l = 8 以及四体和五体项，各类函数至多 20 个；混合精度下描述符和网络用单精度。`descriptors` 仍在 CPU 上 |
| [`MIRAP`](potentials/mirap.md) | mirap 的每种模型文件，模型按体系的元素和成分构建；混合精度下每对原子的各项和网络用单精度 |
| [`D3`](potentials/d3.md) | 自行从边长为其截断半径三分之一的格子中查找原子对，没有近邻列表 |
| [`SpinHamiltonian`](spin-lattice.md) | 原子磁矩及其动力学，双精度 |
| [`Overlay`](potentials/overlay.md) | 上述势函数（MIRAP 除外）之和，全部为 `device="cuda"`，元素及顺序相同 |

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `device` | str | `"cpu"` | `"cpu"`，或用 `"cuda"` 在 NVIDIA 或 AMD 的 GPU 上计算 |
| `precision` | str | GPU 上为 `"mixed"` | `"mixed"`：每对原子的距离和各项用单精度，位置、速度和所有求和用双精度，同 LAMMPS 的 GPU 包混合精度；或 `"double"`：全部双精度。CPU 只以双精度计算 |

对 GPU 上的势函数调用 `compute`，会把原子复制过去，自己构建一个带 1 Å skin 的[近邻列表](../structures/neighbor.md)（下一个原子数相同的体系在列表仍适用时会复用它），再把结果复制回来；传给它的近邻列表不使用。沿某周期方向薄于截断半径加 skin 的盒子（直到单原子晶胞），按能超过该厚度的最少份数复制成超胞来计算，盒中每个原子取其各副本的平均值：盒子的能量和维里是超胞的值除以副本数。MDAPY 的每个势函数都有 `device` 和 `precision`；`DFT` 总在 GPU 上运行，`VASP`、`LAMMPS` 和 ASE 计算器按各自的方式运行。

## 精度 { #precision }

| | 混合精度 | 双精度 |
|---|---|---|
| 力（逐原子） | 与最大力相比约 1e-6 以内，Tersoff 和 MEAM 最大 6e-6 | 与 CPU 一致到舍入误差 1e-14 |
| 能量 | 每个原子与最大值相比约 2e-6 以内，总能量 1e-6 以内 | 到舍入误差 |
| 总维里 | 与其最大分量相比约 1e-5 以内，接近零压时更大，因为各项相消 | 到舍入误差 |
| 分子动力学 | 在舍入误差允许的时间内运行相同 | 与 CPU 在每个系综中逐步相同 |

单精度保存每个原子相对其近邻列表格子角点的位置（几个 Å），因此这些精度与盒子大小无关。当某对原子与势函数截断半径的距离在舍入误差（约 1e-6 Å）内、且该势函数在截断处能量不趋于零（例如没有 `shift` 的 `LennardJones` 和 `Morse`）时，它在 GPU 上和在 CPU 上可能被判到截断的不同侧。

在双精度下，消费级 GPU 的计算比单精度慢得多，速度只有单精度的一小部分。Langevin 动力学在 GPU 上抽取随机力：同一种子在 GPU 上每次给出相同的运行，但与 CPU 上用该种子的运行不同。

## 分子动力学 { #molecular-dynamics }

使用上表中势函数且在 GPU 上的 `MolecularDynamics` 也在那里推进时间步。GPU 上的其他计算器，例如[平面波 DFT](../dft/dft.md) 和 torch 模型，在 GPU 上计算并返回力；它们原子的时间步在 CPU 上推进，相比之下耗时可忽略。GPU 上的势函数可运行每种系综 `"nve"`、`"nvt"`、`"npt"`、`"nph"`、`"nphug"` 和 `"msst"`，支持每种恒压器和两种恒温器，与 CPU 上 [MDAPY 自己的动力学](ensembles.md#how-mdapy-integrates)相同。沿每个周期方向，盒子在每一步（包括恒压器改变它时）都必须厚于势函数的截断半径加 1 Å 的 skin；当它薄于两者之和的两倍时，一个原子通过截断半径内盒子的各个镜像与另一原子相遇，同 CPU。更薄的盒子请在 CPU 上运行，或先[复制](../structures/build/transform.md)。`movable` 列沿值为 False 的方向固定原子，运行的[控制项](controls.md)同 CPU 上一样固定、移动、推动原子组并给它们加热浴。

## 错误 { #errors }

当 MDAPY 构建时没有其 GPU 部分、没有 GPU、`device` 或 `precision` 不在上表中，以及在 CPU 上给出 `"mixed"` 时，带 `device="cuda"` 的势函数抛出 `InvalidParameter`；当盒子沿某周期方向太薄时，`MolecularDynamics` 抛出该异常。当位置、能量或力变为非有限值时，动力学抛出 `CalculationFailed`。当 GPU 显存不足时抛出 `MemoryError`，并给出所需量和空闲量：更小的体系、[更多 GPU](processes.md#with-a-gpu-each) 或混合精度可让每块 GPU 占用更少。

另见：[GPU 上的分子动力学](../performance/gpu.md)，即它有多快。

<!-- translated from aac33d74cd75 -->
