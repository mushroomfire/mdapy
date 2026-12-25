---
hide:
  - navigation
---

# ![MDAPY](assets/mdapy-logo.png#only-light){ width="420" } ![MDAPY](assets/mdapy-logo-dark.png#only-dark){ width="420" } { .logo }

MDAPY 是一个**原子尺度模拟的一体化 Python 工具包**。它可以构建结构；用**经典势函数、机器学习势或自带的平面波 DFT** 计算结构的能量和力；在 GPU 上**训练机器学习势（[MIRAP](simulation/potentials/mirap.md)）**；在 **CPU 和 GPU 上运行分子动力学**；计算**材料性质**；并对结果进行**分析和绘图**。**它只依赖 NumPy、polars、matplotlib、spglib 和 seekpath。**

!!! note "MDAPY 2.0 完全重写"
    它与 MDAPY 1.x 不兼容。[从 MDAPY 1.x 迁移](getting-started/from-1x.md) 给出了每个常用调用在 2.0 中的写法；1.x 的代码保留在分支 [`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x) 上。

## 组成部分 { #the-parts }

<div class="grid cards overview" markdown>

-   [![三个多晶：晶粒、单独显示的晶界，以及从上方看的柱状晶粒](structures/build/images/polycrystals.png)](structures/index.md)

    **[结构](structures/index.md)**

    `System`：一张记录盒子中原子的表。晶体、合金、缺陷、位错和多晶；八种文件格式；与 ASE、OVITO、pymatgen 和 freud 共享原子体系。

-   [![灰色的铜晶体和到达其上的原子](simulation/images/deposition.png)](simulation/index.md)

    **[模拟](simulation/index.md)**

    从 EAM 到 MIRAP 的势函数，以及任意 LAMMPS 或 ASE 计算器；能量最小化、能量路径和蒙特卡洛；在 CPU 和 GPU 上的分子动力学，支持加载、冲击、薄膜、辐照、自旋和路径积分。

-   [![硅的价电子密度，位于相邻原子之间的键上](dft/images/electronic-density.png)](dft/index.md)

    **[DFT](dft/index.md)**

    NVIDIA 和 AMD GPU 上的平面波密度泛函理论：标注和弛豫，磁性与自旋轨道耦合，能带、化学键和电荷，声子，以及缺陷。

-   [![铜的声子谱和旁边的态密度](properties/images/phonons.png)](properties/index.md)

    **[性质](properties/index.md)**

    缺陷能量、弹性常数、声子、热导率、自由能、熔点和相图，每项只需一次调用，几乎全部支持任意计算器。

-   [![铜多晶：fcc 晶粒为蓝色，以及单独显示的晶界原子](analysis/images/cna.png)](analysis/index.md)

    **[分析](analysis/index.md)**

    超过 50 种分析：结构、有序度、散射、缺陷和动力学；光线追踪的图片、视频、图表和拟合。

-   [![描述符分布图上的候选构型，被选中的构型远离训练集](mlip/images/selection.png)](mlip/index.md)

    **[MLIP](mlip/index.md)**

    机器学习势：在 GPU 上训练的 [MIRAP](simulation/potentials/mirap.md)；训练集的生成、标注、检查和挑选；模型的误差、不确定度和验证；主动学习。

</div>

## 各部分如何配合 { #how-they-fit-together }

一次模拟需要一个 `System` 和一个给出其能量和力的计算器（势函数或 DFT），性质和分析结果由模拟得到。MLIP 把两类计算器连接起来：DFT 标注训练集，在训练集上训练出的势函数（首先是 [MIRAP](simulation/potentials/mirap.md) 模型）再作为计算器使用。

<div class="mdapy-map" markdown>

<div class="map-layer" markdown>
<span class="map-tag">构建</span>

[:gem: **结构**<small>构建 · 读取 · 转换 · 晶体、缺陷、文件</small>](structures/index.md){ .map-box }

</div>

<div class="map-down">↓ 一个 System</div>

<div class="map-layer" markdown>
<span class="map-tag">能量和力</span>

[:atom: **DFT**<small>GPU 上的平面波</small>](dft/index.md){ .map-box }
<span class="map-link">标签</span>
[:brain: **MLIP**<small>训练集 · 训练 · 误差</small>](mlip/index.md){ .map-box .map-bridge }
<span class="map-link">模型</span>
[:gear: **势函数**<small>EAM · MIRAP · LAMMPS</small>](simulation/potentials/calculators.md){ .map-box }

</div>

<div class="map-down">↓ 一个计算器</div>

<div class="map-layer" markdown>
<span class="map-tag">模拟</span>

[:rocket: **模拟**<small>能量最小化 · 分子动力学 · NEB，在 CPU 和 GPU 上</small>](simulation/index.md){ .map-box .map-core }

</div>

<div class="map-down">↓ 帧</div>

<div class="map-layer" markdown>
<span class="map-tag">结果</span>

[:triangular_ruler: **性质**<small>弹性 · 声子 · 导热 · 熔化</small>](properties/index.md){ .map-box }
[:microscope: **分析**<small>结构 · 缺陷 · 图片，也适用于任意文件</small>](analysis/index.md){ .map-box }

</div>

</div>

## 从哪里开始 { #where-to-start }

- **初次接触 MDAPY**：先看[快速导览](getting-started/quick-tour.md)，再看[教程](getting-started/learn/table.md)，共八个短页面，从第一个晶体到受载的晶体。
- **分析结构和轨迹**（来自 LAMMPS、VASP 或其他程序）：教程第 [1](getting-started/learn/table.md) 至 [4](getting-started/learn/your-files.md) 课，然后看[分析](analysis/index.md)。
- **运行模拟**：教程第 [5](getting-started/learn/energy.md) 至 [8](getting-started/learn/load.md) 课，然后看[模拟](simulation/index.md)和[性质](properties/index.md)。
- **DFT**，用于训练集、弛豫或电子结构：[DFT](dft/index.md)。
- **机器学习势**：[MIRAP](simulation/potentials/mirap.md)、[训练模型](mlip/training.md)、[MLIP](mlip/index.md) 和[示例](examples/crconi.md)。

## 分子动力学 { #molecular-dynamics }

MDAPY 用自带的引擎运行分子动力学，可以在 CPU 上、全程在 NVIDIA 或 AMD [GPU](simulation/gpu.md) 上，或[在多个进程上](simulation/processes.md)运行；同样的调用也可以[在 LAMMPS 中](simulation/in-lammps.md)运行。它面向材料和机器学习势，功能服务于力学和热学模拟：[系综](simulation/ensembles.md)、[原子组与控制项](simulation/controls.md)、[变形](simulation/deformation.md)、[压痕](simulation/indentation.md)、[冲击](simulation/shock.md)，用 [Green–Kubo](properties/green-kubo.md)、[HNEMD](properties/hnemd.md) 和 [NEMD](properties/nemd.md) 计算热导率，[自由能](properties/free-energy.md)和[熔点](properties/melting-point.md)。带键和键角的分子力场不是它的目标。

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
copper = EAM.zhou(["Cu"])  # EAM.zhou(["Cu"], device="cuda") 在 GPU 上运行
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0)
    md.run(2500, ensemble="nvt", temperature=300, controls=[Deform(xx=0.02)])
    stress = md.thermo["stress"]  # 铜沿 x 方向拉伸时的应力
```

## 机器学习势 { #machine-learned-potentials }

[MIRAP](simulation/potentials/mirap.md) 是 MDAPY 主要的机器学习势，MDAPY 从训练到模拟都原生支持它，不需要 PyTorch，也不需要其他程序：

- **训练。** [`train_mirap`](mlip/training.md) 按照 [mirap](https://github.com/mushroomfire/mirap) 的训练方案，全程在 NVIDIA GPU 上用你自己的构型训练模型（[耗时](performance/mirap-training.md)）。
- **分子动力学。** 模型可以在 CPU 或 GPU 上运行，也可以在[多块 GPU](simulation/processes.md) 上运行，并驱动使合金有序化的[原子交换蒙特卡洛](simulation/swap-monte-carlo.md)、磁体的[自旋-晶格动力学](simulation/spin-lattice.md)以及[性质](properties/index.md)计算。
- **配套功能。** [MLIP](mlip/index.md) 部分负责生成、标注和挑选训练集，自动运行整个循环（[主动学习](mlip/active-learning.md)），并将模型与参考值对照检查（[验证](mlip/validation.md)）。

覆盖 89 种元素（H 到 Bi 以及 Ac 到 Pu）的通用模型，从最快到最精确共五种规模，[可以直接使用](https://github.com/mushroomfire/MIRAP_models)。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.mlip import train_mirap
from mdapy.simulation import MolecularDynamics

# frames.xyz: 你的结构及其能量、力和维里
training = train_mirap("alloy", "frames.xyz", valid=0.1, preset="M")
print(training.errors["valid"])  # 留出构型上的误差

mirap = MIRAP(training.model, device="cuda")
crystal = build_crystal("fcc", 3.6, elements="Ni", repeat=(20, 20, 20))
with MolecularDynamics(crystal, mirap, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0)
    volume = md.thermo["volume"]  # 300 K 时晶体的体积
```

## 密度泛函理论 { #density-functional-theory }

MDAPY 的[平面波 DFT](dft/index.md) 在 GPU 上运行，和其他计算器一样使用：它可以标注训练集、弛豫晶胞、运行分子动力学和计算声子，其自洽场给出[电子结构](dft/electronic-structure.md)。在相同输入下，它的结果与 Quantum ESPRESSO 逐项一致（[验证](dft/verification.md)）。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
dft = DFT(500.0, kspacing=0.2, smearing="fixed")  # eV, 1/Å
result = dft.compute(silicon, ("energy", "forces", "virial"))
structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # 每 eV 的态数，14 × 14 × 14 个波矢
```

## 为什么选择 MDAPY { #why-mdapy }

- **一体化。** 从第一个结构，到模拟和分析，再到最后一张图片，只用同一个 `System` 和同一套计算器接口。
- **自带分子动力学和 DFT。** 两者都是在 MDAPY 中编写的，而不是对其他程序的封装：[分子动力学](simulation/index.md)可以在 CPU、NVIDIA 和 AMD GPU 以及多个进程上运行；[平面波 DFT](dft/index.md) 全程在 NVIDIA 和 AMD GPU 上运行，支持磁性、自旋轨道耦合和杂化泛函。
- **端到端的机器学习势。** [MIRAP](simulation/potentials/mirap.md) 是原生支持的：MDAPY 不依赖 PyTorch，在 GPU 上[训练](mlip/training.md)模型，在自带的分子动力学中于 CPU 和 GPU 上运行模型，并生成、标注和检查[训练集](mlip/index.md)。
- **功能丰富。** 超过 50 种[分析](analysis/index.md)；缺陷能量、弹性常数、声子、热导率、自由能、熔点和相图（[性质](properties/index.md)）；从 EAM 到 MIRAP 的势函数。每项功能只需一次调用，几乎所有性质计算都可以使用任意计算器。
- **轻量。** 只依赖 [NumPy](https://numpy.org)、[polars](https://pola.rs)、[matplotlib](https://matplotlib.org)、[spglib](https://spglib.readthedocs.io) 和 [seekpath](https://seekpath.readthedocs.io)；[ASE](https://wiki.fysik.dtu.dk/ase/) 等包是可选的，MDAPY 不携带任何第三方代码。
- **可靠。** 测试覆盖 99 % 以上的代码，在 Linux、macOS 和 Windows 上将每项功能与解析结果和成熟软件进行比较；任意线程数下结果都相同。
- **快速。** 计算量大的部分用 C++ 在自带的[并行引擎](structures/parallelism.md)上运行，分子动力学和 DFT 全程在 GPU 上运行（[性能测试](performance/index.md)）。
- **互操作。** 原子体系可以与 [ASE](structures/interop/ase.md)、[OVITO](structures/interop/ovito.md)、[pymatgen](structures/interop/pymatgen.md) 和 [freud](structures/interop/freud.md) 相互转换；可以读写 LAMMPS、VASP 和 GPUMD 的文件；任何 [ASE 计算器](simulation/potentials/ase-calculators.md)或 [LAMMPS](simulation/potentials/lammps.md) 相互作用都可以作为计算器。
- **可预期。** 名称说明代码的功能，`System` 从不原地修改，每种分析都是 `compute(system)` 的形式，每个概念只有一个名称（[术语表](reference/glossary.md)），全程使用同一套单位制（[单位与约定](reference/units.md)）。
- **稳定。** 3.0 之前不会删除任何功能；计算结果只会因修复错误而改变，并在发布说明中列明（[兼容性](about/compatibility.md)）。

## 安装 { #install }

```bash
pip install mdapy
# NVIDIA GPU（CUDA 12）的 GPU 部分：Linux x86-64 和 ARM、Windows x86-64
pip install "mdapy[cuda12]"
# AMD GPU（ROCm 6）的 GPU 部分：Linux x86-64，Instinct MI200 和 MI300 系列
pip install "mdapy[rocm6]"
```

[安装](getting-started/installation.md)页面介绍了其他安装方式、如何为其他 AMD GPU 构建 GPU 部分，以及可选依赖包。为 1.x 编写的代码在 `pip install "mdapy<2"` 之后仍可运行。

## 引用 MDAPY { #citing-mdapy }

如果 MDAPY 对你的发表成果有贡献，请引用 [Wu and Shao (2023)](reference/references.md#wu2023)，以及你所用功能的页面中要求引用的论文。[引用 MDAPY 的论文](about/citations.md)按年份列出了引用它的论文；每个版本包含的内容见[发布说明](about/release-notes.md)。

<!-- translated from 1fcdfa17c96c -->
