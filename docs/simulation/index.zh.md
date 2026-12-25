---
hide:
  - toc
---

# 模拟

这一部分让原子运动起来：弛豫原子，在给定温度和压强下、在载荷下、在冲击或级联碰撞中跟踪它们随时间的演化，并寻找不同状态之间的路径和势垒。力来自[计算器](potentials/calculators.md)：MDAPY 的势函数、机器学习模型、[平面波 DFT](../dft/index.md) 或 LAMMPS。

引擎是 MDAPY 自己的，面向材料编写：金属、合金、半导体和其他晶体，以及原子构成的玻璃和液体。带键、键角和二面角的分子力场不是它的目标；那类问题请运行 LAMMPS 或其他程序，再把轨迹交给[分析](../analysis/index.md)。

**从这里开始：**[运行分子动力学](running.md)、[系综](ensembles.md)和[记录与帧](records.md)涵盖每次运行都需要的内容。[计算器](potentials/calculators.md)说明该选哪种势函数。

<div class="grid cards overview" markdown>

-   [![铜和镍的能量随晶格参数的变化](potentials/images/eam.png)](#potentials)

    **[势函数](#potentials)**

    EAM、MEAM、ADP、Tersoff 等，在 CPU 和 GPU 上。

-   [![用 MIRAP 模型得到的 CrCoNi 弹性常数随温度的变化](../examples/images/crconi-md.png)](#machine-learned-and-other-calculators)

    **[机器学习势与其他计算器](#machine-learned-and-other-calculators)**

    MIRAP、NEP、PyTorch 模型，以及 LAMMPS、VASP 和 ASE。

-   [![空位跳跃路径上的能量，越过势垒](images/neb.png)](#relaxation-paths-and-rates)

    **[弛豫、路径与速率](#relaxation-paths-and-rates)**

    极小值、势垒、鞍点，以及长时间尺度上的事件。

-   [![300、900 和 1500 K 下半个铜团簇，按结构着色](../examples/images/cluster-melting-atoms.png)](#running-molecular-dynamics)

    **[运行分子动力学](#running-molecular-dynamics)**

    系综、记录和续算，在 CPU、GPU 或 LAMMPS 中。

-   [![两壁之间剪切的铜的剪应力随应变变化](images/controls-shear.png)](#acting-on-a-run)

    **[对运行施加控制](#acting-on-a-run)**

    固定、移动、推动或加热原子组；时间步长；势函数。

-   [![铜中应力随位置和时间的变化：冲击波、它的反射和层裂](../examples/images/shock-spall-wave.png)](#loading-and-shock)

    **[加载与冲击](#loading-and-shock)**

    拉伸、剪切、压痕，以及三种冲击方法。

-   [![灰色的铜晶体和到达其上的原子](images/deposition.png)](#films-and-radiation)

    **[薄膜与辐照](#films-and-radiation)**

    到达表面的原子，以及电子海中的快原子。

-   [![由路径积分得到的五种同位素组成的氢化锂的晶格参数](../examples/images/lih-isotopes.png)](#spins-and-quantum-nuclei)

    **[自旋与量子原子核](#spins-and-quantum-nuclei)**

    随原子运动的磁矩，以及作为量子粒子的轻原子。

-   [![合金的化学有序度随温度的变化，升温与降温](images/swap-monte-carlo.png)](#sampling-equilibrium)

    **[平衡态采样](#sampling-equilibrium)**

    用原子交换得到合金的有序度，以及有势垒的小体系。

</div>

## 势函数 { #potentials }

下面每一种都可以在 CPU 上运行，设置 `device="cuda"` 后可以在 GPU 上运行。

<div class="features" markdown>

- **[计算器](potentials/calculators.md)** 该选哪一个，以及它们共有的调用。`compute`
- **[EAM](potentials/eam.md)** 金属和合金，来自 LAMMPS 文件或按 Zhou 的参数表。`EAM`、`EAM.zhou`
- **[MEAM](potentials/meam.md)** 金属、共价晶体及其合金，来自 LAMMPS 的文件。`MEAM`
- **[ADP](potentials/adp.md)** 带偶极和四极项的 EAM，用于有方向性的键。`ADP`
- **[Tersoff](potentials/tersoff.md)** 硅、碳和其他共价晶体。`Tersoff`
- **[Stillinger–Weber](potentials/stillinger-weber.md)** 硅和其他共价晶体。`StillingerWeber`
- **[对势与 ZBL](potentials/pair-potentials.md)** 稀有气体、简单模型，以及近距离原子的排斥。`LennardJones`、`Morse`、`ZBL`
- **[叠加势](potentials/overlay.md)** 多个计算器之和，例如某个势函数加 ZBL。`Overlay`
- **[DFT-D3 色散修正](potentials/d3.md)** 给模型或 DFT 加上范德华力。`D3`

</div>

## 机器学习势与其他计算器 { #machine-learned-and-other-calculators }

<div class="features" markdown>

- **[MIRAP](potentials/mirap.md)** 89 种元素的通用模型，或用你的数据训练的模型；MDAPY 主要的机器学习势。`MIRAP` · *CPU · GPU*
- **[NEP](potentials/nep.md)** GPUMD 的神经演化势，从 `nep.txt` 读取。`NEP` · *CPU · GPU*
- **[PyTorch 模型](potentials/torch.md)** 任意模型，可以是编译好的包或模块。`Torch` · *CPU · 力在 GPU 上*
- **[LAMMPS 计算器](potentials/lammps.md)** LAMMPS 的任意相互作用。`LAMMPS` · *LAMMPS*
- **[VASP 计算器](potentials/vasp.md)** 每次计算都运行一次 VASP。`VASP`
- **[ASE 计算器](potentials/ase-calculators.md)** 在 MDAPY 中使用 ASE 的计算器，以及在 ASE 中使用 MDAPY 的。`from_ase_calculator`、`to_ase_calculator`
- **[编写计算器](potentials/writing.md)** 把自己的模型写成类，并对它做检查。`Calculator`、`check_calculator`
- **[DFT 计算器](../dft/dft.md)** 见 DFT 部分：用平面波求解电子。`DFT` · *GPU*

</div>

## 弛豫、路径与速率 { #relaxation-paths-and-rates }

<div class="features" markdown>

- **[能量最小化](minimize.md)** 把原子（以及需要时的盒子）弛豫到最近的极小值。`minimize` · *CPU · 力在 GPU 上*
- **[最小能量路径](neb.md)** 用微动弹性带（NEB）得到两个状态之间的路径和势垒。`neb` · *CPU · 力在 GPU 上*
- **[从单个状态寻找鞍点](dimer.md)** 用二聚体方法，无需末态。`dimer` · *CPU · 力在 GPU 上*
- **[由过渡态理论计算速率](transition-rates.md)** 由事件的势垒和振动计算。`vineyard_rate`
- **[动力学蒙特卡洛](kinetic-monte-carlo.md)** 找出从一个状态出发的事件，并在长时间尺度上从一个状态走到下一个。`find_events`、`kinetic_monte_carlo` · *CPU · 力在 GPU 上*

</div>

## 运行分子动力学 { #running-molecular-dynamics }

<div class="features" markdown>

- **[运行分子动力学](running.md)** 一次运行的对象、初始速度、初级离位原子。`MolecularDynamics`、`velocities`、`set_pka` · *CPU · GPU · LAMMPS*
- **[系综](ensembles.md)** 恒定能量、温度或压强，及其恒温器和恒压器。`ensemble="nve"`、`"nvt"`、`"npt"`、`"nph"` · *CPU · GPU · LAMMPS*
- **[记录与帧](records.md)** 以表格和日志记录状态，保存或流式输出原子。`thermo`、`save_every`、`iterate` · *CPU · GPU · LAMMPS*
- **[续算文件](restart.md)** 崩溃后继续运行。`restart`、`load`、`resume` · *CPU · GPU*

</div>

## 运行位置 { #where-it-runs }

<div class="features" markdown>

- **[在 GPU 上](gpu.md)** 单张显卡上数十万到数百万原子。`device="cuda"`
- **[在多个进程上](processes.md)** 大体系由 MPI 分担。`mpirun` · *CPU · GPU · LAMMPS*
- **[在 LAMMPS 中](in-lammps.md)** 同样的调用，时间步由 LAMMPS 推进，可使用它的任意势函数。`LAMMPS`

</div>

### 各功能在哪里运行 { #what-it-can-do }

每行后面的斜体词说明它在哪里运行。*GPU*：把势函数放到 GPU 上时，整个运行都在 NVIDIA 或 AMD GPU 上，这需要 MDAPY 的 GPU 部分（见[安装](../getting-started/installation.md)）。*力在 GPU 上*：计算器在 GPU 上计算，时间步在 CPU 上推进。*LAMMPS*：使用 [LAMMPS 计算器](potentials/lammps.md)时运行在 LAMMPS 中进行；没有标明它的功能只能在 MDAPY 中运行。各功能的页面给出更多说明，例如哪些运行可以分布到多个进程。

## 对运行施加控制 { #acting-on-a-run }

<div class="features" markdown>

- **[原子组与控制项](controls.md)** 固定、移动或推动一个原子组，或让它保持某温度。`Hold`、`Move`、`AddForce`、`Langevin` · *CPU · GPU · LAMMPS*
- **[自适应时间步长](adaptive-timestep.md)** 原子运动快时用更小的步长。`AdaptiveTimestep` · *CPU · GPU · LAMMPS*
- **[势函数之间的切换](switching.md)** 运行中把一个势函数过渡为另一个。`Switch` · *CPU · GPU*

</div>

## 加载与冲击 { #loading-and-shock }

<div class="features" markdown>

- **[变形](deformation.md)** 拉伸、压缩或剪切盒子。`Deform` · *CPU · GPU · LAMMPS*
- **[压痕](indentation.md)** 把球、圆柱或平面压入原子中。`Indenter` · *CPU · GPU · LAMMPS*
- **[选择冲击方法](shock.md)** 比较下面三种方法：各自给出什么、代价如何。
- **[壁面](walls.md)** 驱动冲击波的活塞，或反射原子的静止壁面。`Wall` · *CPU · GPU · LAMMPS*
- **[Hugoniostat](hugoniostat.md)** 冲击 Hugoniot 曲线上的状态，不含波阵面。`ensemble="nphug"` · *CPU · GPU · LAMMPS*
- **[多尺度冲击技术](msst.md)** 定常冲击波后方的物质随时间的演化。`ensemble="msst"` · *CPU · GPU · LAMMPS*

</div>

## 薄膜与辐照 { #films-and-radiation }

<div class="features" markdown>

- **[沉积](deposition.md)** 到达表面的原子：薄膜、溅射、离子注入。`Deposit` · *CPU · GPU*
- **[电子阻止](electronic-stopping.md)** 快原子被电子的摩擦减速。`ElectronicStopping` · *CPU · GPU · LAMMPS*
- **[双温模型](two-temperature.md)** 电子拥有独立的温度，由激光或级联碰撞加热。`TwoTemperature` · *CPU · GPU · LAMMPS*

</div>

## 自旋与量子原子核 { #spins-and-quantum-nuclei }

<div class="features" markdown>

- **[自旋-晶格动力学](spin-lattice.md)** 随原子运动、由交换作用耦合的磁矩。`SpinHamiltonian`、`SpinLangevin` · *CPU · GPU*
- **[路径积分](pimd.md)** 把轻原子和低温晶体作为量子粒子处理。`beads` · *CPU · 力在 GPU 上*

</div>

## 平衡态采样 { #sampling-equilibrium }

<div class="features" markdown>

- **[原子交换蒙特卡洛](swap-monte-carlo.md)** 用 EAM、NEP 或 MIRAP 势函数得到合金的有序度，单独进行或在分子动力学过程中进行。`swap_monte_carlo`、`SwapAtoms` · *CPU · GPU*
- **[副本交换（并行回火）](parallel-tempering.md)** 状态之间有势垒的小体系，同时在多个温度下模拟。`ParallelTempering` · *CPU · GPU*

</div>

## 一次分子动力学运行 { #a-run-of-molecular-dynamics }

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    S["<b>System</b><br/>构建、读入，或上一次运行的结束状态"] --> MD
    P["<b>计算器</b><br/>EAM · Tersoff · MIRAP · DFT · LAMMPS"] --> MD
    MD["<b>MolecularDynamics</b><br/>体系、计算器、时间步长"]
    subgraph E ["每种也可以用 mpirun 在多个进程上运行"]
        WL["在 LAMMPS 中"]
        WG["MDAPY 在 GPU 上"]
        WC["MDAPY 在 CPU 上"]
    end
    MD -- "LAMMPS 计算器" --> WL
    MD -- "device='cuda'" --> WG
    MD -- "其他情况" --> WC
    WL --> R
    WG --> R
    WC --> R
    R["<b>md.run</b>(steps, …)，一次或多次：先平衡，再加载<br/><i>ensemble</i>：nve · nvt · npt · nph · nphug · msst<br/><i>controls</i>：Hold · Move · AddForce · Langevin · Deform<br/>Indenter · Wall · AdaptiveTimestep · Switch · ElectronicStopping<br/>TwoTemperature · SpinLangevin · SwapAtoms · Deposit<br/><i>记录</i>：thermo · 帧 · log · restart"]
    R --> T["<b>md.thermo</b><br/>状态表"]
    R --> F["<b>md.frames · md.system</b><br/>原子"]
    R --> L["<b>文件</b><br/>log · restart"]
    T --> Pr["性质"]
    F --> A["分析与图片"]
```

`MolecularDynamics` 持有原子、计算器和时间步长。计算器决定时间步在哪里推进：使用 [LAMMPS 计算器](potentials/lammps.md)时[在 LAMMPS 中](in-lammps.md)推进；势函数用 `device="cuda"` 放到 GPU 上时在 [GPU](gpu.md) 上推进；否则在 CPU 上推进，并可用 [`mpirun`](processes.md) 分布到多个进程。每次 `run` 在某个[系综](ensembles.md)中积分若干步；[控制项](controls.md)在运行期间作用于原子组、盒子、时间步长或势函数；运行给出的结果会被[记录](records.md)下来。一项研究就是在同一个对象上进行的一系列运行。

下面先让铜晶体在零压下达到 300 K，然后沿 x 方向拉伸：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
copper = EAM.zhou(["Cu"])  # EAM.zhou(["Cu"], device="cuda") 在 GPU 上运行

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0)  # 一次运行、一个系综
    md.run(2500, ensemble="nvt", temperature=300, controls=[Deform(xx=0.02)])
    thermo = md.thermo  # 两次运行的每条记录一行
    stretched = md.system  # 结束时的原子
```

## 由分子动力学得到的性质 { #properties-from-molecular-dynamics }

这些计算自己运行动力学，每项一次调用，归属于[性质](../properties/index.md)部分；各自的页面说明它们在哪里运行。

- 热导率：[Green–Kubo](../properties/green-kubo.md)、[HNEMD](../properties/hnemd.md) 和 [NEMD](../properties/nemd.md)。
- [自由能](../properties/free-energy.md)、[熔点](../properties/melting-point.md)、[二元相图](../properties/phase-diagram.md)和[压强–温度相图](../properties/pressure-temperature.md)。
- [由分子动力学计算弹性常数](../properties/md-elastic.md)、[有限温度下的声子](../properties/thermal-phonons.md)和[有限温度下的层错](../properties/stacking-fault-temperature.md)。

## 输出结果 { #what-comes-out }

`md.thermo` 是一个 polars 表，每条记录一行；`md.frames`、`md.iterate` 和 `md.system` 给出 `System` 对象，它们像从文件读入的结构一样，可以交给任何[分析](../analysis/index.md)和[图片](../analysis/visualization/rendering.md)功能。示例以这种方式完整演示了若干研究：[铜团簇的熔化](../examples/cluster-melting.md)、[钨与 MoNbTaVW 的辐照损伤](../examples/radiation-cascade.md)和[铜中的冲击与层裂](../examples/shock.md)。

<!-- translated from 33fa63f0cb30 -->
