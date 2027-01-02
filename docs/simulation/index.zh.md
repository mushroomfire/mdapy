---
hide:
  - toc
---

# 模拟

这一部分让原子动起来。你可以弛豫结构，在给定的温度和压强下跟踪原子随时间的运动，给材料加载、冲击或辐照，也可以寻找不同状态之间的路径和势垒。力由[计算器](potentials/calculators.md)计算，可以是 MDAPY 的势函数、机器学习模型、[平面波 DFT](../dft/index.md) 或 LAMMPS。

MDAPY 有自己的分子动力学（MD）引擎，它是为材料写的，适用于金属、合金、半导体等晶体，以及由原子构成的玻璃和液体。带键、键角和二面角的分子力场不是它的目标。这类体系可以用 LAMMPS 或其他程序模拟，再把轨迹拿到 MDAPY 里[分析](../analysis/index.md)。

**从这里开始：**[运行分子动力学](running.md)、[系综](ensembles.md)和[记录与帧](records.md)讲的是每次模拟都要用到的内容。该选哪种势函数，见[计算器](potentials/calculators.md)。

<div class="grid cards overview" markdown>

-   [![铜和镍的能量随晶格常数的变化](potentials/images/eam.png)](#potentials)

    **[势函数](#potentials)**

    使用 EAM、MEAM、ADP、Tersoff 等经典势函数。

-   [![用 MIRAP 模型得到的 CrCoNi 弹性常数随温度的变化](../examples/images/crconi-md.png)](#machine-learned-and-other-calculators)

    **[机器学习势与其他计算器](#machine-learned-and-other-calculators)**

    使用 MIRAP、NEP 或 PyTorch 模型，也可以让 LAMMPS、VASP 或 ASE 来计算力。

-   [![空位跳跃路径上的能量，中间越过势垒](images/neb.png)](#relaxation-paths-and-rates)

    **[弛豫、路径与速率](#relaxation-paths-and-rates)**

    弛豫结构，寻找路径、鞍点、势垒和速率。

-   [![300、900 和 1500 K 下的半个铜团簇，按结构着色](../examples/images/cluster-melting-atoms.png)](#running-molecular-dynamics)

    **[运行分子动力学](#running-molecular-dynamics)**

    选择系综，记录结果，中断之后接着算。

-   [![在两壁之间剪切的铜，剪应力随应变的变化](images/controls-shear.png)](#acting-on-a-run)

    **[在模拟中施加控制](#acting-on-a-run)**

    固定、移动、推动或加热一部分原子，或者中途改变时间步长和势函数。

-   [![铜中应力随位置和时间的变化：冲击波、它的反射和层裂](../examples/images/shock-spall-wave.png)](#loading-and-shock)

    **[加载与冲击](#loading-and-shock)**

    对晶体做拉伸、剪切或压痕，或者用三种方法之一模拟冲击。

-   [![灰色的铜晶体和沉积在上面的原子](images/deposition.png)](#films-and-radiation)

    **[薄膜与辐照](#films-and-radiation)**

    让原子落到表面上，跟踪快原子和被它们加热的电子，或者计算辐照损伤多年里的发展。

-   [![由路径积分得到的五种同位素组成的氢化锂的晶格常数](../examples/images/lih-isotopes.png)](#spins-and-quantum-nuclei)

    **[自旋与量子原子核](#spins-and-quantum-nuclei)**

    让磁矩和原子一起运动，或者把轻原子当作量子粒子处理。

-   [![合金的化学有序度随温度的变化，升温与降温](images/swap-monte-carlo.png)](#monte-carlo)

    **[蒙特卡洛](#monte-carlo)**

    找出合金的化学有序，在很长的时间里跟踪很少发生的事件，或者对有多个状态的小体系采样。

</div>

## 势函数 { #potentials }

下面这些势函数都可以在 CPU 上计算，加上 `device="cuda"` 就在 GPU 上计算。

<div class="features" markdown>

- **[计算器](potentials/calculators.md)** 该选哪种势函数，以及所有计算器共有的调用方法。`compute`
- **[EAM](potentials/eam.md)** 用于金属和合金，参数来自 LAMMPS 文件或 Zhou 的表。`EAM`、`EAM.zhou`
- **[MEAM](potentials/meam.md)** 用于金属、共价晶体及其合金，读取 LAMMPS 的文件。`MEAM`
- **[ADP](potentials/adp.md)** 在 EAM 上增加偶极和四极项，用于有方向性的化学键。`ADP`
- **[Tersoff](potentials/tersoff.md)** 用于硅、碳和其他共价晶体。`Tersoff`
- **[Stillinger–Weber](potentials/stillinger-weber.md)** 用于硅和其他共价晶体。`StillingerWeber`
- **[对势与 ZBL](potentials/pair-potentials.md)** 用于稀有气体和简单模型，以及原子靠得很近时的排斥。`LennardJones`、`Morse`、`ZBL`
- **[叠加势](potentials/overlay.md)** 把几个计算器加在一起，例如某个势函数加上 ZBL。`Overlay`
- **[DFT-D3 色散修正](potentials/d3.md)** 给模型或 DFT 加上范德华力。`D3`

</div>

## 机器学习势与其他计算器 { #machine-learned-and-other-calculators }

<div class="features" markdown>

- **[MIRAP](potentials/mirap.md)** MDAPY 主要使用的机器学习势，可以用覆盖 89 种元素的通用模型，也可以用你自己的数据训练的模型。`MIRAP` · *CPU · GPU*
- **[NEP](potentials/nep.md)** 运行 GPUMD 的神经演化势，读取 `nep.txt`。`NEP` · *CPU · GPU*
- **[PyTorch 模型](potentials/torch.md)** 运行任意 PyTorch 模型，可以是编译好的包，也可以是模块。`Torch` · *CPU · 力在 GPU 上*
- **[LAMMPS 计算器](potentials/lammps.md)** 使用 LAMMPS 的任意相互作用。`LAMMPS` · *LAMMPS*
- **[VASP 计算器](potentials/vasp.md)** 每次计算都运行一次 VASP。`VASP`
- **[ASE 计算器](potentials/ase-calculators.md)** 在 MDAPY 里用 ASE 的计算器，或者在 ASE 里用 MDAPY 的计算器。`from_ase_calculator`、`to_ase_calculator`
- **[编写计算器](potentials/writing.md)** 把自己的模型写成一个类，并检查它是否正确。`Calculator`、`check_calculator`
- **[DFT 计算器](../dft/dft.md)** 在 DFT 部分：用平面波方法从电子出发计算力。`DFT` · *GPU*

</div>

## 弛豫、路径与速率 { #relaxation-paths-and-rates }

<div class="features" markdown>

- **[能量最小化](minimize.md)** 把原子弛豫到最近的能量极小值，需要时盒子也一起弛豫。`minimize` · *CPU · 力在 GPU 上*
- **[最小能量路径](neb.md)** 用微动弹性带（NEB）方法寻找两个状态之间的路径和势垒。`neb` · *CPU · 力在 GPU 上*
- **[从单个状态寻找鞍点](dimer.md)** 不知道末态时，用二聚体方法寻找鞍点。`dimer` · *CPU · 力在 GPU 上*
- **[由过渡态理论计算速率](transition-rates.md)** 由势垒和原子的振动计算事件多久发生一次。`vineyard_rate`

</div>

## 运行分子动力学 { #running-molecular-dynamics }

<div class="features" markdown>

- **[运行分子动力学](running.md)** 开始一次模拟，设置初始速度，或者让一个原子获得很高的动能。`MolecularDynamics`、`velocities`、`set_pka` · *CPU · GPU · LAMMPS*
- **[系综](ensembles.md)** 保持能量、温度或压强不变。`ensemble="nve"`、`"nvt"`、`"npt"`、`"nph"` · *CPU · GPU · LAMMPS*
- **[记录与帧](records.md)** 以表格或日志的形式得到热力学状态，把原子留在内存里或写入文件。`thermo`、`save_every`、`iterate` · *CPU · GPU · LAMMPS*
- **[续算文件](restart.md)** 模拟中断之后接着算。`restart`、`load`、`resume` · *CPU · GPU*

</div>

## 在哪里运行 { #where-it-runs }

<div class="features" markdown>

- **[在 GPU 上](gpu.md)** 用一块显卡模拟几十万到几百万个原子。`device="cuda"`
- **[在多个进程上](processes.md)** 用 MPI 把大体系分给多个进程。`mpirun` · *CPU · GPU · LAMMPS*
- **[在 LAMMPS 中](in-lammps.md)** 用同样的调用和 LAMMPS 的任意势函数，由 LAMMPS 移动原子。`LAMMPS`

</div>

### 各功能在哪里运行 { #what-it-can-do }

每行末尾的斜体词说明这项功能在哪里运行：

- *GPU*：势函数在 GPU 上时，整个模拟都在 GPU 上运行。这需要 MDAPY 的 GPU 部分，见[安装](../getting-started/installation.md)。
- *力在 GPU 上*：计算器可以在 GPU 上计算力，原子由 CPU 移动。
- *LAMMPS*：使用 [LAMMPS 计算器](potentials/lammps.md)时，模拟在 LAMMPS 中运行。没有写 LAMMPS 的功能只能在 MDAPY 中运行。

更多说明见各功能的页面，例如它能不能在多个进程上运行。

## 在模拟中施加控制 { #acting-on-a-run }

<div class="features" markdown>

- **[原子组与控制项](controls.md)** 固定、移动或推动一组原子，或者让它们保持某个温度。`Hold`、`Move`、`AddForce`、`Langevin` · *CPU · GPU · LAMMPS*
- **[自适应时间步长](adaptive-timestep.md)** 原子运动很快时，用更小的时间步长。`AdaptiveTimestep` · *CPU · GPU · LAMMPS*
- **[势函数之间的切换](switching.md)** 在模拟过程中，把一个势函数逐渐变成另一个。`Switch` · *CPU · GPU*
- **[由实测散射数据得到结构](structure-refinement.md)** 为玻璃或液体找出既符合实测 S(q) 或 G(r)、能量又低的结构。`refine_structure`、`MeasuredScattering` · *CPU · GPU*

</div>

## 加载与冲击 { #loading-and-shock }

<div class="features" markdown>

- **[变形](deformation.md)** 拉伸、压缩或剪切盒子。`Deform` · *CPU · GPU · LAMMPS*
- **[压痕](indentation.md)** 把球、圆柱或平面压入材料。`Indenter` · *CPU · GPU · LAMMPS*
- **[选择冲击方法](shock.md)** 比较下面三种方法，看各自能得到什么、计算量有多大。
- **[壁面](walls.md)** 用活塞产生冲击波，或者用静止的壁面反射原子。`Wall` · *CPU · GPU · LAMMPS*
- **[Hugoniostat](hugoniostat.md)** 不模拟波阵面，直接得到冲击 Hugoniot 曲线上的状态。`ensemble="nphug"` · *CPU · GPU · LAMMPS*
- **[多尺度冲击技术](msst.md)** 跟踪定常冲击波后方的材料随时间的变化。`ensemble="msst"` · *CPU · GPU · LAMMPS*

</div>

## 薄膜与辐照 { #films-and-radiation }

<div class="features" markdown>

- **[沉积](deposition.md)** 让原子落到表面上，用于薄膜生长、溅射和离子注入。`Deposit` · *CPU · GPU*
- **[电子阻止](electronic-stopping.md)** 考虑电子的摩擦，让快原子减速。`ElectronicStopping` · *CPU · GPU · LAMMPS*
- **[双温模型](two-temperature.md)** 让电子有自己的温度，用于激光或级联碰撞加热的金属。`TwoTemperature` · *CPU · GPU · LAMMPS*
- **[团簇动力学](cluster-dynamics.md)** 计算辐照产生的空洞和位错环在几小时到几年里怎样长大，不用原子模型。`cluster_dynamics` · *CPU*

</div>

## 自旋与量子原子核 { #spins-and-quantum-nuclei }

<div class="features" markdown>

- **[自旋-晶格 MD](spin-lattice.md)** 做自旋-晶格（spin-lattice）MD 模拟，磁矩和原子一起运动，通过交换相互作用耦合。`SpinHamiltonian`、`SpinLangevin` · *CPU · GPU*
- **[路径积分](pimd.md)** 把轻原子或低温下的晶体当作量子粒子处理。`beads` · *CPU · 力在 GPU 上*

</div>

## 蒙特卡洛 { #monte-carlo }

<div class="features" markdown>

- **[蒙特卡洛概览](monte-carlo.md)** 哪个函数回答哪类问题，哪种方法能给出时间。
- **[蒙特卡洛交换原子](swap-monte-carlo.md)** 用蒙特卡洛（MC）交换原子，找出合金的化学有序，支持 EAM、NEP 和 MIRAP 势函数，可以单独做，也可以在 MD 中做。`swap_monte_carlo`、`SwapAtoms` · *CPU · GPU*
- **[蒙特卡洛改变元素](semi-grand-monte-carlo.md)** 给定化学势，让组分自己达到平衡，可以单独做，也可以在 MD 中做；还可以固定原子分数，测量那里的化学势。`semi_grand_monte_carlo`、`ChangeElements` · *CPU · GPU*
- **[自旋蒙特卡洛](spin-monte-carlo.md)** 从交换相互作用计算磁体的磁化强度、磁化率和居里温度，以及某一温度下的磁各向异性。`spin_monte_carlo` · *CPU · GPU*
- **[巨正则蒙特卡洛](grand-canonical-monte-carlo.md)** 在给定的化学势下（例如气体的化学势），让一种元素的原子出现和消失，基体可以是刚性的，也可以在 MD 中运动。`grand_canonical_monte_carlo`、`ExchangeAtoms` · *CPU · GPU*
- **[力偏置蒙特卡洛](force-bias.md)** 用偏向受力方向的随机移动，让结构在某个温度下弛豫、混合，可以单独做，也可以在 MD 中做。`force_bias_monte_carlo`、`ForceBias` · *CPU · GPU*
- **[动力学蒙特卡洛](kinetic-monte-carlo.md)** 找出从一个状态出发会发生哪些事件，再一个状态接一个状态地走下去，模拟很长的时间。`find_events`、`kinetic_monte_carlo` · *CPU · 力在 GPU 上*
- **[空位的动力学蒙特卡洛](vacancy-monte-carlo.md)** 在晶格上模拟数十亿次跳跃，看合金怎样有序化、析出相怎样长大，势垒由势函数拟合得到。`fit_vacancy_jumps`、`vacancy_monte_carlo` · *CPU*
- **[副本交换（并行回火）](parallel-tempering.md)** 小体系的各个状态之间有势垒时，同时在许多温度下模拟来采样。`ParallelTempering` · *CPU · GPU*

</div>

## 一次分子动力学模拟 { #a-run-of-molecular-dynamics }

下图画出了 MD 模拟的各个部分怎样连在一起：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    S["<b>System</b><br/>搭建、读入，或上一次模拟结束时的体系"] --> MD
    P["<b>计算器</b><br/>EAM · Tersoff · MIRAP · DFT · LAMMPS"] --> MD
    MD["<b>MolecularDynamics</b><br/>体系、计算器、时间步长"]
    subgraph E ["三种都可以用 mpirun 在多个进程上运行"]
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
    R["<b>md.run</b>(steps, …)，一次或多次：先平衡，再加载<br/><i>ensemble</i>：nve · nvt · npt · nph · nphug · msst<br/><i>controls</i>：Hold · Move · AddForce · Langevin · Deform<br/>Indenter · Wall · AdaptiveTimestep · Switch · ElectronicStopping<br/>TwoTemperature · SpinLangevin · SwapAtoms · ChangeElements<br/>ExchangeAtoms · ForceBias · Deposit<br/><i>记录</i>：thermo · 帧 · log · restart"]
    R --> T["<b>md.thermo</b><br/>热力学状态表"]
    R --> F["<b>md.frames · md.system</b><br/>原子"]
    R --> L["<b>文件</b><br/>log · restart"]
    T --> Pr["性质"]
    F --> A["分析与图片"]
```

用原子、计算器和时间步长创建一个 `MolecularDynamics`。模拟在哪里运行由计算器决定，见[在哪里运行](running.md#where-it-runs)。之后每调用一次 `run`，就在某个[系综](ensembles.md)下模拟若干步。这期间，[控制项](controls.md)可以作用在一组原子、盒子、时间步长或势函数上，MDAPY 会[记录](records.md)结果。做一项完整的研究，就是对同一个对象多次调用 `run`。

下面的脚本先让铜晶体在 300 K、零压下达到平衡，再沿 x 方向拉伸：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
copper = EAM.zhou(["Cu"])  # EAM.zhou(["Cu"], device="cuda") 在 GPU 上运行

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0)  # 一段模拟、一个系综
    md.run(2500, ensemble="nvt", temperature=300, controls=[Deform(xx=0.02)])
    thermo = md.thermo  # 两段模拟的每条记录一行
    stretched = md.system  # 结束时的原子
```

## 由分子动力学计算的性质 { #properties-from-molecular-dynamics }

有些函数会替你运行 MD，调用一次就返回一项性质。它们属于[性质](../properties/index.md)部分，各自的页面说明在哪里运行：

- 热导率，用 [Green–Kubo](../properties/green-kubo.md)、[HNEMD](../properties/hnemd.md) 或 [NEMD](../properties/nemd.md) 计算；
- [液体的粘度](../properties/viscosity.md)；
- [自由能](../properties/free-energy.md)、[熔点](../properties/melting-point.md)、[二元相图](../properties/phase-diagram.md)和[压强–温度相图](../properties/pressure-temperature.md)；
- [由分子动力学计算弹性常数](../properties/md-elastic.md)、[有限温度下的声子](../properties/thermal-phonons.md)和[有限温度下的层错](../properties/stacking-fault-temperature.md)。

## 输出结果 { #what-comes-out }

`md.thermo` 是一张 polars 表，每次记录占一行。`md.frames`、`md.iterate` 和 `md.system` 返回 `System` 对象，和从文件读入的结构一样，可以用于所有[分析](../analysis/index.md)和[画图](../analysis/visualization/rendering.md)。有三个例子演示了完整的研究：[铜团簇熔化](../examples/cluster-melting.md)、[钨和 MoNbTaVW 的辐照损伤](../examples/radiation-cascade.md)以及[铜的冲击与层裂](../examples/shock.md)。

<!-- translated from 71e47a9fc071 -->
