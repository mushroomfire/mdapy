---
hide:
  - navigation
---

# ![MDAPY](assets/mdapy-logo.png#only-light){ width="420" } ![MDAPY](assets/mdapy-logo-dark.png#only-dark){ width="420" } { .logo }

MDAPY 是做**原子尺度模拟**的 Python 程序包，搭建结构、模拟、分析和画图可以在一个脚本里完成。它原生支持**平面波密度泛函理论（DFT）**，原生支持**机器学习势（MLIP）[MIRAP](simulation/potentials/mirap.md)**，从准备训练集、训练模型一直到用它做模拟，还有自己的**分子动力学（MD）引擎**。计算支持 **GPU 和多核 CPU 加速**。

!!! note "MDAPY 2.0 是完全重写的版本"
    为 MDAPY 1.x 写的脚本需要修改，常用的调用现在怎么写，见[从 MDAPY 1.x 迁移](getting-started/from-1x.md)。改好之前，可以用 `pip install "mdapy<2"` 安装旧版，旧版的代码在 [`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x) 分支上。

## MDAPY 能做什么 { #the-parts }

<div class="grid cards overview" markdown>

-   [![三个多晶：晶粒、单独显示的晶界，以及从上方看的柱状晶粒](structures/build/images/polycrystals.png)](structures/index.md)

    **[结构](structures/index.md)**

    搭建晶体、合金、缺陷和多晶，读取八种格式的文件并写出其中五种，也可以和 ASE、OVITO、pymatgen、freud 互相转换结构。

-   [![硅的价电子密度，集中在相邻原子之间的键上](dft/images/electronic-density.png)](dft/index.md)

    **[DFT](dft/index.md)**

    用平面波方法从电子出发计算材料：能量和力，磁性与自旋轨道耦合，能带、化学键和电荷，声子，以及缺陷。

-   [![描述符分布图上的候选构型，被选中的构型远离训练集](mlip/images/selection.png)](mlip/index.md)

    **[MLIP](mlip/index.md)**

    准备训练集，训练或微调 [MIRAP](simulation/potentials/mirap.md) 模型，再检验模型在多大程度上可信。

-   [![灰色的铜晶体和沉积在上面的原子](simulation/images/deposition.png)](simulation/index.md)

    **[模拟](simulation/index.md)**

    弛豫结构、寻找势垒、做 MD 或蒙特卡洛（MC）模拟，势函数可以用 MDAPY 自己的，也可以用任意 LAMMPS 或 ASE 计算器。可以让晶体变形、受冲击、受辐照，也可以生长薄膜。

-   [![铜的声子谱，旁边是态密度](properties/images/phonons.png)](properties/index.md)

    **[性质](properties/index.md)**

    计算缺陷能量、弹性常数、声子、热导率、自由能、熔点和相图，每一项只要调用一个函数。

-   [![铜多晶：蓝色的 fcc 晶粒，以及单独显示的晶界原子](analysis/images/cna.png)](analysis/index.md)

    **[分析](analysis/index.md)**

    50 多种分析，涵盖结构、有序度、散射、缺陷和动力学。结果可以做成光线追踪的图片、视频和图表。

</div>

## 各部分怎样配合 { #how-they-fit-together }

每次计算都从两样东西开始：一个 `System`，里面是原子和盒子；一个计算器，用来算它们的能量和力。计算器可以是势函数，也可以是 DFT，换了计算器，脚本其余部分不用改。DFT 和势函数还可以配合使用：先用 DFT 给训练集标上能量和力，再用这个训练集训练势函数，训练好的势函数又是一个计算器。

<div class="mdapy-map" markdown>

<div class="map-layer" markdown>
<span class="map-tag">构建</span>

[:gem: **结构**<small>搭建 · 读取 · 转换 · 晶体、缺陷、文件</small>](structures/index.md){ .map-box }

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

[:rocket: **模拟**<small>能量最小化 · 分子动力学 · NEB</small>](simulation/index.md){ .map-box .map-core }

</div>

<div class="map-down">↓ 帧</div>

<div class="map-layer" markdown>
<span class="map-tag">结果</span>

[:triangular_ruler: **性质**<small>弹性 · 声子 · 导热 · 熔化</small>](properties/index.md){ .map-box }
[:microscope: **分析**<small>结构 · 缺陷 · 图片，也能分析任意文件</small>](analysis/index.md){ .map-box }

</div>

</div>

## 从哪里开始 { #where-to-start }

- **刚接触 MDAPY**：先看[快速导览](getting-started/quick-tour.md)，再看[教程](getting-started/learn/table.md)。教程一共八课，都很短，从搭第一个晶体讲到给晶体加载。
- **手头有轨迹要分析**，不管来自 LAMMPS、VASP 还是别的程序：看教程第 [1](getting-started/learn/table.md) 到第 [4](getting-started/learn/your-files.md) 课，然后看[分析](analysis/index.md)。
- **想做模拟**：看教程第 [5](getting-started/learn/energy.md) 到第 [8](getting-started/learn/load.md) 课，然后看[模拟](simulation/index.md)和[性质](properties/index.md)。
- **需要 DFT**，用来做训练集、弛豫或计算电子结构：从[第一个计算](dft/first.md)开始。
- **需要 MLIP**：可以直接下载现成的 [MIRAP](simulation/potentials/mirap.md) 模型，也可以用自己的数据[微调](mlip/training.md#starting-from-another-model)，或者[从头训练](mlip/training.md)。[CrCoNi](examples/crconi.md) 的例子演示了怎样用它做研究。

## 密度泛函理论 { #density-functional-theory }

如果没有合适的势函数，或者你关心的是电子，可以用 MDAPY 自带的[平面波 DFT](dft/index.md)，它需要 GPU。DFT 和势函数一样是计算器，所以可以直接用来弛豫晶胞、做 MD、计算声子或标注训练集。用同一个计算器还能计算能带等[电子结构](dft/electronic-structure.md)。凡是成熟的平面波程序也能计算的，输入相同时结果一致；其他功能用别的方法检验，见[验证](dft/verification.md)。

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

## 机器学习势 { #machine-learned-potentials }

MDAPY 主要使用的 MLIP 是 [MIRAP](simulation/potentials/mirap.md)，训练和模拟都在 MDAPY 里完成，不需要 PyTorch，也不需要别的程序。得到一个模型有三种办法：

- **用现成的。** [通用模型](https://github.com/mushroomfire/MIRAP_models)覆盖 89 种元素（H 到 Bi，Ac 到 Pu），从最快到最准有五种大小，下载就能用。
- **[微调](mlip/training.md#starting-from-another-model)。** 数据不多，或者通用模型对你的材料还不够准时，可以用自己的数据接着训练它。
- **[从头训练](mlip/training.md)。** 完全用自己的数据训练一个新模型。

微调和从头训练都调用 `train_mirap`，用 NVIDIA 或 AMD 的 GPU 都可以，耗时见[性能测试](performance/mirap-training.md)。之后可以用[主动学习](mlip/active-learning.md)自动扩充训练集，用[验证](mlip/validation.md)把模型和参考值逐项对照。

在 MD 和[性质](properties/index.md)计算里，MIRAP 模型的用法和其他势函数一样。S、M、L 三种大小的模型还可以做[蒙特卡洛（MC）交换原子](simulation/swap-monte-carlo.md)，找出合金的化学有序；磁性模型可以做[自旋-晶格（spin-lattice）MD 模拟](simulation/spin-lattice.md)。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.mlip import train_mirap
from mdapy.simulation import MolecularDynamics

# frames.xyz: 你的结构，带能量、力和维里
training = train_mirap("alloy", "frames.xyz", valid=0.1, preset="M")
print(training.errors["valid"])  # 验证集上的误差

mirap = MIRAP(training.model, device="cuda")
crystal = build_crystal("fcc", 3.6, elements="Ni", repeat=(20, 20, 20))
with MolecularDynamics(crystal, mirap, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0)
    volume = md.thermo["volume"]  # 300 K 时晶体的体积
```

## 分子动力学 { #molecular-dynamics }

MDAPY 有自己的 MD 引擎。同一个脚本可以在 CPU 上运行，也可以在[一块 GPU](simulation/gpu.md) 上或者用[多个进程](simulation/processes.md)运行；用 LAMMPS 的势函数时，还可以[放到 LAMMPS 里](simulation/in-lammps.md)运行。

这个引擎是为材料写的，不是为带键和键角的分子力场写的。模拟时可以选择[系综](simulation/ensembles.md)，[固定、推动或加热一部分原子](simulation/controls.md)，让晶体[变形](simulation/deformation.md)、做[压痕](simulation/indentation.md)，或者让[冲击波](simulation/shock.md)穿过晶体。还有一些函数会替你运行 MD，直接返回某项性质：用 [Green–Kubo](properties/green-kubo.md)、[HNEMD](properties/hnemd.md) 或 [NEMD](properties/nemd.md) 算热导率，或者算[自由能](properties/free-energy.md)和[熔点](properties/melting-point.md)。

下面的脚本先让铜在 300 K 达到平衡，再沿 x 方向拉伸：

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
    stress = md.thermo["stress"]  # 沿 x 方向拉伸时铜的应力
```

## 为什么选择 MDAPY { #why-mdapy }

- **一个包做完全程。** 从第一个结构到最后一张图，可以写在一个脚本里，用的是同一个 `System` 和同一种计算器。
- **DFT 和 MD 都是自己写的。** 两者都用 MDAPY 自己的代码实现，没有包装别的程序。MD 可以全程在 GPU 上运行，DFT 则始终在 GPU 上运行。DFT 支持磁性、自旋轨道耦合和杂化泛函。
- **MLIP 从头做到尾。** 准备训练集、训练模型、检查模型、用它做模拟，都在 MDAPY 里完成。
- **功能多。** [分析](analysis/index.md)有 50 多种，几乎所有[性质](properties/index.md)都可以用任意计算器来计算。
- **依赖少。** 只需要 [NumPy](https://numpy.org)、[polars](https://pola.rs)、[matplotlib](https://matplotlib.org)、[spglib](https://spglib.readthedocs.io) 和 [seekpath](https://seekpath.readthedocs.io)。[ASE](https://wiki.fysik.dtu.dk/ase/) 等包可装可不装，MDAPY 里也不附带第三方代码。
- **经过仔细测试。** 不需要 GPU 的代码，99 % 以上有测试覆盖。测试在 Linux、macOS 和 Windows 上把每项功能与解析结果和成熟软件对比，并检查改变线程数不会影响结果。
- **速度快。** 计算量大的部分用 C++ 编写，通过 MDAPY 自己的[并行引擎](structures/parallelism.md)用上 CPU 的所有核。实际能有多快，见[性能测试](performance/index.md)。
- **容易与其他软件配合。** 结构可以和 [ASE](structures/interop/ase.md)、[OVITO](structures/interop/ovito.md)、[pymatgen](structures/interop/pymatgen.md)、[freud](structures/interop/freud.md) 互相转换。MDAPY 能读写 LAMMPS、VASP 和 GPUMD 的文件，也能用任意 [ASE 计算器](simulation/potentials/ase-calculators.md)或 [LAMMPS](simulation/potentials/lammps.md) 相互作用来计算力。
- **用法统一。** 看名称就知道代码做什么，每个概念只有一个名称，见[术语表](reference/glossary.md)。`System` 不会被原地修改，几乎所有分析都写成 `compute(system)`，各处使用[同一套单位](reference/units.md)。
- **接口稳定。** 为某个 2.x 版本写的脚本，在之后的 2.x 版本里仍能运行，最多需要改一处 import，而且会先给出警告。计算结果只有在原来算错时才会改变，见[兼容性](about/compatibility.md)。

## 安装 { #install }

```bash
pip install mdapy
# NVIDIA GPU（CUDA 12）的 GPU 部分：Linux x86-64 和 ARM、Windows x86-64
pip install "mdapy[cuda12]"
# AMD GPU（ROCm 6）的 GPU 部分：Linux x86-64，Instinct MI200 和 MI300 系列
pip install "mdapy[rocm6]"
```

只用 CPU 的话，装第一行就够了。可选依赖、其他型号的 GPU 以及从源码构建，见[安装](getting-started/installation.md)。

## 引用 MDAPY { #citing-mdapy }

如果你发表的工作用到了 MDAPY，请引用：

> Yong-Chao Wu and Jian-Li Shao, *mdapy: A flexible and efficient analysis software for
> molecular dynamics simulations*, Computer Physics Communications **290**, 108764 (2023).
> [doi:10.1016/j.cpc.2023.108764](https://doi.org/10.1016/j.cpc.2023.108764)

如果用到了 MIRAP 模型，请同时引用：

> Y. Wu, X. Chang, T. Mäkinen, A. Esfandiarpour, T. Ala-Nissila and M. Alava, *Co-designing
> interatomic potentials with molecular dynamics shifts the accuracy–speed Pareto
> frontier*, [arXiv:2612.16718](https://arxiv.org/abs/2612.16718) (2026).

其他功能需要引用哪些论文，见该功能自己的页面。[引用 MDAPY 的论文](about/citations.md)列出了目前用到它的工作，每个版本的新内容见[发布说明](about/release-notes.md)。

<!-- translated from 42c315509163 -->
