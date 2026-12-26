<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/mdapy-logo-dark.png">
    <img alt="MDAPY" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/mdapy-logo.png" width="420">
  </picture>
</p>

<p align="center">
  <b>原子尺度模拟的一体化 Python 工具包。</b>
</p>

<p align="center">
  <a href="https://github.com/mushroomfire/mdapy/blob/master/README.md">English</a> · 简体中文
</p>

<p align="center">
  <a href="https://github.com/mushroomfire/mdapy/actions/workflows/tests.yml"><img alt="测试" src="https://github.com/mushroomfire/mdapy/actions/workflows/tests.yml/badge.svg?branch=master"></a>
  <a href="https://codecov.io/gh/mushroomfire/mdapy"><img alt="覆盖率" src="https://codecov.io/gh/mushroomfire/mdapy/branch/master/graph/badge.svg"></a>
  <a href="https://pypi.org/project/mdapy/"><img alt="PyPI 版本" src="https://img.shields.io/pypi/v/mdapy"></a>
  <a href="https://pypi.org/project/mdapy/"><img alt="PyPI 下载量" src="https://img.shields.io/pypi/dm/mdapy"></a>
  <img alt="Python 3.11 或更新版本" src="https://img.shields.io/badge/python-3.11%2B-3776AB">
  <img alt="Linux、macOS、Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-555555">
  <a href="https://github.com/mushroomfire/mdapy/blob/master/LICENSE"><img alt="许可证：MPL-2.0" src="https://img.shields.io/badge/license-MPL--2.0-555555"></a>
  <a href="https://doi.org/10.1016/j.cpc.2023.108764"><img alt="论文：Comput. Phys. Commun. 290, 108764" src="https://img.shields.io/badge/paper-CPC%202023-555555"></a>
</p>

<p align="center">
  <a href="https://mushroomfire.github.io/mdapy/zh/">文档</a> ·
  <a href="https://mushroomfire.github.io/mdapy/zh/getting-started/quick-tour/">快速导览</a> ·
  <a href="https://mushroomfire.github.io/mdapy/zh/getting-started/learn/table/">教程</a> ·
  <a href="https://mushroomfire.github.io/mdapy/zh/examples/">示例</a> ·
  <a href="#-安装">安装</a> ·
  <a href="#-引用-mdapy">引用</a>
</p>

MDAPY 是做**原子尺度模拟**的 Python 程序包，搭建结构、模拟、分析和画图可以在一个脚本里完成。它原生支持**平面波密度泛函理论（DFT）**，原生支持**机器学习势（MLIP）[MIRAP](https://mushroomfire.github.io/mdapy/zh/simulation/potentials/mirap/)**，从准备训练集、训练模型一直到用它做模拟，还有自己的**分子动力学（MD）引擎**。计算支持 **GPU 和多核 CPU 加速**。MDAPY 只依赖 NumPy、polars、matplotlib、spglib 和 seekpath。

<table>
<tr>
<td align="center" width="25%"><a href="https://mushroomfire.github.io/mdapy/zh/examples/shock/"><img alt="冲击与层裂" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/shock.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/examples/shock/"><b>冲击与层裂</b></a></td>
<td align="center" width="25%"><a href="https://mushroomfire.github.io/mdapy/zh/dft/unfolding/"><img alt="DFT 计算的能带" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/unfolded.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/dft/unfolding/"><b>DFT 计算的能带</b></a></td>
<td align="center" width="25%"><a href="https://mushroomfire.github.io/mdapy/zh/examples/crconi/"><img alt="MIRAP 与 DFT 对比" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/crconi.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/examples/crconi/"><b>MIRAP 与 DFT 对比</b></a></td>
<td align="center" width="25%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/dislocations/"><img alt="位错" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/dislocations.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/dislocations/"><b>位错</b></a></td>
</tr>
</table>

> **MDAPY 2.0 完全重写，与 MDAPY 1.x 不兼容。**
> [从 MDAPY 1.x 迁移](https://mushroomfire.github.io/mdapy/zh/getting-started/from-1x/) 给出了每个常用调用在 2.0 中的写法；1.x 的代码保留在分支 [`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x) 上。

## 💡 为什么选择 MDAPY

- **一体化。** 从第一个结构，到模拟和分析，再到最后一张图片，只用同一个 `System` 和同一套计算器接口。
- **自带分子动力学和 DFT。** 两者都是在 MDAPY 中编写的，而不是对其他程序的封装：分子动力学可以在 CPU、NVIDIA 和 AMD GPU 以及多个进程上运行；平面波 DFT 全程在 NVIDIA 和 AMD GPU 上运行，支持磁性、自旋轨道耦合和杂化泛函。
- **端到端的机器学习势。** MIRAP 是原生支持的：MDAPY 在 GPU 上训练模型，不依赖 PyTorch。训练好的模型可以直接用于自带的分子动力学，在 CPU 或 GPU 上运行；训练集的生成、标注和检查也都能完成。
- **功能丰富。** 超过 50 种分析；缺陷能量、弹性常数、声子、热导率、自由能、熔点和相图；从 EAM 到 MIRAP 的势函数。每项功能只需一次调用，几乎所有性质计算都可以使用任意计算器。
- **轻量。** 只依赖 NumPy、polars、matplotlib、spglib 和 seekpath，不携带任何第三方代码。
- **可靠。** 不需要 GPU 的代码，99 % 以上有测试覆盖；测试将每项功能与解析结果和成熟软件进行比较，并在 Linux、macOS 和 Windows 上运行。
- **快速。** 计算量大的部分用 C++ 在自带的并行引擎上运行，分子动力学和 DFT 全程在 GPU 上运行（[性能测试](https://mushroomfire.github.io/mdapy/zh/performance/)）。
- **互操作。** 原子体系可以与 [ASE](https://wiki.fysik.dtu.dk/ase/)、[OVITO](https://www.ovito.org)、[pymatgen](https://pymatgen.org) 和 [freud](https://freud.readthedocs.io) 相互转换；任何 ASE 计算器或 [LAMMPS](https://www.lammps.org) 相互作用都可以作为计算器。
- **可预期且稳定。** 名称说明代码的功能，`System` 从不原地修改，全程使用同一套单位制。为某个 2.x 版本写的脚本在之后的 2.x 版本里仍能运行，最多需要改一处 import，而且会先给出警告（[兼容性](https://mushroomfire.github.io/mdapy/zh/about/compatibility/)）。

## 🧭 各部分如何配合

一次模拟需要一个 `System` 和一个给出其能量和力的计算器（势函数或 DFT），性质和分析结果由模拟得到。MLIP 把两类计算器连接起来：DFT 标注训练集，在训练集上训练出的势函数（首先是 MIRAP 模型）再作为计算器使用。

<table>
<tr><th>步骤</th><th>部分</th><th align="left">内容</th></tr>
<tr><td><b>构建</b></td><td>💎&nbsp;<a href="https://mushroomfire.github.io/mdapy/zh/structures/"><b>结构</b></a></td><td>晶体、合金、特殊准随机结构、缺陷、位错和多晶；八种文件格式；与 ASE、OVITO、pymatgen 和 freud 共享原子体系</td></tr>
<tr><td rowspan="3"><b>能量和力</b></td><td>⚙️&nbsp;<a href="https://mushroomfire.github.io/mdapy/zh/simulation/potentials/calculators/"><b>势函数</b></a></td><td>机器学习势 MIRAP 和 NEP；EAM、MEAM、ADP、Tersoff、Stillinger–Weber、对势、DFT-D3；LAMMPS、<a href="https://www.vasp.at">VASP</a> 和 ASE 计算器</td></tr>
<tr><td>⚛️&nbsp;<a href="https://mushroomfire.github.io/mdapy/zh/dft/"><b>DFT</b></a></td><td>NVIDIA 和 AMD GPU 上的平面波计算：模守恒、超软和 PAW 赝势，共线和非共线磁性，自旋轨道耦合，DFT+U，r²SCAN 和 HSE06；能带、态密度、电荷、功函数、磁各向异性和声子</td></tr>
<tr><td>🧠&nbsp;<a href="https://mushroomfire.github.io/mdapy/zh/mlip/"><b>MLIP</b></a></td><td>用你自己的数据在 NVIDIA 或 AMD GPU 上训练 MIRAP，或使用通用模型；训练集：结构的生成、DFT 标注、检查和挑选；主动学习；模型的误差、不确定度和验证</td></tr>
<tr><td><b>模拟</b></td><td>🚀&nbsp;<a href="https://mushroomfire.github.io/mdapy/zh/simulation/"><b>模拟</b></a></td><td>能量最小化；自带的分子动力学，可在 CPU、NVIDIA 和 AMD GPU 以及多个进程上运行；变形、压痕、冲击、辐照损伤和路径积分；最小能量路径</td></tr>
<tr><td rowspan="2"><b>结果</b></td><td>📐&nbsp;<a href="https://mushroomfire.github.io/mdapy/zh/properties/"><b>性质</b></a></td><td>缺陷能量、弹性常数、声子、热导率、自由能、熔点和相图，几乎全部支持任意计算器</td></tr>
<tr><td>🔬&nbsp;<a href="https://mushroomfire.github.io/mdapy/zh/analysis/"><b>分析</b></a></td><td>超过 50 种分析：结构、局域有序、散射、缺陷和动力学，也适用于任意文件；在 CPU 或 GPU 上光线追踪绘制的图片，以及视频和图表</td></tr>
</table>

## 🚀 分子动力学

MDAPY 用自带的引擎运行分子动力学，可以在 CPU 上、全程在 NVIDIA 或 AMD GPU 上，或借助 MPI 在多个进程上运行。用 LAMMPS 的势函数时，大多数调用也可以在 LAMMPS 中运行。这个引擎面向材料和机器学习势，功能服务于力学和热学模拟：NVE、NVT、NPT 和 NPH 系综，固定、移动或推动原子组，变形、压痕和冲击，用 Green–Kubo、HNEMD 和 NEMD 计算热导率，自由能和熔点。带键和键角的分子力场不是它的目标。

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

## 🧠 机器学习势

[MIRAP](https://mushroomfire.github.io/mdapy/zh/simulation/potentials/mirap/) 是 MDAPY 主要的机器学习势，MDAPY 从训练到模拟都原生支持它，不需要 PyTorch，也不需要其他程序：

- **训练。** [`train_mirap`](https://mushroomfire.github.io/mdapy/zh/mlip/training/) 按照 [mirap](https://github.com/mushroomfire/mirap) 的训练方案，全程在 NVIDIA 或 AMD GPU 上用你自己的构型训练模型（[耗时](https://mushroomfire.github.io/mdapy/zh/performance/mirap-training/)）。
- **分子动力学。** 模型可以在 CPU 或 GPU 上运行，也可以在[多块 GPU](https://mushroomfire.github.io/mdapy/zh/simulation/processes/) 上运行（MIRAP-X 模型只能在 GPU 上运行），还可以用来计算各种[性质](https://mushroomfire.github.io/mdapy/zh/properties/)。S、M、L 三种大小的模型还可以做[原子交换蒙特卡洛](https://mushroomfire.github.io/mdapy/zh/simulation/swap-monte-carlo/)，得到合金的化学有序；磁性模型可以做磁性材料的[自旋-晶格动力学](https://mushroomfire.github.io/mdapy/zh/simulation/spin-lattice/)。
- **配套功能。** [MLIP](https://mushroomfire.github.io/mdapy/zh/mlip/) 部分负责生成、标注和挑选训练集，自动运行整个循环（[主动学习](https://mushroomfire.github.io/mdapy/zh/mlip/active-learning/)），并将模型与参考值对照检查（[验证](https://mushroomfire.github.io/mdapy/zh/mlip/validation/)）。

覆盖 89 种元素（H 到 Bi 以及 Ac 到 Pu）的通用模型，从最快到最精确共五种大小，[可以直接使用](https://github.com/mushroomfire/MIRAP_models)。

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

## ⚛️ 密度泛函理论

MDAPY 的平面波 DFT 在 GPU 上运行，和其他计算器一样使用：它可以标注训练集、弛豫晶胞、运行分子动力学和计算声子，其自洽场给出电子结构。凡是 [Quantum ESPRESSO](https://www.quantum-espresso.org) 也能计算的，输入相同时两者的结果一致；其他功能用别的方法检验（[验证](https://mushroomfire.github.io/mdapy/zh/dft/verification/)）。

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

## 🔬 分析任意文件

分析功能接受 `System`，它可以来自 MDAPY 自带的模拟，也可以来自 LAMMPS、VASP、GPUMD 等程序的文件，光线追踪器可以把它画出来。

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read
from mdapy.visualization import render

system = read("frame.lammpstrj")  # LAMMPS dump 文件；也支持 POSCAR、扩展 XYZ 等
structures = CommonNeighborAnalysis().compute(system)
structures.counts()  # 各结构类型的原子数：other、fcc、hcp、bcc 和 ico
render(system, "frame.png", color=structures, legend=True)
```

## 🎨 画廊

<details>
<summary>一段视频和另外 21 张图片，每张都链接到附有完整代码的页面</summary>

<p align="center">
  <a href="https://mushroomfire.github.io/mdapy/zh/examples/movie/"><img alt="穿越铜多晶的视频" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/examples/images/movie.webp" width="480"></a><br>
  <a href="https://mushroomfire.github.io/mdapy/zh/examples/movie/"><b>穿越晶体</b></a>
</p>

<table>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/structures/build/polycrystals/"><img alt="多晶" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/polycrystal.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/structures/build/polycrystals/"><b>多晶</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/examples/gradient-polycrystals/"><img alt="梯度晶粒" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/gradient.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/examples/gradient-polycrystals/"><b>梯度晶粒</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/examples/graphene-polycrystal/"><img alt="石墨烯晶粒" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/graphene.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/examples/graphene-polycrystal/"><b>石墨烯晶粒</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/examples/molecular-polycrystal/"><img alt="冰多晶" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/ice.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/examples/molecular-polycrystal/"><b>冰多晶</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/structures/build/sqs/"><img alt="准随机合金" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/sqs.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/structures/build/sqs/"><b>准随机合金</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/dft/verification/"><img alt="DFT 与全电子程序对比" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/dft-verification.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/dft/verification/"><b>DFT 与全电子程序对比</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/dft/fields/"><img alt="电子局域化" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/elf.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/dft/fields/"><b>电子局域化</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/examples/gamma-surface/"><img alt="γ 面" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/gamma-surface.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/examples/gamma-surface/"><b>γ 面</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/properties/phase-diagram/"><img alt="相图" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/phase-diagram.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/properties/phase-diagram/"><b>相图</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/examples/high-throughput/"><img alt="高通量" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/high-throughput.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/examples/high-throughput/"><b>高通量</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/mlip/uncertainty/"><img alt="模型不确定度" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/uncertainty.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/mlip/uncertainty/"><b>模型不确定度</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/ptm/"><img alt="结构类型" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/icosahedron.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/ptm/"><b>结构类型</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/voronoi/"><img alt="Voronoi 胞" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/voronoi.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/voronoi/"><b>Voronoi 胞</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/space-group/"><img alt="点群" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/point-group.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/space-group/"><b>点群</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/atomic-strain/"><img alt="原子应变" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/strain.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/atomic-strain/"><b>原子应变</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/rings/"><img alt="环" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/rings.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/rings/"><b>环</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/clusters/"><img alt="团簇" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/clusters.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/clusters/"><b>团簇</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/chill-plus/"><img alt="冰和水" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/ice-structure.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/chill-plus/"><b>冰和水</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/trajectory-lines/"><img alt="原子轨迹" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/trajectories.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/trajectory-lines/"><b>原子轨迹</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/visualization/polyhedra/"><img alt="多面体" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/polyhedra.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/visualization/polyhedra/"><b>多面体</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/zh/analysis/surface-mesh/"><img alt="表面网格" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/surface-mesh.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/zh/analysis/surface-mesh/"><b>表面网格</b></a></td>
</tr>
</table>

</details>

[示例](https://mushroomfire.github.io/mdapy/zh/examples/)是完整的研究案例，从第一个结构一直到最后一张图。

## 📦 安装

```bash
pip install mdapy
# NVIDIA GPU（CUDA 12）的 GPU 部分：Linux x86-64 和 ARM、Windows x86-64
pip install "mdapy[cuda12]"
# AMD GPU（ROCm 6）的 GPU 部分：Linux x86-64，Instinct MI200 和 MI300 系列
pip install "mdapy[rocm6]"
```

MDAPY 需要 Python 3.11 或更新版本。[安装](https://mushroomfire.github.io/mdapy/zh/getting-started/installation/)页面介绍了其他安装方式、如何为其他 AMD GPU 构建 GPU 部分，以及可选依赖包。为 1.x 编写的代码在 `pip install "mdapy<2"` 之后仍可运行。

如果你让 AI 助手帮你写脚本，可以把 MDAPY 自带的[技能（skill）](https://mushroomfire.github.io/mdapy/zh/getting-started/assistants/)交给它（2.4 起提供）。这是一份简短的说明，助手读过就知道怎样使用 MDAPY 2.x。

## 🧪 测试

```bash
git clone https://github.com/mushroomfire/mdapy.git
cd mdapy
pip install -e ".[dev]"
pytest
```

需要其他程序的测试在缺少该程序时会被跳过。[参与贡献](https://mushroomfire.github.io/mdapy/zh/about/contributing/#what-a-complete-run-needs)页面列出了完整运行所需的条件。

## 📖 引用 MDAPY

如果 MDAPY 对你的发表成果有贡献，请引用：

> Yong-Chao Wu and Jian-Li Shao, *mdapy: A flexible and efficient analysis software
> for molecular dynamics simulations*, Computer Physics Communications **290**, 108764
> (2023). [doi:10.1016/j.cpc.2023.108764](https://doi.org/10.1016/j.cpc.2023.108764)

如果用到了 MIRAP 模型，请同时引用：

> Y. Wu, X. Chang, T. Mäkinen, A. Esfandiarpour, T. Ala-Nissila and M. Alava, *Co-designing
> interatomic potentials with molecular dynamics shifts the accuracy–speed Pareto
> frontier*, [arXiv:2612.16718](https://arxiv.org/abs/2612.16718) (2026).

其他功能需要引用哪些论文，见文档中该功能的页面。

[引用 MDAPY 的论文](https://mushroomfire.github.io/mdapy/zh/about/citations/)按年份列出了这些论文。

## 📄 许可证

Mozilla Public License 2.0，见 [LICENSE](https://github.com/mushroomfire/mdapy/blob/master/LICENSE)：MDAPY 可以用于任何软件，无论开源还是闭源；对其自身文件的修改须在相同许可证下共享。

<!-- translated from 6bccfe9353f0 -->
