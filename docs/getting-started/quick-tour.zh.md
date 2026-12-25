# 快速导览

本页用一小块铜晶体展示 MDAPY 的主要部分：先搭建它，计算它的能量，弛豫它，加热它，最后画一个多晶。每段代码都使用前面各段的变量，所以请按顺序运行，例如在 notebook 中。除了使用 DFT 的那一段需要 GPU，其他各段都在 CPU 上运行。如果你更想一步一步地学，请从[教程](learn/table.md)开始。

## 原子体系 { #a-system }

MDAPY 中的一切都围绕 `System` 进行。它包含模拟盒子和一张原子表，每个原子一行，每个量一列：

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal

a = 3.615  # Å
system = build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))
len(system), system.box.volume  # 108 个原子，Å^3
```

参见[原子体系](../structures/system.md)、[拓扑](../structures/topology.md)和[模拟盒子](../structures/box.md)。

## 文件 { #files }

`write` 保存体系，`read` 再把它读入。格式由文件名决定：

```python
from mdapy.io import read, write

write("copper.xyz", system)
back = read("copper.xyz")
np.abs(back["positions"] - system["positions"]).max()  # 0.0
```

参见[读写文件](../structures/io.md)；有很多帧的文件见[轨迹](../structures/trajectory.md)。

## 近邻 { #neighbors }

近邻列表包含距离小于截断半径的所有原子对，这里的截断半径是 3 Å。大多数分析会自己创建近邻列表，你也可以直接使用它：

```python
nl = mp.NeighborList.build(system, 3.0)
nl.counts  # fcc 中每个原子有 12 个近邻
nl.distances.min()  # a / sqrt(2)
```

参见[近邻列表](../structures/neighbor.md)。

## 能量和力 { #energy-and-forces }

计算器计算体系的能量和原子受到的力。这里用的是 MDAPY 自带的铜的嵌入原子势：

```python
from mdapy.calculators import EAM

potential = EAM.zhou(["Cu"])
result = potential.compute(system, ("energy", "forces", "virial"))
result.energy / len(system)  # 每个原子的能量，eV
result.stress  # (3, 3) GPa
```

参见[计算器](../simulation/potentials/calculators.md)和 [EAM](../simulation/potentials/eam.md)。

## 弛豫 { #relaxation }

`minimize` 把原子移到最近的能量极小值处。为了让它有事可做，先让原子随机偏离原位。使用 `cell="full"` 时，盒子也一起弛豫：

```python
from mdapy.simulation import minimize

rng = np.random.default_rng(0)
rattled = system.with_columns(
    positions=system["positions"] + rng.normal(scale=0.05, size=(108, 3))
)
relaxed = minimize(rattled, potential, cell="full")
relaxed.converged, relaxed.energy, relaxed.stress
write("relaxed.xyz", relaxed.system)  # 包含力、能量和应力
```

参见[能量最小化](../simulation/minimize.md)。

## 一个性质 { #a-property }

大多数性质都是一个函数，它接受结构和计算器。下面是铜的弹性常数：

```python
from mdapy.properties.elastic import elastic_constants

constants = elastic_constants(relaxed.system, potential)
constants.constants[:4, :4]  # GPa：C11 169，C12 122，C44 75
constants.bulk_modulus()  # GPa
```

参见[性质](../properties/index.md)和[弹性常数](../properties/elastic-constants.md)。

## 分子动力学 { #molecular-dynamics }

接下来，MDAPY 自己的引擎把弛豫后的晶体在零压下加热到 300 K。如果装有 [MDAPY 的 GPU 部分](installation.md#on-a-gpu)，并用 `EAM.zhou(["Cu"], device="cuda")` 创建势函数，同一个脚本就在 GPU 上运行：

```python
from mdapy.simulation import MolecularDynamics

with MolecularDynamics(relaxed.system, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2000, ensemble="npt", temperature=300, pressure=0.0, thermo=100)
    md.thermo[["time", "temperature", "pressure"]].tail(3)  # ps、K、GPa
    warm = md.system  # 结束时的原子，带有速度
```

参见[分子动力学](../simulation/index.md)。

## 电子 { #electrons }

平面波 DFT 从电子出发计算同一种晶体。它与上面的势函数一样是计算器，所以也可以交给 `minimize` 或 `elastic_constants`。这一段需要其他各段不需要的两样东西：[MDAPY 的 GPU 部分](installation.md#on-a-gpu)，以及铜的赝势，放在 `MDAPY_PSEUDO_DIR` 指定的文件夹中。[第一个计算](../dft/first.md)说明从哪里得到它。为了节省时间，先把晶体约化为它的原胞：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

cell = primitive_cell(system)  # 一个原子
dft = DFT(800.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)
dft.compute(cell, ("energy", "forces", "virial")).energy  # eV
bands = electronic_structure(cell, dft).band_structure("fcc")
```

## 分析与图片 { #analysis-and-pictures }

最后一段搭建一个多晶，用共近邻分析找出它的晶界，再用光线追踪画出它。图片放在 `images` 文件夹中，所以请先在运行 Python 的地方创建这个文件夹（`mkdir images`）：

```python
from mdapy.build import build_polycrystal
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render

grains = build_polycrystal(
    build_crystal("fcc", a, elements="Cu"), mp.Box(60.0), 6, seed=4
)
structures = CommonNeighborAnalysis().compute(grains)
structures.counts()  # fcc，以及晶界处的 other
render(
    grains,
    "images/quick-tour.png",
    atoms=grains["positions"][:, 0] < 30,  # x < 30 Å 的那一半
    color=structures,
    width=900,
    height=600,
    legend=True,
)
```

![切成两半的多晶](images/quick-tour.png)

*六个铜晶粒，切去一半。fcc 结构的原子为蓝色，晶界的原子为白色。*

参见[构建结构](../structures/build/polycrystals.md)、[共近邻分析](../analysis/cna.md)和[渲染](../analysis/visualization/rendering.md)。

## 接下来 { #where-next }

- **一步一步地学：** 八课[教程](learn/table.md)，从第一个晶体到受载的晶体。
- **在 GPU 上计算电子**：[密度泛函理论](../dft/index.md)。
- **构建训练集**，并训练机器学习势：[MLIP](../mlip/index.md)。
- **运行模拟**，包括加载、冲击和级联碰撞：[模拟](../simulation/index.md)。
- **计算材料的性质**：[性质](../properties/index.md)。
- **分析你的轨迹**，它们可以来自 LAMMPS、VASP 或其他程序：[分析](../analysis/index.md)。

<!-- translated from cd402ab8489a -->
