# 快速导览

本页构建一个小的铜晶体，写出并读入它，查找近邻，用势函数计算能量，弛豫它，用它运行分子动力学，并绘制一个多晶。每个代码块按顺序原样运行即可。如果想一步一步地学习，请从[教程](learn/table.md)开始。

## 原子体系 { #a-system }

`System` 包含原子（一张按列组织的表）和模拟盒子。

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

```python
from mdapy.io import read, write

write("copper.xyz", system)
back = read("copper.xyz")
np.abs(back["positions"] - system["positions"]).max()  # 0.0
```

参见[读写文件](../structures/io.md)；整条轨迹见[轨迹](../structures/trajectory.md)。

## 近邻 { #neighbors }

```python
nl = mp.NeighborList.build(system, 3.0)
nl.counts  # fcc 中每个原子有 12 个近邻
nl.distances.min()  # a / sqrt(2)
```

参见[近邻列表](../structures/neighbor.md)。

## 能量和力 { #energy-and-forces }

```python
from mdapy.calculators import EAM

potential = EAM.zhou(["Cu"])
result = potential.compute(system, ("energy", "forces", "virial"))
result.energy / len(system)  # 每个原子的能量，eV
result.stress  # (3, 3) GPa
```

参见[计算器](../simulation/potentials/calculators.md)和 [EAM](../simulation/potentials/eam.md)。

## 弛豫 { #relaxation }

先让原子随机偏移，然后让位置和盒子弛豫到最近的能量极小值。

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

性质计算接受一个结构和一个计算器，每项一次调用。铜的弹性常数：

```python
from mdapy.properties.elastic import elastic_constants

constants = elastic_constants(relaxed.system, potential)
constants.constants[:4, :4]  # GPa：C11 169，C12 122，C44 75
constants.bulk_modulus()  # GPa
```

参见[性质](../properties/index.md)和[弹性常数](../properties/elastic-constants.md)。

## 分子动力学 { #molecular-dynamics }

MDAPY 自带的引擎把弛豫后的晶体在零压下加热到 300 K；使用 `EAM.zhou(["Cu"], device="cuda")`，同样的运行就在 NVIDIA GPU 上进行。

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

在 GPU 上，平面波 DFT 从电子出发计算同一种晶体，这里用它的原胞；作为计算器，它可以用在上面势函数能用的任何地方。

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

参见[第一个计算](../dft/first.md)。

## 分析与图片 { #analysis-and-pictures }

构建一个多晶，用共近邻分析找出它的晶界，再用光线追踪器绘制：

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

*由六个晶粒组成的铜，切去一半：fcc 原子为蓝色，晶界为白色。*

参见[构建结构](../structures/build/polycrystals.md)、[共近邻分析](../analysis/cna.md)和[渲染](../analysis/visualization/rendering.md)。

## 下一步 { #where-next }

- **循序渐进地学习：** 八课[教程](learn/table.md)，从第一个晶体到受载的晶体。
- **分析你的轨迹**（来自 LAMMPS、VASP 或其他程序）：[分析](../analysis/index.md)。
- **运行模拟**（加载、冲击或级联碰撞）：[模拟](../simulation/index.md)。
- **计算材料性质**：[性质](../properties/index.md)。
- **在 GPU 上计算电子**：[密度泛函理论](../dft/index.md)。
- **构建机器学习势的训练集**：[MLIP](../mlip/index.md)。

<!-- translated from e8e4c8546cc1 -->
