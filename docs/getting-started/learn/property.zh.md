# 6. 材料的一个性质

第 5 课用两个能量手动算出了空位的能量。大多数材料性质需要多得多的计算（应变的盒子或位移的原子，每个都要弛豫）；MDAPY 用一次调用完成，它是以晶体和计算器为参数的函数。本课用第 5 课的势函数计算铜的弹性常数和声子，在笔记本电脑上只需几秒。

## 弛豫晶体 { #relax-the-crystal }

性质属于静止状态的晶体：原子上没有力，盒子没有应力。设置 `cell="full"` 的 `minimize` 同时弛豫两者：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize

potential = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu")  # 立方晶胞，4 个原子
crystal = minimize(crystal, potential, cell="full", max_stress=1e-4).system
print(f"lattice parameter {crystal.box.matrix[0, 0]:.4f} Å")
```

```text
lattice parameter 3.6150 Å
```

## 弹性常数 { #elastic-constants }

`elastic_constants` 以每种不同的方式让盒子发生微小应变，弛豫其中的原子并读取应力。弹性常数是一个 6 × 6 矩阵，顺序为 xx、yy、zz、yz、xz、xy；立方晶体有三个独立常数：

```python
from mdapy.properties.elastic import elastic_constants

elastic = elastic_constants(crystal, potential)
c = elastic.constants  # GPa
print(f"C11 {c[0, 0]:.1f}, C12 {c[0, 1]:.1f}, C44 {c[3, 3]:.1f} GPa")
print(f"bulk modulus {elastic.bulk_modulus():.1f} GPa")
```

```text
C11 168.6, C12 121.6, C44 75.4 GPa
bulk modulus 137.3 GPa
```

铜在室温下的实测值为 168、121 和 75 GPa，也就是该势函数的拟合目标值。同一结果还给出沿任意方向的模量：见[弹性常数](../../properties/elastic-constants.md)。

## 声子 { #phonons }

`phonons` 让超胞中的每个原子发生微小位移并读取力，得到力常数，由它可得任意波矢处的振动。把单原子的原胞交给它最省计算：

```python
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.visualization import plot

vibrations = phonons(primitive_cell(crystal), potential)
bands = vibrations.band_structure("fcc")  # Γ–X–U|K–Γ–L–W–X
dos = vibrations.dos(20)  # 20 × 20 × 20 个波矢
print(f"highest frequency {bands.frequencies.max():.2f} THz")

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.band_structure(bands, ax=left)
    plot.phonon_dos(dos, ax=right)
    plot.save(fig, "images/copper-phonons", formats=("png",))
```

```text
highest frequency 8.39 THz
```

![铜的声子](images/copper-phonons.png)

*每个波矢有三支，两支横向、一支纵向，它们在 Γ 点汇合，此时晶体整体运动。中子散射测得 X 点横向支为 5.1 THz，纵向支的最高点约为 7.3 THz：由能量和弹性常数拟合出的势函数准确给出了前者，但纵向支偏高约 15 %。*

## 振动中的热 { #heat-in-the-vibrations }

声子给出晶体的热容，并且是量子力学意义上的：只有当能量量子 hν 远小于 k<sub>B</sub> T 时，每个模式才承载完整的 k<sub>B</sub> T：

```python
import numpy as np

thermal = vibrations.thermal([50, 100, 300, 600])
classical = 3 * 8.617333e-5  # 3 k_B，eV/K，每原子
print(np.round(thermal.heat_capacity / classical, 3))
```

```text
[0.241 0.612 0.939 0.984]
```

这是 50、100、300 和 600 K 时热容与每原子经典值 3 k<sub>B</sub> 之比：室温下铜接近经典极限；50 K 时大部分模式被冻结。

## 任意计算器 { #any-calculator }

这些调用接受任意计算器：可以用 [NEP](../../simulation/potentials/nep.md) 模型、[DFT](../../dft/index.md) 或 LAMMPS 代替 `potential`。[性质](../../properties/index.md)列出全部性质计算，从缺陷能量到熔点，以及在有限温度下运行分子动力学的那些。

## 动手试试 { #try-it }

1. 用 `relax=False` 计算弹性常数，即原子保持在应变把它们放到的位置。为什么铜的结果不变？
2. 用 `EAM.zhou(["Al"])` 和晶格参数 4.05 Å 计算铝的声子。它比铜软吗？

??? note "参考答案"

    ```python
    clamped = elastic_constants(crystal, potential, relax=False)
    print(np.abs(clamped.constants - elastic.constants).max())  # 0：fcc 铜的每个原子
    # 都是对称中心，因此应变不会让任何原子偏离其位置

    aluminium = EAM.zhou(["Al"])
    al = build_crystal("fcc", 4.05, elements="Al")
    al = minimize(al, aluminium, cell="full", max_stress=1e-4).system
    c = elastic_constants(al, aluminium).constants
    print(f"C11 {c[0, 0]:.1f}, C12 {c[0, 1]:.1f}, C44 {c[3, 3]:.1f} GPa")
    top = phonons(primitive_cell(al), aluminium).band_structure("fcc").frequencies.max()
    print(f"highest frequency {top:.2f} THz")
    ```

    ```text
    C11 105.5, C12 59.8, C44 27.8 GPa
    highest frequency 9.09 THz
    ```

    铝更软，正如它的弹性常数所示，但它的振动比铜的 8.39 THz 更快：频率按刚度与质量之比的平方根增长，而一个铝原子重 27 u，铜原子重 63.5 u。

下一课：[纳米颗粒的熔化](trajectories.md)。另见[弹性常数](../../properties/elastic-constants.md)、[声子](../../properties/phonons.md)和[性质](../../properties/index.md)。

<!-- translated from 58100fda76de -->
