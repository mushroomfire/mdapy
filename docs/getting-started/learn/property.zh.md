# 6. 材料的一个性质

在第 5 课中，你由两个能量自己算出了空位的能量。大多数性质需要多得多的计算，例如用应变后的盒子或移动后的原子。MDAPY 用一个函数完成所有这些计算，它接受晶体和计算器。本课用第 5 课的势函数计算铜的弹性常数和声子，在笔记本电脑上只需几秒。

## 弛豫晶体 { #relax-the-crystal }

从弛豫后的晶体出发，这时原子不受力，盒子没有应力。使用 `cell="full"` 的 `minimize` 使两者都弛豫：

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

`elastic_constants` 使盒子以每种独立的方式发生微小应变，弛豫原子并计算应力。结果是一个 6 × 6 的矩阵，顺序为 xx、yy、zz、yz、xz、xy。立方晶体只有三个独立的常数：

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

铜在室温下的测量值为 168、121 和 75 GPa，这个势函数就是对它们拟合的。同一个结果还包含沿任意方向的模量，见[弹性常数](../../properties/elastic-constants.md)。

## 声子 { #phonons }

声子是晶体的振动。`phonons` 使超胞中一个晶胞的原子发生微小的位移，并计算力。由此得到力常数，再由力常数得到任意波矢处的振动。用原胞计算最快，这里的原胞只有一个原子：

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

*左：沿特殊波矢之间的连线，声子的频率。右：它们的态密度。共有三支，两支横波，一支纵波，它们在 Γ 处相交，那里晶体作整体运动。*

中子散射测得 X 处横波支为 5.1 THz，纵波支的最高点约为 7.3 THz。这个势函数是对能量和弹性常数拟合的，没有对声子拟合。它正确地给出第一个值，但纵波支约高 15 %。

## 振动中的热 { #heat-in-the-vibrations }

`thermal` 由声子计算晶体在每个温度下的热容。在经典物理中，它总是每个原子 3 k<sub>B</sub>。在量子力学中，只有当 hν 远小于 k<sub>B</sub> T 时，频率为 ν 的振动才有完整的贡献：

```python
import numpy as np

thermal = vibrations.thermal([50, 100, 300, 600])
classical = 3 * 8.617333e-5  # 3 k_B，eV/K，每原子
print(np.round(thermal.heat_capacity / classical, 3))
```

```text
[0.241 0.612 0.939 0.984]
```

这些是 50、100、300 和 600 K 时的热容除以经典值的结果。在室温下，铜接近经典情形。在 50 K 时，它的大部分振动被冻结。

## 任意计算器 { #any-calculator }

这些函数可以用任意计算器代替 `potential`，例如 [MIRAP](../../simulation/potentials/mirap.md) 或 [NEP](../../simulation/potentials/nep.md) 模型、[DFT](../../dft/index.md) 或 LAMMPS。[性质](../../properties/index.md)列出所有这些函数，从缺陷能量到熔点，并说明哪些要运行分子动力学。

## 动手试试 { #try-it }

1. 用 `relax=False` 计算弹性常数。这时原子留在应变把它们带到的位置。为什么铜的弹性常数不变？
2. 用 `EAM.zhou(["Al"])` 和晶格常数 4.05 Å 计算铝的弹性常数和声子。它比铜软吗？

??? note "参考答案"

    ```python
    clamped = elastic_constants(crystal, potential, relax=False)
    print(np.abs(clamped.constants - elastic.constants).max())  # 0：fcc 铜的每个原子
    # 都是对称中心，因此应变不会让任何原子偏离其位置

    aluminum = EAM.zhou(["Al"])
    al = build_crystal("fcc", 4.05, elements="Al")
    al = minimize(al, aluminum, cell="full", max_stress=1e-4).system
    c = elastic_constants(al, aluminum).constants
    print(f"C11 {c[0, 0]:.1f}, C12 {c[0, 1]:.1f}, C44 {c[3, 3]:.1f} GPa")
    top = phonons(primitive_cell(al), aluminum).band_structure("fcc").frequencies.max()
    print(f"highest frequency {top:.2f} THz")
    ```

    ```text
    C11 105.5, C12 59.8, C44 27.8 GPa
    highest frequency 9.09 THz
    ```

    从弹性常数看，铝更软，但它的最高频率却高于铜的 8.39 THz。频率与刚度除以质量的平方根成正比，而一个铝原子的质量只有 27 u，铜原子为 63.5 u。

下一课：[纳米颗粒的熔化](trajectories.md)。另见[弹性常数](../../properties/elastic-constants.md)、[声子](../../properties/phonons.md)和[性质](../../properties/index.md)。

<!-- translated from 98aba5028f14 -->
