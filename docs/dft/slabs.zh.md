# 平板、偶极与功函数

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

平板模型是沿某一晶胞矢量带真空层的晶胞。[DFT](dft.md) 修正跨越真空层的偶极电场，其电子结构给出两个表面的功函数。

## 平板模型与偶极修正 { #slabs-and-the-dipole-correction }

两个表面不同的平板模型（例如一侧吸附了分子）带有跨越真空层的偶极矩。它的周期镜像随之在真空层中和平板两侧之间产生虚假电场。将 `dipole_correction` 设为跨越真空层的晶胞矢量方向时，一个锯齿势会抵消该电场（[Neugebauer and Scheffler 1992](../reference/references.md#neugebauer1992)，[Bengtsson 1999](../reference/references.md#bengtsson1999)），做法同 Quantum ESPRESSO 的 `dipfield`：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# slab: 沿 x 和 y 周期的 System，沿 z 有真空层

dft = DFT(500.0, kpoints=(8, 8, 1), dipole_correction="z")
result = dft.compute(slab, ("energy", "forces", "virial"))
dft.last["dipole"]  # e·Å，跨越真空层
```

锯齿势以抵消电场的斜率上升，只在沿该矢量原子间最宽间隙中部的一个窄区内回落：该区宽度为晶胞长度的十分之一，若间隙的三分之一更小则取后者。间隙至少要 5 Å，使表面的密度不会到达跳变处。与 Hartree 势一样，自洽场中的每个密度都有自己的偶极矩和自己的锯齿势。能量包含修正场的能量，对体积为 Ω 的晶胞中的偶极矩 p 为 2πp²/Ω；力包含它对离子的作用力；维里包含该能量随应变的变化，而 Quantum ESPRESSO 在带修正时不给出应力。此时平板两侧的势都是平的，两个表面的功函数（[`work_function`](#work-functions)）相差一个偶极层的势阶。两侧相同的平板没有偶极矩，修正不改变任何结果。

## 功函数 { #work-functions }

表面的功函数是从费米能级到真空能级的能量差，真空能级即远离表面的真空中电子的静电势能。两个表面不同的平板模型需要计算器的[偶极修正](#slabs-and-the-dipole-correction)，沿其真空层方向；此时平板两侧的势是平的，对应两个真空能级：

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.properties.electronic import electronic_structure
from mdapy.visualization import plot

# 铝 (111)，四层按 ABCA 堆垛，顶面的 fcc 空位上有氧
a, layer = 4.04 / np.sqrt(2), 4.04 / np.sqrt(3)
box = mdapy.Box(
    [[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 3 * layer + 0.7 + 16.0]]
)
sites = [[0, 0, 0], [1 / 3, 1 / 3, 0], [2 / 3, 2 / 3, 0], [0, 0, 0], [1 / 3, 1 / 3, 0]]
heights = np.array([0, 1, 2, 3, 3]) * layer + [0, 0, 0, 0, 0.7] + 2.0
slab = mdapy.System(np.array(sites) @ box.matrix + np.outer(heights, [0, 0, 1]), box,
                    elements=["Al"] * 4 + ["O"])  # fmt: skip

options = dict(kpoints=(12, 12, 1), smearing="marzari-vanderbilt", sigma=0.1)
structure = electronic_structure(slab, DFT(600.0, **options, dipole_correction="z"))
w = structure.work_function()  # [4.68, 4.04] eV：先氧侧，再清洁侧
z, v = structure.electrostatic_potential().planar_average()  # Å, eV
plain = electronic_structure(slab, DFT(600.0, **options))
z, v0 = plain.electrostatic_potential().planar_average()
plain.work_function()  # [4.33, 4.33] eV：真空层中部
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(z, v - structure.fermi, label="with the dipole correction")
    ax.plot(z, v0 - plain.fermi, ls="--", label="without")
    ax.set_ylim(-3, 6)
    ax.text(11.3, w[0] + 0.3, f"oxygen side: {w[0]:.2f} eV", fontsize="x-small")
    ax.text(
        23.2, w[1] - 0.6, f"clean side: {w[1]:.2f} eV", fontsize="x-small", ha="right"
    )
    plot.save(fig, "images/electronic-work-function", formats=("png",))
```

![平板模型两侧的静电势](images/electronic-work-function.png)

*顶部带氧的四层铝 (111) 中，电子静电势能的面内平均值，以费米能级为零点。带偶极修正时，锯齿势跳变两侧的真空都是平的：氧上方为 4.68 eV，清洁侧下方为 4.04 eV。不带修正时，虚假电场使整个真空层中的势倾斜，真空层中部对两个表面都给出 4.33 eV。*

`work_function` 给出晶胞中平板上表面（即朝向盒子矢量方向真空的表面）和下表面的功函数。带偶极修正时，真空能级是锯齿势跳变两侧紧邻处的面内平均值，`axis` 即修正所在的方向。不带修正时，`axis`（默认 z）是跨越真空层的盒子矢量，真空能级取原子间最宽间隙中部的面内平均值，两个表面相同：对两侧相同的平板是正确的，因为那里势是平的。

<!-- translated from 4630b639e586 -->
