# 平板模型、偶极与功函数

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

计算表面要用平板模型，即沿某个晶胞矢量有真空的晶胞。如果平板模型的两个表面不同，就需要做修正。本页说明怎样修正，以及怎样计算每个表面的功函数。

## 平板模型与偶极修正 { #slabs-and-the-dipole-correction }

平板模型的两个表面不同时，例如只有一侧吸附了分子，就会带有偶极。它的周期镜像会在真空中和平板内部产生虚假的电场。把 `dipole_correction` 设为穿过真空的晶胞矢量，[DFT](dft.md) 计算器就会用锯齿势抵消这个电场（[Neugebauer 和 Scheffler 1992](../reference/references.md#neugebauer1992)、[Bengtsson 1999](../reference/references.md#bengtsson1999)），与 Quantum ESPRESSO 的 `dipfield` 相同：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# slab: 沿三个矢量都是周期性的 System，沿 z 有真空层

dft = DFT(500.0, kpoints=(8, 8, 1), dipole_correction="z")
result = dft.compute(slab, ("energy", "forces", "virial"))
dft.last["dipole"]  # e·Å，跨越真空层
```

修正后，平板两侧的势都是平的，两个表面的[功函数](#work-functions)之差等于偶极层的台阶。如果两个表面相同，平板没有偶极，修正不改变任何结果。

**真空层至少留 5 Å。** 锯齿势以恰好抵消电场的斜率上升，再在一个狭窄的区域内降回来。这个区域位于沿该矢量原子间最宽空隙的中央，宽度为晶胞的十分之一；如果空隙的三分之一更小，就取空隙的三分之一。表面的电子密度不能延伸到这个区域，所以空隙小于 5 Å 时，计算器会抛出 `InvalidParameter`。

**能量、力和应力。** 偶极和锯齿势像 Hartree 势一样，在自洽计算的每一步随密度更新。能量包含修正场的能量，偶极为 p、晶胞体积为 Ω 时为 2πp²/Ω。力包含修正场对离子的作用。维里包含修正场能量随应变的变化，而 Quantum ESPRESSO 在使用这项修正时不计算应力。

[带电晶胞](charged-cells.md)不能使用偶极修正。

## 功函数 { #work-functions }

功函数是电子穿过表面离开晶体所需的能量。它等于真空能级与费米能级之差，真空能级是远离表面的真空中电子的静电势能。

`work_function` 是 [`ElectronicStructure`](electronic-structure.md) 的方法，返回两个值：先是上表面，即沿该盒子矢量朝向真空的表面，然后是下表面。如果两个表面不同，计算平板模型时要加上[偶极修正](#slabs-and-the-dipole-correction)。这样平板两侧的势都是平的，每一侧有一个真空能级：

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
w = structure.work_function()  # [4.68, 4.04] eV：先是吸附氧的一侧，再是洁净的一侧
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

![平板模型的静电势](images/electronic-work-function.png)

*四层铝 (111) 上吸附氧时，电子的静电势能，已在平面内求平均，以费米能级为零点。加上偶极修正后，真空中的势在跳变的两侧都是平的，吸附氧的一侧为 4.68 eV，洁净的一侧为 4.04 eV。不加修正时，虚假的电场使势倾斜，由真空中央得到的两个表面的功函数都是 4.33 eV。*

真空能级取在哪里，取决于是否做了修正：

- **有偶极修正时**，取锯齿势跳变前后紧邻处的势的平面平均值。`axis` 就是修正所用的轴，设置其他 `axis` 会抛出 `InvalidParameter`。
- **没有修正时**，`axis`（默认为 z）是穿过真空的盒子矢量。真空能级取原子间最宽空隙中央的平面平均值，两个表面相同。只有两个表面相同的平板模型，那里的势是平的，这样做才正确。

带电晶胞的真空中没有确定的能级，所以 `work_function` 会抛出 `InvalidParameter`。

同一个平板模型还能给出表面的[扫描隧道显微镜图像](stm.md)。

<!-- translated from 47f37e67eb52 -->
