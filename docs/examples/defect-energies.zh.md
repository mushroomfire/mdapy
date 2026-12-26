# 铜的缺陷能量

检验金属的势函数，可以先计算空位、表面和层错的能量。本页用 Zhou 等人的 EAM 势函数对铜做这些计算，并检查空位和层错的能量是否已随晶胞尺寸收敛。函数本身见[缺陷能量](../properties/defect-energies.md)。

## 晶格常数 { #the-lattice-constant }

本页的每个晶胞都用势函数的晶格常数构建，而不是实测值。要得到它，请在零压强下弛豫 fcc 铜的立方晶胞：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize

copper = EAM.zhou(["Cu"])
cell = build_crystal("fcc", 3.6, elements="Cu")
relaxed = minimize(cell, copper, cell="isotropic", max_stress=1e-6).system
a = relaxed.box.matrix[0, 0]
round(a, 4)  # 3.615 Å
```

## 空位 { #vacancies }

空位扰动周围的原子，在小的周期性晶胞中，它还与自己的镜像相互作用。因此，请用越来越大的晶胞计算形成能，直到它不再变化。这里每边有 2 到 5 个立方晶胞：

```python
from mdapy.properties.defects import vacancy_formation_energy

for n in (2, 3, 4, 5):
    crystal = build_crystal("fcc", a, elements="Cu", repeat=(n, n, n))
    energy = vacancy_formation_energy(crystal, copper).energy
    print(f"{len(crystal):4d} atoms: {energy:.3f} eV")
```

```text
  32 atoms: 1.301 eV
 108 atoms: 1.279 eV
 256 atoms: 1.275 eV
 500 atoms: 1.273 eV
```

256 个原子时，能量已收敛到几 meV。实测值约为 1.28 eV。

## 表面 { #surfaces }

对每种表面，使晶体的取向满足表面法线沿 z。平板厚约 24 Å，宽约 8 Å，`surface_energy` 沿 z 加入真空层，露出两个表面：

```python
from mdapy.properties.defects import surface_energy

faces = {
    "(100)": [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    "(110)": [(0, 0, 1), (1, -1, 0), (1, 1, 0)],
    "(111)": [(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
}
for face, orientation in faces.items():
    unit = build_crystal("fcc", a, elements="Cu", orientation=orientation)
    lengths = np.linalg.norm(unit.box.matrix, axis=1)
    repeat = np.maximum(1, np.round([8.0, 8.0, 24.0] / lengths)).astype(int)
    slab = build_crystal(
        "fcc", a, elements="Cu", orientation=orientation, repeat=tuple(repeat)
    )
    print(f"{face}: {surface_energy(slab, copper).energy:.3f} J/m²")
```

```text
(100): 1.563 J/m²
(110): 1.743 J/m²
(111): 1.501 J/m²
```

密排的 (111) 表面能量最低，较疏松的 (110) 表面能量最高，fcc 金属通常如此。

## 层错 { #stacking-faults }

广义层错能是使晶体的上半部分相对于下半部分在 (111) 面上滑移所需的能量。沿 [11-2]，它先升到极大值，即不稳定层错能。在周期的三分之一处，即 a/6 [11-2]，它到达局部极小值，对应内禀层错。

原子只沿层错的法线弛豫，它们有多少弛豫空间取决于晶胞。下面的代码比较两类晶胞，各有 9 到 36 个 (111) 面：沿法线周期的晶体，以及两个自由表面之间的平板。表面的能量在差值中抵消：

```python
import mdapy as mp
from mdapy.properties.defects import stacking_fault_energy

partial_period = [a * np.sqrt(6) / 2, 0, 0]  # [11-2]
for n in (3, 6, 9, 12):
    periodic = build_crystal(
        "fcc", a, elements="Cu", orientation=faces["(111)"], repeat=(1, 2, n)
    )
    slab = periodic.with_box(mp.Box(periodic.box.matrix, pbc=[True, True, False]))
    energies = [
        stacking_fault_energy(
            crystal, copper, partial_period, points=4, max_force=1e-6
        ).energy[1]
        * 1000
        for crystal in (periodic, slab)
    ]
    print(f"{3 * n:2d} planes: {energies[0]:5.2f} and {energies[1]:5.2f} mJ/m²")
```

```text
 9 planes: 27.27 and 22.62 mJ/m²
18 planes: 24.46 and 22.46 mJ/m²
27 planes: 23.32 and 22.46 mJ/m²
36 planes: 22.60 and 22.46 mJ/m²
```

在自由表面之间，能量在 18 个面时已经收敛。在周期性晶体中，盒子的高度保持不变。层错旁边的原子面彼此分开，挤压其他原子面，由此增加的能量随厚度增加只缓慢减小。因此请使用平板。还要使用较小的 `max_force`，因为取默认的 1e-4 eV/Å 时，能量有零点几 mJ/m² 的离散。

用这个平板计算沿两个方向的能量，每个周期 24 步：

```python
layers = build_crystal(
    "fcc", a, elements="Cu", orientation=faces["(111)"], repeat=(1, 2, 6)
)
slab = layers.with_box(mp.Box(layers.box.matrix, pbc=[True, True, False]))
partial = stacking_fault_energy(slab, copper, partial_period, points=25, max_force=1e-6)
full = stacking_fault_energy(
    slab, copper, [0, a * np.sqrt(2) / 2, 0], points=25, max_force=1e-6
)
intrinsic = partial.energy[8] * 1000  # mJ/m²，周期的 8/24 处
unstable = partial.energy[:9].max() * 1000
round(intrinsic, 1), round(unstable, 1)  # (22.5, 110.5)
```

铜的内禀层错能实测约为 40 到 45 mJ/m²。这个势函数给出的值约为它的一半，这对每个涉及不全位错的模拟都有影响。

## 曲线 { #the-curves }

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(partial.fraction, partial.energy * 1000, "o-", label="[11-2]")
    ax.plot(full.fraction, full.energy * 1000, "s-", label="[-110]")
    ax.set_xlabel("slip / period")
    ax.set_ylabel("energy (mJ/m²)")
    ax.legend(frameon=False)
    plot.save(fig, "images/gsfe", formats=("png",))
```

![铜 (111) 面的广义层错能](images/gsfe.png)

*铜沿 [11-2] 和 [-110] 滑移的广义层错能。沿 [11-2] 周期的三分之一处的极小值是内禀层错。*

## 另见 { #see-also }

- [缺陷能量](../properties/defect-energies.md)和[点缺陷、层错与表面](../structures/build/defects.md)。
- [EAM](../simulation/potentials/eam.md) 和[能量最小化](../simulation/minimize.md)。
- [绘图](../analysis/visualization/plots.md)。

下一篇：[铜和钨的 γ 面](gamma-surface.md)。

<!-- translated from acf036a34be7 -->
