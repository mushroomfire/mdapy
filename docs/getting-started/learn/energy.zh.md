# 5. 能量与弛豫

到目前为止，原子一直待在放置它们的地方。有了原子间势函数，原子就有能量和力，可以弛豫。本课用几行代码计算一个真实的数值：在铜中形成一个空位所需的能量。

## 势函数 { #a-potential }

计算器接受一个原子体系，计算你要求的量。`EAM.zhou` 生成 Zhou 等人的嵌入原子势，无需下载任何文件：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM

potential = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))

result = potential.compute(crystal, ("energy", "forces", "virial"))
print(f"{result.energy / len(crystal):.3f} eV per atom")
print(f"largest force {np.abs(result.forces).max():.1e} eV/Å")
```

```text
-3.540 eV per atom
largest force 8.3e-15 eV/Å
```

完美晶体中没有力，因为每个原子受到各个方向的拉力都相同。

## 拿掉一个原子 { #take-out-one-atom }

`gather` 按索引挑选原子，因此取除第一个以外的所有索引就移除了一个原子。空位周围的原子现在受到力的作用：

```python
vacancy = crystal.gather(np.arange(1, len(crystal)))
forces = potential.compute(vacancy, ("forces",)).forces
print(f"largest force {np.abs(forces).max():.3f} eV/Å")
```

```text
largest force 0.251 eV/Å
```

## 弛豫它 { #relax-it }

`minimize` 移动原子直到力消失。它返回弛豫后的体系、能量以及是否收敛：

```python
from mdapy.simulation import minimize

relaxed = minimize(vacancy, potential)
print(relaxed.converged, relaxed.steps)
print(f"largest force {relaxed.max_force:.5f} eV/Å")
```

```text
True 67
largest force 0.00080 eV/Å
```

## 空位的能量 { #the-energy-of-a-vacancy }

形成一个空位相当于把一个原子从晶体内部移到表面，所以它的代价是弛豫后体系的能量减去完美晶体中 N − 1 个原子的能量：

```python
perfect = result.energy / len(crystal)
formation = relaxed.energy - (len(crystal) - 1) * perfect
print(f"{formation:.3f} eV")
```

```text
1.273 eV
```

实验值约为 1.28 eV。这样大小的体系已经收敛，见[缺陷能量教程](../../examples/defect-energies.md)。

## 每个原子的能量 { #energy-per-atom }

弛豫后的体系带有新列，任何计算逐原子数值的操作都是如此。这里比较纳米颗粒中每个原子的能量与晶体中的能量：

```python
from mdapy.visualization import render

large = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
center = large["positions"].mean(axis=0)
particle = large.filter(np.linalg.norm(large["positions"] - center, axis=1) < 14)
relaxed = minimize(particle, potential)
particle = relaxed.system.with_columns(
    excess=relaxed.system["atomic_energies"] - perfect
)
print(particle)

render(
    particle,
    "images/excess.png",
    atoms=particle["positions.x"] < center[0],
    color="excess",
    box=False,
    width=800,
    height=600,
    legend="excess energy (eV)",
)
```

```text
System: 952 atoms (Cu952)
  box:      36.15 × 36.15 × 36.15 Å, orthogonal, periodic x y z
  columns:  positions (3), element, forces (3), atomic_energies, atomic_virials (3),
            excess
  info:     energy = -3099.06, virial (3, 3), stress (3, 3)
```

![按原子过剩能量着色的纳米颗粒](images/excess.png)

*表面原子结合得较弱，角上最弱。这就是小颗粒在低于块体熔点的温度下熔化的原因，见第 7 课。*

## 动手试试 { #try-it }

1. 在更小的晶体 `repeat=(3, 3, 3)` 中计算形成能。与 1.273 eV 相差多少？
2. 使用 `minimize(vacancy, potential, cell="full")`，它同时弛豫盒子。有什么变化？

??? note "参考答案"

    ```python
    small = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
    hole = minimize(small.gather(np.arange(1, len(small))), potential)
    print(hole.energy - (len(small) - 1) * perfect)  # 1.279 eV：多了 6 meV
    ```

下一课：[材料的一个性质](property.md)。另见[计算器](../../simulation/potentials/calculators.md)、[能量最小化](../../simulation/minimize.md)和[缺陷能量](../../properties/defect-energies.md)。

<!-- translated from 81db71131b8c -->
