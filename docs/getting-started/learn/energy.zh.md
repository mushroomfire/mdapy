# 5. 能量与弛豫

到目前为止，原子一直待在你放置它们的地方。有了原子间势函数，就可以计算它们的能量和受到的力，并让它们弛豫。本课用几行代码由此算出一个真实的量：在铜中形成一个空位所需的能量。

## 势函数 { #a-potential }

势函数是一种*计算器*：你给它一个体系，并说明要计算什么。`EAM.zhou` 生成 Zhou 等人的嵌入原子势，因此不需要文件：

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

在完美晶体中力为零，因为原子的近邻从各个方向同样地拉它。

## 取走一个原子 { #take-out-one-atom }

`gather` 按索引选取原子。这里它取除第一个以外的所有索引，也就去掉了一个原子。空位周围的原子现在受到力的作用：

```python
vacancy = crystal.gather(np.arange(1, len(crystal)))
forces = potential.compute(vacancy, ("forces",)).forces
print(f"largest force {np.abs(forces).max():.3f} eV/Å")
```

```text
largest force 0.251 eV/Å
```

## 让它弛豫 { #relax-it }

`minimize` 移动原子，直到力几乎为零。结果包含弛豫后的体系和它的能量，并说明弛豫是否收敛：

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

形成空位时，一个原子从晶体内部移到表面，因此晶体的原子一个也不少。所以形成能等于弛豫后体系的能量，减去它的 N − 1 个原子在完美晶体中的能量：

```python
perfect = result.energy / len(crystal)
formation = relaxed.energy - (len(crystal) - 1) * perfect
print(f"{formation:.3f} eV")
```

```text
1.273 eV
```

实验值约为 1.28 eV。对这个结果来说，体系已经足够大，见[缺陷能量教程](../../examples/defect-energies.md)。

## 每个原子的能量 { #energy-per-atom }

弛豫后的体系还有一些新的列，其中 `atomic_energies` 是每个原子的能量。下面的例子弛豫一个纳米颗粒，并显示每个原子的能量比在晶体中高出多少：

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

*切成两半的纳米颗粒，按原子的过剩能量着色。表面的原子结合得较弱，角上的最弱。因此，小颗粒的熔化温度比块体低，第 7 课会看到这一点。*

## 动手试试 { #try-it }

1. 在更小的晶体 `repeat=(3, 3, 3)` 中计算形成能。它与 1.273 eV 相差多少？
2. 用 `minimize(vacancy, potential, cell="full")` 再次弛豫带空位的晶体，这时盒子也一起弛豫。有什么变化？

??? note "参考答案"

    ```python
    small = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
    hole = minimize(small.gather(np.arange(1, len(small))), potential)
    print(hole.energy - (len(small) - 1) * perfect)  # 1.279 eV：多了 6 meV
    ```

    使用 `cell="full"` 时，盒子缩小 0.06 %，形成能降低 2 meV，为 1.271 eV。

下一课：[材料的一个性质](property.md)。另见[计算器](../../simulation/potentials/calculators.md)、[能量最小化](../../simulation/minimize.md)和[缺陷能量](../../properties/defect-energies.md)。

<!-- translated from f012b5e7d633 -->
