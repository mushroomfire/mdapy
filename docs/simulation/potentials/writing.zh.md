# 编写计算器

你自己编写的计算器可以用于 MDAPY 中一切接受计算器的功能：它继承 `mdapy.calculators.Calculator`，设置 `cutoff`、`elements` 和 `implemented`，并定义 `compute`，该方法必须接受 `neighbors=`。其成员和结果的单位与[计算器接口](calculators.md#the-calculator-interface)相同。

下面是一个软球对势，它通过下文 `check_calculator` 的全部检查：

```python
import numpy as np

from mdapy import NeighborList
from mdapy.build import build_crystal
from mdapy.calculators import Calculator, CalculatorResult
from mdapy.calculators.testing import check_calculator


class SoftSpheres(Calculator):
    """Each pair closer than the cutoff r_c adds epsilon (1 - r/r_c)²."""

    implemented = frozenset({"energy", "forces", "virial"})
    elements = None  # 任意元素

    def __init__(self, epsilon=0.1, cutoff=3.0):
        self.epsilon, self.cutoff = epsilon, cutoff  # eV、Å

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        wanted = self._check_properties(properties)
        if neighbors is None:
            neighbors = NeighborList.build(system, self.cutoff)
        close = neighbors.distances < self.cutoff  # 给出的列表可能延伸得更远
        i = neighbors.i[close]
        r, d = neighbors.vectors[close], neighbors.distances[close]
        x = 1.0 - d / self.cutoff
        g = 2.0 * self.epsilon * x / (self.cutoff * d)
        forces = np.zeros((len(system), 3))
        np.add.at(forces, i, -g[:, None] * r)  # 每对原子从两个原子各列出一次
        return CalculatorResult(
            energy=0.5 * self.epsilon * float(np.sum(x * x)),
            forces=forces,
            virial=0.5 * np.einsum("p,pa,pb->ab", g, r, r)
            if "virial" in wanted
            else None,
            volume=system.box.volume,
        )


crystal = build_crystal("fcc", 4.0, elements="Ar", repeat=(3, 3, 3))
rng = np.random.default_rng(1)
system = crystal.with_columns(
    positions=crystal["positions"] + rng.normal(0, 0.05, (len(crystal), 3))
)
check_calculator(
    SoftSpheres(), system
)  # 第一个未通过的检查处抛出 AssertionError
SoftSpheres().compute(system, ("energy", "forces", "virial")).stress  # GPa
```

近邻列表是完整列表：每对原子从其中每个原子各出现一次，因此能量和维里取求和的一半。在[分子动力学](../running.md)中运行的计算器需要 `forces`，使用恒压器时还需要 `virial`。

## 检查计算器 { #checking-a-calculator }

`mdapy.calculators.testing.check_calculator(calculator, system)` 在一个小体系上检查实现，并抛出指明第一个未通过的检查及其最大偏差的 `AssertionError`。它检查：原子能量和原子维里之和等于总能量和总维里；力和维里与能量的有限差分一致；原子的平移、旋转和重新排序除了使矢量随之旋转和重排外不改变任何结果；沿 **a** 加倍的晶胞能量加倍；以及给出截断半径更大的近邻列表不改变任何结果。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `calculator` | `Calculator` | | | 要检查的计算器 |
| `system` | `System` | | | 计算器能处理的几十个原子 |
| `displacement` | float64 | 1e-4 | Å | 有限差分步长，也用作应变 |
| `rtol`、`atol` | float64 | 1e-6 | | 力和维里与有限差分比较的相对和绝对容差；其他比较的容差是固定的 |
| `num_atoms` | int32 | 3 | | 用有限差分检查力的原子数 |
| `seed` | int32 | 0 | | 随机旋转、平移和原子选取的种子 |

<!-- translated from 057577670f76 -->
