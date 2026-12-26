# 编写计算器

如果 MDAPY 不支持你的模型，可以写一个小的类把它包装起来。这样，MDAPY 中凡是使用计算器的功能，例如能量最小化、分子动力学和性质计算，都能用你的模型。用 PyTorch 编写的模型，请改用 [`Torch`](torch.md)；已经有 ASE 计算器的模型，请改用 [`from_ase_calculator`](ase-calculators.md)。

这个类继承 `mdapy.calculators.Calculator`，需要有：

- 属性 `cutoff`、`elements` 和 `implemented`；
- 方法 `compute`，它必须接受 `neighbors=`。如果它返回维里，就必须同时返回盒子的体积 `volume`，MDAPY 要用它计算应力。

这些成员的含义和结果的单位，见[计算器接口](calculators.md#the-calculator-interface)。

下面的例子是一个软球对势，最后几行用 `check_calculator` 检查它，这个函数在[下文](#checking-a-calculator)介绍：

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
        close = neighbors.distances < self.cutoff  # 传入的列表截断半径可能更大
        i = neighbors.i[close]
        r, d = neighbors.vectors[close], neighbors.distances[close]
        x = 1.0 - d / self.cutoff
        g = 2.0 * self.epsilon * x / (self.cutoff * d)
        forces = np.zeros((len(system), 3))
        np.add.at(forces, i, -g[:, None] * r)  # 每个原子对从两个原子各列出一次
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
)  # 有检查没有通过时抛出 AssertionError
SoftSpheres().compute(system, ("energy", "forces", "virial")).stress  # GPa
```

这里的近邻列表是完整的列表：每个原子对出现两次，从两个原子各出现一次。所以，能量和维里是对列表求和的一半。

[分子动力学](../running.md)需要 `forces`，使用恒压器时还需要 `virial`。

## 检查计算器 { #checking-a-calculator }

力很容易算错，维里的符号也很容易写反。`mdapy.calculators.testing.check_calculator(calculator, system)` 用一个小体系找出这类错误。只要有一项检查没有通过，它就抛出 `AssertionError`，并说明是哪一项检查、最大的偏差是多少。它检查：

- `implemented` 中的每个性质都返回了，而且形状正确；
- 有维里时，`volume` 等于盒子的体积；
- 各原子的能量和维里加起来，等于总能量和总维里；
- 力和维里与能量的有限差分一致；
- 平移、旋转原子或改变原子的顺序以后，结果不变，只是矢量随之旋转、顺序随之改变；
- 如果盒子沿 **a** 是周期的，把晶胞沿 **a** 加倍，能量也加倍；
- 传给 `compute` 的近邻列表截断半径更大时，能量不变。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `calculator` | `Calculator` | | | 要检查的计算器 |
| `system` | `System` | | | 这个计算器能计算的体系，几十个原子即可 |
| `displacement` | float64 | 1e-4 | Å | 有限差分的步长。检查维里时，应变也取这个数 |
| `rtol`、`atol` | float64 | 1e-6 | | 与有限差分比较时的相对容差和绝对容差。其他检查的容差是固定的，不超过 1e-8 |
| `num_atoms` | int32 | 3 | | 对多少个原子的力做有限差分检查 |
| `seed` | int32 | 0 | | 随机数的种子，决定怎样旋转、平移、排列原子和选取原子 |

<!-- translated from d2207703079b -->
