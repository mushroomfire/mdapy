# MDAPY 与 GPUMD

MDAPY 可以写出 GPUMD 模拟起始用的 `model.xyz`，也可以读取 GPUMD 写出的扩展 XYZ 文件。它还能用 GPUMD 训练的 NEP 势函数做计算，并为这些势函数构建训练集。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.io import write

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
rng = np.random.default_rng(0)
upper = crystal["positions"][:, 2] > crystal.box.matrix[2, 2] / 2
crystal = crystal.with_columns(
    velocities=rng.normal(0.0, 2.0, (len(crystal), 3)),  # Å/ps
    group=upper.astype(np.int64),  # 一种分组方式：下半 0，上半 1
)
write("model.xyz", crystal)
# Properties=species:S:1:pos:R:3:vel:R:3:group:I:1，速度单位 Å/fs
```

模拟结束后，读取轨迹，并用同一个势函数做计算：

<!-- skip-test -->
```python
from mdapy.calculators import NEP
from mdapy.io import read_trajectory

with read_trajectory("dump.xyz") as frames:  # 来自 dump_exyz
    last = frames[-1]
potential = NEP("nep.txt")
potential.compute(last, ("energy", "forces", "virial"))
```

## 两者之间传递什么 { #what-goes-between-them }

| GPUMD | MDAPY | 页面 |
|---|---|---|
| `model.xyz`：`species`、`pos`、`mass`、`charge`、`vel`（Å/fs）、`group` | 用 `mdapy.io.write` 写出扩展 XYZ：`element`、`positions`、`mass`、`charge`、`velocities`（Å/ps）、`group` | [扩展 XYZ](../../reference/formats/extxyz.md) |
| `dump_exyz`、`train.xyz`、`test.xyz` | `mdapy.io.read_trajectory` | [扩展 XYZ](../../reference/formats/extxyz.md) |
| NEP 势函数，`nep.txt` | 计算器 `NEP` | [NEP](../../simulation/potentials/nep.md) |
| 训练集 | 把 OUTCAR 转成扩展 XYZ、挑选构型、生成扰动结构 | [由 VASP 得到训练集](../../mlip/vasp.md) |

- **GPUMD 的要求。** GPUMD 至少需要两个原子和一个 `Lattice`。MDAPY 总是写出 `Lattice`。
- **分组。** 每个原子一个整数的 `group` 列就是一种分组方式。如果有 k 种分组方式，就给每个原子 k 个整数，写出时为 `group:I:k`。
- **原点。** GPUMD 的盒子没有原点。如果盒子的原点不是零，MDAPY 会写出 `Origin`，而 GPUMD 忽略它。

## 另见 { #see-also }

- [GPUMD 文档](https://gpumd.org/)。

<!-- translated from ee16848f35bf -->
