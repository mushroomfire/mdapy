# MDAPY 与 LAMMPS

MDAPY 读写 LAMMPS 的 data 文件和 dump 文件，并通过 LAMMPS 的 Python 模块用其任意相互作用计算能量和力。

```python
from mdapy.build import build_crystal
from mdapy.io import read, write

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
write("copper.data", crystal)  # atom_style atomic，Cu 为类型 1
read("copper.data").table["element"]  # Cu，来自其质量后的注释
```

LAMMPS 输入从该文件开始，其 dump 读回为轨迹：

```text
units           metal
read_data       copper.data
pair_style      eam/alloy
pair_coeff      * * Cu.eam.alloy Cu
dump            1 all custom 100 dump.lammpstrj id type x y z vx vy vz
```

<!-- skip-test -->
```python
from mdapy.io import read_trajectory

with read_trajectory("dump.lammpstrj", elements=["Cu"]) as frames:
    last = frames[-1]  # 速度单位 Å/ps
```

## 两者之间传递什么 { #what-goes-between-them }

| LAMMPS | MDAPY | 页面 |
|---|---|---|
| data 文件（`read_data`、`write_data`） | `mdapy.io.read`、`mdapy.io.write`：atom style、速度、拓扑、type label、系数 | [LAMMPS data](../../reference/formats/lammps-data.md) |
| 文本 dump（`dump atom`、`dump custom`） | `mdapy.io.read_trajectory`、`mdapy.io.write` | [LAMMPS dump](../../reference/formats/lammps-dump.md) |
| 盒子：边界、倾斜因子、一般三斜盒子 | `Box.from_lammps`、`Box.to_lammps` | [模拟盒子](../box.md) |
| 任意 `pair_style` | 计算器 `LAMMPS` | [LAMMPS 计算器](../../simulation/potentials/lammps.md) |
| eam/alloy 格式的势函数 | `EAM` 读写它们 | [EAM](../../simulation/potentials/eam.md) |
| `replicate` | `mdapy.transform.replicate` | [周期复制与镜像](../build/transform.md) |

MDAPY 使用 LAMMPS 的 metal 单位；real 单位的 data 文件和 dump 文件在读写时换算。

## 另见 { #see-also }

- [LAMMPS 文档](https://docs.lammps.org/)。

<!-- translated from e7ca7700045f -->
