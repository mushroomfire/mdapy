# MDAPY 与 VASP

MDAPY 可以为 VASP 准备计算，并读取计算的结果。它写出 POSCAR，读取 CONTCAR 和 OUTCAR，把 VASP 作为计算器运行，还能把结果变成机器学习势的训练集。

```python
import numpy as np
from mdapy.build import add_vacuum, build_crystal
from mdapy.io import read, write

slab = add_vacuum(build_crystal("fcc", 3.52, elements="Ni", repeat=(2, 2, 4)), 10.0)
bottom = slab["positions"][:, 2] < 2.0
movable = np.repeat(~bottom[:, None], 3, axis=1)  # 固定底部的几层原子
write("POSCAR", slab.with_columns(movable=movable))  # 选择性动力学
read("POSCAR").table["movable"]  # 读回与写出一致
```

计算结束后，读取弛豫后的结构和各个离子步：

<!-- skip-test -->
```python
from mdapy.io import read_trajectory

relaxed = read("CONTCAR")
steps = read_trajectory("OUTCAR")  # 每个离子步，带能量、力、维里
```

## 两者之间传递什么 { #what-goes-between-them }

| VASP | MDAPY | 页面 |
|---|---|---|
| POSCAR、CONTCAR：选择性动力学（selective dynamics）、速度 | `mdapy.io.read`、`mdapy.io.write`；`movable` 和 `velocities` 列 | [VASP POSCAR](../../reference/formats/poscar.md) |
| OUTCAR：离子步、自由能 TOTEN、力、维里、收敛情况 | `mdapy.io.read`、`mdapy.io.read_trajectory` | [VASP OUTCAR](../../reference/formats/outcar.md)、[由 VASP 得到训练集](../../mlip/vasp.md) |
| vasprun.xml：每个离子步的同样内容 | `mdapy.io.read`、`mdapy.io.read_trajectory` | [VASP vasprun.xml](../../reference/formats/vasprun.md) |
| XDATCAR：弛豫和分子动力学中的原子位置 | `mdapy.io.read_trajectory` | [VASP XDATCAR](../../reference/formats/xdatcar.md) |
| CHGCAR、CHG、AECCAR、PARCHG、LOCPOT、ELFCAR：密度、磁化强度、势 | `mdapy.properties.electronic.read_volumetric` | [Cube 和 VASP 文件](../../dft/fields.md#cube-and-vasp-files) |
| 像作业脚本那样用命令运行的单点计算 | 计算器 `VASP` | [VASP 计算器](../../simulation/potentials/vasp.md) |

## 另见 { #see-also }

- [VASP wiki](https://www.vasp.at/wiki/)。

<!-- translated from 4db879c20e76 -->
