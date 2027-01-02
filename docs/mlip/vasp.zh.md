# 由 VASP 得到训练集

如果有已经完成的 VASP 计算，可以把其中的离子步变成 MIRAP、NEP 和其他机器学习势的训练集。MDAPY 从 OUTCAR 文件读取能量、力和维里，写成一个扩展 XYZ 文件：

<!-- skip-test -->
```python
from pathlib import Path
import numpy as np
from mdapy.io import read_trajectory, write

frames = [
    frame.with_info(converged=None)
    for outcar in sorted(Path("calculations").glob("*/OUTCAR"))
    for frame in read_trajectory(outcar)
    # 收敛的离子步，去掉力过大的那些
    if frame.info["converged"] and np.abs(frame["forces"]).max() <= 30.0
]
write("train.xyz", frames)  # 每个构型的能量、维里和力
```

脚本去掉了电子迭代没有收敛的离子步，以及有力分量超过 30 eV/Å 的离子步。

## 读取 { #reading }

MDAPY 把每个 OUTCAR 读成一条[轨迹](../structures/trajectory.md)，每个离子步是一帧。计算可以是单点计算、弛豫或分子动力学。每一帧包含：

| 位置 | 名称 | 含义 |
|---|---|---|
| 列 | `forces` | (N, 3)，单位 eV/Å，来自 `TOTAL-FORCE` |
| `info` | `energy` | 单位 eV，自由能 `TOTEN` |
| `info` | `virial` | (3, 3)，单位 eV，来自 `FORCE on cell =-STRESS`，前提是 VASP 计算了应力张量（ISIF ≥ 2） |
| `info` | `converged` | 电子迭代是否达到 EDIFF |

细节见 [`outcar`](../reference/formats/outcar.md) 格式的说明。如果手头是 vasprun.xml 文件，读取方法相同，得到的名称和单位也相同（见 [VASP vasprun.xml](../reference/formats/vasprun.md)）。

## 写出 { #writing }

在[扩展 XYZ](../reference/formats/extxyz.md) 文件中，每个构型的 `energy` 和 `virial` 写在注释行里，`forces` 是一列。mirap、GPUMD 和 torchnep 都能读取这种形式。脚本把 `converged` 设为 `None`，所以文件里没有它。

用这个文件训练之前，请先[检查构型](checks.md)。

<!-- translated from 36e1141b34df -->
