# 由 VASP 得到训练集

VASP 计算的离子步连同能量、力和维里从 OUTCAR 文件中读出，几行代码就能变成 MIRAP、NEP 和其他机器学习势的扩展 XYZ 训练集：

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

## 读取 { #reading }

每个 OUTCAR 作为[轨迹](../structures/trajectory.md)读取，单点计算、弛豫或分子动力学的每个离子步为一帧，格式为 [`outcar`](../reference/formats/outcar.md)：

| 位置 | 名称 | 含义 |
|---|---|---|
| 列 | `forces` | (N, 3) eV/Å，`TOTAL-FORCE` |
| `info` | `energy` | eV，自由能 `TOTEN` |
| `info` | `virial` | (3, 3) eV，来自 `FORCE on cell =-STRESS`；仅当 VASP 计算了整个应力时（ISIF ≥ 2） |
| `info` | `converged` | 电子自洽循环是否达到 EDIFF |

## 写出 { #writing }

[扩展 XYZ](../reference/formats/extxyz.md) 文件把每个构型的 `energy` 和 `virial` 保存在注释行中，`forces` 保存为一列，mirap、GPUMD 和 torchnep 就是这样读取的。上面把 `converged` 设为 `None`，使文件中不写入它。

<!-- translated from 8ab598b1183c -->
