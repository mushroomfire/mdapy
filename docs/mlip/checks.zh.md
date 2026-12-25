# 检查构型

从许多计算中汇集的训练集里常有少数会损害模型的构型：原子重叠，例如错误的周期折回或弛豫失败之后；合力不为零，例如未收敛的计算；以及缺失标签。`check_frames` 在训练之前逐个构型地找出它们。

<!-- files: ../examples/crconi -->
```python
import numpy as np
import polars as pl
from mdapy.calculators import EAM
from mdapy.io import read, write
from mdapy.mlip import check_frames
from mdapy.visualization import plot

# CrCoNi 合金的四十个构型，经随机扰动并用一个 EAM 标注
eam = EAM.zhou(["Cr", "Co", "Ni"])
sqs = read("SQS.xyz")  # 108 个原子
rng = np.random.default_rng(2)
frames = []
for k in range(40):
    x = sqs["positions"] + rng.normal(0, 0.1, (len(sqs), 3))
    if k == 12:
        x[0] = x[1] + [0.6, 0, 0]  # 一个原子叠在另一个原子上
    shaken = sqs.with_columns(positions=x)
    label = eam.compute(shaken, ("energy", "forces", "virial"))
    forces = label.forces + ([0.05, 0, 0] if k == 27 else 0)  # 未收敛
    virial = None if k == 33 else label.virial  # 缺失
    frames.append(
        shaken.with_columns(forces=forces).with_info(energy=label.energy, virial=virial)
    )

table = check_frames(frames)  # close=0.5 倍共价半径之和
bad = table.filter(
    pl.col("too_close")
    | (pl.col("net_force") > 1e-3)
    | ~(pl.col("has_energy") & pl.col("has_forces") & pl.col("has_virial"))
)
bad["frame"].to_list()  # [12, 27, 33]
write("clean.xyz", [f for k, f in enumerate(frames) if k not in bad["frame"]])

with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    near = table["closest"].to_numpy()  # 没有过近的原子对时为无穷大
    left.bar(table["frame"], np.where(np.isfinite(near), near, 0))
    left.axhline(0.5, color="0.5", ls="--", lw=0.8)
    left.set_ylim(0, 0.6)
    left.set_xlabel("frame")
    left.set_ylabel("closest pair / sum of covalent radii")
    right.semilogy(table["frame"], table["net_force"], "o")
    right.set_xlabel("frame")
    right.set_ylabel("net force (eV/Å)")
    plot.save(fig, "images/checks", formats=("png",))
```

![过近的原子和不为零的合力](images/checks.png)

*左：唯一一个有两个原子的距离小于其共价半径之和一半的构型；其他构型没有这么近的原子对。右：每个构型的合力，除了力沿 x 方向平移了 0.05 eV/Å 的那个构型（108 个原子合计 5.4 eV/Å）之外，其余都接近力的舍入误差。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `frames` | `System` 序列 | | 带 `element` 列的构型；其标签为 info 中的 `energy` 和 `virial` 以及 `forces` 列，与扩展 XYZ 训练集的存放方式相同 |
| `close` | float64 | 0.5 | 两个原子的距离小于其共价半径之和乘以该比例时为过近 |

## 结果 { #results }

一个 [polars](https://pola.rs) DataFrame，每个构型一行：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `frame` | int64 | | 构型的索引 |
| `atoms` | int64 | | 原子数 |
| `closest` | float64 | | 两个原子间距离与其共价半径之和的比值的最小值，仅在小于 `close` 时给出；否则为 inf |
| `too_close` | bool | | `closest` 是否小于 `close` |
| `net_force` | float64 | eV/Å | 所有力之和的长度；没有力时为 NaN |
| `has_energy`、`has_forces`、`has_virial` | bool | | 构型是否带有这些标签 |

共价半径取自 [Cordero et al. (2008)](../reference/references.md#cordero2008)。晶体或真空中团簇的合力为零：合力远高于力的舍入误差的构型，其中的力来自未收敛的计算，或来自另一个构型。

## 错误 { #errors }

当 `close` 不为正时，`check_frames` 抛出 `InvalidParameter`；当构型没有 `element` 列时，抛出 `MissingProperty`。

多个构型的最近原子对是同时查找的，[`set_num_threads`](../structures/parallelism.md) 的每个线程处理一个构型，结果与线程数无关。

## 另见 { #see-also }

- [模型误差](errors.md)。
- [不确定度与新颖度](uncertainty.md)。

<!-- translated from c52418a390ed -->
