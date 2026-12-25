# 检查构型

几个坏构型就足以毁掉一个模型，而从许多计算中收集来的训练集往往就混有一些。弛豫失败或者卷回盒内时出错，会让原子重叠。计算没有收敛，力之和可能不为零。有时还会缺少标签。`check_frames` 可以在训练之前找出这样的构型。

下面的例子故意弄坏了 CrCoNi 合金四十个构型中的三个：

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

*左：构型 12 中最近的一对原子的距离，除以它们的共价半径之和。其他构型中没有低于界限 0.5 的原子对。右：每个构型的合力。构型 27 中所有的力都沿 x 平移了 0.05 eV/Å，108 个原子加起来就是 5.4 eV/Å。其他构型的合力只是舍入误差。*

## 参数 { #parameters }

`check_frames(frames, *, close=0.5)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `frames` | `System` 序列 | | 带 `element` 列的构型。标签是 info 中的 `energy` 和 `virial` 以及 `forces` 列，与扩展 XYZ 训练集一样 |
| `close` | float64 | 0.5 | 两个原子的距离小于共价半径之和的这个比例时，就算过近（[Cordero et al. 2008](../reference/references.md#cordero2008)） |

## 结果 { #results }

`check_frames` 返回一个 [polars](https://pola.rs) DataFrame，每个构型一行：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `frame` | int64 | | 构型的索引 |
| `atoms` | int64 | | 原子数 |
| `closest` | float64 | | 最近的一对原子的距离除以它们的共价半径之和，只在小于 `close` 时给出，否则为无穷大 |
| `too_close` | bool | | `closest` 是否小于 `close` |
| `net_force` | float64 | eV/Å | 所有力之和（合力）的大小，没有力时为 NaN |
| `has_energy`、`has_forces`、`has_virial` | bool | | 构型是否带有这些标签 |

**怎样看 `net_force`。** 在晶体或真空中的团簇里，所有力之和必须为零。如果这个和远大于舍入误差，要么计算没有收敛，要么这些力属于另一个构型。反过来，和为零并不能证明计算已经收敛，因为 MDAPY 的 DFT 和其他一些程序会从力中减去合力。对于 VASP，请看 [MDAPY 读取的构型](vasp.md)的 info 中的 `converged`。

MDAPY 同时检查多个构型，每个[线程](../structures/parallelism.md)一个。结果与线程数无关。

## 错误 { #errors }

`close` 不是正数时，`check_frames` 抛出 `InvalidParameter`。有构型缺少 `element` 列时，它抛出 `MissingProperty`。

## 另见 { #see-also }

- [模型误差](errors.md)找出训练好的模型描述得不好的构型。问题也可能出在它们的标签上。
- [不确定度与新颖度](uncertainty.md)找出模型没有学过的构型。

<!-- translated from 03e28aa9e2f0 -->
