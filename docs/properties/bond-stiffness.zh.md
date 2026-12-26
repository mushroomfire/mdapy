# 键刚度

`bond_stiffness` 用沿键和垂直于键的弹簧描述合金的振动。弹簧的刚度只取决于两个元素和键长，由少数几个小晶体中的力拟合得到。有了这些弹簧，就能得到同样元素的任何其他原子排列的力常数，进而得到其[声子](phonons.md)和振动自由能（[van de Walle 和 Ceder (2002)](../reference/references.md#vandewalle2002)）。这对特殊准随机结构等大的无序晶胞很有用，因为直接计算它们的声子需要很多次力的计算。

示例拟合铜和镍。数据来自两种纯金属、两种有序化合物和一个小的随机合金。每种都在三个尺寸下计算，使键有多个长度：

```python
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.properties.phonons import bond_stiffness, displaced_supercells, phonons
from mdapy.simulation import minimize

potential = EAM.zhou(["Cu", "Ni"])


def relaxed(system, cell="full"):
    return minimize(
        system, potential, cell=cell, max_force=1e-8, max_stress=1e-7
    ).system


def with_forces(frames):
    return [
        f.with_columns(forces=potential.compute(f, ("forces",)).forces) for f in frames
    ]


alloy = random_alloy(
    build_crystal("fcc", 3.57, elements="Cu", repeat=2), {"Cu": 0.5, "Ni": 0.5}, seed=5
)
crystals = [
    (relaxed(build_crystal("fcc", 3.615, elements="Cu")), 3),
    (relaxed(build_crystal("fcc", 3.52, elements="Ni")), 3),
    (relaxed(build_crystal("l1_2", 3.59, elements=("Cu", "Ni"))), 3),
    (relaxed(build_crystal("l1_2", 3.55, elements=("Ni", "Cu"))), 3),
    (relaxed(alloy), 2),
]
data = []
for cell, supercell in crystals:
    for scale in (0.98, 1.0, 1.02):
        sized = cell.with_box(cell.box.matrix * scale).with_columns(
            positions=cell["positions"] * scale
        )
        sized = relaxed(sized, cell=None)  # 该尺寸下静止的原子
        moved = displaced_supercells(
            sized, supercell=supercell, method="random", seed=1
        )
        data.append((sized, with_forces(moved)))

springs = bond_stiffness(data, cutoff=(3.0, 4.0))  # 最近邻和次近邻
springs.error  # 0.027：弹簧未能包含的力
springs.stiffness("Cu", "Ni", 2.53)  # 沿键和垂直于键，eV/Å²
```

用一个没有参与拟合的排列检验这些弹簧。这里用 108 个原子的随机合金，把由弹簧得到的振动熵与完整计算的结果比较：

```python
from mdapy import units

sqs = relaxed(
    random_alloy(
        build_crystal("fcc", 3.57, elements="Cu", repeat=3),
        {"Cu": 0.5, "Ni": 0.5},
        seed=2,
    )
)
model = springs.force_constants(sqs).phonons().thermal([300.0], mesh=4)
full = phonons(sqs, potential, supercell=1, symmetry=False).thermal([300.0], mesh=4)
model.entropy / units.BOLTZMANN, full.entropy / units.BOLTZMANN  # 每原子 3.496、3.479
```

绘制拟合所含键长范围内最近邻的刚度：

```python
import numpy as np
from mdapy.visualization import plot

with plot.style():
    fig, (along, across) = plot.figure("single", ncols=2, sharex=True)
    for k, (first, second, shell) in enumerate(springs.pairs):
        if shell:
            continue
        lengths = np.linspace(*springs.lengths[k], 50)
        k_l, k_t = springs.stiffness(first, second, lengths)
        along.plot(lengths, k_l, label=f"{first}–{second}")
        across.plot(lengths, k_t)
    along.set(xlabel="Bond length (Å)", ylabel="Along the bond (eV/Å²)")
    across.set(xlabel="Bond length (Å)", ylabel="Across the bond (eV/Å²)")
    along.legend(frameon=False)
    plot.save(fig, "images/bond-stiffness", formats=("png",))
```

![Cu–Cu、Cu–Ni 和 Ni–Ni 键沿键和垂直于键的刚度随键长的变化](images/bond-stiffness.png)

*使用 `EAM.zhou` 的铜和镍中最近邻之间的弹簧。左：沿键的刚度。它随键长增大而减小；键长相同时，铜原子之间的刚度大于镍原子之间的刚度。右：垂直于键的刚度，数值很小，且为负。*

## 参数 { #parameters }

`bond_stiffness(data, *, cutoff, degree=1)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `data` | (`System`, `System` 的序列) 的序列 | | | 每个晶体一对：它的晶胞，以及由它构成、其中原子有位移的超胞。晶胞带有 `element` 列，其中的原子处于静止位置。超胞带有 `forces` 列，单位 eV/Å。可以用 [`displaced_supercells`](force-constants.md) 生成 |
| `cutoff` | float64 或 float64 的 array_like | | Å | 最长的键；或几个近邻壳层依次增大的外半径，每个壳层有自己的弹簧。最后一个值必须比每个超胞最短矢量的一半至少小 1e-3 Å |
| `degree` | int32 | 1 | | 以键长为变量的多项式的次数 |

**晶体。** 晶胞在各方向都周期，或者是二维薄片。所有晶体的所有构型一起参与一次拟合。每个晶体可以有自己的超胞；它的各构型按原子位置与该超胞对应，与 [`force_constants`](force-constants.md) 相同。

**壳层。** 一根键属于第一个半径不小于其长度的壳层。每个壳层中的每对元素都有自己的多项式。使用 `cutoff=3.0` 时，铜和镍中只有最近邻之间有弹簧。

**次数。** d 次多项式至少需要 d + 1 种不同长度的键。像示例那样使用不同尺寸的晶胞，就能得到这些长度。对只有一个尺寸的简单晶体，同一壳层中所有键的长度相同，这时请使用 `degree=0`。

## 结果 { #results }

`bond_stiffness` 返回 `BondStiffness`，其中的数组都只读。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `pairs` | (str, str, int64) 的元组 | 每组键的两个元素（按字母顺序）和壳层编号（从 0 开始） |
| `shells` | (M,) float64 | 每个壳层的外半径，单位 Å |
| `degree` | int64 | 多项式的次数 |
| `longitudinal` | (P, degree + 1) float64 | 每对元素沿键刚度的多项式系数，键长单位为 Å，刚度单位为 eV/Å²。常数项在最前 |
| `transverse` | (P, degree + 1) float64 | 垂直于键的刚度的系数，形式相同 |
| `lengths` | (P, 2) float64 | 拟合中每对元素最短和最长的键，单位 Å |
| `error` | float64 | 力的相对误差：弹簧未能包含的部分的范数除以力的范数 |
| `stiffness(first, second, length)` | float64 数组的元组 | 给定长度的键沿键和垂直于键的刚度，单位 eV/Å²，两个元素的顺序任意 |
| `force_constants(cell, supercell=1)` | `ForceConstants` | 使用这些弹簧时晶体的[力常数](force-constants.md)。超胞最短矢量的一半必须大于最后一个壳层的半径。超出该壳层的力常数为零，该壳层的半径就是它们的 `cutoff` |

**弹簧有多好？**弹簧不包含所有不是作用在原子对之间的力，例如 EAM 势函数中的多体部分，也不包含非谐力和比最后一个壳层更长的键。它们也不能区分处于不同环境但长度相同的键。因此，请像上面那样，至少对一个结构把熵或自由能与完整计算比较。在 `lengths` 的范围以外，多项式是外推的。

## 错误 { #errors }

以下情况 `bond_stiffness` 抛出 `InvalidParameter`：

- 没有晶体，或某个晶体没有构型；
- 某个晶胞没有原子或没有 `element` 列；
- 某个构型没有力，或它的盒子不是相应晶胞的超胞的盒子，或它的原子不能与超胞的原子一一对应；
- `cutoff` 不是正值或不是依次增大，或对某个超胞来说太长；
- 没有比截断半径更短的键；
- `degree` 不是大于等于 0 的整数；
- 某个壳层中某对元素的键，不同长度的数目少于该次数所需的数目；
- 这些构型不能确定所有系数。

长度不是正值或超出最后一个壳层，或两个元素在该长度所属的壳层中没有键时，`stiffness` 抛出该异常。晶胞没有 `element` 列，或某根键的元素和壳层不在拟合之中，或超胞无效或对这些壳层来说太小时，`force_constants` 抛出该异常。

## 定义 { #definition }

从原子 $i$ 到原子 $j$、长度为 $r$、方向为 $\mathbf e$ 的键是一根弹簧，沿键的刚度为 $k_\parallel(r)$，垂直于键的刚度为 $k_\perp(r)$。力常数为

$$
\Phi_{ij} = -\left[k_\parallel(r)\, \mathbf e \mathbf e^{\mathsf T}
+ k_\perp(r) \left(\mathbf 1 - \mathbf e \mathbf e^{\mathsf T}\right)\right],
\qquad
\Phi_{ii} = -\sum_{j \ne i} \Phi_{ij},
$$

其中 $\Phi_{ij}$ 是原子 $i$ 与 $j$ 之间 $3 \times 3$ 的力常数块，$\Phi_{ii}$ 是原子 $i$ 与自身的力常数块。$\mathbf 1$ 是 $3 \times 3$ 单位矩阵，$\mathbf e \mathbf e^{\mathsf T}$ 是到键方向的投影。

每个刚度是键长的 $d$ 次多项式 $k(r) = \sum_{q=0}^{d} c_q r^q$。系数 $c_q$ 使 $|\mathbf F - \mathbf F_\text{springs}|^2$ 对所有构型之和最小（[Wu 等 (2003)](../reference/references.md#wu2003)）。这里 $\mathbf F$ 是各构型中的力，$\mathbf F_\text{springs} = -\Phi \mathbf u$ 是原子位移为 $\mathbf u$ 时弹簧的力。

对于对势 $\varphi(r)$，弹簧是精确的，$k_\parallel = \varphi''(r)$，$k_\perp = \varphi'(r)/r$。因此，受拉的键会抵抗转动。

!!! quote "请引用"

    使用这些弹簧时，请引用 [van de Walle 和 Ceder (2002)](../reference/references.md#vandewalle2002) 和 [Wu 等 (2003)](../reference/references.md#wu2003)。

<!-- translated from 7ea117883b5a -->
