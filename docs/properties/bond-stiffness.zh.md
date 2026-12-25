# 键刚度

`mdapy.properties.phonons.bond_stiffness(data, *, cutoff, degree=1)` 用超胞中原子位移后受到的力，拟合晶体中沿键和垂直于键的弹簧，每对元素的弹簧刚度是键长的多项式。这些弹簧给出力常数，从而给出同样元素任意排列（如特殊准随机结构）的[声子](phonons.md)和振动自由能，只需其键长（[van de Walle and Ceder (2002)](../reference/references.md#vandewalle2002)）。

铜和镍的弹簧，来自纯金属、两种有序化合物和一个小的随机合金，各取三种尺寸，使键取若干种长度：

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

弹簧的力常数给出一个 108 原子随机合金的振动，它没有参与任何拟合，与完整计算的结果对比即可看出弹簧对它描述得有多好：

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

最近邻弹簧刚度随拟合中键长的变化：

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

![Cu–Ni 的键刚度](images/bond-stiffness.png)

*用 `EAM.zhou` 的铜和镍最近邻弹簧：沿键方向，键越短越硬，同一键长下铜原子之间比镍原子之间硬；垂直于键方向，数值小且为负。*

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `data` | (`System`, `System` 的 sequence) 的 sequence | | | 对每个晶体给出其晶胞（带 `element` 列，原子静止）和原子发生位移的超胞，各带以 eV/Å 为单位的 `forces` 列，如 [`displaced_supercells`](force-constants.md) 给出的超胞 |
| `cutoff` | float64 或 float64 的 array_like | | Å | 最长的键，或递增的各近邻壳层外半径，每个壳层有自己的弹簧；最后一个最大为每个超胞最短矢量的一半减 1e-3 Å |
| `degree` | int32 | 1 | | 键长多项式的次数 |

长度为 r 的键属于第一个半径不小于 r 的壳层；`cutoff=3.0` 时只有铜和镍的最近邻有弹簧。每个壳层中的每对元素有自己的多项式。d 次多项式需要至少 d + 1 种长度的键，可由上面那样其他尺寸的晶胞给出。单一尺寸的晶体对简单晶格的每个壳层只给出一种长度，此时应取 `degree=0`。每个晶体的构型按位置与其超胞对应，同 [`force_constants`](force-constants.md)，每个晶体的每个构型都进入同一个拟合。

## 结果 { #results }

`bond_stiffness` 返回一个 `BondStiffness`。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `pairs` | (str, str, int64) 的 tuple | 每组键的两个元素（按字母顺序）和从 0 起的壳层 |
| `shells` | (M,) float64 | 各壳层外半径（Å）；只读 |
| `degree` | int64 | 多项式次数 |
| `longitudinal` | (P, degree + 1) float64 | 各对沿键刚度的系数（eV/Å²），按长度（Å）的幂从低到高；只读 |
| `transverse` | (P, degree + 1) float64 | 垂直于键刚度的系数，同上；只读 |
| `lengths` | (P, 2) float64 | 拟合中各对的最短和最长键（Å），多项式在此范围内成立；只读 |
| `error` | float64 | 力的相对误差 |
| `stiffness(first, second, length)` | float64 数组的 tuple | 两种元素（顺序任意）在给定长度下沿键和垂直于键的刚度（eV/Å²） |
| `force_constants(cell, supercell=1)` | `ForceConstants` | 晶体各键弹簧的[力常数](force-constants.md)，在其晶胞或超胞中，超胞最短矢量的一半须大于最后一个壳层；其外为零，该半径即它们的 `cutoff` |

`error` 是弹簧未能包含的力的大小除以力的大小：即不是成对弹簧的相互作用（如 EAM 的多体力）以及非谐项。弹簧只包含壳层内的键，而长度的函数无法区分处于不同环境中长度相同的键，因此由它们得到的结构的熵和自由能，最好像上面那样用一个结构的完整计算来检验。超出 `lengths` 范围的长度属于外推。

## 错误 { #errors }

`bond_stiffness` 在下列情况抛出 `InvalidParameter`：

- 没有晶体，或某晶体没有构型；
- 晶胞没有原子或没有元素列；
- 某构型的盒子不是其晶胞超胞的盒子、没有力，或原子与超胞原子并非一一对应；
- 截断半径不是递增的正长度，或对某超胞过长；
- 截断半径内没有键；
- 次数不是从 0 起的整数；
- 某壳层中某对元素的键长种类少于该次数所需；
- 构型不能确定每一个系数。

`stiffness` 在长度超出最后一个壳层或不为正、以及某对元素在该长度所在壳层没有键时抛出它。晶胞没有元素列、存在弹簧未包含的某元素对与壳层的键、超胞无效或相对壳层过小时，`force_constants` 抛出它。

## 定义 { #definition }

从原子 $i$ 到原子 $j$、长度为 $r$、方向为 $\mathbf e$ 的键，是沿键刚度 $k_\parallel(r)$、垂直于键刚度 $k_\perp(r)$ 的弹簧：

$$
\Phi_{ij} = -\left[k_\parallel(r)\, \mathbf e \mathbf e^{\mathsf T}
+ k_\perp(r) \left(\mathbf 1 - \mathbf e \mathbf e^{\mathsf T}\right)\right],
\qquad
\Phi_{ii} = -\sum_{j \ne i} \Phi_{ij},
$$

其中 $\Phi_{ij}$ 是原子 $i$ 和 $j$ 之间的 $3 \times 3$ 力常数块，$\Phi_{ii}$ 是原子 $i$ 与自身的力常数块，求和遍及原子 $i$ 的键 $j$，$\mathbf 1$ 为 $3 \times 3$ 单位矩阵，$\mathbf e \mathbf e^{\mathsf T}$ 为向键方向的投影。每个刚度是长度的多项式，$k(r) = \sum_{q=0}^{d} c_q r^q$，次数为 $d$（`degree`），系数 $c_q$（`longitudinal` 和 `transverse`），每个壳层中每对元素一套。系数使所有构型上 $|\mathbf F - \mathbf F_\text{springs}|^2$ 之和尽可能小，$\mathbf F$ 为构型的力，$\mathbf F_\text{springs} = -\Phi \mathbf u$ 为弹簧在原子位移 $\mathbf u$ 处给出的力（[Wu et al. (2003)](../reference/references.md#wu2003)）。对对势 $\varphi(r)$（$\varphi'$ 和 $\varphi''$ 为其一阶和二阶导数），弹簧是精确的：$k_\parallel = \varphi''(r)$，$k_\perp = \varphi'(r)/r$，因此受拉的键抵抗转动。

!!! quote "请引用"

    使用这些弹簧时引用 [van de Walle and Ceder (2002)](../reference/references.md#vandewalle2002) 和 [Wu et al. (2003)](../reference/references.md#wu2003)。

<!-- translated from 9be363c0d470 -->
