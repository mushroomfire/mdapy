# 对势

```python
from mdapy.calculators import LennardJones, Morse

# 氩和氪，epsilon 单位 eV，sigma 单位 Å，两者间的原子对按混合规则得到
lj = LennardJones({"Ar": (0.0104, 3.40), "Kr": (0.0140, 3.65)}, 8.5)
# 铜和镍，每对原子的 D0（eV）、alpha（1/Å）和 r0（Å）
morse = Morse(
    {
        "Cu": (0.3429, 1.3588, 2.866),
        "Ni": (0.4205, 1.4199, 2.780),
        ("Cu", "Ni"): (0.38, 1.39, 2.82),
    },
    7.0,
)
lj.elements, lj.cutoff
```

两种势函数中两个原子的能量随其间距的变化：

```python
import numpy as np
import mdapy
from mdapy.visualization import plot

distance = np.linspace(2.0, 8.0, 241)


def curve(potential, a, b):
    box = mdapy.Box(30.0, pbc=False)
    pairs = [
        mdapy.System([[0, 0, 0], [r, 0, 0]], box, elements=[a, b]) for r in distance
    ]
    return [potential.compute(pair, ("energy",)).energy for pair in pairs]


with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    for pair in (("Ar", "Ar"), ("Ar", "Kr"), ("Kr", "Kr")):
        left.plot(distance, 1000 * np.array(curve(lj, *pair)), label="–".join(pair))
    left.set(xlabel="Distance (Å)", ylabel="Energy (meV)", ylim=(-16, 10), xlim=(3, 8))
    left.legend()
    for pair in (("Cu", "Cu"), ("Cu", "Ni"), ("Ni", "Ni")):
        right.plot(distance, curve(morse, *pair), label="–".join(pair))
    right.set(xlabel="Distance (Å)", ylabel="Energy (eV)", ylim=(-0.5, 0.6))
    right.legend()
    plot.save(fig, "images/pair-potentials", formats=("png",))
```

![Lennard-Jones 势和 Morse 势中一对原子的能量](images/pair-potentials.png)

*氩和氪的 Lennard-Jones 势（两者间的原子对按几何平均混合），以及铜和镍的 Morse 势：每对原子分别在 2^(1/6) σ 处或 r0 处能量最低，阱深为 ε 或 D0。*

`LennardJones(parameters, cutoff, *, mixing="geometric", shift=False)` 和 `Morse(parameters, cutoff, *, shift=False)` 是为每对元素给定参数的对势，计算方式与 LAMMPS 的 `pair_style lj/cut` 和 `pair_style morse` 相同。其能量在原子对的截断半径以内为

$$
E_{LJ}(r) = 4 \varepsilon \left[ \left( \frac{\sigma}{r} \right)^{12} -
\left( \frac{\sigma}{r} \right)^{6} \right], \qquad
E_{M}(r) = D_0 \left[ e^{-2 \alpha (r - r_0)} - 2 e^{-\alpha (r - r_0)} \right]
$$

超出则为零。

## 参数 { #parameters }

| 参数 | 类型 | 含义 |
|---|---|---|
| `parameters` | 映射；`LennardJones` 也可为 float64 序列 | 以一个元素为键时，是它与自身组成的原子对的参数；以两个元素的元组（如 `("Cu", "Ni")`）为键时，是该原子对的参数：`LennardJones` 为 (ε, σ) 或 (ε, σ, cutoff)，`Morse` 为 (D0, α, r0) 或 (D0, α, r0, cutoff) |
| `cutoff` | float64 | 未单独给出截断半径的原子对的截断半径，单位 Å |
| `mixing` | str | 仅 `LennardJones`：单独给出的两种元素之间如何混合，同 `pair_modify mix`：`"geometric"`（ε、σ 和截断半径）、`"arithmetic"`（ε 几何平均，σ 和截断半径算术平均，即 Lorentz–Berthelot）或 `"sixthpower"` |
| `shift` | bool | 从每对原子的能量中减去其截断处的能量，同 `pair_modify shift yes`，使能量在该处趋于零 |
| `device` | str | `"cpu"`，或用 `"cuda"` 在 NVIDIA GPU 上计算：见[在 GPU 上](../gpu.md) |
| `precision` | str 或 `None` | 在 GPU 上为 `"mixed"`（默认）或 `"double"`；CPU 只以双精度计算 |

`LennardJones((ε, σ), cutoff)`（只给数值）表示一种任意元素的原子：它可计算没有元素的体系。

Morse 参数不做混合：这些元素的每对原子都需要自己的参数，与 LAMMPS 一致。以元组给出的原子对按原样使用；某个元素既单独给出又作为自身原子对给出时，两处的数值必须相同。

| 属性 | 类型 | 含义 |
|---|---|---|
| `elements` | str 元组或 `None` | 元素，按参数中的顺序；只有一种原子时为 `None` |
| `cutoffs` | (E, E) float64 | 每对元素的截断半径，单位 Å |
| `cutoff` | float64 | 其中最大者 |
| `epsilon`、`sigma` | (E, E) float64 | 仅 `LennardJones`：混合后每对原子的参数 |

每对原子的能量和维里由两个原子平分。这些计算器不包含 LAMMPS 的长程修正（`pair_modify tail`）和成键近邻的权重（`special_bonds`）。

## Uhlenbeck–Ford 模型 { #the-uhlenbeckford-model }

`UhlenbeckFord(parameters, cutoff, *, mixing="geometric", shift=False)` 是 LAMMPS `pair_style ufm` 的 Uhlenbeck–Ford 模型，一种作用范围有限的软排斥，

$$
E_{UF}(r) = -\varepsilon \ln\left(1 - e^{-r^2/\sigma^2}\right),
$$

其中 ε 单位为 eV，σ 单位为 Å；它是[自由能](../../properties/free-energy.md#definition)计算的参考液体，其自身的自由能是已知的（[Paula Leite et al. (2016)](../../reference/references.md#paulaleite2016)）。它的参数、混合和平移与 `LennardJones` 相同：对一个元素或一对元素给出 (ε, σ) 或 (ε, σ, cutoff)，或只给数值表示任意原子。

```python
from mdapy.calculators import UhlenbeckFord

model = UhlenbeckFord((1.29, 1.5), 6.0)  # ε = 300 K 下的 50 kT，σ = 1.5 Å
```

## ZBL 排斥 { #the-zbl-repulsion }

`ZBL(elements, inner, cutoff)` 是 [Ziegler et al. (1985)](../../reference/references.md#ziegler1985) 的两个原子核的通用屏蔽排斥，同 LAMMPS 的 `pair_style zbl`：

$$
E_{ZBL}(r) = \frac{Z_i Z_j e^2}{4 \pi \varepsilon_0 r}\, \phi(r / a), \qquad
a = \frac{0.46850\ \text{Å}}{Z_i^{0.23} + Z_j^{0.23}},
$$

$$
\phi(x) = 0.18175\, e^{-3.19980 x} + 0.50986\, e^{-0.94229 x}
+ 0.28022\, e^{-0.40290 x} + 0.02817\, e^{-0.20162 x},
$$

其中 $Z_i$ 和 $Z_j$ 是两种元素的原子序数。从 `inner` 到 `cutoff`，加上一个关于 $r - r_\text{inner}$ 的多项式，使能量及其前两阶导数在截断处为零。它描述原子靠得比固体中近得多时的排斥，例如辐照损伤级联中相距零点几埃，多数势函数在此处没有经过拟合：把它[叠加](overlay.md)到势函数上即可处理近距离碰撞，`cutoff` 要小于晶体的最近邻距离。

```python
from mdapy.calculators import ZBL

zbl = ZBL(["Cu", "Ni"], 1.0, 2.0)  # 在 1 到 2 Å 之间关闭
```

| 参数 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `elements` | str 序列 | | 元素，其原子序数即原子核电荷 |
| `inner` | float64 | Å | 开始关闭的距离 |
| `cutoff` | float64 | Å | 超过该距离时为零，大于 `inner` |
| `device`、`precision` | str | | 同其他计算器 |

它的属性有 `elements`、`inner`、`cutoffs` 和 `cutoff`。

## 错误 { #errors }

在以下情况下这些计算器抛出 `InvalidParameter`：参数不是带条目的映射，键不是元素或元素对，数值个数不对或非有限，ε 或 D0 为负，σ、α 或 r0 不为正，截断半径不为正，混合规则未知，同一原子对给出两次且数值不同，某对元素没有参数，以及原子的元素没有参数。当元素不是由不同元素组成的序列，或 `inner` 不是小于截断半径的正数时，`ZBL` 抛出该异常。

!!! quote "请引用"
    [Jones (1924)](../../reference/references.md#jones1924)、[Morse (1929)](../../reference/references.md#morse1929) 或 [Ziegler et al. (1985)](../../reference/references.md#ziegler1985)，以及参数来源的论文。

<!-- translated from 991be0eec1b3 -->
