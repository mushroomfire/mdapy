# 有限温度下的弹性常数

`mdapy.properties.elastic.thermal_elastic_constants(qha, calculator, *,
method="quasi-harmonic", strain=5e-3, supercell=None, mesh=20,
displacement=0.01, max_force=1e-6, max_steps=5000, symmetry=None)` 给出晶体在[准谐计算](quasi-harmonic.md)各温度下的等温和绝热弹性常数。

<!-- skip-test -->
```python
import numpy as np
from mdapy.properties.elastic import thermal_elastic_constants
from mdapy.properties.phonons import primitive_cell
from mdapy.properties.thermodynamics import quasi_harmonic

cell = primitive_cell(crystal)  # 已弛豫，同声子计算
qha = quasi_harmonic(cell, potential, np.arange(0, 901, 100))
result = thermal_elastic_constants(qha, potential)
result.isothermal[:, 0, 0]  # 各温度下的 C11（GPa）
result.adiabatic[:, 3, 3]  # C44
fast = thermal_elastic_constants(qha, potential, method="quasi-static")
```

两种方法得到的铜的等温常数：

<!-- skip-test -->
```python
from mdapy.visualization import plot

t = qha.temperatures
with plot.style():
    fig, ax = plot.figure("single")
    for name, (i, j) in {"C11": (0, 0), "C12": (0, 1), "C44": (3, 3)}.items():
        (line,) = ax.plot(t, result.isothermal[:, i, j], marker="o", label=name)
        ax.plot(t, fast.isothermal[:, i, j], ":", color=line.get_color())
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Isothermal elastic constant (GPa)")
    ax.legend()
    plot.save(fig, "images/thermal-elastic", formats=("png",))
```

![铜在有限温度下的弹性常数](images/thermal-elastic.png)

*用 Mishin 等人 EAM 势函数的铜，准谐（实线）和准静态（点线）：晶体受热变软。准静态常数只包含热膨胀，软化较少；低温下零点振动使准谐常数略硬。*

某温度下的弹性常数是该温度体积下自由能对应变的二阶导数。它们在准谐网格中各温度体积附近的晶胞（两侧各多取两个）上计算，再用穿过这些晶胞的三次多项式给出各体积处的值。

- `"quasi-harmonic"`：自由能为静态能量加振动自由能，后者由每个应变晶胞的声子得到。每个晶胞需要 73 次声子计算，用 EAM 势函数时为几秒。
- `"quasi-static"`：仅用静态能量，在各温度的体积处计算；晶体仅因膨胀而变软。不计算声子，因此快得多，远低于熔点时接近准谐常数，接近熔点时则偏硬。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `qha` | `QuasiHarmonicResult` | | | 准谐计算结果，含其晶胞 |
| `calculator` | `Calculator` | | | 计算能量和力，同准谐计算 |
| `method` | str | `"quasi-harmonic"` | | `"quasi-harmonic"` 或 `"quasi-static"` |
| `strain` | float64 | 5e-3 | | 有限差分的 Lagrange 应变幅度 $h$ |
| `supercell`, `mesh`, `displacement` | | | | 应变晶胞声子的参数，同 [`phonons`](phonons.md) |
| `max_force` | float64 | 1e-6 | eV/Å | 每个应变晶胞中位置弛豫的收敛判据 |
| `max_steps` | int32 | 5000 | | 每次弛豫的最大步数 |
| `symmetry` | bool 或 `None` | `None` | | 对由对称操作可互相得到的每组应变只计算一个，并在声子计算中利用对称性，对称操作由 [spglib](../analysis/space-group.md) 找到：`True` 或 `False`；默认的 `None` 表示 `True` |

差分需要的 73 个应变中，立方晶体只需计算 12 个，hcp 需 36 个。用 [DFT](../dft/dft.md) 时，当各晶胞的长度相差不超过 5 % 时，所有应变晶胞用同一套 k 点网格，否则每个晶胞的应变晶胞用它自己的网格。应变晶胞沿用其晶胞的超胞以及力常数所指向的周期镜像，这样即使超胞比力常数的作用范围薄，其自由能也随应变平滑变化。

## 结果 { #results }

一个 `ThermalElasticResult`；数组是只读的。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `isothermal` | (T, 6, 6) float64 | GPa | 等温弹性常数 $C^T$，Voigt 顺序 xx、yy、zz、yz、xz、xy |
| `adiabatic` | (T, 6, 6) float64 | GPa | 绝热弹性常数 $C^S$，即声波的弹性常数 |
| `method` | str | | 所用方法 |

在压强下，这些常数是应力-应变系数，给出该压强下的声速和晶体的稳定性。

## 错误 { #errors }

当方法未知、应变不为正、结果不含晶胞、弛豫在 `max_steps` 内不收敛，或某应变晶胞有虚频时，`thermal_elastic_constants` 抛出 `InvalidParameter`。用准谐方法时，在以下情况它也会在计算应变晶胞的声子之前抛出该异常：某原子对在应变晶胞之间跨越计算器的截断半径，且自由能在该处的跳变超过它随应变变化量的 2 %（测量方式同 [`quasi_harmonic`](quasi-harmonic.md#crossing-the-cutoff)）。二阶导数会把这种跳变整个计入：对 NEP 以及未经平滑就截断的势函数，弹性常数会偏差 5 到 60 %。在截断半径处光滑的势函数可以避免此问题，或取一个使该原子对保持在同一侧的应变。

## 定义 { #definition }

网格中体积为 $V$ 的晶胞按 Lagrange 应变 $\eta$ 变形为 $\sqrt{1 + 2\eta}$，其位置弛豫，且

$$
C_{ij} = \frac{1}{V}\frac{\partial^2 F}{\partial\eta_i\,\partial\eta_j},
$$

其中 $i$ 和 $j$ 为 Voigt 分量 1 到 6（xx、yy、zz、yz、xz、xy），剪切取工程应变，用步长 $h$ 的中心差分；$F$ 为静态能量 $E$，除准静态方法外还包括温度 $T$ 下的振动自由能。在压强 $P$ 下，应力-应变系数为

$$
B_{ijkl} = C_{ijkl} - P(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk} - \delta_{ij}\delta_{kl}),
$$

这里用常数作为张量时的笛卡尔指标 $i, j, k, l$ 书写，$\delta_{ik}$ 在 $i = k$ 时为 1，否则为 0。设 $\alpha$ 为热膨胀张量（由网格晶胞随体积的变化得到），$\alpha_k$ 为其 Voigt 分量，$C_V$ 为晶胞的定容热容，则绝热常数 $C^S$ 由等温常数 $C^T$ 得到：

$$
C^S_{ij} = C^T_{ij} + \frac{T V \lambda_i\lambda_j}{C_V}, \qquad
\lambda_i = \sum_k C^T_{ik}\,\alpha_k
$$

（[Wallace (1972)](../reference/references.md#wallace1972)）。

<!-- translated from 37cac0392e1e -->
