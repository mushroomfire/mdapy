# 有限温度下的弹性常数

晶体受热时变软。`thermal_elastic_constants` 计算[准谐计算](quasi-harmonic.md)中各个温度下的等温和绝热弹性常数，需要先完成这一准谐计算。它不需要分子动力学。在熔点附近，振动有很强的非谐性，应改用[分子动力学](md-elastic.md)。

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

下面绘制用两种方法计算的铜的等温弹性常数：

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

![有限温度下铜的弹性常数](images/thermal-elastic.png)

*铜的等温弹性常数随温度的变化，使用 Mishin 等人的 EAM 势函数，分别用准谐方法（实线）和准静态方法（点线）计算。准静态弹性常数只包含热膨胀，软化得较少。低温下，零点振动使准谐弹性常数略硬。*

## 两种方法 { #the-two-methods }

某一温度下的弹性常数是自由能对应变的二阶导数，在晶体于该温度下的体积处取值。

- **`"quasi-harmonic"`** 是默认方法，使用静态能量和振动自由能。它需要每个有应变的晶胞的声子。不利用对称性时，每个晶胞要做 73 次声子计算，使用 EAM 势函数需要几秒钟。
- **`"quasi-static"`** 只使用静态能量，因此晶体只因膨胀而变软。它不需要声子，所以快得多。远低于熔点时，结果接近准谐方法；接近熔点时，结果偏硬。

在准谐计算的晶胞中，MDAPY 选取体积与各温度下的体积相近的晶胞，计算它们的导数，再用体积的三次多项式拟合，得到每个温度的体积处的弹性常数。

## 参数 { #parameters }

`thermal_elastic_constants(qha, calculator, *, method="quasi-harmonic", strain=5e-3, supercell=None, mesh=20, displacement=0.01, max_force=1e-6, max_steps=5000, symmetry=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `qha` | `QuasiHarmonicResult` | | | [`quasi_harmonic`](quasi-harmonic.md) 的结果，包含其晶胞 |
| `calculator` | `Calculator` | | | 计算能量和力；请使用准谐计算所用的计算器 |
| `method` | str | `"quasi-harmonic"` | | `"quasi-harmonic"` 或 `"quasi-static"` |
| `strain` | float64 | 5e-3 | | 有限差分所用 Lagrange 应变的大小 $h$ |
| `supercell`、`mesh`、`displacement` | | | | 用于有应变的晶胞的声子，与 [`phonons`](phonons.md) 中相同 |
| `max_force` | float64 | 1e-6 | eV/Å | 弛豫有应变的晶胞中的原子后剩余的最大力 |
| `max_steps` | int32 | 5000 | | 每次弛豫的最大步数 |
| `symmetry` | bool 或 `None` | `None` | | 是否利用由 [spglib](../analysis/space-group.md) 找到的晶体对称操作来减少要计算的应变和声子。`None` 等同于 `True` |

利用对称性时，73 个有应变的晶胞中，立方晶体只需计算 12 个，hcp 只需计算 36 个。

有应变的晶胞沿用无应变晶胞的超胞，力常数也沿用相同的周期镜像。这样，即使超胞比力常数的作用范围还薄，自由能也随应变平滑变化。

使用 [DFT](../dft/dft.md) 时，如果各晶胞的边长相差不超过 5 %，所有有应变的晶胞共用一个 k 点网格。否则每个晶胞与由它产生的有应变的晶胞使用各自的网格。

## 结果 { #results }

函数返回 `ThermalElasticResult`，其中的数组只读。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `isothermal` | (T, 6, 6) float64 | GPa | 等温弹性常数 $C^T$，按 Voigt 顺序 xx、yy、zz、yz、xz、xy |
| `adiabatic` | (T, 6, 6) float64 | GPa | 绝热弹性常数 $C^S$，声速由它决定 |
| `method` | str | | 所用的方法 |

在压强下，弹性常数是应力–应变系数，它们决定该压强下晶体的声速和稳定性。

## 错误 { #errors }

以下情况 `thermal_elastic_constants` 抛出 `InvalidParameter`：

- `method` 未知，或 `strain` 不为正；
- `qha` 不包含晶胞；
- 弛豫在 `max_steps` 步内不收敛；
- 某个有应变的晶胞有虚频；
- 势函数在截断半径处不平滑，并且在两个有应变的晶胞之间，有一对原子越过截断半径（仅限准谐方法）。

在最后一种情况下，自由能在这对原子越过截断半径处发生跳变，这个跳变完全进入二阶导数。使用 NEP 模型或没有平滑处理就截断的势函数时，这可以使弹性常数改变 5 到 60 %。因此，如果跳变超过自由能随应变的变化的 2 %，MDAPY 会在计算有应变的晶胞的声子之前停止，衡量方法与 [`quasi_harmonic`](quasi-harmonic.md#crossing-the-cutoff) 相同。请使用在截断半径处平滑的势函数，或选择使这对原子始终处在截断半径同一侧的应变。

## 定义 { #definition }

体积为 $V$ 的晶胞按 Lagrange 应变 $\eta$ 变形，即乘以 $\sqrt{1 + 2\eta}$，其中的原子弛豫，于是

$$
C_{ij} = \frac{1}{V}\frac{\partial^2 F}{\partial\eta_i\,\partial\eta_j},
$$

其中 $i$ 和 $j$ 是 Voigt 分量 1 到 6（xx、yy、zz、yz、xz、xy），剪切采用工程应变。导数是步长为 $h$ 的中心差分。$F$ 是静态能量 $E$ 加上温度 $T$ 下的振动自由能。准静态方法只用 $E$。

在压强 $P$ 下，应力–应变系数为

$$
B_{ijkl} = C_{ijkl} - P(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk} - \delta_{ij}\delta_{kl}),
$$

这里使用笛卡尔下标 $i, j, k, l$。符号 $\delta_{ik}$ 在 $i = k$ 时为 1，否则为 0。

绝热弹性常数 $C^S$ 由等温弹性常数 $C^T$、晶胞的定容热容 $C_V$ 和热膨胀张量 $\alpha$（其 Voigt 分量为 $\alpha_k$）得到（[Wallace (1972)](../reference/references.md#wallace1972)）：

$$
C^S_{ij} = C^T_{ij} + \frac{T V \lambda_i\lambda_j}{C_V}, \qquad
\lambda_i = \sum_k C^T_{ik}\,\alpha_k.
$$

MDAPY 由晶胞形状随体积的变化得到 $\alpha$。

<!-- translated from b8234c1c8ce7 -->
