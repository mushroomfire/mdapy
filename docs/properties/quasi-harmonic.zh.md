# 准谐近似

`mdapy.properties.thermodynamics.quasi_harmonic(system, calculator, temperatures, *,
volumes=None, pressures=None, pressure=0.0, supercell=None, mesh=20,
displacement=0.01, max_force=1e-6, max_stress=1e-4, max_steps=5000, symmetry=None,
electrons=False)` 由晶体在几个体积下的[声子](phonons.md)给出其在有限温度下的热膨胀、体积模量、热容和 Gibbs 能量。

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.properties.phonons import primitive_cell
from mdapy.properties.thermodynamics import quasi_harmonic
from mdapy.simulation import minimize

crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"),
    potential,
    cell="full",
    max_stress=1e-4,
).system
result = quasi_harmonic(primitive_cell(crystal), potential, np.arange(0, 1001, 50))
result.volume  # 各温度下每原子 Å³
result.thermal_expansion / 3  # 线热膨胀系数，1/K
result.bulk_modulus  # GPa
result.heat_capacity  # C_P，每原子 eV/K
```

铜的晶格常数（其立方胞含四个原子）和线热膨胀系数：

<!-- skip-test -->
```python
from mdapy.visualization import plot

t = result.temperatures
with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    left.plot(t, (4 * result.volume) ** (1 / 3), marker="o")
    left.set_xlabel("Temperature (K)")
    left.set_ylabel("Lattice parameter (Å)")
    right.plot(t, result.thermal_expansion / 3 * 1e6, marker="o")
    right.set_xlabel("Temperature (K)")
    right.set_ylabel(r"Linear thermal expansion ($10^{-6}$/K)")
    plot.save(fig, "images/quasi-harmonic", formats=("png",))
```

![铜的热膨胀](images/quasi-harmonic.png)

*用 Mishin 等人 EAM 势函数的铜：0 K 时零点振动已使晶格比静态值 3.615 Å 略宽；起初随着振动冻结而增长缓慢，之后近似线性增长。膨胀系数从 0 上升，在 Debye 温度以上仍缓慢增大。*

在每个体积下，盒子保持体积不变而形状和原子位置弛豫，使形状随体积变化的晶体（如 c/a 可变的 hcp）在每个体积下取最优形状；然后由声子给出振动自由能。体积必须包含每个温度下的平衡体积：默认值为 `system` 体积的 0.97 到 1.09 倍，可覆盖到大多数金属的熔点。也可不给体积而给 `pressures`，在各压强下弛豫盒子和原子位置。网格的晶胞会保留下来，用于[有限温度下的弹性常数](thermal-elastic.md)。

准谐近似只通过频率随体积的变化计入非谐性，略去了其余的非谐振动，因此远低于熔点时成立；接近熔点时需要分子动力学。体积模量由穿过各体积的拟合曲线的曲率得到；默认九个体积时精度约 1 %。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体的晶胞（每个方向都周期）或[二维薄片](sheets.md#quasi-harmonic-approximation)的晶胞，带 `element` 或 `mass` 列；最好已弛豫且为原胞 |
| `calculator` | `Calculator` | | | 计算能量和力 |
| `temperatures` | (T,) float64 | | K | 温度，非负 |
| `volumes` | (V,) float64 | 0.97 到 1.09 的 9 个值 | | 声子计算的体积（与 `system` 体积之比）；五个或更多。用 [DFT](../dft/dft.md) 时，当长度变化不超过 5 % 时各体积都用 `system` 的 k 点网格，否则各自用 `kspacing` 的网格 |
| `pressures` | (V,) float64 | | GPa | 代替体积：盒子和原子位置在其下弛豫的压强；五个或更多 |
| `pressure` | float64 | 0 | GPa | 压强 $P$ |
| `supercell` | int32 或 (3,) int32 | | | 声子计算所用晶胞的重复数，同 [`phonons`](phonons.md) |
| `mesh` | int32 或 (3,) int32 | 20 | | 热学性质沿各倒格矢的波矢数 |
| `displacement` | float64 | 0.01 | Å | 求力常数时原子的位移 |
| `max_force` | float64 | 1e-6 | eV/Å | 各体积下弛豫的收敛判据 |
| `max_stress` | float64 | 1e-4 | GPa | 盒子弛豫的收敛判据 |
| `max_steps` | int32 | 5000 | | 每次弛豫的最大步数 |
| `symmetry` | bool 或 `None` | `None` | | 在声子计算中使用晶体的对称操作（由 [spglib](../analysis/space-group.md) 找到），同 [`phonons`](phonons.md)：`True` 或 `False`；默认的 `None` 表示 `True` |
| `electrons` | bool | `False` | | 同时计入各体积下越过费米能级激发的电子，由每个弛豫晶胞的态密度得到（[见下文](#electrons)）；需要计算器 [`DFT`](../dft/dft.md) |

## 结果 { #results }

返回一个 `QuasiHarmonicResult`，各量均按每原子计；数组是只读的。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `pressure` | float64 | GPa | 压强 |
| `volume` | (T,) float64 | Å³ | 平衡体积 $V(T)$ |
| `gibbs_energy` | (T,) float64 | eV | Gibbs 能量 $G(T, P)$ |
| `entropy` | (T,) float64 | eV/K | 熵 $S$ |
| `bulk_modulus` | (T,) float64 | GPa | 等温体积模量 $B_T$ |
| `thermal_expansion` | (T,) float64 | 1/K | 体积热膨胀系数 $\alpha$；其三分之一是立方晶体的线膨胀系数 |
| `heat_capacity` | (T,) float64 | eV/K | 定压热容 $C_P$ |
| `volumes` | (V,) float64 | Å³ | 声子计算的体积 |
| `energies` | (V,) float64 | eV | 各体积下的静态能量 |
| `free_energies` | (V, T) float64 | eV | 各体积和温度下的振动自由能 |
| `cells` | `System` 的元组 | | 各体积下弛豫后的晶胞 |
| `electronic_free_energies` | (V, T) float64 或 `None` | eV | 给出 `electrons` 时，各体积和温度下激发电子的自由能 |

### 电子 { #electrons }

在金属中，越过费米能级激发的电子对自由能、熵和热容有贡献，并通过其自由能随体积的变化影响膨胀；过渡金属中影响最大，因为其 d 带在费米能级处有很多态。给 `electrons=True` 和计算器 `DFT` 时，每个弛豫晶胞还按其自洽场的态密度给出其[电子的热学性质](../dft/bands.md#electrons-at-a-temperature)：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(500.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)
result = quasi_harmonic(primitive_cell(crystal), dft, np.arange(0, 1501, 100),
                        supercell=3, electrons=True)  # fmt: skip
result.electronic_free_energies  # 各体积和温度下每原子 eV
```

静态能量是计算器展宽下的自由能，其中已经包含了一部分温度相当于展宽宽度时的电子自由能：应采用 Marzari 和 Vanderbilt 或 Methfessel 和 Paxton 的展宽（其自由能接近 0 K 时的能量），而不要用 Fermi 和 Dirac 或 Gauss 展宽。

## 错误 { #errors }

在下列情况 `quasi_harmonic` 抛出 `InvalidParameter`：盒子既非每个方向都周期也不是二维薄片的盒子；温度为负；同时给出体积和压强；体积或压强少于五个；用 `electrons` 时计算器不是 `DFT`；弛豫在 `max_steps` 内不收敛；某体积下有虚频；平衡体积超出所给体积范围；以及出现 [`phonons`](phonons.md) 的错误。此外，当某原子对在各体积之间跨越计算器的截断半径，且自由能在该处的跳变超过其在八分之一体积范围内变化量的 2 %（这会使结果偏差百分之几或更多）时，它也会在计算网格的声子之前抛出该异常。

### 跨越截断半径 { #crossing-the-cutoff }

当某原子对在一些体积下距截断半径不到 `displacement`、在另一些体积下则超过该距离时，自由能会发生跳变，跳变大小取决于势函数在截断处有多不光滑。`quasi_harmonic` 这样测量跳变：把最接近跨越点的晶胞缩放，使该原子对位于截断半径内外 2、3、4 个位移处，从两侧把最高温度下的振动自由能外推到截断半径，静态能量则从两侧 1e-4 Å 处外推。它把跳变与静态能量在八分之一体积范围（即默认九个体积的间距）上的二阶差分相比。无论体积有 6 个还是 25 个，跳变对穿过体积的拟合的扭曲程度相同，因此决定尺度的是体积范围而非个数。默认体积下：

| 势函数 | 其函数在截断半径处 | 跳变（占八分之一范围内变化量的比例） |
|---|---|---|
| Mishin 等人的 EAM（`Cu_mishin1.eam.alloy`） | 函数及其一阶、二阶导数均为零 | 0.2 % |
| `EAM.zhou` | 约为其最大值的 1e-6 | 1 % |
| NEP | 函数及其一阶导数为零 | 4 到 17 % |
| MIRAP，[CrCoNi](../examples/crconi.md#from-0-to-1000-k) 的模型 | 函数及其一阶导数为零 | 3 % |
| Foiles 等人（`Cu_u3.eam`）、Mendelev 等人（`Al_mm.eam.fs`）的 EAM | 直接截断 | 8 到 33 % |

不超过 2 % 时，结果随体积相对跨越点的位置的变化小于 1 %，计算继续进行。超过时结果变化可能大得多，上述势函数的热膨胀最多达 35 %，`quasi_harmonic` 抛出 `InvalidParameter`，并指出原子对、跳变及其比例。应选取全部位于跨越点一侧的体积或压强，或使用在截断处光滑的势函数。Zhou 势函数在其 fcc 晶体的第五壳层处截断，围绕它取的任何体积范围都会跨越该壳层，跳变为 1 %。它们的铜在体积为 1.07 到 1.08 倍之间还会变得不稳定，而默认体积会到达这一范围：应给它不超过 1.07 的体积。

## 定义 { #definition }

在每个温度 $T$ 下，自由能

$$
F(V, T) = E(V) + F_\mathrm{vib}(V, T) + F_\mathrm{el}(V, T) + PV,
$$

其中 $E$ 为静态能量，$F_\mathrm{vib}$ 为体积 $V$ 下振动的简谐自由能，$F_\mathrm{el}$ 为给出 `electrons` 时的电子自由能（否则为 0），$P$ 为压强（`pressure`），用三阶 Birch–Murnaghan 形式（$V^{-2/3}$ 的三次多项式）做最小二乘拟合。其极小值给出平衡体积 $V(T)$ 和 Gibbs 能量 $G = F(V(T), T)$，该处的曲率给出体积模量 $B_T = V\,\partial^2F/\partial V^2$。振动和电子的熵 $S = S_\mathrm{vib} + S_\mathrm{el}$ 及热容 $C_V$ 以同样方式拟合，在 $V(T)$ 处给出熵、体积热膨胀系数 $\alpha$ 和定压热容 $C_P$：

$$
\alpha = \frac{1}{B_T}\left(\frac{\partial S}{\partial V}\right)_T, \qquad
C_P = C_V + T V B_T \alpha^2.
$$

<!-- translated from 7708bbcb14be -->
