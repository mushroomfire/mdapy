# 由分子动力学计算弹性常数

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

`mdapy.properties.elastic.md_elastic_constants(system, potential, temperature,
*, pressure=0.0, strain=0.01, timestep=0.001, equilibration=10000,
production=20000, every=10, blocks=5, barostat="tri", seed=1,
method=None)` 由[分子动力学](../simulation/running.md)给出晶体在某温度下的等温弹性常数及其标准误差，动力学在 MDAPY 中运行，[LAMMPS 计算器](../simulation/potentials/lammps.md)则在 LAMMPS 中运行：默认由小应变下的平均应力得到，代价是十三次运行；或用 `method="fluctuation"`，由一次运行中的应力涨落得到（[见下文](#from-the-fluctuations-of-the-stress)）。两者都计入了[准谐近似](thermal-elastic.md)略去的非简谐振动。

<!-- skip-test -->
```python
from mdapy.calculators import EAM
from mdapy.properties.elastic import md_elastic_constants
from mdapy.transform import replicate

potential = EAM("Cu_mishin1.eam.alloy")
crystal = replicate(cell, (6, 6, 6))  # 足够大，使涨落较小
result = md_elastic_constants(crystal, potential, 600.0, timestep=0.002)
result.constants[0, 0], result.errors[0, 0]  # C11 及其标准误差，GPa
result.bulk_modulus(), result.shear_modulus()
```

晶体首先在给定温度和压强下运行（Nosé–Hoover）：先 `equilibration` 步，再 `production` 步，在后者中对盒子在均匀分布的 50 个时刻取平均。其最后时刻的原子放入平均盒子中，作为参考构型。对应变的 Voigt 顺序六个分量中的每一个，对参考构型施加 $+\delta$ 和 $-\delta$ 的应变（剪切按工程应变，每个非对角元各占一半，原子及其速度随盒子移动），各自先在恒定体积和温度下用 [`run`](../simulation/running.md) 的 Langevin 控温器运行 `equilibration` 步，再运行 `production` 步对应力取平均。同一分量的两次运行使用相同的控温器噪声，作差时部分抵消。Nosé–Hoover 控温器是确定性的，在施加应变后不能把晶体的所有振动都带回目标温度：用它时，Tersoff 势函数下硅在 300 K 的 C11 偏高 2 %。

$$
C_{jk} = \frac{\bar\sigma_j(+\delta\,\mathbf e_k) - \bar\sigma_j(-\delta\,\mathbf e_k)}{2\delta},
$$

其中 $\delta$ 为 `strain`，$\mathbf e_k$ 为仅 Voigt 分量 $k$（xx、yy、zz、yz、xz、xy）的单位应变，$\bar\sigma_j$ 为生产运行中应力分量 $j$ 的平均值，拉伸为正。每个平均值的标准误差由该运行中 `blocks` 个分块的平均值得到，同一列的两个误差按平方和开方合并。每个非对角元是其两个估计值 $C_{jk}$ 和 $C_{kj}$ 的平均，因此常数矩阵对称。这些是恒定温度下的常数；在压强下，是应力-应变系数。

当热噪声很小时，1 % 的应变已超出晶体的线性响应：在 20 K，铜的 C11 比其小应变极限高 0.2 %。低温下用 0.2 % 的应变和更长的运行，可得到该极限。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体，每个方向都周期，或[二维薄片](sheets.md#elastic-constants-from-molecular-dynamics)，带 `element` 列 |
| `potential` | `Calculator` | | | 相互作用：任何计算能量、力和维里的计算器；动力学在 MDAPY 中运行，[LAMMPS 计算器](../simulation/potentials/lammps.md)则在 LAMMPS 中运行 |
| `temperature` | float64 | | K | 温度，为正 |
| `pressure` | float64 | 0 | GPa | 压强 |
| `strain` | float64 | 0.01 | | 应变幅度 $\delta$ |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | int32 | 10000 | | 每次平均之前的步数 |
| `production` | int32 | 20000 | | 每次平均的步数 |
| `every` | int32 | 10 | | 参与平均的值之间的步数 |
| `blocks` | int32 | 5 | | 每个平均值用于估计标准误差的分块数 |
| `barostat` | str | `"tri"` | | 盒子寻找其平均形状的方式：`"iso"`、`"aniso"` 或 `"tri"` |
| `seed` | int32 | 1 | | 初始速度和应变运行中控温器的随机数种子 |
| `method` | str | `None` | | `"strain"` 为应变下的平均应力，`"fluctuation"` 为应力涨落；默认晶体用 `"strain"`，[二维薄片](sheets.md#elastic-constants-from-molecular-dynamics)用 `"fluctuation"`，因为薄片在压缩它的应变下会起皱 |

## 由应力涨落计算 { #from-the-fluctuations-of-the-stress }

用 `method="fluctuation"` 时，在平均盒子之后晶体再运行一次：在参考盒子中、目标温度下用 Langevin 控温器，先 `equilibration` 步，再 `production` 步。常数为

$$
C_{ijkl} = \langle C^{\mathrm B}_{ijkl} \rangle
- \frac{V}{k_B T} \left( \langle \sigma_{ij} \sigma_{kl} \rangle
- \langle \sigma_{ij} \rangle \langle \sigma_{kl} \rangle \right)
+ \frac{N k_B T}{V} \left( \delta_{ik} \delta_{jl} + \delta_{il} \delta_{jk} \right),
$$

其中 $i$、$j$、$k$、$l$ 为笛卡尔方向 x、y、z，$\langle \cdot \rangle$ 为生产运行上的平均，$V$ 为盒子体积，$T$ 为温度，$N$ 为原子数，$k_B$ 为 Boltzmann 常数，$\delta_{ik}$ 为 Kronecker delta（$i = k$ 时为 1，否则为 0）。这三项分别是：Born 项 $C^{\mathrm B}$，即固定分数坐标时能量对应变的二阶导数，每十条记录取一次，做法同 LAMMPS 的 `compute born/matrix numdiff`：对维里在 $10^{-5}$ 应变下作中心差分，再加上维里本身的项；维里应力 $\sigma$ 的涨落（每 `every` 步取一次），它给出原子的弛豫；以及所有原子（包括质心）的动量，Langevin 控温器使质心与其他原子一样达到目标温度。在平均应力下，它们被换算为应力-应变系数，与应变法给出的一致（Wallace）：在压强 $P$ 下为 $C_{11} - P$、$C_{12} + P$ 和 $C_{44} - P$。误差来自运行中的 `blocks` 个分块；`strain` 不使用。

<!-- skip-test -->
```python
fluctuating = md_elastic_constants(
    crystal, potential, 600.0, timestep=0.002, production=300000, method="fluctuation"
)
```

两种方法在误差范围内一致：铜（Mishin 的 EAM）从 20 到 900 K、从 256 到 2048 个原子，10 GPa 下的铜，硅（Tersoff）在 10 和 300 K 的 C11 和 C12，以及用 MIRAP 模型的 CrCoNi 合金在 300、600 和 900 K（相差 0.3 GPa 以内，见 [CrCoNi 的机器学习势](../examples/crconi.md#from-molecular-dynamics)）。二维薄片在压缩它的应变下会起皱，两种方法对它的结果不同；见[二维材料](sheets.md#elastic-constants-from-molecular-dynamics)。两者的开销不同：

| | 应变法 | 涨落法 |
|---|---|---|
| 运行次数 | 13 | 2 |
| 相同步数下的误差，铜 300 K | 1 | C11 和 C12 为 1/1.5 到 1/6，C44 为 1/4 到 1/25 |
| 误差与尺寸 | 按 $1/\sqrt N$ 减小 | 不变：256 个原子即可 |
| 内部弛豫强的常数，如硅的 C44（未弛豫 92 GPa，弛豫后 10） | ±0.1 GPa | ±1.5 GPa：涨落项必须抵消 Born 项的大部分 |
| 低温下 | 1 % 应变超出线性响应（20 K 时铜的 C11 +0.2 %） | 在小应变极限下是精确的 |
| 液体和玻璃 | 盒子无法让液体保持形状 | 给出体积模量，没有剪切模量 |
| 一条记录的开销 | 一步 | 一步，加上每十条记录一次的 Born 项（13 次力计算）；在 MDAPY 中，每条记录还要一次维里应力计算 |

金属和原子在晶胞内弛豫不大的其他晶体、小晶胞、低温以及液体，用涨落法；常数弛豫很强的晶体（如金刚石结构的剪切）和大晶胞，用应变法。步数相同时，应变法需要十二次运行，涨落法只需一次：`production=300000` 的开销约等于应变法默认值的开销。

## 结果 { #results }

一个 `ElasticResult`，同 [`elastic_constants`](elastic-constants.md)，另有 `errors`，即 (6, 6) 的标准误差（GPa）。

## 错误 { #errors }

当盒子既非周期也不是二维薄片的盒子、温度、应变或步数不为正、分块少于两个或样本少于分块、`method` 不是 `"strain"` 或 `"fluctuation"`、出现 [`MolecularDynamics`](../simulation/running.md) 的错误，或 `potential` 不是计算器时，`md_elastic_constants` 抛出 `InvalidParameter`。在 LAMMPS 中，涨落法需要用于 `compute born/matrix` 的 EXTRA-COMPUTE 包。

<!-- translated from f4026d30ec0d -->
