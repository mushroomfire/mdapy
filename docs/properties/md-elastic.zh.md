# 由分子动力学计算弹性常数

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

`md_elastic_constants` 计算晶体在某一温度下的等温弹性常数，并给出标准误差。它运行[分子动力学](../simulation/running.md)，因此包含全部非谐振动，而[准谐近似](thermal-elastic.md)不包含这些。

有两种方法。默认方法沿每个方向使晶体产生微小应变，由平均应力得到弹性常数，需要运行十三次。使用 `method="fluctuation"` 时，弹性常数来自单个盒子中[应力的涨落](#from-the-fluctuations-of-the-stress)，需要运行两次。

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

动力学在 MDAPY 中运行；如果给出 [LAMMPS 计算器](../simulation/potentials/lammps.md)，则在 LAMMPS 中运行。

## 参数 { #parameters }

`md_elastic_constants(system, potential, temperature, *, pressure=0.0, strain=0.01, timestep=0.001, equilibration=10000, production=20000, every=10, blocks=5, barostat="tri", seed=1, method=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 各方向都周期的晶体，或[二维薄片](sheets.md#elastic-constants-from-molecular-dynamics)。需要有 `element` 列 |
| `potential` | `Calculator` | | | 相互作用：任意能给出能量、力和维里的计算器 |
| `temperature` | float64 | | K | 温度，大于 0 |
| `pressure` | float64 | 0 | GPa | 压强 |
| `strain` | float64 | 0.01 | | 应变的大小 $\delta$ |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | int32 | 10000 | | 每次取平均之前的步数 |
| `production` | int32 | 20000 | | 每次取平均的步数 |
| `every` | int32 | 10 | | 相邻两个应力值之间的步数 |
| `blocks` | int32 | 5 | | 为得到标准误差，把每个平均分成多少块 |
| `barostat` | str | `"tri"` | | 求盒子的平均形状时，盒子可以怎样变化：`"iso"`、`"aniso"` 或 `"tri"` |
| `seed` | int32 | 1 | | 初始速度和恒温器的随机数种子 |
| `method` | str | `None` | | `"strain"` 用应变下的平均应力，`"fluctuation"` 用应力的涨落。默认对晶体用 `"strain"`，对[二维薄片](sheets.md#elastic-constants-from-molecular-dynamics)用 `"fluctuation"`，因为薄片在应变使它压缩时会起皱 |

## 结果 { #results }

函数返回 `ElasticResult`，其模量和方法见[弹性常数](elastic-constants.md#results)。其中 `errors` 是 (6, 6) 的标准误差，单位 GPa。

得到的是恒定温度下的弹性常数。在压强下，它们是应力–应变系数。

## 应变方法的步骤 { #how-the-strain-method-works }

1. 晶体在给定的温度和压强下先运行 `equilibration` 步，再运行 `production` 步，使用 Nosé–Hoover 恒温器和恒压器。盒子对第二段中的 50 个时刻取平均。把运行结束时的原子放进这个平均盒子，就得到参考构型。
2. 对应变的六个分量，按 Voigt 顺序分别使参考构型产生 $+\delta$ 和 $-\delta$ 的应变。剪切采用工程应变，每个非对角元取一半。原子随盒子移动，速度保持不变。
3. 每个有应变的晶体在恒定的体积和温度下运行 `equilibration` 步，再运行 `production` 步并对应力取平均。

弹性常数为

$$
C_{jk} = \frac{\bar\sigma_j(+\delta\,\mathbf e_k) - \bar\sigma_j(-\delta\,\mathbf e_k)}{2\delta},
$$

其中 $\delta$ 是 `strain`，$\mathbf e_k$ 是只有 Voigt 分量 $k$（xx、yy、zz、yz、xz、xy）的单位应变，$\bar\sigma_j$ 是应力第 $j$ 个分量的平均值，拉伸为正。

- **恒温器。** 有应变的晶体使用 Langevin 恒温器。Nosé–Hoover 恒温器是确定性的，应变之后不能使晶体的所有振动都回到给定的温度。用它计算时，硅（Tersoff，300 K）的 C11 偏高 2 %。同一分量的两次运行使用相同的随机力，因此部分噪声在两者之差中抵消。
- **误差。** 每次运行分成 `blocks` 块，由各块的平均值得到标准误差。两次运行的误差取平方和的平方根。
- **对称性。** 每个非对角的弹性常数取两个估计值 $C_{jk}$ 和 $C_{kj}$ 的平均，因此矩阵是对称的。
- **低温。** 热噪声很小时，可以看出 1 % 的应变还没有小到响应为线性的程度。20 K 时，铜的 C11 偏高 0.2 %。此时请使用 0.2 % 的应变和更长的运行。

## 由应力的涨落计算 { #from-the-fluctuations-of-the-stress }

使用 `method="fluctuation"` 时，得到平均盒子之后，晶体只再运行一次：在参考盒子中用 Langevin 恒温器先运行 `equilibration` 步，再运行 `production` 步。不使用 `strain`。

<!-- skip-test -->
```python
fluctuating = md_elastic_constants(
    crystal, potential, 600.0, timestep=0.002, production=300000, method="fluctuation"
)
```

弹性常数为

$$
C_{ijkl} = \langle C^{\mathrm B}_{ijkl} \rangle
- \frac{V}{k_B T} \left( \langle \sigma_{ij} \sigma_{kl} \rangle
- \langle \sigma_{ij} \rangle \langle \sigma_{kl} \rangle \right)
+ \frac{N k_B T}{V} \left( \delta_{ik} \delta_{jl} + \delta_{il} \delta_{jk} \right),
$$

其中 $i$、$j$、$k$ 和 $l$ 是笛卡尔方向 x、y 和 z，$\langle \cdot \rangle$ 是对第二段运行的平均。$V$ 是盒子的体积，$T$ 是温度，$N$ 是原子数，$k_B$ 是 Boltzmann 常数。Kronecker 符号 $\delta_{ik}$ 在 $i = k$ 时为 1，否则为 0。三项分别是

- **Born 项** $C^{\mathrm B}$，即原子的分数坐标保持不变时，能量对应变的二阶导数。MDAPY 每取十个应力值计算一次 Born 项，方法与 LAMMPS 的 `compute born/matrix numdiff` 相同：由 $10^{-5}$ 应变下维里的中心差分，加上由维里本身构成的项得到；
- **涨落项**，来自维里应力 $\sigma$ 的涨落，每 `every` 步记录一次。它反映了原子在应变下的弛豫；
- **动能项**，来自所有原子的动量。它包含质心的运动，因为 Langevin 恒温器使质心的运动也达到给定的温度。

如果平均应力不为零，MDAPY 把弹性常数换算成应力–应变系数，与应变方法给出的量相同。在压强 $P$ 下，它们变为 $C_{11} - P$、$C_{12} + P$ 和 $C_{44} - P$。误差来自运行分成的 `blocks` 块。

## 该用哪种方法 { #which-method-to-use }

- **涨落**方法适用于金属和原子在晶胞内弛豫很小的其他晶体，也适用于小晶胞、低温和液体。
- **应变**方法适用于内部弛豫很强的晶体，例如剪切金刚石结构时，也适用于大晶胞。

| | 应变 | 涨落 |
|---|---|---|
| 运行次数 | 13 | 2 |
| 步数相同时的误差，300 K 的铜 | 1 | C11 和 C12 为 1/1.5 到 1/6，C44 为 1/4 到 1/25 |
| 原子更多时的误差 | 与 $1/\sqrt N$ 成正比地减小 | 不变，因此 256 个原子就够了 |
| 内部弛豫很强的弹性常数，例如硅的 C44（不弛豫为 92 GPa，弛豫后为 10 GPa） | ±0.1 GPa | ±1.5 GPa，因为涨落必须抵消 Born 项的大部分 |
| 低温 | 1 % 的应变太大（20 K 时铜的 C11 偏高 0.2 %） | 给出小应变的极限 |
| 液体和玻璃 | 盒子无法维持液体的形状 | 给出体积模量；液体的剪切模量在误差范围内为零 |
| 每个应力值的代价 | 一步 | 一步，并且每十个值计算一次 Born 项，需要 13 次力的计算。在 MDAPY 中，每个维里应力还要多计算一次 |

每次运行的步数相同时，应变方法需要十二次运行的地方，涨落方法只需要一次。使用 `production=300000` 的涨落方法，代价略低于默认设置的应变方法的两倍，因为求平均盒子的那次运行也用 `production` 步。

在两种方法都适用的情况下，结果在误差范围内一致。我们对铜（Mishin 的 EAM）在 20 到 900 K、256 到 2048 个原子的条件下比较过，也在 10 GPa 下比较过；还比较了硅（Tersoff）在 10 和 300 K 的 C11 和 C12。对使用 MIRAP 模型的 CrCoNi 合金，两种方法在 300、600 和 900 K 相差不超过 0.3 GPa，见 [CrCoNi 的机器学习势](../examples/crconi.md#from-molecular-dynamics)。对[二维薄片](sheets.md#elastic-constants-from-molecular-dynamics)，两种方法的结果不同，因为薄片受压时会起皱。

## 错误 { #errors }

以下情况 `md_elastic_constants` 抛出 `InvalidParameter`：

- `potential` 不是计算器；
- 盒子既不是各方向都周期，也不是二维薄片的盒子；
- 温度、应变或某个步数不为正；
- 块数少于两个，或应力值的个数少于块数；
- `method` 不是 `"strain"` 或 `"fluctuation"`。

还可能出现 [`MolecularDynamics`](../simulation/running.md) 的错误。在 LAMMPS 中，涨落方法的 `compute born/matrix` 需要 EXTRA-COMPUTE 包。

<!-- translated from 6dcc3332ba76 -->
