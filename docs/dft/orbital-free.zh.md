# 无轨道 DFT

<p class="runs-on" markdown>**运行环境** CPU 或 [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#orbital-free-dft)</p>

Kohn-Sham DFT 要为电子计算轨道，计算时间随原子数的三次方增长。无轨道 DFT 只保留电子密度，时间和内存都与原子数成正比，所以一台工作站就能计算几千个原子，也没有 k 点需要收敛。

代价在动能：它也必须写成密度的泛函。已知的动能泛函只对少数简单金属好用，对大多数其他材料都不准。使用结果之前，请先读[每种泛函适合做什么](#what-each-functional-is-good-for)。

`OrbitalFreeDFT` 是一种[计算器](../simulation/potentials/calculators.md)，弛豫、分子动力学和弹性常数计算都可以像使用势函数一样使用它。下面的例子先计算铝晶体，再熔化 256 个原子，得到 1000 K 时液态铝的平均径向分布函数，在 Apple M5 上用 6 个线程需要 4 分钟。[赝势](#pseudopotentials)文件需要自己下载：

<!-- skip-test -->
```python
import numpy as np

from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal
from mdapy.calculators import OrbitalFreeDFT
from mdapy.simulation import MolecularDynamics
from mdapy.visualization import plot

calculator = OrbitalFreeDFT(600.0, pseudopotentials={"Al": "al.lda.lps"})

crystal = build_crystal("fcc", 4.05, elements="Al")
result = calculator.compute(crystal, ("energy", "forces", "virial"))
result.energy / len(crystal)  # 每个原子 -57.898 eV
result.stress[0, 0]  # 3.68 GPa：平衡晶格常数是 3.985 Å

liquid = build_crystal("fcc", 4.23, elements="Al", repeat=(4, 4, 4))
with MolecularDynamics(liquid, calculator, timestep=0.002) as md:
    md.velocities(6000.0, seed=1)
    md.run(1000, ensemble="nvt", temperature=3000.0)
    md.run(1500, ensemble="nvt", temperature=(3000.0, 1000.0))
    md.run(3000, ensemble="nvt", temperature=1000.0, save_every=20)
    frames = md.frames

rdf = RadialDistributionFunction(cutoff=8.0, bins=160)
shells = [rdf.compute(frame) for frame in frames]
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(shells[0].r, np.mean([s.g for s in shells], axis=0))
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    plot.save(fig, "images/orbital-free-aluminium", formats=("png",))
```

![液态铝的径向分布函数](images/orbital-free-aluminium.png)

*液态铝在 1000 K、2.37 g/cm³ 时的径向分布函数，用 `kinetic="wt"` 模拟 6 ps 后平均得到。*

## 每种泛函适合做什么 { #what-each-functional-is-good-for }

用 `kinetic` 选择动能泛函：

| `kinetic` | 说明 | 电子温度 |
|---|---|---|
| `"wt"`（默认） | Wang 和 Teter 的非局域泛函，线性响应与均匀电子气相同 | 不支持 |
| `"ext-wt"` | Sun 和 Chen 的泛函：形式与 `"wt"` 相同，但参考密度由电子密度自己决定 | 不支持 |
| `"wgc"` | Wang、Govind 和 Carter 的非局域泛函，线性响应相同，积分核随密度变化 | 不支持 |
| `"lkt"` | Luo、Karasiev 和 Trickey 的广义梯度近似 | 支持，这时为 LKTF |
| `"tf-vw"` | Thomas-Fermi 动能，加上 `gradient_weight` 倍的 von Weizsäcker 项 | 支持 |

我们用铝把它们与 Kohn-Sham DFT 做了比较。两种方法使用同一个局域赝势，所以差别只来自动能泛函。**这些数值只适用于铝。**[`DFT`](dft.md) 能读取同样的文件，计算其他元素时，请自己做一次这样的比较。

| fcc 铝，LDA | a (Å) | 体积模量 (GPa) | 空位 (eV) | (001) 表面 (J/m²) |
|---|---:|---:|---:|---:|
| Kohn-Sham | 3.967 | 84 | 0.76 | 1.12 |
| `"wt"` | 3.985 | 85 | 1.34 | 2.73 |
| `"ext-wt"` | 3.988 | 86 | 1.42 | 2.66 |
| `"wgc"` | 3.969 | 81 | 0.79 | 1.32 |
| `"lkt"` | 4.066 | 90 | 2.15 | 2.95 |
| `"tf-vw"` | 4.049 | 111 | 3.29 | 4.16 |

*空位位于 108 个格点中，在固定体积下弛豫。表面模型有 9 层原子和 12 Å 真空，a = 4.05 Å，没有弛豫，`"wt"` 和 `"wgc"` 使用晶体的参考密度。Kohn-Sham 的空位能（4 × 4 × 4 的 k 点网格）和表面能没有进一步收敛。*

| 力的均方根误差 (eV/Å) | Kohn-Sham 的力 | `"wt"` | `"ext-wt"` | `"wgc"` | `"lkt"` | `"tf-vw"` |
|---|---:|---:|---:|---:|---:|---:|
| 晶体，32 个原子，沿每个轴随机位移 0.1 Å | 0.45 | 0.04 | 0.03 | 0.04 | 0.30 | 0.57 |
| 随机位移 0.2 Å | 1.17 | 0.13 | 0.09 | 0.18 | 0.57 | 1.09 |
| 随机位移 0.3 Å | 2.44 | 0.25 | 0.16 | 0.57 | 0.80 | 1.52 |
| 1000 K 的液体，64 个原子，五个构型 | 0.64 | 0.12 | 0.12 | 0.21 | 0.43 | 0.76 |

*液体的构型取自用 `"wt"` 做的模拟，其 Kohn-Sham 力用 600 eV 和 3 × 3 × 2 的 k 点网格计算。五个构型的平均压强，Kohn-Sham 为 −3.0 GPa，`"wt"` 为 −3.2，`"ext-wt"` 为 −3.6，`"wgc"` 为 −2.5，`"lkt"` 为 −1.5，`"tf-vw"` 为 −3.6。*

从这些数值可以看出：

- **`"wt"` 能描述密度接近正常值的块体铝。**它的力在晶体中误差约为十分之一，在液体中约为五分之一，而且液体中的力偏小 11 %。研究固态和液态铝的结构和动力学，请用它。
- **物质膨胀或晶胞中有真空时，请用 `"ext-wt"`**，因为它不需要[参考密度](#vacuum-and-the-reference-density)。对块体铝，它与 `"wt"` 接近：随机位移的晶体中，力的误差小四分之一到三分之一，液体中两者相同；晶格常数和空位能略差一些，表面能偏差同样大。
- **`"wgc"` 最适合静止的晶体**，包括其中的空位和表面。但是原子靠近时它[没有最低能量](#where-wgc-fails)，所以不能用于液体或高温晶体。
- **`"lkt"` 不适合冷的铝**，力的误差达到三分之一到三分之二。[电子温度高](#electrons-at-a-temperature)时它才有用。
- **`"tf-vw"` 的误差与力本身差不多大。**它是最简单的模型，可以用来对照和教学。
- **只有 `"wgc"` 的表面能和空位能接近 Kohn-Sham 的结果。**其他泛函都偏高，接近两倍或者更多。
- **物质膨胀时 `"wt"` 是错的**，只要参考密度取平均密度。a = 8 Å 时，它算出的铝的能量是每个原子 −59.4 eV，比晶体还低。解决办法见[真空与参考密度](#vacuum-and-the-reference-density)。

## `"wgc"` 在哪里失效 { #where-wgc-fails }

`"wgc"` 的积分核依赖密度，计算时在参考密度附近展开。密度远高于参考密度时，这个展开式的能量会无限下降，也就找不到基态。密度一旦超过参考密度的 30 倍，`OrbitalFreeDFT` 就会报错并停止。

我们用铝做了测试：108 个原子，晶格常数 4.05 Å，沿每个轴随机位移，每种大小试十次：

| 位移 (Å) | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 |
|---|---:|---:|---:|---:|---:|
| 找到极小值 | 10 次中 10 次 | 10 次中 10 次 | 10 次中 8 次 | 10 次中 1 次 | 10 次中 0 次 |

在分子动力学中，108 个原子的晶体在 300、600 和 900 K 下都运行了 4 ps，而 1000 K 的液体不到 0.1 ps 就失败了。硅、GaAs、InSb、AlAs 和 AlP 的晶体即使静止也没有极小值。`"wt"` 和 `"lkt"` 在我们试过的所有情况下都有极小值，但这并不表示它们在这些情况下准确。

## 真空与参考密度 { #vacuum-and-the-reference-density }

`"wt"` 和 `"wgc"` 以某个密度的均匀电子气为参考。默认取晶胞的电子数除以体积，这对块体固体或液体是对的。晶胞中有真空时，平均密度就没有意义了。如果最小密度低于平均值的千分之一，`OrbitalFreeDFT` 会报错并停止，这时要设置 `reference_density`，即固体中每 Å³ 的价电子数：

<!-- skip-test -->
```python
slab_calculator = OrbitalFreeDFT(
    600.0, pseudopotentials={"Al": "al.lda.lps"}, reference_density=12 / 3.985**3
)
```

千分之一这个界限是针对铝选的。晶胞拉得很长时，还没有到这个界限，结果就可能已经错了。

`"ext-wt"` 不需要设置这个值。它从电子密度算出参考密度，这是一种加权平均，密度高的地方权重大，真空几乎不起作用。这样，表面模型和晶体可以用同一个计算器计算，得到的参考密度保存在 `calculator.last` 中：

<!-- skip-test -->
```python
extended = OrbitalFreeDFT(
    600.0, kinetic="ext-wt", pseudopotentials={"Al": "al.lda.lps"}
)
```

下表让 fcc 铝一直膨胀到只剩单个原子，可以看出差别：

| 能量（eV/原子） | Kohn-Sham | `"ext-wt"` | `"wt"` | `"lkt"` |
|---|---:|---:|---:|---:|
| a = 4.05 Å | −57.91 | −57.90 | −57.90 | −58.02 |
| 5 Å | −56.88 | −56.88 | −56.98 | −56.75 |
| 6 Å | −55.75 | −55.65 | −56.86 | −54.69 |
| 8 Å | −54.51 | −53.75 | −59.41 | −51.80 |
| 边长 16 Å 的立方盒子中的一个原子 | −53.74 | −52.37 | −63.83 | −49.81 |

*都用 600 eV 和同一个赝势，不考虑自旋。`"wt"` 的参考密度取电子数除以体积，计算单个原子时必须用 `reference_density` 传入这个值。*

**`"ext-wt"` 也不是完全不受真空影响。**极稀薄的电子在加权平均中仍有一点贡献，所以能量最低时，会有微量电子散布在真空里。对表面模型，我们没有看到影响：真空取 12、20 和 40 Å 时，表面能的差别不超过 0.001 J/m²。对单个铝原子，立方盒子的边长从 16 Å 增大到 24 Å，能量下降 0.02 eV，到 48 Å 时下降 0.13 eV。计算单个原子和小团簇时，盒子不要取得太大，并且只比较同样大小的盒子中的能量。

盒子沿某个矢量不是周期性的时候，沿这个方向至少要留出 10 Å 的空间，与 [`DFT`](dft.md) 相同。`"lkt"` 和 `"tf-vw"` 没有参考密度。

最小化程序会自动识别真空，这时预条件随密度变化。65 层原子加 12 Å 真空的表面模型，用 `"wt"` 只需迭代 21 次，否则要 91 次。

## 有温度的电子 { #electrons-at-a-temperature }

设置 `electron_temperature` 后，能量是电子在这个温度下的自由能，力和维里是它的导数。结果中的 `entropy_term` 是 −TS。这时 `"lkt"` 成为泛函 LKTF，`"tf-vw"` 成为 Thomas-Fermi 自由能加 Perrot 的梯度项，后者的 `gradient_weight` 通常取 1/9：

<!-- skip-test -->
```python
hot = OrbitalFreeDFT(
    900.0,
    kinetic="lkt",
    pseudopotentials={"Al": "al.lda.lps"},
    electron_temperature=23209.0,  # K，k_B T 为 2 eV
)
result = hot.compute(crystal, ("energy", "virial"))
result.energy - result.entropy_term  # 内能
```

电子温度越高，泛函越准。下表用同一个赝势，把 4.05 Å 的 fcc 铝与 Kohn-Sham DFT 做比较：

| k<sub>B</sub>T | 压强，`"lkt"` (GPa) | Kohn-Sham (GPa) | −TS，`"lkt"`（eV/原子） | Kohn-Sham（eV/原子） |
|---|---:|---:|---:|---:|
| 1 eV | 4.8 | 0.05 | −1.17 | −1.26 |
| 2 eV | 15.2 | 12.5 | −4.56 | −4.95 |
| 5 eV | 73.9 | 74.0 | −25.4 | −26.0 |

温度没有上限，但是超过几个 eV 后，真实的原子还会失去内层电子，而赝势把它们冻结了。超过 5 eV 时 MDAPY 会警告一次。基态的交换关联泛函可以换成自由能泛函 `"lda_gdsmfb"` 或 `"kdt16"`，用法[与 `DFT` 相同](functionals.md#free-energies-for-hot-electrons)。

## 赝势 { #pseudopotentials }

没有轨道就没有角动量，所以只能使用**局域**赝势。[BLPS 库](functionals.md#local-pseudopotentials)中有 Li、Mg、Al、Si、P、Ga、As、In 和 Sb 的局域赝势。有文件并不表示动能泛函能很好地描述这种元素。可以读取 `LDA/real` 和 `GGA/real` 文件夹中的文件，也可以读取不含投影函数的 UPF 文件。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `encut` | float64 | | eV | 密度网格上最短的波的能量，见下文 |
| `kinetic` | str | `"wt"` | | [动能泛函](#what-each-functional-is-good-for) |
| `gradient_weight` | float64 | 1 | | `"tf-vw"` 中梯度项的权重，只能与它一起使用 |
| `pseudopotentials` | 字典、str 或路径 | `MDAPY_PSEUDO_DIR` | | 每种元素的局域赝势，或存放 UPF 文件的文件夹 |
| `functional` | str | 赝势所用的泛函 | | 交换关联泛函：`"lda_pw"`、`"lda_pw_mod"`、`"pbe"`、`"pbe_pw"`、`"pbesol"`、`"pbesol_pw"`；设置了电子温度时还有 `"lda_gdsmfb"`、`"kdt16"` |
| `electron_temperature` | float64 | `None` | K | 电子的温度，用于 `"lkt"` 和 `"tf-vw"` |
| `reference_density` | float64 | 电子数除以体积 | 电子/Å³ | `"wt"` 和 `"wgc"` 所参考的[电子气的密度](#vacuum-and-the-reference-density)；与其他泛函一起使用会报错 |
| `tolerance` | float64 | 1e-7 | eV/电子 | 能量的估计误差低于它时，最小化结束 |
| `max_iterations` | int32 | 200 | | 最多迭代多少次 |
| `restart` | bool | `True` | | 从前几次计算的密度开始 |
| `device` | str | `"cpu"` | | 在 GPU 上计算时设为 `"cuda"` |
| `gpu` | int32 | 当前的 GPU | | GPU 的编号 |
| `log` | str、路径或流 | `None` | | 文件或流，每次迭代写入一行 |

**截断能。**这里的 `encut` 与 `DFT` 的不同。Kohn-Sham 计算中，密度包含的波矢可以达到 `encut` 对应波矢的两倍；这里直接决定网格，600 eV 相当于格点间距约 0.25 Å。对于铝，`"wt"` 和 `"wgc"` 在 600 eV 时已收敛到每个原子 3e-5 eV。`"lkt"` 需要更高的截断能：600 eV 时误差为每个原子 1e-3 eV，900 eV 时为 3e-4 eV。

**容差。**默认值下，力与极小值处的力相差约 5e-4 eV/Å 以内，压强相差 3e-3 GPa 以内。计算声子和弹性常数时，请用 1e-8 或更小的值。

**从前几步开始。**在分子动力学中，每一步都从前几步密度的外推值开始，计算量约为原来的三分之一。这样结果会依赖前面的步，但差别在容差以内。设为 `restart=False` 就没有这种依赖。

在同一设备上，相同的输入每次都得到逐位相同的结果；在 CPU 上，线程数也不影响结果。

## 结果 { #results }

`compute` 返回 `energy`、`forces`、`virial`，设置了电子温度时还有 `entropy_term`。各原子受力的平均值是网格带来的小误差，已从力中减去。计算之后，`calculator.density()` 返回密度，类型是 [`VolumetricField`](fields.md)，`calculator.last` 中有：

| 名称 | 单位 | 含义 |
|---|---|---|
| `parts` | eV | 能量的各个部分：`von_weizsacker`、`local_kinetic`、`nonlocal_kinetic`、`external`、`hartree`、`exchange_correlation`、`ions` |
| `chemical_potential` | eV | 能量对电子数的导数 |
| `least_density`、`largest_density` | 电子/Å³ | 密度的最小值和最大值 |
| `reference_density` | 电子/Å³ | `"wt"` 和 `"wgc"` 实际使用的参考密度，或 `"ext-wt"` 算出的参考密度 |
| `grid` | | 沿每个矢量的格点数 |
| `electrons` | | 晶胞中的价电子数 |
| `residual` | eV/电子 | 能量的估计误差 |
| `iterations`、`transforms` | | 最小化的迭代次数和傅里叶变换次数 |
| `started_from` | | 从前几个密度开始，0 表示从原子密度开始 |
| `net_force` | eV/Å | 减去平均值之前，各原子受力的总和 |

## 时间与内存 { #time-and-memory }

铝在一块 32 GB 的 NVIDIA V100 上的实测值：

| | 原子数 | 网格 | 首次计算 (s) | 分子动力学每步 (s) | GPU 内存 (GiB) |
|---|---:|---:|---:|---:|---:|
| `"wt"`, 600 eV | 2,048 | 140³ | 0.12 | 0.03 | 0.25 |
| | 16,384 | 270³ | 0.54 | 0.25 | 1.8 |
| | 108,000 | 486³ | 4.3 | 2.4 | 10.3 |
| | 256,000 | 648³ | 20 | | 24.4 |
| `"wgc"`, 600 eV | 2,048 | 140³ | 0.34 | 0.05 | 0.33 |
| | 16,384 | 270³ | 1.1 | 0.42 | 2.4 |
| | 108,000 | 486³ | 8.4 | 4.6 | 13.7 |
| `"lkt"`, 900 eV | 2,048 | 160³ | 0.20 | 0.06 | 0.49 |
| | 16,384 | 320³ | 1.5 | 0.66 | 3.9 |
| | 108,000 | 600³ | 17 | 7.3 | 25.8 |

*计算晶体的能量、力和维里，原子沿每个轴随机位移 0.05 Å。每步时间是十步的平均值，步长 2 fs，从晶体和 900 K 的速度开始。*

`"wt"` 和 `"ext-wt"` 的每个格点占用 96 字节内存，`"wgc"` 和 `"lkt"` 占用 128 字节。对于铝，600 eV 时每 1000 个原子约 0.1 GB，`"lkt"` 在 900 eV 时约 0.25 GB。在 CPU 上，Apple M5 用四个线程以 `"wt"` 和 600 eV 首次计算 256 个原子需要 0.14 s，2,048 个原子需要 1.1 s。这时 `"ext-wt"` 的迭代次数与 `"wt"` 相同，时间多 15 到 25 %。

## 定义 { #definition }

电子数一定时，密度 n = φ² 使下式取极小：

$$
F[n] = T_s[n] + \int v_\text{ext}\, n + E_H[n] + E_{xc}[n] + E_{II}
$$

用 hartree 单位制，C = (3/10)(3π²)<sup>2/3</sup>，各动能为

$$
T_\text{vW} = \tfrac12 \int |\nabla \varphi|^2 , \qquad
T_\text{TF} = C \int n^{5/3} , \qquad
T_\text{LKT} = T_\text{vW} + C \int \frac{n^{5/3}}{\cosh(1.3\, s)} ,
$$

其中 s = |∇n| / (2 (3π²)<sup>1/3</sup> n<sup>4/3</sup>)，以及

$$
T_\text{WT} = T_\text{TF} + T_\text{vW} +
\frac{4C}{5} \iint n^{5/6}(\mathbf r)\, G(\mathbf r - \mathbf r')\, n^{5/6}(\mathbf r') ,
\qquad
G(\eta) = \frac{1}{F(\eta)} - 3\eta^2 - 1 ,
$$

F 是 Lindhard 函数，在 η = 0 处等于 1；η = q / 2k<sub>F</sub>，k<sub>F</sub> 由参考密度决定。`"ext-wt"` 使用同样的表达式，参考密度为

$$
n^* = \frac{\int n^{\kappa + 1}}{\int n^{\kappa}} , \qquad
\kappa = \frac{1}{2 (4/3)^{1/3} - 1} \approx 0.832 ,
$$

在均匀电子气中，它就等于密度本身。势中包含 n* 随密度的变化，维里中包含 n* 随应变的变化。`"wgc"` 的非局域项为

$$
C \iint n^{\alpha}(\mathbf r)\, w\!\left(\zeta, \mathbf r - \mathbf r'\right) n^{\beta}(\mathbf r') ,
\qquad
\zeta^\gamma = \tfrac12 \left[ k_F^\gamma(\mathbf r) + k_F^\gamma(\mathbf r') \right] ,
$$

其中 α、β = (5 ± √5)/6，γ = 2.7。积分核 w 是一个微分方程的解，这个方程使均匀电子气具有 Lindhard 响应；计算时在参考密度 n* 附近按 n/n* − 1 展开到二阶。有电子温度时，C n<sup>5/3</sup> 换成均匀电子气的自由能，梯度项使用 Perrot 的系数，`"lkt"` 的形式与 LKTF 的论文相同。

φ 定义在网格的所有格点上。程序在电子数固定的条件下，用 L-BFGS 使能量最小，并以均匀电子气的响应作预条件。离子的结构因子和静电能用同一网格上的 10 阶 B 样条计算。力和维里都是所求极小的那个能量的导数；使用默认参考密度时，维里包含参考密度随体积的变化。

## 错误 { #errors }

| 错误 | 何时出现 |
|---|---|
| `InvalidParameter` | 参数超出范围，或不属于所选的 `kinetic`；`device="cuda"` 但没有安装 GPU 部分 |
| `InvalidParameter` | 缺少赝势，赝势含有投影函数或芯电荷，或晶胞中各赝势所用的泛函不同而又没有设置 `functional` |
| `InvalidParameter` | 沿非周期性的矢量，空出的长度不到 10 Å |
| `MissingProperty` | 体系没有 `element` 列 |
| `CalculationFailed` | 迭代 `max_iterations` 次仍未收敛，或者有真空但没有设置 `reference_density` |
| `CalculationFailed` | `"wgc"` 的能量[没有极小值](#where-wgc-fails) |

## 参考文献 { #references }

- `"wt"`：[Wang 和 Teter (1992)](../reference/references.md#wang1992)。
- `"ext-wt"`：[Sun 和 Chen (2026)](../reference/references.md#sun2026)。
- `"wgc"`：[Wang、Govind 和 Carter (1999)](../reference/references.md#wang1999)。
- `"lkt"`：[Luo、Karasiev 和 Trickey (2018)](../reference/references.md#luo2018)；有电子温度时为 [Luo、Karasiev 和 Trickey (2020)](../reference/references.md#luo2020)。
- 有温度时的梯度项：[Perrot (1979)](../reference/references.md#perrot1979)。
- 赝势：[Huang 和 Carter (2008)](../reference/references.md#huang2008)。

<!-- translated from 58e7b965593d -->
