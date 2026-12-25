# 冲击与温稠密物质 { #shocks-and-warm-dense-matter }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#the-hugoniot-of-a-shock)</p>

在强冲击波后方或行星深处，物质的密度可以达到静止时的好几倍，温度也很高，不仅原子，连电子也被激发。用 `DFT(electron_temperature=T)` 做分子动力学，就可以模拟这样的物质。把 T 设为原子的温度，力和压强就由电子在这个温度下的自由能得到。

64 到 256 个原子的晶胞太小，容纳不下冲击波阵面，不过也不需要容纳它。定常冲击波后方的状态是平衡态，位于 Hugoniot 曲线上，它的能量、体积和压强满足 E − E₀ = ½(P + P₀)(V₀ − V)。在同一体积下模拟几个温度，把这个状态夹在中间，再用 [`shock_hugoniot`](../properties/shock-hugoniot.md) 求出它。

下面的例子把金刚石压缩到 8 g/cm³，用 64 个原子在两个温度下模拟：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.thermodynamics import shock_hugoniot
from mdapy.simulation import MolecularDynamics


def lattice(density):  # Å，给定密度（g/cm³）下金刚石的晶格常数
    return (8 * 12.011 / (density * 0.602214)) ** (1 / 3)


def state(density, temperature):
    """The thermo of 64 atoms with their electrons at a temperature."""
    dft = DFT(1000.0, kpoints=(2, 2, 2), electron_temperature=temperature,
              restart="second_order", symmetry=False)  # fmt: skip
    melt = DFT(1000.0, kpoints=(1, 1, 1), electron_temperature=1.5 * temperature,
               restart="second_order", symmetry=False)  # fmt: skip
    cell = build_crystal("diamond", lattice(density), elements="C", repeat=2)
    with MolecularDynamics(cell, melt, timestep=0.00025) as md:
        md.velocities(3 * temperature, seed=1)
        md.run(800, ensemble="nvt", temperature=1.5 * temperature,
               thermostat_damping=0.03)  # fmt: skip
        cell = md.system
    with MolecularDynamics(cell, dft, timestep=0.00025) as md:
        md.run(3000, ensemble="nvt", temperature=temperature, thermostat="langevin",
               thermostat_damping=0.05, seed=7, thermo=1,
               restart=f"{temperature:.0f}.restart", restart_every=25)  # fmt: skip
        return md.thermo[500:]


temperatures = [29000.0, 35000.0]
runs = [state(8.0, t) for t in temperatures]  # 各为一个单独的作业

crystal = build_crystal("diamond", lattice(3.515), elements="C", repeat=2)
e0 = 64 * -163.594  # eV，静止晶体：见下文
shock = shock_hugoniot(crystal, (e0, crystal.box.volume, 0.0), temperatures, runs)
```

下表是用这种方法得到的碳的几个状态。这些模拟只用了 Γ 点，然后按[下文](#bands-cutoff-and-cell)的方法作了修正：

| 密度 (g/cm³) | 相 | T (K) | P (GPa) | U<sub>s</sub> (km/s) | u<sub>p</sub> (km/s) |
|---|---|---|---|---|---|
| 5.5 | 金刚石 | 4570 ± 60 | 471.5 ± 0.2 | 19.28 | 6.96 |
| 7.5 | 液态 | 16 750 ± 80 | 1366 ± 2 | 27.04 | 14.37 |
| 8.0 | 液态 | 31 830 ± 90 | 1828 ± 8 | 30.46 | 17.07 |
| 8.5 | 液态 | 50 830 ± 80 | 2419 ± 5 | 34.25 | 20.09 |

使用这些数值时要注意两点：

- **芯区重叠。** 8.5 g/cm³ 的状态夹在两次模拟之间，其中最近的原子重叠分别达到 0.44 和 0.50。而对这个模守恒赝势，我们只[测量](#pseudopotentials)到 0.38。
- **冲击波速度。** 第一个能与测量值比较的液态状态，u<sub>p</sub> = 17.07 km/s。它的 U<sub>s</sub> 比测量值高 2.0 %，约为测量误差的 2.5 倍，原因还不清楚。

![金刚石的 Hugoniot 曲线：压强与密度、冲击波速度与粒子速度、温度与压强](images/warm-dense-matter.png)

*从 3.515 g/cm³ 开始冲击的金刚石：MDAPY（PBE）的状态，[Gregor et al. (2017)](../reference/references.md#gregor2017) 沿 ⟨110⟩ 的测量值，以及 [Militzer et al. (2021)](../reference/references.md#militzer2021) 数据表（FPEOS）中两点之间的状态。MDAPY 的误差棒只包含模拟长度有限带来的误差，[其他误差](verification.md#the-hugoniot-of-a-shock)更大。*

**在哪里熔化。** 在 6.46 g/cm³，两个相都没有位于 Hugoniot 曲线上的状态。过热固体在 10 000 K 时仍在 Hugoniot 曲线下方，到 11 000 K 就熔化；而液体在 8000 K 时已经在曲线上方。这个密度下的物质是两相的混合物，只有一个相的晶胞不能告诉你两相的比例。在这个区域，给 `shock_hugoniot` 传入 `phases`，把两个相都看一看。用[均方位移](../analysis/msd.md)检查每次模拟是否始终保持在你指定的相。

## 自由能与内能 { #free-energy-and-internal-energy }

`compute` 返回电子的自由能 F = E − TS，力和维里是它的导数。冲击的守恒律以及热容需要的却是内能，它等于 `energy` 减去 `entropy_term`：

| 位置 | 名称 | 含义 |
|---|---|---|
| `compute` 的结果，以及标签的 `info` | `entropy_term` | 电子的 −TS（eV），是 `energy` 的一部分；没有设置 `electron_temperature` 时为 `None`，因为 `smearing` 的熵只有数值上的意义 |
| 分子动力学的 `thermo` | `internal_energy` | 内能，含原子的动能（eV）：`total_energy` 减去 `entropy_term` |

`potential_energy` 和 `total_energy` 包含的是自由能。在 `"nve"` 模拟中，`total_energy` 守恒，`internal_energy` 不守恒，因为电子保持在设定的温度，会交换热量。

两者相差很大。对 8 g/cm³ 的碳，−TS 在 20 000 K 时为每原子 −1.3 eV，在 35 000 K 时为 −4.0 eV。如果误用自由能代替内能，35 000 K 的状态仍会落在 Hugoniot 曲线下方，而正确的交点在 31 800 K。

PBE 和 LDA 是用于冷电子的泛函。使用 `functional="kdt16"` 或 `"lda_gdsmfb"` 时，交换关联也是[自由能](functionals.md#free-energies-for-hot-electrons)，它的熵包含在 `entropy_term` 中。

## 冲击前的状态 { #the-state-before-the-shock }

**能量。** E₀ 是静止晶体的内能。计算它时，赝势、截断能和泛函要与模拟相同，k 点要对它自己的晶胞收敛。

**体积和压强。** V₀ 是实验中的体积。P₀ 取零，或者取实验中的压强。

**振动。** 静止晶体中的原子是振动着的量子振子。在轻而硬的晶体中，零点能并不小。而模拟中的高温原子是经典的。温度远高于 Debye 温度时，晶体的经典能量是每原子 3k<sub>B</sub>T，这个值 *包含* 了零点能。因此 E₀ 也必须包含零点能，它可以由[声子](dfpt.md)算出：

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

primitive = primitive_cell(build_crystal("diamond", lattice(3.515), elements="C"))
cold = DFT(1000.0, kpoints=(8, 8, 8), smearing="fixed", tolerance=1e-10)
static = cold.compute(primitive).energy / 2  # eV/原子，V0 处
vibrations = electronic_structure(primitive, cold).phonons(3)
e0 = static + vibrations.thermal([300.0]).energy[0]
```

对 3.515 g/cm³ 的金刚石，300 K 时振动使能量增加每原子 0.186 eV，其中 0.180 eV 在 0 K 时就已存在。300 K 的经典能量只有 0.078 eV，会漏掉一半以上。如果 E₀ 完全不含振动，上面 8 g/cm³ 的状态的温度就会低 1500 K。

## 经典原子 { #classical-atoms }

模拟中的原子是经典的。在温度 T 下，由此带来的误差是量子振子的能量减去 3k<sub>B</sub>T，每个原子约为 3k<sub>B</sub>Θ²/(20 T)，其中 Debye 温度 Θ 由模拟密度下的声子得到。

对 6.46 g/cm³ 的金刚石，对声子求和的结果是：6000 K 时每原子 23 meV，10 000 K 时每原子 14 meV；取 Θ = 3270 K 时，公式的结果与此一致。作为对比，这两个温度下 3k<sub>B</sub>T 分别为 1.55 和 2.59 eV。

温度更低时，可以用[路径积分](../simulation/pimd.md)（`beads=`）把原子当作量子粒子处理，代价是每个珠子都要做一次 DFT 计算。

## 赝势 { #pseudopotentials }

**芯区重叠。** 赝势只在芯半径以外才能重现原子。在压缩的物质中，或者在高温液体里快速运动的原子之间，两个原子的距离可能小于它们的芯半径之和。`last["core_overlap"]` 表示重叠的程度，它是最近一对原子的 1 − d/(r₁ + r₂)，其中的半径是赝势文件中投影子终止处的半径。重叠超过 0.35 时，计算器发出一次警告。

我们用碳测量了它的影响：八个偏离格点的原子，密度 4.2 到 8.5 g/cm³，温度 10 000 K。参照是包含全部六个电子、芯半径为 0.7 bohr 的赝势（[具体数值](verification.md#the-hugoniot-of-a-shock)）。下表是 PseudoDojo 的模守恒文件（1.31 bohr）和一个 PAW 文件（1.58 bohr）的力误差：

| 重叠 | 力的误差 |
|---|---|
| 不超过 0.35，两个文件 | 至多 1.1 % |
| 0.38，模守恒 | 0.8 % |
| 0.44 到 0.48，PAW | 2.5 到 2.8 % |

这个阈值只提示你什么时候该检查，并不是误差的上限，因为它只在碳上测量过。优先选半径最小的赝势，多数文件在开头列出半径。在最高的密度下，用更硬的赝势或价电子更多的赝势检查压强和力。

**冻结芯。** 计算中，芯内的能级始终是填满的。而实际上，能量为 ε 的能级会按 exp(−(μ − ε)/k<sub>B</sub>T) 空出一部分。因此它必须比化学势 μ 至少低 12 k<sub>B</sub>T，这时约有 1e-5 是空的。在常密度下，碳的 1s 能级深 284 eV，铝的 2p 能级深 73 eV（[X-ray Data Booklet](https://xdb.lbl.gov/Section1/Table_1-1a.htm)），分别可以用到约 270 000 K 和 70 000 K。压缩会使两个能级移动。过渡金属需要把半芯能级放入价电子。

## 能带、截断能与晶胞 { #bands-cutoff-and-cell }

- **能带。** 不要设置 `bands`。这时计算器按温度选取所需的能带数，如果最高的能带仍有电子，就再增加一些（[热电子](hot-electrons.md#the-calculator-with-hot-electrons)）。例如 6.46 g/cm³ 的 64 个碳原子，冷态时有 128 条满带，6000 K 时需要 158 条，10 000 K 时 186 条，20 000 K 时 240 条。电子温度从 3 eV 起，能带以上的电子按[自由电子气](hot-electrons.md#electrons-above-the-bands)计入。
- **截断能。** 能带达到 `encut` 的一半时，计算器发出警告。截断能固定时，压强还缺少 Pulay 应力。取一个构型，把它的压强与更高 `encut` 下的压强作比较。
- **k 点。** 对 64 个原子，只用 Γ 点不够。取 6.46 g/cm³、10 000 K 液态碳的一个构型，与 Γ 点相比，3 × 3 × 3 的 k 点使内能降低每原子 0.15 eV，压强降低 4 GPa。2 × 2 × 2 的网格与 3 × 3 × 3 相差不超过 5 meV 和 0.2 GPa，所以可以用 2 × 2 × 2 模拟。也可以用 Γ 点模拟，再修正平均值：从模拟中取约二十帧，时间上彼此相隔很远，用两种网格都计算一遍，把差值的平均加到 `thermo` 的各列上。上面表中的状态就是这样计算的：

    <!-- skip-test -->
    ```python
    import numpy as np

    low = DFT(1000.0, kpoints=(1, 1, 1), electron_temperature=t, symmetry=False)
    high = DFT(1000.0, kpoints=(2, 2, 2), electron_temperature=t, symmetry=False)
    change = []
    for frame in frames:  # t 和 frames：某次模拟的温度和若干构型
        a, b = (dft.compute(frame, ("energy", "forces", "virial")) for dft in (low, high))
        change.append((b.energy - b.entropy_term - a.energy + a.entropy_term,
                       (np.trace(a.stress) - np.trace(b.stress)) / 3))  # fmt: skip
    energy, pressure = np.mean(change, axis=0)  # eV 和 GPa
    run = run.with_columns(run["internal_energy"] + energy, run["pressure"] + pressure)
    ```

    对 64 个原子，修正量为每原子 −0.11 到 −0.20 eV，以及 −5 到 −9 GPa。

- **尺寸和时间。** 压强和能量随晶胞尺寸收敛很快，熔化线则不然，因为小的周期性晶体可以过热几千开尔文。

## 配合 Hugoniostat { #with-the-hugoniostat }

也可以用设置了 `electron_temperature` 的 `DFT` 运行 [`ensemble="nphug"`](../simulation/hugoniostat.md)。模拟在给定的压强下把内能驱动到 Hugoniot 曲线上，得到原子的温度。但电子的温度始终是你设置的值。只有两个温度一致时，状态才在 Hugoniot 曲线上。用上一次模拟的平均温度重新模拟，直到两者一致。

这种方法一次得到一个压强下的一个状态。定容模拟用处更广：它们是状态方程上的点，可以配合任何冲击前的状态使用。

<!-- translated from d586347674ad -->
