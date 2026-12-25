# 冲击与温稠密物质 { #shocks-and-warm-dense-matter }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#the-hugoniot-of-a-shock)</p>

强冲击波后方或行星深处的物质，密度可达静止时的数倍，温度高到电子与原子一同被激发。以 `DFT(electron_temperature=T)` 做分子动力学可以描述它：电子处于原子的温度，力和压强是其自由能给出的。64 到 256 个原子的晶胞容纳不下冲击波阵面，也不需要：稳定冲击波后方的状态是平衡态，当其能量、体积和压强满足 E − E₀ = ½(P + P₀)(V₀ − V) 时就位于 Hugoniot 线上。在某一体积和几个温度下做模拟即可把它夹在中间，[`shock_hugoniot`](../properties/shock-hugoniot.md) 则找到它。

金刚石压缩到 8 g/cm³，64 个原子，两个温度：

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

用这种方法得到的碳的状态，但仅取 Γ 点采样并按[下文](#bands-cutoff-and-cell)修正：

| 密度 (g/cm³) | 相 | T (K) | P (GPa) | U<sub>s</sub> (km/s) | u<sub>p</sub> (km/s) |
|---|---|---|---|---|---|
| 5.5 | 金刚石 | 4570 ± 60 | 471.5 ± 0.2 | 19.28 | 6.96 |
| 7.5 | 液态 | 16 750 ± 80 | 1366 ± 2 | 27.04 | 14.37 |
| 8.0 | 液态 | 31 830 ± 90 | 1828 ± 8 | 30.46 | 17.07 |
| 8.5 | 液态 | 50 830 ± 80 | 2419 ± 5 | 34.25 | 20.09 |

这些数值要注意两点。8.5 g/cm³ 的状态位于两次模拟之间，其中最近原子对的重叠分别达 0.44 和 0.50，超出了对这一模守恒赝势[实测检验过](#pseudopotentials)的重叠范围（0.38）。另外，u<sub>p</sub> = 17.07 km/s 处的 U<sub>s</sub>（即第一个可供比较的液态状态）比实验测量值高 2.0 %，约为实验误差的 2.5 倍，原因尚不清楚。

![金刚石的 Hugoniot 线：压强与密度、冲击波速度与粒子速度、温度与压强](images/warm-dense-matter.png)

*从 3.515 g/cm³ 冲击的金刚石：MDAPY（PBE）、[Gregor 等 (2017)](../reference/references.md#gregor2017) 沿 ⟨110⟩ 的实验测量，以及 [Militzer 等 (2021)](../reference/references.md#militzer2021)（FPEOS）数值表中两点之间的状态。MDAPY 的误差棒只来自模拟时长，[其他误差](verification.md#the-hugoniot-of-a-shock)更大。*

**熔化位置。** 在 6.46 g/cm³ 时，两个相都没有位于 Hugoniot 线上的状态：10 000 K 时过热的固体仍在其下方，11 000 K 时它熔化，而液体在 8000 K 时就已在其上方。那里的物质是两者的混合物，单一相的晶胞给不出其比例。请给出 `phases`，两个相都看一看，并用[均方位移](../analysis/msd.md)检查每次模拟是否保持了所称的相。

## 自由能与内能 { #free-energy-and-internal-energy }

`compute` 给出电子的自由能 F = E − TS（力和维里是它的导数），同时给出 `entropy_term`，即以 eV 为单位的 −TS。守恒律中的能量（Hugoniot 关系和热容中用的）是内能，即 `energy` 减去 `entropy_term`：

| 位置 | 名称 | 含义 |
|---|---|---|
| `compute` 的结果，以及标注的 `info` | `entropy_term` | 电子的 −TS（eV），是 `energy` 的一部分；没有 `electron_temperature` 时为 `None`，因为 `smearing` 的熵只是数值上的 |
| 分子动力学的 `thermo` | `internal_energy` | 内能加上原子动能（eV）：`total_energy` 减去 `entropy_term` |

`potential_energy` 和 `total_energy` 含的是自由能：`total_energy` 是 `"nve"` 模拟所守恒的量，而 `internal_energy` 在其中随保持在定温的电子吸收和放出热量而变化。8 g/cm³ 的碳，−TS 在 20 000 K 时为 −1.3 eV/原子，35 000 K 时为 −4.0 eV：若用自由能代替内能，35 000 K 的状态仍会位于 Hugoniot 线下方，而该线在 31 800 K 处。

PBE 和 LDA 是冷电子的能量。使用 `functional="kdt16"` 或 `"lda_gdsmfb"` 时，交换和关联[也是自由能](functionals.md#free-energies-for-hot-electrons)，其熵包含在 `entropy_term` 中。

## 冲击前的状态 { #the-state-before-the-shock }

E₀ 是用同样计算方法得到的静止晶体的内能：相同的赝势、截断能和泛函，k 点按该晶胞收敛。体积 V₀ 取实验值，P₀ 取零或实验压强。

其原子作为量子振子振动，具有零点能，在轻而硬的晶体中它并不小；而模拟中高温的原子是经典的。方程中两者都要算入：远高于 Debye 温度的晶体，其经典能量 3k<sub>B</sub>T/原子*包含*零点能，因此 E₀ 也需要它。[声子](dfpt.md)给出它：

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

对 3.515 g/cm³ 的金刚石，300 K 时它为 0.186 eV/原子，其中 0.180 eV 在 0 K 时就已存在：300 K 的经典能量 0.078 eV 会漏掉一半以上。若 E₀ 中不含任何振动，上述 8 g/cm³ 的状态得出的温度会低 1500 K。

## 经典原子 { #classical-atoms }

模拟中的原子是经典的。在温度 T 下它遗漏的是量子振子能量减去 3k<sub>B</sub>T，对 Debye 温度 Θ 约为每原子 3k<sub>B</sub>Θ²/(20 T)，由该模拟密度下的声子得到：金刚石在 6.46 g/cm³、6000 K 时为 23 meV/原子，10 000 K 时为 14 meV，而 3k<sub>B</sub>T 分别为 1.55 和 2.59 eV。这些是对其声子求和的结果；该公式取 Θ = 3270 K 时给出同样的值。更低温度下，[路径积分](../simulation/pimd.md)（`beads=`）使原子量子化，代价是每个珠子都要做一次 DFT。

## 赝势 { #pseudopotentials }

**芯区重叠。** 赝势只在其芯半径之外才代表原子。在压缩物质中，以及高温液体中快速原子之间，两个原子会靠近到小于两者半径之和。`last["core_overlap"]` 给出有多深，即最近原子对的 1 − d/(r₁ + r₂)，其中半径取文件中投影子终止处；超过 0.35 时计算器警告一次。

在碳上的实测：8 个偏离格点的原子，4.2 到 8.5 g/cm³、10 000 K，对照含全部六个电子、芯半径 0.7 bohr 的赝势（[具体数值](verification.md#the-hugoniot-of-a-shock)）：PseudoDojo 模守恒文件（1.31 bohr）和某 PAW 文件（1.58 bohr）在重叠不超过 0.35 时力的误差在 1.1 % 以内，重叠 0.44 到 0.48 时（PAW）偏差 2.5 到 2.8 %。该阈值只是提示检查的信号，并非误差界限：它只在碳上测过。

优先选半径最小的文件（多数文件在开头列出半径），并在最高密度下用更硬的、或价电子更多的赝势检查压强和力。

**冻结芯。** 芯中能级保持填满。能量为 ε 的能级按 exp(−(μ − ε)/k<sub>B</sub>T) 被腾空：它必须位于化学势 μ 以下 12 k<sub>B</sub>T 或更深，此时约 1e-5 为空。常密度下碳的 1s 能级深 284 eV，铝的 2p 深 73 eV（[X-ray Data Booklet](https://xdb.lbl.gov/Section1/Table_1-1a.htm)），分别可用到约 270 000 K 和 70 000 K；压缩会使两者移动。过渡金属需要把半芯能级放入价电子。

## 能带、截断能与晶胞 { #bands-cutoff-and-cell }

- **能带。** 不给 `bands`：计算器取温度所需的能带数，并在最高能带仍含电子时再加一些（[热电子](hot-electrons.md#the-calculator-with-hot-electrons)）。6.46 g/cm³ 的 64 个碳原子，冷态时有 128 条满带，6000 K 时取 158 条，10 000 K 时 186 条，20 000 K 时 240 条。从 3 eV 起，其上的电子按[自由气体](hot-electrons.md#electrons-above-the-bands)计入。
- **截断能。** 能带达到 `encut` 的一半时会有警告。固定截断能下的压强缺少 Pulay 应力；请在更高 `encut` 下比较一个构型的压强。
- **k 点。** 对 64 个原子只取 Γ 点不够：6.46 g/cm³、10 000 K 液态碳的一个构型，用 3 × 3 × 3 个 k 点使内能降低 0.15 eV/原子、压强降低 4 GPa，而 2 × 2 × 2 与 3 × 3 × 3 的结果相差在 5 meV 和 0.2 GPa 以内。可以用 2 × 2 × 2 跑，也可以用 Γ 跑并修正平均值：从该轨迹中取时间上相隔很远的约二十帧，两种方式都计算，把平均差加到 `thermo` 的各列上。上面的状态就是这样得到的：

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

    对 64 个原子，该平均差为 −0.11 到 −0.20 eV/原子和 −5 到 −9 GPa。
- **尺寸与时间。** 压强和能量随晶胞尺寸收敛很快；熔化线不然：小的周期性晶体会过热数千开尔文。

## 配合 Hugoniostat { #with-the-hugoniostat }

在带 `electron_temperature` 的 `DFT` 上使用 [`ensemble="nphug"`](../simulation/hugoniostat.md)，把内能驱向 Hugoniot 线，但电子温度保持给定值，而原子温度由模拟给出。只有两者一致时状态才在 Hugoniot 线上：用上一次模拟的平均温度重新运行，直到两者一致。它给出某一压强下的一个状态，而定容模拟得到的是物态方程上的点，可用于任何参考态。

<!-- translated from 0cb7874fab7c -->
