# 路径积分

<p class="runs-on" markdown>**运行位置** CPU，珠子可分在[多进程](processes.md)上 · 力可在 [GPU](gpu.md) 上 · 不支持 LAMMPS</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 引擎没有路径积分。`MolecularDynamics(system, LAMMPS(...), beads=P, engine="mdapy")` 在 MDAPY 动力学中运行它们，每个珠子的力由 LAMMPS 计算，单进程。见 [MDAPY 动力学中的 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

`MolecularDynamics(system, potential, beads=P)` 把原子核当作量子粒子：即路径积分分子动力学，每个原子是由弹簧连接的 `P` 个珠子组成的环聚合物，每个珠子感受整个势函数。轻原子（氢、锂、氦）和任何远低于其 Debye 温度的原子是量子的：它们保留零点能，分布范围比经典原子大，从而改变结构、热容、热膨胀和氢的扩散。随珠子数增大，平均值趋于量子核的平均值。

氢原子在 300 K 下由 $\hbar\omega = 0.2$ eV 的弹簧束缚，即量子能量已知的谐振子，取 2 到 16 个珠子：

```python
import math

import numpy as np

import mdapy
from mdapy import units
from mdapy.calculators import Springs
from mdapy.simulation import MolecularDynamics

kb, hbar = units.BOLTZMANN, units.PLANCK / (2 * math.pi)  # eV/K, eV ps
temperature, quantum = 300.0, 0.2  # K，ħω（eV）
w = quantum / hbar  # 1/ps
rng = np.random.default_rng(0)
sites = rng.uniform(0, 20, (32, 3))
atoms = mdapy.System(sites, mdapy.Box(20.0), elements="H")
stiffness = 1.008 * w * w * units.AMU_A2_PER_PS2_TO_EV  # eV/Å²，m ω²
springs = Springs(sites, np.full(len(atoms), stiffness))

kinetic, spreads = {}, {}
for beads in (2, 4, 8, 16):
    with MolecularDynamics(atoms, springs, timestep=0.0005, beads=beads) as md:
        md.velocities(temperature, seed=1)
        options = {"ensemble": "nvt", "thermostat": "langevin",
                   "temperature": temperature, "thermostat_damping": 0.05}  # fmt: skip
        md.run(1000, **options)  # 达到平衡
        spread = []  # 每 50 步记录珠子沿 x 的位置
        for frame in md.iterate(4000, thermo=10, save_every=50, **options):
            for bead in md.beads:
                d = bead["positions"][:, 0] - sites[:, 0]
                spread.append(d - 20.0 * np.round(d / 20.0))  # 最近像
        thermo = md.thermo.filter(md.thermo["step"] > 1000)
        kinetic[beads] = thermo["kinetic_energy"].mean() / len(atoms)  # 每原子 eV
        spreads[beads] = np.concatenate(spread)
```

每个原子的动能随珠子数的变化，以及 16 个珠子时珠子所在位置：

```python
from mdapy.visualization import plot

beta = 1 / (kb * temperature)


def ring_polymer(beads):  # 有限环聚合物每原子的动能
    wk = 2 * beads / (beta * hbar) * np.sin(np.pi * np.arange(beads) / beads)
    return 1.5 / beta * np.sum(w**2 / (w**2 + wk**2))


with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    p = np.arange(1, 33)
    a.plot(p, [ring_polymer(k) for k in p], label="Ring polymer, exact")
    a.plot(list(kinetic), list(kinetic.values()), "o", label="MDAPY")
    a.axhline(0.75 * quantum / math.tanh(beta * quantum / 2), ls="--", c="0.4",
              label="Quantum")  # fmt: skip
    a.axhline(1.5 * kb * temperature, ls=":", c="0.4", label="Classical")
    a.set(xlabel="Beads", ylabel="Kinetic energy (eV per atom)", xscale="log")
    a.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    a.legend()
    x = np.linspace(-0.35, 0.35, 200)
    for variance, label in (
        # ħ / (2 m ω) coth(βħω / 2)，单位 Å²
        (hbar / (2 * 1.008 * w * units.AMU_A2_PER_PS2_TO_EV)
         / math.tanh(beta * quantum / 2), "Quantum"),
        (kb * temperature / stiffness, "Classical"),
    ):  # fmt: skip
        b.plot(x, np.exp(-x * x / (2 * variance)) / np.sqrt(2 * np.pi * variance),
               label=label)  # fmt: skip
    b.hist(spreads[16], bins=60, range=(-0.35, 0.35), density=True, color="0.8",
           label="Beads of 16")  # fmt: skip
    b.set(
        xlabel="Distance from the site along x (Å)", ylabel="Probability density (1/Å)"
    )
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/pimd", formats=("png",))
```

![弹簧上氢的动能随珠子数变化，以及珠子围绕格点的分布](images/pimd.png)

*a：质心维里给出的每原子动能随珠子数变化，落在有限环聚合物的精确能量上；珠子越多越接近 $\frac{3}{4}\hbar\omega \coth(\beta\hbar\omega/2)$ 的量子值 0.150 eV，将近经典值 $\frac{3}{2} k_B T$（0.039 eV）的四倍。b：16 个珠子围绕格点的分布与量子谐振子一致，是 300 K 经典振子的两倍宽，这就是零点运动。*

## 参数 { #parameters }

`MolecularDynamics` 的 `beads`，1 或更大的 int32；默认值 1 即经典。运行取[运行](running.md)的选项，外加下列：

| 选项 | 有珠子时的含义 |
|---|---|
| `ensemble` | `"nvt"`，对量子正则系综取样；`"npt"`，量子等温等压系综；或 `"nve"`，环聚合物分子动力学 (RPMD) |
| `temperature` | 一个温度，`"nve"` 也要：它决定环聚合物的弹簧 |
| `thermostat` | `"nvt"` 和 `"npt"` 时为 `"langevin"`：路径积分 Langevin 恒温器 PILE_L |
| `thermostat_damping` | 质心的阻尼时间（ps），其他模式临界阻尼；`math.inf` 使质心自由，即恒温 RPMD (TRPMD) |
| `pressure` | `"npt"` 时一个压强（GPa） |
| `barostat` | `"npt"` 时为 `"iso"`：盒子保持形状，各长度一起缩放 |
| `barostat_damping` | 恒压器时间（ps），决定其质量；默认 1000 个时间步 |
| `seed` | 恒温器和恒压器随机力的种子；带种子的运行抽取[同一个序列](ensembles.md#seeds-over-several-runs) |

`md.beads` 给出各珠子处的原子，即 `P` 个体系的 tuple，珠子号在 `info["bead"]`；`md.system`、`iterate` 和 `save_every` 的帧以及续算的体系是质心，即每个原子各珠子的平均位置和速度。

## 在压强下 { #at-a-pressure }

用 `ensemble="npt"` 时盒子跟随量子核的压强，它因零点运动而升高：20 K、零压的氖（晶格常数 4.46 Å 的晶体），8 个珠子，对比 LAMMPS 的 `fix pimd/langevin`（`ensemble npt barostat BZP iso 0.0
taup 1.0`）：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones

neon = build_crystal("fcc", 4.46, elements="Ne", repeat=(4, 4, 4))
lj = LennardJones({"Ne": (0.0031, 2.74)}, 8.0)
with MolecularDynamics(neon, lj, timestep=0.002, beads=8) as md:
    md.velocities(20.0, seed=4711)
    md.run(12000, ensemble="npt", thermostat="langevin", temperature=20.0,
           thermostat_damping=0.1, pressure=0.0, barostat="iso",
           barostat_damping=1.0, seed=4711, thermo=10)  # fmt: skip
    thermo = md.thermo.filter(md.thermo["step"] > 2000)
```

| 最后 10 000 步的平均 | MDAPY | LAMMPS |
|---|---:|---:|
| 体积 (Å³) | 5763 ± 7 | 5759 ± 7 |
| 势能 (eV) | −5.199 ± 0.009 | −5.204 ± 0.008 |
| 动能，质心维里 (eV) | 0.9913 ± 0.0010 | 0.9929 ± 0.0009 |
| 压强，质心维里 (GPa) | −0.0002 ± 0.0003 | 0.0001 ± 0.0003 |

*256 个原子的氖，标准误差由 20 个分块得出。晶体比起始的 4.46 Å 盒子大 1.5 %，动能是经典值 0.66 eV 的 1.5 倍：轻原子的零点运动。*

示例[氢化锂的同位素](../examples/lih-isotopes.md)用这种方法、40 个珠子运行五种同位素组成的 LiH，得到实验测得的晶格参数对质量的依赖。

## 多进程 { #on-many-processes }

在 `mpirun` 下珠子在进程间分担，每个进程计算自己珠子的力，`P` 个珠子至多 `P` 个进程；每个进程随后走相同的步，运行与单进程一致。一个珠子的原子不再进一步划分：

```bash
MDAPY_NUM_THREADS=1 mpirun -np 8 python pimd.py  # 8 个珠子，每进程一个
```

## 结果 { #results }

`thermo` 记录量子估计量：

| 列 | 单位 | 含义 |
|---|---|---|
| `potential_energy` | eV | 势能在珠子上的平均 |
| `kinetic_energy` | eV | 原子核动能，质心维里估计量 |
| `total_energy` | eV | 两者之和 |
| `primitive_kinetic_energy` | eV | 原始估计量的动能，平均相同但噪声更大 |
| `pressure`、`stress` | GPa | 质心维里的 |
| `temperature` | K | 珠子速度的温度，恒温器保持在 `temperature` |
| `spring_energy` | eV | 所有环聚合物弹簧的能量 |
| `ring_polymer_energy` | eV | 环聚合物能量（珠子、势能和弹簧），`"nve"` 保持它 |

## 定义 { #definition }

环聚合物按下列哈密顿量取样：

$$
H_P = \sum_{k=1}^{P} \left[ \sum_i \frac{|\mathbf{p}_i^{(k)}|^2}{2 m_i} + V(\mathbf{q}^{(k)}) \right]
+ \sum_{k=1}^{P} \sum_i \frac{1}{2} m_i \omega_P^2 \left| \mathbf{q}_i^{(k)} - \mathbf{q}_i^{(k+1)} \right|^2,
\qquad \omega_P = \frac{P k_B T}{\hbar},
$$

温度为 $P T$，每个原子的珠子成环，$k = P + 1$ 即第一个 ([Ceriotti et al. (2010)](../reference/references.md#ceriotti2010))。每一步是自由环聚合物简正模式中的 BAOAB：势函数力的半个冲量、自由环聚合物精确的半步、恒温器、自由环聚合物另外半步、力、以及另一半冲量。PILE_L 把每个原子的质心以 `thermostat_damping` 阻尼，其他频率为 $\omega_k = 2 \omega_P \sin(\pi k / P)$ 的模式以 $1 / 2\omega_k$ 临界阻尼。

阻尼为 `math.inf` 时质心没有摩擦和噪声：它们只受力运动（同 RPMD），而其他模式保持温度。这就是恒温 RPMD，用于扩散和振动谱等动力学，恒温器阻尼环聚合物的伪振动但不阻尼原子本身的运动：

<!-- skip-test -->
```python
import math

md.run(10_000, ensemble="nvt", thermostat="langevin", temperature=300,
       thermostat_damping=math.inf)  # fmt: skip
```

在压强下，Bussi、Zykova-Timan 和 Parrinello ([2009](../reference/references.md#bussi2009)) 的各向同性恒压器作用于质心，同 LAMMPS 中带 `barostat BZP` 的 `fix pimd/langevin` 以及 i-PI：其变化率 $\dot\epsilon$（质量 $W = 3 N \tau^2 P k_B T$，$\tau$ 为 `barostat_damping`）在力的半步中被
$3 [P V (p_\text{cv} - p) + P k_B T] / W$ 推动，$p_\text{cv}$ 为质心维里压强、$p$ 为设定值；并在恒温器步中像质心一样带噪声阻尼。在自由环聚合物的半步中，质心和盒子关于盒子中部增大 $e^{\dot\epsilon h}$，质心速度精确地缩小 $e^{-\dot\epsilon h}$；其他模式不受恒压器作用。

质心维里动能为

$$
K = \frac{3 N k_B T}{2} - \frac{1}{2P} \sum_{k, i} \left( \mathbf{q}_i^{(k)} - \mathbf{q}_i^{c} \right) \cdot \mathbf{F}_i^{(k)},
$$

其中 $\mathbf{q}^c$ 为每个原子的质心，$\mathbf{F}^{(k)}$ 为珠子 $k$ 上的力。体系在远低于其振动的 $\hbar\omega / k_B$ 的温度下是量子的；所需珠子数随 $\hbar \omega_\text{max} / k_B T$ 增长，300 K 的水约 32 个。

## 错误 { #errors }

当 `beads` 不是正整数、与 `LAMMPS` 计算器或 `movable` 列并用时，`MolecularDynamics` 抛出 `InvalidParameter`。运行在以下情况抛出该异常：系综不是 `"nvt"`、`"npt"` 和 `"nve"`，`"nvt"` 或 `"npt"` 配 `"langevin"` 以外的恒温器，没有温度或给了两个，带控制项；`"npt"` 时恒压器不是 `"iso"`、两个压强、盒子不在每个方向周期、计算器没有维里。没有珠子的运行对 `math.inf` 的 `thermostat_damping` 抛出它，任何运行对非正值抛出它。

!!! quote "请引用"
    [Ceriotti et al. (2010)](../reference/references.md#ceriotti2010)；在压强下还要引用 [Bussi et al. (2009)](../reference/references.md#bussi2009)。

<!-- translated from d6771713fc73 -->
