# 路径积分

<p class="runs-on" markdown>**运行环境** CPU，珠子可以分给[多个进程](processes.md) · 力可以在 [GPU](gpu.md) 上计算 · 不支持 LAMMPS</p>

!!! tip "使用 LAMMPS 势函数时"
    要用 LAMMPS 的势函数做路径积分，请在单个进程中使用 `MolecularDynamics(system, LAMMPS(...), beads=P, engine="mdapy")`。这时动力学由 MDAPY 完成，每个珠子上的力由 LAMMPS 计算，详见 [在 MDAPY 自带的分子动力学中使用 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

对于氢、锂、氦这样的轻原子，以及温度远低于 Debye 温度的任何原子，经典分子动力学不准确。这样的原子核有零点能，分布的范围也比经典原子大，因此结构、热容、热膨胀和氢的扩散都会改变。

要把原子核当作量子粒子处理，可以用路径积分分子动力学 `MolecularDynamics(system, potential, beads=P)`。每个原子变成一个环聚合物，也就是由弹簧连成一圈的 `P` 个珠子，每个珠子都受到完整的势函数的作用。珠子越多，平均值就越接近量子原子核的结果。

下面的例子中，氢原子在 300 K 下由 $\hbar\omega = 0.2$ eV 的弹簧系在各自的位置上。它们是谐振子，量子能量已知，所以可以检验结果。模拟分别用 2、4、8 和 16 个珠子：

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
                spread.append(d - 20.0 * np.round(d / 20.0))  # 最近的周期镜像
        thermo = md.thermo.filter(md.thermo["step"] > 1000)
        kinetic[beads] = thermo["kinetic_energy"].mean() / len(atoms)  # 每原子 eV
        spreads[beads] = np.concatenate(spread)
```

画出每个原子的动能随珠子数的变化，以及用 16 个珠子时珠子的位置：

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

*a：每个原子的动能随珠子数的变化，用质心维里计算。实线是珠子数相同的环聚合物的精确结果。b：16 个珠子在各自位置附近的分布，与量子谐振子和经典谐振子比较。*

**动能（a）。** 模拟得到的能量落在精确的曲线上。珠子越多，越接近量子值 0.150 eV，即 $\frac{3}{4}\hbar\omega \coth(\beta\hbar\omega/2)$。这接近经典值 $\frac{3}{2} k_B T$（0.039 eV）的四倍。

**分布范围（b）。** 珠子的分布与量子分布一致，宽度是 300 K 下经典分布的两倍。这就是零点运动。

## 参数 { #parameters }

`MolecularDynamics` 的 `beads` 是大于等于 1 的 int32，默认值 1 就是经典动力学。`run` 和 `iterate` 接受[运行分子动力学](running.md)中的参数。使用珠子时，其中一些参数有特殊的含义：

| 选项 | 有珠子时的含义 |
|---|---|
| `ensemble` | `"nvt"` 对量子正则系综抽样，`"npt"` 对量子等温等压系综抽样，`"nve"` 是环聚合物分子动力学（RPMD） |
| `temperature` | 一个温度。`"nve"` 也需要它，因为环聚合物的弹簧由它决定 |
| `thermostat` | 使用 `"nvt"` 和 `"npt"` 时必须设为 `"langevin"`，这里它是路径积分的 Langevin 恒温器 PILE_L |
| `thermostat_damping` | 质心的阻尼时间，单位 ps。其他模式为临界阻尼。设为 `math.inf` 时质心没有阻尼，见[质心的动力学](#dynamics-of-the-centroids) |
| `pressure` | 使用 `"npt"` 时的一个压强，单位 GPa |
| `barostat` | 使用 `"npt"` 时为 `"iso"`：盒子形状不变，所有边长按同一比例缩放 |
| `barostat_damping` | 恒压器的时间，单位 ps，决定恒压器的质量，默认 1000 个时间步 |
| `seed` | 恒温器和恒压器的随机力的种子。几段模拟用同一个种子时，会延续[同一个随机数序列](ensembles.md#seeds-over-several-runs) |

**需要多少个珠子？** 所需的珠子数与 $\hbar \omega_\text{max} / k_B T$ 成正比，其中 $\omega_\text{max}$ 是最高的振动频率。300 K 的水约需要 32 个。温度远低于 $\hbar\omega / k_B$ 时，量子效应就很重要。

**得到的是哪些原子？** `md.beads` 是 `P` 个体系的元组，每个珠子一个，珠子的编号在 `info["bead"]` 中。`md.system`、`iterate` 和 `save_every` 得到的帧，以及续算文件中的体系，都是质心，即每个原子的所有珠子的平均位置和平均速度。

## 在给定压强下 { #at-a-pressure }

使用 `ensemble="npt"` 时，盒子会按量子原子核的压强调整。由于零点运动，这个压强比经典的高。下面以 20 K、零压下的氖为例，用 8 个珠子，晶体的晶格常数从 4.46 Å 开始：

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

下表与 LAMMPS 的 `fix pimd/langevin` 比较，LAMMPS 的设置是 `ensemble npt barostat BZP iso 0.0 taup 1.0`：

| 最后 10 000 步的平均 | MDAPY | LAMMPS |
|---|---:|---:|
| 体积 (Å³) | 5763 ± 7 | 5759 ± 7 |
| 势能 (eV) | −5.199 ± 0.009 | −5.204 ± 0.008 |
| 动能，质心维里 (eV) | 0.9913 ± 0.0010 | 0.9929 ± 0.0009 |
| 压强，质心维里 (GPa) | −0.0002 ± 0.0003 | 0.0001 ± 0.0003 |

*256 个原子的氖。标准误差由 20 个分块算出。*

最后晶体的体积比起始盒子大 1.5 %。由于零点运动，动能是经典值 0.66 eV 的 1.5 倍。

更大的例子见[氢化锂的同位素](../examples/lih-isotopes.md)。它用 40 个珠子模拟五种同位素组成的 LiH，得到的晶格常数随质量的变化与实验相符。

## 使用多个进程 { #on-many-processes }

用 `mpirun` 启动时，各进程分担珠子，每个进程计算自己那些珠子上的力。`P` 个珠子最多可以用 `P` 个进程，一个珠子的原子不会再分给多个进程。每个进程做的步骤都相同，结果与单进程一样：

```bash
MDAPY_NUM_THREADS=1 mpirun -np 8 python pimd.py  # 8 个珠子，每进程一个
```

## 结果 { #results }

`thermo` 记录量子估计量：

| 列 | 单位 | 含义 |
|---|---|---|
| `potential_energy` | eV | 势能，对所有珠子取平均 |
| `kinetic_energy` | eV | 原子核的动能，用质心维里估计量计算 |
| `total_energy` | eV | 上面两项之和 |
| `primitive_kinetic_energy` | eV | 用原始（primitive）估计量计算的动能，平均值相同，但噪声更大 |
| `pressure`、`stress` | GPa | 由质心维里得到 |
| `temperature` | K | 由珠子的速度得到。恒温器使它保持在设定的 `temperature` |
| `spring_energy` | eV | 所有环聚合物的弹簧的能量 |
| `ring_polymer_energy` | eV | 珠子的动能、珠子的势能与弹簧能量之和，使用 `"nve"` 时守恒 |

## 定义 { #definition }

环聚合物按下面的哈密顿量抽样：

$$
H_P = \sum_{k=1}^{P} \left[ \sum_i \frac{|\mathbf{p}_i^{(k)}|^2}{2 m_i} + V(\mathbf{q}^{(k)}) \right]
+ \sum_{k=1}^{P} \sum_i \frac{1}{2} m_i \omega_P^2 \left| \mathbf{q}_i^{(k)} - \mathbf{q}_i^{(k+1)} \right|^2,
\qquad \omega_P = \frac{P k_B T}{\hbar},
$$

温度为 $P T$（[Ceriotti et al. (2010)](../reference/references.md#ceriotti2010)）。一个原子的珠子连成一圈，所以第 $P + 1$ 个珠子就是第一个珠子。

**动能**用质心维里计算：

$$
K = \frac{3 N k_B T}{2} - \frac{1}{2P} \sum_{k, i} \left( \mathbf{q}_i^{(k)} - \mathbf{q}_i^{c} \right) \cdot \mathbf{F}_i^{(k)},
$$

其中 $\mathbf{q}^c$ 是每个原子的质心，$\mathbf{F}^{(k)}$ 是珠子 $k$ 上的力。

**一步**在自由环聚合物的简正模式中，按 BAOAB 的顺序进行：

1. 用势函数的力更新半步速度；
2. 自由环聚合物走半步，这一步有精确解；
3. 恒温器；
4. 自由环聚合物再走半步；
5. 重新计算力，再更新半步速度。

**恒温器** PILE_L 对每个原子的质心加阻尼，阻尼时间是 `thermostat_damping`。其他每个模式的频率是 $\omega_k = 2 \omega_P \sin(\pi k / P)$，都是临界阻尼，阻尼时间是 $1 / 2\omega_k$。

### 质心的动力学 { #dynamics-of-the-centroids }

要研究扩散、振动谱这类动力学性质，恒温器就不应当干扰原子的运动。阻尼设为 `math.inf` 时，质心既没有摩擦，也没有随机力，只在势函数的力作用下运动，与 RPMD 相同，而其他模式仍保持在设定的温度。这种方法称为恒温 RPMD（TRPMD）。它的恒温器抑制环聚合物不真实的振动，但不影响原子本身的运动：

<!-- skip-test -->
```python
import math

md.run(10_000, ensemble="nvt", thermostat="langevin", temperature=300,
       thermostat_damping=math.inf)  # fmt: skip
```

### 恒压器 { #the-barostat }

这里使用 Bussi、Zykova-Timan 和 Parrinello（[2009](../reference/references.md#bussi2009)）的各向同性恒压器。它作用在质心上，与 i-PI 以及 LAMMPS 中设了 `barostat BZP` 的 `fix pimd/langevin` 相同。盒子的增长速率是 $\dot\epsilon$，对应的质量是 $W = 3 N \tau^2 P k_B T$，其中 $\tau$ 是 `barostat_damping`：

- 在力的半步中，$\dot\epsilon$ 的变化率是 $3 [P V (p_\text{cv} - p) + P k_B T] / W$。这里 $p_\text{cv}$ 是质心维里的压强，$p$ 是设定的压强。
- 在恒温器的一步中，$\dot\epsilon$ 与质心一样受到阻尼和随机力。
- 在自由环聚合物长度为 $h$ 的半步中，质心和盒子以盒子中心为中心放大 $e^{\dot\epsilon h}$ 倍，质心的速度乘以 $e^{-\dot\epsilon h}$，两者都是精确解。其他模式不受恒压器影响。

## 错误 { #errors }

`beads` 不是正整数时，`MolecularDynamics` 会抛出 `InvalidParameter`。珠子多于一个时，如果体系有固定原子的 `movable` 列，或者势函数带有磁矩，或者使用 `LAMMPS` 计算器却没有设 `engine="mdapy"`，也会抛出该异常。

使用珠子时，`run` 和 `iterate` 在下面几种情况会抛出 `InvalidParameter`：

- 系综不是 `"nvt"`、`"npt"` 或 `"nve"`，或者 `"nvt"` 或 `"npt"` 的恒温器不是 `"langevin"`；
- 没有设温度，或者设了两个不同的温度；
- 设了任何 `controls`；
- 使用 `"npt"` 时，恒压器不是 `"iso"`，设了两个不同的压强，盒子不是在每个方向上都是周期的，或者计算器不能计算维里。

在任何模拟中，`thermostat_damping` 都必须为正。只有使用珠子时，才能设为 `math.inf`。

!!! quote "请引用"
    [Ceriotti et al. (2010)](../reference/references.md#ceriotti2010)；设定压强时，还有 [Bussi et al. (2009)](../reference/references.md#bussi2009)。

<!-- translated from 20f0c307ba50 -->
