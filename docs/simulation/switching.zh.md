# 势函数之间的切换

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · 不支持 LAMMPS</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 引擎没有 `Switch`。使用 LAMMPS 计算器时，`MolecularDynamics(..., engine="mdapy")` 在 MDAPY 动力学中运行它，每一步的力由 LAMMPS 计算。见 [MDAPY 动力学中的 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

`Switch` 是 MDAPY 中[分子动力学](running.md)运行的一个[控制项](controls.md)，沿运行把势函数过渡为另一个：力取自 $(1-\lambda) U + \lambda U_\mathrm{target}$，$\lambda$ 从 0 变到 1 或反向。$U_\mathrm{target} - U$ 沿该路径的平均值就是两者自由能之差，[`free_energy`](../properties/free-energy.md) 即这样计算：从固体到 [`Springs`](#springs) 的 Einstein 晶体，或从液体到 [Uhlenbeck–Ford 模型](potentials/pair-potentials.md#the-uhlenbeckford-model)。

下面把 40 K 的固态氩在 20 ps 内切换为其原子位置上的弹簧，再切换回来，使用保持动量的 Langevin 恒温器，使晶体不会漂离其弹簧：

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import LennardJones, Springs
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import Switch

argon = LennardJones({"Ar": (0.0104, 3.4)}, 8.5, shift=True)
crystal = minimize(
    build_crystal("fcc", 5.26, elements="Ar", repeat=3),
    argon,
    cell="full",
    max_stress=1e-4,
).system
springs = Springs(crystal["positions"], 0.2)  # eV/Å²，系在原子的位置上
langevin = dict(
    ensemble="nvt",
    temperature=40.0,
    thermostat="langevin",
    thermostat_damping=0.1,
    keep_momentum=True,
)
paths = {}
with MolecularDynamics(crystal, argon, timestep=0.002) as md:
    md.velocities(80.0, seed=1)
    md.run(2000, seed=2, **langevin)
    for name, (start, stop), seed in (
        ("there", (0.0, 1.0), 3),
        ("back", (1.0, 0.0), 5),
    ):
        first = len(md.thermo)
        switch = Switch(springs, start=start, stop=stop, name="fl")
        md.run(10000, thermo=10, seed=seed, controls=switch, **langevin)
        rows = md.thermo[first:]
        paths[name] = (rows["fl_lambda"].to_numpy(), rows["fl_difference"].to_numpy())
        md.run(
            2000,
            seed=seed + 1,
            controls=Switch(springs, start=stop, stop=stop),
            **langevin,
        )

n = len(crystal)
there = np.trapezoid(paths["there"][1], paths["there"][0]) / n
back = np.trapezoid(paths["back"][1], paths["back"][0]) / n
0.5 * (there - back), 0.5 * (there + back)  # 每原子 0.0760 eV，损失 5e-5 eV
```

两个积分之差的一半是弹簧的自由能减去晶体的自由能；两者之和的一半是沿途损失的热量，当切换足够慢时它很小：

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    for name, (lam, difference) in paths.items():
        ax.plot(lam, difference / n * 1000, label=name)
    ax.set(xlabel="λ", ylabel="Energy of the springs minus the crystal (meV/atom)")
    ax.legend()
    plot.save(fig, "images/switching", formats=("png",))
```

![往返切换中弹簧能量与晶体能量之差](images/switching.png)

*40 K 的氩中弹簧与晶体的能量差随 λ 的变化，从晶体到弹簧再返回：两条路径重合，因为切换足够慢，原子跟得上。*

## Switch { #switch }

`Switch(target, *, start=0.0, stop=1.0, name=None)`，通过 `controls` 传给 `run` 或 `iterate`。

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `target` | `Calculator` 或 `None` | | 另一个相互作用，例如 `Springs` 或 `UhlenbeckFord`；`None` 表示没有，即理想气体 |
| `start` | float64 | 0.0 | 运行开始时的 λ，0 到 1 |
| `stop` | float64 | 1.0 | 运行结束时的 λ，0 到 1 |
| `name` | str | `None` | 一个单词：`thermo` 记录 `<name>_lambda` 和 `<name>_difference` |

- λ 按 LAMMPS `fix ti/spring` 的 `function 2` 切换函数从 `start` 变到 `stop`：$\lambda = s(t)$，$t$ 为运行已完成的比例，$s(t) = t^5 (70 t^4 - 315 t^3 + 540 t^2 - 420 t + 126)$，它在两端离开和到达时斜率为零；两端相同时 λ 保持为 `start`。它在每一步开始时设定。
- 力、能量和维里为运行的势函数乘以 $(1-\lambda)$ 加目标乘以 λ；不计算维里的目标（如 `Springs`）不增加维里，同 LAMMPS 的 `fix ti/spring` 不增加维里。`thermo` 的 `potential_energy` 是混合体系的势能。
- 每次记录时，`<name>_lambda` 是 λ，`<name>_difference` 是目标能量减去势函数能量（eV），两者都不缩放：在慢速运行中它们对 λ 的积分就是两者自由能之差。
- `Switch` 在 MDAPY 中、CPU 或 [GPU](gpu.md) 上运行。在 GPU 上目标也在那里计算：`device="cuda"` 的计算器、`Springs` 或 `None`；一个按两个截断半径中较长者构建的近邻列表供两者使用。运行与 LAMMPS 逐步一致：对 Uhlenbeck–Ford 目标，对应 λ 为步变量的 `pair_style hybrid/scaled`；对 `Springs`，对应 `function 2` 的 `fix ti/spring`。

## Springs { #springs }

`mdapy.calculators.Springs(sites, constants)` 用谐振弹簧把每个原子系在自己的格点上，$E = k |\mathbf{x} - \mathbf{x}_0|^2 / 2$，位移取跨周期方向到格点最近镜像的位移：即自由能已知的 Einstein 晶体。

| 参数 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `sites` | (N, 3) float64 | Å | 每个原子的格点，按原子顺序 |
| `constants` | float64 或 (N,) float64 | eV/Å² | 全部原子或各原子的弹簧常数，须为正 |

它计算 `energy`、`atomic_energies` 和 `forces`，不计算维里。

## 错误 { #errors }

当目标既不是计算器也不是 `None`，或 `start`、`stop` 不在 0 到 1 内时，`Switch` 抛出 `InvalidParameter`；一次运行中有两个 `Switch`、恒压器配不计算维里的目标、在 LAMMPS 中使用 `Switch`、势函数在 GPU 上而目标不在 GPU 上计算，以及两个控制项同名时，`run` 和 `iterate` 抛出该异常。当格点不是 (N, 3) 有限数、弹簧常数不为正，或体系原子数不同时，`Springs` 抛出该异常。

!!! quote "请引用"
    切换到弹簧时引用 [Frenkel and Ladd (1984)](../reference/references.md#frenkel1984) 和 [Freitas et al. (2016)](../reference/references.md#freitas2016)。

<!-- translated from 94f3c230ab89 -->
