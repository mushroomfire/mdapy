# 势函数之间的切换

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · 不支持 LAMMPS</p>

!!! tip "使用 LAMMPS 势函数时"
    由 LAMMPS 移动原子时，没有 `Switch`。使用 LAMMPS 计算器时，请写成 `MolecularDynamics(..., engine="mdapy")`，由 MDAPY 移动原子，LAMMPS 计算每一步的力，见[在 MDAPY 自带的分子动力学中使用 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

体系的自由能不能由一次模拟取平均得到，但两个势函数的自由能之差可以算出来，方法是在模拟过程中把一个势函数逐渐变成另一个。`Switch` 就是做这件事的。它是[分子动力学](running.md)的[控制项](controls.md)，让原子受到 $(1-\lambda) U + \lambda U_\mathrm{target}$ 对应的力，同时 $\lambda$ 从 0 变到 1，或者反过来。

目标势函数的自由能减去原势函数的自由能，等于一个对 $\lambda$ 的积分：

$$
F_\mathrm{target} - F = \int_0^1 \langle U_\mathrm{target} - U \rangle_\lambda \, d\lambda,
$$

其中 $\langle\dots\rangle_\lambda$ 表示在这个 $\lambda$ 下用混合后的力做模拟得到的平均值。如果模拟中 λ 变化得很慢，就可以用沿途的值代替这些平均值。只要目标的自由能已知，就能得到体系的自由能。固体的目标是由 [`Springs`](#springs) 组成的 Einstein 晶体，液体的目标是 [Uhlenbeck–Ford 模型](potentials/pair-potentials.md#the-uhlenbeckford-model)。整套计算可以直接交给 [`free_energy`](../properties/free-energy.md)。

下面的例子用 20 ps 把 40 K 的固态氩切换成系在各原子格点上的弹簧，再切换回来。Langevin 恒温器设成保持总动量，这样晶体就不会从弹簧上漂走：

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

两个积分之差的一半，是弹簧的自由能减去晶体的自由能。两个积分之和的一半，是途中损失的热量，切换得足够慢时，它就很小。把往返两条曲线画在一起比较：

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

![往返切换时，弹簧的能量与晶体的能量之差](images/switching.png)

*40 K 时，弹簧的能量减去氩晶体的能量，随 λ 的变化，包括从晶体到弹簧和返回两段。切换得足够慢，原子跟得上，所以两条曲线重合。*

## Switch { #switch }

`Switch(target, *, start=0.0, stop=1.0, name=None)` 通过 `controls` 传给 `run` 或 `iterate`。

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `target` | `Calculator` 或 `None` | | 另一种相互作用，例如 `Springs` 或 `UhlenbeckFord`；`None` 表示没有相互作用，即理想气体 |
| `start` | float64 | 0.0 | 模拟开始时的 λ，从 0 到 1 |
| `stop` | float64 | 1.0 | 模拟结束时的 λ，从 0 到 1 |
| `name` | str | `None` | 设了名称时，`thermo` 记录 `<name>_lambda` 和 `<name>_difference` |

- **λ 怎样变化。** 模拟完成的比例为 $t$ 时，λ 等于 `start` + (`stop` − `start`) $s(t)$，其中 $s(t) = t^5 (70 t^4 - 315 t^3 + 540 t^2 - 420 t + 126)$。这是 LAMMPS 的 `fix ti/spring` 在 `function 2` 时的切换函数，两端的斜率都是零。如果 `start` 和 `stop` 相等，λ 就保持不变。λ 在每一步开始时设定。
- **能量、力和维里。** 它们等于原势函数的值乘以 $(1-\lambda)$，加上目标的值乘以 λ。`thermo` 的 `potential_energy` 是混合后的能量。像 `Springs` 这样不计算维里的目标，对维里没有贡献，这一点与 `fix ti/spring` 相同。
- **记录的列。** `<name>_lambda` 是 λ。`<name>_difference` 是目标的能量减去原势函数的能量，单位 eV，两者都没有乘 λ。在一段慢速模拟中，λ 从 0 变到 1 时，这个差值对 λ 的积分就是目标的自由能减去原势函数的自由能；从 1 变到 0 时，积分的符号相反。
- **在 [GPU](gpu.md) 上。** 目标也必须在 GPU 上计算，所以只能是设了 `device="cuda"` 的计算器、`Springs` 或 `None`。两者共用一个近邻列表，截断半径取较长的那个。
- **与 LAMMPS 比较。** 得到的模拟与 LAMMPS 逐步一致：目标是 Uhlenbeck–Ford 模型时，与 `pair_style hybrid/scaled` 比较，λ 是随步数变化的变量；目标是 `Springs` 时，与 `fix ti/spring` 加 `function 2` 比较。

## Springs { #springs }

`mdapy.calculators.Springs(sites, constants)` 用简谐弹簧把每个原子系在它自己的格点上，能量是 $E = k |\mathbf{x} - \mathbf{x}_0|^2 / 2$。在周期方向上，位移按格点最近的镜像计算。这就是 Einstein 晶体，它的自由能是已知的。

| 参数 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `sites` | (N, 3) float64 | Å | 每个原子的格点，按原子的顺序排列 |
| `constants` | float64 或 (N,) float64 | eV/Å² | 所有原子共用的弹簧常数，或者每个原子各自的弹簧常数，必须是正数 |

它计算 `energy`、`atomic_energies` 和 `forces`，不计算维里。

## 错误 { #errors }

如果目标既不是计算器也不是 `None`，或者 `start` 或 `stop` 不在 0 到 1 之间，`Switch` 会抛出 `InvalidParameter`。

`run` 和 `iterate` 在下面几种情况会抛出该异常：

- 一段模拟用了两个 `Switch`，或者有两个控制项同名；
- 使用恒压器，而目标不计算维里；
- 模拟在 LAMMPS 中运行，设了 `beads`，或者用了 `"msst"`；
- 势函数在 GPU 上，而目标不在 GPU 上计算；
- 同时用了 [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics)、[`Deposit`](deposition.md) 或热场，或者有参与运动的[磁矩](spin-lattice.md)。

如果格点不是由有限的数组成的 (N, 3) 数组，弹簧常数不是正数，或者体系的原子数不符，`Springs` 会抛出该异常。

!!! quote "请引用"
    切换到弹簧时，引用 [Frenkel and Ladd (1984)](../reference/references.md#frenkel1984) 和 [Freitas et al. (2016)](../reference/references.md#freitas2016)。

<!-- translated from 4aac082e1c4d -->
