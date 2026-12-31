# 由 TDDFT 计算激光脉冲 { #laser-pulses-from-tddft }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#laser-pulses)</p>

!!! warning "实验性功能"
    这是新功能，已用硅和铝检验过。接口仍可能改变。

飞秒激光脉冲在原子来得及移动之前就激发了晶体中的电子。电子吸收多少能量，取决于光子能量和电场强度；电场很强时，还取决于同时吸收几个光子的过程。`laser_excitation` 从第一性原理计算这个能量。电子按含时密度泛函理论（TDDFT）在脉冲的电场中实时演化，因此弱场和强场用同一种方法处理。

下面的例子让一个 3.1 eV（400 nm）的蓝光脉冲作用于硅：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import LaserPulse, laser_excitation
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.43, elements="Si"))
dft = DFT(400.0, kpoints=(8, 8, 8), smearing="fixed")
pulse = LaserPulse(3.1, field=0.3, duration=0.01, polarization=(0, 0, 1))
run = laser_excitation(silicon, dft, pulse, restart="laser", log="laser.log")
run.absorbed_energy  # eV/原子
run.absorbed_density  # J/m³
run.excited_electrons[-1]  # 每个晶胞

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    left.plot(run.times * 1e3, run.field[:, 2])
    left.set(xlabel="time (fs)", ylabel="field (V/Å)")
    right.plot(run.times * 1e3, run.energies / len(silicon))
    right.set(xlabel="time (fs)", ylabel="energy gained (eV/atom)")
    plot.save(fig, "images/laser-silicon", formats=("png",))
```

![硅中激光脉冲的电场，以及电子获得的能量](images/laser-silicon.png)

*左：脉冲的电场。右：电子获得的能量。它随电场起伏，10 fs 之后剩下的就是被吸收的能量：每个原子 0.53 eV。使用 PBE，在一块 V100 上需要 2 分钟。*

## 脉冲 { #the-pulse }

```text
LaserPulse(photon_energy=None, *, wavelength=None, field=None, intensity=None, duration,
           polarization, envelope="cos4", phase=0.0)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `photon_energy` | float64 | | eV | 光子能量；也可以改用 `wavelength` |
| `wavelength` | float64 | | nm | 真空中的波长 |
| `field` | float64 | | V/Å | 电场的峰值；也可以改用 `intensity` |
| `intensity` | float64 | | W/cm² | 这个电场对应的峰值强度 cε<sub>0</sub>E²/2 |
| `duration` | float64 | | ps | 脉冲的总长度，此后电场为零 |
| `polarization` | (3,) float64 或 complex128 | | | 电场的方向，矢量长度任意。复矢量表示圆偏振光或椭圆偏振光，例如 `(1, 1j, 0)` |
| `envelope` | str | `"cos4"` | | 矢势的包络：`"cos4"` 或 `"cos2"` |
| `phase` | float64 | 0.0 | rad | 脉冲中点处电场的相位。取 0 时，电场在中点达到峰值 |

属性 `fwhm` 是强度的半高全宽（ps）：`"cos4"` 时为 `duration` 的 0.26，`"cos2"` 时为 0.36。`vector_potential(times)` 和 `electric_field(times)` 给出脉冲在任意时刻的值，`spectrum(energies)` 给出脉冲在各光子能量处的能量。`LaserPulse.from_vector_potential(times, values)` 可以构造任何其他形状的脉冲。

**这里的电场是晶体内部的电场。** 它包含了晶体的响应，比入射光的电场弱。光从真空垂直入射时，表面后方的电场为

$$
E = \frac{2}{|1 + n + i\kappa|}\, E_\text{in} ,
$$

其中 n + iκ 是[光学谱](dielectric-function.md)的 `refractive_index`。`intensity` 也由内部电场计算，不含折射率，这是此类计算的惯例。

## 参数 { #parameters }

```text
laser_excitation(system, dft, pulse, *, after=0.002, timestep=1e-5, corrections=0,
                 shift=True, move_atoms=False, restart=None, log=None)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体。必须沿 a、b、c 都是周期性的，并且有 `element` 列 |
| `dft` | `DFT` | | | 计算基态的计算器 |
| `pulse` | `LaserPulse` | | | 脉冲 |
| `after` | float64 | 0.002 | ps | 脉冲结束后继续计算多久。吸收的能量是这段时间内的平均值 |
| `timestep` | float64 | 1e-5 | ps | 最大时间步长，不能超过光周期的十分之一 |
| `corrections` | int32 | 0 | | 用步末得到的势把每一步重算几次 |
| `shift` | bool | `True` | | 把 k 点网格移动半步，见[网格](#the-mesh) |
| `move_atoms` | bool | `False` | | 让原子运动，见[运动的原子](#atoms-that-move) |
| `restart` | str 或 os.PathLike | `None` | | 文件夹，保存基态，并每五分钟保存一次运行状态。再次执行同样的调用就能续算 |
| `log` | str、os.PathLike 或流 | `None` | | 日志写到哪里，每一步写一行 |

## 结果 { #results }

`laser_excitation` 返回 `LaserExcitation`，其中的能量都从计算开始时算起。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `pulse` | `LaserPulse` | | 与输入相同 |
| `times` | (T,) float64 | ps | 各步的时间 |
| `field` | (T, 3) float64 | V/Å | 电场 |
| `current` | (T, 3) float64 | A/m² | 电流密度 |
| `energies` | (T,) float64 | eV/晶胞 | 获得的能量 |
| `work` | (T,) float64 | eV/晶胞 | 电场对电流所做的功 |
| `excited_electrons` | (T,) float64 | 每个晶胞 | 离开初始能带的电子数。脉冲期间以及原子运动时为 NaN |
| `absorbed_energy` | float64 | eV/原子 | 获得的能量在脉冲结束后的平均值 |
| `absorbed_density` | float64 | J/m³ | 同一个量，按体积计 |
| `positions` | (T, N, 3) float64 | Å | 运动原子的位置，不折回晶胞。原子静止时为 `None` |
| `velocities` | (T, N, 3) float64 | Å/ps | 它们的速度，或 `None` |

`work` 和 `energies` 是对同一个能量的两种独立计算。两者之差反映时间步长的误差，并与步长的平方成正比。如果差值超过最大能量增量的 1 %，`laser_excitation` 会发出警告。

## 弱场与强场 { #weak-and-strong-fields }

在弱场中，每个电子吸收一个光子，吸收的能量与电场的平方成正比。1.55 eV（800 nm）的光子小于硅的直接带隙（PBE 为 2.5 eV），因此要同时吸收两个光子，能量随电场的四次方增长：

| 电场 (V/Å) | 强度 (W/cm²) | 3.1 eV：吸收 (eV/原子) | 1.55 eV：吸收 (eV/原子) |
|---:|---:|---:|---:|
| 0.05 | 3.3 × 10<sup>10</sup> | 0.0418 | 0.00023 |
| 0.1 | 1.3 × 10<sup>11</sup> | 0.152 | 0.0036 |
| 0.2 | 5.3 × 10<sup>11</sup> | 0.417 | 0.046 |
| 0.4 | 2.1 × 10<sup>12</sup> | 0.573 | 0.437 |
| 0.8 | 8.5 × 10<sup>12</sup> | 3.34 | 3.60 |

*硅，计算器与第一个例子相同，脉冲长 10 fs。* 电场从 0.05 增大到 0.1 V/Å 时，吸收的能量在 3.1 eV 处变为 3.6 倍，在 1.55 eV 处变为 15 倍。从 0.2 到 0.4 V/Å，蓝光几乎不再增加能量：3.1 eV 所连接的状态已经被排空和填满，电场又把电子驱回低能级。

## 金属与双温模型 { #metals-and-the-two-temperature-model }

计算金属时要给出 `electron_temperature`。吸收的能量说明电子经过碰撞重新达到平衡后有多热，[双温模型](../simulation/two-temperature.md)的模拟就从这个状态开始：

<!-- skip-test -->
```python
import numpy as np

from mdapy.properties.electronic import hot_electrons

aluminum = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
warm = DFT(400.0, kpoints=(24, 24, 24), electron_temperature=6000.0)
red = LaserPulse(1.55, field=0.5, duration=0.01, polarization=(0, 0, 1))
absorbed = laser_excitation(aluminum, warm, red, shift=False).absorbed_energy

temperatures = np.arange(1000.0, 40001.0, 1000.0)
cold = DFT(400.0, kpoints=(12, 12, 12))
hot = hot_electrons(aluminum, cold, temperatures, method="fixed-dos", mesh=16)
start = np.interp(6000.0, hot.temperatures, hot.energy)
np.interp(start + absorbed, hot.energy, hot.temperatures)  # K
```

每个原子吸收 1.14 eV，电子最终达到 16 400 K。在一块 V100 上，脉冲的计算需要 4 分钟，能量表需要 2 分钟。

**金属的网格**需要格外注意，因为参与激发的状态很少。下表是吸收的能量（eV/原子），每一行并列给出耗时相近的过 Γ 的网格和移动后的网格：

| k 点：过 Γ / 移动后 | 实际计算的点数 | 6000 K，0.2 V/Å | 6000 K，0.5 V/Å | 12 000 K，0.5 V/Å |
|---|---|---:|---:|---:|
| 12 × 12 × 12 / 8 × 8 × 8 | 294 / 288 | 0.192 / 0.235 | 1.16 / 1.07 | 1.12 / 1.03 |
| 18 × 18 × 18 / 12 × 12 × 12 | 900 / 936 | 0.134 / 0.129 | 1.08 / 1.14 | 1.04 / 1.09 |
| 24 × 24 × 24 / 16 × 16 × 16 | 2028 / 2176 | 0.157 / 0.127 | 1.14 / 0.93 | 1.09 / 0.91 |
| 32 × 32 × 32 / 20 × 20 × 20 | 4624 / 4200 | 0.147 / 0.174 | 1.02 / 1.16 | 0.98 / 1.10 |

*铝，1.55 eV，10 fs，`timestep=2e-5`。*

结果随网格起伏，两种网格没有优劣之分。提高电子温度几乎不能减小这种起伏。建议从 6000 K 开始，计算两三个较密的网格，把它们之间的差别作为误差。耗时相同时，`shift=False` 的网格在每个方向上的点数是移动后网格的 1.5 倍。

## 由一次瞬时脉冲得到光谱 { #a-spectrum-from-one-kick }

`kick_spectrum` 用实时演化计算介电函数。一个微弱的瞬时电场脉冲（kick）同时激发所有跃迁，随后的电流就包含了整个光谱。势随密度变化，因此结果包含电子之间的相互响应，即局域场效应。[`dielectric_function`](dielectric-function.md) 不包含这一效应：

<!-- skip-test -->
```python
import numpy as np

from mdapy.properties.electronic import kick_spectrum

w = np.arange(1.0, 8.0, 0.02)
kick = kick_spectrum(silicon, dft, w, direction=(0, 0, 1), sigma=0.15)
alone = kick_spectrum(
    silicon, dft, w, direction=(0, 0, 1), sigma=0.15, interacting=False
)

with plot.style():
    fig, ax = plot.figure("single", 60)
    ax.plot(w, kick.epsilon.imag, label="TDDFT")
    ax.plot(w, alone.epsilon.imag, "--", label="independent electrons")
    ax.set(xlabel="photon energy (eV)", ylabel="Im ε")
    ax.legend()
    plot.save(fig, "images/laser-kick", formats=("png",))
```

![由瞬时脉冲后的电流得到的硅的吸收，考虑与不考虑电子之间的相互响应](images/laser-kick.png)

*硅的介电函数的虚部。电子之间的相互响应使低能处的介电函数从 13.5 降到 12.9。使用 PBE，在一块 V100 上每条曲线需要 3 分钟。*

```text
kick_spectrum(system, dft, energies, direction, *, sigma=0.1, damping=None,
              interacting=True, timestep=1e-5, corrections=0, shift=True, restart=None,
              log=None)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `energies` | (W,) float64 | | eV | 光子能量，必须为正 |
| `direction` | (3,) float64 | | | 瞬时脉冲的方向，矢量长度任意 |
| `sigma` | float64 | 0.1 | eV | 展宽每个跃迁的高斯函数的宽度。计算持续 4.5 ħ/`sigma`，默认为 0.03 ps |
| `damping` | float64 | `None` | eV | 自由载流子的阻尼 ħ/τ。金属必须给出 |
| `interacting` | bool | `True` | | 取 `False` 时保持基态的势不变，即独立电子 |

其他参数与 `laser_excitation` 相同。结果是 `KickSpectrum`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `direction` | (3,) float64 | | 瞬时脉冲方向的单位矢量 |
| `energies` | (W,) float64 | eV | 与输入相同 |
| `epsilon` | (W,) complex128 | | 沿该方向的介电函数。虚部为正表示吸收 |
| `plasma_frequency` | float64 | eV² | 自由载流子的 ħ²ω<sub>p</sub>² |
| `energy_loss` | (W,) float64 | | 沿该方向小动量的 −Im 1/ε |
| `times`、`current` | (T,) float64 | ps、A/m² | 瞬时脉冲后的电流 |

在绝缘体中，`plasma_frequency` 应当为零。剩余的值说明网格太稀，`epsilon` 不包含这一部分。

## 运动的原子 { #atoms-that-move }

设置 `move_atoms=True` 后，原子在激发的电子、其他原子和电场的作用力下运动。体系有 `velocities` 时以它为初速度，没有时从静止开始。这时获得的能量包含原子的动能，功也包含电场对离子所做的功。运动的原子破坏晶体的对称性，所以要计算整个网格。

一次计算只给出从一个起点出发的运动，而且晶胞是周期性重复的：一个原子的所有镜像运动相同。要得到某个温度下的结果，应在更大的晶胞中对几个起点取平均。

## 网格 { #the-mesh }

**首先要收敛网格。** 它比时间步长和截断能更重要。电场使电子在布里渊区中移动，网格太稀会产生虚假的电流。对第一个例子中的硅，吸收的能量（eV/原子）为：

| k 点 | 4 × 4 × 4 | 6 × 6 × 6 | 8 × 8 × 8 | 10 × 10 × 10 | 12 × 12 × 12 |
|---|---:|---:|---:|---:|---:|
| 实际计算的点数 | 40 | 126 | 288 | 550 | 936 |
| 吸收 | 0.545 | 0.528 | 0.531 | 0.536 | 0.532 |

**移动网格。** 默认情况下，在晶体保持对称性的方向上，网格从 Γ 移开半步。对有带隙的晶体，移动后的网格大约相当于每个方向点数加倍的网格。计算器本身不变：`compute` 仍使用过 Γ 的网格。

**对称性。** 只有不改变电场的操作才能减少 k 点数：立方晶体中，电场沿 [001] 时有八个，圆偏振光在这个平面内时有两个。在电场中，**k** 与 −**k** 处的状态不同。在面心立方原胞中，移动后的网格要用它在这些操作下的像补全，因此最多包含 4 N³ 个点，经对称性约化后剩下的点数与只用 N³ 个点时差不多。如果在 `DFT` 中设置 `symmetry=False`，或者使用 `move_atoms=True`，则可能要计算全部这些点。

## 计算方法 { #how-it-is-computed }

**电场。** 电场以均匀矢势 **A**(t) 的形式进入方程，**E** = −d**A**/dt（[Bertsch 等 2000](../reference/references.md#bertsch2000)、[Yabana 等 2012](../reference/references.md#yabana2012)）。能带按下式演化，

$$
i \frac{\partial \psi}{\partial t} = \left[ \tfrac{1}{2} (\mathbf{p} + \mathbf{A})^2
+ V_\text{loc} + V_\text{Hxc}[n(t)] + e^{-i\mathbf{A}\cdot\mathbf{r}} V_\text{NL}
e^{i\mathbf{A}\cdot\mathbf{r}} \right] \psi
$$

这里使用原子单位，赝势的投影子也受到电场的作用。电流是能量对 **A** 的导数，包含投影子的贡献。

**时间步**与[电子阻止](electronic-stopping.md#how-it-is-computed)相同：取该步中点处哈密顿量的指数函数，用 Chebyshev 多项式求和。小晶胞的各个 k 点一起计算。

**没有包括的效应。** 泛函只依赖同一时刻的密度（绝热近似）。电子之间不碰撞，也不与原子的振动碰撞。因此，脉冲之后的电子分布不是热分布，金属的自由载流子会把从电场借来的能量还回去，间接带隙的材料只在直接跃迁的能量处吸收。LDA 和 PBE 的带隙偏小，与实验比较时，应按带隙的误差修正光子能量。

## 适用范围 { #limits }

两个函数都支持模守恒赝势和 LDA、PBE 或 PBEsol，可以不考虑自旋，也可以使用共线磁矩，温度为 0 K 或由 `electron_temperature` 给出。以下情况抛出 `InvalidParameter`：

- 超软赝势和 PAW 赝势、r2SCAN、HSE06、DFT+U 以及热电子的泛函；
- 自旋轨道耦合、非共线磁矩、自旋螺旋、`total_magnetization`、`constrain_moments` 和 `relax_moments`；
- `charge`、`dipole_correction`、`excitation` 和 `rescue`；
- 电子温度达到或超过 34 800 K，或 `ecutrho` 大于 `encut` 的四倍；
- 进程数（`comm`）多于自旋与 k 点的组合数。

设置 `comm` 后，多块 GPU 分担 k 点和自旋。对 12 × 12 × 12 个 k 点的硅，两块 GPU 用时为一块的 0.50，四块为 0.25。

## 错误 { #errors }

| 错误 | 何时出现 |
|---|---|
| `InvalidParameter` | `dft` 不是 `DFT`，或使用了[上面列出](#limits)的功能；`photon_energy` 与 `wavelength`，或 `field` 与 `intensity`，两个都给出或都没有给出；参数超出范围；`timestep` 超过光周期的十分之一；对金属施加瞬时脉冲时没有给出 `damping`；`restart` 文件夹属于另一次计算 |
| `MissingProperty` | 体系没有 `element` 列 |
| `CalculationFailed` | 自洽计算不收敛，或能带失去归一化 |
| `MemoryError` | GPU 内存不足 |

## 另见 { #see-also }

- [光学谱](dielectric-function.md)给出折射率和光的反射部分。
- [双温模型](../simulation/two-temperature.md)描述热量从电子传到原子的过程，[热电子](hot-electrons.md)计算它需要的表。

如果使用这些函数，请引用 [Yabana 等 (2012)](../reference/references.md#yabana2012)；使用 `kick_spectrum` 时，还请引用 [Bertsch 等 (2000)](../reference/references.md#bertsch2000)。

<!-- translated from c51d4cc5c2ca -->
