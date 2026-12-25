# 约束磁矩

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

设置 `constrain_moments` 后，每个原子的磁矩固定为它在 `magmoms` 中的值。能量、力和维里是晶胞在这些磁矩下的值，若不加固定，自洽场就会离开这一状态。由此可以得到磁矩大于或小于基态磁矩时的能量（如被加热到接近居里点的磁体中的纵向涨落），也可以为同时描述原子和磁矩的模型生成磁矩、能量和力的标签：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: bcc 铁的 System，沿 a、b、c 周期
for m in (1.6, 2.0, 2.4, 2.8):
    dft = DFT(600.0, magmoms={"Fe": m}, constrain_moments=True, moment_radius=1.2)
    energy = dft.compute(cell).energy
    print(m, energy, dft.last["magnetic_moments"], dft.last["constraint_fields"])
```

原子 I 的磁矩为网格上的 M<sub>I</sub> = Σ w(|r − τ<sub>I</sub>|) m(r) dV，m 是磁化密度，w 在其球的内半径以内为 1、在外半径以外为 0，外半径为内半径的 1.2 倍，两者之间是两端斜率为零的三次函数。默认外半径按原子种类确定：该种类原子到最近原子（含周期镜像）距离一半的 0.99 倍，与 Quantum ESPRESSO 的取法相同，使任意两个球不相交；`moment_radius` 为所有原子给定同一个半径。这些值是这些球的磁矩，取决于球的半径。约束能 Σ μ0<sub>I</sub> (M<sub>I</sub> − m<sub>I</sub>) + λ (M<sub>I</sub> − m<sub>I</sub>)²（λ 是 `constraint_strength`）在每个球的势中加入场 μ<sub>I</sub> = μ0<sub>I</sub> + 2λ (M<sub>I</sub> − m<sub>I</sub>)：w μ<sub>I</sub> 加到自旋向上的势上，从自旋向下的势中减去。

- `True` 或 `"exact"`：自洽场从其上一次密度重新运行，每个 μ0<sub>I</sub> 增加 2λ (M<sub>I</sub> − m<sub>I</sub>)，直到每个磁矩与其给定值相差在 1e-4 Bohr 磁子以内；`last["constraint_steps"]` 记录运行次数。此时约束能低于 1e-5 eV，能量就是固定态的能量。λ 越大，达到给定值所需的次数越少；超过 50 次后计算抛出 `CalculationFailed`。
- `"penalty"`：只用 λ (M<sub>I</sub> − m<sub>I</sub>)² 做一次自洽场，即 Quantum ESPRESSO 的 `constrained_magnetization = "atomic"` 配合其 `lambda`。磁矩达不到给定值（λ 越大越接近），能量包含约束能。

两种方式中，`last["constraint_fields"]` 给出 μ<sub>I</sub>（eV 每 Bohr 磁子），即能量对 m<sub>I</sub> 值的导数的负值：作用在磁矩上的力，就像力作用在原子上一样。力和维里包含各球随原子移动、随晶胞应变的项。在弛豫或分子动力学中应给出 `moment_radius`：默认半径随最短距离变化，而力没有计入它的变化。

对[非共线自旋](noncollinear.md#noncollinear-magnetism)和[自旋轨道耦合](noncollinear.md#spin-orbit-coupling)，磁矩是矢量，各固定为其在 `magmoms` 中的矢量（单个数值沿 z）：**M**<sub>I</sub> 是球内磁化强度 **m** 的积分，场 **μ**<sub>I</sub> 是加到磁势 **B** 上的矢量，`last["magnetic_moments"]` 和 `last["constraint_fields"]` 为 (N, 3)。固定大小和方向的磁矩给出倾斜或偏转态的能量，带自旋轨道耦合时则给出磁矩偏离易轴时的能量：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.properties.phonons import primitive_cell

iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
dft = DFT(800.0, kpoints=(12, 12, 12), spin_orbit=True, pseudopotentials="pd-fr",
          magmoms={"Fe": (2.2, 0.0, 0.0)}, constrain_moments=True)  # fmt: skip
dft.compute(iron)  # 磁矩固定沿 x
```

## 磁矩标签 { #labels-of-the-moments }

`attach` 把磁矩作为列 `magmoms` 写入体系，把每个磁矩所受的力 −∂E/∂**m** 作为 `mforces`，[扩展 XYZ](../reference/formats/extxyz.md) 文件会保留它们：共线自旋时是数值，非共线时是矢量。这样的一批构型为同时描述原子及其磁矩的模型提供标签：

<!-- skip-test -->
```python
from mdapy.io import read, write

dft = DFT(600.0, magmoms={"Fe": 2.0}, constrain_moments=True, moment_radius=1.2)
frame = dft.compute(cell).attach(cell)
write("labels.xyz", frame)

frame = read("labels.xyz")
frame["magmoms"]  # Bohr 磁子
frame["mforces"]  # eV 每 Bohr 磁子
frame.info["dft"]["constraint_radii"]  # {"Fe": 1.2}，单位 Å
```

- 构型的 `energy` 是固定态的能量，`mforces` 是它对 `magmoms` 导数的负值，`forces` 是在这些磁矩下它对原子位置导数的负值。
- `"penalty"` 也给出这两列，对应其自洽场达到的磁矩，只需一次自洽场。构型的 `energy` 则是结果能量减去 `constraint_energy`。
- [`rescue=True`](scf.md#rescuing-a-field) 在它尝试的所有办法中保持约束。
- 不设 `constrain_moments` 时，带自旋的计算只给出 `magmoms`，即半径为 `moment_radius`、边缘锐利的球内磁矩。

磁矩取决于球的半径，而默认半径取决于各晶胞中的距离：应为一个数据集中的所有标签给出同一个 `moment_radius`。

共线和非共线自旋的标签属于同一数据集：平行的非共线磁矩给出共线能量，对 PBE，当磁矩彼此倾斜时能量从该值平滑地变化，变化量是夹角的二阶小量（[非共线磁性](noncollinear.md#noncollinear-magnetism)）。

## 弛豫磁矩 { #relaxing-the-moments-of-a-field-that-does-not-converge }

在磁矩相互竞争的合金中（如膨胀百分之几的 CrCoNi），某些原子的磁矩转向或缩小时能量几乎不变，自洽场会在这些排布之间游移而不收敛。设置 `relax_moments=True` 后，在 `max_iterations` 内不收敛的共线自旋自洽场不会失败，而是弛豫其磁矩：

1. 由上一次密度得到的每个原子球内磁矩作为它的目标值；
2. 用罚项 λ (M − t)² 把每个磁矩固定在目标附近做自洽场（起始 λ = 1 eV 每 Bohr 磁子²），软的排布被固定住，容易收敛。它使能量加罚项最小：相当于长度 1/(2λ) 的下坡步，步长多长都稳定；它的场 μ<sub>I</sub> = 2λ (M<sub>I</sub> − t<sub>I</sub>) 就是能量对磁矩导数的负值；
3. 它的磁矩成为下一次的目标，固定磁矩的自洽场从其密度再次运行。若某次固定磁矩的自洽场在 `max_iterations` 的一半内收敛，λ 减半，使沿软排布的步长增大；若不收敛，λ 加倍并重新运行，范围在 0.01 到 8 之间；当最大场低于 0.05 eV 每 Bohr 磁子时，固定磁矩的自洽场收敛容差收紧一百倍。如此直到最大场低于 0.002 eV 每 Bohr 磁子（最多 40 次固定磁矩的自洽场），或某次固定磁矩的自洽场在最强固定（8）下仍不收敛为止；
4. 从该密度运行自由自洽场。如果固定磁矩的自洽场已达到 0.002 eV 每 Bohr 磁子而它仍不收敛，就以最后一次固定磁矩的自洽场为结果并给出警告：由于其场趋于零，它是自由方程的一个解，其能量取这次自洽场的能量减去约束能，其磁矩与自由值相差场除以各自的刚度（约 1e-3 Bohr 磁子），能量与自由值相差该值的平方量级。

<!-- skip-test -->
```python
# alloy: 铬、钴、镍的 System，沿 a、b、c 周期
dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6}, preconditioner="ldos",
          relax_moments=True)  # fmt: skip
energy = dft.compute(alloy).energy
# 每次固定磁矩的自洽场的最大场、强度和步数，以及自由自洽场的步数
relaxed = dft.last["moment_relaxation"]
```

能收敛的自洽场原样返回，因此 `relax_moments` 在不需要时没有任何开销，可以在整批晶胞中一直开启。为机器学习势做标签时应使用 [`rescue=True`](scf.md#rescuing-a-field)，它先尝试两种更便宜的补救办法，最后才弛豫磁矩。

### 何时使用 { #when-to-use-it }

- **自洽场不收敛的共线磁性晶胞**：磁矩相互竞争的合金和化合物，例如铬受阻挫的膨胀 CrCoNi。应配合 `preconditioner="ldos"`，它能让更多这类晶胞在第一次自洽场中收敛。
- **要从几个态中找最低者时，用几种初始磁矩。** 这类晶胞有许多相差几 meV/原子的自洽磁矩排布，自洽场最终停在靠近其初始磁矩的那一个：弛豫给出一个结果，但不保证是最低的。应从几种初始磁矩出发（例如给铬的磁矩随机取符号），保留能量最低者：

<!-- skip-test -->
```python
import numpy as np

rng = np.random.default_rng(1)
symbols = alloy["element"].to_list()
lowest = np.inf
for _ in range(8):
    sign = iter(rng.choice([-1.0, 1.0], symbols.count("Cr")))
    first = [{"Co": 2.0, "Ni": 1.0}.get(s) or 2.0 * next(sign) for s in symbols]
    dft = DFT(600.0, magmoms=first, preconditioner="ldos", relax_moments=True)
    lowest = min(lowest, dft.compute(alloy).energy)
```

在膨胀 8 % 和 12 % 的 27 原子 CrCoNi 中，默认设置和 Quantum ESPRESSO 都不收敛，而每个起点都得到了结果；单个随机起点最终平均比找到的最低态高 2.9 和 7.6 meV/原子，取 8 个中最低者则高 0.2 和 1.4：见[验证方法](verification.md#moments-that-compete)。

<!-- translated from 7b6893ed12c8 -->
