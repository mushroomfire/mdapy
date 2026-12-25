# 约束磁矩

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

自洽计算得到的是基态的磁矩。设置 `constrain_moments` 后，每个原子的磁矩固定为 `magmoms` 给定的值，MDAPY 计算晶胞在这些磁矩下的能量、力和维里。它有两种用途：

- 计算磁矩大于或小于基态值时的能量，例如磁性材料在居里温度附近的纵向涨落；
- 为根据给定磁矩预测能量和力的模型制作标签。

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: bcc 铁的 System，沿 a、b、c 都是周期性的
for m in (1.6, 2.0, 2.4, 2.8):
    dft = DFT(600.0, magmoms={"Fe": m}, constrain_moments=True, moment_radius=1.2)
    energy = dft.compute(cell).energy
    print(m, energy, dft.last["magnetic_moments"], dft.last["constraint_fields"])
```

## 固定的是什么 { #what-is-held }

**原子的磁矩**是磁化密度 m(r) 在原子周围一个球内的积分，在网格上为 M<sub>I</sub> = Σ w(|r − τ<sub>I</sub>|) m(r) dV。权重 w 在内半径以内为 1，在外半径以外为 0，外半径是内半径的 1.2 倍。两者之间，w 是三次多项式，两端的斜率都为零。因此，磁矩的数值与半径有关。

默认的外半径是该元素的任一原子到最近原子距离（计入周期镜像）的一半再乘以 0.99。这样任何两个球都不重叠，Quantum ESPRESSO 也使用同样的半径。`moment_radius` 为所有原子设置同一个外半径。

**约束**在能量中加入 Σ μ0<sub>I</sub> (M<sub>I</sub> − m<sub>I</sub>) + λ (M<sub>I</sub> − m<sub>I</sub>)²，其中 m<sub>I</sub> 是 `magmoms` 中的值，λ 是 `constraint_strength`。它通过场 μ<sub>I</sub> = μ0<sub>I</sub> + 2λ (M<sub>I</sub> − m<sub>I</sub>) 作用于每个球内的电子：自旋向上的势加上 w μ<sub>I</sub>，自旋向下的势减去 w μ<sub>I</sub>。

约束有两种方式：

- `True` 或 `"exact"` 使磁矩达到给定值。自洽计算从上一次的密度反复进行，每次把 μ0<sub>I</sub> 增加 2λ (M<sub>I</sub> − m<sub>I</sub>)，直到每个磁矩与给定值相差不超过 1e-4 Bohr 磁子。这时约束的能量低于 1e-5 eV，所以得到的就是固定磁矩的态的能量。`last["constraint_steps"]` 记录做了几次。λ 越大，需要的次数越少。如果 50 次还不够，计算器会抛出 `CalculationFailed`。
- `"penalty"` 只做一次自洽计算，约束只有 λ (M<sub>I</sub> − m<sub>I</sub>)²，与 Quantum ESPRESSO 的 `constrained_magnetization = "atomic"` 及 `lambda` 相同。磁矩不会完全达到给定值，λ 越大越接近。能量中包含约束的能量。

两种方式下，`last["constraint_fields"]` 都是 μ<sub>I</sub>，单位 eV/Bohr 磁子。它等于能量对给定值 m<sub>I</sub> 的导数取负号，也就是作用在磁矩上的力，与原子受力的定义方式相同。

球随原子移动，也随晶胞应变，力和维里都计入了由此产生的项。做弛豫或分子动力学时要设置 `moment_radius`，因为默认半径随最短原子间距变化，而力没有计入这种变化。

## 非共线磁矩 { #noncollinear-moments }

使用[非共线自旋](noncollinear.md#noncollinear-magnetism)和[自旋轨道耦合](noncollinear.md#spin-orbit-coupling)时，磁矩是矢量，每个磁矩固定为 `magmoms` 中的矢量；如果给的是数值，就表示沿 z 的磁矩。这时 **M**<sub>I</sub> 是磁化强度 **m** 在球内的积分，场 **μ**<sub>I</sub> 是加到磁势 **B** 上的矢量。`last["magnetic_moments"]` 和 `last["constraint_fields"]` 的形状为 (N, 3)。

磁矩的大小和方向都固定，就可以计算倾斜磁态的能量。考虑自旋轨道耦合时，可以计算磁矩偏离易轴时的能量：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.properties.phonons import primitive_cell

iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
dft = DFT(800.0, kpoints=(12, 12, 12), spin_orbit=True, pseudopotentials="pd-fr",
          magmoms={"Fe": (2.2, 0.0, 0.0)}, constrain_moments=True)  # fmt: skip
dft.compute(iron)  # 磁矩固定沿 x
```

## 磁矩的标签 { #labels-of-the-moments }

`attach` 在体系中写入两列：`magmoms` 是磁矩，`mforces` 是作用在每个磁矩上的力 −∂E/∂**m**。共线自旋时是数值，非共线自旋时是矢量，[扩展 XYZ](../reference/formats/extxyz.md) 文件会保存这两列。这样的一组构型就包含了训练原子和磁矩联合模型所需的标签：

<!-- skip-test -->
```python
from mdapy.io import read, write

dft = DFT(600.0, magmoms={"Fe": 2.0}, constrain_moments=True, moment_radius=1.2)
frame = dft.compute(cell).attach(cell)
write("labels.xyz", frame)

frame = read("labels.xyz")
frame["magmoms"]  # Bohr 磁子
frame["mforces"]  # eV/Bohr 磁子
frame.info["dft"]["constraint_radii"]  # {"Fe": 1.2}，单位 Å
```

- 使用 `True` 或 `"exact"` 时，构型的 `energy` 是固定磁矩的态的能量。`mforces` 是它对 `magmoms` 的导数取负号，`forces` 是磁矩不变时它对原子坐标的导数取负号。
- 使用 `"penalty"` 时，一次自洽计算就得到这两列，对应实际达到的磁矩。这时构型的 `energy` 等于计算结果的能量减去 `constraint_energy`。
- [`rescue=True`](scf.md#rescuing-a-field) 的每次尝试都保持约束。
- 没有设置 `constrain_moments` 时，考虑自旋的计算会写入 `magmoms` 列，但没有 `mforces`（设置 `hessian=True` 时写为零）。这时磁矩在半径为 `moment_radius` 的球内积分，球的边缘不做平滑。

**一个训练集的所有标签都要使用同一个 `moment_radius`。** 磁矩的数值与球的半径有关，而默认半径取决于每个晶胞中的原子间距。

共线和非共线自旋的标签可以放在同一个训练集中。相互平行的非共线磁矩得到的能量与共线计算相同。使用 PBE 时，磁矩倾斜后，能量平滑地偏离共线的值，偏离量是角度的二阶小量（[非共线磁性](noncollinear.md#noncollinear-magnetism)）。

## 计算不收敛时弛豫磁矩 { #relaxing-the-moments-of-a-field-that-does-not-converge }

有些合金的磁矩相互竞争，例如晶格膨胀百分之几的 CrCoNi。某些原子的磁矩翻转或缩小时，能量几乎不变，自洽计算就可能在这些排列之间来回变化，始终不收敛。设置 `relax_moments=True` 后，如果共线自旋的计算在 `max_iterations` 步内不收敛，MDAPY 不会直接报错，而是弛豫磁矩：

1. 由最后的密度得到每个原子在球内的磁矩，作为目标值 t。
2. 用惩罚项 λ (M − t)² 把每个磁矩约束在目标值附近，做一次计算，开始时 λ = 1 eV/Bohr 磁子²。惩罚项限制了那些能量几乎不变的变化，所以这次计算很容易收敛。计算使能量与惩罚项之和最小，相当于沿能量下降方向走一步，步长为 1/(2λ)，不论步长多大都是稳定的。场 μ<sub>I</sub> = 2λ (M<sub>I</sub> − t<sub>I</sub>) 等于能量对磁矩的导数取负号。
3. 把得到的磁矩作为下一次的目标值，从上一次的密度再做一次带约束的计算。如此反复，直到最大的场低于 0.002 eV/Bohr 磁子。如果已经做了 40 次带约束的计算，或者用最大的 λ 仍有一次不收敛，就提前停止。
4. 去掉惩罚项，从最后的密度做一次不加约束的计算，得到最终结果。

强度 λ 在 0.01 到 8 之间自动调整。如果一次带约束的计算在 `max_iterations` 的一半步数以内收敛，λ 就减半，使磁矩每次能走得更远。如果不收敛，λ 就加倍，再做一次。最大的场降到 0.05 eV/Bohr 磁子以下后，带约束计算的收敛标准严格一百倍。

有时场已经降到 0.002 eV/Bohr 磁子，不加约束的计算却仍不收敛。这时计算器返回最后一次带约束的计算，并发出警告。这样做是合理的，因为场几乎为零，得到的解已经满足没有惩罚项的方程。返回的能量不含约束的能量。得到的磁矩与不加约束的磁矩相差场除以磁矩的刚度，约 1e-3 Bohr 磁子，能量的差别则是它的平方量级。

<!-- skip-test -->
```python
# alloy: 铬、钴、镍的 System，沿 a、b、c 都是周期性的
dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6}, preconditioner="ldos",
          relax_moments=True)  # fmt: skip
energy = dft.compute(alloy).energy
# 每次固定磁矩的计算的最大场、强度和步数，以及不加约束的计算的步数
relaxed = dft.last["moment_relaxation"]
```

计算收敛时，`relax_moments` 不改变任何结果，所以可以对整批晶胞都开启。为机器学习势计算标签时，改用 [`rescue=True`](scf.md#rescuing-a-field)。它先尝试两种更便宜的补救办法，最后才弛豫磁矩。

### 什么时候使用 { #when-to-use-it }

- **共线磁性晶胞不收敛时。** 这类晶胞是磁矩相互竞争的合金和化合物，例如膨胀的 CrCoNi，其中铬的磁矩受到阻挫。最好同时设置 `preconditioner="ldos"`，这样更多晶胞在第一次尝试时就能收敛。
- **在几个态中寻找能量最低的态时。** 这类晶胞的磁矩有许多自洽的排列，能量相差几 meV/原子，计算会落到初始磁矩附近的一个。所以弛豫得到的是一个解，但不一定是能量最低的。应从几组初始磁矩开始，例如给铬的磁矩随机设定正负号，保留能量最低的结果：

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

我们用晶格膨胀 8% 和 12% 的 27 个原子的 CrCoNi 做了测试，用默认设置和用 Quantum ESPRESSO 都不收敛，而每一组初始磁矩都得到了结果。晶格膨胀 8% 和 12% 时，单独一组随机的初始磁矩得到的能量，平均比找到的最低态分别高 2.9 和 7.6 meV/原子；八组中最低的能量，则分别高 0.2 和 1.4 meV/原子。见[验证方法](verification.md#moments-that-compete)。

<!-- translated from ae67268aec64 -->
