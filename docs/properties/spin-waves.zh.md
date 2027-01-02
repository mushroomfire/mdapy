# 自旋波

<p class="runs-on" markdown>**运行环境** CPU，使用 [`SpinHamiltonian`](../simulation/spin-lattice.md#parameters)</p>

晶体中某个磁矩稍稍转动时，近邻的磁矩会跟着转，于是有一列波在晶体中传播。它的量子是磁振子（magnon）。`spin_waves` 用线性自旋波理论，由磁矩之间的相互作用算出磁振子的能量。它还计算中子散射能观测到的内容，这样就能拿一组相互作用与实验比较。磁体可以是铁磁体、反铁磁体、亚铁磁体、倾斜结构或螺旋。

如果想看高温下或原子运动时的自旋波，应改为计算一段模拟的[自旋结构因子](../analysis/spin-structure-factor.md)。

下面的例子是 MnF<sub>2</sub>，一种磁矩沿 c 方向的反铁磁体。它的交换相互作用由 [Morano 等 (2025)](../reference/references.md#morano2025) 拟合中子散射得到：

```python
import numpy as np

import mdapy as mp
from mdapy.calculators import SpinHamiltonian
from mdapy.properties.magnetism import spin_waves

a, c, u = 4.874, 3.31, 0.305  # Å，以及氟在晶胞中的位置
places = [[0, 0, 0], [0.5, 0.5, 0.5], [u, u, 0], [-u, -u, 0],
          [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5]]  # fmt: skip
moments = np.zeros((6, 3))
moments[:2, 2] = 5.0, -5.0  # μB，每个锰原子的自旋为 5/2
crystal = mp.System(
    np.array(places) * [a, a, c],
    mp.Box(np.diag([a, a, c])),
    elements=["Mn", "Mn", "F", "F", "F", "F"],
).with_columns(magmoms=moments)

S = 5 / 2
paper = np.array([-67.7e-6, 302.2e-6, -4.4e-6])  # eV，用于 H = Σ J S·S，每对计一次
distances = [c, np.sqrt(a**2 / 2 + c**2 / 4), a]  # Å
easy = 26.7e-6 * S**2  # eV，沿 c 的易轴
model = SpinHamiltonian((distances, -paper * S**2 / 2), 5.0, anisotropy=easy)

waves = spin_waves(crystal, model)
waves.energies([[0, 0, 0], [0.5, 0, 0]])  # meV：Γ 处 1.28，X 处 6.22，各两个
```

!!! warning "多数论文中每对只计一次"
    [`SpinHamiltonian`](../simulation/spin-lattice.md#the-energy) 的 `exchange` 乘的是单位矢量，每对原子计两次，铁磁时为正。多数论文写的是自旋 S，每对只计一次，符号也常常相反。对于每对只计一次的 H = Σ J S·S，传入 −J S²/2，如上例。差一个因子 2，所有能量都会加倍。

接下来画出中子沿一条路径看到的强度，旁边放上态密度。路径从磁 Bragg 点 (1, 0, 0) 出发，那里的自旋波最亮：

```python
from mdapy.visualization import plot

points = {"Γ": (0, 0, 0), "X": (0.5, 0, 0), "M": (0.5, 0.5, 0),
          "Z": (0, 0, 0.5), "R": (0.5, 0, 0.5), "A": (0.5, 0.5, 0.5)}  # fmt: skip
path = [[(name, np.add(points[name], (1, 0, 0))) for name in "ΓXMΓZRAZ"]]
bands = waves.band_structure(path)
lines = waves.scattering(bands, temperature=5, form_factors={"Mn": "Mn2+"})
spectrum = lines.spectrum(np.linspace(0, 8, 321), resolution=0.3)
dos = waves.dos(mesh=24)

with plot.style():
    fig, (left, right) = plot.figure("double", 65, nrows=1, ncols=2, width_ratios=(3, 1))
    plot.magnon_spectrum(spectrum, ax=left, vmax=10)
    left.plot(bands.distances, bands.energies[:, 0], "w:", lw=0.8)
    plot.phonon_dos(dos, ax=right)
    right.set(ylim=(0, 8), ylabel="energy (meV)")
    for ax, label in zip((left, right), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-waves", formats=("png",))
```

![氟化锰的自旋波沿布里渊区路径散射中子的强度，以及态密度](images/spin-waves.png)

*a：5 K 下非极化中子的强度，分辨率为 0.3 meV。点线是磁振子的能量。磁振子在磁 Bragg 点附近最亮，那里 1.3 meV 的能隙来自易轴。b：态密度。*

## 使磁矩转动的磁场 { #a-field-that-turns-the-moments }

这个理论把能量在静止的磁矩附近展开，所以磁结构必须是能量的极小值。磁场使磁矩倾斜时，事先并不知道它们的方向。用 `relax=True`，`spin_waves` 会先把磁矩转到最近的静止结构，结果的 `system` 属性包含找到的磁矩。这里的磁场为 10 T，垂直于易轴：

```python
across = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
in_field = SpinHamiltonian(
    (distances, -paper * S**2 / 2), 5.0, anisotropy=easy, field=10 * across
)
canted = spin_waves(crystal, in_field, relax=True)
canted.system["magmoms"][:2] @ across  # μB，沿磁场方向 0.47
canted.energies([0, 0, 0])  # 1.27 和 1.72 meV，现在是两个能量

near = [[("(0.1, 0, 0)", (0.1, 0, 0)), ("Γ", (0, 0, 0)), ("(0, 0, 0.15)", (0, 0, 0.15))]]
powder = waves.powder(
    np.linspace(0.3, 3.5, 65),  # 1/Å
    np.linspace(0, 8, 161),
    resolution=0.3,
    temperature=5,
    form_factors={"Mn": "Mn2+"},
)
with plot.style():
    fig, (left, right) = plot.figure("double", 65, nrows=1, ncols=2)
    plot.band_structure(canted.band_structure(near), ax=left, color="C0")
    free = waves.band_structure(near)
    left.plot(free.distances, free.energies[:, 0], "k--", lw=0.8)
    left.set_ylim(0, 4)
    plot.magnon_spectrum(powder, ax=right)
    for ax, label in zip((left, right), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-waves-field", formats=("png",))
```

![氟化锰在布里渊区中心附近的磁振子能量，有磁场和无磁场，以及粉末的谱](images/spin-waves-field.png)

*a：Γ 附近的磁振子，没有磁场（虚线），以及 10 T 磁场垂直于易轴（蓝色）。磁场把两个磁振子分开，其中一个的能量几乎与两者原来共有的能量相同。b：没有磁场时粉末在 5 K 下的谱。*

如果磁矩方向读自只保留很少几位数字的文件，`relax=True` 也很有用。它找到最近的极小值，不搜索基态。要找基态，用[蒙特卡洛](../simulation/spin-monte-carlo.md)让磁体降温。

## 螺旋 { #spirals }

对于螺旋，把波矢 **q** 传给 `spiral`。格矢 **R** 处晶胞的磁矩，由 `system` 中的磁矩绕 `axis` 转过 2π **q** · **R** 得到。螺旋不需要与任何超胞匹配。在下面这条链中，第二近邻的作用与第一近邻相反，磁矩因此逐个转动：

```python
J1, J2 = 3e-3, -1.9e-3  # eV
turn = np.arccos(-J1 / (4 * J2)) / (2 * np.pi)  # 相邻晶胞之间转 0.185 圈
chain = mp.System(np.zeros((1, 3)), mp.Box(np.diag([3.0, 20.0, 20.0])), elements=["Mn"])
chain = chain.with_columns(magmoms=np.array([[5.0, 0.0, 0.0]]))
helix = spin_waves(
    chain, SpinHamiltonian(([3.0, 6.0], [J1, J2]), 6.1), spiral=(turn, 0, 0)
)
helix.energies([[0, 0, 0], [turn, 0, 0], [0.5, 0, 0]])  # 在 Γ 和螺旋的 q 处为零
```

`energies`、`band_structure` 和 `dos` 使用随磁矩一起转动的坐标系中的波矢。`scattering` 和 `powder` 使用中子的波矢：中子在 **q** 处，以及向两侧各偏移一个螺旋波矢处，都能看到每个磁振子。

只有当这些转动不改变哈密顿量时，才能这样计算。因此 **D** 矢量、各向异性的轴和磁场都必须沿 `axis`。如果相邻晶胞之间正好转半圈，各向异性的轴也可以垂直于它。其他情况下 `spin_waves` 都会报错。这时用 [`spiral_supercell`](../dft/spin-spirals.md) 做一个超胞，传入时不给 `spiral`。超胞可以带任何一项。

## 来自 DFT 的相互作用 { #interactions-from-dft }

[`exchange`](../dft/exchange.md) 计算晶胞中只有一个磁性原子的铁磁体的交换相互作用。把它的结果传给 `SpinHamiltonian(result, cutoff)`，得到的能量就是 `Exchange.magnons` 的能量，还可以加上各向异性、磁场和 Dzyaloshinskii–Moriya 相互作用。

反铁磁体、亚铁磁体和晶胞中有几个磁性原子的其他磁体，用 [`pair_exchange`](../dft/pair-exchange.md)。它的 `system` 包含磁性原子和它们的磁矩：

<!-- skip-test -->
```python
from mdapy.properties.magnetism import pair_exchange

# antiferromagnet: 磁性晶胞；dft: 给出 magmoms 的 DFT
result = pair_exchange(antiferromagnet, dft, mesh=3)
waves = spin_waves(result.system, SpinHamiltonian(result, 7.0))
```

[`spiralization`](../dft/dmi.md) 返回的是描述缓变磁矩的一个张量，不是每个键的 **D** 矢量。如果把它放到一个近邻壳层上，长波的结果是正确的，短波的结果则取决于所选的壳层：

<!-- skip-test -->
```python
import numpy as np

from mdapy.calculators import SpinHamiltonian

# found: 一个 Spiralization，晶胞中只有一个磁性原子
# result: 它的 Exchange
# bonds: (B, 3) Å，从一个原子到某一壳层所有近邻的矢量
d = -1e-3 * bonds @ np.linalg.inv(bonds.T @ bonds) @ found.tensor.T  # (B, 3) eV
model = SpinHamiltonian(result, 8.0, dmi=(bonds, d))
```

`anisotropy` 的 K 是每个原子在难磁化方向的能量减去易磁化方向的能量，见[磁各向异性](../dft/magnetic-anisotropy.md)。

## 参数 { #parameters }

`spin_waves(system, hamiltonian, *, spiral=None, axis=(0, 0, 1), relax=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | System | | | 磁性晶胞，磁矩在 `magmoms` 列中（μ<sub>B</sub>）。磁矩为零的原子不参与 |
| `hamiltonian` | SpinHamiltonian | | | 磁矩的能量。除 `landau` 外的各项都会用到，因为这里磁矩的大小不变 |
| `spiral` | (3,) float64 | `None` | | 螺旋的波矢，以倒格矢为单位 |
| `axis` | (3,) float64 | `(0, 0, 1)` | | 螺旋的磁矩绕它转动的轴，长度任意 |
| `relax` | bool | `False` | | 先把磁矩转到最近的静止结构 |

## 结果 { #results }

`spin_waves` 返回 `SpinWaves`。波矢以晶胞的倒格矢为单位，能量以 meV 为单位。

| 属性或方法 | 返回 |
|---|---|
| `system`、`spiral`、`axis` | 晶胞和所用的磁矩，以及螺旋 |
| `energies(q)` | (Q, N) float64，升序，晶胞中 N 个磁性原子各有一个 |
| `band_structure(path, *, points=51)` | `MagnonBandStructure`，包含 `q`、`distances`、`energies` 和 `labels`。`path` 与 [`Phonons.band_structure`](phonons.md) 的相同。`"auto"` 只看晶体结构，不看磁矩 |
| `dos(mesh=20, *, energies=None)` | `MagnonDOS`，包含 `energies` 和 `dos`，单位是每个磁性原子每 meV 的态数 |
| `moments(temperatures, mesh=32)` | `MagnonMoments`，见[下文](#the-moment-at-low-temperature) |
| `scattering(q, temperature=0.0, *, form_factors=None)` | `MagnonScattering`：每个磁振子是一条没有宽度的谱线 |
| `powder(lengths, energies, resolution, temperature=0.0, *, form_factors=None, directions=1000)` | `MagnonSpectrum`，对每个以 1/Å 为单位的长度，在 **q** 的各个方向上取平均 |

`scattering` 接受任意布里渊区中的波矢；也接受 `MagnonBandStructure`，这时使用它的路径上的波矢。它返回下列属性：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `energies` | (Q, L) float64 | meV | 中子损失的能量。中子吸收一个磁振子的谱线，能量为负 |
| `tensor` | (Q, L, 3, 3) complex128 | 每个原子 μ<sub>B</sub>² | 磁矩的 x、y、z 分量之间的关联 |
| `intensity` | (Q, L) float64 | 每个原子 μ<sub>B</sub>² | 非极化中子看到的部分 |
| `lengths` | (Q,) float64 | 1/Å | **q** 的长度 |
| `distances`、`labels` | | 1/Å | 路径的距离和标记，或 `None` |

它的 `spectrum(energies, resolution)` 方法把每条谱线画成高斯峰，`resolution` 是半高全宽，单位 meV。它返回 `MagnonSpectrum`，包含 `energies`、单位为 μ<sub>B</sub>²/meV 的 `intensity` (Q, E)、`lengths`、`distances` 和 `labels`。

画图用 `plot.band_structure`、`plot.phonon_dos` 和 `plot.magnon_spectrum`。

**能量为零的磁振子。** 没有各向异性和磁场时，所有磁矩一起转动不需要能量，因此在 Γ 或磁 Bragg 点的波矢处，有一个磁振子的能量为零。它的强度在那里没有极限，所以只有这条谱线的强度是 NaN，`spectrum` 和 `powder` 会略去它。把波矢取在这个点旁边一点即可。算出的能量本身也只是近似为零，偏差约为最高能量的 10⁻⁷。

### 形状因子 { #form-factors }

离子的磁化强度有一定的空间范围，所以它的散射随 **q** 的长度减弱。用 `form_factors` 给出每种磁性元素的离子，例如 `{"Mn": "Mn2+"}`。MDAPY 收录了 3d、4d、4f 和 5f 元素的 95 种离子和中性原子（如 `"Fe"`）。系数来自 [Brown (2006)](../reference/references.md#brown2006)，取自 [periodictable](https://github.com/python-periodictable/periodictable) 包。对于其他离子，例如 Ni3+，传入下式的系数 (A, a, B, b, C, c, D)：

$$
f(s) = A e^{-a s^2} + B e^{-b s^2} + C e^{-c s^2} + D, \qquad s = \frac{q}{4\pi}.
$$

这是自旋的形状因子。轨道磁矩对稀土很重要，这里没有包含。

### 低温下的磁矩 { #the-moment-at-low-temperature }

磁振子使有序磁矩变小，在反铁磁体中 0 K 时也是如此。`moments` 计算剩下的磁矩：

```python
left = waves.moments([0, 10, 20, 30])
left.moments[:, 0]  # μB，第一个原子：4.90、4.89、4.80 和 4.61
left.settled.all()  # True
```

| 属性 | 类型 | 含义 |
|---|---|---|
| `temperatures` | (T,) float64 | K |
| `moments` | (T, N) float64 | 每个原子沿自身方向的平均磁矩，μ<sub>B</sub> |
| `errors` | (T, N) float64 | 改用密度减半的网格计算时磁矩的变化，μ<sub>B</sub> |
| `settled` | (T, N) bool | 网格加密时，磁矩的减小量是否趋于极限 |
| `losses` | (3, T, N) float64 | 用 `mesh` 的四分之一、一半和全部计算的磁矩减小量，μ<sub>B</sub> |
| `mesh` | (3,) int64 | 沿每个倒格矢的波矢个数 |

磁矩减小量随网格变化很慢，所以 `moments` 用三套网格计算，再外推。如果磁矩排成一个平面或一条链，又没有各向异性和磁场，那么在 0 K 以上磁矩减小量会无限增大，不存在长程有序。这时 `settled` 为 `False`，磁矩为 NaN。如果盒子很高、其中只有一层磁矩，传入 `(64, 64, 1)` 这样的网格。网格的每个数必须是 4 的倍数，或者是 1。

## 线性理论忽略了什么 { #what-linear-theory-leaves-out }

- **磁振子之间没有相互作用。** 能量是 0 K 时的能量。真实磁体中，能量随温度升高而降低，谱线变宽。这里温度只改变强度和平均磁矩。不要由 `moments` 读出居里温度或奈尔温度，应该用[蒙特卡洛](../simulation/spin-monte-carlo.md)。
- **没有阻尼。** 谱中谱线的宽度就是你设定的 `resolution`。
- **强度中不包括双磁振子过程**，也不包括有序磁矩的 Bragg 散射。
- g 因子是 2，与[磁矩的动力学](../simulation/spin-lattice.md)相同。不考虑偶极-偶极相互作用。

## 错误 { #errors }

| 抛出 | 情况 |
|---|---|
| `InvalidParameter` | 磁矩不是静止的。错误信息会说明力矩的大小和所在的原子。力矩超过最大场的 10⁻⁶ 就会被拒绝，方向只保留三位小数时就已经超过。这时用 `relax=True` |
| `InvalidParameter` | 某个波矢的波使能量降低。这说明磁结构不是极小值，错误信息会指出 **q**。只有你要求的波矢才会检查，所以要检验一个结构，就计算整条路径或一套网格 |
| `InvalidParameter` | 螺旋的磁矩转动时，交换作用、各向异性或磁场发生改变 |
| `InvalidParameter` | 没有原子带磁矩，没有任何作用施加在磁矩上，计算器不是 `SpinHamiltonian`，某种磁性元素没有形状因子，或者某个参数超出范围 |
| `MissingProperty` | 体系没有 `magmoms` 列；哈密顿量按类型给出，却没有 `type`；或者给出了形状因子，却没有 `element` |
| `CalculationFailed` | `relax` 没能使磁矩静止 |

## 定义 { #definition }

能量是 [`SpinHamiltonian`](../simulation/spin-lattice.md#the-energy) 的能量。在磁结构 **v** 中，磁矩 *i* 受到的场是 $\mathbf h_i = -\partial E / \partial \mathbf e_i$。磁矩以波矢 **k** 作小转动时，能量变化由二阶导数决定：

$$
H_{ij}(\mathbf k) = -2 \sum_{\mathbf R} J_{ij}(\mathbf R)\, e^{i \mathbf k \cdot \mathbf r_{ij}}
+ \delta_{ij} \left( \mathbf h_i \cdot \mathbf v_i - 2 K_i \mathbf n_i \mathbf n_i^T \right),
$$

其中 $J_{ij}$ 是一个键的 3 × 3 张量，包含它的 **D** 矢量。每个转动用算符 $b$ 和 $b^\dagger$ 表示，它们分别湮灭和产生自旋 S = m/2 的一个量子。这样，能量就成为一个厄米矩阵 M(**k**)，阶数是磁矩数的两倍，作用在 $(b_{\mathbf k}, b^\dagger_{-\mathbf k})$ 上。磁振子的能量是 gM 的本征值，其中 g = diag(1, −1)。对于晶胞中只有一个原子的铁磁体，它等于 $4\,[J(0) - J(\mathbf q)]/m$。[Toth 和 Lake (2015)](../reference/references.md#toth2015) 介绍了这个方法，也包括螺旋。

强度来自磁矩 $\mathbf M_{\mathbf q} = \sum_i f_i\, \mathbf m_i\, e^{-i \mathbf q \cdot \mathbf r_i}$。中子产生一个磁振子的权重是 n + 1，吸收一个磁振子的权重是 n，其中 n 是该温度下的 Bose 因子。非极化中子只能看到垂直于 **q** 的分量：

$$
I = \sum_{ab} \left( \delta_{ab} - \frac{q_a q_b}{q^2} \right) \mathrm{Re}\, S^{ab}(\mathbf q, E).
$$

散射截面等于它乘以 0.0727 barn/μ<sub>B</sub>²，再乘以中子末态波矢与初态波矢之比。这两个因子都没有包含在内，Debye–Waller 因子也没有。

!!! quote "请引用"
    方法请引用 [Toth 和 Lake (2015)](../reference/references.md#toth2015)，使用形状因子时另外引用 [Brown (2006)](../reference/references.md#brown2006)。

<!-- translated from fab79ad27be0 -->
