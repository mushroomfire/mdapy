# 钨与 MoNbTaVW 的辐照损伤

中子撞击晶体时，会把一个原子打离原位。这个原子称为初级离位原子（PKA）。如果它的能量低于几十 eV，它会落回原位。如果能量高于阈值离位能，它会留下一个空位和一个间隙原子，两者合称一个 Frenkel 对。在 keV 量级，PKA 又会打出其他原子。这种级联碰撞使一个小区域熔化几皮秒，该区域冷却后，留下少量缺陷。

钨是聚变堆的装甲材料。等原子比的 MoNbTaVW 合金是一种高熵合金，同样具有 bcc 点阵，是可能更耐辐照的候选材料。

本页按照 [Liu 等 (2025)](../reference/references.md#liu2025) 的方法，并使用他们的机器学习势，计算两项内容：

- 五种纯金属以及合金中每种元素在所有方向上的阈值离位能，对应他们的图 3 和图 4；
- 钨中 1 到 50 keV 和合金中 1 到 30 keV 的级联碰撞之后留下的 Frenkel 对，并与 NRT 和 arc-dpa 模型比较。

!!! note "模型"
    Liu 等人用 DFT 数据训练了 Mo、Nb、Ta、V 和 W 的 NEP 模型。它在短程包含 ZBL 排斥，用于级联碰撞中的近距离碰撞。模型以 AGPL-3.0 发布在 [GPUMD-Wizard](https://github.com/Jonsnow-willow/GPUMD-Wizard) 中。MDAPY 不附带它，因此本页的脚本从那里下载。MDAPY 用这个模型在 [GPU](../simulation/gpu.md) 上运行 MD，使用 `device="cuda"`。

## 300 K 的晶体 { #the-crystal-at-300-k }

每次运行都从在 300 K 和零压强下弛豫过的晶体开始：

<!-- skip-test -->
```python
import urllib.request

import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import NEP
from mdapy.simulation import MolecularDynamics

URL = ("https://raw.githubusercontent.com/Jonsnow-willow/GPUMD-Wizard/main/tutorials/"
       "Calculatiing_Material_Properties/MoNbTaVW/potentials/nep.txt")  # fmt: skip
urllib.request.urlretrieve(URL, "nep_monbtavw.txt")
gpu = NEP("nep_monbtavw.txt", device="cuda")


def relaxed(cells, alloy=True, seed=0):
    """The random equiatomic alloy (or tungsten) of the bcc cells given, 10 ps at
    300 K and zero pressure; its mean lattice constant."""
    crystal = build_crystal("bcc", 3.18, elements="W", repeat=cells)
    if alloy:
        kinds = np.resize(np.array(["Mo", "Nb", "Ta", "V", "W"]), len(crystal))
        np.random.default_rng(seed).shuffle(kinds)
        crystal = crystal.with_columns(element=kinds)
    with MolecularDynamics(crystal, gpu, timestep=0.001) as md:
        md.velocities(600, seed=seed + 1)  # 其中一半变为势能
        md.run(10000, ensemble="npt", temperature=300, pressure=0.0)  # 10 ps
        warm = md.system
    return warm, (warm.box.volume / np.prod(cells)) ** (1 / 3)


warm, a = relaxed((12, 13, 14))  # 4368 个原子
```

## 初级离位原子 { #the-knock-on-atom }

[`set_pka`](../simulation/running.md#a-knock-on-atom) 沿给定方向赋予一个原子动能。可以用 `index` 选择原子。否则，`set_pka` 取距盒子中心最近的原子；如果给出 `element`，则取该元素中最近的原子。计算阈值时，需要从中心附近某种元素的原子中随机选取 PKA，下面的函数列出这些原子：

<!-- skip-test -->
```python
from mdapy.simulation import set_pka


def central(system, element, count=400):
    """The atoms of an element among the count nearest the center of the box."""
    center = system.box.origin + system.box.matrix.sum(axis=0) / 2
    near = np.argsort(np.linalg.norm(system["positions"] - center, axis=1))[:count]
    return near[np.asarray(system["element"])[near] == element]
```

## 阈值离位能 { #threshold-displacement-energies }

某个方向的阈值离位能 E_d，是沿该方向运动的 PKA 能留下稳定 Frenkel 对的最低能量。它强烈依赖于方向。沿密排原子列，PKA 推动它的近邻，一连串置换把间隙原子带离空位。在其他方向，PKA 必须冲破一道原子墙。Liu 等人的方案如下：

- 晶体就是上面的晶体，有 12 × 13 × 14 个 bcc 晶胞，温度为 300 K。
- PKA 是最靠近中心的原子之一，沿随机方向运动。在合金中，它是所研究元素的原子。
- 每次运行 6 ps。唯一的恒温器是一个 [`Langevin`](../simulation/controls.md) 热浴，它使距盒子面一个晶格常数以内的原子保持在 300 K。时间步长按最快的原子[自适应调整](../simulation/adaptive-timestep.md)，不考虑电子阻止。
- 如果以完美晶体为参考的 [Wigner–Seitz 分析](../analysis/wigner-seitz.md)在结束时仍能找到空位，这个 Frenkel 对就是稳定的。E_d 比能留下空位的最低能量低 1 eV。

Liu 等人以 2 eV 的步长提高能量。为了减少运行次数，本页的搜索从 20 eV 开始，以 10 eV 的步长上升，然后在最后一个 10 eV 的区间内，再以 2 eV 的步长搜索：

<!-- skip-test -->
```python
from mdapy.analysis import WignerSeitz
from mdapy.simulation.controls import AdaptiveTimestep, Langevin

perfect = build_crystal("bcc", a, elements="W", repeat=(12, 13, 14))
sites = WignerSeitz(perfect.with_columns(element=np.asarray(warm["element"])))
L = warm.box.lengths
inside = warm.box.to_fractional(warm["positions"]) * L
border = ~((inside > a) & (inside < L - a)).all(axis=1)


def stays(energy, atom, direction, seed):
    """Whether a PKA of energy eV leaves a Frenkel pair after 6 ps."""
    controls = [
        AdaptiveTimestep(0.015),
        Langevin(border, 300.0, damping=0.1, seed=seed),
    ]
    shot = set_pka(warm, energy, direction, index=atom)
    with MolecularDynamics(shot, gpu, timestep=0.001) as md:
        for frame in md.iterate(
            10_000_000, ensemble="nve", save_every=500, controls=controls
        ):
            if frame.info["time"] >= 6.0:
                break
        last = md.system
    return sites.compute(last).vacancy_count > 0


def threshold(atom, direction, seed):
    """E_d of a direction: 10 eV steps from 20 eV, the last one again by 2 eV."""
    low, energy = None, 20.0
    while not stays(energy, atom, direction, seed):
        low, energy = energy, energy + 10.0
    if low is not None:
        for e in (low + 2.0, low + 4.0, low + 6.0, low + 8.0):
            if stays(e, atom, direction, seed):
                return e - 1.0
    return energy - 1.0
```

4368 个原子的 6 ps 运行在 V100 上约需 20 s，一个方向需要 1 到约 35 次运行，平均 9 次。本页的 2000 个方向需要 18098 次运行，每块 GPU 上同时进行八次，共用 47 GPU 小时。

### 纯金属 { #the-pure-metals }

脚本 `tde.py` 保存各方向及其阈值，下面的代码由此绘制分布图。它取每个方向及其在立方点群下的 47 个对称像，做极射赤面投影，在它们之间线性插值，并把图裁剪到标准三角形：

<!-- skip-test -->
```python
from itertools import permutations, product

import matplotlib.tri as mtri
from matplotlib.patches import Polygon

from mdapy.visualization import plot


def images(v):
    """The 48 images of the directions v (n, 3) under the cubic point group,
    with the index of the direction of each."""
    out = [
        v[:, p] * s for p in permutations(range(3)) for s in product((1, -1), repeat=3)
    ]
    return np.vstack(out), np.tile(np.arange(len(v)), 48)


def project(v):
    """Stereographic projection from -z of unit vectors with z > 0."""
    return v[:, 0] / (1 + v[:, 2]), v[:, 1] / (1 + v[:, 2])


def triangle():
    """The outline [001]-[101]-[111]: y = 0, the arc x = z, back along x = y."""
    t = np.linspace(0, 1, 60)
    arc = np.stack([np.ones_like(t), t, np.ones_like(t)], axis=1)
    x, y = project(arc / np.linalg.norm(arc, axis=1)[:, None])
    return np.vstack([[[0.0, 0.0]], np.stack([x, y], axis=1), [[0.0, 0.0]]])


def draw_map(ax, v, e, levels):
    w, index = images(v / np.linalg.norm(v, axis=1)[:, None])
    up = w[:, 2] > 0.2
    x, y = project(w[up])
    near = (x > -0.15) & (x < 0.65) & (y > -0.15) & (y < 0.55)
    fill = ax.tricontourf(mtri.Triangulation(x[near], y[near]), e[index[up]][near],
                          levels=levels, cmap="viridis", extend="both")  # fmt: skip
    outline = triangle()
    fill.set_clip_path(Polygon(outline, closed=True, transform=ax.transData))
    ax.plot(outline[:, 0], outline[:, 1], c="k", lw=0.6)
    a = np.sort(np.abs(v), axis=1)  # 算过的方向，约化到三角形内
    x, y = project(
        np.stack([a[:, 1], a[:, 0], a[:, 2]], axis=1)
        / np.linalg.norm(a, axis=1)[:, None]
    )
    ax.plot(x, y, ".", ms=1.5, c="w", alpha=0.6)
    for name, xy, ha, va in [("[001]", (0, 0), "right", "top"), ("[101]", (0.4142, 0), "left", "top"),
                             ("[111]", (0.366, 0.366), "left", "bottom")]:  # fmt: skip
        ax.annotate(name, xy, ha=ha, va=va, fontsize=6)
    ax.set(xlim=(-0.04, 0.46), ylim=(-0.04, 0.40), aspect="equal")
    ax.set_axis_off()
    return fill


# thresholds：每种元素的（方向 (n, 3)，E_d (n,)），来自 tde.py 的运行
with plot.style():
    fig, axes = plot.figure("double", 110, nrows=2, ncols=3)
    for ax, element, label in zip(axes.ravel(), ["Mo", "Nb", "Ta", "V", "W"], "abcde"):
        v, e = thresholds[element]
        fill = draw_map(ax, v, e, np.linspace(20, 200, 19))
        ax.set_title(f"{element}: {e.mean():.0f} eV, {len(e)} directions", fontsize=7)
        plot.panel_label(ax, label)
    fig.colorbar(fill, ax=axes.ravel()[:5].tolist(), shrink=0.6, label="$E_d$ (eV)")
    for element, (v, e) in thresholds.items():
        axes[1, 2].hist(
            e, bins=np.arange(0, 260, 10), density=True, histtype="step", label=element
        )
    axes[1, 2].set(xlabel="$E_d$ (eV)", ylabel="probability density")
    axes[1, 2].legend()
    plot.panel_label(axes[1, 2], "f")
    plot.save(fig, "images/radiation-tde-metals", formats=("png",))
```

![Mo、Nb、Ta、V 和 W 在方向标准三角形上的阈值离位能及其分布](images/radiation-tde-metals.png)

*纯金属的阈值离位能，对应 Liu 等人的图 3。a–e：标准三角形 [001]–[101]–[111] 上的 E_d，用极射赤面投影表示。利用立方晶体的对称性，每个计算过的方向（白点）都映射到这个三角形内，颜色在它们之间线性插值。f：E_d 的分布。*

下表列出每种金属的阈值。平均值带有标准误差，最后一列是 Liu 等人表 2 中的平均值：

| PKA | 方向数 | 平均 E_d (eV) | 中位数 | 最小 | 最大 | Liu 等人 |
|---|---:|---:|---:|---:|---:|---:|
| Mo | 200 | 106 ± 4 | 99 | 29 | 301 | 99 |
| Nb | 200 | 72 ± 2 | 69 | 25 | 241 | 70 |
| Ta | 200 | 77 ± 3 | 69 | 27 | 205 | 77 |
| V | 200 | 52 ± 2 | 51 | 19 | 141 | 54 |
| W | 200 | 119 ± 4 | 110 | 39 | 251 | 109 |

- **各金属的次序**与 Liu 等人相同：钨和钼的阈值最高，钒的最低。铌、钽和钒的平均值在误差内与他们一致。钨和钼的平均值分别高 10 和 7 eV，约为两个标准误差。
- **分布图**呈现 bcc 金属的规律。阈值在 ⟨100⟩ 和 ⟨111⟩ 附近最低，沿这些原子列，一连串置换把间隙原子带离它的空位。阈值在三角形中部最高，即这些方向与 ⟨110⟩ 之间，PKA 在那里遇到一道近邻原子墙。这个区域在钨和钼中最宽，在钒中几乎不存在。
- **搜索方式**解释了钨和钼的平均值为什么更高。在 300 K，每次运行都有随机性，在阈值附近，有些运行会留下 Frenkel 对，有些则不会。如果能量从一开始就以 2 eV 上升，阈值以下的每个能量都会试到。10 eV 的步长跳过其中大部分能量，也就失去了在这些能量下留下 Frenkel 对的机会。对阈值最高、最分散的金属，结果因此升高得最多。

### 合金 { #the-alloy }

![MoNbTaVW 中各元素作为 PKA 的阈值离位能及其分布](images/radiation-tde-hea.png)

*在随机等原子比合金中，每种元素作为 PKA 的阈值离位能，对应 Liu 等人的图 4。*

下表列出合金中每种元素作为 PKA 的阈值，以及 Liu 等人在正文中给出的值：

| PKA | 方向数 | 平均 E_d (eV) | 中位数 | 最小 | 最大 | Liu 等人 |
|---|---:|---:|---:|---:|---:|---:|
| Mo | 200 | 55 ± 2 | 49 | 19 | 181 | 54 |
| Nb | 200 | 54 ± 2 | 47 | 19 | 159 | 53 |
| Ta | 200 | 43 ± 2 | 37 | 19 | 111 | 45 |
| V | 200 | 65 ± 2 | 59 | 19 | 161 | 58 |
| W | 200 | 44 ± 2 | 39 | 19 | 183 | 45 |

- **除钒以外的每种元素**在合金中都比在自身的金属中更容易离位：钨的阈值为 44 eV，而不是 119 eV；钽为 43 eV，而不是 77 eV。五种元素的平均值为 52 eV，Liu 等人的表 2 给出 51 eV。
- **分布图失去了**纯金属的规律。在单一元素的晶体中传递置换的原子列，被随机的近邻打断，原子墙也是如此。因此各方向的阈值都较低，而且相近。
- **钒**是五种元素中最轻的，也是例外。它的阈值在合金中为 65 eV，在纯钒中为 52 eV，Liu 等人在合金中得到 58 eV。钒原子传给较重近邻的能量较少。
- **最低值** 19 eV 出现在合金 7 % 的方向上。由于搜索从 20 eV 开始，19 代表 20 eV 或更低的任何阈值，因此平均值略偏高。

## 级联碰撞 { #cascades }

级联碰撞按照 Liu 等人的方案，能量为 1、2、5、10、20 和 30 keV，钨中还有 50 keV：

- 能量不超过 10 keV 时，晶体有 50 × 50 × 50 个 bcc 晶胞，即 250 000 个原子，宽 16 nm。从 20 keV 起，有 100 × 100 × 100 个晶胞，即 2 000 000 个原子，宽 32 nm。晶体在 300 K 和零压强下弛豫 10 ps。合金对每种尺寸只弛豫一次，各次运行的 PKA 不同。
- PKA 从中心附近出发，沿一个 ⟨135⟩ 方向运动，避开晶格中的沟道。各次运行中，指数的顺序和符号不同。在合金中，依次以每种元素为 PKA。
- 每次运行 50 ps。只有距盒子面 3 个晶格常数以内的原子由恒温器保持在 300 K。
- 电子阻止作为摩擦力作用于 10 eV 以上的原子。它采用 Lindhard 和 Scharff（[1961](../reference/references.md#lindhard1961)）的公式，在合金中对每种元素使用 Bragg 规则（见[电子阻止](../simulation/electronic-stopping.md)）。
- 时间步长自适应调整，使每个原子每步的移动不超过 0.015 Å，步长不超过 1 fs。
- 每皮秒用 Wigner–Seitz 分析统计一次 Frenkel 对。结束时把缺陷分为团簇。两个空位相距不超过 1.2 a 时属于同一团簇，这个距离介于第二与第三近邻之间。对间隙原子，这个距离为 1.55 a，介于第三与第四近邻之间。

<!-- skip-test -->
```python
from mdapy import units
from mdapy.analysis import ClusterAnalysis
from mdapy.elements import atomic_masses, atomic_numbers
from mdapy.simulation.controls import ElectronicStopping


def stopping(system, elements, energy):
    """The electronic stopping power (eV/Å) of each element against its energy, of
    Lindhard and Scharff in the target by Bragg's rule."""
    e2, bohr, v0 = 14.399645, 0.529177, 21876.9  # eV Å、Å、Å/ps
    density = len(system) / system.box.volume
    names = np.asarray(system["element"])
    fractions = {el: float(np.mean(names == el)) for el in elements}
    grid = np.geomspace(1.0, 2.0 * energy, 200)
    table = {}
    for el in elements:
        z1, m1 = atomic_numbers([el])[0], atomic_masses([el])[0]
        k = sum(c * 8 * np.pi * e2 * bohr * z1 ** (7 / 6) * atomic_numbers([t])[0]
                / (z1 ** (2 / 3) + atomic_numbers([t])[0] ** (2 / 3)) ** 1.5
                for t, c in fractions.items())  # fmt: skip
        speeds = np.sqrt(2 * grid / (m1 * units.AMU_A2_PER_PS2_TO_EV))
        table[el] = (grid, density * k * speeds / v0)
    return table


big, a = relaxed((50, 50, 50))  # 250 000 个原子
perfect = build_crystal("bcc", a, elements="W", repeat=(50, 50, 50))
sites = WignerSeitz(perfect.with_columns(element=np.asarray(big["element"])))
shot = set_pka(big, 5000.0, (1, 3, 5), element="Ta")  # 钽，5 keV，沿 [1 3 5]
L = shot.box.lengths
inside = shot.box.to_fractional(shot["positions"]) * L
core = ((inside > 3 * a) & (inside < L - 3 * a)).all(axis=1)
controls = [
    AdaptiveTimestep(0.015),
    Langevin(~core, 300.0, damping=0.1, seed=1),
    ElectronicStopping(
        stopping(shot, ["Mo", "Nb", "Ta", "V", "W"], 5000.0), min_energy=10.0
    ),
]
pairs = []
with MolecularDynamics(shot, gpu, timestep=0.001) as md:
    for frame in md.iterate(
        10_000_000, ensemble="nve", save_every=1000, controls=controls
    ):
        pairs.append(sites.compute(frame).vacancy_count)  # 大约每皮秒一次
        if frame.info["time"] >= 50.0:
            break
    damage = 5000.0 - md.thermo["electronic_loss"][-1]  # 损伤能量，eV
```

5 keV 的级联碰撞在一块 GPU 上约需 19 分钟，包括晶体的弛豫。200 万个原子中 50 keV 的级联碰撞约需 7 小时。

### Frenkel 对随能量的变化 { #the-frenkel-pairs-against-the-energy }

对损伤能量 T_d，即 PKA 的能量减去传给电子的部分，NRT 模型（[Norgett, Robinson 和 Torrens 1975](../reference/references.md#norgett1975)）预测有 0.8 T_d / (2 E_d) 个 Frenkel 对。级联碰撞打出的原子，大多数在冷却时落回原位。因此，[Nordlund 等 (2018)](../reference/references.md#nordlund2018) 的 arc-dpa 模型把 NRT 的数目乘以 ξ = (1 − c) (2 E_d / 0.8)^−b T_d^b + c。

对钨，参数取自 Nordlund 等人：E_d = 70 eV，b = −0.56，c = 0.12。对合金，b = −0.73 和 c = 0.21 取自 Liu 等人。他们的论文没有说明这个拟合对应哪个 E_d。本页使用 51 eV，即他们表 2 中合金的平均阈值离位能，因为这样模型从 5 keV 起与他们的级联碰撞结果相符。Liu 等人还给出合金的有效阈值 108 eV，但使用它时，模型只有他们级联碰撞结果的一半。

脚本 `cascade.py` 保存每次运行的结果。为了绘图，各次运行归并到 `rows` 中，每种材料和能量一行。每行包含 PKA 的能量、平均损伤能量，以及 Frenkel 对的平均数及其标准误差：

<!-- skip-test -->
```python
from matplotlib.ticker import FuncFormatter

# rows：每种材料和每个能量一个字典：material、energy、damage、pairs、error
# arc-dpa：E_d (eV)、b 和 c；Liu et al. 的幂律 N = a E^b，E 以 keV 计，
# 钨分两段，在 29 keV 处相交
ARC = {"W": (70.0, -0.56, 0.12), "HEA": (51.0, -0.73, 0.21)}
POWER = {"W": [(2.14, 0.58), (0.16, 1.35)], "HEA": [(1.67, 0.94)]}


def nrt(t, e_d):
    return np.where(t < e_d, 0.0, np.where(t < 2 * e_d / 0.8, 1.0, 0.8 * t / (2 * e_d)))


def arc_dpa(t, e_d, b, c):
    xi = (1 - c) / (2 * e_d / 0.8) ** b * t**b + c
    return np.where(t < 2 * e_d / 0.8, nrt(t, e_d), nrt(t, e_d) * xi)


with plot.style():
    fig, (left, right) = plot.figure("double", 70, nrows=1, ncols=2)
    for material, marker, name in [("W", "o", "W"), ("HEA", "s", "MoNbTaVW")]:
        mine = [r for r in rows if r["material"] == material]
        e = np.array([r["energy"] for r in mine]) / 1e3  # keV
        t = np.array([r["damage"] for r in mine])  # eV
        n, err = (
            np.array([r["pairs"] for r in mine]),
            np.array([r["error"] for r in mine]),
        )
        line = left.errorbar(
            e, n, err, fmt=marker, ms=4, capsize=2, label=f"{name}, MDAPY"
        )[0]
        grid = np.geomspace(0.8, 1.2 * e.max(), 80)
        fit = np.max([a * grid**b for a, b in POWER[material]], axis=0)
        left.plot(
            grid,
            fit,
            "--",
            c=line.get_color(),
            lw=0.8,
            label=f"{name}, fit of Liu et al.",
        )
        right.errorbar(
            t / 1e3, n, err, fmt=marker, ms=4, capsize=2, c=line.get_color(), label=name
        )
        g = np.geomspace(300, 1.2 * t.max(), 80)
        e_d, b, c = ARC[material]
        right.plot(g / 1e3, arc_dpa(g, e_d, b, c), "-", c=line.get_color(), lw=0.8,
                   label=f"arc-dpa, $E_d$ = {e_d:.0f} eV")  # fmt: skip
        right.plot(g / 1e3, nrt(g, e_d), ":", c=line.get_color(), lw=0.8, label="NRT")
    left.set(
        xscale="log",
        yscale="log",
        xlabel="energy of the PKA (keV)",
        ylabel="Frenkel pairs",
    )
    right.set(
        xscale="log", yscale="log", xlabel="damage energy (keV)", ylabel="Frenkel pairs"
    )
    # 对数坐标轴上用普通数字，首位为 1、2、3 和 5
    plain = FuncFormatter(lambda x, _: f"{x:g}" if f"{x:g}"[0] in "1235" else "")
    for ax in (left, right):
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(plain)
            axis.set_minor_formatter(plain)
    left.legend(fontsize=6)
    right.legend(fontsize=6)
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    plot.save(fig, "images/radiation-cascades", formats=("png",))
```

![级联碰撞留下的 Frenkel 对随 PKA 能量和损伤能量的变化](images/radiation-cascades.png)

*50 ps 后留下的 Frenkel 对，为各次运行的平均值，带有标准误差。a：随 PKA 能量的变化，以及 Liu 等人对他们 1 到 150 keV 的级联碰撞拟合的幂律。b：随损伤能量的变化，以及 NRT 和 arc-dpa 模型。*

下表对每个能量列出运行次数、平均损伤能量，以及 50 ps 后的 Frenkel 对及其标准误差。表中还列出级联碰撞峰值时最大的 Frenkel 对数目，以及处于两个或更多缺陷的团簇中的空位和间隙原子所占的比例：

| 材料 | E_PKA (keV) | 运行次数 | T_d (keV) | Frenkel 对 | 峰值 | 成团的空位 | 成团的间隙原子 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MoNbTaVW | 1 | 20 | 0.79 | 4.1 ± 0.3 | 41 | 34 % | 14 % |
| MoNbTaVW | 2 | 20 | 1.53 | 5.0 ± 0.4 | 105 | 22 % | 10 % |
| MoNbTaVW | 5 | 20 | 3.73 | 9.1 ± 0.7 | 406 | 36 % | 13 % |
| MoNbTaVW | 10 | 20 | 7.35 | 13.8 ± 1.1 | 1128 | 45 % | 18 % |
| MoNbTaVW | 20 | 5 | 13.66 | 31.6 ± 2.1 | 2994 | 38 % | 15 % |
| MoNbTaVW | 30 | 5 | 20.97 | 38.0 ± 5.7 | 7962 | 38 % | 25 % |
| W | 1 | 10 | 0.78 | 1.6 ± 0.3 | 9 | 8 % | 27 % |
| W | 2 | 10 | 1.51 | 2.2 ± 0.2 | 44 | 13 % | 10 % |
| W | 5 | 10 | 3.63 | 5.1 ± 0.7 | 135 | 13 % | 57 % |
| W | 10 | 10 | 7.09 | 7.9 ± 0.5 | 403 | 10 % | 54 % |
| W | 20 | 6 | 13.57 | 14.8 ± 1.4 | 1601 | 17 % | 69 % |
| W | 30 | 6 | 20.79 | 18.7 ± 2.2 | 3689 | 10 % | 56 % |
| W | 50 | 6 | 33.25 | 29.8 ± 1.9 | 5842 | 11 % | 70 % |

- **钨**从 5 keV 起在两个标准误差内符合 Liu 等人两段的幂律。50 keV 时它已进入较陡的一段，有 29.8 对，幂律给出 31.5 对；30 keV 时为 18.7 对。在 1 和 2 keV 时，留下的比幂律少，为 1.6 和 2.2 对，而不是 2.1 和 3.2 对。arc-dpa 模型的参数是 Nordlund 等人针对其他势函数拟合的，它从 5 keV 起高 3 到 18 %，在 1 和 2 keV 时高 40 到 50 %。峰值时有数百到数千对（5 keV 时 135 对，50 keV 时 5800 对），级联碰撞冷却时，除 5 到 30 对外全部复合。
- **合金**在每个能量下留下的 Frenkel 对都比钨多，是钨的 1.7 到 2.6 倍。Liu 等人在 1 到 150 keV 得到同样的结果。合金中的峰值是钨的两到五倍。从 5 keV 起，Frenkel 对的数目与 Liu 等人的幂律相差约两个标准误差以内（20 keV 时为 31.6 ± 2.1，幂律为 27.9；30 keV 时为 38.0 ± 5.7，幂律为 40.9）。在 1 和 2 keV 时留下 4.1 和 5.0 对，而由 1 到 150 keV 拟合的幂律给出 1.7 和 3.2 对。在这样低的能量下，阈值的影响最大，而合金的阈值是钨的一半。
- **缺陷**在两种材料中的成团方式不同。从 5 keV 起，钨中 54 到 70 % 的间隙原子和 10 到 17 % 的空位处于团簇中。在合金中，相应为 13 到 25 % 的间隙原子和 36 到 45 % 的空位。Liu 等人也发现合金中成团的间隙原子较少，不到四分之一，而成团的空位较多。
- **损伤能量**由 Lindhard 和 Scharff 的阻止得到。在 1、5 和 10 keV 时，钨中为 0.78、3.6 和 7.1 keV，Liu 等人用 SRIM 得到 0.77、3.9 和 7.7 keV。合金中为 0.79、3.7 和 7.4 keV，他们得到 0.84、4.2 和 8.4 keV。

## 运行 { #running-it }

本页的结果由四个脚本得到。前两个执行上述方案，每个在一块 GPU 上运行：

- [`tde.py`](radiation/tde.py) `MATERIAL ELEMENT COUNT SEED out.json` 计算 `COUNT` 个随机方向的阈值离位能。
- [`cascade.py`](radiation/cascade.py) `MATERIAL ENERGY RUN out.json [SIZE] [PS]` 在 SIZE × SIZE × SIZE 个晶胞（默认 50）中运行一次级联碰撞，时长 PS 皮秒（默认 50）。
- [`tde_figures.py`](radiation/tde_figures.py) 和 [`cascade_figures.py`](radiation/cascade_figures.py) 由它们的结果生成图和表。

阈值用了约 47 GPU 小时，148 次级联碰撞用了约 245 GPU 小时。能量不超过 10 keV 的级联碰撞每次用时 20 到 40 分钟，从 20 keV 起每次 6 到 8 小时。这些运行使用 Aalto 大学 Triton 集群的 V100、A100、H100 和 H200 GPU。

## 另见 { #see-also }

- [Wigner–Seitz 分析](../analysis/wigner-seitz.md)和[团簇](../analysis/clusters.md)。
- [分子动力学](../simulation/running.md)、[自适应时间步长](../simulation/adaptive-timestep.md)、[原子组与控制项](../simulation/controls.md)和[在 GPU 上](../simulation/gpu.md)。

!!! quote "请引用"
    势函数和方案：[Liu 等 (2025)](../reference/references.md#liu2025)；arc-dpa：[Nordlund 等 (2018)](../reference/references.md#nordlund2018)。

下一篇：[氢化锂的同位素](lih-isotopes.md)。

<!-- translated from 1188ae048b95 -->
