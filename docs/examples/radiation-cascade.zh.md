# 钨与 MoNbTaVW 的辐照损伤

撞击晶体的中子把一个原子打离原位，这就是初级离位原子（PKA）。低于几十 eV 时原子落回原位；高于阈值离位能时，它留下一个空位和一个间隙原子，即一个 Frenkel 对。在 keV 量级，它继而撞出其他原子，形成级联：使一个小区域熔化几皮秒，冷却时留下少量缺陷。钨是聚变堆的装甲材料；等原子比的 MoNbTaVW 合金是同样为 bcc 点阵的高熵合金，是一种可能更耐辐照的候选材料。

本页按照 [Liu et al. (2025)](../reference/references.md#liu2025) 及其机器学习势进行：五种纯金属以及合金中各元素在所有方向上的阈值离位能（即其图 3 和图 4），以及级联在钨中（1 到 50 keV）和在合金中（1 到 30 keV）留下的 Frenkel 对，与 NRT 和 arc-dpa 模型比较。

!!! note "模型"
    Liu et al. 在 DFT 数据上训练了一个 Mo、Nb、Ta、V 和 W 的 NEP 模型，对级联中的近距碰撞在短程叠加 ZBL 排斥。该模型在 [GPUMD-Wizard](https://github.com/Jonsnow-willow/GPUMD-Wizard) 中以 AGPL-3.0 发布，本页脚本从那里下载；MDAPY 不随附它。分子动力学在 MDAPY 中用该 NEP 在 [GPU](../simulation/gpu.md) 上运行，`device="cuda"`。

## 300 K 的晶体 { #the-crystal-at-300-k }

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

[`set_pka`](../simulation/running.md#a-knock-on-atom) 给一个原子沿某方向施加动能：由 `index` 指定的原子，否则是距盒子中心最近的原子（若给定 `element` 则取该元素的）。下面的阈值计算从中心附近某元素的原子中随机选取 PKA，用几行代码即可挑选：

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

某方向的阈值离位能 E_d 是沿该方向能留下稳定 Frenkel 对的 PKA 的最小能量。它随方向变化很大：沿密排原子列，PKA 把近邻向前推，一串置换链把间隙原子带离空位，而其他方向则必须冲破一道原子墙。Liu et al. 的方案：

- 上面的晶体，12 × 13 × 14 个 bcc 晶胞，300 K；
- 从最靠近中心的原子中选取 PKA（合金中取所研究的元素），沿随机方向；
- 等能运行 6 ps，距盒子面一个晶格常数以内的原子由 [`Langevin`](../simulation/controls.md) 热浴保持在 300 K，时间步长按最快的原子[自适应调整](../simulation/adaptive-timestep.md)，不考虑电子阻止；
- 当相对完美晶体的 [Wigner–Seitz 分析](../analysis/wigner-seitz.md)在结束时仍能找到空位时，该对即为稳定；E_d 取留下空位的最小能量减 1 eV。

Liu et al. 以 2 eV 为步长提高能量。为节省运行次数，这里能量从 20 eV 起以 10 eV 的步长上升，最后一步再以 2 eV 的步长搜索：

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

4368 个原子的 6 ps 运行在 V100 上约需 20 s；一个方向需 10 到 40 次运行。本页的 2000 个方向共 18098 次运行，每块 GPU 上 8 个运行共享，共 47 GPU 小时。

### 纯金属 { #the-pure-metals }

由 `tde.py` 保存的方向和阈值绘图：每个方向及其在立方点群下的 47 个像作极射赤面投影，在它们之间线性插值，再裁剪到标准三角形：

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

*Liu et al. 的图 3：计算的每个方向的 E_d，利用立方晶体的对称性约化到标准三角形 [001]–[101]–[111]，以极射赤面投影绘出，方向（白点）之间线性插值；f 为分布。*

每种金属的阈值（均值及标准误差），与 Liu et al. 表 2 的均值比较：

| PKA | 方向数 | 平均 E_d (eV) | 中位数 | 最小 | 最大 | Liu et al. |
|---|---:|---:|---:|---:|---:|---:|
| Mo | 200 | 106 ± 4 | 99 | 29 | 301 | 99 |
| Nb | 200 | 72 ± 2 | 69 | 25 | 241 | 70 |
| Ta | 200 | 77 ± 3 | 69 | 27 | 205 | 77 |
| V | 200 | 52 ± 2 | 51 | 19 | 141 | 54 |
| W | 200 | 119 ± 4 | 110 | 39 | 251 | 109 |

- **排序**与 Liu et al. 一致：钨和钼对原子束缚最紧，钒最松。铌、钽和钒的均值在误差内与他们一致；钨和钼的高出 10 和 7 eV，约两个标准误差。
- **分布图**呈现 bcc 金属的规律：阈值最低处靠近 ⟨100⟩ 和 ⟨111⟩（原子列，置换链沿其把间隙原子带离空位），最高处在三角形内部偏向 ⟨110⟩，PKA 在那里撞上一道近邻原子墙。钨和钼的这种区域最宽，钒几乎没有。
- **搜索方式**是钨和钼均值偏高的原因：在 300 K 每次运行都是一次抽样，在阈值附近，一个对在某些运行中保留、另一些中不保留。从起点以 2 eV 上升会尝试阈值以下的每个能量；这里 10 eV 的步长跳过了其中大部分，也就失去了在阈值以下捕捉到一个对的机会。阈值最高、分散最大的金属损失最多。

### 合金 { #the-alloy }

![MoNbTaVW 中各元素作为 PKA 的阈值离位能及其分布](images/radiation-tde-hea.png)

*Liu et al. 的图 4：随机等原子比合金中各元素 PKA 的 E_d。*

合金中各元素 PKA 的阈值，与 Liu et al. 正文给出的值比较：

| PKA | 方向数 | 平均 E_d (eV) | 中位数 | 最小 | 最大 | Liu et al. |
|---|---:|---:|---:|---:|---:|---:|
| Mo | 200 | 55 ± 2 | 49 | 19 | 181 | 54 |
| Nb | 200 | 54 ± 2 | 47 | 19 | 159 | 53 |
| Ta | 200 | 43 ± 2 | 37 | 19 | 111 | 45 |
| V | 200 | 65 ± 2 | 59 | 19 | 161 | 58 |
| W | 200 | 44 ± 2 | 39 | 19 | 183 | 45 |

- **除钒外的每种元素**在合金中都比在自身的金属中更容易离位：钨为 44 eV 对 119，钽为 43 对 77。五者平均 52 eV，Liu et al. 表 2 为 51 eV。
- **分布图失去了纯金属的规律**：随机的近邻打断了单元素晶体中承载置换的原子列，原子墙也随之被打破，因此阈值很低且各方向相近。
- **钒**是五种元素中最轻的，是例外：65 eV，而在纯钒中为 52，Liu et al. 为 58：它向更重的近邻传递的能量较少。
- 合金中 7 % 的方向显示 19 eV：搜索从 20 eV 开始，因此 19 代表阈值为 20 eV 或更低，均值因此略偏高。

## 级联 { #cascades }

Liu et al. 的方案，能量为 1、2、5、10、20 和 30 keV，钨中另有 50 keV：

- 10 keV 及以下用 50 × 50 × 50 个 bcc 晶胞（250 000 个原子，宽 16 nm），20 keV 起用 100 × 100 × 100（2 000 000 个原子，宽 32 nm），在 300 K 和零压强下弛豫 10 ps；合金对每个尺寸弛豫一次，各次运行的区别在于 PKA；
- 中心附近的 PKA 沿 ⟨135⟩ 方向，每次运行改变其分量顺序和符号，避开点阵的开放通道；合金中依次取每种元素；
- 等能运行 50 ps，距盒子面 3 个晶格常数以内的原子保持 300 K；
- 电子阻止作为对 10 eV 以上原子的摩擦力，采用 Lindhard 和 Scharff 的公式（[1961](../reference/references.md#lindhard1961)），合金中按 Bragg 规则对每种元素计算（[电子阻止](../simulation/electronic-stopping.md)）；
- 自适应时间步长：原子每步最多移动 0.015 Å，步长最大 1 fs；
- 每皮秒用 Wigner–Seitz 方法统计 Frenkel 对，结束时统计缺陷团簇：相距 1.2 a 以内的空位（介于第二和第三近邻之间），1.55 a 以内的间隙原子（介于第三和第四近邻之间）。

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

一次 5 keV 级联在一块 GPU 上约需 19 分钟（含晶体弛豫）；200 万原子中的 50 keV 级联约需 7 小时。

### Frenkel 对随能量的变化 { #the-frenkel-pairs-against-the-energy }

NRT 模型（[Norgett, Robinson and Torrens 1975](../reference/references.md#norgett1975)）对损伤能量 T_d（PKA 能量减去电子带走的部分）给出 0.8 T_d / (2 E_d) 个对。级联撞出的原子大多在冷却时落回原位，[Nordlund et al. (2018)](../reference/references.md#nordlund2018) 的 arc-dpa 模型将其乘以系数 ξ = (1 − c) (2 E_d / 0.8)^−b T_d^b + c：钨取 Nordlund et al. 的 E_d = 70 eV、b = −0.56 和 c = 0.12；合金取 Liu et al. 的 b = −0.73 和 c = 0.21，以及 E_d = 51 eV（其表 2 中合金的平均阈值离位能）。论文没有说明其拟合使用哪个 E_d；用这个值时，模型从 5 keV 起与他们的级联结果相符，而他们另外给出的合金有效阈值 108 eV 会使模型比结果低一半。

下图来自 `cascade.py` 的运行结果，按能量归并到 `rows` 中，每种材料和能量一行，包含 PKA 能量、平均损伤能量以及平均 Frenkel 对数及其标准误差：

<!-- skip-test -->
```python
from matplotlib.ticker import FuncFormatter

# rows：cascade.py 每次运行一个字典：material、energy、damage、pairs、error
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

![级联留下的 Frenkel 对随 PKA 能量和损伤能量的变化](images/radiation-cascades.png)

*a：50 ps 后留下的 Frenkel 对（各次运行的均值及标准误差）随 PKA 能量的变化，附 Liu et al. 对其 1 到 150 keV 级联拟合的幂律。b：随损伤能量的变化，附 NRT 和 arc-dpa 模型。*

每个能量的运行次数、平均损伤能量、50 ps 后留下的 Frenkel 对（均值及标准误差）、级联峰值时的最大对数，以及空位和间隙原子处于两个或更多缺陷的团簇中的比例：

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

- **钨**从 5 keV 起在两个标准误差内符合 Liu et al. 的两段幂律，并在 50 keV 达到较陡的一段：29.8 对，他们的为 31.5，30 keV 时为 18.7。在 1 和 2 keV 时保留得较少：1.6 和 2.2，他们的为 2.1 和 3.2。arc-dpa 的参数是 Nordlund et al. 对其他势函数拟合的，从 5 keV 起高出 3 到 18 %，在 1 和 2 keV 时高出 40 到 50 %。峰值时的数百到数千对中（5 keV 时 135，50 keV 时 5800），除 5 到 30 对外都在级联冷却时复合。
- **合金**在每个能量下都比钨保留更多的 Frenkel 对，为其 1.7 到 2.6 倍，与 Liu et al. 在 1 到 150 keV 的发现一致；其峰值为钨的两到五倍。从 5 keV 起，对数在 Liu et al. 幂律的约两个标准误差内（20 keV 时 31.6 ± 2.1 对 27.9，30 keV 时 38.0 ± 5.7 对 40.9）；1 和 2 keV 时为 4.1 和 5.0，而他们的幂律（1 到 150 keV 的拟合）给出 1.7 和 3.2：这两个能量接近阈值，而合金的阈值只有钨的一半，差别在这里最为突出。
- **缺陷**的成团方式不同：钨中从 5 keV 起有 55 到 70 % 的间隙原子处于团簇中，空位为 10 到 17 %；合金中空位为 22 到 45 %，间隙原子为 10 到 25 %。Liu et al. 得到同样结果：合金中成团的间隙原子更少（不到四分之一），成团的空位更多。
- 由 Lindhard 和 Scharff 阻止得到的损伤能量，钨中在 1、5 和 10 keV 时为 0.78、3.6 和 7.1 keV（Liu et al. 用 SRIM 得到 0.77、3.9 和 7.7），合金中为 0.79、3.7 和 7.4 keV（0.84、4.2 和 8.4）。

## 运行 { #running-it }

生成本页的四个脚本按上述方案各在一块 GPU 上运行：

- [`tde.py`](radiation/tde.py) `MATERIAL ELEMENT COUNT SEED out.json`：`COUNT` 个随机方向的阈值离位能；
- [`cascade.py`](radiation/cascade.py) `MATERIAL ENERGY RUN out.json [SIZE] [PS]`：在 SIZE × SIZE × SIZE 个晶胞中（默认 50）运行 PS 皮秒（默认 50）的一次级联；
- [`tde_figures.py`](radiation/tde_figures.py) 和 [`cascade_figures.py`](radiation/cascade_figures.py)：由其结果生成图和表。

本页的阈值计算约需 47 GPU 小时，148 次级联约需 245 GPU 小时：10 keV 及以下每次 20 到 40 分钟，20 keV 起每次 6 到 8 小时，使用 Aalto 大学 Triton 集群的 V100、A100、H100 和 H200 GPU。

## 另见 { #see-also }

- [Wigner–Seitz 分析](../analysis/wigner-seitz.md)和[团簇](../analysis/clusters.md)。
- [分子动力学](../simulation/running.md)、[自适应时间步长](../simulation/adaptive-timestep.md)、[原子组与控制项](../simulation/controls.md)和[在 GPU 上](../simulation/gpu.md)。

!!! quote "请引用"
    势函数和方案：[Liu et al. (2025)](../reference/references.md#liu2025)；arc-dpa：[Nordlund et al. (2018)](../reference/references.md#nordlund2018)。

下一篇：[氢化锂的同位素](lih-isotopes.md)。

<!-- translated from 7b98c53127f5 -->
