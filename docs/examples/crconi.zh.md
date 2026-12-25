# CrCoNi 的机器学习势

使用机器学习势之前，请把它与训练它所用的第一性原理计算比较，也与实验测量比较。本页对一个 CrCoNi 合金的 [MIRAP](../simulation/potentials/mirap.md) 模型做这样的比较。该模型由 [mirap](https://github.com/mushroomfire/mirap) 在 [Wu 等 (2026)](../reference/references.md#wu2026) 的 DFT 训练集上训练。

本页计算两种性质：

- bcc Cr、hcp Co 和 fcc Ni 的声子色散，与同一论文的 DFT 色散（VASP 和 phonopy）比较；
- CrCoNi 合金从 0 到 1000 K 的弹性常数，与实验测量比较。

函数本身见[声子](../properties/phonons.md)、[准谐近似](../properties/quasi-harmonic.md)和[有限温度下的弹性常数](../properties/thermal-elastic.md)。

!!! note "请引用模型和数据"

    训练集和 DFT 色散来自 [Wu 等 (2026)](../reference/references.md#wu2026)。模型是按 mirap 的教程，用 `mirap train examples/crconi/input.toml` 在该训练集上训练的。使用时，请引用该论文和 MIRAP 的论文 [Wu 等 (2026)](../reference/references.md#wu2026mirap)。

<!-- files: crconi -->

把下列文件下载到工作目录：

- 模型 [`mirap.txt.xz`](crconi/mirap.txt.xz)，其训练数据在 [NEP-CrCoNi 仓库](https://github.com/mushroomfire/NEP-CrCoNi)中；
- DFT 色散 [`Cr.band.dat`](crconi/Cr.band.dat)、[`Co.band.dat`](crconi/Co.band.dat) 和 [`Ni.band.dat`](crconi/Ni.band.dat)；
- [`SQS.xyz`](crconi/SQS.xyz)，等原子比 CrCoNi 的特殊准随机结构（SQS），含 108 个原子。

本页需要一块 GPU。在 NVIDIA GH200 和 32 个核心上共用 5 小时：准谐近似 21 分钟，施加应变的 MD 85 分钟，应力涨落 3.2 小时。

## Cr、Co 和 Ni 的声子 { #phonons-of-cr-co-and-ni }

### 晶体 { #the-crystals }

首先用模型在零压强下弛豫每种金属的惯用晶胞，再化为原胞：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize

mirap = MIRAP("mirap.txt.xz")


def relaxed(element, structure, a):
    """The conventional cell of a metal, relaxed at zero pressure."""
    start = build_crystal(structure, a, elements=element)
    return minimize(start, mirap, cell="full", max_force=1e-6, max_stress=1e-5).system


conventional = {
    "Cr": relaxed("Cr", "bcc", 2.84),
    "Co": relaxed("Co", "hcp", 2.49),
    "Ni": relaxed("Ni", "fcc", 3.52),
}
primitive = {element: primitive_cell(cell) for element, cell in conventional.items()}
for element, cell in conventional.items():
    print(element, np.round(np.linalg.norm(cell.box.matrix, axis=1), 4))
```

```text
Cr [2.8433 2.8433 2.8433]
Co [2.4942 2.4942 4.0191]
Ni [3.5165 3.5165 3.5165]
```

### 声子 { #phonons }

`phonons` 由超胞中原子的位移计算力常数。默认情况下，它在宽度至少为模型截断半径两倍的超胞中，取最接近立方的一个：

```python
results = {element: phonons(cell, mirap) for element, cell in primitive.items()}
for element, result in results.items():
    print(element, result)
```

```text
Cr Phonons(1 atom, supercell of 250 cells)
Co Phonons(2 atoms, supercell of 90 cells)
Ni Phonons(1 atom, supercell of 256 cells)
```

### 沿 DFT 计算的路径 { #along-the-paths-of-the-dft-calculations }

下面是 DFT 色散所用的路径。其中的特殊点以惯用晶胞的倒格矢为单位给出，由一个矩阵换算为以原胞的倒格矢为单位。Ni 的 DFT 路径中有单独一段从 U 到 K 的线，尽管这两点在布里渊区中是等价的。这里的路径在 U 处中断，再从 K 开始。

```python
paths = {
    "Cr": [[("N", [0.5, 0.5, 0]), ("Γ", [0, 0, 0]), ("H", [0, 1, 0]),
            ("P", [0.5, 0.5, 0.5]), ("Γ", [0, 0, 0])]],
    "Co": [[("Γ", [0, 0, 0]), ("K", [1 / 3, 1 / 3, 0]), ("M", [0.5, 0, 0]),
            ("Γ", [0, 0, 0]), ("A", [0, 0, 0.5])]],
    "Ni": [[("Γ", [0, 0, 0]), ("X", [0, 1, 0]), ("U", [0.25, 1, 0.25])],
           [("K", [0.75, 0.75, 0]), ("Γ", [0, 0, 0]), ("L", [0.5, 0.5, 0.5])]],
}  # fmt: skip

sections, bands = {}, {}
for element, path in paths.items():
    to_primitive = primitive[element].box.matrix @ np.linalg.inv(
        conventional[element].box.matrix
    )
    sections[element] = [[(name, to_primitive @ q) for name, q in s] for s in path]
    bands[element] = results[element].band_structure(sections[element], points=101)
```

### 与 DFT 比较 { #against-dft }

`read_band_structure` 读取 phonopy 的 `band.dat` 文件。在两组数据中，两个特殊点之间的每段线都有 101 个波矢，因此可以逐点比较频率。模型的晶格常数与 DFT 略有不同，因此代码把 DFT 的各段线伸缩到模型相应线段的长度。

```python
from mdapy.properties.phonons import read_band_structure

dft = {element: read_band_structure(f"{element}.band.dat") for element in paths}


def lines(bands):
    """The distances and frequencies of each line between two special points."""
    n = len(bands.distances) // 101
    return list(zip(np.split(bands.distances, n), np.split(bands.frequencies, n)))


on_path = {}
for element in paths:
    theirs = lines(dft[element])
    if element == "Ni":
        del theirs[2]  # U 到 K 的那一段
    on_path[element] = [
        (np.interp(d, d[[0, -1]], x[[0, -1]]), frequencies)
        for (x, _), (d, frequencies) in zip(lines(bands[element]), theirs)
    ]
    difference = np.concatenate(
        [f - g for (_, f), (_, g) in zip(lines(bands[element]), on_path[element])]
    )
    print(f"{element}: {np.sqrt(np.mean(difference**2)):.2f} THz root mean square")
```

```text
Cr: 0.23 THz root mean square
Co: 0.21 THz root mean square
Ni: 0.10 THz root mean square
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, axes = plot.figure("double", ncols=3)
    for ax, element, title in zip(axes, paths, ("bcc Cr", "hcp Co", "fcc Ni")):
        plot.band_structure(bands[element], ax=ax, color="#2a78d6")
        for x, frequencies in on_path[element]:
            ax.plot(x, frequencies, color="#eb6834", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_ylim(0, None)
    axes[0].plot([], [], color="#2a78d6", label="MIRAP")
    axes[0].plot([], [], color="#eb6834", lw=0.8, ls="--", label="DFT")
    axes[0].legend(frameon=False)
    plot.save(fig, "images/crconi-phonons", formats=("png",))
```

![bcc Cr、hcp Co 和 fcc Ni 的声子色散：MIRAP 模型与 DFT 比较](images/crconi-phonons.png)

*三种金属的声子色散，来自 MIRAP 模型（实线）和 DFT（虚线）。*

### 超胞收敛了吗？ { #converged-with-the-supercell }

计算中略去了超出超胞范围的力常数。为了看出它们的影响有多大，在 6 × 6 × 6 个惯用晶胞的超胞中再次计算 Ni 的色散，超胞用以原胞为单位的整数矩阵给出：

```python
matrix = 6 * conventional["Ni"].box.matrix @ np.linalg.inv(primitive["Ni"].box.matrix)
larger = phonons(primitive["Ni"], mirap, supercell=np.rint(matrix).astype(int))
again = larger.band_structure(sections["Ni"], points=101)
change = np.abs(again.frequencies - bands["Ni"].frequencies).max()
print(larger, f"{change:.3f} THz")
```

```text
Phonons(1 atom, supercell of 864 cells) 0.024 THz
```

使用默认超胞时，频率已收敛到百分之几 THz。这远小于与 DFT 的差别，因此那些差别来自模型本身。

## CrCoNi 的弹性常数 { #elastic-constants-of-crconi }

### 0 K { #at-0-k }

在零压强下弛豫特殊准随机结构，并由小应变下的应力计算它的弹性常数，每个应变下原子都弛豫。这种合金平均而言是立方的，因此每个常数取三个等价方向的平均：

```python
from mdapy.io import read
from mdapy.properties.elastic import ElasticResult, elastic_constants

start = read("SQS.xyz")
sqs = minimize(
    start, mirap, cell="full", max_force=1e-6, max_stress=1e-5, max_steps=20000
).system


def cubic(c):
    """C11, C12 and C44 averaged over the equivalent directions."""
    return (
        np.mean(np.diag(c)[:3]),
        np.mean(c[[0, 0, 1], [1, 2, 2]]),
        np.mean(np.diag(c)[3:]),
    )


static = elastic_constants(sqs, mirap, max_force=1e-6)
print("C11 %.1f, C12 %.1f, C44 %.1f GPa" % cubic(static.constants))
```

```text
C11 286.7, C12 173.7, C44 144.5 GPa
```

### 从 0 到 1000 K { #from-0-to-1000-k }

[准谐近似](../properties/quasi-harmonic.md)由晶体振动的自由能求出晶体在每个温度下的体积。然后 [`thermal_elastic_constants`](../properties/thermal-elastic.md) 计算该体积下的弹性常数。它们是静态能量和振动自由能对应变的二阶导数。结构宽 10.6 Å，为了使计算量可以接受，用它自身作为超胞。

这里需要注意体积的范围。晶体的第六近邻位于模型的截断半径 6 Å 附近，体积改变时，其中一些原子对会越过截断半径。在截断半径处，MIRAP 的函数及其一阶导数为零，但二阶导数不为零。因此，在原子对越过的地方，自由能会有小的跳变。

[`quasi_harmonic` 把这个跳变](../properties/quasi-harmonic.md#crossing-the-cutoff)与静态能量在体积范围的八分之一上的变化（它的二阶差分）比较，最多接受 2 %。默认体积为晶胞体积的 0.97 到 1.09 倍，此时跳变为 3 %。取 0.96 到 1.11 倍时，跳变在限度以内，因此代码使用这个范围。取 0.95 到 1.13 倍的体积，得到的热膨胀相同，差别在 0.01 % 以内。

<!-- skip-test -->
```python
from mdapy.properties.elastic import thermal_elastic_constants
from mdapy.properties.thermodynamics import quasi_harmonic

temperatures = np.arange(0, 1001, 100.0)
volumes = np.linspace(0.96, 1.11, 9)
qha = quasi_harmonic(sqs, mirap, temperatures, volumes=volumes, supercell=1, mesh=4)
thermal = thermal_elastic_constants(qha, mirap, supercell=1, mesh=4)
print("0 K: C11 %.1f, C12 %.1f, C44 %.1f GPa" % cubic(thermal.isothermal[0]))
print(
    f"{qha.volume[0] * len(sqs) / sqs.box.volume - 1:.2%} larger than the static cell"
)
```

```text
0 K: C11 278.9, C12 171.2, C44 140.7 GPa
0.55% larger than the static cell
```

0 K 的结果比 `elastic_constants` 对同一结构给出的结果低 1.4 到 2.7 %。原因是原子的零点振动。它使体积膨胀 0.55 %，并使晶体变软，而 `elastic_constants` 是对静态晶体施加应变。

### 由分子动力学 { #from-molecular-dynamics }

在准谐近似中，频率依赖于晶胞的体积和形状，但在给定的晶胞中振动是简谐的。分子动力学则包含全部的非谐性。[`md_elastic_constants`](../properties/md-elastic.md) 由小应变下 MD 的平均应力计算弹性常数。

这里 MDAPY 在 [GPU](../simulation/gpu.md) 上运行该模型，体系为该结构的 4 × 4 × 4 个副本，共 6912 个原子，在 12 个应变下各运行 120 ps。每个温度在 GH200 上约需 11 分钟（在 V100 上为 22 分钟）：

<!-- skip-test -->
```python
from mdapy.properties.elastic import md_elastic_constants
from mdapy.transform import replicate

gpu = MIRAP("mirap.txt.xz", device="cuda")
crystal = replicate(sqs, (4, 4, 4))
hot = np.arange(300, 1001, 100.0)
md = [
    md_elastic_constants(
        crystal, gpu, t, timestep=0.002, equilibration=10000, production=50000
    )
    for t in hot
]
for t, result in zip(hot[::3], md[::3]):
    print("%.0f K: C11 %.1f, C12 %.1f, C44 %.1f GPa" % (t, *cubic(result.constants)))
```

```text
300 K: C11 262.7, C12 164.0, C44 132.8 GPa
600 K: C11 239.2, C12 154.2, C44 120.5 GPa
900 K: C11 215.5, C12 144.2, C44 107.6 GPa
```

使用 `method="fluctuation"` 时，弹性常数改由[应力的涨落](../properties/md-elastic.md#from-the-fluctuations-of-the-stress)得到，不需要应变。在每个温度下，晶体先在零压强下运行 1 ns，得到平均盒子，然后在这个盒子中运行 1 ns。在 GH200 上，每个温度约需 24 分钟：

<!-- skip-test -->
```python
fluctuating = [
    md_elastic_constants(
        crystal, gpu, t, timestep=0.002, equilibration=10000, production=500000,
        method="fluctuation",
    )
    for t in hot
]  # fmt: skip
for t, result in zip(hot[::3], fluctuating[::3]):
    print("%.0f K: C11 %.1f, C12 %.1f, C44 %.1f GPa" % (t, *cubic(result.constants)))
```

```text
300 K: C11 263.0, C12 164.0, C44 133.0 GPa
600 K: C11 239.2, C12 154.0, C44 120.6 GPa
900 K: C11 215.6, C12 143.9, C44 107.7 GPa
```

在 300、600 和 900 K 下，两种方法的差别在 0.3 GPa 以内。

下图把两者与准谐近似的等温弹性常数比较：

<!-- skip-test -->
```python
quasi = np.array([cubic(c) for c in thermal.isothermal])
dynamic = np.array([cubic(result.constants) for result in md])
spread = np.array([cubic(result.errors) for result in md])
fluctuation = np.array([cubic(result.constants) for result in fluctuating])
with plot.style():
    fig, ax = plot.figure("single")
    columns = [[], [], []]  # 图例的列：每行一个常数
    for k, name in enumerate(("C$_{11}$", "C$_{12}$", "C$_{44}$")):
        (line,) = ax.plot(temperatures, quasi[:, k], label=f"{name}, quasi-harmonic")
        bars = ax.errorbar(hot, dynamic[:, k], spread[:, k], fmt="o",
                           color=line.get_color(), capsize=2,
                           label=f"{name}, MD, strains")  # fmt: skip
        (boxes,) = ax.plot(hot, fluctuation[:, k], "s", ms=9, mfc="none",
                           color=line.get_color(),
                           label=f"{name}, MD, fluctuations")  # fmt: skip
        for column, handle in zip(columns, (line, bars, boxes)):
            column.append(handle)
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel("elastic constants (GPa)")
    ax.legend(handles=sum(columns, []), ncol=3, fontsize="x-small", markerscale=0.7)
    plot.save(fig, "images/crconi-md", formats=("png",))
```

![CrCoNi 的等温弹性常数：准谐近似与分子动力学](images/crconi-md.png)

*用 MIRAP 模型得到的 CrCoNi 的等温弹性常数。线来自准谐近似，实心点来自施加应变的 MD（标准误差小于点的大小），空心方块来自 MD 中的涨落。*

在 300 K，MD 的值高于准谐近似，C11 高 2.5 GPa，C12 和 C44 高 1 GPa。温度升高时，MD 的 C11 和 C12 下降得较慢，因此差别增大。在 600 K，MD 的 C11 为 239.2 GPa，准谐近似为 235.3 GPa；C12 分别为 154.2 和 151.1 GPa。C44 仍然接近，分别为 120.5 和 119.3 GPa。

MD 把原子当作经典粒子。准谐近似是量子力学的，包含零点振动。从 300 K 起，这个区别对弹性常数的影响很小。低于 300 K 时，请使用准谐近似的弹性常数。

### 与实验测量比较 { #against-measurements }

[Laplanche 等 (2018)](../reference/references.md#laplanche2018) 用共振超声测量了 CrCoNi 的弹性模量，并把它们拟合为温度的函数。超声振动太快，热量来不及流动，因此这些模量是绝热的。所以必须用模型的绝热弹性常数来比较，并用 Voigt–Reuss–Hill 方法对多晶的取向求平均。

MD 给出的是等温弹性常数。绝热弹性常数与它的差别来自应变释放的热量，代码从同一温度下的准谐近似取得这个修正。在立方晶体中，C11 和 C12 的修正相同，C44 的修正为零。因此它使体积模量增大，而剪切模量不变：

<!-- skip-test -->
```python
def moduli(constants):
    """Young's and shear moduli of a polycrystal, Hill averages, of each (6, 6)
    constants."""
    results = [ElasticResult(c) for c in constants]
    return np.array([[r.young_modulus(), r.shear_modulus()] for r in results])


# 应变释放的热量，加到 MD 的等温常数上
at = np.searchsorted(temperatures, hot)
heat = thermal.adiabatic[at] - thermal.isothermal[at]
quasi = moduli(thermal.adiabatic)
strains = moduli(np.array([r.constants for r in md]) + heat)
fluctuations = moduli(np.array([r.constants for r in fluctuating]) + heat)
einstein = 1 / (np.exp(362 / hot) - 1)
measured = np.stack([244.9 - 32 * einstein, 93.6 - 11.9 * einstein], axis=1)

for k, name in enumerate(("Young's modulus", "shear modulus")):
    print(f"{name} (GPa): quasi-harmonic, MD by strains, by fluctuations, measured")
    for t in (300, 600, 900):
        i, j = np.flatnonzero(temperatures == t)[0], np.flatnonzero(hot == t)[0]
        print(
            f"  {t:.0f} K: {quasi[i, k]:.1f}, {strains[j, k]:.1f}, "
            f"{fluctuations[j, k]:.1f}, {measured[j, k]:.1f}"
        )

with plot.style():
    fig, axes = plot.figure("double", ncols=2)
    for k, (ax, name) in enumerate(
        zip(axes, ("Young's modulus (GPa)", "shear modulus (GPa)"))
    ):
        ax.plot(
            temperatures,
            quasi[:, k],
            "-o",
            color="#2a78d6",
            label="MIRAP, quasi-harmonic",
        )
        ax.plot(hot, strains[:, k], "o", color="#d55e00", markersize=4,
                label="MIRAP, MD, strains")  # fmt: skip
        ax.plot(hot, fluctuations[:, k], "s", color="#d55e00", markerfacecolor="none",
                markersize=7, label="MIRAP, MD, fluctuations")  # fmt: skip
        ax.plot(hot, measured[:, k], "X", color="#1f1f1e", label="Exp.")
        ax.set_xlabel("temperature (K)")
        ax.set_ylabel(name)
    axes[1].legend(frameon=False)
    plot.save(fig, "images/crconi-moduli", formats=("png",))
```

```text
Young's modulus (GPa): quasi-harmonic, MD by strains, by fluctuations, measured
  300 K: 230.7, 233.3, 233.7, 231.2
  600 K: 207.0, 209.3, 209.6, 206.3
  900 K: 184.3, 184.3, 184.8, 180.3
shear modulus (GPa): quasi-harmonic, MD by strains, by fluctuations, measured
  300 K: 88.2, 89.2, 89.4, 88.5
  600 K: 78.5, 79.3, 79.4, 79.2
  900 K: 69.3, 69.1, 69.3, 69.6
```

![CrCoNi 的杨氏模量和剪切模量随温度的变化。MIRAP 模型采用准谐近似，以及应变法和涨落法的分子动力学，并与实验测量比较](images/crconi-moduli.png)

*多晶 CrCoNi 的杨氏模量和剪切模量随温度的变化，来自 MIRAP 模型的三种方法和对实验测量的拟合（叉号）。*

在 300、600 和 900 K 下，准谐近似与 MD 的差别在 3.0 GPa 以内，两种 MD 方法的差别在 0.5 GPa 以内。剪切模量与实验测量的差别在 0.9 GPa 以内。杨氏模量的偏差随温度升高而增大，在 900 K 时偏高 2 到 2.5 %。

## 另见 { #see-also }

- [弹性常数](../properties/elastic-constants.md)、[由分子动力学计算弹性常数](../properties/md-elastic.md)和[有限温度下的弹性常数](../properties/thermal-elastic.md)。
- [声子](../properties/phonons.md)和[准谐近似](../properties/quasi-harmonic.md)。
- [MIRAP](../simulation/potentials/mirap.md) 和[在 GPU 上](../simulation/gpu.md)。

下一篇：[用生成结构构建铝的训练集](aluminium-training.md)。

<!-- translated from 3883166d4e1c -->
