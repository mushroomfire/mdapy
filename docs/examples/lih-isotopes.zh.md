# 氢化锂的同位素

轻原子核是量子粒子：即使在绝对零度，它们也在格点附近运动，这种零点运动把晶体中的原子推开。同位素越轻，运动越剧烈，晶体就越大。由最轻原子组成的氢化锂，在室温下对五种同位素组成测得的晶格常数服从 a = A μ^−1/2 + B，其中 μ 是锂原子和氢原子以原子质量单位表示的约化质量，A ≈ 0.054 Å（[Anderson et al. 1970](../reference/references.md#anderson1970)）：从 ⁶LiH 到 ⁷LiT 相差 0.02 Å。经典分子动力学中原子是点，看不到这一效应：原子质量不进入经典晶体的平衡态。[路径积分](../simulation/pimd.md)则可以。

本页在 MDAPY 中重复 [Ying et al. (2025)](../reference/references.md#ying2025) 的研究：五种组成 ⁶LiH、⁷LiH、⁶LiD、⁷LiD 和 ⁷LiT，298.15 K、零压强，分别用 40 个珠子和经典方法计算。

!!! note "模型"
    一个 LiH 的 NEP 模型，由 [torchnep](https://github.com/mushroomfire/torchnep)（[Wu et al. 2026](../reference/references.md#wu2026torchnep)）在 Ying et al. 的训练集上训练，该训练集由 LDA 泛函的 DFT 标注；模型取自 [TorchNEP 模型库](https://github.com/mushroomfire/TorchNEP_models)，本页会下载它。LDA 使 LiH 的晶格比实测值小约 1.5 %，但不影响它的同位素效应。

## 一种组成 { #one-composition }

取 6 × 6 × 6 个立方晶胞、1728 个原子的岩盐结构晶体，其同位素质量放在 `mass` 列中；`beads=40` 使每个原子成为 40 个珠子的环聚合物。环的简正模式上施加 Langevin 恒温器（PILE），质心上施加 Bussi、Zykova-Timan 和 Parrinello 的各向同性恒压器，保持 298.15 K 和零压强运行 50 ps，其中后 25 ps 用于求晶格常数：

<!-- skip-test -->
```python
import urllib.request

import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import NEP
from mdapy.simulation import MolecularDynamics

URL = "https://raw.githubusercontent.com/mushroomfire/TorchNEP_models/main/LiH/nep_torchnep.txt"
urllib.request.urlretrieve(URL, "lih.txt")
gpu = NEP("lih.txt", device="cuda")

MASSES = {"6Li": 6.0151223, "7Li": 7.0160034, "1H": 1.00782503, "2H": 2.01410178,
          "3H": 3.01604928}  # fmt: skip


def lattice(lithium, hydrogen, beads, seed=1):
    """The lattice parameter (Å) of the rock salt of two isotopes at 298.15 K
    and zero pressure, and its standard error from ten blocks."""
    crystal = build_crystal("rocksalt", 4.02, elements=["Li", "H"], repeat=(6, 6, 6))
    lithium_sites = np.asarray(crystal["element"]) == "Li"
    mass = np.where(lithium_sites, MASSES[lithium], MASSES[hydrogen])
    crystal = crystal.with_columns(mass=mass)
    with MolecularDynamics(crystal, gpu, timestep=0.001, beads=beads) as md:
        md.velocities(298.15, seed=seed)
        md.run(50000, ensemble="npt", thermostat="langevin", temperature=298.15,
               thermostat_damping=0.1, pressure=0.0, barostat="iso",
               barostat_damping=1.0, seed=seed, thermo=50)  # fmt: skip
        thermo = md.thermo
    late = thermo.filter(thermo["step"] > 25000)
    a = (late["volume"].to_numpy() / 6**3) ** (1 / 3)
    blocks = np.array([b.mean() for b in np.array_split(a, 10)])
    return a.mean(), blocks.std(ddof=1) / np.sqrt(10)


lattice("7Li", "1H", 40)
```

40 个珠子的一次运行在 V100 GPU 上约需四小时，经典运行只需四分钟。

## 同位素效应 { #the-isotope-effect }

<!-- skip-test -->
```python
from mdapy.visualization import plot

pairs = [("6Li", "1H"), ("7Li", "1H"), ("6Li", "2H"), ("7Li", "2H"), ("7Li", "3H")]
quantum = [lattice(li, h, 40) for li, h in pairs]
classical = [lattice(li, h, 1) for li, h in pairs]
mu = np.array([MASSES[li] * MASSES[h] / (MASSES[li] + MASSES[h]) for li, h in pairs])
x = mu**-0.5
a = np.array([q[0] for q in quantum])
error = np.array([q[1] for q in quantum])
A, B = np.polyfit(x, a, 1, w=1 / error)

with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.errorbar(x, a, error, fmt="o", ms=4, capsize=2, label="path integrals, 40 beads")
    ax.errorbar(x, [c[0] for c in classical], [c[1] for c in classical], fmt="s", ms=4,
                capsize=2, label="classical")  # fmt: skip
    line = np.linspace(x.min() - 0.03, x.max() + 0.03, 10)
    ax.plot(
        line,
        A * line + B,
        "-",
        lw=0.8,
        c="0.4",
        label=f"a = {A:.3f} μ$^{{-1/2}}$ + {B:.3f} Å",
    )
    ax.set(xlabel="μ$^{-1/2}$ (u$^{-1/2}$)", ylabel="lattice parameter (Å)")
    ax.legend(fontsize=6)
    plot.save(fig, "images/lih-isotopes", formats=("png",))
```

晶格常数（后 25 ps 的平均值及其标准误差），以及由质心维里估计量得到的原子核动能：

| 组成 | μ (u) | a，40 个珠子 (Å) | a，经典 (Å) | 每原子动能，40 个珠子 (meV) |
|---|---:|---:|---:|---:|
| ⁶LiH | 0.8632 | 4.0221 ± 0.0001 | 3.9836 ± 0.0001 | 66.2 |
| ⁷LiH | 0.8812 | 4.0210 ± 0.0001 | 3.9835 ± 0.0001 | 65.5 |
| ⁶LiD | 1.5089 | 4.0088 ± 0.0001 | 3.9835 ± 0.0001 | 56.5 |
| ⁷LiD | 1.5649 | 4.0077 ± 0.0001 | 3.9835 ± 0.0001 | 55.8 |
| ⁷LiT | 2.1093 | 4.0028 ± 0.0001 | 3.9835 ± 0.0001 | 52.0 |

![五种组成 LiH 的晶格常数随约化质量平方根倒数的变化，路径积分与经典结果](images/lih-isotopes.png)

*五种组成在 298.15 K、零压强下的晶格常数。经典原子核对五者都给出 3.9835 Å；用路径积分时，原子核越轻晶体越大，与 μ^−1/2 呈直线关系。*

- **斜率** A = 0.0495 ± 0.0004 Å；Ying et al. 用 8000 个原子和他们在同一数据上训练的 NEP 得到 0.051，Anderson et al. 的实测值为 0.054。
- **零点膨胀**，即与经典晶体的差，⁷LiT 为 0.019 Å，⁶LiH 为 0.039 Å，相当于 0.5 到 1 %。原子核动能为每原子 52 到 66 meV，是经典值 3/2 k_B T = 38.5 meV 的 1.4 到 1.7 倍。
- **晶格常数**本身，⁷LiH 为 4.021 Å，比实测值 4.08 Å 低 1.5 %：这来自训练集所用的 LDA，正如 Ying et al. 指出的；斜率仍与实测值一致。

## 另见 { #see-also }

- [路径积分](../simulation/pimd.md)及其恒温器、恒压器和估计量。
- [GPU 上的分子动力学](../simulation/gpu.md)。

!!! quote "请引用"
    本研究及其训练集：[Ying et al. (2025)](../reference/references.md#ying2025)；模型：[Wu et al. (2026)](../reference/references.md#wu2026torchnep)；实测数据：[Anderson et al. (1970)](../reference/references.md#anderson1970)。

下一篇：[铜中的冲击与层裂](shock.md)。

<!-- translated from be7dfc753e3e -->
