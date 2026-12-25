# 第一个计算

<p class="runs-on" markdown>**运行于** NVIDIA GPU，或配合 ROCm 的 AMD GPU · [验证方法](verification.md)</p>

本页从安装 DFT 讲起，一直到算出硅的能量、力和能带。每一步在一块 GPU 上都只需几秒。

## 安装 GPU 部分 { #install-the-gpu-part }

DFT 位于 MDAPY 的 GPU 部分。在 V100 及之后的 NVIDIA GPU 上：

```bash
pip install "mdapy[cuda12]"
python -c "import mdapy; mdapy.show_versions()"  # “GPU part”一行给出 GPU 的名称
```

在 Instinct MI200 或 MI300 系列的 AMD GPU 上用 `pip install "mdapy[rocm6]"`；其他 AMD GPU 需要从源码构建：见[安装](../getting-started/installation.md#potentials-dynamics-and-dft-on-an-amd-gpu)。

## 获取赝势 { #get-pseudopotentials }

DFT 读取 UPF 格式的赝势：模守恒、超软或 PAW。下载一套赝势表，例如 [PseudoDojo](http://www.pseudo-dojo.org) 的模守恒 PBE “standard” 表或 [SSSP](https://www.materialscloud.org/discover/sssp) 库，解压到一个文件夹，其中每种元素放一个文件，命名为 `Si.upf` 或 `Si_<anything>.upf`。然后为所有脚本指定一次这个文件夹：

```bash
export MDAPY_PSEUDO_DIR=/path/to/pseudopotentials
```

也可以在每个计算器中用 `DFT(..., pseudopotentials="/path/to/pseudopotentials")` 给出。像 `{"Si": "Si.upf"}` 这样的映射则逐个指定文件。[赝势与泛函](functionals.md)说明它读取哪些文件，以及从中取用哪个泛函。

## 能量和力 { #the-energy-and-the-forces }

`DFT` 接受以 eV 为单位的平面波截断能（相当于 VASP 的 ENCUT），以及以 1/Å 为单位的 k 点网格间距（相当于 VASP 的 KSPACING）。硅是绝缘体，所以占据数固定：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.phonons import primitive_cell

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))  # 2 个原子
dft = DFT(500.0, kspacing=0.2, smearing="fixed", log="silicon.log")
result = dft.compute(silicon, ("energy", "forces", "virial"))

result.energy  # eV，整个晶胞
result.forces  # (2, 3) float64 eV/Å，由对称性为零
result.stress  # GPa
dft.last["iterations"], dft.last["kpoints"]  # 自洽场步数，网格
```

`compute` 给出每个[计算器](../simulation/potentials/calculators.md)都给出的结果，因此同一个 `dft` 可以用 [`minimize`](../simulation/minimize.md) 弛豫晶胞、运行[分子动力学](../simulation/running.md)或计算[弹性常数](../properties/elastic-constants.md)。`dft.last` 保存计算的其余信息：费米能级、磁矩、GPU 显存以及所用的全部参数。

## 日志 { #the-log }

`log="silicon.log"` 记录自洽场的每一步：自由能、自由能的变化量、密度残差，有自旋时还记录磁化强度。收敛中的自洽场里，变化量大约每一两步下降一个数量级。[日志、标签与续算](logs.md)逐行讲解一份日志。

## 能带 { #the-bands }

同一个计算器还给出电子结构：再做一次自洽场，然后在其势场中计算任意波矢处的能带和态密度。

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure

structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # 每 eV 的态数，14 × 14 × 14 个波矢
```

[能带与态密度](bands.md)为这个硅绘制二者，并说明路径和网格。

## 接下来 { #where-next }

- 针对你需要的量收敛 `encut` 和 `kspacing`：[截断能、k 点及其误差](convergence.md)。
- 金属需要展宽，即 `smearing="marzari-vanderbilt"` 和 `sigma`；磁性体系还需要初始磁矩 `magmoms`：[DFT 计算器](dft.md)列出全部参数，[磁态](magnetism.md)说明如何启动磁性计算。
- 训练集的标签：[从 DFT 得到势函数](../examples/dft-potential.md)。
- 不收敛的自洽场：[自洽场不收敛时](scf.md)。

<!-- translated from 2be4b317d052 -->
