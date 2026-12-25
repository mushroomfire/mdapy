# 第一个计算

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

这一课从安装开始，计算硅的能量、力和能带。装好之后，每个计算在一块 GPU 上只要几秒钟。

## 安装 GPU 部分 { #install-the-gpu-part }

DFT 包含在 MDAPY 的 GPU 部分里，装哪个包取决于 GPU 的厂商：NVIDIA GPU 装 `mdapy[cuda12]`，如下所示；AMD Instinct MI200 或 MI300 系列装 `mdapy[rocm6]`。

```bash
pip install "mdapy[cuda12]"
python -c "import mdapy; mdapy.show_versions()"  # “GPU part”一行显示 GPU 的名称
```

不管是哪家的 GPU，第二条命令都会检查 MDAPY 能不能找到它。哪些 GPU 可以用，其他 AMD GPU 怎么安装，见[安装](../getting-started/installation.md#on-a-gpu)。

## 准备赝势 { #get-pseudopotentials }

平面波计算需要给每种元素准备一个赝势，用它代替原子核和内层电子。MDAPY 不附带赝势，但可以读取 UPF 格式的文件，模守恒、超软和 PAW 都支持。刚开始时，可以下载 [PseudoDojo](http://www.pseudo-dojo.org) 的模守恒 PBE “standard” 赝势表，或者 [SSSP](https://www.materialscloud.org/discover/sssp) 库。把它解压到一个文件夹，每种元素一个文件，再告诉 MDAPY 这个文件夹在哪里。文件不需要改名，只要叫 `Si.upf`、`Si_<anything>.upf`、`Si.<anything>.upf` 或 `Si-<anything>.upf`，不论大小写，MDAPY 都能找到：

```bash
export MDAPY_PSEUDO_DIR=/path/to/pseudopotentials
```

也可以只为某个计算器指定文件夹，写成 `DFT(..., pseudopotentials="/path/to/pseudopotentials")`，或者用 `{"Si": "Si.upf"}` 这样的字典逐个指定文件。哪些赝势文件可以用，泛函又怎样由赝势确定，见[赝势与泛函](functionals.md)。

## 能量和力 { #the-energy-and-the-forces }

计算的数值精度由两个数决定：一个是平面波截断能，单位 eV，相当于 VASP 的 ENCUT；另一个是 k 点间距，单位 1/Å，相当于 VASP 的 KSPACING。至于结果与真实材料有多接近，还要看泛函和赝势。硅有带隙，能带要么全满，要么全空，设置 `smearing="fixed"` 就是让 MDAPY 按这种方式填充电子：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.phonons import primitive_cell

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))  # 2 个原子
dft = DFT(500.0, kspacing=0.2, smearing="fixed", log="silicon.log")
result = dft.compute(silicon, ("energy", "forces", "virial"))

result.energy  # eV，整个晶胞的能量
result.forces  # (2, 3) float64 eV/Å，由于对称性都是零
result.stress  # GPa
dft.last["iterations"], dft.last["kpoints"]  # 自洽迭代的步数，k 点网格
```

`dft` 和其他[计算器](../simulation/potentials/calculators.md)用法一样。把它交给 [`minimize`](../simulation/minimize.md) 可以弛豫晶胞，也可以用它做[分子动力学](../simulation/running.md)，或者计算[弹性常数](../properties/elastic-constants.md)等性质。每次算完，`dft.last` 里都有详细信息，包括费米能级、磁矩、显存用量和全部参数。

## 看日志 { #the-log }

想知道计算是否顺利，就打开 `silicon.log`。自洽迭代每走一步，日志里就多一行，写着自由能、能量变化了多少、密度残差，考虑自旋时还有磁化强度。如果计算正在收敛，能量变化大约每一两步缩小到原来的十分之一。[日志、标签与续算](logs.md)逐行讲解了一份日志。

## 能带 { #the-bands }

把同一个计算器交给 `electronic_structure`，就能得到能带和态密度。它会再做一次自洽计算，让密度收敛，之后就能计算任意波矢处的电子能量：

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure

structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # 每 eV 的态数，14 × 14 × 14 个波矢
```

[能带与态密度](bands.md)把硅的这两样结果画了出来，并说明路径和网格怎么选。

## 接下来 { #where-next }

- **检查精度。** 上面的 `encut` 和 `kspacing` 只是起步的取值。怎样针对你关心的量做收敛测试，见[截断能、k 点及其误差](convergence.md)。
- **计算金属。** 不要用 `smearing="fixed"`。默认是 0.1 eV 的高斯展宽；用 `smearing` 可以换成别的方法，例如 `"marzari-vanderbilt"`，用 `sigma` 设置展宽宽度。全部参数见 [DFT 计算器](dft.md)。
- **计算磁性材料。** 用 `magmoms` 给原子设置初始磁矩，方法见[磁态](magnetism.md)。
- **标注训练集。** [从 DFT 得到势函数](../examples/dft-potential.md)演示了从准备结构到训练出模型的全过程。
- **计算不收敛。** 该改什么，见[自洽迭代不收敛怎么办](scf.md)。

<!-- translated from daefd182daf1 -->
