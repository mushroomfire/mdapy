# 参与贡献

MDAPY 2.0 一次增加一个功能。本页列出每项改动都遵循的规则。

## issue 与 pull request { #issues-and-pull-requests }

1. 先提一个 [issue](https://github.com/mushroomfire/mdapy/issues/new/choose) 并在其中就改动达成一致。小的修正（如错别字）不需要。issue 可以是 bug 报告、功能请求、关于性能或文档的报告，或提问，各有其标签：`bug`、`feature request`、`performance`、`documentation` 或 `question`。
2. 向 `master` 提交 pull request 并填写其模板：它关闭的 issue、结果如何检验，以及检查清单。
3. 当 CI 在每个平台上通过（见 [CI 运行哪些内容](#what-ci-runs)）且符合本页规则时，pull request 被合并。

提交 pull request 即表示你同意你的贡献按 MDAPY 的许可证 [Mozilla Public License 2.0](https://github.com/mushroomfire/mdapy/blob/master/LICENSE) 授权，并确认你有权贡献它。

## 功能何时算完成 { #when-a-feature-is-done }

功能只有具备以下全部内容才会合并：

1. 实现；
2. 确立其正确性的测试（见下文），且达到覆盖率阈值；
3. 自己的页面，按文档布局放置并遵循下面的页面模板；
4. 为任何新名称在[术语表](../reference/glossary.md)中添加条目。

如果改动涉及 [AI 助手的技能](../getting-started/assistants.md)中写到的内容，就同时修改 `src/mdapy/.agents/skills/mdapy`，`tests/test_skill.py` 会检查。

维护者在合并时撰写[版本说明](release-notes.md)。

## 发布 { #releases }

一次发布就是 master 上由 `v` 和版本号组成的标签，如 `v2.0.0`；CI 构建 wheel、逐个测试并上传到 PyPI。发布遵循[兼容性](compatibility.md)的承诺：对公共 API 的改动要等到 3.0，被替换的名称在此之前继续可用并发出警告。

`tests/api` 保存上一个版本的 API，每个名称一行，含其种类和参数，`tests/api/test_api.py` 将代码与之比较：名称消失或参数改变则失败，版本说明中该版本标题之上未提及的新增也会失败。每次发布写出自己的文件，例如 `python tests/api/test_api.py 2.1.0` 生成 `tests/api/2.1.0.txt`；比较时用最新的那个。

文档带有版本。读者默认看到 `latest`，即最新发布版，使其描述的正是 `pip` 安装的版本。每次发布还保留其次版本号，如 2.0，由其补丁版本更新；`dev` 跟随 master，使下一版本的文档可以边增长边阅读。顶部的菜单可在它们之间切换，当页面不属于最新版本时有横幅提示。工作流 `docs` 用 [mike](https://github.com/jimporter/mike) 把它们写到分支 `gh-pages`（其他任何东西都不写该分支）并发布该分支；不带版本号的路径指向 `latest` 的同一页面。对最新版本的修正，可手动在其标签上运行该工作流立即发布。

## 文档布局 { #documentation-layout }

文档按一本书来写。它的标签页是书的各部分，`docs/` 的目录与之对应：

| 标签页 | 目录 | 内容 |
|---|---|---|
| 入门（Getting started） | `getting-started/` | 安装、快速上手，以及 `getting-started/learn/` 中的课程和速查表 |
| 结构（Structures） | `structures/` | 体系、盒子、原子选择、文件和轨迹、`build/` 中的构建器、近邻列表和线程，以及 `interop/` 中的其他程序 |
| 模拟（Simulation） | `simulation/` | `potentials/` 中的势函数、能量最小化、路径与速率、分子动力学及其控制项、蒙特卡洛 |
| DFT | `dft/` | 平面波 DFT：计算器、磁性、电子结构、声子与响应、表面与缺陷、热电子与高速原子，以及检验方式 |
| 性质（Properties） | `properties/` | 缺陷、弹性、声子、热导率和热力学 |
| 分析（Analysis） | `analysis/` | 各种分析、`visualization/` 中的图片、`fitting/` 中的图表与拟合 |
| MLIP | `mlip/` | 训练集和模型的度量 |
| 示例（Examples） | `examples/` | 从头到尾的完整计算，各占一页 |
| 性能（Performance） | `performance/` | MDAPY 和其他程序的计时 |
| 参考（Reference） | `reference/` | `reference/api/` 中的 Python API、单位与约定、元素、术语表、参考文献、文件格式 |
| 关于（About） | `about/` | 版本说明、兼容性、代码历史、报告问题、本页 |

从 Structures 到 MLIP，每个部分以一页开篇，即它的 `index.md`，按同样的方式构建，使读者一眼看出该部分能做什么：

1. 用两三句话说明该部分让读者能做什么，以及不做什么；
2. **从这里开始**（Start here）：每个人都需要的两三页；
3. 导航中每一章一张卡片（`<div class="grid cards overview" markdown>`）：一幅缩小时仍清晰的图片、名称和一行短语；两个小章可以共用一张卡片；
4. 每一章在其名称下列出它的页面（`<div class="features" markdown>`），每页一行：带链接的名称、用十几个词说明页面做什么（不超过页面自身所述），以及调用方式；Simulation 中还写明在哪里运行；
5. 当该部分有流程时给一幅流程图，用墨色和灰色的 `mermaid` 代码块（分子动力学运行、自洽场、训练集循环），以及该部分的需求和限制（如有）；
6. **输出结果**（What comes out）：该部分给出什么，以及下一步由哪个部分接手。

图片取自功能页面；一篇开篇页中的图片合计小于 1.2 MB。`tests/test_docs.py` 检查每个部分的每一页都能从其开篇页链接到。示例部分以卡片画廊开篇，每个示例一张。

带备选方案的章节设一个选择器，即备选方案的表格（各需什么、给出什么、代价如何）以及每个方案一行“用于……”，如[冲击压缩](../simulation/shock.md)所做；在开篇页上它是折叠的（`??? note "Which ... to use"`）。

每个功能有自己的页面，以其命名（`eam.md`、`minimize.md`），放在所属部分中合适的章节里；紧密关联的类（如一个分析及其结果）共用页面。承担许多任务的类（如 `DFT` 或 `ElectronicStructure`）跨多个页面，每个任务一页，完整参数表放在其中一页。新页面要加到 `mkdocs.yml` 的导航中，并以一行加到其所属部分开篇页中本章的列表里。

每个分子动力学页面，以及运行动力学的性质页面，在标题下以说明运行位置的一行开头：`<p class="runs-on" markdown>**Runs on** ...</p>`。移动的页面要在 `mkdocs.yml` 的 `redirects` 中保留旧路径，使指向它的链接仍然有效。

## 英文与中文 { #english-and-chinese }

文档和 README 有英文和中文两种版本。先写英文；与 `page.md` 同目录的 `page.zh.md` 是其中文版，`README.zh-CN.md` 是 README 的中文版。没有中文版的页面在中文站点上显示英文。有中文版的页面改动时两边都要改。

- 中文与英文所说一致，不多不少，用[术语表](../reference/glossary.md)中的词。API 名称、单位和数字保持原样。
- 代码、公式、链接和图片与英文相同；代码中的注释和图中的文字要翻译。
- 每个标题保留英文标题的锚点，使链接在两种版本中都有效：`## 参数 { #parameters }`。
- `python tests/test_docs_chinese.py docs/mlip/training.md` 将中文页面标记为与英文同步。在此之前，英文已改动的页面测试失败。
- 导航标题在 `mkdocs.yml` 的 `nav_translations` 中翻译。
- 版本说明，以及生成 Python API 的 docstring，只有英文。

如果你不写中文，请在 pull request 中说明：维护者会补上。

## 功能页面 { #feature-pages }

每个功能有一页手写的使用说明，包含以下各节，按此顺序：

1. **标题和一句话**说明功能做什么；当它有相近功能时，再加一句说明何时用它而非其他。
2. **最小示例**，照原样即可运行。`tests/test_docs.py` 按顺序运行每一页的每个 Python 代码块，变量共享。仅作说明的代码块前加一行 `<!-- skip-test -->`；它仍须定义或导入所用的内容，或在注释中写明，如 `# slab: a System of a metal slab`，有测试会检查。示例需要可选包的页面以 `<!-- needs: ovito -->` 之类的行开头；未安装该包时跳过其示例。示例以 `import mdapy as mp` 导入包，写 `mdapy.io.read`、`mp.System`；正文用全名称呼函数，如 `mdapy.io.read`。当结果可以看到时，其后用一个简短示例，用 MDAPY 的渲染器画出来，或用 `mdapy.visualization.plot` 绘图到 `images/name.png`；测试在带空 `images` 的文件夹中运行它。运行页面示例得到的图片以 256 色 PNG 保存在页面旁，紧随代码块并配斜体图注说明内容。
3. **参数**，用表格：`| Name | Type | Default | Unit | Meaning |`。
4. **结果**：属性和每个公有方法，用表格列出，并给出读取它们所需的约定。
5. **错误**：何时引发文档所述的异常。
6. **定义**，当结果需要它才能读懂时：计算什么，附公式。每个分析都有。
7. **请引用**：基于已发表工作的功能，在页末放一个框（`!!! quote "Please cite"`），链接使用该功能时应引用的论文。

论文只在[参考文献](../reference/references.md)页列一次，各有锚点，如 `#zhou2004`；页面以链接引用，例如 `[Zhou et al. (2004)](../reference/references.md#zhou2004)`，绝不重复列出。功能所依照的网页（如某文件格式规范或某命令的 LAMMPS 文档）以普通链接放在功能页面的 **See also** 节。

页面不描述功能如何实现、如何测试或有多快：测试是正确性的记录，计时属于单独的基准页面。不适用的节略去。

## docstring { #docstrings }

docstring 用 numpy 风格，只描述输入和输出：每个参数和返回值的含义、类型、形状和单位，以及引发的异常。不含公式，也不解释方法；那属于功能页面。[Python API](../reference/api/index.md) 页面由它们生成。

## 开发环境 { #development-setup }

| 可选依赖 | 安装内容 | 用途 |
|---|---|---|
| `dev` | pytest、pytest-cov、pytest-xdist、coverage、ruff、ASE | 运行测试和 linter |
| `docs` | MkDocs Material、mkdocstrings | 构建本站点 |

可编辑安装在导入时不会重新构建；修改 C++ 代码后重新运行安装。

```bash
pip install -e ".[dev,docs]"
pytest                      # 运行测试
pytest --cov                # 带覆盖率（总计低于 90 % 则失败）
ruff check . && ruff format --check .
mkdocs serve                # 预览文档
```

## 测试 { #tests }

- 正确性来自独立于被测代码的来源：
    - 解析结果，如完美晶格的已知值；
    - 物理不变性：旋转、平移、原子置换、晶胞复制、等价晶胞的选取；
    - 用纯 NumPy 写的暴力参考实现，用于小体系；
    - 力和维里的有限差分；
    - 文件格式的往返读写和手写示例。
- 当 LAMMPS、OVITO、freud 或 atomsk 实现了同样的方法时，测试就与之比较，比较时现场运行它们的参考版本：LAMMPS stable_30Sep2026、OVITO 3.18.0、freud 3.6.1 和 atomsk Beta 0.13.1；freud 用单精度计算，因此其数值约在 1e-6 内一致。未安装时这些测试跳过。结果从不与其他软件的存储快照比较。
- 并行代码要测试在不同线程数下结果相同。
- 错误路径要测试：非法输入引发文档所述的异常。
- 比较要写明容差及理由，失败信息要显示偏差大小。
- 测试可从任意工作目录运行，并通过 fixture 定位数据。

覆盖率阈值：

- **总计：**至少 90 %，由 `pytest --cov` 强制。
- **每个文件：**至少 95 %，CI 中由 JSON 覆盖率报告检查。DFT 的计算路径 `src/mdapy/calculators/_dft/calculator.py` 和 `scf.py` 只在 GPU 部分的 GPU 上运行，CI 没有：其覆盖率在有 GPU 的机器上用 `pytest --cov tests/dft` 测量，CI 将这两个文件排除在此规则之外。

```bash
pytest --cov --cov-report=term
```

环境变量 `MDAPY_SOFTWARE_GPU` 允许 GPU 上的图片使用在 CPU 上运行的驱动，平时从不如此。CI 在 Linux 和 Windows 上没有 GPU，因此在那里再以这种方式运行一次图片测试，检验 Vulkan 和 Direct3D 12 的代码和着色器。真实 GPU 仍是检验其驱动和光线追踪单元的唯一方式。

CI 在依赖版本的两端测试 MDAPY 所需的包：一个作业用 Python 3.11 和 `pyproject.toml` 接受的最低版本，其余用最新版本。NumPy 和 polars 是 MDAPY 的根基：每周测试还会用它们的最新版本以及即将发布的版本（NumPy 的每夜 wheel 和 polars 的预发布版）运行，使它们那些会破坏 MDAPY、或对此发出预警的改动，在到达用户之前就暴露出来。`pyproject.toml` 中新的下限即最低版本作业安装的版本。

来自别处的文件常常损坏。`tests/io/test_damaged_files.py` 以固定种子随机损坏每种格式的样本，要求每个都引发 MDAPY 的错误，绝不是别的异常。其下，`tests/fuzz/` 中有文本文件 C++ 内核的两个 [libFuzzer](https://llvm.org/docs/LibFuzzer.html) 目标：任何文本要么读入要么无故障地拒绝，数字与 `strtod` 逐位一致且写出后原样读回，表格亦然。CI 各运行一分钟；构建命令在每个文件顶部，改动 `src/cpp/io/text.cpp` 之后值得手动做更长的运行。

### CI 运行哪些内容 { #what-ci-runs }

CI 运行两套之一。来自仓库分支的 pull request 和向 master 的推送运行短套：ruff；Linux x86-64、Python 3.13 上带覆盖率的测试，分成耗时大致相同的四部分并行，再由一个作业合并其数据并检查；macOS、Python 3.13 上除文档示例以外的测试（示例由上述四部分运行）；MPI 下的运行；GPU 部分的构建；ThreadSanitizer 和模糊测试。每一部分取整个测试文件和逐个示例，依据 `tests/durations.json` 中各自的秒数（`MDAPY_TEST_PART=k/n` 运行 n 部分中的第 k 部分，见 `tests/parts.py`，它还可根据一次完整运行的 junit 报告刷新该表；新文件在此之前按 10 s 计）。来自 fork 的 pull request、对构建（`CMakeLists.txt`、`cmake/`、`pyproject.toml`、`cuda12/`、`rocm6/`）或工作流的改动、带 `full-ci` 标签的 pull request、手动运行以及每晚在 master 上，还会额外运行完整矩阵：使用最低版本依赖的 Python 3.11，Python 3.14 和 3.15，ARM 上的 Linux、Windows、64 位索引、AddressSanitizer 和 Windows 的 GPU 部分 wheel。发布时在每个平台上构建并测试其 wheel。

### 完整运行需要什么 { #what-a-complete-run-needs }

`pip install -e ".[dev]"` 提供了普通 `pytest` 所需的一切：MDAPY 及其依赖包、测试工具和 [ASE](https://ase-lib.org)。需要更多东西的测试在缺失时跳过，因此在任何机器上普通运行都能通过；`pytest -rs` 列出跳过的测试及原因。完整运行需要以下内容。

```bash
pip install -e ".[dev]"
pip install ovito==3.18.0 freud-analysis==3.6.1 phonopy==4.8.6 phono3py==4.8.2 \
    symfc==1.7.3 dscribe==2.1.2 quests==2026.2.22 pymatgen-core networkx \
    torch torchnep pymirap==1.1.0 dftd3==1.7.0 dynasor==2.5
```

| 包 | 用它测试的内容 |
|---|---|
| [OVITO](https://www.ovito.org) | 结构分析、颜色和图片，对照 OVITO |
| [freud](https://freud.readthedocs.io) | 分析和转换，对照 freud |
| [phonopy](https://phonopy.github.io/phonopy) | 声子及其文件，对照 phonopy；其依赖 symfc 用于拟合力常数，对照 symfc |
| [phono3py](https://phonopy.github.io/phono3py) | 热导率，对照 phono3py；需与 phonopy 和 symfc 一起安装，因为更新的 phono3py 会升级它们 |
| [DScribe](https://singroup.github.io/dscribe) | SOAP 描述符，对照 DScribe |
| [QUESTS](https://github.com/dskoda/quests) | 其描述符、熵和信息增益，对照 QUESTS |
| [pymatgen](https://pymatgen.org) | 与其互相转换 |
| [NetworkX](https://networkx.org) | 环，对照暴力搜索 |
| [SciPy](https://scipy.org)，随 ASE 安装 | 样条和曲线拟合，对照 SciPy |
| [torchnep](https://github.com/mushroomfire/torchnep)，配 [PyTorch](https://pytorch.org) | 训练和预测的文件 |
| [pymirap](https://github.com/mushroomfire/mirap)，配 PyTorch | MIRAP，对照 mirap 自带的求值代码 |
| [dftd3](https://dftd3.readthedocs.io)，s-dftd3 的 Python 包 | DFT-D3，对照 s-dftd3 |
| [dynasor](https://dynasor.materialsmodeling.org) | 动态结构因子和流，对照 dynasor；不在 CI 中 |

[LAMMPS](https://www.lammps.org) stable_30Sep2026 从源码构建，其 Python 模块从构建产生的 wheel 安装：

```bash
git clone --depth 1 --branch stable_30Sep2026 https://github.com/lammps/lammps.git
cmake -S lammps/cmake -B lammps-build -D CMAKE_BUILD_TYPE=Release \
    -D BUILD_SHARED_LIBS=on -D BUILD_MPI=no -D BUILD_OMP=no \
    -D PKG_MANYBODY=on -D PKG_MEAM=on -D PKG_MOLECULE=on -D PKG_EXTRA-COMPUTE=on \
    -D PKG_EXTRA-FIX=on -D PKG_EXTRA-PAIR=on -D PKG_SHOCK=on -D PKG_DIFFRACTION=on \
    -D PKG_VORONOI=on -D DOWNLOAD_VORO=on -D PKG_PHONON=on -D PKG_SPIN=on -D PKG_MC=on \
    -D PKG_KOKKOS=on -D Kokkos_ENABLE_SERIAL=on -D Kokkos_ENABLE_THREADS=on \
    -D Python_EXECUTABLE="$(which python)"
cmake --build lammps-build -j 4
cmake --build lammps-build --target install-python
pip install lammps-build/lammps-*.whl
```

| LAMMPS 包 | 用它测试的内容 |
|---|---|
| `MANYBODY` | 测试中的 EAM、Tersoff、Stillinger–Weber 和 ADP 势函数 |
| `MEAM` | 测试中的 MEAM 势函数 |
| `MOLECULE` | 分子文件 |
| `EXTRA-COMPUTE` | 键角、熵指纹和 Ackland-Jones |
| `EXTRA-FIX`, `EXTRA-PAIR` | 固体和液体的自由能 |
| `SHOCK` | 作活塞运动的壁面、Hugoniot 恒温器和多尺度冲击技术 |
| `SPIN` | 磁矩动力学 |
| `MC` | 原子交换蒙特卡洛，对照 `fix atom/swap` |
| `VORONOI` | Voronoi 分析 |
| `DIFFRACTION` | 粉末衍射，对照 `compute xrd` |
| `PHONON` | 动力学矩阵 |
| CPU 上的 `KOKKOS` | 退出时关闭 Kokkos；面向 GPU 的构建跳过此测试 |

其余是机器上的程序和条件：

| 需要 | 用它测试的内容 |
|---|---|
| `PATH` 上的 [Atomsk](https://atomsk.univ-lille.fr) Beta 0.13.1 | 结构构建器，对照 Atomsk |
| `PATH` 上的 [FFmpeg](https://ffmpeg.org) | 影片 |
| 一块 GPU | GPU 上的图片；光线追踪需要带光线追踪单元的 GPU |
| `render_vulkan.comp` 中指明的 shaderc 版本的 `glslc` | Linux 的编译着色器 |
| `render_d3d12.hlsl` 中指明的 Windows SDK 的 `dxc` | Windows 的编译着色器 |
| [torchnep](https://github.com/mushroomfire/torchnep) 的测试数据，位于本仓库旁或 `MDAPY_TORCHNEP_DATA` 处 | NEP 对照其参考值 |
| 带 MPI 和 `REPLICA` 包构建的 LAMMPS，由 `MDAPY_LAMMPS_NEB` 启动，其中 `{n}` 为进程数，如 `mpirun -np {n} /path/to/lmp` | 微动弹性带，对照 LAMMPS 的 `neb`（它让每个像点在各自的分区中运行） |
| Python 3.14 | zstd 压缩的文件 |
| 德语或法语 locale | 在以逗号作小数点的 locale 下的数字 |
| 带 DFT 的 GPU 部分（由 `cuda12/` 构建的 `mdapy_cuda12._dft`）、已安装 NVIDIA 的 cuBLAS、cuFFT 和 cuSOLVER（测试用它们与 MDAPY 的内核比较）和一块 NVIDIA GPU；或用 ROCm 从 `rocm6/` 构建的 `mdapy_rocm6._dft` 和一块 AMD GPU（见[下文](#the-gpu-part)） | 平面波 DFT |
| `pylibxc`，即 [libxc](https://libxc.gitlab.io) 的 Python 模块，CPU 构建 | DFT 的泛函，对照 libxc |
| 一次网络访问 | [Quantum ESPRESSO](https://pseudopotentials.quantum-espresso.org) 库和 [GBRV](https://www.physics.rutgers.edu/gbrv/) 的 UPF 文件，DFT 读取的每种类型各一个，对照它们自身的数值；`tests/dft/public.py` 将其下载到文件夹 `MDAPY_TEST_CACHE`（默认 `~/.cache/mdapy/tests`） |
| `PATH` 上的 [Quantum ESPRESSO](https://www.quantum-espresso.org) 7.6 的 `pw.x`，以及文件夹 `MDAPY_PSEUDO_DIR` 中的 [PseudoDojo](http://www.pseudo-dojo.org) 模守恒赝势（PBE，standard），其子文件夹 `pslibrary` 中由 [pslibrary](https://github.com/dalcorso/pslibrary) 1.0.0 的 `us_ps_high.job` 和 `paw_ps_high.job` 用 `ld1.x` 生成的 Al、Si、Fe 和 Ni 的超软和 PAW 文件，以及子文件夹 `sssp` 中的 [SSSP](https://www.materialscloud.org/discover/sssp) 1.3 precision 文件 | DFT 对照 Quantum ESPRESSO（用相同输入运行）；若 `MDAPY_REFERENCE_CACHE` 中指定文件夹，其运行结果保存在那里，输入、赝势和程序相同时直接读回 |
| [mpi4py](https://mpi4py.readthedocs.io) 及 `mpirun` | 多个进程分担一个构型 k 点的 DFT |

## 编译代码 { #compiled-code }

- C++17。全部编译代码进入单一扩展模块 `mdapy._core`；每个领域从 `src/cpp/bindings/` 注册一个子模块。
- 内核从不自己创建线程或使用 OpenMP，而是调用 `mdapy::parallel_for` 或 `mdapy::parallel_reduce`。
- 从 Python 调用的内核经由 `mdapy::bindings::run_released` 运行，它释放 GIL 并支持 `progress` 和 `cancel`。
- 代码在 `-Wall -Wextra -Wpedantic -Wshadow` 下编译无警告；CI 以警告即错误构建，并在 AddressSanitizer 和 UndefinedBehaviorSanitizer 下运行测试。用于结果统计的长时间运行（标记为 `long_dynamics`）在那里略过：短测试必须覆盖同样的内核。
- `tests/cpp/thread_checks.cpp` 不经 Python 检查线程池和并行内核；CI 在 ThreadSanitizer 下运行它。新的并行内核要在其中增加检查。

### GPU 部分 { #the-gpu-part }

GPU 部分是独立的包，从同一份源码构建：`mdapy-cuda12` 用 CUDA 工具包从 `cuda12/` 构建，`mdapy-rocm6` 用 ROCm 6 从 `rocm6/` 构建。每个包含两个模块：势函数和分子动力学的 `_cuda`（或 `_hip`），以及平面波 DFT 的 `_dft`。测试时，只构建一种架构比构建该包 `pyproject.toml` 中列出的架构快：

```bash
pip install ./cuda12 -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=86 -Ccmake.define.MDAPY_WERROR=ON
pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-cusolver-cu12   # kernels="vendor" 时 _dft 加载的库
pip install ./rocm6 -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a -Ccmake.define.MDAPY_WERROR=ON
```

- 构建 `_dft` 需要工具包中 cuBLAS、cuFFT、cuSOLVER、cuSPARSE 和 nvJitLink 的开发文件（`libcublas-dev-12-9` 等），用于其头文件和 soname；或 ROCm 的 hipBLAS、hipFFT 和 hipSOLVER。`-Ccmake.define.MDAPY_DFT=OFF` 略去 DFT，使其余部分构建更快；两个包默认构建它。
- `_cuda` 静态链接 CUDA 运行时，不链接其他 CUDA 库，因此分子动力学只需要驱动。`_dft` 同样静态链接 CUDA 运行时，也不链接其他库：当首次请求 `kernels="vendor"` 时，`src/dft/core/vendor.h` 从 NVIDIA 包安装在其旁的 `nvidia/<library>/lib` 文件夹（否则按系统查找）加载 cuBLAS、cuFFT 和 cuSOLVER，以及 cuBLASLt、cuSPARSE 和 nvJitLink。wheel 中不含它们。
- ROCm 下两个模块链接机器上的 HIP 运行时，`_dft` 以与 cuBLAS、cuFFT、cuSOLVER 相同的方式从 `LD_LIBRARY_PATH`、`$ROCM_PATH/lib` 或 `/opt/rocm/lib` 的文件夹加载 hipBLAS、hipFFT 和 hipSOLVER。
- 在 `MDAPY_CUDA=ON` 或 `MDAPY_HIP=ON` 之外再加 `-Ccmake.define.MDAPY_DFT=ON`，可把 DFT 构建进 MDAPY 本身，即 `mdapy._dft`。
- MDAPY 在其计算器使用的 GPU 部分中查找 `_dft`（`src/mdapy/calculators/_dft/loader.py`，基于 `_gpu.py`），DFT 的测试也从那里取得它（`tests/dft/gpu.py`），没有它时跳过。

## 代码风格 { #style }

- `ruff check .` 和 `ruff format --check .` 通过。
- 类的私有名称以两个下划线开头，如 `self.__table`，使外部无法意外访问。MDAPY 其他模块使用的名称，以及子类覆盖的方法，以一个下划线开头：它们是 MDAPY 内部的，而不是类私有的。模块的私有函数和常量以一个下划线开头。
- 不可变对象（`System`、`Box`、`Topology`）拒绝新属性，`copy.copy` 和 `copy.deepcopy` 返回自身。
- 提交信息是描述改动的简短英文句子。

<!-- translated from ed4997d19492 -->
