# 参与贡献

欢迎参与贡献。MDAPY 2.x 每次增加一项功能，每项改动都遵循本页的规则。

## issue 和 pull request { #issues-and-pull-requests }

1. 先新建一个 [issue](https://github.com/mushroomfire/mdapy/issues/new/choose)，在那里就改动达成一致。只有很小的修正，例如错别字，不需要这样做。你选的表单会给 issue 加上标签：`bug`、`feature request`、`performance`、`documentation` 或 `question`。
2. 向 `master` 提交 pull request，并填写它的模板：它关闭哪个 issue，你怎样检验了结果，以及检查清单。
3. CI 在每个平台上都通过（[CI 运行什么](#what-ci-runs)），并且改动符合本页的规则，pull request 就会合并。

提交 pull request，即表示你同意你的贡献采用 MDAPY 的许可证 [Mozilla Public License 2.0](https://github.com/mushroomfire/mdapy/blob/master/LICENSE)，并确认你有权贡献它。

## 功能怎样才算完成 { #when-a-feature-is-done }

一项功能具备下面的全部内容以后，才会合并：

1. 实现；
2. [测试](#tests)，证明它的结果正确，并达到覆盖率的要求；
3. 它自己的页面，位置符合[文档的结构](#documentation-layout)，写法符合[功能页面的模板](#feature-pages)；
4. 新术语在[术语表](../reference/glossary.md)中的条目；
5. 它在 [AI 助手的技能](../getting-started/assistants.md)（`src/mdapy/.agents/skills/mdapy`）中的内容，在同一个改动中一起更新。

如果改动的功能在技能中有描述，也要同时更新技能。当某个公开的函数或类没有在技能中出现时，`tests/test_skill.py` 会失败。

如果你的改动增加了公开的名称，例如函数或参数，请同时把它写进[版本说明](release-notes.md)的“Unreleased”一节。写一行就够了，`tests/api` 会检查它是否在那里。其余内容由维护者在合并功能时撰写。

## 发布 { #releases }

一次发布就是 master 上的一个标签，由 `v` 加版本号组成，例如 `v2.0.0`。随后 CI 构建各个 wheel，逐个测试，并上传到 PyPI。发布遵守[兼容性](compatibility.md)一页的承诺：破坏公开 API 的改动要等到 3.0，被替换的名称在那之前仍然可用，同时发出警告。

`tests/api` 保存每个发布版的 API，每个名称一行，包括它的种类和参数。`tests/api/test_api.py` 把代码与其中最新的文件比较。遇到下面的情况，测试失败：某个名称消失，某个参数改变，或者版本说明中，在该版本的标题上方没有写出某个新增的名称。每次发布时，维护者写出一个新文件。例如，`python tests/api/test_api.py 2.1.0` 写出 `tests/api/2.1.0.txt`。

文档有几个版本，可以用页面顶部的菜单切换：

- `latest` 是最新的发布版，也是默认的版本，所以读者看到的文档对应 `pip` 安装的版本。
- 每个次版本，例如 2.0，都会保留，它的补丁版会更新它。
- `dev` 跟随 master，显示下一个版本正在编写的文档。

如果一个页面不属于最新的发布版，页面上会有横幅提示。不带版本号的路径指向 `latest` 中的同一页。

工作流 `docs` 用 [mike](https://github.com/jimporter/mike) 把各个版本写到分支 `gh-pages`，并发布这个分支。其他程序都不写这个分支。如果要立即发布对最新版本文档的修正，请在该版本的标签上手动运行这个工作流。

## 文档的结构 { #documentation-layout }

文档像书一样组织。每个标签页是书的一部分，`docs/` 的目录与标签页对应：

| 标签页 | 目录 | 内容 |
|---|---|---|
| 入门（Getting started） | `getting-started/` | 安装、快速上手，以及 `getting-started/learn/` 中的教程和速查表 |
| 结构（Structures） | `structures/` | 体系、盒子、选择原子、文件和轨迹、`build/` 中的结构构建函数、近邻列表和线程，以及 `interop/` 中的其他程序 |
| DFT | `dft/` | 平面波 DFT：计算器、磁性、电子结构、声子和响应、表面和缺陷、热电子和快速原子，以及检验的方法 |
| MLIP | `mlip/` | 训练集、训练，以及衡量模型好坏的指标 |
| 模拟（Simulation） | `simulation/` | `potentials/` 中的势函数、能量最小化、路径和速率、分子动力学及其控制项、蒙特卡洛 |
| 性质（Properties） | `properties/` | 缺陷、弹性、声子、热导率和热力学 |
| 分析（Analysis） | `analysis/` | 各种分析、`visualization/` 中的图片、`fitting/` 中的曲线图和拟合 |
| 示例（Examples） | `examples/` | 从头到尾的完整计算，每个一页 |
| 性能（Performance） | `performance/` | MDAPY 和其他程序的计时 |
| 参考（Reference） | `reference/` | `reference/api/` 中的 Python API、单位和约定、元素、术语表、参考文献、文件格式 |
| 关于（About） | `about/` | 版本说明、兼容性、代码的历史、报告问题、本页 |

每一部分都有一个首页，即它的 `index.md`。从“结构”到“分析”，这些首页的写法相同，读者一眼就能看出这一部分能做什么：

1. 用两三句话说明读者用这一部分能做什么，以及它不能做什么；
2. **从这里开始**：每个人都需要的两三页；
3. 导航中的每一章一张卡片（`<div class="grid cards overview" markdown>`），包括一张缩小后仍然清楚的图片、名称和一行短文字。两个小的章可以共用一张卡片；
4. 每一章的名称下面列出它的各个页面（`<div class="features" markdown>`）。每页一行，包括带链接的名称、要调用的函数，以及用十来个词说明它做什么。这一行所说的不能超出页面本身的内容。在“模拟”部分还要写明功能在哪里运行；
5. 如果这一部分有一个流程，例如一次分子动力学模拟、自洽计算或构建训练集的循环，就用 `mermaid` 代码块画出流程图，颜色用墨色和灰色；
6. 如果这一部分有使用要求和限制，就用一节说明；
7. **得到什么**：这一部分的结果，以及接下来哪一部分使用它们。

图片取自各个功能页面。一个首页上的图片总共小于 1.2 MB。`tests/test_docs.py` 检查首页是否链接了这一部分的每一页。示例的首页是一组卡片，每个示例一张。

如果一章中有几种方法可选，就要有一个帮助选择的表。它列出各种方法需要什么、返回什么、代价多大，并为每种方法写一行“适用于……”。[冲击压缩](../simulation/shock.md)就是一个例子。在首页上，这个表是折叠的（`??? note "Which ... to use"`）。

每项功能有自己的页面，用功能的名称命名（`eam.md`、`minimize.md`），放在合适的章中。联系紧密的类，例如一种分析和它的结果，共用一页。用途很多的类，例如 `DFT` 或 `ElectronicStructure`，有好几页，每种用途一页，其中一页有完整的参数表。增加页面时，还要把它加到 `mkdocs.yml` 的导航中，并在所属部分的首页上，在它那一章里加一行。

如果页面介绍分子动力学，或者介绍需要做分子动力学的性质，标题下面要写明功能在哪里运行：`<p class="runs-on" markdown>**Runs on** ...</p>`。

移动页面时，把旧路径加到 `mkdocs.yml` 的 `redirects` 中，这样指向它的链接仍然有效。

## 英文和中文 { #english-and-chinese }

文档和 README 都有英文和中文。先写英文。`page.md` 的中文是同一目录中的 `page.zh.md`，README 的中文是 `README.zh-CN.md`。如果一页没有中文，中文网站就显示英文。如果你修改的页面有中文，请两种语言都改。

- 中文与英文的内容相同，不多也不少，用词以[术语表](../reference/glossary.md)为准。API 的名称、单位和数字保持不变。
- 代码、公式、链接和图片与英文页面相同。代码中的注释和流程图中的文字要翻译。
- 每个标题保留英文标题的锚点，这样链接在两种语言中都有效：`## 参数 { #parameters }`。
- `python tests/test_docs_chinese.py docs/mlip/training.md` 把中文页面标记为与英文一致。修改英文以后，在完成这一步之前，测试会失败。
- 导航中的标题在 `mkdocs.yml` 的 `nav_translations` 中翻译。
- 版本说明只有英文，用来生成 Python API 页面的 docstring 也只有英文。

如果你不会写中文，请在 pull request 中说明，维护者会补上。

## 功能页面 { #feature-pages }

每项功能有一个手写的页面，说明怎样使用它。页面按下面的顺序包含这些部分，不适用的就省略：

1. **标题和一句话**，说明这项功能做什么。如果有类似的功能，再用一句话说明什么时候用这一个，而不用别的。
2. **最小示例**，可以原样运行。
    - `tests/test_docs.py` 按顺序运行每一页的每个 Python 代码块，变量共用。
    - 如果代码块只用来说明，就在它前面加一行 `<!-- skip-test -->`。它仍然要定义或导入用到的内容，或者在注释中说明，例如 `# slab: a System of a metal slab`。有一个测试检查这一点。
    - 如果页面的示例需要可选的包，页面开头要有 `<!-- needs: ovito -->` 这样的一行。没有安装这个包时，跳过这些示例。
    - 示例用 `import mdapy as mp` 导入包，写 `mdapy.io.read`、`mp.System`。正文使用完整的名称，例如 `mdapy.io.read`。
    - 如果结果可以画出来，后面就用一个简短的示例，用 MDAPY 的渲染器绘制，或者用 `mdapy.visualization.plot` 画图，写到 `images/name.png`。测试在一个 `images` 为空的文件夹中运行示例。页面上的图片由运行这个示例得到，以 256 色的 PNG 保存在页面旁边。图片放在代码块之后，图注用斜体，说明图中画的是什么。
3. **参数**，用表格列出：`| Name | Type | Default | Unit | Meaning |`。
4. **结果**：用表格列出属性和每个公开的方法，并说明读懂它们所需的约定。
5. **错误**：什么时候抛出文档中写明的异常。
6. **定义**：如果读者需要知道计算的是什么才能理解结果，就用公式说明。每种分析都有这一节。
7. **请引用**：如果功能基于已发表的工作，就在页面末尾加一个框（`!!! quote "Please cite"`），链接使用这项功能时应该引用的论文。

论文只在[参考文献](../reference/references.md)页面列出一次，各有一个锚点，例如 `#zhou2004`。其他页面不重复条目，只加链接，例如 `[Zhou et al. (2004)](../reference/references.md#zhou2004)`。功能所依据的网页，例如文件格式的规范或 LAMMPS 命令的文档，作为普通链接放在功能页面的 **See also** 一节。

功能页面不说明功能怎样实现、怎样测试、速度多快。测试就是正确性的记录，计时则放在性能页面。

## docstring { #docstrings }

docstring 采用 numpy 风格，只说明输入和输出：每个参数和返回值的含义、类型、形状和单位，以及会抛出的异常。公式和方法的解释放在功能页面上。[Python API](../reference/api/index.md) 的页面由 docstring 生成。

## 开发环境 { #development-setup }

| 可选依赖 | 安装内容 | 用途 |
|---|---|---|
| `dev` | pytest、pytest-cov、pytest-xdist、coverage、ruff、ASE | 运行测试和 linter |
| `docs` | MkDocs Material、mkdocstrings | 构建本站点 |

用可编辑方式安装时，导入 MDAPY 不会重新构建 C++ 代码。修改 C++ 代码以后，请重新运行安装命令。

```bash
pip install -e ".[dev,docs]"
pytest                      # 运行测试
pytest --cov                # 带覆盖率（总计低于 90 % 则失败）
ruff check . && ruff format --check .
mkdocs serve                # 预览文档
```

## 测试 { #tests }

- 判断结果是否正确，要用不依赖被测代码的来源：
    - 解析结果，例如完美晶格的已知值；
    - 物理不变性：旋转、平移、交换原子的顺序、复制晶胞、选用等价的晶胞；
    - 对小体系，用纯 NumPy 写的、逐一枚举的参考实现；
    - 对力和维里，用有限差分；
    - 对文件格式，用往返读写和手写的示例。
- 如果 LAMMPS、OVITO、freud 或 Atomsk 有同样的方法，测试就运行它们并比较结果。参考版本是 LAMMPS stable_30Sep2026、OVITO 3.18.0、freud 3.6.1 和 Atomsk Beta 0.13.1。freud 用单精度计算，所以它的值在约 1e-6 以内一致。没有安装这些程序时，跳过这些测试。测试从不与其他软件保存下来的输出比较。
- 对并行代码，要测试不同线程数下的结果是否相同。
- 错误也要测试：无效的输入必须抛出文档中写明的异常。
- 比较时要写明容差和理由，失败信息要显示差别有多大。
- 测试可以在任何工作目录中运行，并通过 fixture 找到数据。

覆盖率的要求：

- **总计：** 至少 90 %，由 `pytest --cov` 强制执行。
- **每个文件：** 至少 95 %，由 CI 根据 JSON 格式的覆盖率报告检查。有三个文件例外，因为它们的代码只在 GPU 部分中、在 GPU 上运行，而 CI 没有 GPU：`src/mdapy/calculators/_dft/calculator.py`、`src/mdapy/calculators/_dft/scf.py` 和 `src/mdapy/properties/_electronic.py`。它们的覆盖率在有 GPU 的机器上用 `pytest --cov tests/dft tests/properties` 测量。

```bash
pytest --cov --cov-report=term
```

默认情况下，在 GPU 上绘制图片时，从不使用在 CPU 上运行的驱动。环境变量 `MDAPY_SOFTWARE_GPU` 允许这样做。CI 在 Linux 和 Windows 上没有 GPU，所以它的完整测试在那里用这个变量把图片的测试再运行一次。这样可以测试 Vulkan 和 Direct3D 12 的代码和着色器。真实 GPU 的驱动和光线追踪单元只能在真实的 GPU 上测试。

对必需的包，CI 既测试支持的最低版本，也测试最新版本。一个作业使用 Python 3.11 和 `pyproject.toml` 接受的最低版本，其他作业使用最新版本。如果你提高了 `pyproject.toml` 中的下限，这个作业就会改用新的最低版本。

MDAPY 最依赖 NumPy 和 polars。因此，每周还用它们的最新发布版运行测试，并用 NumPy 的每夜构建 wheel 和 polars 的预发布版运行测试。这样，如果它们的某个改动使 MDAPY 出错，或者对 MDAPY 用到的内容发出警告，我们可以在它影响用户之前发现。

来自别处的文件常常有损坏。`tests/io/test_damaged_files.py` 用固定的种子随机损坏每种格式的样本文件，并要求 MDAPY 每次都抛出它自己的错误，而不是别的异常。

`tests/fuzz/` 中有两个 [libFuzzer](https://llvm.org/docs/LibFuzzer.html) 测试目标，用于处理文本文件的 C++ 计算内核。它们检查：任何文本要么能读取，要么被拒绝，不会出现故障；数字与 `strtod` 的结果逐位相同；数字和表格写出后再读回，保持不变。CI 把每个目标运行一分钟。修改 `src/cpp/io/text.cpp` 以后，请手动运行更长的时间。构建目标的命令写在各个文件的开头。

### CI 运行什么 { #what-ci-runs }

CI 有一套精简测试和一套完整测试。

**精简测试**用于仓库自己的分支提交的 pull request，以及推送到 master 的提交：

- ruff；
- 在 Linux x86-64 上用 Python 3.13 运行的带覆盖率的测试。它们分成六份同时运行，然后由一个作业合并并检查覆盖率；
- 在 macOS 上用 Python 3.13 运行的测试，不包括文档的示例，示例在上面六份中运行；
- 用 MPI 的测试；
- 构建 GPU 部分；
- ThreadSanitizer 和模糊测试（fuzzer）。

**完整测试**另外包括：使用最低版本的 Python 3.11、Python 3.14 和 3.15、ARM 上的 Linux、Windows、64 位索引、AddressSanitizer，以及 Windows 上 GPU 部分的 wheel。它在下面的情况下运行：

- 来自 fork 的 pull request；
- 改动了构建（`CMakeLists.txt`、`cmake/`、`pyproject.toml`、`cuda12/`、`rocm6/`）或工作流；
- 带有标签 `full-ci` 的 pull request；
- 每天夜里在 master 上，以及手动启动时。

只涉及文档的改动，这两套都不运行。对于这样的改动，CI 运行 ruff 和文档的测试（包括其中的示例），并构建网站。

发布时，CI 在每个平台上构建并测试各个 wheel。

带覆盖率的六份测试所用的时间大致相同。`tests/parts.py` 根据 `tests/durations.json` 中的秒数，把测试文件分到各份中，文档的示例则逐个分配。新文件按 10 s 计算，直到更新这个表。`tests/parts.py` 可以用 CI 各份测试保存的 junit 报告更新它。`MDAPY_TEST_PART=k/n` 运行 n 份中的第 k 份。

### 在本机运行全部测试需要什么 { #what-a-complete-run-needs }

`pip install -e ".[dev]"` 安装普通的 `pytest` 所需的一切：MDAPY 和它必需的包、测试工具和 [ASE](https://ase-lib.org)。如果一个测试还需要别的东西，而它没有安装，就跳过这个测试，所以这样运行 在任何机器上都能通过。`pytest -rs` 列出跳过的测试和原因。要运行全部测试，请安装下面的包：

```bash
pip install -e ".[dev]"
pip install ovito==3.18.0 freud-analysis==3.6.1 phonopy==4.8.6 phono3py==4.8.2 \
    symfc==1.7.3 dscribe==2.1.2 quests==2026.2.22 pymatgen-core networkx \
    torch torchnep pymirap==1.2.0 dftd3==1.7.0 dynasor==2.5
```

| 包 | 用它测试的内容 |
|---|---|
| [OVITO](https://www.ovito.org) | 结构分析、颜色和图片，对照 OVITO |
| [abTEM](https://abtem.github.io/doc) | 电子显微术，对照 abTEM；`pip install abtem==1.1.0` 会一并装上 ASE |
| [freud](https://freud.readthedocs.io) | 分析和转换，对照 freud |
| [phonopy](https://phonopy.github.io/phonopy) | 声子及其文件，对照 phonopy；phonopy 的依赖 symfc 用于拟合力常数，对照 symfc |
| [phono3py](https://phonopy.github.io/phono3py) | 热导率，对照 phono3py；需与 phonopy 和 symfc 一起安装，因为更新的 phono3py 会升级它们 |
| [DScribe](https://singroup.github.io/dscribe) | SOAP 描述符，对照 DScribe |
| [QUESTS](https://github.com/dskoda/quests) | QUESTS 的描述符、熵和信息增益，对照 QUESTS |
| [pymatgen](https://pymatgen.org) | 与 pymatgen 互相转换 |
| [NetworkX](https://networkx.org) | 环，对照暴力搜索 |
| [SciPy](https://scipy.org)，随 ASE 安装 | 样条和曲线拟合，对照 SciPy |
| [torchnep](https://github.com/mushroomfire/torchnep)，配 [PyTorch](https://pytorch.org) | 训练和预测的文件 |
| [pymirap](https://github.com/mushroomfire/mirap)，配 PyTorch | MIRAP，对照 mirap 自带的求值代码 |
| [dftd3](https://dftd3.readthedocs.io)，s-dftd3 的 Python 包 | DFT-D3，对照 s-dftd3 |
| [dynasor](https://dynasor.materialsmodeling.org) | 动态结构因子和流，对照 dynasor；不在 CI 中 |

请从源代码构建 [LAMMPS](https://www.lammps.org) stable_30Sep2026，并用构建得到的 wheel 安装它的 Python 模块：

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
| `SHOCK` | 作活塞运动的壁面、Hugoniostat 和多尺度冲击技术 |
| `SPIN` | 磁矩动力学 |
| `MC` | 原子交换蒙特卡洛，对照 `fix atom/swap` |
| `VORONOI` | Voronoi 分析 |
| `DIFFRACTION` | 粉末衍射，对照 `compute xrd` |
| `PHONON` | 动力学矩阵 |
| CPU 上的 `KOKKOS` | 退出时关闭 Kokkos；面向 GPU 的构建跳过此测试 |

其余的测试需要别的程序或特定的机器：

| 需要 | 用它测试的内容 |
|---|---|
| `PATH` 上的 [Atomsk](https://atomsk.univ-lille.fr) Beta 0.13.1 | 结构构建函数，对照 Atomsk |
| `PATH` 上的 [FFmpeg](https://ffmpeg.org) | 视频 |
| 一块 GPU | GPU 上的图片；光线追踪需要带光线追踪单元的 GPU |
| `render_vulkan.comp` 中指明的 shaderc 版本的 `glslc` | Linux 上编译好的着色器 |
| `render_d3d12.hlsl` 中指明的 Windows SDK 的 `dxc` | Windows 上编译好的着色器 |
| [torchnep](https://github.com/mushroomfire/torchnep) 的测试数据，位于本仓库旁或 `MDAPY_TORCHNEP_DATA` 处 | NEP，对照参考值 |
| 带 MPI 和 `REPLICA` 包构建的 LAMMPS，由 `MDAPY_LAMMPS_NEB` 启动，其中 `{n}` 为进程数，如 `mpirun -np {n} /path/to/lmp` | 微动弹性带，对照 LAMMPS 的 `neb`（它让每个像点在各自的分区中运行） |
| FEFF8L，由 [feff85exafs](https://github.com/xraypy/feff85exafs) 构建，并用 `MDAPY_FEFF8L` 指明其脚本 `feff8l.sh` | EXAFS，与 FEFF8L 对比 |
| Python 3.14 | zstd 压缩的文件 |
| 德语或法语 locale | 在以逗号作小数点的 locale 下的数字 |
| 带 DFT 的 GPU 部分（由 `cuda12/` 构建的 `mdapy_cuda12._dft`）、已安装 NVIDIA 的 cuBLAS、cuFFT 和 cuSOLVER（测试用它们与 MDAPY 的计算内核比较）和一块 NVIDIA GPU；或用 ROCm 从 `rocm6/` 构建的 `mdapy_rocm6._dft` 和一块 AMD GPU（见[下文](#the-gpu-part)） | 平面波 DFT |
| `pylibxc`，即 [libxc](https://libxc.gitlab.io) 的 Python 模块，CPU 构建 | DFT 的泛函，对照 libxc |
| 一次网络访问 | [Quantum ESPRESSO](https://pseudopotentials.quantum-espresso.org) 库、[GBRV](https://www.physics.rutgers.edu/gbrv/) 和 [BLPS](https://github.com/PrincetonUniversity/BLPSLibrary) 的赝势文件，DFT 读取的每种类型各一个，对照文件自身的数值；`tests/dft/public.py` 把这些文件下载到文件夹 `MDAPY_TEST_CACHE`（默认 `~/.cache/mdapy/tests`） |
| `PATH` 上的 [Quantum ESPRESSO](https://www.quantum-espresso.org) 7.6 的 `pw.x`，以及文件夹 `MDAPY_PSEUDO_DIR` 中的 [PseudoDojo](http://www.pseudo-dojo.org) 模守恒赝势（PBE，standard），其子文件夹 `pslibrary` 中由 [pslibrary](https://github.com/dalcorso/pslibrary) 1.0.0 的 `us_ps_high.job` 和 `paw_ps_high.job` 用 `ld1.x` 生成的 Al、Si、Fe 和 Ni 的超软和 PAW 文件，以及子文件夹 `sssp` 中的 [SSSP](https://www.materialscloud.org/discover/sssp) 1.3 precision 文件 | DFT 对照 Quantum ESPRESSO（用相同输入运行）；如果用 `MDAPY_REFERENCE_CACHE` 指定文件夹，运行结果就保存在那里，输入、赝势和程序相同时直接读回 |
| [mpi4py](https://mpi4py.readthedocs.io) 及 `mpirun` | 多个进程分担一个构型 k 点的 DFT |

## 编译代码 { #compiled-code }

- MDAPY 使用 C++20。所有编译代码都放在一个扩展模块 `mdapy._core` 中，每个领域从 `src/cpp/bindings/` 注册一个子模块。[GPU 部分](#the-gpu-part)是单独的包。
- 新代码在能让写法更清楚的地方使用 C++20 的特性：带长度的指针用 `std::span`，选项结构体用指定初始化，圆周率用 `std::numbers::pi`，用概念（concept）代替 `enable_if`。旧代码在因为别的原因修改时再改。不使用模块、协程和 C++23 的特性，因为并非所有编译器都支持。
- 计算内核从不自己创建线程，也不使用 OpenMP。它们调用 `mdapy::parallel_for` 或 `mdapy::parallel_reduce`。
- 从 Python 调用的计算内核通过 `mdapy::bindings::run_released` 运行，它释放 GIL，并支持 `progress` 和 `cancel`。
- 代码用 `-Wall -Wextra -Wpedantic -Wshadow` 编译时不能有警告。除 Windows 以外，CI 把警告当作错误。
- CI 还在 AddressSanitizer 和 UndefinedBehaviorSanitizer 下运行测试。有些模拟为了得到结果的统计而需要很长时间，它们标记为 `long_dynamics`，在那里跳过，所以必须有短的测试用到同样的计算内核。
- `tests/cpp/thread_checks.cpp` 不通过 Python 检查线程池和并行计算内核，CI 在 ThreadSanitizer 下运行它。请为每个新的并行计算内核在那里加一项检查。

### GPU 部分 { #the-gpu-part }

GPU 部分是单独的包，由同一份源代码构建：`mdapy-cuda12` 用 CUDA 工具包从 `cuda12/` 构建，`mdapy-rocm6` 用 ROCm 6 从 `rocm6/` 构建。每个包有两个模块：`_cuda`（或 `_hip`）用于势函数和分子动力学，`_dft` 用于平面波 DFT。测试时，请只为一种 GPU 架构构建，这比为该包 `pyproject.toml` 中列出的所有架构构建更快：

```bash
pip install ./cuda12 -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=86 -Ccmake.define.MDAPY_WERROR=ON
pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-cusolver-cu12   # kernels="vendor" 时 _dft 加载的库
pip install ./rocm6 -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a -Ccmake.define.MDAPY_WERROR=ON
```

**构建 `_dft`** 需要头文件和库的名称（soname）。用 CUDA 时，它们来自工具包中 cuBLAS、cuFFT、cuSOLVER、cuSPARSE 和 nvJitLink 的开发文件（`libcublas-dev-12-9` 等）；用 ROCm 时，来自 hipBLAS、hipFFT 和 hipSOLVER。两个包默认都构建 DFT。`-Ccmake.define.MDAPY_DFT=OFF` 不构建它，这样其余部分构建得更快。

**运行时的库：**

- 用 CUDA 时，两个模块都静态链接 CUDA 运行时，不链接其他 CUDA 库。因此，分子动力学只需要驱动。第一次使用 `kernels="vendor"` 时，`src/dft/core/vendor.h` 加载 cuBLAS、cuFFT 和 cuSOLVER，以及 cuBLASLt、cuSPARSE 和 nvJitLink。它先在文件夹 `nvidia/<library>/lib` 中查找，NVIDIA 的包把库安装在那里；然后按系统的方式查找；最后在 CUDA 工具包的文件夹中查找。wheel 中不包含这些库。
- 用 ROCm 时，两个模块都链接机器上的 HIP 运行时。`_dft` 以同样的方式加载 hipBLAS、hipFFT 和 hipSOLVER，在 `LD_LIBRARY_PATH` 的文件夹、`$ROCM_PATH/lib` 或 `/opt/rocm/lib` 中查找。

**把 DFT 放进 MDAPY 本身：** `-Ccmake.define.MDAPY_DFT=ON` 与 `MDAPY_CUDA=ON` 或 `MDAPY_HIP=ON` 一起使用时，把它构建为 `mdapy._dft`。

MDAPY 从它的计算器所用的同一个 GPU 部分中取得 `_dft`（`src/mdapy/calculators/_dft/loader.py`，基于 `_gpu.py`）。DFT 的测试以同样的方式加载它（`tests/dft/gpu.py`），没有它时跳过。

## 代码风格 { #style }

- `ruff check .` 和 `ruff format --check .` 必须通过。
- 类的私有名称以两个下划线开头，例如 `self.__table`，这样外部不会无意中用到它们。MDAPY 的其他模块使用的名称，以及由子类覆盖的方法，以一个下划线开头。它们是 MDAPY 内部的，但不是类私有的。模块的私有函数和常量也以一个下划线开头。
- 不可变的对象（`System`、`Box`、`Topology`）不接受新的属性，`copy.copy` 和 `copy.deepcopy` 返回对象本身。
- 提交信息用简短的英文句子说明改动。

<!-- translated from b5a2d68056cd -->
