# MultiModel · 本地文献与图像管理助手

用中文或英文提问，在本地 PDF 中找到相关论文、页码和原文片段。也可以按自定主题归档论文，或用一句描述检索照片。项目使用 Python 命令行，模型在本机推理，无需 API 密钥。下载好模型后可离线运行。

[快速开始](#快速开始) · [命令说明](#命令说明) · [演示报告](#演示报告) · [实现原理](#实现原理) · [测试与限制](#测试与限制)

## 快速开始

推荐使用 Python 3.10–3.12 和至少 8 GB 内存。支持 CPU，有可用的 NVIDIA CUDA 环境时自动使用 GPU。请从仓库根目录运行以下命令。

### 1. 安装依赖

```bash
git clone https://github.com/WhiteCai2022/MultiModel.git
cd MultiModel
python -m venv .venv
```

Windows 用户可在 PowerShell 中激活虚拟环境。

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS 和 Linux 用户可在终端中激活虚拟环境。

```bash
source .venv/bin/activate
```

随后安装依赖。如果 PowerShell 限制激活脚本，可以把下文的 `python` 直接替换成 `.\.venv\Scripts\python.exe`。

```bash
python -m pip install -r requirements.txt
python main.py --help
```

### 2. 准备样本并建立索引

已有文件时，可以跳过第一条命令，直接把后两条命令中的目录换成本地路径。首次导入某类文件时会自动下载对应模型，两个模型及分词文件共约 2.03 GB。请预留足够磁盘空间。

```bash
python scripts/prepare_data.py
python main.py index_papers data/papers --verbose
python main.py index_images data/images --verbose
```

默认示例包含 8 篇论文和完整的 128 张 COCO128 图片。要复现下方报告，运行 `python scripts/prepare_data.py --papers 50` 后再次执行 `index_papers`。脚本按附录链接从 arXiv 下载论文，间隔请求并复用已下载文件。`--papers 0` 只准备图片，`--no-images` 只准备论文，`--output` 可指定样本根目录。

### 3. 试一次检索

```bash
python main.py search_paper "Transformer 的核心架构是什么？" -k 3 --html data/reports/papers.html
python main.py search_image "草原上的野生动物" -k 6 --html data/reports/images.html
```

终端直接显示结果。打开生成的 HTML 可以查看缩略图、点击原图，或跳转至 PDF 对应页。HTML 内含本机文件链接，分享结果时建议使用截图。

## 命令说明

| 命令 | 输入 | 结果 |
| --- | --- | --- |
| `index_papers` | PDF 目录 | 递归提取文字，按页分段并建立索引 |
| `index_images` | 图片目录 | 递归处理 JPG、PNG、WebP、BMP、TIFF、GIF 等图片 |
| `search_paper` | 问题或描述 | 按论文排序，给出分数、文件路径、命中页与原文 |
| `search_image` | 场景描述 | 按图文相似度返回图片路径 |
| `add_paper` | 单个 PDF 与主题 | 判断主题，移动至主题子目录并建立索引 |
| `organize_papers` | 目录与主题 | 扫描全部 PDF，逐篇归档并同步索引 |

### 检索与文件列表

默认返回 5 个文件，使用 `-k` 或 `--top-k` 调整数量。`--files-only` 每行只输出一个文件路径。与 `--json` 合用时得到路径数组。不同检索任务的分数不可直接比较，分数也不表示正确率。

```bash
python main.py search_paper "如何让智能体从游戏画面学习玩 Atari？" -k 1
python main.py search_paper "machine translation with self-attention" --files-only -k 3
python main.py search_image "一匹在草地上低头吃草的斑马" --json -k 2
python main.py search_image "a person skiing on snow" --files-only
```

### 单篇分类与批量整理

**不带 `--dry-run` 时会移动源文件。** 推荐先在副本上预览。下面准备 6 篇样本文献用于整理，单独使用演示数据库，以免影响主库。

```bash
python scripts/prepare_data.py --papers 6 --no-images --output data/example
python main.py add_paper "data/example/papers/Attention Is All You Need.pdf" --topics "CV,NLP,RL" --db .multimodel/demo.sqlite3
python main.py organize_papers data/example/papers --topics "CV,NLP,RL" --dry-run --db .multimodel/demo.sqlite3
python main.py organize_papers data/example/papers --topics "CV,NLP,RL" --db .multimodel/demo.sqlite3 --html data/reports/archive.html
python main.py search_paper "机器翻译中如何只使用注意力机制？" --files-only -k 2 --db .multimodel/demo.sqlite3
```

- 主题以英文或中文逗号分隔。可以改为 `"计算机视觉,自然语言处理,强化学习,多模态,生成模型,具身智能"`，也支持自定义主题。每篇只选择得分最高的一类。
- 单篇默认以文件所在目录为归档根目录。已位于主题目录内的单篇再次归档时会复用上一级目录。批量默认以输入目录为根。用 `--output data/sorted` 可另选根目录。
- 目标已有同名文件时自动追加 ` (1)`、` (2)` 等编号。已在正确位置的文件保持原位。归档完成后，使用同一个数据库可直接检索新路径。
- 对损坏、加密、无文字层的文件给出提示，保留原文件并继续处理其他文件。批量中有失败项时退出码为 1，已成功的项目保留。

### 模型和存储

所有子命令均可加 `--db 路径`、`--device auto|cpu|cuda` 和 `--json`。默认索引文件为 `.multimodel/index.sqlite3`，也可设置环境变量 `MM_DB`。需要离线使用时，可以提前下载两个模型。

```bash
python -m mmagent.weights
```

只需要论文或图片时，分别使用 `python -m mmagent.weights paper` 或 `python -m mmagent.weights image`。模型默认保存在仓库的 `models/` 下，`MM_MODELS` 可自定义保存目录。下载器固定模型版本并校验权重的 SHA-256。访问 Hugging Face 受限时，`HF_ENDPOINT` 可指定兼容的可信镜像。设置 `HF_HUB_OFFLINE=1` 可禁止自动下载模型。

## 演示报告

在 Windows、Python 3.12.4 和 RTX 3060 Laptop GPU 上，用作业附录的公开样本进行本地推理。以下为命令通过 `--html` 生成的真实结果页截图。分类使用副本，检索使用完整样本库。

| 验证内容 | 实测结果 |
| --- | --- |
| 论文导入 | 50 篇 PDF，1,672 页，提取 6,893 个可检索片段，失败 0 篇 |
| 图像导入 | [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) 全部 128 张 JPEG，失败 0 张，未读取标签 |
| 重复导入 | 跳过 50 篇论文与 128 张图片，无重复编码 |
| 单篇与批量归档 | 先单独归档 1 篇，再扫描包含它的 6 篇副本，最终 CV、NLP、RL 各 2 篇 |
| CPU 复测 | 使用同一份索引，Atari 问题首条为该论文第 2 页，吃草的斑马首张为 `000000000034.jpg` |

### 论文检索

查询“Transformer 的核心架构是什么？”，首条为 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 第 1 页。片段说明了只使用注意力机制的架构。随后两条分别讨论 Transformer 在目标检测、图像识别中的应用。

![Transformer 论文检索结果，含第 1 页摘要和其他论文的对应页](docs/papers.png)

### 以文搜图

查询“草原上的野生动物”，前三张分别为斑马、象群和低头吃草的斑马。图片文件名仅包含数字。第六张出现室内长颈鹿，说明模型有时能匹配主体，但会忽略场景限制。

![在 128 张图片中检索草原野生动物的前六个结果](docs/images.png)

### 论文归档

`add_paper` 将 Transformer 论文放入 `NLP/`。随后 `organize_papers` 把 ResNet 和 YOLO 归到 `CV/`，BERT 归到 `NLP/`，Atari 和 PPO 归到 `RL/`。再次检索能定位到移动后的文件。这里展示的是 6 篇样本的分类结果，未对全库标注或统计分类准确率。

![实际归档后的三个主题目录及六篇论文](docs/archive.png)

## 实现原理

1. **PDF 解析**。`mmagent/papers.py` 使用 PyMuPDF 提取文字层，清理页码、邮箱和目录点线，按句子与单词边界切分相邻重叠的片段。片段不会跨页，页码从 1 开始。
2. **论文检索**。`mmagent/encoders.py` 通过 Transformers 加载 [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)。查询和原文分别使用 `query: ` 和 `passage: ` 前缀，忽略填充位置做均值池化，再归一化为 384 维向量。
3. **排序与存储**。`mmagent/library.py` 用 SQLite 保存路径、大小、修改时间、模型版本、页码、片段与向量。NumPy 点积计算余弦相似度。参考文献、密集数字表、过短片段等疑似噪声扣 0.06 分。论文得分取全篇最高分与前两个片段最高分的均值，兼顾局部命中和文章主题。每篇只返回最匹配的一段。重复建库复用未变文件的记录，检索会跳过已删除或发生变化的路径。
4. **主题分类**。`mmagent/organize.py` 优先提取开头的摘要，找不到时使用开篇文字。将其与候选主题做向量匹配。常用缩写会先扩充成主题描述，其他主题直接编码。无需训练分类器。
5. **图文检索**。使用 [SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-224) 编码图像和文本，输出同一空间中的 768 维向量。读取图片时按 EXIF 修正方向，转为 RGB，再由模型处理器缩放和归一化。只按图文余弦相似度排序。
6. **结果导出**。`main.py` 统一解析参数，`mmagent/report.py` 生成无需服务器的 HTML。结果页中的缩略图可离线查看，原文件链接仅在对应文件仍可访问时有效。

## 测试与限制

```bash
python -m unittest discover -s tests -v
```

16 项自动化测试使用临时 PDF、图片和 SQLite 数据库，向量由测试替身提供，无需下载模型。覆盖分页、重叠分段、异常文件、增量更新、去重、归档预览、重名保护、复制失败、非法主题名和 HTML 转义。上方演示另外使用真实模型完成。

- 扫描件需先做 OCR。文字层排版复杂时，原文片段可能含断词或公式噪声。
- 检索返回原文证据，分类仅在传入的主题中选择。主题过宽或互相重叠时建议检查预览。
- 当前使用精确向量扫描，适合个人资料库。外部改动文件后需重新导入。索引含本地绝对路径与原文片段，请妥善保存。
- 仓库只收录源码、测试和运行截图。公开样本通过 [数据准备脚本](scripts/prepare_data.py) 获取，原始论文、图片、权重、索引及本地结果页不提交。
