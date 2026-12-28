# BookerPaperTool

BookerPaperTool 是一个基于 OpenAI 兼容 API 的命令行工具集，专注于论文与素材的智能处理，可生成可溯源教科书、技术方案代码、自动化科研流水线等。

本项目由 [BookerGptTool](https://github.com/DracoUnion/BookerGptTool) 拆分而来，聚焦论文/素材 → 教科书、论文 → 代码、科研自动化三类工作流。

## 安装

推荐使用 Python 3.8 或更高版本：

```bash
pip install git+https://github.com/DracoUnion/BookerPaperTool.git
```

也可以在源码目录中安装：

```bash
pip install .
```

安装后提供两个等价的命令：`paper-tool` 和 `BookerPaperTool`。

## 配置 API

工具通过 OpenAI 兼容接口访问大模型。至少需要设置 API Key：

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_CHAT_MODEL="gpt-4o-mini"
```

Windows PowerShell：

```powershell
$env:OPENAI_API_KEY = "sk-..."
$env:OPENAI_BASE_URL = "https://api.openai.com/v1"
$env:OPENAI_CHAT_MODEL = "gpt-4o-mini"
```

`OPENAI_BASE_URL` 可替换为其他 OpenAI 兼容服务的地址。

不要把 API Key 提交到 Git 仓库或写入公开脚本中。

## 基本用法

```bash
paper-tool -h
paper-tool --version
paper-tool <子命令> -h
```

通用参数应放在子命令之前，例如：

```bash
paper-tool --model gpt-4o-mini --retry 3 textbook paper.pdf
```

## 子命令

| 子命令 | 说明 |
| --- | --- |
| `textbook` | 多篇论文到可溯源教科书（原 paper2textbook） |
| `textbook-any` | 多篇素材到可溯源教科书（原 any2textbook） |
| `code` | 从论文生成代码方案（原 paper2code） |
| `auto-research` | 合规科研自动化流水线（文献→假设→实验→写作→投稿包） |

## textbook 的 Part 本地聚类（迁移说明）

自 TB-PART-CLUSTER-001 起，`textbook` 子命令的「部分（Part）」划分改为**本地聚类算法**
（`textbook_part_cluster.py`：3-gram 哈希 + TF-IDF + SVD + HDBSCAN/聚合聚类），
不再调用 LLM 做分组或修复分组；章节（Chapter）划分保持 LLM 流程不变。

- **旧缓存自动失效**：旧版 LLM 生成的 `asset/parts.yaml` 缺少 `parts_meta.yaml`
  元数据（或算法版本/论文集合/参数不匹配），首次运行会自动用本地算法重建，无需手动清理。
- **零遗漏保证**：每篇论文恰好归属一个部分；聚类报告写入
  `asset/part_cluster_report.yaml`（参数、噪声去向、拆分计数、最终覆盖数），可审计。
- **新参数**：`--part-algo`、`--part-ngram`、`--part-hash-dim`、`--part-svd-dim`、
  `--part-min-cluster-size`、`--part-min-samples`、`--part-noise-threshold`、
  `--part-retries`、`--part-max-split-depth`、`--part-seed` 等，详见
  `paper-tool textbook -h`；`--check` 不再驱动 part 的 LLM 修复。
- **可选命名**：`--part-name-llm` 开启时仅用 LLM 为各部分生成短名称（不改变分组），
  默认关闭（关闭时 part 划分路径零 LLM 调用）。
- 依赖：`scikit-learn`、`numpy`（必装）；`hdbscan` 可选（未安装时自动回退
  `AgglomerativeClustering`）。

## 开发

添加子命令遵循 `AGENTS.md` 中的约定：提示词、Pydantic 模型、智能体、编排器分层存放。

## 许可证

SATA