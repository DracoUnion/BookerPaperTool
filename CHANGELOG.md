# CHANGELOG

## 2026.12.28.0 (2026-12-28)

- `textbook` 子命令 Part 划分改造（TB-PART-CLUSTER-001）：部分（Part）划分从 LLM 聚类改为本地确定性聚类算法，章节（Chapter）划分保持不变。
  - 新增 `textbook_part_cluster.py`：3-gram 哈希（FeatureHasher）→ TF-IDF → SVD 降维（ARPACK 优先、TruncatedSVD 兜底）→ HDBSCAN（未安装时回退 AgglomerativeClustering）；未分配池 + 兜底分配（最近簇/二次聚类/强制归属/其他-交叉 part）保证每篇论文恰好出现一次；超大簇递归拆分保证 `--part-limit`；固定 seed 可复现。
  - `TextbookOrchestrator.step_cluster_papers()` 只调用本地 `PartClusterer`，删除 LLM 修复循环；校验失败抛 `PartClusterError`，不回退 LLM。
  - `_parts_check_problem()` 增加重复论文、空部分、part_limit 超限检测。
  - 缓存带元数据 `asset/parts_meta.yaml`（算法版本 + 论文集合 md5 + 参数）；旧 LLM 生成的 `parts.yaml` 自动失效重建。
  - 新增聚类报告 `asset/part_cluster_report.yaml`（参数、噪声去向、拆分计数、最终覆盖数）。
  - 新增参数：`--part-algo/--part-ngram/--part-hash-dim/--part-svd-dim/--part-min-cluster-size/--part-min-samples/--part-noise-threshold/--part-retries/--part-max-split-depth/--part-seed/--part-secondary-min/--part-title-max-chars/--part-name-llm`；`--check` 不再驱动 part 的 LLM 修复。
  - `TextbookAgent.cluster_papers()/fix_cluster()` 标记 deprecated（保留方法以免破坏外部导入），主流程不再调用；新增 `name_parts()`（仅 `--part-name-llm` 开启时命名，不参与分组）。
  - 新增测试 `tests/test_part_cluster.py`、`tests/test_orchestrator_part.py`；依赖新增 `scikit-learn`、`numpy`（`hdbscan` 可选）。

## 2026.10.29.0 (2026-10-29)

- 初始化 `BookerPaperTool` 项目，从 [BookerGptTool](https://github.com/DracoUnion/BookerGptTool) 拆分出论文与素材处理相关子命令。
- 迁移子命令：
  - `paper2textbook` → `textbook`（多篇论文到可溯源教科书）
  - `any2textbook` → `textbook-any`（多篇素材到可溯源教科书）
  - `paper2code` → `code`（从论文生成代码方案）
  - `auto-research` 保持不变（合规科研自动化流水线）
- 一并迁移共享模块：`openai.py`、`util.py`。
- 完整复制命令行通用参数（`-m/-k/-H/-r/-tm/-tp/-fp/-pp/-mt/--emb/-vm/-im/-ua/-st/-eb/-ct/-rt/-rr/-nt` 等）。
- 精简依赖到四个子命令实际所需的第三方库。