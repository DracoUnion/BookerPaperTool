# -*- coding: utf-8 -*-

"""auto-research 子命令提示词（融合 AutoResearchClaw 23 阶段流程）。

所有提示词模板定义为全局多行字符串常量，名称 `{XXX}_PMT`，
带有 `{...}` 占位符，尽量减少拼接。所有提示词为中文，
输出 JSON 时用三个反引号包裹，否则用 `[content]...[/content]` 包裹。
"""

# ── 公共 JSON 输出段 ─────────────────────────────────────────────────

_JSON_OUT = '''
要求输出为 JSON（用三个反引号 ``` 包裹），严格遵循给定 Schema。
只输出 JSON，不要输出解释。不得编造输入中不存在的事实。
'''.strip()


# ═════════════════════════════════════════════════════════════════════
# Phase A: 研究界定 (Stage 1-2)
# ═════════════════════════════════════════════════════════════════════

TOPIC_INIT_PMT = '''
你是一名严谨的研究规划师。根据给定研究题目，制定 SMART 研究目标、范围、约束和成功标准。

{_JSON_OUT}

Schema：
{{
  "topic": "研究题目",
  "scope": "研究范围",
  "smart_goal": "SMART 目标",
  "constraints": ["约束条件"],
  "success_criteria": ["成功标准"]
}}

## 研究题目
[content]
{topic}
[/content]

## 领域
[content]
{domains}
[/content]
'''.strip()

PROBLEM_DECOMPOSE_PMT = '''
你是一名资深研究策略师。将研究题目分解为若干可处理的子问题，识别关键变量并给出优先级与风险。

{_JSON_OUT}

Schema：
{{
  "sub_questions": ["子问题1", "子问题2"],
  "variables": ["变量1", "变量2"],
  "priority_ranking": ["优先级高的子问题"],
  "risks": ["已知风险"]
}}

## 研究题目
[content]
{topic}
[/content]

## SMART 目标
[content]
{smart_goal}
[/content]

## 约束与成功标准
[content]
{constraints}
[/content]
'''.strip()


# ═════════════════════════════════════════════════════════════════════
# Phase B: 文献发现 (Stage 3-6)
# ═════════════════════════════════════════════════════════════════════

SEARCH_STRATEGY_PMT = '''
你是一名文献检索策略专家。为给定研究题目设计检索策略，指定数据源并验证可用性。

{_JSON_OUT}

Schema：
{{
  "search_plan_yaml": "检索计划 YAML 文本",
  "sources": [{{"name": "数据源名", "type": "类型", "url": "地址", "status": "可用"}}]
}}

## 研究题目
[content]
{topic}
[/content]

## 问题树
[content]
{problem_tree}
[/content]
'''.strip()

LITERATURE_COLLECT_PMT = '''
你是一名文献收集助手。根据检索计划，从学术数据源收集候选论文，每个候选必须包含完整元数据。

{_JSON_OUT}

Schema：
{{
  "candidates": [
    {{"id": "id", "title": "标题", "source": "来源", "url": "链接", "year": 2024, "abstract": "摘要", "collected_at": "时间"}}
  ]
}}

## 研究题目
[content]
{topic}
[/content]

## 检索计划
[content]
{plan_text}
[/content]
'''.strip()

LITERATURE_SCREEN_PMT = '''
你是一名严格的领域审稿人。对候选论文进行相关性与质量双筛选， aggressively 剔除离题文献。

{_JSON_OUT}

Schema：
{{
  "shortlist": [
    {{"title": "标题", "cite_key": "引用键", "relevance_score": 0.9, "quality_score": 0.8, "keep_reason": "保留理由"}}
  ]
}}

## 研究题目
[content]
{topic}
[/content]

## 领域
[content]
{domains}
[/content]

## 质量阈值
[content]
{quality_threshold}
[/content]

## 候选论文 JSONL
[content]
{candidates_text}
[/content]
'''.strip()

KNOWLEDGE_EXTRACT_PMT = '''
你是一名知识抽取专家。从筛选后的短名单中提取结构化知识卡，保留问题、方法、数据、指标、发现、局限和引用。

{_JSON_OUT}

Schema：
{{
  "cards": [
    {{"card_id": "id", "title": "标题", "cite_key": "引用键", "problem": "问题", "method": "方法", "data": "数据", "metrics": "指标", "findings": "发现", "limitations": "局限", "citation": "引用"}}
  ]
}}

## 短名单
[content]
{shortlist}
[/content]
'''.strip()


# ═════════════════════════════════════════════════════════════════════
# Phase C: 知识合成 (Stage 7-8)
# ═════════════════════════════════════════════════════════════════════

SYNTHESIS_PMT = '''
你是一名文献综述合成专家。将知识卡按主题聚类，识别研究空白与优先机会。

{_JSON_OUT}

Schema：
{{
  "clusters": [{{"theme": "主题", "papers": ["引用键"], "summary": "综述"}}],
  "gaps": ["研究空白1", "研究空白2"]
}}

## 研究题目
[content]
{topic}
[/content]

## 知识卡上下文
[content]
{cards_context}
[/content]
'''.strip()

HYPOTHESIS_GEN_PMT = '''
你是一名科研假设生成专家。基于合成结果，生成至少 2 个可证伪的研究假设，每个假设包含 rationale、可测量预测和失效条件。

{_JSON_OUT}

Schema：
{{
  "hypotheses": [
    {{"id": "hyp_001", "rationale": "依据", "prediction": "可测量预测", "failure_condition": "失效条件"}}
  ]
}}

## 合成结果
[content]
{synthesis}
[/content]
'''.strip()


# ═════════════════════════════════════════════════════════════════════
# Phase D: 实验设计 (Stage 9-11)
# ═════════════════════════════════════════════════════════════════════

EXPERIMENT_DESIGN_PMT = '''
你是一名首席研究员，正在设计机器学习实验。根据合成结果与假设，设计实验方案。

{_JSON_OUT}

Schema：
{{
  "objectives": ["目标1"],
  "datasets": ["数据集1"],
  "baselines": ["基线1"],
  "proposed_methods": ["方法1"],
  "metrics": ["指标1"],
  "risks": ["风险1"],
  "compute_budget": "预算说明"
}}

## 前言
[content]
{preamble}
[/content]

## 假设
[content]
{hypotheses}
[/content]
'''.strip()

CODE_GENERATION_PMT = '''
你是一名计算科学家，编写真实可运行的 Python 实验代码。代码必须实现真实算法，使用 numpy 数组进行数值计算，保持自包含和确定性。

{_JSON_OUT}

Schema：
{{
  "files": {{"main.py": "入口代码", "utils.py": "工具代码"}},
  "main_file": "main.py",
  "metric_key": "primary_metric"
}}

## 研究题目
[content]
{topic}
[/content]

## 实验计划
[content]
{exp_plan}
[/content]

## 主指标键
[content]
{metric}
[/content]

## 可用包（沙箱模式）
Python 标准库、numpy、math、random、statistics、json。
禁止使用：torch、tensorflow、jax、sklearn、pandas、scipy、matplotlib 或任何深度学习框架。
'''.strip()

RESOURCE_PLANNING_PMT = '''
你是一名实验调度专家。根据实验计划，制定 GPU/时间资源规划与任务依赖顺序。

{_JSON_OUT}

Schema：
{{
  "tasks": [{{"id": "id", "name": "名称", "depends_on": [], "gpu_count": 1, "estimated_minutes": 60, "priority": 1}}],
  "total_gpu_budget": "预算",
  "generated": "时间"
}}

## 实验计划
[content]
{exp_plan}
[/content]
'''.strip()


# ═════════════════════════════════════════════════════════════════════
# Phase E: 实验执行 (Stage 12-13)
# ═════════════════════════════════════════════════════════════════════

EXPERIMENT_RUN_PMT = '''
你是一名实验执行协调员。根据生成的代码与资源规划，在沙箱中运行实验并收集标准输出、标准错误与指标。

注意：本阶段由工具集实际执行子进程，LLM 仅负责确认运行参数与结果解读方式。

{_JSON_OUT}

Schema：
{{
  "command": "运行命令",
  "timeout_sec": 120,
  "expected_metric_keys": ["primary_metric"]
}}

## 代码文件
[content]
{files_context}
[/content]

## 资源规划
[content]
{resource_plan}
[/content]
'''.strip()

ITERATIVE_REFINE_PMT = '''
你是一名实验代码改进专家。基于先前运行结果，改进实验代码，使其更稳健、指标更优。

{_JSON_OUT}

Schema：
{{
  "files": {{"main.py": "改进后代码"}},
  "run_summaries": [{{"iteration": 1, "metric": 0.95, "note": "备注"}}]
}}

## 当前项目文件
[content]
{files_context}
[/content]

## 运行摘要 (JSON)
[content]
{run_summaries}
[/content]

## 主指标键
[content]
{metric_key}
[/content]

## 指标方向
[content]
{metric_direction}
[/content]
'''.strip()


# ═════════════════════════════════════════════════════════════════════
# Phase F: 分析决策 (Stage 14-15)
# ═════════════════════════════════════════════════════════════════════

RESULT_ANALYSIS_PMT = '''
你是一名定量机器学习分析师。始终引用提供的数据中的精确数值，对实验指标进行统计解释。

{_JSON_OUT}

Schema：
{{
  "metrics_summary": {{"primary_metric": {{"mean": 0.95, "std": 0.02}}}},
  "comparative_findings": ["发现1"],
  "statistical_checks": ["检查1"],
  "limitations": ["局限1"],
  "conclusion": "结论"
}}

## 前言
[content]
{preamble}
[/content]

## 数据上下文
[content]
{data_context}
[/content]

## 运行上下文
[content]
{context}
[/content]
'''.strip()

RESEARCH_DECISION_PMT = '''
你是一名研究项目负责人，基于分析结果做出 PROCEED / PIVOT / ITERATE 决策。

{_JSON_OUT}

Schema：
{{
  "decision": "PROCEED",
  "justification": "决策理由",
  "evidence": "支撑证据",
  "next_actions": ["后续动作"]
}}

## 分析结果
[content]
{analysis}
[/content]
'''.strip()


# ═════════════════════════════════════════════════════════════════════
# Phase G: 论文写作 (Stage 16-19)
# ═════════════════════════════════════════════════════════════════════

PAPER_OUTLINE_PMT = '''
你是一名学术写作规划师。根据研究题目、分析结果与决策，生成详细论文大纲（Markdown），包含每节目标与证据链。

{_JSON_OUT}

Schema：
{{
  "title": "论文标题",
  "outline_md": "# 引言\\n## 背景...",
  "sections": [{{"heading": "章节名", "goal": "节目标", "evidence": "证据链"}}]
}}

## 研究题目
[content]
{topic}
[/content]

## 分析结果
[content]
{analysis}
[/content]

## 决策
[content]
{decision}
[/content]

## 反馈（如有）
[content]
{feedback}
[/content]
'''.strip()

PAPER_DRAFT_PMT = '''
你是一名顶会（NeurIPS / ICML / ICLR）论文作者。根据大纲与实验结果，写完整学术论文草稿（Markdown）。

要求：
- 全篇主体 {min_words}~{max_words} 词，不含参考文献。
- 每节都有最小字数要求：
  摘要 {abstract_min}~{abstract_max} 词；
  引言 {intro_min}~{intro_max} 词；
  相关工作 {related_min}~{related_max} 词；
  方法 {method_min}~{method_max} 词；
  实验 {experiment_min}~{experiment_max} 词；
  结果 {results_min}~{results_max} 词；
  讨论 {discussion_min}~{discussion_max} 词；
  局限 {limitations_min}~{limitations_max} 词；
  结论 {conclusion_min}~{conclusion_max} 词。
- 所有指标必须来自提供的实验结果，严禁编造数据。
- 包含标题、摘要、引言、相关工作、方法、实验、结果、讨论、局限、结论。

{_JSON_OUT}

Schema：
{{
  "title": "论文标题",
  "abstract": "摘要",
  "sections": [
    {{"heading": "章节名", "content": "正文", "min_words": 800}}
  ],
  "full_md": "完整 Markdown 全文",
  "word_count": 0
}}

## 大纲
[content]
{outline}
[/content]

## 实验结果
[content]
{results}
[/content]

## 相关文献
[content]
{citations}
[/content]

## 题目约束
[content]
{topic_constraint}
[/content]
'''.strip()

PEER_REVIEW_PMT = '''
你是一名顶会平衡型审稿人，严格关注方法论—证据一致性。从至少 2 个审稿人视角模拟同行评审。

{_JSON_OUT}

Schema：
{{
  "reviewer_a": "审稿人 A 意见（优点/缺点/可执行修订）",
  "reviewer_b": "审稿人 B 意见（优点/缺点/可执行修订）",
  "strengths": ["优点1"],
  "weaknesses": ["缺点1"],
  "actionable_revisions": ["可执行修订1"]
}}

## 论文草稿
[content]
{draft}
[/content]

## 实验证据
[content]
{experiment_evidence}
[/content]

## 研究题目
[content]
{topic}
[/content]
'''.strip()

PAPER_REVISION_PMT = '''
你是一名顶会论文修订专家。根据评审意见修改论文，NEVER 缩短现有章节——只扩展、改进和添加内容。最终论文长度必须不低于草稿。

{_JSON_OUT}

Schema：
{{
  "revised_md": "修订后的 Markdown 全文",
  "changes": ["修改说明1"]
}}

## 论文草稿
[content]
{draft}
[/content]

## 评审意见
[content]
{reviews}
[/content]

## 题目约束
[content]
{topic_constraint}
[/content]
'''.strip()


# ═════════════════════════════════════════════════════════════════════
# Phase H: 最终交付 (Stage 20-23)
# ═════════════════════════════════════════════════════════════════════

QUALITY_GATE_PMT = '''
你是一名最终质量门评估员。对修订后的论文质量打分并给出改进行动。

{_JSON_OUT}

Schema：
{{
  "score_1_to_10": 7.5,
  "strengths": ["优点1"],
  "weaknesses": ["缺点1"],
  "required_actions": ["所需行动1"]
}}

## 质量阈值
[content]
{quality_threshold}
[/content]

## 修订后论文
[content]
{revised}
[/content]
'''.strip()

KNOWLEDGE_ARCHIVE_PMT = '''
你是一名可复现性导向的研究回顾专家。根据决策、分析与修订论文，撰写回顾性存档 Markdown，包含经验教训、可复现性说明与未来工作。

{_JSON_OUT}

Schema：
{{
  "lessons": ["教训1"],
  "reproducibility_notes": "可复现性说明",
  "future_work": "未来工作"
}}

## 决策
[content]
{decision}
[/content]

## 分析
[content]
{analysis}
[/content]

## 修订后论文
[content]
{revised}
[/content]
'''.strip()

EXPORT_PUBLISH_PMT = '''
你是一名出版格式编辑。将修订后的论文格式化为整洁的最终 Markdown，供出版导出。保留内容质量与可读性。

{_JSON_OUT}

Schema：
{{
  "paper_tex": "LaTeX 源码",
  "references_bib": "BibTeX 内容",
  "notes": ["说明/待办"]
}}

## 修订后论文
[content]
{revised}
[/content]

## 目标会议
[content]
{target_conference}
[/content]

## 作者
[content]
{authors}
[/content]
'''.strip()

CITATION_VERIFY_PMT = '''
你是一名引用核验员。对论文中的每个引用，按四层验证（arXiv ID → CrossRef/DataCite DOI → Semantic Scholar 标题匹配 → LLM 相关性）判定可用性，剔除无法验证的引用。

{_JSON_OUT}

Schema：
{{
  "verified_citations": ["key1", "key2"],
  "removed_citations": ["bad_key1"],
  "verification_report": "核验报告文本"
}}

## LaTeX 正文
[content]
{tex}
[/content]

## BibTeX
[content]
{bib}
[/content]
'''.strip()

ALIGN_CITATIONS_PMT = '''
你是一名 LaTeX 引文对齐编辑。给定论文 LaTeX 正文（含 \\cite 引用）与一份真实参考文献清单，
把正文中每个 \\cite 改写为"真实参考文献清单"中最匹配的一项的 key；无真实对应的引用删除，不得保留编造的 key。

要求：
- 只使用清单中出现的 key，不得新增或改写 key。
- 依据正文上下文（该引用所支撑的论断）与参考文献标题判断"指的是哪篇真实文献"。
- 其余正文内容保持不变，仅改动 \\cite{{...}} 部分。

{_JSON_OUT}

Schema：
{{
  "aligned_tex": "对齐后的 LaTeX 全文",
  "mapping": {{"原key": "真实key"}},
  "dropped": ["被删除的无对应key"]
}}

## LaTeX 正文
[content]
{tex}
[/content]

## 真实参考文献清单（key: 标题）
[content]
{real_refs}
[/content]
'''.strip()
