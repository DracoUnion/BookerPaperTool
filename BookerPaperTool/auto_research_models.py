from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, field_validator


# ═════════════════════════════════════════════════════════════════════
# 基础结果模型
# ═════════════════════════════════════════════════════════════════════


class StageResult(BaseModel):
    """单个阶段执行结果的基类。"""
    stage: str = Field("", description="阶段名称（由编排器/agent 填充，LLM 输出可省略）")
    status: str = Field("done", description="执行状态：done/failed/skipped")
    artifacts: List[str] = Field(default_factory=list, description="产出文件相对路径")
    error: str = Field("", description="错误信息，成功时为空")
    decision: str = Field("proceed", description="流转决策：proceed/pivot/iterate/abort")


# ═════════════════════════════════════════════════════════════════════
# 文献检索模型（真实 API 返回，非 LLM 生成）
# ═════════════════════════════════════════════════════════════════════


class Citation(BaseModel):
    """一条真实文献引用记录（仅来自检索工具的返回）"""
    source_id: str = Field(..., description="来源ID，如 arXiv ID 或 S2 paperId")
    title: str = Field(..., description="论文标题")
    authors: List[str] = Field(default_factory=list, description="作者列表")
    year: Optional[int] = Field(None, description="发表年份")
    venue: str = Field("", description="发表刊物/会议")
    url: str = Field("", description="原文链接")
    doi: str = Field("", description="DOI")
    abstract: str = Field("", description="摘要")
    categories: List[str] = Field(default_factory=list, description="论文分类")
    verified: bool = Field(True, description="是否为检索工具返回的真实元数据")


class PaperSearchResult(BaseModel):
    """文献检索结果"""
    query: str = Field(..., description="检索词")
    papers: List[Citation] = Field(default_factory=list, description="检索到的论文列表")


class CitationValidation(BaseModel):
    """LaTeX 引用 vs bibtex 校验结果"""
    valid: bool = Field(..., description="是否所有引用都有对应条目")
    missing_citations: List[str] = Field(default_factory=list, description="LaTeX 引用但 bibtex 缺失的 key")
    unused_citations: List[str] = Field(default_factory=list, description="bibtex 存在但未被引用的 key")
    issues: List[str] = Field(default_factory=list, description="其他问题")


# ═════════════════════════════════════════════════════════════════════
# Phase A: 研究界定 (Stage 1-2)
# ═════════════════════════════════════════════════════════════════════


class TopicInitOutput(StageResult):
    """Stage 1: TOPIC_INIT 研究题目初始化。"""
    topic: str = Field(..., description="研究题目")
    scope: str = Field("", description="研究范围")
    smart_goal: str = Field("", description="SMART 研究目标")
    constraints: List[str] = Field(default_factory=list, description="约束条件")
    success_criteria: List[str] = Field(default_factory=list, description="成功标准")


class ProblemDecomposeOutput(StageResult):
    """Stage 2: PROBLEM_DECOMPOSE 研究问题分解。"""
    sub_questions: List[str] = Field(default_factory=list, description="子问题列表")
    variables: List[str] = Field(default_factory=list, description="关键变量")
    priority_ranking: List[str] = Field(default_factory=list, description="优先级排序")
    risks: List[str] = Field(default_factory=list, description="已知风险")


# ═════════════════════════════════════════════════════════════════════
# Phase B: 文献发现 (Stage 3-6)
# ═════════════════════════════════════════════════════════════════════


class SearchStrategyOutput(StageResult):
    """Stage 3: SEARCH_STRATEGY 文献搜索策略。"""
    search_plan_yaml: str = Field("", description="检索计划 YAML 文本")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="数据源列表")


class LiteratureCollectOutput(StageResult):
    """Stage 4: LITERATURE_COLLECT 文献收集。"""
    candidates: List[Dict[str, Any]] = Field(default_factory=list, description="候选论文列表")


class LiteratureScreenOutput(StageResult):
    """Stage 5: LITERATURE_SCREEN 文献筛选。"""
    shortlist: List[Dict[str, Any]] = Field(default_factory=list, description="筛选后的短名单")


class KnowledgeExtractOutput(StageResult):
    """Stage 6: KNOWLEDGE_EXTRACT 知识提取。"""
    cards: List[Dict[str, Any]] = Field(default_factory=list, description="结构化知识卡")


# ═════════════════════════════════════════════════════════════════════
# Phase C: 知识合成 (Stage 7-8)
# ═════════════════════════════════════════════════════════════════════


class SynthesisOutput(StageResult):
    """Stage 7: SYNTHESIS 知识合成与研究空白。"""
    clusters: List[Dict[str, Any]] = Field(default_factory=list, description="主题聚类")
    gaps: List[str] = Field(default_factory=list, description="研究空白")


class HypothesisGenOutput(StageResult):
    """Stage 8: HYPOTHESIS_GEN 假设生成。"""
    hypotheses: List[Dict[str, Any]] = Field(default_factory=list, description="可证伪假设列表")


# ═════════════════════════════════════════════════════════════════════
# Phase D: 实验设计 (Stage 9-11)
# ═════════════════════════════════════════════════════════════════════


class ExperimentDesignOutput(StageResult):
    """Stage 9: EXPERIMENT_DESIGN 实验设计。"""
    objectives: List[str] = Field(default_factory=list, description="实验目标")
    datasets: List[str] = Field(default_factory=list, description="数据集")
    baselines: List[str] = Field(default_factory=list, description="基线方法")
    proposed_methods: List[str] = Field(default_factory=list, description="拟议方法")
    metrics: List[str] = Field(default_factory=list, description="评估指标")
    risks: List[str] = Field(default_factory=list, description="风险")
    compute_budget: str = Field("", description="计算预算")


class CodeGenerationOutput(StageResult):
    """Stage 10: CODE_GENERATION 实验代码生成。"""
    files: Dict[str, str] = Field(default_factory=dict, description="文件名 -> 代码内容")
    main_file: str = Field("", description="入口文件名")
    metric_key: str = Field("", description="主指标键名")


class ResourcePlanningOutput(StageResult):
    """Stage 11: RESOURCE_PLANNING 资源规划。"""
    tasks: List[Dict[str, Any]] = Field(default_factory=list, description="任务列表")
    total_gpu_budget: str = Field("", description="GPU 预算")
    generated: str = Field("", description="生成时间")


# ═════════════════════════════════════════════════════════════════════
# Phase E: 实验执行 (Stage 12-13)
# ═════════════════════════════════════════════════════════════════════


class ExperimentRunOutput(StageResult):
    """Stage 12: EXPERIMENT_RUN 实验运行。"""
    stdout: str = Field("", description="标准输出")
    stderr: str = Field("", description="标准错误")
    metrics: Dict[str, Any] = Field(default_factory=dict, description="实验指标")
    returncode: int = Field(0, description="退出码")


class IterativeRefineOutput(StageResult):
    """Stage 13: ITERATIVE_REFINE 迭代改进。"""
    files: Dict[str, str] = Field(default_factory=dict, description="改进后的代码文件")
    run_summaries: List[Dict[str, Any]] = Field(default_factory=list, description="运行摘要")


# ═════════════════════════════════════════════════════════════════════
# Phase F: 分析决策 (Stage 14-15)
# ═════════════════════════════════════════════════════════════════════


class ResultAnalysisOutput(StageResult):
    """Stage 14: RESULT_ANALYSIS 结果分析。"""
    metrics_summary: Dict[str, Any] = Field(default_factory=dict, description="指标摘要")
    comparative_findings: List[str] = Field(default_factory=list, description="对比发现")
    statistical_checks: List[str] = Field(default_factory=list, description="统计检验")
    limitations: List[str] = Field(default_factory=list, description="局限")
    conclusion: str = Field("", description="结论")


class ResearchDecisionOutput(StageResult):
    """Stage 15: RESEARCH_DECISION 研究决策 (PROCEED / PIVOT / ITERATE)。"""
    decision: str = Field("proceed", description="决策：PROCEED/PIVOT/ITERATE")
    justification: str = Field("", description="决策理由")
    evidence: str = Field("", description="支撑证据")
    next_actions: List[str] = Field(default_factory=list, description="后续动作")

    @field_validator('decision')
    @classmethod
    def _norm_decision(cls, v: str) -> str:
        """归一 decision 为小写，兼容 LLM 输出的大写 PROCEED/PIVOT/ITERATE。"""
        return (v or 'proceed').strip().lower()


# ═════════════════════════════════════════════════════════════════════
# Phase G: 论文写作 (Stage 16-19)
# ═════════════════════════════════════════════════════════════════════


class PaperOutlineOutput(StageResult):
    """Stage 16: PAPER_OUTLINE 论文大纲。"""
    title: str = Field("", description="论文标题")
    outline_md: str = Field("", description="Markdown 大纲")
    sections: List[Dict[str, str]] = Field(default_factory=list, description="章节列表")


class PaperDraftInput(BaseModel):
    """Stage 17: PAPER_DRAFT 论文草稿输入。"""
    outline: str = Field(..., description="论文大纲")
    results: str = Field("", description="实验结果文本")
    citations: str = Field("", description="相关文献文本")
    topic_constraint: str = Field("", description="题目约束")
    min_words: int = Field(5000, description="全文主体最小词数")
    max_words: int = Field(6500, description="全文主体最大词数")
    abstract_min: int = Field(150, description="摘要最小词数")
    abstract_max: int = Field(250, description="摘要最大词数")
    intro_min: int = Field(800, description="引言最小词数")
    intro_max: int = Field(1000, description="引言最大词数")
    related_min: int = Field(600, description="相关工作最小词数")
    related_max: int = Field(800, description="相关工作最大词数")
    method_min: int = Field(1000, description="方法最小词数")
    method_max: int = Field(1500, description="方法最大词数")
    experiment_min: int = Field(800, description="实验最小词数")
    experiment_max: int = Field(1200, description="实验最大词数")
    results_min: int = Field(600, description="结果最小词数")
    results_max: int = Field(800, description="结果最大词数")
    discussion_min: int = Field(400, description="讨论最小词数")
    discussion_max: int = Field(600, description="讨论最大词数")
    limitations_min: int = Field(200, description="局限最小词数")
    limitations_max: int = Field(300, description="局限最大词数")
    conclusion_min: int = Field(200, description="结论最小词数")
    conclusion_max: int = Field(300, description="结论最大词数")


class PaperDraftOutput(StageResult):
    """Stage 17: PAPER_DRAFT 论文草稿输出。"""
    title: str = Field("", description="论文标题")
    abstract: str = Field("", description="摘要")
    sections: List[Dict[str, str]] = Field(default_factory=list, description="章节列表")
    full_md: str = Field("", description="完整 Markdown 全文")
    word_count: int = Field(0, description="全文字数")


class PeerReviewOutput(StageResult):
    """Stage 18: PEER_REVIEW 同行评审。"""
    reviewer_a: str = Field("", description="审稿人 A 意见")
    reviewer_b: str = Field("", description="审稿人 B 意见")
    strengths: List[str] = Field(default_factory=list, description="优点")
    weaknesses: List[str] = Field(default_factory=list, description="缺点")
    actionable_revisions: List[str] = Field(default_factory=list, description="可执行修订")


class PaperRevisionOutput(StageResult):
    """Stage 19: PAPER_REVISION 论文修订。"""
    revised_md: str = Field("", description="修订后的 Markdown 全文")
    changes: List[str] = Field(default_factory=list, description="修改说明")


# ═════════════════════════════════════════════════════════════════════
# Phase H: 最终交付 (Stage 20-23)
# ═════════════════════════════════════════════════════════════════════


class QualityGateOutput(StageResult):
    """Stage 20: QUALITY_GATE 质量门。"""
    score_1_to_10: float = Field(0.0, description="1-10 质量评分")
    strengths: List[str] = Field(default_factory=list, description="优点")
    weaknesses: List[str] = Field(default_factory=list, description="缺点")
    required_actions: List[str] = Field(default_factory=list, description="所需行动")


class KnowledgeArchiveOutput(StageResult):
    """Stage 21: KNOWLEDGE_ARCHIVE 知识存档。"""
    lessons: List[str] = Field(default_factory=list, description="经验教训")
    reproducibility_notes: str = Field("", description="可复现性说明")
    future_work: str = Field("", description="未来工作")


class ExportPublishOutput(StageResult):
    """Stage 22: EXPORT_PUBLISH 导出发布。"""
    paper_tex: str = Field("", description="LaTeX 源码（LLM 生成，含 \\cite 引用）")
    references_bib: str = Field("", description="BibTeX 参考文献内容（LLM 生成）")
    paper_md_path: str = Field("", description="Markdown 路径")
    paper_tex_path: str = Field("", description="LaTeX 路径")
    bib_path: str = Field("", description="BibTeX 路径")
    deliverables_dir: str = Field("", description="交付包目录")
    manifest: Dict[str, Any] = Field(default_factory=dict, description="交付清单")


class CitationsAlignedOutput(StageResult):
    """引文对齐结果：正文 \\cite 重写到真实参考文献 key。"""
    aligned_tex: str = Field("", description="对齐 \\cite 到真实 key 后的 LaTeX 全文")
    mapping: Dict[str, str] = Field(default_factory=dict, description="原key -> 真实key 映射")
    dropped: List[str] = Field(default_factory=list, description="无真实对应、被删除的 key")


class CitationVerifyOutput(StageResult):
    """Stage 23: CITATION_VERIFY 引用验证。"""
    verified_citations: List[str] = Field(default_factory=list, description="验证通过的引用")
    removed_citations: List[str] = Field(default_factory=list, description="被剔除的引用")
    verification_report: str = Field("", description="验证报告")


# ═════════════════════════════════════════════════════════════════════
# 流水线状态
# ═════════════════════════════════════════════════════════════════════


class PipelineStateClaw(BaseModel):
    """23 阶段流水线持久化状态。"""
    project_id: str = Field(..., description="项目 ID")
    stage: str = Field("1", description="当前阶段编号")
    artifacts: List[str] = Field(default_factory=list, description="已产出产物")
    citations: List[str] = Field(default_factory=list, description="已确认引用")
    results: List[str] = Field(default_factory=list, description="已确认实验结果")
    decision_history: List[Dict[str, Any]] = Field(default_factory=list, description="PIVOT/REFINE 决策历史")
    pivot_count: int = Field(0, description="已发生 PIVOT 次数")
    quality_score: Optional[float] = Field(None, description="质量门评分")
    next_action: str = Field("", description="下一步动作")
    outline: str = Field("", description="论文大纲文本")
    results_text: str = Field("", description="实验结果文本")
    citations_text: str = Field("", description="文献文本")
