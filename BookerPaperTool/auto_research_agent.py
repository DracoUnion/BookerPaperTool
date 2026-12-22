# -*- coding: utf-8 -*-

"""auto-research 子命令智能体：封装每阶段 LLM 调用（含缓存读写）。

遵循 AGENTS.md【添加子命令】中智能体要求：
- 类名 AutoResearchAgent，保存到 auto_research_agent.py
- 接受命令行参数对象 args
- 每个大模型的调用实现为其中的一个方法
- 使用 util.render_prompt 渲染提示词，json_dump_model 将输入模型编程 JSON 字符串
- 使用 openai.call_llm_retry 调用大模型，传入 parse_output 回调解析内容
- parse_output 回调调用 util.ext_code_block 解析大模型输出，model_validate_json 转 Pydantic 模型
- 复用 auto_research_pmt 提示词和 auto_research_models Pydantic 模型
"""

import os
from os import path
from typing import Type

from pydantic import BaseModel

from .util import gen_objs_md5, read_yaml_model, write_yaml_model, ext_code_block
from .openai import OpenAIClient
from .auto_research_models import *  # noqa: F401, F403
from .auto_research_pmt import (  # noqa: F401, F403
    _JSON_OUT,
    TOPIC_INIT_PMT, PROBLEM_DECOMPOSE_PMT,
    SEARCH_STRATEGY_PMT, LITERATURE_COLLECT_PMT, LITERATURE_SCREEN_PMT, KNOWLEDGE_EXTRACT_PMT,
    SYNTHESIS_PMT, HYPOTHESIS_GEN_PMT,
    EXPERIMENT_DESIGN_PMT, CODE_GENERATION_PMT, RESOURCE_PLANNING_PMT,
    ITERATIVE_REFINE_PMT,
    RESULT_ANALYSIS_PMT, RESEARCH_DECISION_PMT,
    PAPER_OUTLINE_PMT, PAPER_DRAFT_PMT, PEER_REVIEW_PMT, PAPER_REVISION_PMT,
    QUALITY_GATE_PMT, KNOWLEDGE_ARCHIVE_PMT, EXPORT_PUBLISH_PMT, CITATION_VERIFY_PMT,
)

# 23 阶段序号 -> 阶段名映射（与 AutoResearchClaw 一致）
STAGE_NAMES = {
    1: "TOPIC_INIT", 2: "PROBLEM_DECOMPOSE",
    3: "SEARCH_STRATEGY", 4: "LITERATURE_COLLECT", 5: "LITERATURE_SCREEN", 6: "KNOWLEDGE_EXTRACT",
    7: "SYNTHESIS", 8: "HYPOTHESIS_GEN",
    9: "EXPERIMENT_DESIGN", 10: "CODE_GENERATION", 11: "RESOURCE_PLANNING",
    12: "EXPERIMENT_RUN", 13: "ITERATIVE_REFINE",
    14: "RESULT_ANALYSIS", 15: "RESEARCH_DECISION",
    16: "PAPER_OUTLINE", 17: "PAPER_DRAFT", 18: "PEER_REVIEW", 19: "PAPER_REVISION",
    20: "QUALITY_GATE", 21: "KNOWLEDGE_ARCHIVE", 22: "EXPORT_PUBLISH", 23: "CITATION_VERIFY",
}

# 非关键阶段：失败时可跳过，不中断整个流水线
NONCRITICAL_STAGES = {21}  # KNOWLEDGE_ARCHIVE

MAX_DECISION_PIVOTS = 2


class AutoResearchAgent:
    """封装 auto-research 的 LLM 调用，每个阶段对应一个方法。

    每个方法内部执行：缓存读取 -> render_prompt 渲染提示词 ->
    call_llm_retry 调用模型 -> parse_output 解析为 Pydantic 模型 -> 缓存写入。
    """

    def __init__(self, args):
        self.args = args
        self.model = args.model
        self.llm = OpenAIClient.from_args(self.args)
        self.pj_dir = path.abspath(getattr(args, 'project', None) or 'auto_research')
        os.makedirs(self.pj_dir, exist_ok=True)
        self.retry = getattr(args, 'retry', 3)
        self.temperature = getattr(args, 'temp', 0.0)
        self.max_tokens = getattr(args, 'max_tokens', 4000)

    # ── 内部通用调用（缓存 + 渲染 + LLM + 解析 + 写缓存） ────────

    def _call(self, pmt: str, out_model: Type[BaseModel], cache_tag: str,
              *, max_tokens: int | None = None, **kw) -> BaseModel:
        """通用 LLM 调用模板。

        缓存命中则直接返回；否则渲染提示词、调用模型、解析输出、写入缓存。
        """
        kw.setdefault('_JSON_OUT', _JSON_OUT)
        user = pmt.format(**kw)
        cache_fname = path.join(
            self.pj_dir, f't_{cache_tag}_{gen_objs_md5(user)}.yaml')
        r = read_yaml_model(cache_fname, out_model)
        if r:
            return r

        def parse_output(s: str) -> BaseModel:
            t = s.strip()
            if t.startswith('```'):
                t = ext_code_block(t)
            return out_model.model_validate_json(t)

        mt = max_tokens if max_tokens is not None else self.max_tokens
        res = self.llm.call_llm_retry(
            user, self.model,
            retry=self.retry, temp=self.temperature,
            max_tokens=mt,
            parse_output=parse_output,
        )
        write_yaml_model(cache_fname, res)
        return res

    # ════════════════════════════════════════════════════════════════════
    # Phase A: 研究界定 (Stage 1-2)
    # ════════════════════════════════════════════════════════════════════

    def stage_topic_init(self, topic: str = '',
                         domains: str = 'machine-learning') -> TopicInitOutput:
        return self._call(
            TOPIC_INIT_PMT, TopicInitOutput, 'topic_init',
            topic=topic or self.args.topic or self.args.goal,
            domains=domains,
        )

    def stage_problem_decompose(self, topic: str = '', smart_goal: str = '',
                                constraints: str = '') -> ProblemDecomposeOutput:
        return self._call(
            PROBLEM_DECOMPOSE_PMT, ProblemDecomposeOutput, 'problem_decompose',
            topic=topic or self.args.topic or self.args.goal,
            smart_goal=smart_goal,
            constraints=constraints,
        )

    # ════════════════════════════════════════════════════════════════════
    # Phase B: 文献发现 (Stage 3-6)
    # ════════════════════════════════════════════════════════════════════

    def stage_search_strategy(self, topic: str = '',
                              problem_tree: str = '') -> SearchStrategyOutput:
        return self._call(
            SEARCH_STRATEGY_PMT, SearchStrategyOutput, 'search_strategy',
            topic=topic or self.args.topic or self.args.goal,
            problem_tree=problem_tree,
        )

    def stage_literature_collect(self, topic: str = '',
                                 plan_text: str = '') -> LiteratureCollectOutput:
        return self._call(
            LITERATURE_COLLECT_PMT, LiteratureCollectOutput, 'literature_collect',
            topic=topic or self.args.topic or self.args.goal,
            plan_text=plan_text,
        )

    def stage_literature_screen(self, topic: str = '',
                                domains: str = 'machine-learning',
                                quality_threshold: str = '4.0',
                                candidates_text: str = '') -> LiteratureScreenOutput:
        return self._call(
            LITERATURE_SCREEN_PMT, LiteratureScreenOutput, 'literature_screen',
            topic=topic or self.args.topic or self.args.goal,
            domains=domains,
            quality_threshold=quality_threshold,
            candidates_text=candidates_text,
        )

    def stage_knowledge_extract(self, shortlist: str = '') -> KnowledgeExtractOutput:
        return self._call(
            KNOWLEDGE_EXTRACT_PMT, KnowledgeExtractOutput, 'knowledge_extract',
            shortlist=shortlist,
        )

    # ════════════════════════════════════════════════════════════════════
    # Phase C: 知识合成 (Stage 7-8)
    # ════════════════════════════════════════════════════════════════════

    def stage_synthesis(self, topic: str = '',
                        cards_context: str = '') -> SynthesisOutput:
        return self._call(
            SYNTHESIS_PMT, SynthesisOutput, 'synthesis',
            topic=topic or self.args.topic or self.args.goal,
            cards_context=cards_context,
        )

    def stage_hypothesis_gen(self, synthesis: str = '') -> HypothesisGenOutput:
        return self._call(
            HYPOTHESIS_GEN_PMT, HypothesisGenOutput, 'hypothesis_gen',
            synthesis=synthesis,
        )

    # ════════════════════════════════════════════════════════════════════
    # Phase D: 实验设计 (Stage 9-11)
    # ════════════════════════════════════════════════════════════════════

    def stage_experiment_design(self, preamble: str = '',
                                hypotheses: str = '') -> ExperimentDesignOutput:
        return self._call(
            EXPERIMENT_DESIGN_PMT, ExperimentDesignOutput, 'experiment_design',
            preamble=preamble, hypotheses=hypotheses,
        )

    def stage_code_generation(self, topic: str = '', exp_plan: str = '',
                              metric: str = 'primary_metric') -> CodeGenerationOutput:
        return self._call(
            CODE_GENERATION_PMT, CodeGenerationOutput, 'code_generation',
            topic=topic or self.args.topic or self.args.goal,
            exp_plan=exp_plan,
            metric=metric,
        )

    def stage_resource_planning(self, exp_plan: str = '') -> ResourcePlanningOutput:
        return self._call(
            RESOURCE_PLANNING_PMT, ResourcePlanningOutput, 'resource_planning',
            exp_plan=exp_plan,
        )

    # ════════════════════════════════════════════════════════════════════
    # Phase E: 实验执行 (Stage 13)
    # 注：Stage 12 EXPERIMENT_RUN 为子进程执行，不涉及 LLM，留在编排器。
    # ════════════════════════════════════════════════════════════════════

    def stage_iterative_refine(self, files_context: str = '',
                               run_summaries: str = '',
                               metric_key: str = 'primary_metric',
                               metric_direction: str = 'maximize'
                               ) -> IterativeRefineOutput:
        return self._call(
            ITERATIVE_REFINE_PMT, IterativeRefineOutput, 'iterative_refine',
            files_context=files_context,
            run_summaries=run_summaries,
            metric_key=metric_key,
            metric_direction=metric_direction,
        )

    # ════════════════════════════════════════════════════════════════════
    # Phase F: 分析决策 (Stage 14-15)
    # ════════════════════════════════════════════════════════════════════

    def stage_result_analysis(self, preamble: str = '',
                              data_context: str = '',
                              context: str = '') -> ResultAnalysisOutput:
        return self._call(
            RESULT_ANALYSIS_PMT, ResultAnalysisOutput, 'result_analysis',
            preamble=preamble,
            data_context=data_context,
            context=context,
        )

    def stage_research_decision(self, analysis: str = '') -> ResearchDecisionOutput:
        return self._call(
            RESEARCH_DECISION_PMT, ResearchDecisionOutput, 'research_decision',
            analysis=analysis,
        )

    # ════════════════════════════════════════════════════════════════════
    # Phase G: 论文写作 (Stage 16-19)
    # ════════════════════════════════════════════════════════════════════

    def stage_paper_outline(self, topic: str = '', analysis: str = '',
                            decision: str = '', feedback: str = ''
                            ) -> PaperOutlineOutput:
        return self._call(
            PAPER_OUTLINE_PMT, PaperOutlineOutput, 'paper_outline',
            topic=topic or self.args.topic or self.args.goal,
            analysis=analysis, decision=decision, feedback=feedback,
        )

    def stage_paper_draft(self, outline: str = '', results: str = '',
                          citations: str = '', topic_constraint: str = '',
                          min_words: int = 5000, max_words: int = 6500,
                          abstract_min: int = 150, abstract_max: int = 250,
                          intro_min: int = 800, intro_max: int = 1000,
                          related_min: int = 600, related_max: int = 800,
                          method_min: int = 1000, method_max: int = 1500,
                          experiment_min: int = 800, experiment_max: int = 1200,
                          results_min: int = 600, results_max: int = 800,
                          discussion_min: int = 400, discussion_max: int = 600,
                          limitations_min: int = 200, limitations_max: int = 300,
                          conclusion_min: int = 200, conclusion_max: int = 300
                          ) -> PaperDraftOutput:
        return self._call(
            PAPER_DRAFT_PMT, PaperDraftOutput, 'paper_draft',
            max_tokens=16384,
            outline=outline,
            results=results,
            citations=citations,
            topic_constraint=topic_constraint,
            min_words=min_words,
            max_words=max_words,
            abstract_min=abstract_min, abstract_max=abstract_max,
            intro_min=intro_min, intro_max=intro_max,
            related_min=related_min, related_max=related_max,
            method_min=method_min, method_max=method_max,
            experiment_min=experiment_min, experiment_max=experiment_max,
            results_min=results_min, results_max=results_max,
            discussion_min=discussion_min, discussion_max=discussion_max,
            limitations_min=limitations_min, limitations_max=limitations_max,
            conclusion_min=conclusion_min, conclusion_max=conclusion_max,
        )

    def stage_peer_review(self, draft: str = '',
                          experiment_evidence: str = '',
                          topic: str = '') -> PeerReviewOutput:
        return self._call(
            PEER_REVIEW_PMT, PeerReviewOutput, 'peer_review',
            draft=draft,
            experiment_evidence=experiment_evidence,
            topic=topic or self.args.topic or self.args.goal,
        )

    def stage_paper_revision(self, draft: str = '', reviews: str = '',
                             topic_constraint: str = '') -> PaperRevisionOutput:
        return self._call(
            PAPER_REVISION_PMT, PaperRevisionOutput, 'paper_revision',
            draft=draft, reviews=reviews, topic_constraint=topic_constraint,
        )

    # ════════════════════════════════════════════════════════════════════
    # Phase H: 最终交付 (Stage 20-23)
    # ════════════════════════════════════════════════════════════════════

    def stage_quality_gate(self, revised: str = '',
                           quality_threshold: str = '7.0') -> QualityGateOutput:
        return self._call(
            QUALITY_GATE_PMT, QualityGateOutput, 'quality_gate',
            revised=revised, quality_threshold=quality_threshold,
        )

    def stage_knowledge_archive(self, decision: str = '', analysis: str = '',
                                revised: str = '') -> KnowledgeArchiveOutput:
        return self._call(
            KNOWLEDGE_ARCHIVE_PMT, KnowledgeArchiveOutput, 'knowledge_archive',
            decision=decision, analysis=analysis, revised=revised,
        )

    def stage_export_publish(self, revised: str = '',
                             target_conference: str = 'neurips_2025',
                             authors: str = 'Anonymous',
                             bib_file: str = 'references'
                             ) -> ExportPublishOutput:
        return self._call(
            EXPORT_PUBLISH_PMT, ExportPublishOutput, 'export_publish',
            max_tokens=16384,
            revised=revised,
            target_conference=target_conference,
            authors=authors, bib_file=bib_file,
        )

    def stage_citation_verify(self, tex: str = '', bib: str = ''
                              ) -> CitationVerifyOutput:
        return self._call(
            CITATION_VERIFY_PMT, CitationVerifyOutput, 'citation_verify',
            tex=tex, bib=bib,
        )
