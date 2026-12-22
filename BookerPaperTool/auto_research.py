import json
import logging
import os
import shutil
from os import path
from typing import Any, Dict

from .auto_research_models import (
    PipelineStateClaw,
    StageResult,
    TopicInitOutput, ProblemDecomposeOutput,
    SearchStrategyOutput, LiteratureCollectOutput, LiteratureScreenOutput, KnowledgeExtractOutput,
    SynthesisOutput, HypothesisGenOutput,
    ExperimentDesignOutput, CodeGenerationOutput, ResourcePlanningOutput,
    ExperimentRunOutput, IterativeRefineOutput,
    ResultAnalysisOutput, ResearchDecisionOutput,
    PaperOutlineOutput, PaperDraftInput, PaperDraftOutput,
    PeerReviewOutput, PaperRevisionOutput,
    QualityGateOutput, KnowledgeArchiveOutput, ExportPublishOutput, CitationVerifyOutput,
)
from .auto_research_tools import AutoResearchTools, STAGE_NAMES, NONCRITICAL_STAGES, MAX_DECISION_PIVOTS
from .util import json_dump_model, write_text, read_text

logger = logging.getLogger(__name__)

# 阶段号 -> 工具方法名映射
STAGE_TOOL_MAP: Dict[int, str] = {
    1: 'tool_stage_topic_init',
    2: 'tool_stage_problem_decompose',
    3: 'tool_stage_search_strategy',
    4: 'tool_stage_literature_collect',
    5: 'tool_stage_literature_screen',
    6: 'tool_stage_knowledge_extract',
    7: 'tool_stage_synthesis',
    8: 'tool_stage_hypothesis_gen',
    9: 'tool_stage_experiment_design',
    10: 'tool_stage_code_generation',
    11: 'tool_stage_resource_planning',
    12: 'tool_stage_experiment_run',
    13: 'tool_stage_iterative_refine',
    14: 'tool_stage_result_analysis',
    15: 'tool_stage_research_decision',
    16: 'tool_stage_paper_outline',
    17: 'tool_stage_paper_draft',
    18: 'tool_stage_peer_review',
    19: 'tool_stage_paper_revision',
    20: 'tool_stage_quality_gate',
    21: 'tool_stage_knowledge_archive',
    22: 'tool_stage_export_publish',
    23: 'tool_stage_citation_verify',
}

# 阶段号 -> 输出模型类（用于类型提示，实际运行由工具内部处理缓存）
STAGE_OUTPUT_MODEL: Dict[int, Any] = {
    1: TopicInitOutput, 2: ProblemDecomposeOutput,
    3: SearchStrategyOutput, 4: LiteratureCollectOutput, 5: LiteratureScreenOutput, 6: KnowledgeExtractOutput,
    7: SynthesisOutput, 8: HypothesisGenOutput,
    9: ExperimentDesignOutput, 10: CodeGenerationOutput, 11: ResourcePlanningOutput,
    12: ExperimentRunOutput, 13: IterativeRefineOutput,
    14: ResultAnalysisOutput, 15: ResearchDecisionOutput,
    16: PaperOutlineOutput, 17: PaperDraftOutput,
    18: PeerReviewOutput, 19: PaperRevisionOutput,
    20: QualityGateOutput, 21: KnowledgeArchiveOutput, 22: ExportPublishOutput, 23: CitationVerifyOutput,
}


class AutoResearchOrchestrator:
    """端到端论文生产编排器（23 阶段固定顺序，融合 AutoResearchClaw 流程）。"""

    def __init__(self, args):
        self.args = args
        self.tools = AutoResearchTools(args)
        self.pj_dir = self.tools.pj_dir
        self.max_steps = getattr(args, 'max_steps', 60)
        self.max_pivots = getattr(args, 'max_pivots', 2)
        self.from_stage = max(1, getattr(args, 'from_stage', 1))
        self.to_stage = min(23, getattr(args, 'to_stage', 23))
        # 论文长度（命令行传入，默认 AutoResearchClaw 原值 5000~6500）
        self.paper_min_words = getattr(args, 'paper_min_words', 5000)
        self.paper_max_words = getattr(args, 'paper_max_words', 6500)
        self.topic = getattr(args, 'topic', '') or getattr(args, 'goal', '')

    # ── 状态辅助 ──────────────────────────────────────────────

    def _load_state(self) -> PipelineStateClaw:
        return self.tools._load_state()

    def _save_state(self, state: PipelineStateClaw) -> None:
        self.tools._save_state(state)

    def _write_checkpoint(self, stage_num: int) -> None:
        self.tools._write_checkpoint(stage_num)

    def _snapshot_stages(self, rollback_target: int, attempt: int) -> None:
        """PIVOT/REFINE 回退前，对涉及阶段目录做 versioned snapshot，避免重跑覆盖。"""
        decision_num = 15
        for stage_num in range(rollback_target, decision_num + 1):
            stage_dir = self.tools._stage_dir(stage_num)
            if not path.isdir(stage_dir):
                continue
            version_dir = path.join(self.pj_dir, f'stage-{stage_num:02d}_v{attempt}')
            if path.exists(version_dir):
                shutil.rmtree(version_dir)
            shutil.copytree(stage_dir, version_dir)
            logger.info('已快照阶段 %d → %s', stage_num, version_dir)

    # ── 单阶段执行 ────────────────────────────────────────────

    def _execute_stage(self, stage_num: int, state: PipelineStateClaw) -> StageResult:
        tool_name = STAGE_TOOL_MAP[stage_num]
        tool = getattr(self.tools, tool_name)

        # 各阶段所需上下文从状态中读取
        topic = self.topic
        if stage_num == 1:
            return tool(topic=topic, domains=getattr(self.args, 'domains', 'machine-learning') or 'machine-learning')
        if stage_num == 2:
            prev = self.tools._load_stage_output(1, TopicInitOutput)
            return tool(topic=topic, smart_goal=getattr(prev, 'smart_goal', ''), constraints='')
        if stage_num == 3:
            prev2 = self.tools._load_stage_output(2, ProblemDecomposeOutput)
            return tool(topic=topic, problem_tree=json_dump_model(getattr(prev2, 'sub_questions', [])))
        if stage_num == 4:
            prev3 = self.tools._load_stage_output(3, SearchStrategyOutput)
            return tool(topic=topic, plan_text=prev3.search_plan_yaml if prev3 else '')
        if stage_num == 5:
            prev4 = self.tools._load_stage_output(4, LiteratureCollectOutput)
            return tool(topic=topic, domains='machine-learning', quality_threshold='4.0',
                        candidates_text=json_dump_model(getattr(prev4, 'candidates', [])))
        if stage_num == 6:
            prev5 = self.tools._load_stage_output(5, LiteratureScreenOutput)
            return tool(shortlist=json_dump_model(getattr(prev5, 'shortlist', [])))
        if stage_num == 7:
            prev6 = self.tools._load_stage_output(6, KnowledgeExtractOutput)
            return tool(topic=topic, cards_context=json_dump_model(getattr(prev6, 'cards', [])))
        if stage_num == 8:
            prev7 = self.tools._load_stage_output(7, SynthesisOutput)
            return tool(synthesis=json_dump_model(getattr(prev7, 'clusters', [])))
        if stage_num == 9:
            prev8 = self.tools._load_stage_output(8, HypothesisGenOutput)
            return tool(preamble='', hypotheses=json_dump_model(getattr(prev8, 'hypotheses', [])))
        if stage_num == 10:
            prev9 = self.tools._load_stage_output(9, ExperimentDesignOutput)
            return tool(topic=topic, exp_plan=json_dump_model(getattr(prev9, 'objectives', [])),
                        metric='primary_metric')
        if stage_num == 11:
            prev10 = self.tools._load_stage_output(10, CodeGenerationOutput)
            return tool(exp_plan=json_dump_model(getattr(prev10, 'files', {})))
        if stage_num == 12:
            # 从 stage-10 沙箱取入口文件，构造默认运行命令
            prev10 = self.tools._load_stage_output(10, CodeGenerationOutput)
            main_file = getattr(prev10, 'main_file', 'main.py') if prev10 else 'main.py'
            return tool(command=f'python {main_file}', timeout_sec=120)
        if stage_num == 13:
            prev12 = self.tools._load_stage_output(12, ExperimentRunOutput)
            prev10 = self.tools._load_stage_output(10, CodeGenerationOutput)
            sandbox_dir = self.tools._stage_dir(12) if False else path.join(self.pj_dir, 'sandbox')
            files_ctx = ''
            if path.isdir(sandbox_dir):
                for f in os.listdir(sandbox_dir):
                    if f.endswith('.py'):
                        files_ctx += f'--- {f} ---\n{read_text(path.join(sandbox_dir, f)) or ""}\n\n'
            return tool(files_context=files_ctx,
                        run_summaries=json_dump_model([{'stdout': prev12.stdout, 'metrics': prev12.metrics}]) if prev12 else '',
                        metric_key=getattr(prev10, 'metric_key', 'primary_metric') if prev10 else 'primary_metric',
                        metric_direction='maximize')
        if stage_num == 14:
            prev13 = self.tools._load_stage_output(13, IterativeRefineOutput)
            return tool(preamble='', data_context=json_dump_model(getattr(prev13, 'run_summaries', [])),
                        context='')
        if stage_num == 15:
            prev14 = self.tools._load_stage_output(14, ResultAnalysisOutput)
            return tool(analysis=json_dump_model(getattr(prev14, 'metrics_summary', {})))
        if stage_num == 16:
            prev14 = self.tools._load_stage_output(14, ResultAnalysisOutput)
            prev15 = self.tools._load_stage_output(15, ResearchDecisionOutput)
            return tool(topic=topic,
                        analysis=json_dump_model(getattr(prev14, 'metrics_summary', {})) if prev14 else '',
                        decision=getattr(prev15, 'decision', 'proceed') if prev15 else 'proceed',
                        feedback='')
        if stage_num == 17:
            prev16 = self.tools._load_stage_output(16, PaperOutlineOutput)
            return tool(
                outline=getattr(prev16, 'outline_md', '') if prev16 else '',
                results=state.results_text or '',
                citations=state.citations_text or '',
                topic_constraint=topic,
                min_words=self.paper_min_words,
                max_words=self.paper_max_words,
            )
        if stage_num == 18:
            prev17 = self.tools._load_stage_output(17, PaperDraftOutput)
            prev12 = self.tools._load_stage_output(12, ExperimentRunOutput)
            return tool(draft=getattr(prev17, 'full_md', '') if prev17 else '',
                        experiment_evidence=json_dump_model(getattr(prev12, 'metrics', {})) if prev12 else '',
                        topic=topic)
        if stage_num == 19:
            prev18 = self.tools._load_stage_output(18, PeerReviewOutput)
            prev17 = self.tools._load_stage_output(17, PaperDraftOutput)
            reviews = ''
            if prev18:
                reviews += f"Reviewer A: {prev18.reviewer_a}\nReviewer B: {prev18.reviewer_b}\n"
            return tool(draft=getattr(prev17, 'full_md', '') if prev17 else '',
                        reviews=reviews,
                        topic_constraint=topic)
        if stage_num == 20:
            prev19 = self.tools._load_stage_output(19, PaperRevisionOutput)
            return tool(revised=getattr(prev19, 'revised_md', '') if prev19 else '',
                        quality_threshold='7.0')
        if stage_num == 21:
            prev14 = self.tools._load_stage_output(14, ResultAnalysisOutput)
            prev15 = self.tools._load_stage_output(15, ResearchDecisionOutput)
            prev19 = self.tools._load_stage_output(19, PaperRevisionOutput)
            return tool(decision=getattr(prev15, 'decision', 'proceed') if prev15 else 'proceed',
                        analysis=json_dump_model(getattr(prev14, 'metrics_summary', {})) if prev14 else '',
                        revised=getattr(prev19, 'revised_md', '') if prev19 else '')
        if stage_num == 22:
            prev19 = self.tools._load_stage_output(19, PaperRevisionOutput)
            return tool(revised=getattr(prev19, 'revised_md', '') if prev19 else '',
                        target_conference=getattr(self.args, 'target_conference', 'neurips_2025') or 'neurips_2025',
                        authors='Anonymous')
        if stage_num == 23:
            prev22 = self.tools._load_stage_output(22, ExportPublishOutput)
            return tool(tex=getattr(prev22, 'paper_tex_path', '') if prev22 else '',
                        bib=getattr(prev22, 'bib_path', '') if prev22 else '')
        raise ValueError(f'未知阶段号：{stage_num}')

    # ── 主流程 ────────────────────────────────────────────────

    def run(self) -> StageResult:
        state = self._load_state()
        start_stage = int(state.stage or self.from_stage)
        if start_stage < self.from_stage:
            start_stage = self.from_stage
        pivot_count = state.pivot_count

        logger.info('可用阶段工具：%s', list(STAGE_TOOL_MAP.values()))
        logger.info('流水线起始阶段：%d，结束阶段：%d，最大 PIVOT：%d', start_stage, self.to_stage, self.max_pivots)

        stage_num = start_stage
        while stage_num <= self.to_stage:
            if stage_num > self.max_steps:
                logger.warning('已达步数上限 %d，停止流水线', self.max_steps)
                break

            stage_name = STAGE_NAMES.get(stage_num, f'STAGE_{stage_num}')
            logger.info('Stage %02d/%d %s — 运行中...', stage_num, self.to_stage, stage_name)

            try:
                result = self._execute_stage(stage_num, state)
            except Exception as ex:
                logger.exception('Stage %d %s 失败：%s', stage_num, stage_name, ex)
                result = StageResult(stage=stage_name, status='failed', error=str(ex), decision='abort')

            # 更新状态
            state.stage = str(stage_num)
            if result.artifacts:
                state.artifacts = list(dict.fromkeys(state.artifacts + result.artifacts))
            state.next_action = result.decision

            # 持久化阶段产出到状态（便于后续阶段读取）
            if stage_num == 16 and isinstance(result, PaperOutlineOutput):
                state.outline = result.outline_md or ''
            if stage_num == 14 and isinstance(result, ResultAnalysisOutput):
                state.results_text = json_dump_model(result.metrics_summary)
                state.quality_score = result.score_1_to_10 if hasattr(result, 'score_1_to_10') else None
            if stage_num in (4, 5, 6) and isinstance(result, (LiteratureCollectOutput, LiteratureScreenOutput, KnowledgeExtractOutput)):
                state.citations_text = json_dump_model(getattr(result, 'shortlist', None) or getattr(result, 'candidates', None) or getattr(result, 'cards', []))
            if stage_num == 15 and isinstance(result, ResearchDecisionOutput):
                state.decision_history.append({
                    'decision': result.decision,
                    'stage': stage_num,
                    'justification': result.justification,
                })

            self._save_state(state)
            self._write_checkpoint(stage_num)

            if result.status == 'failed' and stage_num not in NONCRITICAL_STAGES:
                logger.error('Stage %d %s 失败，流水线中断：%s', stage_num, stage_name, result.error)
                break

            # PIVOT / REFINE 回环（仅第 15 阶段）
            if stage_num == 15 and isinstance(result, ResearchDecisionOutput) and result.decision in ('pivot', 'iterate'):
                if pivot_count >= self.max_pivots and result.decision == 'pivot':
                    logger.warning('已达最大 PIVOT 次数 %d，强制 PROCEED', self.max_pivots)
                    result.decision = 'proceed'
                    stage_num += 1
                    continue
                if result.decision == 'pivot':
                    target = 8  # 回到 HYPOTHESIS_GEN
                else:
                    target = 13  # 回到 ITERATIVE_REFINE
                self._snapshot_stages(target, pivot_count + 1)
                state.decision_history.append({
                    'decision': result.decision,
                    'rollback_to': target,
                    'attempt': pivot_count + 1,
                })
                pivot_count += 1
                state.pivot_count = pivot_count
                stage_num = target
                logger.info('决策 %s：回滚到阶段 %d（尝试 %d/%d）', result.decision.upper(), target,
                            pivot_count, self.max_pivots)
                continue

            stage_num += 1

        # 最终交付：确保 deliverables 已生成（若未走到 Stage 22，补跑）
        if self.to_stage >= 22 and state.stage and int(state.stage) < 22:
            logger.info('未执行到 Stage 22，补跑 EXPORT_PUBLISH')
            final = self.tools.tool_stage_export_publish(
                revised=(self.tools._load_stage_output(19, PaperRevisionOutput).revised_md
                         if self.tools._load_stage_output(19, PaperRevisionOutput) else ''),
                target_conference=getattr(self.args, 'target_conference', 'neurips_2025') or 'neurips_2025',
            )
        else:
            final = self.tools._load_stage_output(22, ExportPublishOutput)

        # 如果 Stage 23 未执行，补跑引文验证
        if self.to_stage >= 23 and (not state.stage or int(state.stage) < 23):
            if final:
                final = self.tools.tool_stage_citation_verify(
                    tex=final.paper_tex_path or '',
                    bib=final.bib_path or '',
                )

        report_path = path.join(self.pj_dir, 'final_report.md')
        if isinstance(final, StageResult):
            write_text(report_path, json_dump_model(final))
            logger.info('流水线结束：%s | 阶段：%s', final.status, final.stage)
            logger.info('最终报告已写入：%s', report_path)
            print(json_dump_model(final))
            return final
        else:
            # 兜底：构造一个 done 结果
            fallback = StageResult(stage='COMPLETED', status='done', decision='proceed',
                                   artifacts=[str(final.deliverables_dir)] if final and hasattr(final, 'deliverables_dir') else [])
            write_text(report_path, json_dump_model(fallback))
            print(json_dump_model(fallback))
            return fallback


# ── 处理入口 ─────────────────────────────────────────────────


def auto_research_handle(args) -> StageResult:
    """入口函数：创建编排器并运行完整流程。"""
    if getattr(args, 'debug', False):
        logger.setLevel(logging.DEBUG)
    return AutoResearchOrchestrator(args).run()


def reg_subparser(subparsers):
    p = subparsers.add_parser(
        'auto-research', help='端到端自动论文生产流水线（23 阶段：题目→文献→实验→论文→交付包）')
    p.add_argument('--project', default='auto_research', help='项目工作目录（也作断点续传根目录）')
    p.add_argument('--topic', default='', help='研究题目（与 --goal 等价）')
    p.add_argument('--goal', default='', help='研究目标/题目')
    p.add_argument('--max-steps', type=int, default=60, help='阶段执行上限（默认 60）')
    p.add_argument('--paper-min-words', type=int, default=5000, help='论文主体最小词数（默认 5000）')
    p.add_argument('--paper-max-words', type=int, default=6500, help='论文主体最大词数（默认 6500）')
    p.add_argument('--target-conference', default='neurips_2025', help='目标会议模板（默认 neurips_2025）')
    p.add_argument('--yes', action='store_true', help='自动通过所有审批点（全自动模式，不强制人工干预）')
    p.add_argument('--from-stage', type=int, default=1, help='断点续传起始阶段编号（默认 1）')
    p.add_argument('--to-stage', type=int, default=23, help='断点续传结束阶段编号（默认 23）')
    p.add_argument('--max-pivots', type=int, default=2, help='最大 PIVOT 次数（默认 2）')
    p.set_defaults(func=auto_research_handle)
