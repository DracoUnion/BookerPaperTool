import json
import json_repair
import logging
import os
import re
import subprocess
import sys
import hashlib
import datetime
from os import path
from typing import List, Optional, Dict, Any, Callable, Type

from .util import (
    gen_objs_md5, read_yaml_model, write_yaml_model, read_text, write_text,
    render_prompt, json_dump_model, ext_code_block,
)
from .openai import *
from .auto_research_models import *
from .auto_research_pmt import (
    _JSON_OUT,
    TOPIC_INIT_PMT, PROBLEM_DECOMPOSE_PMT,
    SEARCH_STRATEGY_PMT, LITERATURE_COLLECT_PMT, LITERATURE_SCREEN_PMT, KNOWLEDGE_EXTRACT_PMT,
    SYNTHESIS_PMT, HYPOTHESIS_GEN_PMT,
    EXPERIMENT_DESIGN_PMT, CODE_GENERATION_PMT, RESOURCE_PLANNING_PMT,
    EXPERIMENT_RUN_PMT, ITERATIVE_REFINE_PMT,
    RESULT_ANALYSIS_PMT, RESEARCH_DECISION_PMT,
    PAPER_OUTLINE_PMT, PAPER_DRAFT_PMT, PEER_REVIEW_PMT, PAPER_REVISION_PMT,
    QUALITY_GATE_PMT, KNOWLEDGE_ARCHIVE_PMT, EXPORT_PUBLISH_PMT, CITATION_VERIFY_PMT,
)

logger = logging.getLogger(__name__)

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


class AutoResearchTools(ToolsMixin):
    """端到端论文生产工具集（23 阶段，融合 AutoResearchClaw 流程）。"""

    def __init__(self, args):
        super(ToolsMixin, self).__init__()
        self.llm = OpenAIClient.from_args(args)
        self.args = args
        self.pj_dir = path.abspath(getattr(args, 'project', None) or 'auto_research')
        os.makedirs(self.pj_dir, exist_ok=True)
        self.project_id = path.basename(self.pj_dir) or self.pj_dir
        self.model = getattr(args, 'model', '')
        self.retry = getattr(args, 'retry', 3)
        self.temperature = getattr(args, 'temp', 0.0)
        self.max_tokens = getattr(args, 'max_tokens', 4000)
        # 论文长度（命令行传入，默认 AutoResearchClaw 原值）
        self.paper_min_words = getattr(args, 'paper_min_words', 5000)
        self.paper_max_words = getattr(args, 'paper_max_words', 6500)

    # ── 内部辅助（LLM 生成式工具共用） ──────────────────────────

    def _render(self, pmt: str, **kw) -> str:
        kw.setdefault('_JSON_OUT', _JSON_OUT)
        return pmt.format(**kw)

    @staticmethod
    def _parse_to(model: Type[BaseModel]) -> Callable:
        def f(s: str) -> BaseModel:
            t = s.strip()
            if t.startswith('```'):
                t = ext_code_block(t)
            return model.model_validate_json(t)
        return f

    def _call_llm(self, pmt: str, out_model: Type[BaseModel], *,
                  max_tokens: Optional[int] = None, **kw) -> BaseModel:
        user = self._render(pmt, **kw)
        cache_fname = path.join(
            self.pj_dir, f't_{out_model.__name__.lower()}_{gen_objs_md5(user)}.yaml')
        r = read_yaml_model(cache_fname, out_model)
        if r:
            return r
        mt = max_tokens if max_tokens is not None else self.max_tokens
        res = self.llm.call_llm_retry(
            user, self.model,
            retry=self.retry, temp=self.temperature,
            max_tokens=mt,
            parse_output=self._parse_to(out_model))
        write_yaml_model(cache_fname, res)
        return res

    # ── 阶段目录与状态持久化 ───────────────────────────────────

    def _stage_dir(self, stage_num: int) -> str:
        name = STAGE_NAMES.get(stage_num, f'STAGE_{stage_num}')
        return path.join(self.pj_dir, f'stage-{stage_num:02d}_{name.lower()}')

    def _stage_output_path(self, stage_num: int) -> str:
        return path.join(self._stage_dir(stage_num), 'output.json')

    def _save_stage_output(self, stage_num: int, output: Any) -> None:
        d = self._stage_dir(stage_num)
        os.makedirs(d, exist_ok=True)
        write_text(self._stage_output_path(stage_num), json_dump_model(output))
        # 同时保存一份人类可读的 markdown 摘要（如有 full_md / revised_md 等）
        md_fields = ['full_md', 'revised_md', 'outline_md', 'paper_tex', 'references_bib']
        for fld in md_fields:
            val = getattr(output, fld, None) if hasattr(output, fld) else None
            if val and isinstance(val, str) and val.strip():
                write_text(path.join(d, f'{fld}.md' if fld != 'paper_tex' else 'paper.tex'), val)

    def _load_stage_output(self, stage_num: int, model: Type[BaseModel]) -> Optional[Any]:
        fpath = self._stage_output_path(stage_num)
        if not path.isfile(fpath):
            return None
        try:
            data = json.loads(read_text(fpath) or '{}')
            return model.model_validate(data)
        except Exception:
            return None

    def _load_state(self) -> PipelineStateClaw:
        state = read_yaml_model(path.join(self.pj_dir, 'pipeline_state.yaml'), PipelineStateClaw)
        if state:
            return state
        return PipelineStateClaw(project_id=self.project_id)

    def _save_state(self, state: PipelineStateClaw) -> None:
        write_yaml_model(path.join(self.pj_dir, 'pipeline_state.yaml'), state)

    def _write_checkpoint(self, stage_num: int) -> None:
        write_text(path.join(self.pj_dir, 'checkpoint.json'),
                   json_dump_model({'last_completed_stage': stage_num}))

    # ═══════════════════════════════════════════════════════════════════
    # Phase A: 研究界定 (Stage 1-2)
    # ═══════════════════════════════════════════════════════════════════

    def tool_stage_topic_init(self, topic: str = '', domains: str = 'machine-learning') -> TopicInitOutput:
        cached = self._load_stage_output(1, TopicInitOutput)
        if cached:
            return cached
        res = self._call_llm(TOPIC_INIT_PMT, TopicInitOutput,
                             topic=topic or self.args.topic or self.args.goal,
                             domains=domains)
        self._save_stage_output(1, res)
        return res

    def tool_stage_problem_decompose(self, topic: str = '', smart_goal: str = '',
                                     constraints: str = '') -> ProblemDecomposeOutput:
        cached = self._load_stage_output(2, ProblemDecomposeOutput)
        if cached:
            return cached
        res = self._call_llm(PROBLEM_DECOMPOSE_PMT, ProblemDecomposeOutput,
                             topic=topic or self.args.topic or self.args.goal,
                             smart_goal=smart_goal,
                             constraints=constraints)
        self._save_stage_output(2, res)
        return res

    # ═══════════════════════════════════════════════════════════════════
    # Phase B: 文献发现 (Stage 3-6)
    # ═══════════════════════════════════════════════════════════════════

    def tool_stage_search_strategy(self, topic: str = '', problem_tree: str = '') -> SearchStrategyOutput:
        cached = self._load_stage_output(3, SearchStrategyOutput)
        if cached:
            return cached
        res = self._call_llm(SEARCH_STRATEGY_PMT, SearchStrategyOutput,
                             topic=topic or self.args.topic or self.args.goal,
                             problem_tree=problem_tree)
        self._save_stage_output(3, res)
        return res

    def tool_stage_literature_collect(self, topic: str = '', plan_text: str = '') -> LiteratureCollectOutput:
        cached = self._load_stage_output(4, LiteratureCollectOutput)
        if cached:
            return cached
        res = self._call_llm(LITERATURE_COLLECT_PMT, LiteratureCollectOutput,
                             topic=topic or self.args.topic or self.args.goal,
                             plan_text=plan_text)
        self._save_stage_output(4, res)
        return res

    def tool_stage_literature_screen(self, topic: str = '', domains: str = 'machine-learning',
                                     quality_threshold: str = '4.0',
                                     candidates_text: str = '') -> LiteratureScreenOutput:
        cached = self._load_stage_output(5, LiteratureScreenOutput)
        if cached:
            return cached
        res = self._call_llm(LITERATURE_SCREEN_PMT, LiteratureScreenOutput,
                             topic=topic or self.args.topic or self.args.goal,
                             domains=domains,
                             quality_threshold=quality_threshold,
                             candidates_text=candidates_text)
        self._save_stage_output(5, res)
        return res

    def tool_stage_knowledge_extract(self, shortlist: str = '') -> KnowledgeExtractOutput:
        cached = self._load_stage_output(6, KnowledgeExtractOutput)
        if cached:
            return cached
        res = self._call_llm(KNOWLEDGE_EXTRACT_PMT, KnowledgeExtractOutput,
                             shortlist=shortlist)
        self._save_stage_output(6, res)
        return res

    # ═══════════════════════════════════════════════════════════════════
    # Phase C: 知识合成 (Stage 7-8)
    # ═══════════════════════════════════════════════════════════════════

    def tool_stage_synthesis(self, topic: str = '', cards_context: str = '') -> SynthesisOutput:
        cached = self._load_stage_output(7, SynthesisOutput)
        if cached:
            return cached
        res = self._call_llm(SYNTHESIS_PMT, SynthesisOutput,
                             topic=topic or self.args.topic or self.args.goal,
                             cards_context=cards_context)
        self._save_stage_output(7, res)
        return res

    def tool_stage_hypothesis_gen(self, synthesis: str = '') -> HypothesisGenOutput:
        cached = self._load_stage_output(8, HypothesisGenOutput)
        if cached:
            return cached
        res = self._call_llm(HYPOTHESIS_GEN_PMT, HypothesisGenOutput,
                             synthesis=synthesis)
        self._save_stage_output(8, res)
        return res

    # ═══════════════════════════════════════════════════════════════════
    # Phase D: 实验设计 (Stage 9-11)
    # ═══════════════════════════════════════════════════════════════════

    def tool_stage_experiment_design(self, preamble: str = '', hypotheses: str = '') -> ExperimentDesignOutput:
        cached = self._load_stage_output(9, ExperimentDesignOutput)
        if cached:
            return cached
        res = self._call_llm(EXPERIMENT_DESIGN_PMT, ExperimentDesignOutput,
                             preamble=preamble, hypotheses=hypotheses)
        self._save_stage_output(9, res)
        return res

    def tool_stage_code_generation(self, topic: str = '', exp_plan: str = '',
                                   metric: str = 'primary_metric') -> CodeGenerationOutput:
        cached = self._load_stage_output(10, CodeGenerationOutput)
        if cached:
            return cached
        res = self._call_llm(CODE_GENERATION_PMT, CodeGenerationOutput,
                             topic=topic or self.args.topic or self.args.goal,
                             exp_plan=exp_plan,
                             metric=metric)
        self._save_stage_output(10, res)
        # 将生成的代码写入沙箱目录
        sandbox = path.join(self.pj_dir, 'sandbox')
        os.makedirs(sandbox, exist_ok=True)
        for fname, code in (res.files or {}).items():
            safe = path.basename(fname)
            if safe and safe.endswith('.py'):
                write_text(path.join(sandbox, safe), code)
        return res

    def tool_stage_resource_planning(self, exp_plan: str = '') -> ResourcePlanningOutput:
        cached = self._load_stage_output(11, ResourcePlanningOutput)
        if cached:
            return cached
        res = self._call_llm(RESOURCE_PLANNING_PMT, ResourcePlanningOutput,
                             exp_plan=exp_plan)
        self._save_stage_output(11, res)
        return res

    # ═══════════════════════════════════════════════════════════════════
    # Phase E: 实验执行 (Stage 12-13)
    # ═══════════════════════════════════════════════════════════════════

    def tool_stage_experiment_run(self, command: str = '', timeout_sec: int = 120) -> ExperimentRunOutput:
        """在沙箱中实际执行实验命令，返回 stdout/stderr/metrics/返回码。"""
        cached = self._load_stage_output(12, ExperimentRunOutput)
        if cached:
            return cached
        sandbox = path.join(self.pj_dir, 'sandbox')
        os.makedirs(sandbox, exist_ok=True)
        cmd = command or 'python main.py'
        logs = ''
        returncode = -1
        status = 'error'
        try:
            r = subprocess.run(
                cmd, shell=True, cwd=sandbox,
                capture_output=True, text=True, timeout=max(1, int(timeout_sec)),
            )
            logs = (r.stdout or '') + (r.stderr or '')
            returncode = r.returncode
            status = 'ok' if r.returncode == 0 else 'error'
        except subprocess.TimeoutExpired as ex:
            logs = f'[超时 {timeout_sec}s]\n'
            logs += (getattr(ex, 'stdout', b'') or b'').decode('utf8', 'replace')
            logs += (getattr(ex, 'stderr', b'') or b'').decode('utf8', 'replace')
            returncode = -1
            status = 'timeout'
        except Exception as ex:
            logs = f'执行异常：{ex}'
            returncode = -1
            status = 'error'
        write_text(path.join(sandbox, 'run.log'), logs)
        # 尝试从 stdout 中解析 name: value 指标
        metrics: Dict[str, Any] = {}
        for line in logs.splitlines():
            m = re.match(r'\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*([^\s]+)', line)
            if m:
                try:
                    metrics[m.group(1)] = float(m.group(2))
                except ValueError:
                    metrics[m.group(1)] = m.group(2)
        res = ExperimentRunOutput(
            stage='EXPERIMENT_RUN', status=status,
            stdout=logs, stderr='', metrics=metrics, returncode=returncode,
            artifacts=[path.join('sandbox', 'run.log')],
        )
        self._save_stage_output(12, res)
        return res

    def tool_stage_iterative_refine(self, files_context: str = '', run_summaries: str = '',
                                    metric_key: str = 'primary_metric',
                                    metric_direction: str = 'maximize') -> IterativeRefineOutput:
        cached = self._load_stage_output(13, IterativeRefineOutput)
        if cached:
            return cached
        res = self._call_llm(ITERATIVE_REFINE_PMT, IterativeRefineOutput,
                             files_context=files_context,
                             run_summaries=run_summaries,
                             metric_key=metric_key,
                             metric_direction=metric_direction)
        self._save_stage_output(13, res)
        # 写回改进后的代码到沙箱
        sandbox = path.join(self.pj_dir, 'sandbox')
        os.makedirs(sandbox, exist_ok=True)
        for fname, code in (res.files or {}).items():
            safe = path.basename(fname)
            if safe and safe.endswith('.py'):
                write_text(path.join(sandbox, safe), code)
        return res

    # ═══════════════════════════════════════════════════════════════════
    # Phase F: 分析决策 (Stage 14-15)
    # ═══════════════════════════════════════════════════════════════════

    def tool_stage_result_analysis(self, preamble: str = '', data_context: str = '',
                                   context: str = '') -> ResultAnalysisOutput:
        cached = self._load_stage_output(14, ResultAnalysisOutput)
        if cached:
            return cached
        res = self._call_llm(RESULT_ANALYSIS_PMT, ResultAnalysisOutput,
                             preamble=preamble,
                             data_context=data_context,
                             context=context)
        self._save_stage_output(14, res)
        return res

    def tool_stage_research_decision(self, analysis: str = '') -> ResearchDecisionOutput:
        cached = self._load_stage_output(15, ResearchDecisionOutput)
        if cached:
            return cached
        res = self._call_llm(RESEARCH_DECISION_PMT, ResearchDecisionOutput,
                             analysis=analysis)
        self._save_stage_output(15, res)
        return res

    # ═══════════════════════════════════════════════════════════════════
    # Phase G: 论文写作 (Stage 16-19)
    # ═══════════════════════════════════════════════════════════════════

    def tool_stage_paper_outline(self, topic: str = '', analysis: str = '',
                                 decision: str = '', feedback: str = '') -> PaperOutlineOutput:
        cached = self._load_stage_output(16, PaperOutlineOutput)
        if cached:
            return cached
        res = self._call_llm(PAPER_OUTLINE_PMT, PaperOutlineOutput,
                             topic=topic or self.args.topic or self.args.goal,
                             analysis=analysis, decision=decision, feedback=feedback)
        self._save_stage_output(16, res)
        return res

    def tool_stage_paper_draft(self, outline: str = '', results: str = '',
                               citations: str = '', topic_constraint: str = '',
                               min_words: Optional[int] = None,
                               max_words: Optional[int] = None,
                               abstract_min: int = 150, abstract_max: int = 250,
                               intro_min: int = 800, intro_max: int = 1000,
                               related_min: int = 600, related_max: int = 800,
                               method_min: int = 1000, method_max: int = 1500,
                               experiment_min: int = 800, experiment_max: int = 1200,
                               results_min: int = 600, results_max: int = 800,
                               discussion_min: int = 400, discussion_max: int = 600,
                               limitations_min: int = 200, limitations_max: int = 300,
                               conclusion_min: int = 200, conclusion_max: int = 300) -> PaperDraftOutput:
        cached = self._load_stage_output(17, PaperDraftOutput)
        if cached:
            return cached
        res = self._call_llm(
            PAPER_DRAFT_PMT, PaperDraftOutput,
            max_tokens=16384,
            outline=outline,
            results=results,
            citations=citations,
            topic_constraint=topic_constraint,
            min_words=min_words if min_words is not None else self.paper_min_words,
            max_words=max_words if max_words is not None else self.paper_max_words,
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
        self._save_stage_output(17, res)
        return res

    def tool_stage_peer_review(self, draft: str = '', experiment_evidence: str = '',
                               topic: str = '') -> PeerReviewOutput:
        cached = self._load_stage_output(18, PeerReviewOutput)
        if cached:
            return cached
        res = self._call_llm(PEER_REVIEW_PMT, PeerReviewOutput,
                             draft=draft,
                             experiment_evidence=experiment_evidence,
                             topic=topic or self.args.topic or self.args.goal)
        self._save_stage_output(18, res)
        return res

    def tool_stage_paper_revision(self, draft: str = '', reviews: str = '',
                                  topic_constraint: str = '') -> PaperRevisionOutput:
        cached = self._load_stage_output(19, PaperRevisionOutput)
        if cached:
            return cached
        res = self._call_llm(PAPER_REVISION_PMT, PaperRevisionOutput,
                             draft=draft, reviews=reviews, topic_constraint=topic_constraint)
        self._save_stage_output(19, res)
        return res

    # ═══════════════════════════════════════════════════════════════════
    # Phase H: 最终交付 (Stage 20-23)
    # ═══════════════════════════════════════════════════════════════════

    def tool_stage_quality_gate(self, revised: str = '', quality_threshold: str = '7.0') -> QualityGateOutput:
        cached = self._load_stage_output(20, QualityGateOutput)
        if cached:
            return cached
        res = self._call_llm(QUALITY_GATE_PMT, QualityGateOutput,
                             revised=revised, quality_threshold=quality_threshold)
        self._save_stage_output(20, res)
        return res

    def tool_stage_knowledge_archive(self, decision: str = '', analysis: str = '',
                                     revised: str = '') -> KnowledgeArchiveOutput:
        cached = self._load_stage_output(21, KnowledgeArchiveOutput)
        if cached:
            return cached
        res = self._call_llm(KNOWLEDGE_ARCHIVE_PMT, KnowledgeArchiveOutput,
                             decision=decision, analysis=analysis, revised=revised)
        self._save_stage_output(21, res)
        return res

    def tool_stage_export_publish(self, revised: str = '', target_conference: str = 'neurips_2025',
                                  authors: str = 'Anonymous', bib_file: str = 'references') -> ExportPublishOutput:
        cached = self._load_stage_output(22, ExportPublishOutput)
        if cached:
            return cached
        res = self._call_llm(EXPORT_PUBLISH_PMT, ExportPublishOutput,
                             max_tokens=16384,
                             revised=revised,
                             target_conference=target_conference,
                             authors=authors, bib_file=bib_file)
        self._save_stage_output(22, res)
        # 打包 deliverables 目录
        deliverables = path.join(self.pj_dir, 'deliverables')
        os.makedirs(deliverables, exist_ok=True)
        stage_22_dir = self._stage_dir(22)
        # 拷贝 tex / bib（若有）
        tex_src = path.join(stage_22_dir, 'paper.tex')
        bib_src = path.join(stage_22_dir, 'references_bib.md')
        if path.isfile(tex_src):
            write_text(path.join(deliverables, 'paper.tex'), read_text(tex_src))
            res.paper_tex_path = 'deliverables/paper.tex'
        if path.isfile(bib_src):
            write_text(path.join(deliverables, 'references.bib'), read_text(bib_src))
            res.bib_path = 'deliverables/references.bib'
        # paper_final.md 优先取 stage-19 修订稿，其次 stage-17 草稿
        paper_md = None
        for cand in [self._stage_output_path(19), self._stage_output_path(17)]:
            try:
                obj = json.loads(read_text(cand) or '{}')
                md = obj.get('revised_md') or obj.get('full_md', '')
                if md:
                    paper_md = md
                    break
            except Exception:
                continue
        if paper_md:
            write_text(path.join(deliverables, 'paper_final.md'), paper_md)
            res.paper_md_path = 'deliverables/paper_final.md'
        res.deliverables_dir = 'deliverables'
        res.manifest = {
            'project_id': self.project_id,
            'target_conference': target_conference,
            'authors': authors,
            'files': {
                'paper_final.md': res.paper_md_path,
                'paper.tex': res.paper_tex_path,
                'references.bib': res.bib_path,
            },
            'generated': datetime.datetime.now().isoformat(),
        }
        self._save_stage_output(22, res)
        return res

    def tool_stage_citation_verify(self, tex: str = '', bib: str = '') -> CitationVerifyOutput:
        cached = self._load_stage_output(23, CitationVerifyOutput)
        if cached:
            return cached
        res = self._call_llm(CITATION_VERIFY_PMT, CitationVerifyOutput,
                             tex=tex, bib=bib)
        self._save_stage_output(23, res)
        return res

    # ═══════════════════════════════════════════════════════════════════
    # 工具参数 Schema
    # ═══════════════════════════════════════════════════════════════════

    _TOOL_PARAMS: Dict[str, Dict[str, Any]] = {
        **ToolsMixin._TOOL_PARAMS,
        # Phase A
        "tool_stage_topic_init": params_schema(
            topic=base_schema('string', '研究题目'),
            domains=base_schema('string', '研究领域'),
        ),
        "tool_stage_problem_decompose": params_schema(
            topic=base_schema('string', '研究题目'),
            smart_goal=base_schema('string', 'SMART 目标'),
            constraints=base_schema('string', '约束条件'),
        ),
        # Phase B
        "tool_stage_search_strategy": params_schema(
            topic=base_schema('string', '研究题目'),
            problem_tree=base_schema('string', '问题树'),
        ),
        "tool_stage_literature_collect": params_schema(
            topic=base_schema('string', '研究题目'),
            plan_text=base_schema('string', '检索计划文本'),
        ),
        "tool_stage_literature_screen": params_schema(
            required=['topic', 'candidates_text'],
            topic=base_schema('string', '研究题目'),
            domains=base_schema('string', '领域'),
            quality_threshold=base_schema('string', '质量阈值'),
            candidates_text=base_schema('string', '候选论文 JSONL'),
        ),
        "tool_stage_knowledge_extract": params_schema(
            required=['shortlist'],
            shortlist=base_schema('string', '筛选短名单'),
        ),
        # Phase C
        "tool_stage_synthesis": params_schema(
            topic=base_schema('string', '研究题目'),
            cards_context=base_schema('string', '知识卡上下文'),
        ),
        "tool_stage_hypothesis_gen": params_schema(
            required=['synthesis'],
            synthesis=base_schema('string', '合成结果'),
        ),
        # Phase D
        "tool_stage_experiment_design": params_schema(
            preamble=base_schema('string', '前言'),
            hypotheses=base_schema('string', '假设'),
        ),
        "tool_stage_code_generation": params_schema(
            topic=base_schema('string', '研究题目'),
            exp_plan=base_schema('string', '实验计划'),
            metric=base_schema('string', '主指标键'),
        ),
        "tool_stage_resource_planning": params_schema(
            exp_plan=base_schema('string', '实验计划'),
        ),
        # Phase E
        "tool_stage_experiment_run": params_schema(
            command=base_schema('string', '运行命令'),
            timeout_sec=base_schema('integer', '超时秒数'),
        ),
        "tool_stage_iterative_refine": params_schema(
            files_context=base_schema('string', '当前项目文件'),
            run_summaries=base_schema('string', '运行摘要 JSON'),
            metric_key=base_schema('string', '主指标键'),
            metric_direction=base_schema('string', '指标方向 maximize/minimize'),
        ),
        # Phase F
        "tool_stage_result_analysis": params_schema(
            preamble=base_schema('string', '前言'),
            data_context=base_schema('string', '数据上下文'),
            context=base_schema('string', '运行上下文'),
        ),
        "tool_stage_research_decision": params_schema(
            required=['analysis'],
            analysis=base_schema('string', '分析结果'),
        ),
        # Phase G
        "tool_stage_paper_outline": params_schema(
            topic=base_schema('string', '研究题目'),
            analysis=base_schema('string', '分析结果'),
            decision=base_schema('string', '决策'),
            feedback=base_schema('string', '反馈'),
        ),
        "tool_stage_paper_draft": params_schema(
            required=['outline'],
            outline=base_schema('string', '论文大纲'),
            results=base_schema('string', '实验结果'),
            citations=base_schema('string', '相关文献'),
            topic_constraint=base_schema('string', '题目约束'),
            min_words=base_schema('integer', '全文主体最小词数'),
            max_words=base_schema('integer', '全文主体最大词数'),
            abstract_min=base_schema('integer', '摘要最小词数'),
            abstract_max=base_schema('integer', '摘要最大词数'),
            intro_min=base_schema('integer', '引言最小词数'),
            intro_max=base_schema('integer', '引言最大词数'),
            related_min=base_schema('integer', '相关工作最小词数'),
            related_max=base_schema('integer', '相关工作最大词数'),
            method_min=base_schema('integer', '方法最小词数'),
            method_max=base_schema('integer', '方法最大词数'),
            experiment_min=base_schema('integer', '实验最小词数'),
            experiment_max=base_schema('integer', '实验最大词数'),
            results_min=base_schema('integer', '结果最小词数'),
            results_max=base_schema('integer', '结果最大词数'),
            discussion_min=base_schema('integer', '讨论最小词数'),
            discussion_max=base_schema('integer', '讨论最大词数'),
            limitations_min=base_schema('integer', '局限最小词数'),
            limitations_max=base_schema('integer', '局限最大词数'),
            conclusion_min=base_schema('integer', '结论最小词数'),
            conclusion_max=base_schema('integer', '结论最大词数'),
        ),
        "tool_stage_peer_review": params_schema(
            required=['draft'],
            draft=base_schema('string', '论文草稿'),
            experiment_evidence=base_schema('string', '实验证据'),
            topic=base_schema('string', '研究题目'),
        ),
        "tool_stage_paper_revision": params_schema(
            required=['draft', 'reviews'],
            draft=base_schema('string', '论文草稿'),
            reviews=base_schema('string', '评审意见'),
            topic_constraint=base_schema('string', '题目约束'),
        ),
        # Phase H
        "tool_stage_quality_gate": params_schema(
            revised=base_schema('string', '修订后论文'),
            quality_threshold=base_schema('string', '质量阈值'),
        ),
        "tool_stage_knowledge_archive": params_schema(
            decision=base_schema('string', '决策'),
            analysis=base_schema('string', '分析'),
            revised=base_schema('string', '修订后论文'),
        ),
        "tool_stage_export_publish": params_schema(
            revised=base_schema('string', '修订后论文'),
            target_conference=base_schema('string', '目标会议模板'),
            authors=base_schema('string', '作者'),
            bib_file=base_schema('string', '参考文献文件名'),
        ),
        "tool_stage_citation_verify": params_schema(
            required=['tex', 'bib'],
            tex=base_schema('string', 'LaTeX 正文'),
            bib=base_schema('string', 'BibTeX 内容'),
        ),
    }
