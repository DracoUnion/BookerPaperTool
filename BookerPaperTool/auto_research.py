import json
import logging
import os
import re
import shutil
import subprocess
import datetime
from os import path
from typing import Any, Dict, List, Type

from .auto_research_models import (
    PipelineStateClaw,
    StageResult,
    Citation, PaperSearchResult,
    TopicInitOutput, ProblemDecomposeOutput,
    SearchStrategyOutput, LiteratureCollectOutput, LiteratureScreenOutput, KnowledgeExtractOutput,
    SynthesisOutput, HypothesisGenOutput,
    ExperimentDesignOutput, CodeGenerationOutput, ResourcePlanningOutput,
    ExperimentRunOutput, IterativeRefineOutput,
    ResultAnalysisOutput, ResearchDecisionOutput,
    PaperOutlineOutput, PaperDraftOutput,
    PeerReviewOutput, PaperRevisionOutput,
    QualityGateOutput, KnowledgeArchiveOutput, ExportPublishOutput, CitationVerifyOutput,
)
from .auto_research_agent import AutoResearchAgent, STAGE_NAMES, NONCRITICAL_STAGES, MAX_DECISION_PIVOTS
from .util import json_dump_model, write_text, read_text

logger = logging.getLogger(__name__)

# 阶段号 -> Agent 方法名映射
STAGE_AGENT_METHOD: Dict[int, str] = {
    1: 'stage_topic_init',
    2: 'stage_problem_decompose',
    3: 'stage_search_strategy',
    4: 'stage_literature_collect',
    5: 'stage_literature_screen',
    6: 'stage_knowledge_extract',
    7: 'stage_synthesis',
    8: 'stage_hypothesis_gen',
    9: 'stage_experiment_design',
    10: 'stage_code_generation',
    11: 'stage_resource_planning',
    # 12: EXPERIMENT_RUN 为子进程执行，不走 Agent
    13: 'stage_iterative_refine',
    14: 'stage_result_analysis',
    15: 'stage_research_decision',
    16: 'stage_paper_outline',
    17: 'stage_paper_draft',
    18: 'stage_peer_review',
    19: 'stage_paper_revision',
    20: 'stage_quality_gate',
    21: 'stage_knowledge_archive',
    22: 'stage_export_publish',
    23: 'stage_citation_verify',
}

# 阶段号 -> 输出模型类（用于从磁盘加载缓存结果时的类型提示）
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
    """端到端论文生产编排器（23 阶段固定顺序，融合 AutoResearchClaw 流程）。

    流程控制、状态持久化、文件读写由编排器负责；
    纯 LLM 调用（缓存/渲染/模型/解析/写缓存）委托给 AutoResearchAgent。
    """

    def __init__(self, args):
        self.args = args
        self.agent = AutoResearchAgent(args)
        self.pj_dir = self.agent.pj_dir
        self.max_steps = getattr(args, 'max_steps', 60)
        self.max_pivots = getattr(args, 'max_pivots', 2)
        self.from_stage = max(1, getattr(args, 'from_stage', 1))
        self.to_stage = min(23, getattr(args, 'to_stage', 23))
        # 论文长度（命令行传入，默认 AutoResearchClaw 原值 5000~6500）
        self.paper_min_words = getattr(args, 'paper_min_words', 5000)
        self.paper_max_words = getattr(args, 'paper_max_words', 6500)
        self.topic = getattr(args, 'topic', '')

    # ── 状态辅助 ──────────────────────────────────────────────

    def _load_state(self) -> PipelineStateClaw:
        from .util import read_yaml_model
        state = read_yaml_model(path.join(self.pj_dir, 'pipeline_state.yaml'), PipelineStateClaw)
        if state:
            return state
        return PipelineStateClaw(project_id=self.project_id)

    @property
    def project_id(self) -> str:
        return path.basename(self.pj_dir) or self.pj_dir

    def _save_state(self, state: PipelineStateClaw) -> None:
        from .util import write_yaml_model
        write_yaml_model(path.join(self.pj_dir, 'pipeline_state.yaml'), state)

    def _write_checkpoint(self, stage_num: int) -> None:
        write_text(path.join(self.pj_dir, 'checkpoint.json'),
                   json_dump_model({'last_completed_stage': stage_num}))

    def _snapshot_stages(self, rollback_target: int, attempt: int) -> None:
        """PIVOT/REFINE 回退前，对涉及阶段目录做 versioned snapshot，避免重跑覆盖。"""
        decision_num = 15
        for stage_num in range(rollback_target, decision_num + 1):
            stage_dir = self._stage_dir(stage_num)
            if not path.isdir(stage_dir):
                continue
            version_dir = path.join(self.pj_dir, f'stage-{stage_num:02d}_v{attempt}')
            if path.exists(version_dir):
                shutil.rmtree(version_dir)
            shutil.copytree(stage_dir, version_dir)
            logger.info('已快照阶段 %d → %s', stage_num, version_dir)

    # ── 阶段目录与阶段产出读写 ────────────────────────────────

    def _stage_dir(self, stage_num: int) -> str:
        name = STAGE_NAMES.get(stage_num, f'STAGE_{stage_num}')
        return path.join(self.pj_dir, f'stage-{stage_num:02d}_{name.lower()}')

    def _stage_output_path(self, stage_num: int) -> str:
        return path.join(self._stage_dir(stage_num), 'output.json')

    def _save_stage_output(self, stage_num: int, output: Any) -> None:
        d = self._stage_dir(stage_num)
        os.makedirs(d, exist_ok=True)
        write_text(self._stage_output_path(stage_num), json_dump_model(output))
        md_fields = ['full_md', 'revised_md', 'outline_md', 'paper_tex', 'references_bib']
        for fld in md_fields:
            val = getattr(output, fld, None) if hasattr(output, fld) else None
            if val and isinstance(val, str) and val.strip():
                write_text(path.join(d, f'{fld}.md' if fld != 'paper_tex' else 'paper.tex'), val)

    def _load_stage_output(self, stage_num: int, model: Type[Any]) -> Any:
        from .util import read_yaml_model
        import json as _json
        fpath = self._stage_output_path(stage_num)
        if not path.isfile(fpath):
            return None
        try:
            data = _json.loads(read_text(fpath) or '{}')
            return model.model_validate(data)
        except Exception:
            return None

    # ═══════════════════════════════════════════════════════════════════
    # 单阶段执行（stage_* 方法，去掉 tool_ 前缀）
    # 纯 LLM 阶段委托给 Agent；Stage 12 子进程执行留在编排器
    # ════════════════════════════════════════════════════════════════════

    def stage_topic_init(self) -> TopicInitOutput:
        return self.agent.stage_topic_init()

    def stage_problem_decompose(self) -> ProblemDecomposeOutput:
        prev = self._load_stage_output(1, TopicInitOutput)
        return self.agent.stage_problem_decompose(
            topic=self.topic,
            smart_goal=getattr(prev, 'smart_goal', ''),
            constraints='',
        )

    def stage_search_strategy(self) -> SearchStrategyOutput:
        prev2 = self._load_stage_output(2, ProblemDecomposeOutput)
        return self.agent.stage_search_strategy(
            topic=self.topic,
            problem_tree=json_dump_model(getattr(prev2, 'sub_questions', [])),
        )

    def stage_literature_collect(self) -> LiteratureCollectOutput:
        prev3 = self._load_stage_output(3, SearchStrategyOutput)
        # 真实检索：arXiv + Semantic Scholar 拉真实候选（失败自动降级为空，不中断）
        real_items = self._real_literature()
        res = self.agent.stage_literature_collect(
            topic=self.topic,
            plan_text=getattr(prev3, 'search_plan_yaml', '') if prev3 else '',
        )
        # 真实条目优先并入 candidates（按 id/title 去重）；无网络时 res.candidates 保持 LLM 原样
        if real_items:
            res.candidates = self._merge_candidates(res.candidates, real_items)
            logger.info('Stage 4 并入 %d 条真实检索文献（arXiv/Semantic Scholar）', len(real_items))
        return res

    # ── 真实文献检索辅助 ─────────────────────────────────────────

    def _real_literature(self) -> List[Dict[str, Any]]:
        """调用真实 API 拉文献，转成 candidates 用的 dict 列表；网络失败返回 []（降级）。"""
        items: List[Dict[str, Any]] = []
        try:
            items.extend(self._citations_to_dicts(
                self.agent.search_arxiv(self.topic, max_results=10).papers, source='arxiv'))
        except Exception as ex:
            logger.warning('arXiv 真实检索降级：%s', ex)
        try:
            items.extend(self._citations_to_dicts(
                self.agent.search_semantic_scholar(self.topic, limit=10).papers,
                source='semantic_scholar'))
        except Exception as ex:
            logger.warning('Semantic Scholar 真实检索降级：%s', ex)
        return items

    @staticmethod
    def _citations_to_dicts(papers: List[Citation], source: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for p in papers or []:
            out.append({
                'id': p.source_id,
                'title': p.title,
                'source': source,
                'url': p.url or p.doi or '',
                'doi': p.doi,
                'year': p.year,
                'venue': p.venue,
                'authors': p.authors,
                'abstract': p.abstract,
                'verified': p.verified,
            })
        return out

    @staticmethod
    def _merge_candidates(llm_candidates: List[Dict[str, Any]],
                         real_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """真实条目优先，再并入 LLM 独有的候选（按 id/title 去重）。"""
        seen = set()
        merged: List[Dict[str, Any]] = []
        for c in (real_items or []):
            key = c.get('id') or c.get('title', '')
            seen.add(key)
            merged.append(c)
        for c in (llm_candidates or []):
            key = c.get('id') or c.get('title', '')
            if key and key not in seen:
                merged.append(c)
        return merged

    def _collect_real_citations(self) -> List[Citation]:
        """收集流水线已产生的真实文献（Stage 4 candidates 中 verified/真实来源），
        重建为 Citation 供 Stage 22 组装 references.bib。无真实文献返回 []。"""
        prev4 = self._load_stage_output(4, LiteratureCollectOutput)
        cands = getattr(prev4, 'candidates', []) if prev4 else []
        out: List[Citation] = []
        seen: set = set()
        for c in cands or []:
            if not isinstance(c, dict):
                continue
            is_real = c.get('verified') is True or c.get('source') in ('arxiv', 'semantic_scholar')
            if not is_real:
                continue
            cid = str(c.get('id') or c.get('title', '')).strip().lower()
            if not cid or cid in seen:
                continue
            seen.add(cid)
            out.append(Citation(
                source_id=str(c.get('id', '')),
                title=str(c.get('title', '')),
                authors=list(c.get('authors', []) or []),
                year=c.get('year'),
                venue=str(c.get('venue', '')),
                url=str(c.get('url', '')),
                doi=str(c.get('doi', '')),
                abstract=str(c.get('abstract', '')),
                categories=list(c.get('categories', []) or []),
                verified=True,
            ))
        return out

    def stage_literature_screen(self) -> LiteratureScreenOutput:
        prev4 = self._load_stage_output(4, LiteratureCollectOutput)
        return self.agent.stage_literature_screen(
            topic=self.topic,
            domains='machine-learning',
            quality_threshold='4.0',
            candidates_text=json_dump_model(getattr(prev4, 'candidates', [])),
        )

    def stage_knowledge_extract(self) -> KnowledgeExtractOutput:
        prev5 = self._load_stage_output(5, LiteratureScreenOutput)
        return self.agent.stage_knowledge_extract(
            shortlist=json_dump_model(getattr(prev5, 'shortlist', [])),
        )

    def stage_synthesis(self) -> SynthesisOutput:
        prev6 = self._load_stage_output(6, KnowledgeExtractOutput)
        return self.agent.stage_synthesis(
            topic=self.topic,
            cards_context=json_dump_model(getattr(prev6, 'cards', [])),
        )

    def stage_hypothesis_gen(self) -> HypothesisGenOutput:
        prev7 = self._load_stage_output(7, SynthesisOutput)
        return self.agent.stage_hypothesis_gen(
            synthesis=json_dump_model(getattr(prev7, 'clusters', [])),
        )

    def stage_experiment_design(self) -> ExperimentDesignOutput:
        prev8 = self._load_stage_output(8, HypothesisGenOutput)
        return self.agent.stage_experiment_design(
            preamble='',
            hypotheses=json_dump_model(getattr(prev8, 'hypotheses', [])),
        )

    def stage_code_generation(self) -> CodeGenerationOutput:
        prev9 = self._load_stage_output(9, ExperimentDesignOutput)
        res = self.agent.stage_code_generation(
            topic=self.topic,
            exp_plan=json_dump_model(getattr(prev9, 'objectives', [])),
            metric='primary_metric',
        )
        # 将生成的代码写入沙箱目录
        sandbox = path.join(self.pj_dir, 'sandbox')
        os.makedirs(sandbox, exist_ok=True)
        for fname, code in (res.files or {}).items():
            safe = path.basename(fname)
            if safe and safe.endswith('.py'):
                write_text(path.join(sandbox, safe), code)
        return res

    def stage_resource_planning(self) -> ResourcePlanningOutput:
        prev10 = self._load_stage_output(10, CodeGenerationOutput)
        return self.agent.stage_resource_planning(
            exp_plan=json_dump_model(getattr(prev10, 'files', {})),
        )

    def stage_experiment_run(self) -> ExperimentRunOutput:
        """在沙箱中实际执行实验命令（子进程，不涉及 LLM）。"""
        prev10 = self._load_stage_output(10, CodeGenerationOutput)
        main_file = getattr(prev10, 'main_file', 'main.py') if prev10 else 'main.py'
        sandbox = path.join(self.pj_dir, 'sandbox')
        os.makedirs(sandbox, exist_ok=True)
        cmd = f'python {main_file}'
        timeout_sec = 120
        logs = ''
        returncode = -1
        status = 'error'
        try:
            r = subprocess.run(
                cmd, shell=True, cwd=sandbox,
                capture_output=True, text=True, timeout=timeout_sec,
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

    def stage_iterative_refine(self) -> IterativeRefineOutput:
        prev12 = self._load_stage_output(12, ExperimentRunOutput)
        prev10 = self._load_stage_output(10, CodeGenerationOutput)
        sandbox_dir = path.join(self.pj_dir, 'sandbox')
        files_ctx = ''
        if path.isdir(sandbox_dir):
            for f in os.listdir(sandbox_dir):
                if f.endswith('.py'):
                    files_ctx += f'--- {f} ---\n{read_text(path.join(sandbox_dir, f)) or ""}\n\n'
        res = self.agent.stage_iterative_refine(
            files_context=files_ctx,
            run_summaries=json_dump_model([{'stdout': prev12.stdout, 'metrics': prev12.metrics}]) if prev12 else '',
            metric_key=getattr(prev10, 'metric_key', 'primary_metric') if prev10 else 'primary_metric',
            metric_direction='maximize',
        )
        # 写回改进后的代码到沙箱
        sandbox = path.join(self.pj_dir, 'sandbox')
        os.makedirs(sandbox, exist_ok=True)
        for fname, code in (res.files or {}).items():
            safe = path.basename(fname)
            if safe and safe.endswith('.py'):
                write_text(path.join(sandbox, safe), code)
        return res

    def stage_result_analysis(self) -> ResultAnalysisOutput:
        prev13 = self._load_stage_output(13, IterativeRefineOutput)
        return self.agent.stage_result_analysis(
            preamble='',
            data_context=json_dump_model(getattr(prev13, 'run_summaries', [])),
            context='',
        )

    def stage_research_decision(self) -> ResearchDecisionOutput:
        prev14 = self._load_stage_output(14, ResultAnalysisOutput)
        return self.agent.stage_research_decision(
            analysis=json_dump_model(getattr(prev14, 'metrics_summary', {})),
        )

    def stage_paper_outline(self) -> PaperOutlineOutput:
        prev14 = self._load_stage_output(14, ResultAnalysisOutput)
        prev15 = self._load_stage_output(15, ResearchDecisionOutput)
        return self.agent.stage_paper_outline(
            topic=self.topic,
            analysis=json_dump_model(getattr(prev14, 'metrics_summary', {})) if prev14 else '',
            decision=getattr(prev15, 'decision', 'proceed') if prev15 else 'proceed',
            feedback='',
        )

    def stage_paper_draft(self) -> PaperDraftOutput:
        prev16 = self._load_stage_output(16, PaperOutlineOutput)
        return self.agent.stage_paper_draft(
            outline=getattr(prev16, 'outline_md', '') if prev16 else '',
            results=self._state_results_text or '',
            citations=self._state_citations_text or '',
            topic_constraint=self.topic,
            min_words=self.paper_min_words,
            max_words=self.paper_max_words,
        )

    def stage_peer_review(self) -> PeerReviewOutput:
        prev17 = self._load_stage_output(17, PaperDraftOutput)
        prev12 = self._load_stage_output(12, ExperimentRunOutput)
        return self.agent.stage_peer_review(
            draft=getattr(prev17, 'full_md', '') if prev17 else '',
            experiment_evidence=json_dump_model(getattr(prev12, 'metrics', {})) if prev12 else '',
            topic=self.topic,
        )

    def stage_paper_revision(self) -> PaperRevisionOutput:
        prev18 = self._load_stage_output(18, PeerReviewOutput)
        prev17 = self._load_stage_output(17, PaperDraftOutput)
        reviews = ''
        if prev18:
            reviews += f"Reviewer A: {prev18.reviewer_a}\nReviewer B: {prev18.reviewer_b}\n"
        return self.agent.stage_paper_revision(
            draft=getattr(prev17, 'full_md', '') if prev17 else '',
            reviews=reviews,
            topic_constraint=self.topic,
        )

    def stage_quality_gate(self) -> QualityGateOutput:
        prev19 = self._load_stage_output(19, PaperRevisionOutput)
        return self.agent.stage_quality_gate(
            revised=getattr(prev19, 'revised_md', '') if prev19 else '',
            quality_threshold='7.0',
        )

    def stage_knowledge_archive(self) -> KnowledgeArchiveOutput:
        prev15 = self._load_stage_output(15, ResearchDecisionOutput)
        prev14 = self._load_stage_output(14, ResultAnalysisOutput)
        prev19 = self._load_stage_output(19, PaperRevisionOutput)
        return self.agent.stage_knowledge_archive(
            decision=getattr(prev15, 'decision', 'proceed') if prev15 else 'proceed',
            analysis=json_dump_model(getattr(prev14, 'metrics_summary', {})) if prev14 else '',
            revised=getattr(prev19, 'revised_md', '') if prev19 else '',
        )

    def stage_export_publish(self) -> ExportPublishOutput:
        prev19 = self._load_stage_output(19, PaperRevisionOutput)
        res = self.agent.stage_export_publish(
            revised=getattr(prev19, 'revised_md', '') if prev19 else '',
            target_conference=getattr(self.args, 'target_conference', 'neurips_2025') or 'neurips_2025',
            authors='Anonymous',
        )
        # 用真实文献确定性组装 references_bib（替代 LLM 编造）；无真实文献时降级保留 LLM 结果
        real_cits = self._collect_real_citations()
        if real_cits:
            res.references_bib = self.agent.build_references_bib(real_cits)
            logger.info('Stage 22 用 %d 条真实文献组装 references.bib', len(real_cits))
            # 将正文 \cite 对齐到真实 key（LLM 语义匹配；无真实对应的引用删除）
            if res.paper_tex:
                aligned = self.agent.align_citations(
                    res.paper_tex, self.agent.real_refs_lines(real_cits))
                if aligned.aligned_tex:
                    res.paper_tex = aligned.aligned_tex
                    logger.info('Stage 22 正文 \\cite 已对齐到真实 key（映射 %d 项，删除 %d 项）',
                                len(aligned.mapping), len(aligned.dropped))
        # 打包 deliverables 目录
        deliverables = path.join(self.pj_dir, 'deliverables')
        os.makedirs(deliverables, exist_ok=True)
        # 写出 LaTeX 源码与 BibTeX 参考文献（直接取自模型字段；references_bib 优先为真实文献）
        if res.paper_tex:
            write_text(path.join(deliverables, 'paper.tex'), res.paper_tex)
            res.paper_tex_path = 'deliverables/paper.tex'
        if res.references_bib:
            write_text(path.join(deliverables, 'references.bib'), res.references_bib)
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
        # 在正文末尾补上参考文献一节，确保输出论文包含参考文献
        if paper_md and res.references_bib:
            paper_md = paper_md.rstrip() + '\n\n## 参考文献\n\n' + res.references_bib.strip()
        if paper_md:
            write_text(path.join(deliverables, 'paper_final.md'), paper_md)
            res.paper_md_path = 'deliverables/paper_final.md'
        res.deliverables_dir = 'deliverables'
        res.manifest = {
            'project_id': self.project_id,
            'target_conference': getattr(self.args, 'target_conference', 'neurips_2025'),
            'authors': 'Anonymous',
            'files': {
                'paper_final.md': res.paper_md_path,
                'paper.tex': res.paper_tex_path,
                'references.bib': res.bib_path,
            },
            'generated': datetime.datetime.now().isoformat(),
        }
        self._save_stage_output(22, res)
        return res

    def stage_citation_verify(self) -> CitationVerifyOutput:
        prev22 = self._load_stage_output(22, ExportPublishOutput)
        tex = getattr(prev22, 'paper_tex', '') if prev22 else ''
        bib = getattr(prev22, 'references_bib', '') if prev22 else ''
        # 确定性正则对账：LaTeX \cite{} key 是否都有对应 bibtex 条目（无网络）
        reg = self.agent.validate_citations(tex, bib)
        # LLM 四层核验（arXiv ID → DOI → 标题匹配 → 相关性）
        res = self.agent.stage_citation_verify(tex=tex, bib=bib)
        # 正则发现缺失引用 → 并入 removed_citations；报告追加正则结论
        if reg.missing_citations:
            res.removed_citations = sorted(
                set(res.removed_citations or []) | set(reg.missing_citations))
        reg_note = '; '.join(reg.issues) if reg.issues else '全部 \\cite 均有对应 bibtex 条目'
        res.verification_report = (
            (res.verification_report or '').rstrip()
            + ('\n' if res.verification_report else '')
            + f'[正则对账 valid={reg.valid}] {reg_note}')
        return res

    # ── 状态文本快捷属性（供写作阶段读取） ────────────────────

    @property
    def _state_results_text(self) -> str:
        from .util import read_yaml_model
        state = read_yaml_model(path.join(self.pj_dir, 'pipeline_state.yaml'), PipelineStateClaw)
        return getattr(state, 'results_text', '') or '' if state else ''

    @property
    def _state_citations_text(self) -> str:
        from .util import read_yaml_model
        state = read_yaml_model(path.join(self.pj_dir, 'pipeline_state.yaml'), PipelineStateClaw)
        return getattr(state, 'citations_text', '') or '' if state else ''

    # ── 单阶段分发 ────────────────────────────────────────────

    def _execute_stage(self, stage_num: int, state: PipelineStateClaw) -> StageResult:
        stage_name = STAGE_NAMES.get(stage_num, f'STAGE_{stage_num}')

        if stage_num == 12:
            # 子进程执行，不走 Agent（内部已自行保存 output.json）
            result = self.stage_experiment_run()
        else:
            method_name = STAGE_AGENT_METHOD[stage_num]
            method = getattr(self, method_name)
            result = method()

        # 统一持久化阶段产出（Stage 12/22 已在内部保存，重复保存无害）
        self._save_stage_output(stage_num, result)
        return result

    # ── 主流程 ────────────────────────────────────────────────

    def run(self) -> StageResult:
        state = self._load_state()
        start_stage = int(state.stage or self.from_stage)
        if start_stage < self.from_stage:
            start_stage = self.from_stage
        pivot_count = state.pivot_count

        logger.info('可用阶段：%s', list(STAGE_AGENT_METHOD.values()) + ['stage_experiment_run'])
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
                state.citations_text = json_dump_model(getattr(result, 'shortlist', None)
                                                       or getattr(result, 'candidates', None)
                                                       or getattr(result, 'cards', []))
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
            prev19 = self._load_stage_output(19, PaperRevisionOutput)
            final = self.stage_export_publish() if prev19 else None
        else:
            final = self._load_stage_output(22, ExportPublishOutput)

        # 如果 Stage 23 未执行，补跑引文验证
        if self.to_stage >= 23 and (not state.stage or int(state.stage) < 23):
            if final:
                final = self.stage_citation_verify()

        report_path = path.join(self.pj_dir, 'final_report.md')
        if isinstance(final, StageResult):
            write_text(report_path, json_dump_model(final))
            logger.info('流水线结束：%s | 阶段：%s', final.status, final.stage)
            logger.info('最终报告已写入：%s', report_path)
            print(json_dump_model(final))
            return final
        else:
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
    p.add_argument('topic', nargs='?', default='', help='研究题目（位置参数，与 --goal 合并）')
    p.add_argument('-pj', '--project', default='auto_research', help='项目工作目录（也作断点续传根目录）')
    p.add_argument('--max-steps', type=int, default=60, help='阶段执行上限（默认 60）')
    p.add_argument('-mw', '--paper-min-words', type=int, default=8000, help='论文主体最小词数（默认 8000）')
    p.add_argument('-xw', '--paper-max-words', type=int, default=10000, help='论文主体最大词数（默认 10000）')
    p.add_argument('--target-conference', default='neurips_2025', help='目标会议模板（默认 neurips_2025）')
    p.add_argument('-y', '--yes', action='store_true', help='自动通过所有审批点（全自动模式，不强制人工干预）')
    p.add_argument('--from-stage', type=int, default=1, help='断点续传起始阶段编号（默认 1）')
    p.add_argument('--to-stage', type=int, default=23, help='断点续传结束阶段编号（默认 23）')
    p.add_argument('--max-pivots', type=int, default=2, help='最大 PIVOT 次数（默认 2）')
    p.set_defaults(func=auto_research_handle)
