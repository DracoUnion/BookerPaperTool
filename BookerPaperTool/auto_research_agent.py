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

import logging
import os
import re
import xml.etree.ElementTree as ET
from os import path
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel

from .util import gen_objs_md5, read_yaml_model, write_yaml_model, ext_code_block
from .openai import OpenAIClient, request_retry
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
    QUALITY_GATE_PMT, KNOWLEDGE_ARCHIVE_PMT, EXPORT_PUBLISH_PMT, CITATION_VERIFY_PMT, ALIGN_CITATIONS_PMT,
)

logger = logging.getLogger(__name__)

# arXiv Atom 命名空间（tool_search_arxiv 解析用）
_ARXIV_NS = {'a': 'http://www.w3.org/2005/Atom'}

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
        self.model = args.oai_model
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
            topic=topic or self.args.topic,
            domains=domains,
        )

    def stage_problem_decompose(self, topic: str = '', smart_goal: str = '',
                                constraints: str = '') -> ProblemDecomposeOutput:
        return self._call(
            PROBLEM_DECOMPOSE_PMT, ProblemDecomposeOutput, 'problem_decompose',
            topic=topic or self.args.topic,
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
            topic=topic or self.args.topic,
            problem_tree=problem_tree,
        )

    def stage_literature_collect(self, topic: str = '',
                                 plan_text: str = '') -> LiteratureCollectOutput:
        return self._call(
            LITERATURE_COLLECT_PMT, LiteratureCollectOutput, 'literature_collect',
            topic=topic or self.args.topic,
            plan_text=plan_text,
        )

    def stage_literature_screen(self, topic: str = '',
                                domains: str = 'machine-learning',
                                quality_threshold: str = '4.0',
                                candidates_text: str = '') -> LiteratureScreenOutput:
        return self._call(
            LITERATURE_SCREEN_PMT, LiteratureScreenOutput, 'literature_screen',
            topic=topic or self.args.topic,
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
            topic=topic or self.args.topic,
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
            topic=topic or self.args.topic,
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
            topic=topic or self.args.topic,
            analysis=analysis, decision=decision, feedback=feedback,
        )

    def stage_paper_draft(self, outline: str = '', results: str = '',
                          citations: str = '', topic_constraint: str = '',
                          min_words: int = 8000, max_words: int = 10000,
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
            topic=topic or self.args.topic,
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

    # ══════════════════════════════════════════════════════════════════
    # 真实 API 工具（非 LLM 调用，带文件缓存）
    # 由 AutoResearchTools 的 tool_search_arxiv / tool_search_semantic_scholar
    # / tool_validate_citations 提取而来，去掉 tool_ 前缀，方法名对应 search_*
    # 与 validate_*。供编排器在文献发现（Stage 4-6）与引用核验（Stage 23）复用。
    # ══════════════════════════════════════════════════════════════════

    def _api_cache_fname(self, prefix: str, *objs) -> str:
        """真实 API 工具的文件缓存路径（命中则免请求）。"""
        return path.join(self.pj_dir, f'{prefix}_{gen_objs_md5(*objs)}.yaml')

    def search_arxiv(self, query: str, max_results: int = 10,
                     categories: Optional[List[str]] = None) -> PaperSearchResult:
        """检索 arXiv（真实 API），返回论文元数据。不得编造引用。"""
        cache_fname = self._api_cache_fname('arxiv', query, max_results, categories)
        r = read_yaml_model(cache_fname, PaperSearchResult)
        if r:
            return r
        if categories:
            cat_terms = ' OR ALL:'.join(f'cat:{c}' for c in categories)
            search_query = f'(all:"{query}") AND ALL:{cat_terms}'
        else:
            search_query = f'all:"{query}"'
        from urllib.parse import quote
        url = ('http://export.arxiv.org/api/query?'
               f'search_query={quote(search_query)}'
               f'&max_results={max_results}&sortBy=relevance')
        papers: List[Citation] = []
        try:
            resp = request_retry('GET', url, timeout=30)
            root = ET.fromstring(resp.text)
            for entry in root.findall('a:entry', _ARXIV_NS):
                eid = entry.findtext('a:id', default='', namespaces=_ARXIV_NS)
                aid = eid.split('/abs/')[-1]
                title = ' '.join(
                    entry.findtext('a:title', default='', namespaces=_ARXIV_NS).split())
                abstract = ' '.join(
                    entry.findtext('a:summary', default='', namespaces=_ARXIV_NS).split())
                published = entry.findtext('a:published', default='', namespaces=_ARXIV_NS)
                year = int(published[:4]) if published and published[:4].isdigit() else None
                authors = [
                    a.findtext('a:name', default='', namespaces=_ARXIV_NS)
                    for a in entry.findall('a:author', _ARXIV_NS)
                ]
                cats = [
                    c.attrib.get('term', '')
                    for c in entry.findall('a:category', _ARXIV_NS)
                ]
                papers.append(Citation(
                    source_id=aid, title=title, authors=authors, year=year,
                    venue='arXiv', url=f'https://arxiv.org/abs/{aid}',
                    abstract=abstract, categories=cats, verified=True,
                ))
        except Exception as ex:
            logger.warning('arXiv 检索失败：%s', ex)
        result = PaperSearchResult(query=query, papers=papers)
        write_yaml_model(cache_fname, result)
        return result

    def _s2_headers(self) -> Dict[str, str]:
        """可选 Semantic Scholar API key（环境变量 S2_API_KEY），提高限流额度。"""
        key = os.environ.get('S2_API_KEY', '').strip()
        return {'x-api-key': key} if key else {}

    def _s2_request(self, url: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            resp = request_retry('GET', url, params=params,
                                 headers=self._s2_headers(), timeout=30)
            if resp.status_code == 429:
                logger.warning('Semantic Scholar 限流(429)；可用环境变量 '
                               'S2_API_KEY 提高额度。返回空结果。')
                return None
            return resp.json()
        except Exception as ex:
            logger.warning('Semantic Scholar 请求失败：%s', ex)
            return None

    def search_semantic_scholar(self, query: str, limit: int = 10) -> PaperSearchResult:
        """检索 Semantic Scholar（真实 API），返回论文元数据。"""
        cache_fname = self._api_cache_fname('s2', query, limit)
        r = read_yaml_model(cache_fname, PaperSearchResult)
        if r:
            return r
        limit = max(1, min(int(limit or 10), 100))
        papers: List[Citation] = []
        data = self._s2_request(
            'https://api.semanticscholar.org/graph/v1/paper/search',
            {'query': query, 'limit': limit,
             'fields': 'title,authors,year,venue,externalIds,abstract'})
        if data:
            for p in data.get('data', []) or []:
                ext = p.get('externalIds') or {}
                papers.append(Citation(
                    source_id=p.get('paperId', ''),
                    title=p.get('title', ''),
                    authors=[a.get('name', '') for a in (p.get('authors') or [])],
                    year=p.get('year'),
                    venue=p.get('venue', ''),
                    doi=ext.get('DOI', ''),
                    url=ext.get('ArXiv', ''),
                    abstract=p.get('abstract', ''),
                    verified=True,
                ))
        result = PaperSearchResult(query=query, papers=papers)
        write_yaml_model(cache_fname, result)
        return result

    def validate_citations(self, latex: str, bibtex: str) -> CitationValidation:
        """校验 LaTeX 中每个 \\cite 是否有对应 bibtex 条目。"""
        cite_keys = set()
        for grp in re.findall(r'\\cite\{([^}]+)\}', latex or ''):
            for k in grp.split(','):
                k = k.strip()
                if k:
                    cite_keys.add(k)
        bib_keys = set(
            m.strip() for m in re.findall(r'@\w+\s*\{\s*([^,]+)\s*,', bibtex or '')
        )
        missing = sorted(cite_keys - bib_keys)
        unused = sorted(bib_keys - cite_keys)
        valid = not missing
        issues: List[str] = []
        if missing:
            issues.append(f'缺失引用：{", ".join(missing)}')
        if len(cite_keys) == 0 and bibtex.strip():
            issues.append('LaTeX 中未发现任何 \\cite')
        return CitationValidation(
            valid=valid, missing_citations=missing,
            unused_citations=unused, issues=issues,
        )

    def _bib_entries(self, citations: List[Citation]) -> List:
        """去重并为每条真实 Citation 分配 BibTeX key（冲突追加序号）。

        返回 [(key, Citation), ...]，是 key 的唯一来源——build_references_bib
        与 real_refs_lines 都基于它，保证 .bib 与对齐清单里的 key 永远一致。
        """
        out: List = []
        used_keys: set = set()
        seen: set = set()
        for c in citations or []:
            if not (c.title or c.source_id):
                continue
            dedup = (c.source_id or c.title).strip().lower()
            if dedup in seen:
                continue
            seen.add(dedup)
            key = self._bib_key(c)
            base = key
            n = 2
            while key in used_keys:
                key = f'{base}{n}'
                n += 1
            used_keys.add(key)
            out.append((key, c))
        return out

    def build_references_bib(self, citations: List[Citation]) -> str:
        """把真实 Citation 元数据确定性拼成 BibTeX 条目（不经 LLM）。

        每条一个 @article/@misc 条目；无 venue 时用 @misc。key 由 _bib_entries 统一分配。
        """
        entries: List[str] = []
        for key, c in self._bib_entries(citations):
            etype = 'article' if c.venue else 'misc'
            lines = [f'@{etype}{{{key},']
            if c.title:
                lines.append(f'  title = {{{c.title}}}')
            if c.authors:
                lines.append(f"  author = {{{' and '.join(c.authors)}}}")
            if c.year:
                lines.append(f'  year = {{{c.year}}}')
            if c.venue:
                lines.append(f'  journal = {{{c.venue}}}')
            if c.doi:
                lines.append(f'  doi = {{{c.doi}}}')
            if c.url:
                lines.append(f'  url = {{{c.url}}}')
            if c.source_id:
                lines.append(f'  note = {{source_id: {c.source_id}}}')
            lines.append('}')
            entries.append('\n'.join(lines))
        return '\n\n'.join(entries)

    def real_refs_lines(self, citations: List[Citation]) -> str:
        """把真实 Citation 格式化为「key: 标题 (年份)」清单，供 LLM 对齐正文 \\cite。"""
        lines: List[str] = []
        for key, c in self._bib_entries(citations):
            lines.append(f'{key}: {c.title} ({c.year or ""})')
        return '\n'.join(lines)

    def align_citations(self, tex: str = '', real_refs: str = ''
                        ) -> CitationsAlignedOutput:
        """把正文 \\cite 对齐到真实参考文献 key（语义匹配；无对应则删除）。"""
        return self._call(
            ALIGN_CITATIONS_PMT, CitationsAlignedOutput, 'align_citations',
            tex=tex, real_refs=real_refs,
        )

    @staticmethod
    def _bib_key(c: Citation) -> str:
        """从 Citation 元数据派生 BibTeX key：作者姓氏(小写)+年份，否则 source_id。"""
        last = ''
        if c.authors:
            last = c.authors[0].strip().split()[-1]
        year = str(c.year) if c.year else ''
        key = f'{last}{year}' if last else ''
        if not key:
            key = c.source_id or c.title or 'ref'
        return re.sub(r'[^A-Za-z0-9_]', '', key).lower() or 'ref'
