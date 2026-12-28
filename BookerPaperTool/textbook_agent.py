# -*- coding: utf-8 -*-
"""
textbook_agent.py —— 封装 textbook 的独立 LLM 调用。
每个方法对应 textbook_pmt.py 中的一个提示词，返回结构化结果或文本。
"""

import yaml
import json
import json_repair
import shutil
import warnings
from concurrent.futures import ThreadPoolExecutor
from os import path
import os
from typing import *

from .openai import *
from .textbook_models import *
from .textbook_pmt import *
from .util import *
from pydantic import parse_obj_as



SUPPORTED_PAPER_EXTS = {'md', 'markdown', 'tex', 'txt', 'pdf'}

# 单次 claim 验证批量包含的论文数上限；超过则自动分块并行 + 跨块对账
VERIFY_CHUNK_SIZE = 15


class TextbookAgent(ToolsMixin):
    """封装 textbook 的独立 LLM 调用。"""

    def __init__(self, args):
        """初始化工具集：保存参数、配置 OpenAI、并创建项目输出目录。"""
        super(ToolsMixin, self).__init__()
        self.args = args
        self.model = args.oai_model
        self.llm = OpenAIClient.from_args(args)
        self.pj_dir = (
            path.dirname(args.dir) + '_textbook'
            if path.isfile(args.dir) else
            path.abspath(args.dir) + '_textbook'
        )
        self.asset_dir = path.join(self.pj_dir, 'asset')
        os.makedirs(self.pj_dir, exist_ok=True)
        os.makedirs(self.asset_dir, exist_ok=True)

    # ── 工具 ──────────────────────────────────────────────
    # ── IO ──────────────────────────────────────────────
    
    # @cache
    def _list_papers(self, source: str) -> List[str]:
        """列出受支持格式（MD/TEX/TXT/PDF）的论文文件路径。

        若 source 是文件则返回其自身；若是目录则递归收集其中文件。
        """
        result = (
            [source.replace('\\', '/')]
            if path.isfile(source) else
            [
                path.join(root, fname).replace('\\', '/')
                for root, _, files in os.walk(source)
                for fname in sorted(files)
            ]
        )
        result = [f for f in result if extname(f).lower() in SUPPORTED_PAPER_EXTS]
        if not result:
            raise ValueError(f'请提供 MD/TEX/TXT/PDF 文件或所在目录')
        return result

    def list_papers(self):
        """列出 args.dir 下的所有论文文件路径。"""
        return self._list_papers(self.args.dir)

    # @cache
    def read_paper(self, fname: str) -> str:
        """读取论文全文：文本格式直接读，PDF 通过 PyMuPDF 抽取文本。"""
        ext = extname(fname).lower()
        if ext in {'md', 'markdown', 'tex', 'txt'}:
            return read_text(fname)
        if ext == 'pdf':
            try:
                import fitz
            except ImportError as ex:
                raise ValueError('读取 PDF 需要安装 PyMuPDF') from ex
            with fitz.open(fname) as doc:
                return '\n\n'.join(page.get_text() for page in doc)
        raise ValueError(f'不支持的论文格式：{fname}')

    # @cache
    def paper_brief(self, paper_fnames: List[str], limit=500) -> Dict[str, str]:
        """为每篇论文生成前 limit 字符的简报（换行转空格）。"""
        return {
            f: self.read_paper(f)[:limit].replace('\n', ' ')
            for f in paper_fnames
        }

    @staticmethod
    def _json(
        schema: Type[BaseModel], 
        prompt: str, 
        model: str, 
        args
    ) -> BaseModel:
        """调用 LLM 并把 ```json 代码块解析为 pydantic 对象。"""
        return OpenAIClient.from_args(args).ask_chatgpt_retry(
            prompt, model, args,
            parse_output=lambda s: parse_obj_as(schema, json.loads(ext_code_block(s))),
        )

    @staticmethod
    def _text(prompt, model, args):
        """调用 LLM 并提取 [content]...[/content] 中的正文。"""
        return OpenAIClient.from_args(args).ask_chatgpt_retry(
            prompt, model, args,
            parse_output=ext_cont_block,
        )

    # ============================================================
    # 一、概念卡片：单篇论文拆解
    # ============================================================

    def ext_concepts(self, paper_name: str, paper: str) -> List[PaperConcepts]:
        """从单篇论文中抽取核心概念/方法/定理/发现，形成概念卡片。

        每个分块产出一个独立的 PaperConcepts，不再将多个分块合并为一个大包。
        相邻分块之间对重复符号（概念名/方法名/定理名/发现名）做去重。
        调用方可根据返回列表下标构造虚拟文件名 {paper_name}#{chunk_idx}。
        """
        results: List[PaperConcepts] = []

        def parse_output(s):
            data = json_repair.loads(ext_code_block(s))
            if isinstance(data, list):
                # LLM 有时直接返回列表（如只输出 concepts 数组），兼容处理
                if data:
                    first = data[0]
                    if isinstance(first, dict):
                        first['paper'] = paper_name
                        return PaperConcepts(**first)
                return PaperConcepts(
                    desc="", concepts=[], methods=[], theorems=[],
                    findings=[], paper=paper_name, negative_knowledge=[],
                )
            if isinstance(data, dict):
                data.setdefault('paper', paper_name)
            return PaperConcepts(**data)

        step = self.args.text_limit - self.args.text_overlap
        start_page = 1
        seen_symbols: set = set()
        chunk_idx = 0
        for i in range(0, len(paper), step):
            chunk = paper[i: i + self.args.text_limit]
            cache_fname = path.join(
                self.asset_dir,
                'ccpt_' + gen_objs_md5(paper_name, chunk) + '.yaml'
            )
            chunk_res = read_yaml_model(cache_fname, PaperConcepts)
            if not chunk_res:
                prompt = render_prompt(
                    CONCEPT_EXT_PMT,
                    paper=chunk, pname=paper_name,
                    start_page=str(start_page)
                )
                chunk_res: PaperConcepts = self.llm.ask_chatgpt_retry(
                    prompt, self.model, self.args,
                    parse_output=parse_output,
                )
                write_yaml_model(cache_fname, chunk_res)

            # 相邻块去重：按符号名去重，避免同一符号在多个块中重复出现
            deduped_concepts = []
            for c in chunk_res.concepts:
                key = c.name
                if key not in seen_symbols:
                    seen_symbols.add(key)
                    deduped_concepts.append(c)
            deduped_methods = []
            for m in chunk_res.methods:
                key = m.name
                if key not in seen_symbols:
                    seen_symbols.add(key)
                    deduped_methods.append(m)
            deduped_theorems = []
            for t in chunk_res.theorems:
                key = t.name
                if key not in seen_symbols:
                    seen_symbols.add(key)
                    deduped_theorems.append(t)
            deduped_findings = []
            for f in chunk_res.findings:
                key = f.name
                if key not in seen_symbols:
                    seen_symbols.add(key)
                    deduped_findings.append(f)
            chunk_res.concepts = deduped_concepts
            chunk_res.methods = deduped_methods
            chunk_res.theorems = deduped_theorems
            chunk_res.findings = deduped_findings

            results.append(chunk_res)
            start_page += chunk.count('\n')
            chunk_idx += 1
        return results

    def verify_claims(
        self,
        concepts: List[PaperConcepts],
        chunk_size: int = VERIFY_CHUNK_SIZE,
    ) -> Tuple[List[PaperConcepts], List[NegativeKnowledge], List[Dict[str, Any]]]:
        """对概念卡片做跨论文比对验证，返回（升级卡片, 负面知识, 未决项）。

        对每条 claim 做冲突检测、证据充分性检查与复现状态维持，把"已证伪 /
        仅条件成立"的 claim 剥离到负面知识，不静默丢弃。

        规模化设计：
        - 小批量（<= chunk_size）单次调用；
        - 大批量按输入顺序确定性分块，块并行验证后做跨块对账
          （只传 claim 摘要的小 prompt），避免全量卡片塞进单次调用。
        - 块/对账各自独立文件缓存。
        """
        if len(concepts) <= chunk_size:
            r = self._verify_batch(concepts)
            verified = self._merge_verified(concepts, r.verified)
            return verified, list(r.negative_knowledge), list(r.unresolved)

        chunks = [concepts[i:i + chunk_size] for i in range(0, len(concepts), chunk_size)]
        with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
            batch_results = list(pool.map(self._verify_batch, chunks))

        verified: List[PaperConcepts] = []
        negs: List[NegativeKnowledge] = []
        unres: List[Dict[str, Any]] = []
        for chunk, r in zip(chunks, batch_results):
            merged = self._merge_verified(chunk, r.verified)
            verified.extend(merged)
            negs.extend(r.negative_knowledge)
            unres.extend(r.unresolved)

        # 跨块对账（仅 claim 摘要，规模可控）
        recon = self._verify_reconcile(chunks, batch_results)
        negs.extend(recon.negative_knowledge)
        unres.extend(recon.unresolved)
        self._apply_cross_contradictions(verified, recon.cross_contradictions)
        return verified, negs, unres

    def _verify_batch(self, batch: List[PaperConcepts]) -> VerifyResult:
        """单批 claim 验证（带文件缓存）。"""
        cache_fname = path.join(
            self.asset_dir,
            'verify_' + gen_objs_md5(batch) + '.yaml',
        )
        r = read_yaml_model(cache_fname, VerifyResult)
        if r:
            return r
        prompt = render_prompt(CLAIM_VERIFY_PMT, concepts=json_dump_model(batch))
        r: VerifyResult = self._json(VerifyResult, prompt, self.model, self.args)
        write_yaml_model(cache_fname, r)
        return r

    def _verify_reconcile(
        self,
        chunks: List[List[PaperConcepts]],
        batch_results: List[VerifyResult],
    ) -> VerifyReconResult:
        """跨块矛盾检测：只传各块 claim 摘要（小 prompt，带文件缓存）。"""
        summaries = []
        for chunk, r in zip(chunks, batch_results):
            merged = self._merge_verified(chunk, r.verified)
            claims = []
            for c in merged:
                for card in c.findings + c.theorems:
                    claims.append({
                        'paper': c.paper,
                        'name': card.name,
                        'claim': (card.claim or card.desc)[:100],
                        'status': card.verification_status,
                        'contradicts': card.contradicts,
                    })
            summaries.append({
                'papers': [c.paper for c in chunk],
                'claims': claims,
                'negative_knowledge': [
                    {
                        'claim': nk.claim, 'status': nk.status,
                        'evidence': nk.evidence,
                        'source_paper': nk.source_paper, 'page': nk.page,
                    }
                    for nk in r.negative_knowledge
                ],
                'unresolved': r.unresolved,
            })
        cache_fname = path.join(
            self.asset_dir,
            'verify_recon_' + gen_objs_md5(summaries) + '.yaml',
        )
        r = read_yaml_model(cache_fname, VerifyReconResult)
        if r:
            return r
        prompt = render_prompt(CLAIM_VERIFY_RECON_PMT, summaries=json_dump_model(summaries))
        r: VerifyReconResult = self._json(VerifyReconResult, prompt, self.model, self.args)
        write_yaml_model(cache_fname, r)
        return r

    @staticmethod
    def _merge_verified(
        batch: List[PaperConcepts],
        verified: List[PaperConcepts],
    ) -> List[PaperConcepts]:
        """把验证结果对齐回输入批：LLM 遗漏的卡片保持原样，保证覆盖不丢失。

        返回深拷贝，避免下游（如跨块矛盾写回 contradicts）污染输入卡片
        导致下次运行的分块缓存键漂移。
        """
        by_paper = {c.paper: c for c in verified}
        return [by_paper.get(c.paper, c).model_copy(deep=True) for c in batch]

    @staticmethod
    def _apply_cross_contradictions(
        verified: List[PaperConcepts],
        cross: List[Dict[str, Any]],
    ) -> None:
        """把跨块矛盾写回对应卡片的 contradicts（双向）。"""
        if not cross:
            return
        idx = {}
        for c in verified:
            for card in c.findings + c.theorems:
                idx[f'{c.paper}:{card.name}'] = card
        for entry in cross:
            a, b = str(entry.get('a', '')), str(entry.get('b', ''))
            ca, cb = idx.get(a), idx.get(b)
            if ca is None or cb is None:
                continue
            if b not in ca.contradicts:
                ca.contradicts.append(b)
            if a not in cb.contradicts:
                cb.contradicts.append(a)

    # ============================================================
    # 二、论文聚类
    # ============================================================

    def cluster_papers(self, paper_briefs: Dict[str, str]) -> List[PartClus]:
        """根据论文简报将论文聚类为若干分部（PartClus）。

        .. deprecated:: TB-PART-CLUSTER-001
            Part 划分已改为本地聚类算法（textbook_part_cluster.PartClusterer），
            主流程不再调用本方法；仅为外部导入兼容而保留，勿在新代码中使用。
        """
        warnings.warn(
            'TextbookAgent.cluster_papers 已废弃：part 划分改用本地算法 PartClusterer',
            DeprecationWarning, stacklevel=2,
        )
        cache_fname = path.join(
            self.asset_dir,
            'part_' + gen_objs_md5(paper_briefs) + '.yaml'
        )
        r = read_yaml_model(cache_fname, List[PartClus])
        if r: return r
        prompt = render_prompt(
            PAPER_CLUSTER_PMT,
            paper_briefs=json_dump_model(paper_briefs),
            limit=str(self.args.part_limit),
        )
        r: List[PartClus] = self._json(
            List[PartClus], prompt, self.model, self.args
        )
        # 去除空的部分
        r = [pt for pt in r if pt.papers]
        # 保证每个部分的论文数不超过限制
        new_r: List[PartClus] = []
        for pt in r:
            if len(pt.papers) > self.args.part_limit:
                pt_papers = set(pt.papers)
                pt_briefs = {
                    n:v for n, v in paper_briefs.items()
                    if n in pt_papers
                }
                new_r += self.cluster_papers(pt_briefs)
            else:
                new_r.append(pt)
        r = new_r
        # 重新编号
        for i, pt in enumerate(r):
            pt.no = i + 1
        write_yaml_model(cache_fname, r)
        return r

    def fix_cluster(
        self,
        paper_briefs: Dict[str, str],
        parts: List[PartClus],
        problem: str
    ) -> List[PartClus]:
        """根据问题描述（problem）修正已生成的论文聚类结果。

        .. deprecated:: TB-PART-CLUSTER-001
            本地聚类自带零遗漏校验，不存在“LLM 修复分组”路径；
            主流程不再调用本方法，仅为外部导入兼容而保留。
        """
        warnings.warn(
            'TextbookAgent.fix_cluster 已废弃：part 划分改用本地算法 PartClusterer',
            DeprecationWarning, stacklevel=2,
        )
        cache_fname = path.join(
            self.asset_dir,
            'part_fix_' + gen_objs_md5(parts, paper_briefs, problem) + '.yaml'
        )
        r = read_yaml_model(cache_fname, List[PartClus])
        if r: return r
        prompt = render_prompt(
            PAPER_CLUSTER_FIX_PMT,
            paper_briefs=json_dump_model(paper_briefs),
            parts=json_dump_model(parts),
            problem=problem,
        )
        return self._json(List[PartClus], prompt, self.model, self.args)

    def name_parts(
        self,
        parts: List[PartClus],
        representatives: Optional[List[List[str]]] = None,
    ) -> List[PartClus]:
        """用 LLM 为各分部生成短名称（P1，仅 --part-name-llm 开启时调用）。

        只填 title 字段，**不改变 papers 分组**；representatives 为每个部分
        的代表标题/关键词（由 PartClusterer 提供）。LLM 未覆盖或解析失败的分部
        保持规则名称；调用异常由调用方捕获并回退。
        """
        reps = representatives or [[] for _ in parts]
        lines = []
        for pt, rep in zip(parts, reps):
            lines.append(f'部分 {pt.no}：{"；".join(rep) if rep else "（无代表材料）"}')
        prompt = render_prompt(
            PART_NAME_PMT,
            limit=str(len(parts)),
            parts='\n'.join(lines),
        )
        r = self._json(PartNamesResult, prompt, self.model, self.args)
        by_no = {item.no: item.title for item in r.names if item.title}
        for pt in parts:
            title = by_no.get(pt.no)
            if title:
                pt.title = str(title).strip()[:60]
        return parts

    def cluster_papers_chs(self, paper_briefs: Dict[str, str]) -> List[ChapterClus]:
        """根据论文简报将论文聚类为若干章（ChapterClus）。"""
        cache_fname = path.join(
            self.asset_dir,
            'ch_' + gen_objs_md5(paper_briefs) + '.yaml'
        )
        r = read_yaml_model(cache_fname, List[ChapterClus])
        if r: return r
        prompt = render_prompt(
            PAPER_CH_CLUSTER_PMT,
            paper_briefs=json_dump_model(paper_briefs)
        )
        r = self._json(
            List[ChapterClus], prompt, self.model, self.args
        )
        write_yaml_model(cache_fname, r)
        return r

    def fix_cluster_chs(
        self,
        paper_briefs: Dict[str, str],
        chs: List[ChapterClus],
        problem: str
    ) -> List[ChapterClus]:
        """根据问题描述（problem）修正已生成的论文聚类结果。"""
        cache_fname = path.join(
            self.asset_dir,
            'ch_fix_' + gen_objs_md5(chs, paper_briefs, problem) + '.yaml'
        )
        r = read_yaml_model(cache_fname, List[ChapterClus])
        if r: return r
        prompt = render_prompt(
            PAPER_CH_CLUSTER_FIX_PMT,
            paper_briefs=json_dump_model(paper_briefs),
            parts=json_dump_model(chs),
            problem=problem,
        )
        return self._json(List[ChapterClus], prompt, self.model, self.args)

    # ============================================================
    # 三、全书大纲
    # ============================================================

    def gen_ch_outline(
        self,
        struct: List[str],
        concept_cards: List[PaperConcepts],
    ) -> OutlineChapter:
        """根据书籍结构（struct）与概念卡片生成全书章级大纲。"""
        cache_fname = path.join(
            self.asset_dir,
            'outline_' + gen_objs_md5(concept_cards) + '.yaml',
        )
        r = read_yaml_model(cache_fname, OutlineChapter)
        if r: return r
        prompt = render_prompt(
            OUTLINE_PMT,
            struct=json_dump_model(struct),
            concept_cards=json_dump_model(concept_cards),
        )
        r = self._json(
            OutlineChapter,
            prompt, self.model, self.args
        )
        write_yaml_model(cache_fname, r)
        return r

    def fix_ch_outline(
        self,
        outline: OutlineChapter,
        struct: List[str],
        concept_cards: List[PaperConcepts],
        problem: str,
    ) -> OutlineChapter:
        """根据问题描述（problem）修正已生成的全书大纲。"""
        cache_fname = path.join(
            self.asset_dir,
            'outline_fix_' + gen_objs_md5(outline, concept_cards, problem) + '.yaml',
        )
        r = read_yaml_model(cache_fname, OutlineChapter)
        if r: return r
        prompt = render_prompt(
            OUTLINE_FIX_PMT,
            outline=json_dump_model(outline),
            struct=json_dump_model(struct),
            concept_cards=json_dump_model(concept_cards),
            problem=problem,
        )
        r =  self._json(
            OutlineChapter,
            prompt, self.model, self.args
        )
        write_yaml_model(cache_fname, r)
        return r

    # ============================================================
    # 四、章节细纲
    # ============================================================

    def gen_concept_anls_detail(
        self,
        i: int,
        outline_curr: OutlineChapter,
        outline_prev: OutlineChapter,
        outline_next: OutlineChapter,
        paper_desc: List[PaperConcepts],
    ) -> ConceptAnlsResult:
        """针对第 i 章做概念分析，产出知识单元（ConceptUnit）列表。"""
        cache_fname = path.join(
            self.asset_dir,
            'detail_ccpt_' + gen_objs_md5(outline_curr, paper_desc, i) + '.yaml',
        )
        r = read_yaml_model(cache_fname, ConceptAnlsResult)
        if r: return r
        prompt = render_prompt(
            CONCEPT_ANLS_DETAIL_PMT,
            i=str(i + 1),
            outline_curr=json_dump_model(outline_curr),
            outline_prev=json_dump_model(outline_prev),
            outline_next=json_dump_model(outline_next),
            paper_desc=json_dump_model(paper_desc),
        )
        r = self._json(ConceptAnlsResult, prompt, self.model, self.args)
        write_yaml_model(cache_fname, r)
        return r

    def gen_rest_detail(
        self,
        i: int,
        outline_curr: OutlineChapter,
        outline_prev: OutlineChapter,
        outline_next: OutlineChapter,
        detail: ConceptAnlsResult,
        paper_desc: List[PaperConcepts],
    ) -> RestDetailResult:
        """基于概念分析结果生成第 i 章其余内容（目标/概念图/类比/小结/习题）。"""
        cache_fname = path.join(
            self.asset_dir,
            'detail_rest_' + gen_objs_md5(outline_curr, detail, paper_desc, i) + '.yaml',
        )
        r = read_yaml_model(cache_fname, RestDetailResult)
        if r: return r
        prompt = render_prompt(
            REST_DETAIL_PMT,
            i=str(i + 1),
            outline_curr=json_dump_model(outline_curr),
            outline_prev=json_dump_model(outline_prev),
            outline_next=json_dump_model(outline_next),
            detail=json_dump_model(detail),
            paper_desc=json_dump_model(paper_desc),
        )
        r = self._json(RestDetailResult, prompt, self.model, self.args)
        write_yaml_model(cache_fname, r)
        return r

    def fix_detail(
        self,
        i: int,
        detail: ChapterDetail,
        outline_curr: OutlineChapter,
        outline_prev: OutlineChapter,
        outline_next: OutlineChapter,
        paper_desc: List[PaperConcepts],
        problem: str,
    ) -> ChapterDetail:
        """根据问题描述（problem）修正第 i 章的章节细纲。"""
        cache_fname = path.join(
            self.asset_dir,
            'detail_fix_' + gen_objs_md5(detail, outline_curr, paper_desc, problem) + '.yaml',
        )
        r = read_yaml_model(cache_fname, ChapterDetail)
        if r: return r
        prompt = render_prompt(
            DETAIL_FIX_PMT,
            i=str(i + 1),
            detail=json_dump_model(detail),
            outline_curr=json_dump_model(outline_curr),
            outline_prev=json_dump_model(outline_prev),
            outline_next=json_dump_model(outline_next),
            paper_desc=json_dump_model(paper_desc),
            problem=problem,
        )
        r = self._json(ChapterDetail, prompt, self.model, self.args)
        write_yaml_model(cache_fname, r)
        return r

    # ============================================================
    # 五、章节正文
    # ============================================================

    def gen_body(
        self, i: int,
        outline: List[OutlineChapter],
        detail: ChapterDetail,
        paper_desc: List[PaperConcepts],
    ) -> str:
        """基于章节细纲生成第 i 章的章节正文。"""
        cache_fname = path.join(
            self.asset_dir,
            'body_' + gen_objs_md5(outline, detail, paper_desc, i) + '.md',
        )
        r = read_text(cache_fname)
        if r: return r
        prompt = render_prompt(
            BODY_PMT,
            i=str(i + 1),
            outline=json_dump_model(outline),
            detail=json_dump_model(detail),
            paper_desc=json_dump_model(paper_desc),
        )
        r = self._text(prompt, self.model, self.args)
        write_text(cache_fname, r)
        return r

    def check_body(self, body: str, detail: ChapterDetail) -> str:
        """检查章节正文是否与细纲一致，并返回问题反馈。"""
        cache_fname = path.join(
            self.asset_dir,
            'body_check_' + gen_objs_md5(body, detail) + '.md',
        )
        r = read_text(cache_fname)
        if r: return r
        prompt = render_prompt(BODY_CHK_PMT, body=body, detail=json_dump_model(detail))
        r = self._text(prompt, self.model, self.args)
        write_text(cache_fname, r)
        return r

    def fix_body(self, detail: ChapterDetail, body: str, comment: str, paper_desc: List[PaperConcepts]) -> str:
        """根据检查反馈（comment）修正章节正文。"""
        cache_fname = path.join(
            self.asset_dir,
            'body_fix_' + gen_objs_md5(detail, body, comment, paper_desc) + '.md',
        )
        r = read_text(cache_fname)
        if r: return r
        prompt = render_prompt(
            BODY_FIX_PMT,
            detail=json_dump_model(detail),
            body=body,
            comment=comment,
            paper_desc=json_dump_model(paper_desc),
        )
        r = self._text(prompt, self.model, self.args)
        write_text(cache_fname, r)
        return r

    # ============================================================
    # 六、辅助检查（术语对照 / 跨章一致性 / 引用审计）
    # ============================================================

    def gen_glossary(self, paper: str) -> List[GlossaryEntry]:
        """根据论文内容生成术语对照表（术语/别名/首次出现位置）。"""
        cache_fname = path.join(
            self.asset_dir,
            'glossary_' + gen_objs_md5(paper) + '.yaml',
        )
        r = read_yaml_model(cache_fname, List[GlossaryEntry])
        if r: return r
        prompt = render_prompt(TERM_GLOSSARY_PMT, paper=paper)
        r = self._json(List[GlossaryEntry], prompt, self.model, self.args)
        write_yaml_model(cache_fname, r)
        return r

    def check_consistency(self, previous_chapter: str, current_chapter: str) -> str:
        """检查当前章与上一章之间的术语/口径一致性，并返回问题反馈。"""
        cache_fname = path.join(
            self.asset_dir,
            'consist_check_' + gen_objs_md5(previous_chapter, current_chapter) + '.md',
        )
        r = read_text(cache_fname)
        if r: return r
        prompt = render_prompt(
            CONSISTENCY_CHK_PMT,
            previous_chapters=previous_chapter, current_chapter=current_chapter,
        )
        r = self._text(prompt, self.model, self.args)
        write_text(cache_fname, r)
        return r

    def audit_citations(self, chapter: str, cards: List[ConceptCard]) -> CitationAudit:
        """审计章节中的引用情况，返回引用统计、无支撑观点与缺失概念。"""
        cache_fname = path.join(
            self.asset_dir,
            'audit_' + gen_objs_md5(chapter, cards) + '.yaml',
        )
        r = read_yaml_model(cache_fname, CitationAudit)
        if r: return r
        prompt = render_prompt(
            CITATION_AUDIT_PMT, 
            book=chapter, 
            paper=json_dump_model(cards),
        )
        r = self._json(CitationAudit, prompt, self.model, self.args)
        write_yaml_model(cache_fname, r)
        return r
