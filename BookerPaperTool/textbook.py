# -*- coding: utf-8 -*-
"""
textbook.py —— 多篇论文到可溯源教科书的完整编排器。

流程：
1. 读取/抽取多篇论文，形成带页码与原文摘录的概念卡片；
2. 按知识主题聚类论文，并校验论文覆盖；
3. 依据论文聚类、概念卡片和领域综述生成章—知识点大纲；
4. 逐章生成概念解析、学习目标、概念地图、练习等细纲并校验覆盖；
5. 逐章生成正文，执行格式检查、跨章一致性检查和修订；
6. 执行引用审计，合并章节并导出 Markdown/LaTeX/PDF。
"""

import html
import json
import logging
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, Future
from os import path
from typing import Dict, List, Tuple, Optional, Any

import yaml
from pydantic import BaseModel, parse_obj_as

from .openai import logger as oai_logger
from .textbook_agent import TextbookAgent, VERIFY_CHUNK_SIZE
from .textbook_models import *
from .textbook_pmt import *
from .textbook_part_cluster import (
    PART_CLUSTER_VERSION,
    PartClusterError,
    PartClusterer,
)
from .util import (
    extname,
    ext_code_block,
    ext_cont_block,
    md5,
    render_prompt,
    read_yaml_model,
    write_yaml_model,
    read_text,
    write_text,
    gen_objs_md5,
)

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s][%(name)s][%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)



class TextbookMixin:
    """编排器通用校验与持久化辅助。"""

    @staticmethod
    def _parts_check_problem(
        parts: List[PartClus],
        paper_fnames: List[str],
        part_limit: Optional[int] = None,
    ) -> str:
        paper_ids = set(paper_fnames)
        all_ids = [p for pt in parts for p in pt.papers]
        clustered = set(all_ids)
        missing = sorted(paper_ids - clustered)
        unknown = sorted(clustered - paper_ids)
        prob = ''
        if missing:
            prob += '以下论文未出现在任何分部中：\n' + '\n'.join(missing) + '\n'
        if unknown:
            prob += '以下论文不存在：\n' + '\n'.join(unknown) + '\n'
        # 重复检测：同一论文只应归属一个分部
        seen: Dict[str, int] = {}
        for p in all_ids:
            seen[p] = seen.get(p, 0) + 1
        dups = sorted(p for p, n in seen.items() if n > 1)
        if dups:
            prob += '以下论文跨分部重复（同一论文只应归属一个分部）：\n' + '\n'.join(dups) + '\n'
        # 空部分与 part_limit 超限检测
        for pt in parts:
            if not pt.papers:
                prob += f'第 {pt.no} 部分「{pt.title}」为空，需删除或并入相邻部分\n'
            elif part_limit and len(pt.papers) > part_limit:
                prob += (
                    f'第 {pt.no} 部分含 {len(pt.papers)} 篇论文，'
                    f'超过 part_limit（{part_limit}），需拆分\n'
                )
        return prob

    @staticmethod
    def _chs_check_problem(chs: List[ChapterClus], paper_fnames_pt: List[str]) -> str:
        paper_ids = set(paper_fnames_pt)
        clustered = {p for ch in chs for p in ch.papers}
        missing = sorted(paper_ids - clustered)
        unknown = sorted(clustered - paper_ids)
        prob = ''
        if missing:
            prob += '以下论文未出现在任何章中：\n' + '\n'.join(missing) + '\n'
        if unknown:
            prob += '以下论文不存在：\n' + '\n'.join(unknown) + '\n'
        # 结构约束：章数与素材量匹配（无空章、无跨章重复）
        seen: Dict[str, int] = {}
        for ch in chs:
            for p in ch.papers:
                seen[p] = seen.get(p, 0) + 1
            if not ch.papers:
                prob += f'第 {ch.no} 章「{ch.title}」没有任何素材，需删除或并入相邻章\n'
        dups = sorted(p for p, n in seen.items() if n > 1)
        if dups:
            prob += '以下素材跨章重复（同一素材只应归属一章）：\n' + '\n'.join(dups) + '\n'
        if len(chs) > len(paper_ids):
            prob += (
                f'章数（{len(chs)}）超过素材数（{len(paper_ids)}），'
                '素材少于 5 篇时章数不得超过素材数，请合并相近章\n'
            )
        return prob

    @staticmethod
    def _outline_check_problem(outline: OutlineChapter, concept_cards: List[PaperConcepts]) -> str:
        used_papers = {
            src.paper for n in outline.nodes for src in n.src
        }
        all_papers = {c.paper for c in concept_cards}
        missing = sorted(all_papers - used_papers)
        prob = ''
        if missing:
            prob += '以下论文/概念卡片未纳入大纲：\n' + '\n'.join(missing) + '\n'
        # 验证一致性：仅 unverified 来源需 [待验证]；状态不一致需 [存在矛盾]
        for n in outline.nodes:
            statuses = {src.verification_status for src in n.src}
            if statuses == {'unverified'} and '[待验证]' not in n.desc:
                prob += f'知识点「{n.name}」所有来源均为 unverified，但 desc 缺少 [待验证] 标记\n'
            if len(statuses) > 1 and '[存在矛盾]' not in n.desc:
                prob += f'知识点「{n.name}」多个来源 verification_status 不一致（{sorted(statuses)}），但 desc 缺少 [存在矛盾] 标记\n'
        return prob

    @staticmethod
    def _detail_check_problem(chapter: OutlineChapter, detail: ChapterDetail) -> str:
        required = {src.paper for n in chapter.nodes for src in n.src}
        used = {s.paper for u in detail.units for s in u.sources}
        missing = sorted(required - used)
        unknown = used - required
        prob = ''
        if missing:
            prob += '以下论文未在细纲中引用：\n' + '\n'.join(missing) + '\n'
        if unknown:
            prob += '以下论文不存在：\n' + '\n'.join(unknown) + '\n'
        # 验证状态继承：sources[*].verification_status 应与大纲对应 src 保持一致
        outline_vs: Dict[str, set] = {}
        for n in chapter.nodes:
            for src in n.src:
                outline_vs.setdefault(src.paper, set()).add(src.verification_status)
        cond_kw = ('limit', 'condition', 'however', 'fail',
                   '局限', '边界', '条件', '失效', '限制', '约束')
        for u in detail.units:
            for s in u.sources:
                vs = outline_vs.get(s.paper)
                if vs and s.verification_status not in vs:
                    prob += (
                        f'单元「{u.name}」来源 {s.paper} 的 verification_status='
                        f'{s.verification_status} 与大纲 src 不一致（可用 {sorted(vs)}），请继承对齐\n'
                    )
            joined = ' '.join(u.excerpts).lower()
            if u.sources and not any(k in joined for k in cond_kw):
                prob += f'单元「{u.name}」的 excerpts 缺少关于条件/限制的原文摘录（不能只摘正面结论）\n'
        return prob

    def _collect_hdls(self, res_callback=None, write_callback=None) -> None:
        save_step = max(min(len(self.hdls) // 5, 100), 1)
        for i, h in enumerate(self.hdls):
            r = h.result()
            if res_callback: res_callback(r)
            if write_callback and (i % save_step == 0 or i == len(self.hdls) - 1):
                write_callback()
        self.hdls = []

    @staticmethod
    def strip_vsuff(name: str) -> str:
        """去掉虚拟文件名的 #chunk_idx 后缀，还原原始素材名。"""
        return name.rsplit('#', 1)[0] if '#' in name else name


class TextbookOrchestrator(TextbookMixin):
    """编排器：按固定顺序驱动论文→教科书的完整生成流程。

    步骤：
      1. step_discover_papers   读取论文列表与全文
      2. step_ext_concepts      概念卡片（并行 + 缓存）
      3. step_cluster_papers    论文聚类 + 校验
      3.5 step_verify_claims    分 part 的 claim 验证（块内并行 + 跨块对账）+ 负面知识
      4. step_gen_outline       全书大纲 + 校验
      5. step_gen_details       逐章细纲（并行 + 校验）
      6. step_gen_bodies        逐章正文（并行 + 校验）
      7. step_write_book        汇总导出
    """

    def __init__(self, args):
        self.args = args
        self.agent = TextbookAgent(args)
        self.pj_dir = self.agent.pj_dir
        self.asset_dir = self.agent.asset_dir
        self.pool = ThreadPoolExecutor(getattr(args, 'threads', 8))
        self.check = getattr(args, 'check', 3)
        self.hdls: List[Future] = []


    # ── 1. 读取论文 ──────────────────────────────────────────

    def step_discover_papers(self) -> Dict[str, str]:
        logger.info('[1] 读取论文列表与全文')
        cache_fname = path.join(self.asset_dir, 'paper_brief.yaml')
        paper_briefs = read_yaml_model(cache_fname, None)
        if paper_briefs: return paper_briefs
        paper_fnames = self.agent.list_papers()
        paper_briefs = self.agent.paper_brief(paper_fnames)
        write_yaml_model(cache_fname, paper_briefs)
        return paper_briefs

    # ── 2. 概念卡片 ──────────────────────────────────────────

    def step_ext_concepts(self, paper_briefs: Dict[str, str]) -> List[PaperConcepts]:
        logger.info('[2] 生成概念卡片')
        # 扁平化后的虚拟文件元数据列表：[PaperConcepts(paper='a.pdf#0', ...), ...]
        concept_cards: List[PaperConcepts] = []

        def res_callback(tpl):
            idx, card_list = tpl
            concept_cards.extend(card_list)

        for i, fname in enumerate(paper_briefs):
            h = self.pool.submit(self._tr_ext_concepts, i, fname)
            self.hdls.append(h)
            if len(self.hdls) > self.pool._max_workers:
                self._collect_hdls(res_callback)
        self._collect_hdls(res_callback)

        return concept_cards

    def _tr_ext_concepts(self, i: int, fname: str) -> Tuple[int, List[PaperConcepts]]:
        logger.info(f'[2] 抽取论文 {fname} 的概念卡片')
        text = self.agent.read_paper(fname)
        cache_fname = path.join(
            self.asset_dir,
            'ccpt_' + fname.replace('/', '----').replace(':', '-') +  '.yaml'
        )
        desc_list = read_yaml_model(cache_fname, List[PaperConcepts])
        if desc_list is None:
            chunk_results = self.agent.ext_concepts(fname, text)
            desc_list = []
            for chunk_idx, chunk_res in enumerate(chunk_results):
                if len(chunk_results) == 1:
                    virtual_name = fname
                else:
                    virtual_name = f'{fname}#{chunk_idx}'
                chunk_res.paper = virtual_name
                desc_list.append(chunk_res)
            write_yaml_model(cache_fname, desc_list)
        return i, desc_list

    # ── 3.5 分 part 跨论文 claim 验证与负面知识 ────────────

    def step_verify_claims(
        self,
        concepts: List[PaperConcepts],
        parts: List[PartClus],
    ) -> List[PaperConcepts]:
        """按 part 并行做 claim 验证（part 内自动分块 + 跨块对账），汇总负面知识。

        把验证挪到分部聚类之后：冲突检测天然局限在同一 part 内，
        prompt 更小、语义更准，且各 part 之间可并行，避免全量卡片单次调用。
        """
        logger.info(f'[3.5] 分 part 验证与比对 claim，汇总负面知识（{len(parts)} 个 part 并行）')
        chunk_size = getattr(self.args, 'verify_chunk', VERIFY_CHUNK_SIZE)
        results: List[Tuple[List[PaperConcepts], List[NegativeKnowledge], List[Dict[str, Any]]]] = [None] * len(parts)

        def res_callback(res):
            no, v, n, u = res
            results[no] = (v, n, u)

        for i, pt in enumerate(parts):
            h = self.pool.submit(self._tr_verify_claims, i, pt, concepts, chunk_size)
            self.hdls.append(h)
            if len(self.hdls) > self.pool._max_workers:
                self._collect_hdls(res_callback)
        self._collect_hdls(res_callback)

        merged: List[PaperConcepts] = []
        negs_all: List[NegativeKnowledge] = []
        unres_all: List[Dict[str, Any]] = []
        for tpl in results:
            v, n, u = tpl
            merged.extend(v)
            negs_all.extend(n)
            unres_all.extend(u)
        # 汇总卡片层面的负面知识（概念抽取阶段产出），按 (claim, status) 去重
        for c in merged:
            negs_all.extend(c.negative_knowledge)
        seen = set()
        uniq_negs: List[NegativeKnowledge] = []
        for nk in negs_all:
            key = (nk.claim.strip(), nk.status)
            if key not in seen:
                seen.add(key)
                uniq_negs.append(nk)
        write_yaml_model(path.join(self.asset_dir, 'negative_knowledge.yaml'), uniq_negs)
        write_yaml_model(path.join(self.asset_dir, 'unresolved_claims.yaml'), unres_all)
        logger.info(f'[3.5] 负面知识 {len(uniq_negs)} 条、未决项 {len(unres_all)} 条已汇总')
        return merged

    def _tr_verify_claims(
        self,
        i: int,
        part: PartClus,
        concepts: List[PaperConcepts],
        chunk_size: int,
    ) -> Tuple[int, List[PaperConcepts], List[NegativeKnowledge], List[Dict[str, Any]]]:
        cards_pt = self._cards_in_part(part, concepts)
        logger.info(f'[3.5] 验证 part {part.no}（{len(cards_pt)} 张卡片，块大小 {chunk_size}）')
        verified, negs, unres = self.agent.verify_claims(cards_pt, chunk_size=chunk_size)
        return i, verified, negs, unres

    # ── 3. 论文聚类 ──────────────────────────────────────────

    def step_cluster_papers(self, paper_briefs: Dict[str, str]) -> List[PartClus]:
        """Part 划分：本地聚类算法（TB-PART-CLUSTER-001），零 LLM 调用。

        - 聚类完全由 PartClusterer 完成，不调用 agent.cluster_papers/fix_cluster；
        - 缓存带算法版本元数据（parts_meta.yaml），旧 LLM 生成的 parts.yaml 自动失效；
        - 校验失败（遗漏/重复/空部分/超限）抛 PartClusterError，不回退 LLM；
        - --part-name-llm 开启时仅用 LLM 补名称，不改变分组。
        """
        logger.info('[3] 论文聚类（本地算法）')
        cache_fname = path.join(self.asset_dir, 'parts.yaml')
        meta_fname = path.join(self.asset_dir, 'parts_meta.yaml')
        report_fname = path.join(self.asset_dir, 'part_cluster_report.yaml')
        paper_fnames = list(paper_briefs.keys())

        if self._parts_cache_valid(cache_fname, meta_fname, paper_briefs):
            parts = read_yaml_model(cache_fname, List[PartClus])
            if parts:
                logger.info(f'[3] 命中 parts.yaml 缓存（{len(parts)} 个部分）')
                return parts

        clusterer = PartClusterer(self.args)
        parts = clusterer.cluster(paper_briefs)
        part_limit = clusterer.part_limit
        prob = self._parts_check_problem(parts, paper_fnames, part_limit)
        if prob:
            raise PartClusterError(f'本地聚类结果未通过校验：\n{prob}')
        if getattr(self.args, 'part_name_llm', False):
            parts = self._name_parts_safe(clusterer, parts)
            prob = self._parts_check_problem(parts, paper_fnames, part_limit)
            if prob:
                raise PartClusterError(f'命名后分组被改变或校验失败：\n{prob}')

        write_yaml_model(cache_fname, parts)
        write_yaml_model(meta_fname, {
            'algorithm_version': PART_CLUSTER_VERSION,
            'paper_ids_md5': md5('\n'.join(paper_fnames)),
            'params': clusterer.params,
        })
        write_yaml_model(report_fname, clusterer.report)
        logger.info(
            f'[3] 本地聚类完成：{len(parts)} 个部分覆盖 {len(paper_fnames)} 篇论文，'
            f'报告见 {report_fname}'
        )
        return parts

    def _name_parts_safe(
        self, clusterer: PartClusterer, parts: List[PartClus],
    ) -> List[PartClus]:
        """可选 LLM 命名：失败或改变分组时回退规则名称（papers 必须原样）。"""
        try:
            named = self.agent.name_parts(parts, clusterer.representatives)
            if [p.papers for p in named] != [p.papers for p in parts]:
                logger.warning('[3] LLM 命名试图改变分组，已回退规则名称')
                return parts
            return named
        except Exception as ex:
            logger.warning(f'[3] LLM 命名失败，保留规则名称：{ex}')
            return parts

    def _parts_cache_valid(
        self, cache_fname: str, meta_fname: str, paper_briefs: Dict[str, str],
    ) -> bool:
        """parts.yaml 缓存有效性：meta 存在、版本匹配、论文集合与参数一致。

        meta 缺失（旧 LLM 流程产物）、版本不匹配或哈希不匹配时一律失效重聚。
        """
        if not path.isfile(cache_fname):
            return False
        meta = read_yaml_model(meta_fname, None)
        if not isinstance(meta, dict):
            return False
        if meta.get('algorithm_version') != PART_CLUSTER_VERSION:
            return False
        if meta.get('paper_ids_md5') != md5('\n'.join(paper_briefs.keys())):
            return False
        if meta.get('params') != PartClusterer.collect_params(self.args):
            return False
        return True

    def step_cluster_papers_chs(self, parts: List[PartClus], paper_briefs: Dict[str, str]) -> List[ChapterClus]:
        logger.info('[3] 论文章节聚类')
        chs = [[] for _ in range(len(parts))]
        def res_callback(res):
            no, chs_pt = res
            chs[no] = chs_pt
        for i, pt in enumerate(parts):
            paper_fnames_pt = {
                path.basename(p) for p in pt.papers
            }
            paper_briefs_pt = {
                k:v for k, v in paper_briefs.items()
                if path.basename(k) in paper_fnames_pt
            }
            h = self.pool.submit(
                self._tr_cluster_papers_chs,
                i, paper_briefs_pt
            )
            self.hdls.append(h)
            if len(self.hdls) > self.args.threads:
                self._collect_hdls(res_callback)
        
        self._collect_hdls(res_callback)
        chs: List[ChapterClus] = sum(chs, [])
        for i, ch in enumerate(chs):
            ch.no = i + 1
        return chs

    def _tr_cluster_papers_chs(self, no: int, paper_briefs_pt: Dict[str, str]) -> Tuple[int, List[ChapterClus]]:
        logger.info(f'[3] 论文章节聚类 {no + 1}')
        cache_fname = path.join(self.asset_dir, f'chs_{no}.yaml')
        chs = read_yaml_model(cache_fname, List[ChapterClus])
        if chs:
            return no, chs
        chs = self.agent.cluster_papers_chs(paper_briefs_pt)
        paper_fnames_pt = list(paper_briefs_pt.keys())
        for _ in range(self.check):
            prob = self._chs_check_problem(chs, paper_fnames_pt)
            if not prob:
                logger.info('[3] 章校验通过')
                break
            logger.warn(f'[3] 章校验失败：\n{prob}')
            chs = self.agent.fix_cluster_chs(paper_briefs_pt, chs, prob)
        write_yaml_model(cache_fname, chs)
        return no, chs


    # ── 4. 全书大纲 ──────────────────────────────────────────

    def _tr_gen_outline(
        self, idx: int,
        ch: ChapterClus,
        concept_cards: List[PaperConcepts]
    ) -> Tuple[int, OutlineChapter]:
        logger.info(f'[4] 生成全书大纲 {idx + 1}')
        cache_fname = path.join(self.asset_dir, f'outline_{idx}.yaml')
        outline = read_yaml_model(cache_fname, OutlineChapter)
        if outline:
            return idx, outline
        ch_cards = self._cards_in_part(ch, concept_cards)
        outline = self.agent.gen_ch_outline(ch.papers, ch_cards)
        for _ in range(self.check):
            prob = self._outline_check_problem(outline, ch_cards)
            if not prob:
                logger.info('[4] 大纲校验通过')
                break
            logger.warn(f'[4] 大纲校验失败：\n{prob}')
            outline = self.agent.fix_ch_outline(outline, ch.papers, ch_cards, prob)
        write_yaml_model(cache_fname, outline)
        return idx, outline

    def step_gen_outline(
        self, 
        chs: List[ChapterClus], 
        concept_cards: List[PaperConcepts]
    ) -> List[OutlineChapter]:
        logger.info('[4] 生成全书大纲')
        outline: List[OutlineChapter] = [
            None for _ in range(len(chs))
        ]
        def res_callback(tpl):
            idx, ch_outline = tpl
            outline[idx] = ch_outline
        for i, ch in enumerate(chs):
            h = self.pool.submit(
                self._tr_gen_outline,
                i, ch, concept_cards,
            )
            self.hdls.append(h)
            if len(self.hdls) > self.args.threads:
                self._collect_hdls(res_callback)
        
        self._collect_hdls(res_callback)
        return outline

    # ── 5. 逐章细纲（并行）───────────────────────────────────

    def step_gen_details(self, outline: List[OutlineChapter], concept_cards: List[PaperConcepts]) -> List[ChapterDetail]:
        logger.info('[5] 生成逐章细纲')
        details = [None] * len(outline)

        def res_callback(tpl):
            idx, detail = tpl
            details[idx] = detail

        for i, ch in enumerate(outline):
            h = self.pool.submit(self._tr_gen_detail, i, outline, concept_cards)
            self.hdls.append(h)
            if len(self.hdls) > self.pool._max_workers:
                self._collect_hdls(res_callback)
        self._collect_hdls(res_callback)

        write_yaml_model(path.join(self.asset_dir, 'details.yaml'), details)
        return details

    @staticmethod
    def _cards_in_part(part: PartClus, cards: List[PaperConcepts]) -> List[PaperConcepts]:
        papers = {
            p for p in part.papers
        }
        return [
            c for c in cards
            if c.paper in papers
        ]

    @staticmethod
    def _cards_in_outline(outline: OutlineChapter, cards: List[PaperConcepts]) -> List[PaperConcepts]:
        papers = {
            s.paper
            for n in outline.nodes
            for s in n.src
        }
        return [
            c for c in cards 
            if c.paper in papers
        ]

    @staticmethod
    def _cards_in_detail(detail: ChapterDetail, cards: List[PaperConcepts]) -> List[PaperConcepts]:
        papers = {
            s.paper
            for u in detail.units
            for s in u.sources
        }
        return [
            c for c in cards 
            if c.paper in papers
        ]

    def _tr_gen_detail(self, i: int, outline: List[OutlineChapter], concept_cards: List[PaperConcepts]) -> Tuple[int, ChapterDetail]:
        logger.info(f'[5] 编写第{i+1}章细纲')
        cache_fname = path.join(self.asset_dir, f'detail_{i+1:03d}.yaml')
        d = read_yaml_model(cache_fname, ChapterDetail)
        if d:
            return i, d

        cards_ch = self._cards_in_outline(outline[i], concept_cards)
        outline_curr = outline[i]
        outline_prev = None if i == 0 else outline[i - 1]
        outline_next = None if i == len(outline) - 1 else outline[i + 1]
        anls = self.agent.gen_concept_anls_detail(
            i, outline_curr, 
            outline_prev, outline_next, cards_ch,
        )
        rest = self.agent.gen_rest_detail(
            i, outline_curr, outline_prev, 
            outline_next, anls, cards_ch
        )
        detail = ChapterDetail(no=i+1, **anls.dict(), **rest.dict())

        for _ in range(self.check):
            prob = self._detail_check_problem(outline[i], detail)
            if not prob:
                logger.info(f'[5] 细纲 {i+1} 校验通过')
                break
            logger.warn(f'[5] 细纲 {i+1} 校验失败：\n{prob}')
            detail = self.agent.fix_detail(
                i, detail, outline_curr, 
                outline_prev, outline_next,
                cards_ch, prob
            )

        write_yaml_model(cache_fname, detail)
        return i, detail

    # ── 6. 逐章正文（并行）───────────────────────────────────

    def step_gen_bodies(self, outline: List[OutlineChapter], details: List[ChapterDetail], concept_cards: List[PaperConcepts]) -> List[str]:
        logger.info('[6] 生成逐章正文')
        bodies = [None] * len(outline)

        def res_callback(tpl):
            idx, body = tpl
            bodies[idx] = body

        for i,  detail in enumerate(details):
            h = self.pool.submit(self._tr_gen_body, i, outline, detail, concept_cards)
            self.hdls.append(h)
            if len(self.hdls) > self.pool._max_workers:
                self._collect_hdls(res_callback)
        self._collect_hdls(res_callback)

        # 跨章一致性：正文齐备后顺序校验（线程间依赖上一章正文）
        for i in range(1, len(bodies)):
            if not bodies[i] or not bodies[i-1]:
                continue
            cmt2 = self.agent.check_consistency(bodies[i-1], bodies[i])
            if cmt2.strip():
                logger.info(f'[6] 跨章一致性提示（第{i+1}章）：\n{cmt2}')
                cards_ch = self._cards_in_detail(details[i], concept_cards)
                bodies[i] = self.agent.fix_body(details[i], bodies[i], cmt2, cards_ch)
                write_text(path.join(self.pj_dir, f'chapter_{i+1:03d}.md'), bodies[i])
        return bodies

    def _tr_gen_body(self, i: int, outline: List[OutlineChapter], detail: ChapterDetail, concept_cards: List[PaperConcepts]) -> Tuple[int, str]:
        logger.info(f'[6] 编写第{i+1}章正文')
        cache_fname = path.join(self.pj_dir, f'chapter_{i+1:03d}.md')
        body = read_text(cache_fname)
        if body: return i, body

        cards_ch = self._cards_in_detail(detail, concept_cards)
        body = self.agent.gen_body(i, outline, detail, cards_ch)

        for _ in range(self.check):
            cmt = self.agent.check_body(body, detail)
            if '[PERFECT/]' in cmt:
                logger.info(f'[6] 正文 {i+1} 校验通过')
                break
            logger.warn(f'[6] 正文 {i+1} 校验未通过：\n{cmt}')
            body = self.agent.fix_body(detail, body, cmt, cards_ch)

        audit = self.agent.audit_citations(body, cards_ch)
        if audit.unsupported_claims:
            logger.info(f'[6] 引用审计提示无支撑观点：{len(audit.unsupported_claims)} 条')

        write_text(cache_fname, body)
        return i, body

    # ── 7. 汇总导出 ──────────────────────────────────────────

    def step_write_book(
        self,
        outline: List[OutlineChapter],
        details: List[ChapterDetail],
        bodies: List[str],
    ) -> str:
        """汇总导出教科书：逐章 chapter_*.md，再合并为教科书.md并附上负面知识与未决项附录。"""
        logger.info('[7] 汇总导出教科书')

        chapter_mds: List[str] = []
        for i, (ch, body) in enumerate(zip(outline, bodies)):
            body = body or ''
            chapter_mds.append(body)
            ch_fname = path.join(self.pj_dir, f'chapter_{i+1:03d}.md')
            write_text(ch_fname, body)
            logger.info(f'[*] 章节已写入：{ch_fname}')

        # 合并各章正文
        parts: List[str] = ['# 教科书（可溯源）\n']
        parts.append('本教科书由多篇论文自动生成，各章正文详见同目录下的 `chapter_*.md`。\n')
        for i, body in enumerate(chapter_mds):
            parts.append(f'\n## 第 {i+1} 章：{outline[i].name}\n\n{body}\n')

        # 附录：负面知识与边界（来自 claim 验证与跨块对账的汇总）
        negs = read_yaml_model(
            path.join(self.asset_dir, 'negative_knowledge.yaml'),
            List[NegativeKnowledge],
        ) or []
        parts.append('\n## 附录：负面知识与边界\n')
        parts.append(
            '以下主张经跨论文比对被证伪，或仅在特定条件下成立，不应作为正面结论采用：\n'
        )
        if negs:
            for nk in negs:
                page = f'，第 {nk.page} 页' if nk.page else ''
                parts.append(
                    f'- **{nk.claim}** [{nk.status}]：{nk.evidence}'
                    f'（来源：{nk.source_paper}{page}）\n'
                )
        else:
            parts.append('（无）\n')

        # 附录：待裁决条目（跨块对账留下的未决冲突）
        unres = read_yaml_model(
            path.join(self.asset_dir, 'unresolved_claims.yaml'),
            List[Dict[str, Any]],
        ) or []
        parts.append('\n## 附录：待裁决条目\n')
        parts.append(
            '以下条目因多源证据不足或互相冲突，未能在本版教科书中裁决，需人工介入：\n'
        )
        if unres:
            for u in unres:
                papers = u.get('papers', [])
                parts.append(
                    f'- **{u.get("claim", "")}**：涉及 {papers}，原因：{u.get("reason", "")}\n'
                )
        else:
            parts.append('（无）\n')

        book_fname = path.join(self.pj_dir, '教科书.md')
        write_text(book_fname, ''.join(parts))
        logger.info(f'[*] 教科书已写入：{book_fname}')
        return book_fname

    # ── 主流程 ───────────────────────────────────────────────

    def run(self) -> None:
        if not path.exists(self.args.dir):
            raise ValueError('请提供论文文件、论文目录或 ARXIV ID')
        os.makedirs(self.pj_dir, exist_ok=True)
        logger.info(self.args)

        paper_briefs = self.step_discover_papers()
        concept_cards = self.step_ext_concepts(paper_briefs)
        parts = self.step_cluster_papers(paper_briefs)
        if getattr(self.args, 'verify_claims', False):
            concept_cards = self.step_verify_claims(concept_cards, parts)
        else:
            # 未开启 claim 验证：负面知识与未决项为空，下游附录写（无）
            write_yaml_model(path.join(self.asset_dir, 'negative_knowledge.yaml'), [])
            write_yaml_model(path.join(self.asset_dir, 'unresolved_claims.yaml'), [])
        chs = self.step_cluster_papers_chs(parts, paper_briefs)
        outline_chs = self.step_gen_outline(chs, concept_cards)
        details = self.step_gen_details(outline_chs, concept_cards)
        bodies = self.step_gen_bodies(outline_chs, details, concept_cards)
        self.step_write_book(outline_chs, details, bodies)
        logger.info(f'[*] 已完成，目标文件已写入 {self.pj_dir}')



def textbook(args):
    """入口函数：创建编排器并运行。"""
    if args.debug:
        logger.setLevel(logging.DEBUG)
        oai_logger.setLevel(logging.DEBUG)
    TextbookOrchestrator(args).run()


def reg_subparser(subparsers):
    parser = subparsers.add_parser(
        'textbook',
        help='多篇论文到可溯源教科书',
    )
    parser.add_argument('dir', help='论文文件、论文目录或 ARXIV ID（暂以本地文件/目录为主）')
    # 注意：子命令短选项会与全局短选项（-tm/-tp/-ct 等）发生 argparse 前缀歧义，
    # 因此这里一律使用长选项（--threads 而非 -t，--check 而非 -c）。
    parser.add_argument('--threads', type=int, default=8, help='线程数')
    parser.add_argument('--check', type=int, default=3, help='校验次数')
    parser.add_argument('-pl', '--part-limit', type=int, default=50, help='部分大小')
    parser.add_argument('-tl', '--text-limit', type=int, default=35_000, help='单次提示中素材长度上限')
    parser.add_argument('-to', '--text-overlap', type=int, default=500, help='每个分块的素材重叠量')
    parser.add_argument('-vc', '--verify-claims', action='store_true',
                       help='是否执行跨论文 claim 验证与负面知识汇总（关闭则跳过，附录为空）')
    parser.add_argument('--verify-chunk', type=int, default=15,
                       help='claim 验证的分块大小（超过则分块并行 + 跨块对账）')
    # ── part 本地聚类参数（TB-PART-CLUSTER-001）──
    parser.add_argument('--part-algo', default='3gram_svd_hdbscan',
                       help='本地 part 聚类算法（3-gram 哈希 + TF-IDF + SVD + HDBSCAN/聚合聚类）')
    parser.add_argument('--part-ngram', type=int, default=3, help='字符 n-gram 的 n')
    parser.add_argument('--part-hash-dim', type=int, default=262144, help='FeatureHasher 哈希维度')
    parser.add_argument('--part-svd-dim', type=int, default=128, help='TruncatedSVD 降维维度')
    parser.add_argument('--part-min-cluster-size', type=int, default=5, help='HDBSCAN 最小簇规模')
    parser.add_argument('--part-min-samples', type=int, default=3, help='HDBSCAN min_samples')
    parser.add_argument('--part-noise-threshold', type=float, default=0.35,
                       help='噪声点并入最近簇的 cosine 相似度阈值')
    parser.add_argument('--part-retries', type=int, default=2, help='全噪声时的降参重试次数')
    parser.add_argument('--part-max-split-depth', type=int, default=4, help='超大簇递归拆分深度上限')
    parser.add_argument('--part-seed', type=int, default=42, help='随机种子（保证可复现）')
    parser.add_argument('--part-secondary-min', type=int, default=3,
                       help='噪声二次聚类形成新 part 的最小簇规模')
    parser.add_argument('--part-title-max-chars', type=int, default=300,
                       help='从简报提取标题的最大字符数')
    parser.add_argument('--part-name-llm', action='store_true',
                       help='可选：用 LLM 为各 part 生成短名称（仅命名，不参与分组；默认关闭）')
    parser.set_defaults(func=textbook)
