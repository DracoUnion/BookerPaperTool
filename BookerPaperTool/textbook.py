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
from .util import (
    extname,
    ext_code_block,
    ext_cont_block,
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
    def _parts_check_problem(parts: List[PartClus], paper_fnames: List[str]) -> str:
        paper_ids = set(paper_fnames)
        clustered = {p for pt in parts for p in pt.papers}
        missing = sorted(paper_ids - clustered)
        unknown = sorted(clustered - paper_ids)
        prob = ''
        if missing:
            prob += '以下论文未出现在任何分部中：\n' + '\n'.join(missing) + '\n'
        if unknown:
            prob += '以下论文不存在：\n' + '\n'.join(unknown) + '\n'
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
        logger.info('[3] 论文聚类')
        cache_fname = path.join(self.asset_dir, 'parts.yaml')
        parts = read_yaml_model(cache_fname, List[PartClus])
        if parts:
            return parts
        parts = self.agent.cluster_papers(paper_briefs)
        paper_fnames = list(paper_briefs.keys())
        for _ in range(self.check):
            prob = self._parts_check_problem(parts, paper_fnames)
            if not prob:
                logger.info('[3] 聚类校验通过')
                break
            logger.warn(f'[3] 聚类校验失败：\n{prob}')
            parts = self.agent.fix_cluster(paper_briefs, parts, prob)
        write_yaml_model(cache_fname, parts)
        return parts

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
        ch_fnames = ch.papers
        ch_fnames_set = set(ch_fnames)
        ch_cards = [
            c for c in concept_cards
            if path.basename(self.strip_vsuff(c.paper)) in ch_fnames_set
        ]
        outline = self.agent.gen_ch_outline(ch_fnames, ch_cards)
        for _ in range(self.check):
            prob = self._outline_check_problem(outline, ch_cards)
            if not prob:
                logger.info('[4] 大纲校验通过')
                break
            logger.warn(f'[4] 大纲校验失败：\n{prob}')
            outline = self.agent.fix_ch_outline(outline, ch_fnames, ch_cards, prob)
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
            path.basename(p) for p in part.papers
        }
        return [
            c for c in cards
            if path.basename(__class__.strip_vsuff(c.paper)) in papers
        ]

    @staticmethod
    def _cards_in_outline(outline: OutlineChapter, cards: List[PaperConcepts]) -> List[PaperConcepts]:
        papers = {
            path.basename(__class__.strip_vsuff(s.paper))
            for n in outline.nodes
            for s in n.src
        }
        return [
            c for c in cards 
            if path.basename(__class__.strip_vsuff(c.paper)) in papers
        ]

    @staticmethod
    def _cards_in_detail(detail: ChapterDetail, cards: List[PaperConcepts]) -> List[PaperConcepts]:
        papers = {
            path.basename(__class__.strip_vsuff(s.paper))
            for u in detail.units
            for s in u.sources
        }
        return [
            c for c in cards 
            if path.basename(__class__.strip_vsuff(c.paper)) in papers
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

        paper_text = '\n\n'.join(
            self.agent.read_paper(
                self.strip_vsuff(c.paper)) 
            for c in cards_ch
        )
        audit = self.agent.audit_citations(body, paper_text)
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
    parser.set_defaults(func=textbook)
