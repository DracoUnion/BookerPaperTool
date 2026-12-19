# -*- coding: utf-8 -*-
"""textbook 子命令“验证状态 / 负面知识”链路离线测试。

不访问网络与大模型：验证模型层默认值与旧缓存兼容、大纲/细纲校验逻辑、
提示词占位符渲染，以及 verify_claims 的缓存管线与 run() 编排接线。
"""

import tempfile
import unittest
from argparse import Namespace
from os import path

from BookerPaperTool import textbook
from BookerPaperTool.textbook import TextbookOrchestrator
from BookerPaperTool.textbook_agent import TextbookAgent
from BookerPaperTool.textbook_models import (
    CitationAudit,
    DetailSource,
    FindingCard,
    NegativeKnowledge,
    OutlineChapter,
    OutlineNode,
    OutlineSrc,
    PaperConcepts,
    VerifyReconResult,
    VerifyResult,
)
from BookerPaperTool.textbook_pmt import (
    BODY_CHK_PMT,
    BODY_PMT,
    CITATION_AUDIT_PMT,
    CLAIM_VERIFY_PMT,
    CLAIM_VERIFY_RECON_PMT,
    CONCEPT_ANLS_DETAIL_PMT,
    CONCEPT_EXT_PMT,
    OUTLINE_PMT,
)
from BookerPaperTool.util import (
    gen_objs_md5,
    json_dump_model,
    read_text,
    read_yaml_model,
    render_prompt,
    write_yaml_model,
)


def _llm_args(**kw):
    base = dict(
        model="m", key="k", retry=1, temp=1.0, top_p=None,
        frequency_penalty=None, presence_penalty=None, max_tokens=None,
        host=None, user_agent="ua", no_stream=True, extra_body=None,
        conn_timeout=60, read_timeout=120, repetition_regex="",
        no_think=False, vmodel="", tti_model="", emb="",
        verify_claims=True,
    )
    base.update(kw)
    return Namespace(**base)


def _finding(**over):
    d = dict(name="F1", desc="一句话", excerpt=["原句"])
    d.update(over)
    return FindingCard(**d)


def _card(paper="P001", **over):
    base = dict(paper=paper, desc="概要", concepts=[], methods=[],
                theorems=[], findings=[_finding()], negative_knowledge=[])
    base.update(over)
    return PaperConcepts(**base)


class TestModelDefaults(unittest.TestCase):
    def test_missing_status_defaults(self):
        fc = _finding()
        self.assertEqual(fc.verification_status, "unverified")
        self.assertEqual(fc.confidence, "low")
        self.assertEqual(fc.claim, "")
        self.assertEqual(fc.evidence, "")
        self.assertEqual(fc.independent_replication, "")
        self.assertEqual(fc.contradicts, [])

    def test_no_evidence_forces_low_confidence(self):
        fc = _finding(evidence="", confidence="high", verification_status="reproduced")
        self.assertEqual(fc.confidence, "low")

    def test_evidence_keeps_high_confidence(self):
        fc = _finding(evidence="Table 3", confidence="high")
        self.assertEqual(fc.confidence, "high")

    def test_outline_and_detail_src_default(self):
        self.assertEqual(OutlineSrc(paper="P").verification_status, "unverified")
        self.assertEqual(DetailSource(paper="P", role="origin").verification_status, "unverified")

    def test_negative_knowledge(self):
        nk = NegativeKnowledge(claim="x", status="refuted", evidence="反例")
        self.assertEqual(nk.status, "refuted")
        self.assertEqual(nk.source_paper, "")

    def test_citation_audit_new_fields(self):
        ca = CitationAudit(citation_stats=[], unsupported_claims=[], missing_concepts=[])
        for f in ("unverified_as_fact", "refuted_as_positive",
                  "unresolved_conflicts", "missing_negative_knowledge"):
            self.assertEqual(getattr(ca, f), [])


class TestOldCacheCompat(unittest.TestCase):
    def test_old_yaml_loads_without_new_fields(self):
        old = (
            "paper: P001.pdf\n"
            "desc: 旧概要\n"
            "concepts:\n- name: C1\n  desc: 概念\n  is_original: true\n  excerpt: ['原1']\n"
            "methods:\n- name: M1\n  desc: 方法\n  excerpt: ['原2']\n"
            "theorems:\n- name: T1\n  desc: 主张\n  excerpt: ['原3']\n"
            "findings:\n- name: F1\n  desc: 结论\n  excerpt: ['原4']\n"
        )
        d = tempfile.mkdtemp()
        p = path.join(d, "old.yaml")
        open(p, "w", encoding="utf-8").write(old)
        r = read_yaml_model(p, PaperConcepts)
        self.assertIsNotNone(r)
        self.assertEqual(r.findings[0].verification_status, "unverified")
        self.assertEqual(r.negative_knowledge, [])
        # 写回后仍可回读
        write_yaml_model(p, r)
        r2 = read_yaml_model(p, PaperConcepts)
        self.assertEqual(r2.findings[0].confidence, "low")


class TestOutlineCheck(unittest.TestCase):
    @staticmethod
    def _node(desc, *srcs):
        return OutlineNode(no=1, name="n", desc=desc, role="definition",
                           src=[OutlineSrc(paper=p, role="origin", verification_status=s)
                                for p, s in srcs])

    def test_all_unverified_needs_marker(self):
        o = OutlineChapter(no=1, name="ch", desc="d",
                          nodes=[self._node("描述", ("P1", "unverified"), ("P2", "unverified"))])
        self.assertIn("[待验证]", TextbookOrchestrator._outline_check_problem(o, []))

    def test_mixed_needs_contradiction_marker(self):
        o = OutlineChapter(no=1, name="ch", desc="d",
                          nodes=[self._node("描述", ("P1", "reproduced"), ("P2", "refuted"))])
        self.assertIn("[存在矛盾]", TextbookOrchestrator._outline_check_problem(o, []))

    def test_markers_satisfy(self):
        o1 = OutlineChapter(no=1, name="ch", desc="d",
                            nodes=[self._node("描述 [待验证]", ("P1", "unverified"), ("P2", "unverified"))])
        self.assertEqual(TextbookOrchestrator._outline_check_problem(o1, []), "")
        o2 = OutlineChapter(no=1, name="ch", desc="d",
                            nodes=[self._node("描述 [存在矛盾]", ("P1", "reproduced"), ("P2", "refuted"))])
        self.assertEqual(TextbookOrchestrator._outline_check_problem(o2, []), "")


class TestDetailCheck(unittest.TestCase):
    @staticmethod
    def _detail(sources, excerpts):
        from BookerPaperTool.textbook_models import ChapterDetail, ConceptUnit
        rest = dict(learning_targets=[], concept_map=[], life_analogy=[], summary=[], exercises=[])
        return ChapterDetail(no=1, units=[ConceptUnit(no=1, name="u", points=["为什么"],
                                                       sources=sources, excerpts=excerpts)], **rest)

    @staticmethod
    def _chapter():
        return OutlineChapter(no=1, name="ch", desc="d", nodes=[
            OutlineNode(no=1, name="n", desc="x [待验证]", role="definition",
                        src=[OutlineSrc(paper="P1", role="origin", verification_status="reproduced")])])

    def test_status_mismatch_and_excerpt_flagged(self):
        det = self._detail(
            [DetailSource(paper="P1", role="origin", verification_status="unverified")],
            ["Table 3 shows a five percent improvement over baseline"])
        prob = TextbookOrchestrator._detail_check_problem(self._chapter(), det)
        self.assertIn("verification_status", prob)
        self.assertIn("excerpts", prob)

    def test_consistent_status_and_cond_excerpt_pass(self):
        det = self._detail(
            [DetailSource(paper="P1", role="origin", verification_status="reproduced")],
            ["however, it fails when n is large"])
        self.assertEqual(TextbookOrchestrator._detail_check_problem(self._chapter(), det), "")


class TestPromptRendering(unittest.TestCase):
    def test_data_placeholders_filled(self):
        cards = [_card()]
        rendered = {
            "CONCEPT_EXT": (CONCEPT_EXT_PMT, dict(paper="PAPER", pname="P001"),
                            ["{paper}", "{pname}"]),
            "CLAIM_VERIFY": (CLAIM_VERIFY_PMT, dict(concepts=json_dump_model(cards)),
                             ["{concepts}"]),
            "OUTLINE": (OUTLINE_PMT, dict(struct=json_dump_model(["P001"]),
                                           concept_cards=json_dump_model(cards)),
                        ["{struct}", "{concept_cards}"]),
            "DETAIL": (CONCEPT_ANLS_DETAIL_PMT, dict(i="1",
                                                      outline=json_dump_model(cards[0]),
                                                      paper_desc=json_dump_model(cards)),
                       ["{i}", "{outline}", "{paper_desc}"]),
            "BODY": (BODY_PMT, dict(i="1", outline="O", detail="D", paper_desc="P"),
                     ["{i}", "{outline}", "{detail}", "{paper_desc}"]),
            "BODY_CHK": (BODY_CHK_PMT, dict(detail="D", body="B"), ["{detail}", "{body}"]),
            "CITATION_AUDIT": (CITATION_AUDIT_PMT, dict(book="BK", paper="P"),
                               ["{book}", "{paper}"]),
            "CLAIM_VERIFY_RECON": (CLAIM_VERIFY_RECON_PMT,
                                   dict(summaries=json_dump_model([
                                       {"papers": ["P001"], "claims": [],
                                        "negative_knowledge": [], "unresolved": []}])),
                                   ["{summaries}"]),
        }
        for name, (pmt, kw, phs) in rendered.items():
            out = render_prompt(pmt, **kw)
            for ph in phs:
                self.assertNotIn(ph, out, f"{name}: placeholder {ph} unfilled")

    def test_new_sections_present(self):
        self.assertIn("negative_knowledge", CONCEPT_EXT_PMT)
        self.assertIn("verification_status", OUTLINE_PMT)
        self.assertIn("边界、反例与未解问题", BODY_PMT)
        self.assertIn("边界、反例与未解问题", BODY_CHK_PMT)
        self.assertIn("unverified_as_fact", CITATION_AUDIT_PMT)
        self.assertIn("refuted_as_positive", CITATION_AUDIT_PMT)


class TestVerifyClaimsPipeline(unittest.TestCase):
    def _agent_and_canned(self):
        d = tempfile.mkdtemp()
        agent = TextbookAgent(_llm_args(dir=d))
        canned_verify = VerifyResult(
            verified=[_card(negative_knowledge=[
                NegativeKnowledge(claim="x", status="refuted", evidence="反例",
                                  source_paper="P001")])],
            negative_knowledge=[NegativeKnowledge(claim="y", status="boundary_only",
                                                   evidence="消融失败", source_paper="P002")],
            unresolved=[{"claim": "z", "papers": ["P001", "P002"], "reason": "对立"}])
        canned_recon = VerifyReconResult(
            cross_contradictions=[{"a": "P001:F1", "b": "P003:F1", "note": "结论互斥"}],
            negative_knowledge=[],
            unresolved=[])
        return agent, canned_verify, canned_recon

    def test_cache_roundtrip(self):
        agent, canned_verify, _ = self._agent_and_canned()
        cards = [_card()]
        calls = {"n": 0}

        def fake_json(schema, prompt, model, args_):
            calls["n"] += 1
            return canned_verify

        orig_json = TextbookAgent._json
        TextbookAgent._json = staticmethod(fake_json)
        try:
            v1, n1, u1 = agent.verify_claims(cards)
            self.assertEqual(len(n1), 1)
            self.assertEqual(len(u1), 1)
            self.assertEqual(calls["n"], 1)
            agent.verify_claims(cards)          # 命中缓存，LLM 调用数不变
            self.assertEqual(calls["n"], 1)
            cf = path.join(agent.asset_dir, "verify_" + gen_objs_md5(cards) + ".yaml")
            self.assertTrue(path.isfile(cf))
            loaded = read_yaml_model(cf, VerifyResult)
            self.assertEqual(loaded.negative_knowledge[0].status, "boundary_only")
        finally:
            TextbookAgent._json = orig_json

    def test_chunked_verify_with_reconcile(self):
        agent, canned_verify, canned_recon = self._agent_and_canned()
        cards = [_card(f"P{i:03d}") for i in range(1, 36)]      # 35 篇
        calls = {"n": 0}

        def fake_json(schema, prompt, model, args_):
            calls["n"] += 1
            return canned_verify if schema is VerifyResult else canned_recon

        orig_json = TextbookAgent._json
        TextbookAgent._json = staticmethod(fake_json)
        try:
            verified, negs, unres = agent.verify_claims(cards, chunk_size=10)
            # 4 个块（各带缓存）+ 1 次跨块对账
            self.assertEqual(calls["n"], 5)
            # _merge_verified 保证覆盖不丢失
            self.assertEqual(len(verified), 35)
            # 跨块矛盾双向写回 contradicts
            self.assertIn("P003:F1", verified[0].findings[0].contradicts)
            self.assertIn("P001:F1", verified[2].findings[0].contradicts)
            # 全部命中缓存后再跑，LLM 调用数不变
            agent.verify_claims(cards, chunk_size=10)
            self.assertEqual(calls["n"], 5)
        finally:
            TextbookAgent._json = orig_json


class TestChapterClusterCheck(unittest.TestCase):
    @staticmethod
    def _chs(*specs):
        from BookerPaperTool.textbook_models import ChapterClus
        return [ChapterClus(no=i + 1, title=f"ch{i+1}", desc="d", papers=list(p))
                for i, p in enumerate(specs)]

    def test_clean_passes(self):
        chs = self._chs(["A", "B"], ["C"])
        self.assertEqual(TextbookOrchestrator._chs_check_problem(chs, ["A", "B", "C"]), "")

    def test_empty_chapter_flagged(self):
        chs = self._chs(["A"], [])
        self.assertIn("没有任何素材", TextbookOrchestrator._chs_check_problem(chs, ["A"]))

    def test_cross_chapter_duplicate_flagged(self):
        chs = self._chs(["A", "B"], ["A"])
        self.assertIn("跨章重复", TextbookOrchestrator._chs_check_problem(chs, ["A", "B"]))

    def test_more_chapters_than_papers_flagged(self):
        chs = self._chs(["A"], ["B"], [])
        prob = TextbookOrchestrator._chs_check_problem(chs, ["A", "B"])
        self.assertIn("章数", prob)


class TestRunWiring(unittest.TestCase):
    def test_step_order(self):
        base = tempfile.mkdtemp()
        o = TextbookOrchestrator(_llm_args(dir=base))
        order = []
        o.step_discover_papers = lambda: order.append("discover") or {"P1": "brief"}
        o.step_ext_concepts = lambda pb: order.append("ext") or [_card()]
        o.step_cluster_papers = lambda pb: order.append("cluster") or [
            textbook.PartClus(no=1, title="t", desc="d", papers=["P1"])]
        o.step_verify_claims = lambda cs, pts: order.append("verify") or cs
        o.step_cluster_papers_chs = lambda pt, pb: order.append("chs") or [
            textbook.ChapterClus(no=1, title="t", desc="d", papers=["P1"])]
        o.step_gen_outline = lambda ch, cs: order.append("outline") or [
            OutlineChapter(no=1, name="n", desc="d", nodes=[])]
        o.step_gen_details = lambda ol, cs: order.append("details") or [_detail_dummy()]
        o.step_gen_bodies = lambda ol, dets, cs: order.append("bodies") or ["body"]
        o.run()
        self.assertEqual(order, ["discover", "ext", "cluster", "verify",
                                  "chs", "outline", "details", "bodies"])

    def test_write_book_appends_negative_knowledge(self):
        base = tempfile.mkdtemp()
        o = TextbookOrchestrator(_llm_args(dir=base))
        write_yaml_model(path.join(o.asset_dir, "negative_knowledge.yaml"), [
            NegativeKnowledge(claim="方法X 失效", status="boundary_only",
                              evidence="消融", source_paper="P002", page="14-15")])
        out = o.step_write_book(
            [OutlineChapter(no=1, name="注意力", desc="章描述", nodes=[])],
            [_detail_dummy()], ["第一章正文"])
        md = read_text(out)
        self.assertIn("附录：负面知识与边界", md)
        self.assertIn("方法X 失效", md)

    def test_write_book_appends_unresolved(self):
        base = tempfile.mkdtemp()
        o = TextbookOrchestrator(_llm_args(dir=base))
        write_yaml_model(path.join(o.asset_dir, "unresolved_claims.yaml"), [
            {"claim": "X 与 Y 互斥", "papers": ["P001", "P003"], "reason": "双方证据不足"}])
        out = o.step_write_book(
            [OutlineChapter(no=1, name="注意力", desc="章描述", nodes=[])],
            [_detail_dummy()], ["第一章正文"])
        md = read_text(out)
        self.assertIn("附录：待裁决条目", md)
        self.assertIn("X 与 Y 互斥", md)


def _detail_dummy():
    from BookerPaperTool.textbook_models import ChapterDetail
    return ChapterDetail(no=1, units=[], learning_targets=[], concept_map=[],
                         life_analogy=[], summary=[], exercises=[])


if __name__ == "__main__":
    unittest.main()
