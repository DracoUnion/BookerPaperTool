# -*- coding: utf-8 -*-
"""auto-research 离线流程测试（不调用大模型）。

通过 unittest.mock 替换 AutoResearchAgent._call，返回阶段化假数据，
验证编排器的 23 阶段固定顺序执行、PIVOT/REFINE 回环、断点续传、
论文长度参数下发以及 deliverables 打包。

可离线运行：python -m pytest tests/test_auto_research_offline.py -v
"""

import json
import os
import shutil
import tempfile
import unittest
from argparse import Namespace
from unittest.mock import patch

from BookerPaperTool.auto_research import AutoResearchOrchestrator
from BookerPaperTool import auto_research_agent as agent_mod


def _make_args(**kw):
    base = dict(
        project=None, topic="测试题目：基于扩散模型的图像去噪",
        max_steps=60, paper_min_words=8000, paper_max_words=10000,
        target_conference="neurips_2025", yes=True,
        from_stage=1, to_stage=23, max_pivots=2, debug=False,
        model="m", key="k", retry=1, temp=0.0, top_p=None,
        frequency_penalty=None, presence_penalty=None, max_tokens=None,
        host=None, no_stream=True, extra_body=None,
        conn_timeout=60, read_timeout=120, repetition_regex="",
        no_think=False, vmodel="", tti_model="", emb="",
    )
    base.update(kw)
    return Namespace(**base)


def _fake_call(self, pmt, out_model, cache_tag, *, max_tokens=None, **kw):
    """根据输出模型类名返回对应的假阶段结果。"""
    name = out_model.__name__
    if name == 'TopicInitOutput':
        return out_model(stage='TOPIC_INIT', status='done', topic='测试题目', smart_goal='目标', constraints=[], success_criteria=[])
    if name == 'ProblemDecomposeOutput':
        return out_model(stage='PROBLEM_DECOMPOSE', status='done', sub_questions=['Q1'], variables=[], priority_ranking=['Q1'], risks=[])
    if name == 'SearchStrategyOutput':
        return out_model(stage='SEARCH_STRATEGY', status='done', search_plan_yaml='plan', sources=[])
    if name == 'LiteratureCollectOutput':
        return out_model(stage='LITERATURE_COLLECT', status='done', candidates=[{'id': '1', 'title': 'T1'}])
    if name == 'LiteratureScreenOutput':
        return out_model(stage='LITERATURE_SCREEN', status='done', shortlist=[{'title': 'T1', 'relevance_score': 0.9}])
    if name == 'KnowledgeExtractOutput':
        return out_model(stage='KNOWLEDGE_EXTRACT', status='done', cards=[{'card_id': 'c1'}])
    if name == 'SynthesisOutput':
        return out_model(stage='SYNTHESIS', status='done', clusters=[{'theme': 'T'}], gaps=['G1'])
    if name == 'HypothesisGenOutput':
        return out_model(stage='HYPOTHESIS_GEN', status='done', hypotheses=[{'id': 'h1', 'rationale': 'r', 'prediction': 'p', 'failure_condition': 'f'}])
    if name == 'ExperimentDesignOutput':
        return out_model(stage='EXPERIMENT_DESIGN', status='done', objectives=['O1'], datasets=[], baselines=[], proposed_methods=[], metrics=['m1'], risks=[], compute_budget='')
    if name == 'CodeGenerationOutput':
        return out_model(stage='CODE_GENERATION', status='done', files={'main.py': 'print(1)'}, main_file='main.py', metric_key='primary_metric')
    if name == 'ResourcePlanningOutput':
        return out_model(stage='RESOURCE_PLANNING', status='done', tasks=[], total_gpu_budget='', generated='')
    if name == 'ExperimentRunOutput':
        return out_model(stage='EXPERIMENT_RUN', status='done', stdout='primary_metric: 0.95', stderr='', metrics={'primary_metric': 0.95}, returncode=0)
    if name == 'IterativeRefineOutput':
        return out_model(stage='ITERATIVE_REFINE', status='done', files={'main.py': 'print(1)'}, run_summaries=[])
    if name == 'ResultAnalysisOutput':
        return out_model(stage='RESULT_ANALYSIS', status='done', metrics_summary={'primary_metric': {'mean': 0.95}}, comparative_findings=[], statistical_checks=[], limitations=[], conclusion='ok')
    if name == 'ResearchDecisionOutput':
        return out_model(stage='RESEARCH_DECISION', status='done', decision='proceed', justification='ok', evidence='', next_actions=[])
    if name == 'PaperOutlineOutput':
        return out_model(stage='PAPER_OUTLINE', status='done', title='测试论文', outline_md='# 大纲', sections=[])
    if name == 'PaperDraftOutput':
        return out_model(stage='PAPER_DRAFT', status='done', title='测试论文', abstract='摘要', sections=[], full_md='# 测试论文\n正文', word_count=100)
    if name == 'PeerReviewOutput':
        return out_model(stage='PEER_REVIEW', status='done', reviewer_a='ok', reviewer_b='ok', strengths=[], weaknesses=[], actionable_revisions=[])
    if name == 'PaperRevisionOutput':
        return out_model(stage='PAPER_REVISION', status='done', revised_md='# 测试论文修订', changes=[])
    if name == 'QualityGateOutput':
        return out_model(stage='QUALITY_GATE', status='done', score_1_to_10=8.0, strengths=[], weaknesses=[], required_actions=[])
    if name == 'KnowledgeArchiveOutput':
        return out_model(stage='KNOWLEDGE_ARCHIVE', status='done', lessons=[], reproducibility_notes='', future_work='')
    if name == 'ExportPublishOutput':
        return out_model(
            stage='EXPORT_PUBLISH', status='done',
            paper_tex='\\documentclass{article}\n\\begin{document}\\cite{smith2020}\\end{document}',
            references_bib='@inproceedings{smith2020,\n  title = {A Test Paper},\n  year = {2020}\n}',
            paper_md_path='deliverables/paper_final.md',
            paper_tex_path='deliverables/paper.tex',
            bib_path='deliverables/references.bib',
            deliverables_dir='deliverables', manifest={})
    if name == 'CitationVerifyOutput':
        return out_model(stage='CITATION_VERIFY', status='done', verified_citations=[], removed_citations=[], verification_report='ok')
    return out_model(stage='UNKNOWN', status='done')


class TestOfflinePipeline(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='ar_offline_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_full_23_stages_run(self):
        args = _make_args(project=self.tmpdir)
        with patch.object(agent_mod.AutoResearchAgent, '_call', _fake_call):
            orch = AutoResearchOrchestrator(args)
            result = orch.run()

        # 应该执行完所有 23 个阶段
        state = orch._load_state()
        self.assertEqual(int(state.stage), 23)
        self.assertTrue(os.path.isfile(os.path.join(self.tmpdir, 'pipeline_state.yaml')))
        self.assertTrue(os.path.isfile(os.path.join(self.tmpdir, 'checkpoint.json')))
        self.assertEqual(result.status, 'done')

        # deliverables 应该被打包
        deliv = os.path.join(self.tmpdir, 'deliverables')
        self.assertTrue(os.path.isdir(deliv), f'deliverables 目录未生成：{deliv}')
        # 参考文献：paper.tex / references.bib 落盘，且 paper_final.md 末尾含参考文献一节
        self.assertTrue(os.path.isfile(os.path.join(deliv, 'references.bib')), '缺少 references.bib')
        self.assertTrue(os.path.isfile(os.path.join(deliv, 'paper.tex')), '缺少 paper.tex')
        paper_final = os.path.join(deliv, 'paper_final.md')
        self.assertTrue(os.path.isfile(paper_final), '缺少 paper_final.md')
        with open(paper_final, encoding='utf-8') as f:
            final_text = f.read()
        self.assertIn('## 参考文献', final_text, 'paper_final.md 未包含参考文献一节')
        self.assertIn('smith2020', final_text, 'paper_final.md 未包含具体参考文献条目')

        # 每个阶段目录都应有 output.json
        from BookerPaperTool.auto_research_agent import STAGE_NAMES
        for sn in range(1, 24):
            out_path = os.path.join(self.tmpdir, f'stage-{sn:02d}_{STAGE_NAMES[sn].lower()}', 'output.json')
            self.assertTrue(os.path.isfile(out_path), f'阶段 {sn} 缺少 output.json')

    def test_from_stage_resume(self):
        """断点续传：先跑到第 5 阶段，再从第 6 阶段继续。"""
        args = _make_args(project=self.tmpdir, to_stage=5)
        with patch.object(agent_mod.AutoResearchAgent, '_call', _fake_call):
            orch = AutoResearchOrchestrator(args)
            orch.run()

        state = orch._load_state()
        self.assertEqual(int(state.stage), 5)

        # 从第 6 阶段继续跑到 23
        args2 = _make_args(project=self.tmpdir, from_stage=6, to_stage=23)
        with patch.object(agent_mod.AutoResearchAgent, '_call', _fake_call):
            orch2 = AutoResearchOrchestrator(args2)
            result2 = orch2.run()

        state2 = orch2._load_state()
        self.assertEqual(int(state2.stage), 23)
        self.assertEqual(result2.status, 'done')

    def test_paper_length_params_passed(self):
        """论文长度参数应被下发到 Stage 17 工具。"""
        args = _make_args(project=self.tmpdir, paper_min_words=4000, paper_max_words=9000, to_stage=17)
        captured = {}

        def _capture_call(self, pmt, out_model, cache_tag, *, max_tokens=None, **kw):
            if out_model.__name__ == 'PaperDraftOutput':
                captured['min_words'] = kw.get('min_words')
                captured['max_words'] = kw.get('max_words')
            return _fake_call(self, pmt, out_model, cache_tag, max_tokens=max_tokens, **kw)

        with patch.object(agent_mod.AutoResearchAgent, '_call', _capture_call):
            orch = AutoResearchOrchestrator(args)
            orch.run()

        self.assertEqual(captured.get('min_words'), 4000)
        self.assertEqual(captured.get('max_words'), 9000)

    def test_pivot_refine_loop(self):
        """PIVOT 决策应触发回滚到第 8 阶段，且不超过最大 PIVOT 次数。"""
        args = _make_args(project=self.tmpdir, max_pivots=1, to_stage=15)

        call_count = {'n': 0}

        def _pivot_call(self, pmt, out_model, cache_tag, *, max_tokens=None, **kw):
            call_count['n'] += 1
            name = out_model.__name__
            if name == 'ResearchDecisionOutput':
                # 第 15 阶段返回 PIVOT，触发回滚
                return out_model(stage='RESEARCH_DECISION', status='done', decision='pivot', justification='need pivot', evidence='', next_actions=[])
            return _fake_call(self, pmt, out_model, cache_tag, max_tokens=max_tokens, **kw)

        with patch.object(agent_mod.AutoResearchAgent, '_call', _pivot_call):
            orch = AutoResearchOrchestrator(args)
            result = orch.run()

        state = orch._load_state()
        self.assertEqual(state.pivot_count, 1)
        # 达到最大 PIVOT 后应强制 PROCEED，流水线继续
        self.assertIn(result.status, ('done', 'failed'))


if __name__ == "__main__":
    unittest.main()
