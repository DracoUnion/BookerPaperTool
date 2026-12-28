# -*- coding: utf-8 -*-
"""textbook 子命令 step_cluster_papers 本地聚类改造的集成测试。

不访问网络与大模型：mock LLM 入口验证 part 划分零 LLM 调用、
章节划分路径未被改动、旧缓存自动失效与新缓存命中、完整路径契约。
"""

import tempfile
import unittest
from argparse import Namespace
from os import path
from unittest import mock

from BookerPaperTool.openai import OpenAIClient
from BookerPaperTool.textbook import TextbookOrchestrator
from BookerPaperTool.textbook_agent import TextbookAgent
from BookerPaperTool.textbook_models import ChapterClus, PartClus
from BookerPaperTool.textbook_part_cluster import (
    PART_CLUSTER_VERSION,
    PartClusterer,
)
from BookerPaperTool.util import read_yaml_model, write_yaml_model


def _args(tmp: str, **kw):
    base = dict(
        dir=tmp, oai_model='m', threads=2, check=1, part_limit=50,
        part_name_llm=False,
    )
    base.update(kw)
    return Namespace(**base)


def _briefs(n_per_theme=8, n_noise=2):
    themes = ['神经网络训练与优化', '注意力机制与变换器', '强化学习决策']
    briefs = {}
    for ti, th in enumerate(themes):
        for i in range(n_per_theme):
            briefs[f'd:/papers/t{ti}/sub/{i:03d}.md'] = (
                f'# {th}论文{i}：基于深度学习的{th}方法与实践'
            )
    for j in range(n_noise):
        briefs[f'd:/papers/x/{900 + j}.md'] = f'# 无关主题杂文{j}：古币鉴定与拓扑绝缘体'
    return briefs


class _OrchTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.args = _args(self.tmp)
        self.orch = TextbookOrchestrator(self.args)
        self.briefs = _briefs()

    def tearDown(self):
        self.orch.pool.shutdown(wait=False)
        self._tmp.cleanup()

    @property
    def asset_dir(self):
        return self.orch.asset_dir

    def assert_cover(self, parts):
        ids = [p for pt in parts for p in pt.papers]
        self.assertEqual(sorted(ids), sorted(self.briefs.keys()))
        self.assertEqual(len(ids), len(set(ids)))


class TestNoLLMForParts(_OrchTestCase):
    def test_llm_cluster_not_called(self):
        # mock LLM 聚类入口抛异常：step_cluster_papers 仍须成功
        with mock.patch.object(
            TextbookAgent, 'cluster_papers',
            side_effect=AssertionError('part 划分不得调用 LLM cluster_papers'),
        ), mock.patch.object(
            TextbookAgent, 'fix_cluster',
            side_effect=AssertionError('part 划分不得调用 LLM fix_cluster'),
        ):
            parts = self.orch.step_cluster_papers(self.briefs)
        self.assert_cover(parts)

    def test_zero_llm_calls_when_naming_off(self):
        # --part-name-llm 关闭时，step_cluster_papers 内 LLM 调用次数为 0
        with mock.patch.object(
            OpenAIClient, 'ask_chatgpt_retry',
            side_effect=AssertionError('命名关闭时不得调用 LLM'),
        ) as m:
            parts = self.orch.step_cluster_papers(self.briefs)
        self.assertEqual(m.call_count, 0)
        self.assert_cover(parts)

    def test_naming_on_only_changes_title(self):
        # --part-name-llm 开启：LLM 仅命名，papers 分组不变
        fake_json = (
            '```json\n{"names": [{"no": 1, "title": "学习范式"}]}\n```'
        )

        def fake_ask(ques, model_name, args_, parse_output=None, **kw):
            # 模拟真实 ask_chatgpt_retry：对返回文本执行 parse_output
            return parse_output(fake_json) if parse_output else fake_json

        with mock.patch.object(
            OpenAIClient, 'ask_chatgpt_retry', side_effect=fake_ask,
        ) as m:
            args2 = _args(self.tmp, part_name_llm=True)
            orch2 = TextbookOrchestrator(args2)
            try:
                parts = orch2.step_cluster_papers(self.briefs)
            finally:
                orch2.pool.shutdown(wait=False)
        self.assertGreater(m.call_count, 0)
        self.assert_cover(parts)
        self.assertEqual(parts[0].title, '学习范式')

    def test_naming_failure_falls_back(self):
        # LLM 命名异常时回退规则名称，不影响聚类结果
        with mock.patch.object(
            OpenAIClient, 'ask_chatgpt_retry',
            side_effect=RuntimeError('boom'),
        ):
            args2 = _args(self.tmp, part_name_llm=True)
            orch2 = TextbookOrchestrator(args2)
            try:
                parts = orch2.step_cluster_papers(self.briefs)
            finally:
                orch2.pool.shutdown(wait=False)
        self.assert_cover(parts)
        for pt in parts:
            self.assertTrue(pt.title.startswith('部分 '))


class TestCacheAndReport(_OrchTestCase):
    def test_old_llm_cache_without_meta_invalidated(self):
        # 旧 LLM 生成的 parts.yaml（无 meta）必须自动失效并重新聚类
        cache_fname = path.join(self.asset_dir, 'parts.yaml')
        stale = [PartClus(no=1, title='旧', desc='旧', papers=list(self.briefs))]
        write_yaml_model(cache_fname, stale)
        parts = self.orch.step_cluster_papers(self.briefs)
        self.assert_cover(parts)
        self.assertGreater(len(parts), 1, '旧缓存应已被本地聚类替换')
        meta = read_yaml_model(
            path.join(self.asset_dir, 'parts_meta.yaml'), None,
        )
        self.assertEqual(meta['algorithm_version'], PART_CLUSTER_VERSION)
        report = read_yaml_model(
            path.join(self.asset_dir, 'part_cluster_report.yaml'), None,
        )
        self.assertEqual(report['final_covered'], len(self.briefs))
        self.assertEqual(report['duplicates'], 0)

    def test_meta_version_mismatch_invalidated(self):
        cache_fname = path.join(self.asset_dir, 'parts.yaml')
        meta_fname = path.join(self.asset_dir, 'parts_meta.yaml')
        write_yaml_model(cache_fname, [PartClus(no=1, title='旧', desc='旧', papers=list(self.briefs))])
        write_yaml_model(meta_fname, {
            'algorithm_version': 'part-cluster-v0',
            'paper_ids_md5': 'x', 'params': {},
        })
        parts = self.orch.step_cluster_papers(self.briefs)
        self.assertGreater(len(parts), 1)

    def test_cache_hit_on_second_run(self):
        self.orch.step_cluster_papers(self.briefs)
        # 第二次运行命中缓存：不再执行聚类
        with mock.patch.object(
            PartClusterer, 'cluster',
            side_effect=AssertionError('缓存命中时不得重新聚类'),
        ):
            parts = self.orch.step_cluster_papers(self.briefs)
        self.assert_cover(parts)

    def test_param_change_invalidates_cache(self):
        self.orch.step_cluster_papers(self.briefs)
        args2 = _args(self.tmp, part_limit=5)
        orch2 = TextbookOrchestrator(args2)
        try:
            parts = orch2.step_cluster_papers(self.briefs)
        finally:
            orch2.pool.shutdown(wait=False)
        for pt in parts:
            self.assertLessEqual(len(pt.papers), 5)


class TestChapterPathUnchanged(_OrchTestCase):
    def test_chs_still_use_llm_agent_and_basename(self):
        # step_cluster_papers_chs 仍调用 agent.cluster_papers_chs（章节划分未改）
        parts = self.orch.step_cluster_papers(self.briefs)
        self.assert_cover(parts)
        captured = {}

        def fake_chs(briefs_pt):
            captured.update(briefs_pt)
            return [ChapterClus(
                no=1, title='章', desc='d', papers=list(briefs_pt.keys()),
            )]

        with mock.patch.object(
            TextbookAgent, 'cluster_papers_chs', side_effect=fake_chs,
        ) as m:
            chs = self.orch.step_cluster_papers_chs(parts, self.briefs)
        self.assertTrue(m.called, '章节划分仍须走 agent.cluster_papers_chs')
        self.assertTrue(chs)
        # PartClus.papers 保持完整路径；chs 阶段按 basename 过滤简报（键仍为完整路径）
        for pt in parts:
            for p in pt.papers:
                self.assertIn(p, self.briefs)
                self.assertNotEqual(p, path.basename(p))
        self.assertEqual(set(captured.keys()), set(self.briefs.keys()))


class TestCheckProblemEnhanced(unittest.TestCase):
    def test_duplicate_empty_oversize_detected(self):
        papers = ['a.md', 'b.md', 'c.md']
        parts = [
            PartClus(no=1, title='t', desc='d', papers=['a.md', 'a.md']),
            PartClus(no=2, title='t', desc='d', papers=[]),
            PartClus(no=3, title='t', desc='d', papers=['b.md', 'c.md']),
        ]
        prob = TextbookOrchestrator._parts_check_problem(parts, papers, part_limit=1)
        self.assertIn('a.md', prob)          # 重复
        self.assertIn('为空', prob)           # 空部分
        self.assertIn('part_limit', prob)     # 超限
        prob2 = TextbookOrchestrator._parts_check_problem(
            [PartClus(no=1, title='t', desc='d', papers=papers)], papers, part_limit=10,
        )
        self.assertEqual(prob2, '')


if __name__ == '__main__':
    unittest.main()