# -*- coding: utf-8 -*-
"""textbook 子命令本地 part 聚类算法（PartClusterer）单元测试。

不访问网络与大模型：覆盖零遗漏/不重叠/容量不变量、全噪声兜底、
固定 seed 可复现，以及 5000 篇标题的内存上限。
"""

import os
import threading
import time
import unittest
from argparse import Namespace

import numpy as np
from sklearn.preprocessing import normalize

from BookerPaperTool.textbook_part_cluster import (
    PART_CLUSTER_VERSION,
    PartClusterer,
    PartClusterError,
)


def _args(**kw):
    base = dict(part_limit=50)
    base.update(kw)
    return Namespace(**base)


def _synthetic_briefs(per_theme=20, n_noise=2):
    """3 个主题各 per_theme 篇 + n_noise 篇互不相关的噪声论文。"""
    themes = [
        '神经网络训练与优化',
        '注意力机制与变换器结构',
        '强化学习序贯决策',
    ]
    briefs = {}
    for ti, th in enumerate(themes):
        for i in range(per_theme):
            briefs[f'd:/papers/t{ti}/{i:03d}.md'] = (
                f'# {th}研究论文{i}：基于深度学习的{th}方法与实践'
            )
    noises = [
        '# 随机森林梯度提升树集成学习特征工程',
        '# 量子计算超导比特纠错码拓扑绝缘体',
        '# 中世纪欧洲货币兑换与汉萨商业同盟',
    ]
    for j, nz in enumerate(noises[:n_noise]):
        briefs[f'd:/papers/x/{900 + j}.md'] = nz
    return briefs


def _assert_full_cover(testcase, parts, briefs):
    all_ids = [p for pt in parts for p in pt.papers]
    testcase.assertEqual(sorted(all_ids), sorted(briefs.keys()), '论文必须恰好出现一次')
    testcase.assertEqual(len(all_ids), len(set(all_ids)), '论文不得重复')
    testcase.assertEqual([pt.no for pt in parts], list(range(1, len(parts) + 1)))
    for pt in parts:
        testcase.assertGreater(len(pt.papers), 0, f'部分 {pt.no} 为空')


class TestPartClusterBasic(unittest.TestCase):
    def test_three_themes_full_cover(self):
        briefs = _synthetic_briefs()
        parts = PartClusterer(_args()).cluster(briefs)
        _assert_full_cover(self, parts, briefs)

    def test_part_limit_enforced(self):
        # 单主题 60 篇相似论文，part_limit=10 → 必须递归/PCA 拆分
        briefs = {
            f'd:/papers/big/{i:03d}.md':
                f'# 深度学习大模型训练论文{i}：分布式优化与混合精度加速实践'
            for i in range(60)
        }
        parts = PartClusterer(_args(part_limit=10)).cluster(briefs)
        _assert_full_cover(self, parts, briefs)
        for pt in parts:
            self.assertLessEqual(len(pt.papers), 10)

    def test_all_noise_no_loss(self):
        # 强制聚类器全输出噪声（-1），验证兜底流水线不丢论文
        briefs = _synthetic_briefs(per_theme=8, n_noise=3)
        c = PartClusterer(_args(part_limit=10))
        c._cluster_labels = lambda X, *a, **k: np.full(X.shape[0], -1)
        parts = c.cluster(briefs)
        _assert_full_cover(self, parts, briefs)
        for pt in parts:
            self.assertLessEqual(len(pt.papers), 10)
        self.assertTrue(c.report['fallback_pca_split'])

    def test_fixed_seed_reproducible(self):
        briefs = _synthetic_briefs()
        p1 = PartClusterer(_args()).cluster(briefs)
        p2 = PartClusterer(_args()).cluster(briefs)
        self.assertEqual(
            [(pt.no, pt.papers) for pt in p1],
            [(pt.no, pt.papers) for pt in p2],
        )

    def test_split_label_collision_no_loss(self):
        # 回归（TB-PART-CLUSTER-001 生产事故）：超大簇拆分产生的新标签若从 0 开始，
        # 会与后续保留组的原标签冲突并覆盖其块，导致整块论文丢失。
        c = PartClusterer(_args(part_limit=10))
        c._init_report(0)
        groups = {
            0: list(range(25)),          # 超大簇：拆成 3 块（新标签会用到 0,1,2）
            1: list(range(100, 105)),    # 保留小簇
            2: list(range(200, 205)),    # 保留小簇
        }
        rng = np.random.RandomState(0)
        X = normalize(rng.normal(size=(300, 8)))
        out = c._split_all_oversized(groups, X)
        all_ids = [i for v in out.values() for i in v]
        expect = sorted(i for v in groups.values() for i in v)
        self.assertEqual(sorted(all_ids), expect, '拆分不得丢失或覆盖任何组')
        for v in out.values():
            self.assertLessEqual(len(v), 10)

    def test_full_paths_preserved(self):
        briefs = _synthetic_briefs(per_theme=6, n_noise=0)
        parts = PartClusterer(_args()).cluster(briefs)
        keys = set(briefs.keys())
        for pt in parts:
            for p in pt.papers:
                self.assertIn(p, keys)
                self.assertNotEqual(p, os.path.basename(p), 'papers 必须保持完整路径')

    def test_edge_cases(self):
        # 空输入
        self.assertEqual(PartClusterer(_args()).cluster({}), [])
        # 单篇论文
        briefs = {'d:/papers/only.md': '# 一篇论文的标题'}
        parts = PartClusterer(_args()).cluster(briefs)
        _assert_full_cover(self, parts, briefs)
        self.assertEqual(parts[0].papers, ['d:/papers/only.md'])

    def test_report_fields(self):
        briefs = _synthetic_briefs()
        c = PartClusterer(_args())
        parts = c.cluster(briefs)
        r = c.report
        self.assertEqual(r['algorithm_version'], PART_CLUSTER_VERSION)
        self.assertEqual(r['paper_total'], len(briefs))
        self.assertEqual(r['final_covered'], len(briefs))
        self.assertEqual(r['part_count'], len(parts))
        self.assertEqual(r['duplicates'], 0)
        self.assertEqual(r['missing'], [])
        self.assertEqual(r['unknown'], [])
        # 噪声去向计数与初始噪声一致
        self.assertEqual(
            r['nearest_assigned'] + r['secondary_assigned'] + r['forced_assigned'] + r['other_pool'],
            r['initial_noise'],
        )

    def test_validate_raises_on_corruption(self):
        # 直接喂一个违反不变量的 parts 列表，确认硬断言抛错
        from BookerPaperTool.textbook_models import PartClus
        briefs = _synthetic_briefs(per_theme=3, n_noise=0)
        c = PartClusterer(_args())
        bad = [PartClus(no=1, title='t', desc='d', papers=list(briefs)[:2])]
        with self.assertRaises(PartClusterError):
            c._validate(bad, briefs)


class TestPartClusterMemory(unittest.TestCase):
    def test_5000_titles_under_1gb(self):
        try:
            import psutil
        except ImportError:
            self.skipTest('psutil 不可用，跳过内存测试')
        briefs = {}
        themes = ['图神经网络', '对比学习', '扩散模型', '联邦隐私计算']
        for i in range(5000):
            th = themes[i % len(themes)]
            briefs[f'd:/papers/big/{i // 100:03d}/{i:05d}.md'] = (
                f'# {th}第{i}号论文：面向大规模语料的高效表示学习与下游任务迁移'
            )
        proc = psutil.Process(os.getpid())
        baseline = proc.memory_info().rss
        peak = [baseline]
        stop = [False]

        def poll():
            while not stop[0]:
                peak[0] = max(peak[0], proc.memory_info().rss)
                time.sleep(0.05)

        t = threading.Thread(target=poll, daemon=True)
        t.start()
        try:
            parts = PartClusterer(_args()).cluster(briefs)
        finally:
            stop[0] = True
            t.join()
        all_ids = [p for pt in parts for p in pt.papers]
        self.assertEqual(sorted(all_ids), sorted(briefs.keys()))
        for pt in parts:
            self.assertLessEqual(len(pt.papers), 50)
        delta_mb = (peak[0] - baseline) / 1024 / 1024
        self.assertLess(peak[0], 1024 ** 3, f'峰值内存超过 1GB（RSS {peak[0] / 1024**3:.2f}GB）')
        print(f'\n[memory] 5000 篇标题聚类峰值 RSS 增量 {delta_mb:.0f}MB')


if __name__ == '__main__':
    unittest.main()