# -*- coding: utf-8 -*-
"""
textbook_part_cluster.py —— textbook 子命令「部分（Part）」划分的本地聚类算法。

替代原 LLM 聚类（TextbookAgent.cluster_papers / fix_cluster），流水线：

    标题提取 → 字符 n-gram → FeatureHasher 哈希（不建词表）
    → TfidfTransformer(L2) → SVD 降维（ARPACK 优先，TruncatedSVD 兜底）→ L2 归一化
    → HDBSCAN（不可用时回退 AgglomerativeClustering，避免显式全量两两距离矩阵）
    → 未分配池 + 兜底分配（最近簇 / 二次聚类 / 强制归属 / 其他-交叉 part）
    → 超大簇递归拆分（超过 part_limit 时）

不变量（返回前硬断言，违反抛 PartClusterError，绝不回退 LLM）：
  1. 每个 PartClus.papers 非空；
  2. no 从 1 连续编号；
  3. 所有 papers 的并集 == set(paper_briefs.keys())；
  4. 两两不重叠，总出现次数 == 论文总数；
  5. 每个 part 论文数 <= part_limit；
  6. papers 保持 paper_briefs 的原始 key（完整路径），不得改成 basename；
  7. 按论文在输入中的最小索引排序后编号，固定 seed 下可复现。
"""

import re
from collections import Counter
from os import path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from .textbook_models import PartClus

# 缓存元数据中的算法版本；版本变化时旧 parts.yaml 自动失效
PART_CLUSTER_VERSION = 'part-cluster-v1'

# AgglomerativeClustering 兜底：cosine 距离超过该阈值不再合并（等价相似度下限 0.4）
_AGG_DISTANCE_THRESHOLD = 0.6

# 噪声二次聚类形成新 part 的最小簇规模（可用 --part-secondary-min 覆盖）
_DEFAULT_SECONDARY_MIN = 3

# 「其他/交叉」part 的哨兵标签前缀
_OTHER_LABEL = '__other__'


class PartClusterError(RuntimeError):
    """本地 part 聚类结果违反零遗漏/不重叠/容量不变量时抛出。"""


class PartClusterer:
    """本地、确定性、内存可控的 part 聚类器（不调用任何 LLM）。

    用法：
        clusterer = PartClusterer(args)
        parts = clusterer.cluster(paper_briefs)   # List[PartClus]
        # clusterer.report 为聚类报告（编排器写入 asset/part_cluster_report.yaml）
        # clusterer.representatives 与各 part 对齐，供可选 LLM 命名使用
    """

    def __init__(self, args):
        self.args = args
        self.params = self.collect_params(args)
        self.part_limit = self.params['part_limit']
        self.report: Dict = {}
        self.representatives: List[List[str]] = []
        self._titles: List[str] = []

    # ── 参数 ────────────────────────────────────────────

    @staticmethod
    def collect_params(args) -> Dict:
        """从命令行参数收集全部聚类参数（含算法版本），用于缓存元数据比对。"""
        return {
            'algorithm_version': PART_CLUSTER_VERSION,
            'algo': str(getattr(args, 'part_algo', '3gram_svd_hdbscan') or '3gram_svd_hdbscan'),
            'ngram': max(2, int(getattr(args, 'part_ngram', 3) or 3)),
            'hash_dim': int(getattr(args, 'part_hash_dim', 262144) or 262144),
            'svd_dim': int(getattr(args, 'part_svd_dim', 128) or 128),
            'min_cluster_size': max(2, int(getattr(args, 'part_min_cluster_size', 5) or 5)),
            'min_samples': max(1, int(getattr(args, 'part_min_samples', 3) or 3)),
            'noise_threshold': float(getattr(args, 'part_noise_threshold', 0.35)),
            'retries': max(0, int(getattr(args, 'part_retries', 2))),
            'max_split_depth': max(1, int(getattr(args, 'part_max_split_depth', 4))),
            'seed': int(getattr(args, 'part_seed', 42)),
            'secondary_min': max(2, int(getattr(args, 'part_secondary_min', _DEFAULT_SECONDARY_MIN))),
            'title_max_chars': max(20, int(getattr(args, 'part_title_max_chars', 300) or 300)),
            'part_limit': max(1, int(getattr(args, 'part_limit', 50) or 50)),
        }

    # ── 主入口 ──────────────────────────────────────────

    def cluster(self, paper_briefs: Dict[str, str]) -> List[PartClus]:
        """将 paper_briefs（key=论文完整路径）聚类为 List[PartClus]。"""
        fnames = list(paper_briefs.keys())
        n = len(fnames)
        self._init_report(n)
        X: Optional[np.ndarray] = None
        if n == 0:
            parts: List[PartClus] = []
            group_lists: List[List[int]] = []
        elif n == 1:
            self._titles = self._extract_titles(paper_briefs)
            group_lists = [[0]]
            parts = self._to_parts(group_lists, fnames)
        else:
            self._titles = self._extract_titles(paper_briefs)
            X, groups, noise = self._initial_clustering()
            # 超大簇拆分（保证 part_limit）
            groups = self._split_all_oversized(groups, X)
            # 噪声兜底（保证零遗漏）
            groups, _other = self._assign_noise(noise, groups, X)
            group_lists = [idxs for _, idxs in groups.items()]
            parts = self._to_parts(group_lists, fnames)
        # 供可选 LLM 命名使用的簇代表（与 parts 顺序对齐）
        self.representatives = self._representatives(group_lists, X)
        self._fill_report_tail(parts)
        self._validate(parts, paper_briefs)
        return parts

    # ── 标题与特征表示 ──────────────────────────────────

    def _extract_titles(self, paper_briefs: Dict[str, str]) -> List[str]:
        """从简报前 title_max_chars 字符提取标题文本；为空时回退为 path.basename。"""
        limit = self.params['title_max_chars']
        titles: List[str] = []
        for fname, brief in paper_briefs.items():
            head = (brief or '').replace('\r', ' ').replace('\n', ' ')
            # 去掉 Markdown 标题前缀与多余空白
            m = re.match(r'^\s*#+\s*(.*)', head)
            text = (m.group(1) if m else head)[:limit].strip()
            if not text:
                text = path.basename(fname)
            titles.append(text)
        return titles

    def _ngram_docs(self, titles: Sequence[str]) -> List[List[str]]:
        """字符级 n-gram，加边界符：^标题$。"""
        ngram = self.params['ngram']
        docs: List[List[str]] = []
        for t in titles:
            s = '^' + t + '$'
            grams = [s[i:i + ngram] for i in range(max(0, len(s) - ngram + 1))]
            docs.append(grams or [s])
        return docs

    def _build_features(self, titles: Sequence[str], svd_dim: Optional[int] = None) -> np.ndarray:
        """3-gram 哈希 → TF-IDF → SVD → L2 归一化，返回低维密集向量。

        SVD 优先走 scipy ARPACK（纯稀疏 matvec，避免 TruncatedSVD 随机化算法
        在 n_features×k 上的密集中间矩阵，5000 篇标题下峰值省约 400MB）；
        固定 seed 的 v0 保证确定性；不收敛或异常时回退 TruncatedSVD。
        """
        svd_dim = int(svd_dim or self.params['svd_dim'])
        docs = self._ngram_docs(titles)
        hasher = FeatureHasher(
            n_features=self.params['hash_dim'],
            input_type='string',
            alternate_sign=True,
        )
        H = hasher.transform(docs)
        del docs
        # 注意：alternate_sign=True 会产生带符号的哈希值，sublinear_tf 的 log
        # 对负数无定义（会产生 NaN），因此此处关闭 sublinear，仅做 L2 归一化。
        tfidf = TfidfTransformer(norm='l2', sublinear_tf=False)
        T = tfidf.fit_transform(H)
        del H
        n = T.shape[0]
        # svds 要求 k < min(n_samples, n_features)
        k = int(min(svd_dim, n - 1, T.shape[1] - 1))
        if k >= 1 and n > 1:
            try:
                from scipy.sparse.linalg import svds
                v0 = np.random.RandomState(self.params['seed']).normal(size=n)
                U, _s, Vt = svds(T, k=k, v0=v0, maxiter=300)
                del Vt  # n_features×k 的大矩阵用完即释放
                X = U * _s
            except Exception:
                X = TruncatedSVD(
                    n_components=k, random_state=self.params['seed'],
                ).fit_transform(T)
        else:
            X = np.asarray(T.todense())
        return normalize(np.asarray(X, dtype=np.float64))

    # ── 聚类 ────────────────────────────────────────────

    def _cluster_labels(
        self, X: np.ndarray, min_cluster_size: int, min_samples: int,
    ) -> np.ndarray:
        """HDBSCAN（-1 为噪声）；不可用时回退 AgglomerativeClustering（无噪声标签）。"""
        try:
            import hdbscan
        except ImportError:
            hdbscan = None
        if hdbscan is not None:
            try:
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=min_cluster_size,
                    min_samples=min_samples,
                    metric='euclidean',
                )
                return np.asarray(clusterer.fit_predict(X))
            except Exception:
                pass
        ac = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=_AGG_DISTANCE_THRESHOLD,
            metric='cosine',
            linkage='average',
        )
        return np.asarray(ac.fit_predict(X))

    def _group_labels(self, labels: np.ndarray) -> Tuple[Dict[int, List[int]], List[int]]:
        """标签 → （簇字典, 噪声索引列表）。"""
        groups: Dict[int, List[int]] = {}
        noise: List[int] = []
        for i, lab in enumerate(labels.tolist()):
            if lab == -1:
                noise.append(i)
            else:
                groups.setdefault(int(lab), []).append(i)
        return groups, noise

    def _initial_clustering(self) -> Tuple[np.ndarray, Dict[int, List[int]], List[int]]:
        """初始聚类 + 参数重试 + 全噪声 PCA 兜底（4.2 / 4.5）。"""
        min_cs = self.params['min_cluster_size']
        min_smp = self.params['min_samples']
        svd_dim = self.params['svd_dim']
        retries = self.params['retries']
        X: Optional[np.ndarray] = None
        for attempt in range(retries + 1):
            X = self._build_features(self._titles, svd_dim=svd_dim)
            labels = self._cluster_labels(X, min_cs, min_smp)
            groups, noise = self._group_labels(labels)
            # 小于 min_cluster_size 的簇并入未分配池（HDBSCAN 下为空操作）
            kept: Dict[int, List[int]] = {}
            for lab in sorted(groups):
                idxs = groups[lab]
                if len(idxs) >= min_cs:
                    kept[lab] = idxs
                else:
                    noise.extend(idxs)
            noise.sort()
            self.report['initial_noise'] = len(noise)
            if kept:
                return X, kept, noise
            # 0 个簇 / 全噪声：降参数重试
            if attempt < retries:
                self.report['retry_attempts'] = attempt + 1
                min_cs = max(2, min_cs - 2)
                min_smp = max(1, min_smp - 1)
                svd_dim = min(svd_dim * 2, self.params['hash_dim'])
        # 重试仍失败：按 SVD 第一主成分排序切分（不调用 LLM）
        self.report['fallback_pca_split'] = True
        if X is None:
            X = self._build_features(self._titles, svd_dim=svd_dim)
        chunks = self._pca_chunk_split(list(range(X.shape[0])), X)
        return X, {i: c for i, c in enumerate(chunks)}, []

    # ── 超大簇拆分（4.4）────────────────────────────────

    def _split_all_oversized(
        self, groups: Dict[int, List[int]], X: np.ndarray,
    ) -> Dict[int, List[int]]:
        new_groups: Dict[int, List[int]] = {}
        # 拆分产生的新标签必须高于所有原有标签，否则会覆盖未处理的保留组（丢论文）
        next_lab = (max(groups.keys()) + 1) if groups else 0
        for lab in sorted(groups):
            idxs = groups[lab]
            if len(idxs) <= self.part_limit:
                new_groups[lab] = idxs
                continue
            self.report['oversized_split'] += 1
            for sub in self._split_group(idxs, X, depth=0):
                new_groups[next_lab] = sub
                next_lab += 1
        return new_groups

    def _split_group(
        self, idxs: List[int], X: np.ndarray, depth: int,
    ) -> List[List[int]]:
        """递归拆分超限簇；到深度上限后按第一主成分连续切分。"""
        if len(idxs) <= self.part_limit:
            return [idxs]
        if depth >= self.params['max_split_depth']:
            return self._pca_chunk_split(idxs, X)
        sub = np.asarray(idxs)
        labels = self._cluster_labels(
            X[sub], self.params['min_cluster_size'], self.params['min_samples'],
        )
        sub_groups: Dict[int, List[int]] = {}
        leftover: List[int] = []
        for j, lab in enumerate(labels.tolist()):
            if lab == -1:
                leftover.append(idxs[j])
            else:
                sub_groups.setdefault(int(lab), []).append(idxs[j])
        result: List[List[int]] = []
        for lab in sorted(sub_groups):
            result.extend(self._split_group(sub_groups[lab], X, depth + 1))
        if leftover:
            # 拆分中的噪声不允许丢失：按主成分切分兜底
            result.extend(self._pca_chunk_split(leftover, X))
        if not result:
            result = self._pca_chunk_split(idxs, X)
        return result

    def _pca_chunk_split(self, idxs: Sequence[int], X: np.ndarray) -> List[List[int]]:
        """按 SVD 第一主成分排序后按 part_limit 连续切分（确定性）。"""
        order = sorted(idxs, key=lambda i: (float(X[i, 0]), i))
        chunks = [order[k:k + self.part_limit] for k in range(0, len(order), self.part_limit)]
        self.report['pca_split_parts'] += len(chunks)
        return chunks

    # ── 噪声兜底（4.3）──────────────────────────────────

    def _assign_noise(
        self, noise: List[int], groups: Dict[int, List[int]], X: np.ndarray,
    ) -> Tuple[Dict[int, List[int]], List[int]]:
        """未分配池兜底：最近簇 → 二次聚类 → 强制归属 → 其他/交叉 part。"""
        if not noise:
            return groups, []
        threshold = self.params['noise_threshold']
        used = {lab: len(idxs) for lab, idxs in groups.items()}
        centroids = self._centroids(groups, X)

        def nearest_with_capacity(i: int, apply_threshold: bool):
            """相似度最高且未满的簇；apply_threshold 时须 >= 阈值。"""
            best_lab, best_sim = None, -2.0
            for lab in sorted(centroids, key=str):
                if used.get(lab, 0) >= self.part_limit:
                    continue
                sim = float(X[i] @ centroids[lab])
                if sim > best_sim:
                    best_lab, best_sim = lab, sim
            if best_lab is None:
                return None
            if apply_threshold and best_sim < threshold:
                return None
            return best_lab

        # 1. 最近簇分配（相似度 >= 阈值且簇未满）
        remaining: List[int] = []
        for i in noise:
            lab = nearest_with_capacity(i, apply_threshold=True)
            if lab is None:
                remaining.append(i)
            else:
                groups[lab].append(i)
                used[lab] += 1
        self.report['nearest_assigned'] = len(noise) - len(remaining)

        # 2. 二次聚类：剩余噪声 >= secondary_min 时在噪声子集上重复表示与聚类
        if len(remaining) >= self.params['secondary_min']:
            remaining = self._secondary_cluster(remaining, groups, used, X)

        # 3. 强制归属：仍剩余的噪声，有簇则强制入最近（未满）簇；否则进「其他/交叉」池
        other_pool: List[int] = []
        for i in remaining:
            lab = nearest_with_capacity(i, apply_threshold=False)
            if lab is None:
                other_pool.append(i)
            else:
                groups[lab].append(i)
                used[lab] += 1
        self.report['forced_assigned'] = len(remaining) - len(other_pool)
        self.report['other_pool'] = len(other_pool)

        # 4.「其他/交叉」part 超限时按第一主成分切分
        if other_pool:
            chunks = (
                self._pca_chunk_split(other_pool, X)
                if len(other_pool) > self.part_limit else [other_pool]
            )
            for k, c in enumerate(chunks):
                groups[f'{_OTHER_LABEL}#{k}'] = c
        return groups, other_pool

    def _secondary_cluster(
        self,
        noise: List[int],
        groups: Dict[int, List[int]],
        used: Dict,
        X: np.ndarray,
    ) -> List[int]:
        """在噪声子集上重复表示与聚类；有效小簇形成新 part，返回仍剩余的噪声。"""
        titles = [self._titles[i] for i in noise]
        Xn = self._build_features(titles)
        min_cs = self.params['secondary_min']
        min_smp = max(1, self.params['min_samples'] - 2)
        labels = self._cluster_labels(Xn, min_cs, min_smp)
        sub_groups: Dict[int, List[int]] = {}
        leftover: List[int] = []
        for j, lab in enumerate(labels.tolist()):
            if lab == -1:
                leftover.append(noise[j])
            else:
                sub_groups.setdefault(int(lab), []).append(noise[j])
        int_keys = [k for k in groups if isinstance(k, int)]
        next_lab = (max(int_keys) if int_keys else -1) + 1
        pos = {idx: j for j, idx in enumerate(noise)}
        formed = 0
        formed_papers = 0
        for lab in sorted(sub_groups):
            member = sub_groups[lab]
            if len(member) < min_cs:
                leftover.extend(member)
                continue
            if len(member) > self.part_limit:
                # 超限新簇：在子集特征上按第一主成分切分为多个 part
                member_pos = [pos[i] for i in member]
                for c in self._pca_chunk_split(member_pos, Xn):
                    groups[next_lab] = [noise[j] for j in c]
                    used[next_lab] = len(c)
                    next_lab += 1
            else:
                groups[next_lab] = member
                used[next_lab] = len(member)
                next_lab += 1
            formed += 1
            formed_papers += len(member)
        self.report['secondary_clusters'] += formed
        self.report['secondary_assigned'] += formed_papers
        return leftover

    def _centroids(self, groups: Dict, X: np.ndarray) -> Dict:
        return {
            lab: normalize(X[idxs].mean(axis=0).reshape(1, -1))[0]
            for lab, idxs in groups.items() if idxs
        }

    # ── 组装与校验 ──────────────────────────────────────

    def _to_parts(
        self, group_lists: List[List[int]], fnames: List[str],
    ) -> List[PartClus]:
        """组 → PartClus：组内按输入索引排序，组间按最小输入索引排序后编号。"""
        group_lists = [sorted(idxs) for idxs in group_lists if idxs]
        group_lists.sort(key=lambda idxs: idxs[0])
        parts: List[PartClus] = []
        for no, idxs in enumerate(group_lists, 1):
            papers = [fnames[i] for i in idxs]
            parts.append(PartClus(
                no=no,
                title=f'部分 {no}',
                desc=f'本地聚类生成的部分，共包含 {len(papers)} 篇论文。',
                papers=papers,
            ))
        return parts

    def _representatives(
        self, group_lists: List[List[int]], X: Optional[np.ndarray],
    ) -> List[List[str]]:
        """每个 part 的代表材料：离质心最近的 5 个标题 + 高频 n-gram 关键词。

        仅供可选的 LLM 命名（--part-name-llm）使用，不参与分组。
        """
        reps: List[List[str]] = []
        ngram = self.params['ngram']
        for idxs in group_lists:
            idxs = sorted(idxs)
            if not idxs:
                reps.append([])
                continue
            if X is not None and len(idxs) > 5:
                centroid = normalize(X[idxs].mean(axis=0).reshape(1, -1))[0]
                sims = X[idxs] @ centroid
                order = np.argsort(-sims, kind='stable')[:5]
                top = [self._titles[idxs[j]][:60] for j in order]
            else:
                top = [self._titles[i][:60] for i in idxs[:5]]
            kw = Counter()
            for i in idxs:
                s = '^' + self._titles[i] + '$'
                kw.update(s[k:k + ngram] for k in range(max(0, len(s) - ngram + 1)))
            kws = ','.join(w for w, _ in kw.most_common(5))
            reps.append(top + [f'关键词：{kws}'])
        return reps

    def _init_report(self, n: int) -> None:
        self.report = {
            'algorithm_version': PART_CLUSTER_VERSION,
            'params': dict(self.params),
            'paper_total': n,
            'retry_attempts': 0,
            'initial_noise': 0,
            'nearest_assigned': 0,
            'secondary_clusters': 0,
            'secondary_assigned': 0,
            'forced_assigned': 0,
            'other_pool': 0,
            'oversized_split': 0,
            'pca_split_parts': 0,
            'fallback_pca_split': False,
            'part_count': 0,
            'final_covered': 0,
            'duplicates': 0,
            'missing': [],
            'unknown': [],
        }

    def _fill_report_tail(self, parts: List[PartClus]) -> None:
        self.report['part_count'] = len(parts)
        self.report['final_covered'] = sum(len(pt.papers) for pt in parts)

    def _validate(self, parts: List[PartClus], paper_briefs: Dict[str, str]) -> None:
        """返回前硬断言：零遗漏、不重叠、非空、编号连续、不超 part_limit。"""
        keys = set(paper_briefs.keys())
        all_ids = [p for pt in parts for p in pt.papers]
        missing = sorted(keys - set(all_ids))
        unknown = sorted(set(all_ids) - keys)
        counter = Counter(all_ids)
        dups = sorted(p for p, c in counter.items() if c > 1)
        empties = [pt.no for pt in parts if not pt.papers]
        overs = [pt.no for pt in parts if len(pt.papers) > self.part_limit]
        nos = [pt.no for pt in parts]
        prob = ''
        if len(all_ids) != len(paper_briefs):
            prob += f'总出现次数 {len(all_ids)} != 论文总数 {len(paper_briefs)}\n'
        if missing:
            prob += '遗漏论文：\n' + '\n'.join(missing) + '\n'
        if unknown:
            prob += '未知论文：\n' + '\n'.join(unknown) + '\n'
        if dups:
            prob += '重复论文：\n' + '\n'.join(dups) + '\n'
        if empties:
            prob += f'空部分：{empties}\n'
        if overs:
            prob += f'超出 part_limit({self.part_limit}) 的部分：{overs}\n'
        if nos != list(range(1, len(parts) + 1)):
            prob += f'编号不连续：{nos}\n'
        self.report['missing'] = missing
        self.report['unknown'] = unknown
        self.report['duplicates'] = len(dups)
        if prob:
            raise PartClusterError('本地 part 聚类违反不变量：\n' + prob)