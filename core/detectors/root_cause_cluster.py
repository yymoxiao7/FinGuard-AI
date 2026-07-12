"""
根因聚类检测器。

对差异描述做文本向量化 + 聚类，将大量差异聚成几类根因。

输入 DataFrame 预期包含：
    description, discrepancy_type, severity 等
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class RootCauseClusterDetector(BaseDetector):
    """
    根因聚类。

    支持算法：
        - kmeans: K-Means 聚类
        - hdbscan: HDBSCAN 密度聚类（需安装 hdbscan）
    """

    def __init__(
        self,
        text_col: str = "description",
        discrepancy_type_col: str = "discrepancy_type",
        severity_col: str = "severity",
        algorithm: str = "kmeans",
        n_clusters: int = 5,
        top_n: int = 5,
        min_cluster_size: int = 3,
        vectorizer: str = "tfidf",
    ) -> None:
        self.text_col = text_col
        self.discrepancy_type_col = discrepancy_type_col
        self.severity_col = severity_col
        self.algorithm = algorithm.lower()
        self.n_clusters = n_clusters
        self.top_n = top_n
        self.min_cluster_size = min_cluster_size
        self.vectorizer = vectorizer.lower()

    @property
    def name(self) -> str:
        return "RootCauseClusterDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty:
            return []

        if self.text_col not in data.columns:
            return []

        df = data.copy()
        df[self.text_col] = df[self.text_col].fillna("").astype(str)
        texts = df[self.text_col].tolist()

        if len(texts) < self.min_cluster_size:
            return []

        # 文本向量化
        vectors = self._vectorize(texts)
        if vectors is None or vectors.shape[0] == 0:
            return []

        # 聚类
        if self.algorithm == "kmeans":
            labels = self._kmeans_cluster(vectors)
        elif self.algorithm == "hdbscan":
            labels = self._hdbscan_cluster(vectors)
        else:
            logger = logging.getLogger(__name__)
            logger.warning(f"Unknown root cause algorithm: {self.algorithm}, fallback to kmeans")
            labels = self._kmeans_cluster(vectors)

        if labels is None:
            return []

        df["cluster"] = labels

        # 生成聚类结果
        alerts = []
        unique_labels = sorted(set(labels))
        if -1 in unique_labels:
            unique_labels.remove(-1)

        for cluster_id in unique_labels[: self.top_n]:
            cluster_df = df[df["cluster"] == cluster_id]
            if len(cluster_df) < self.min_cluster_size:
                continue

            # 提取代表性描述（最长公共子串简化版：找包含关键词最多的）
            representative = self._representative_text(cluster_df[self.text_col].tolist())
            sample = cluster_df.head(3).to_dict(orient="records")

            severity_counts = {}
            if self.severity_col in cluster_df.columns:
                severity_counts = cluster_df[self.severity_col].value_counts().to_dict()

            alerts.append(
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="ROOT_CAUSE_CLUSTER",
                    severity=Severity.P1,
                    confidence=min(0.9, len(cluster_df) / max(len(df), 1)),
                    description=(
                        f"根因聚类 (cluster={cluster_id}): {representative[:80]}，"
                        f"共 {len(cluster_df)} 条差异"
                    ),
                    suggested_action="按聚类结果批量处理同类差异",
                    score=float(len(cluster_df)),
                    metadata={
                        "cluster_id": int(cluster_id),
                        "cluster_size": len(cluster_df),
                        "representative_text": representative,
                        "severity_counts": severity_counts,
                        "algorithm": self.algorithm,
                        "vectorizer": self.vectorizer,
                    },
                    affected_records=sample,
                )
            )

        return alerts

    def _vectorize(self, texts: list[str]) -> np.ndarray | None:
        """文本向量化。"""
        try:
            if self.vectorizer == "tfidf":
                from sklearn.feature_extraction.text import TfidfVectorizer

                vectorizer = TfidfVectorizer(max_features=100, stop_words="english")
                return vectorizer.fit_transform(texts).toarray()
            elif self.vectorizer == "embedding":
                # 可选：使用 sentence-transformers
                try:
                    from sentence_transformers import SentenceTransformer

                    model = SentenceTransformer("all-MiniLM-L6-v2")
                    return np.array(model.encode(texts))
                except ImportError:
                    logger = logging.getLogger(__name__)
                    logger.warning("sentence-transformers not installed, fallback to tfidf")
                    from sklearn.feature_extraction.text import TfidfVectorizer

                    vectorizer = TfidfVectorizer(max_features=100, stop_words="english")
                    return vectorizer.fit_transform(texts).toarray()
            else:
                from sklearn.feature_extraction.text import TfidfVectorizer

                vectorizer = TfidfVectorizer(max_features=100, stop_words="english")
                return vectorizer.fit_transform(texts).toarray()
        except Exception as exc:
            logger = logging.getLogger(__name__)
            logger.warning(f"Text vectorization failed: {exc}")
            return None

    def _kmeans_cluster(self, vectors: np.ndarray) -> np.ndarray | None:
        """K-Means 聚类。"""
        from sklearn.cluster import KMeans

        n_clusters = min(self.n_clusters, max(1, len(vectors) // self.min_cluster_size))
        if n_clusters < 2:
            return np.zeros(len(vectors), dtype=int)

        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        return model.fit_predict(vectors)

    def _hdbscan_cluster(self, vectors: np.ndarray) -> np.ndarray | None:
        """HDBSCAN 聚类。"""
        try:
            import hdbscan

            model = hdbscan.HDBSCAN(min_cluster_size=self.min_cluster_size)
            return model.fit_predict(vectors)
        except ImportError:
            logger = logging.getLogger(__name__)
            logger.warning("hdbscan not installed, fallback to kmeans")
            return self._kmeans_cluster(vectors)

    def _representative_text(self, texts: list[str]) -> str:
        """从聚类文本中提取代表性描述。"""
        if not texts:
            return ""
        # 简单策略：选最短文本（通常更精炼）
        return min(texts, key=len)


import logging
