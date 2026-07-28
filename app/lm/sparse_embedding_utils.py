"""
BM25 稀疏向量生成器（轻量级，无需 GPU / 大模型）

用于 Milvus 混合检索中的关键词匹配通道。
- 分词：中文字符 n-gram + 英文/数字单词（无需 jieba 等额外依赖）
- 权重：BM25（tf 饱和 + 长度归一化 + IDF）
- 语料库统计：持久化到 JSON 文件，增量更新

BM25 公式：
    score(q,d) = Σ IDF(t) * tf'(t,d)
    tf'(t,d)   = tf(t,d) * (k1+1) / (tf(t,d) + k1*(1-b+b*dl/avgdl))
    IDF(t)     = log((N-df(t)+0.5) / (df(t)+0.5) + 1)

稀疏向量拆分（适配 Milvus IP 内积）：
    doc_vec[t]   = tf'(t,d)            （文档端：TF 饱和度分量）
    query_vec[t] = IDF(t)              （查询端：IDF 分量）
    dot(query_vec, doc_vec) ≈ BM25(d,q)
"""
import re
import hashlib
import json
import os
import numpy as np
from collections import Counter
from pathlib import Path
from app.core.logger import logger

# BM25 参数
BM25_K1 = 1.5        # TF 饱和度参数
BM25_B = 0.75        # 长度归一化参数
SPARSE_VOCAB_SIZE = 25000   # 哈希空间大小
SPARSE_MAX_FEATURES = 256   # 每文档最大保留词数

# 语料库统计文件
_CORPUS_STATS_PATH = None


def _get_stats_path() -> Path:
    """获取语料库统计文件路径"""
    global _CORPUS_STATS_PATH
    if _CORPUS_STATS_PATH is None:
        _CORPUS_STATS_PATH = Path(__file__).parent.parent.parent / "output" / "bm25_corpus_stats.json"
    return _CORPUS_STATS_PATH


def _load_corpus_stats() -> dict:
    """
    加载语料库统计：{"N": 总文档数, "total_dl": 总长度, "df": {term_hash: 文档频率}}
    """
    path = _get_stats_path()
    if path.exists():
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"N": 0, "total_dl": 0, "df": {}}


def _save_corpus_stats(stats: dict):
    """持久化语料库统计"""
    path = _get_stats_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(stats, f, ensure_ascii=False)


def _tokenize(text: str) -> list[str]:
    """
    混合分词：中文字符 n-gram + 英文/数字单词

    :param text: 输入文本
    :return: token 列表
    """
    tokens = []
    chinese_chars = re.findall(r"[一-鿿]", text)
    tokens.extend(chinese_chars)
    for i in range(len(chinese_chars) - 1):
        tokens.append(chinese_chars[i] + chinese_chars[i + 1])
    words = re.findall(r"[a-zA-Z0-9]+", text)
    tokens.extend(words)
    return tokens


def _hash_term(term: str, vocab_size: int = SPARSE_VOCAB_SIZE) -> int:
    """MD5 哈希 → [0, vocab_size) 整数"""
    return int(hashlib.md5(term.encode("utf-8")).hexdigest(), 16) % vocab_size


def _get_avgdl(stats: dict) -> float:
    """平均文档长度"""
    n = stats.get("N", 0)
    return stats.get("total_dl", 0) / n if n > 0 else 100.0


def _idf(term_hash: int, stats: dict) -> float:
    """
    计算某个 term 的 IDF 值

    IDF(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
    """
    n = stats.get("N", 0)
    df = stats.get("df", {}).get(str(term_hash), 0)
    return float(np.log((n - df + 0.5) / (df + 0.5) + 1))


def generate_sparse_vector(
    text: str,
    is_query: bool = False,
    max_features: int = SPARSE_MAX_FEATURES,
) -> dict[int, float]:
    """
    为单条文本生成 BM25 稀疏向量

    :param text: 输入文本
    :param is_query: True=查询模式(仅IDF分量), False=文档模式(TF分量)
    :param max_features: 每文档/查询最大保留词数
    :return: {维度索引: BM25权重} 的稀疏向量字典，已 L2 归一化
    """
    if not text or not text.strip():
        return {}

    tokens = _tokenize(text)
    if not tokens:
        return {}

    stats = _load_corpus_stats()

    if is_query:
        # 查询模式：每个 term 的权重 = IDF(t)，去重
        seen = set()
        sparse = {}
        for t in tokens:
            h = _hash_term(t)
            if h not in seen:
                seen.add(h)
                w = _idf(h, stats)
                if w > 0:
                    sparse[h] = w
        # 取 top-N IDF 最高的 term
        sorted_items = sorted(sparse.items(), key=lambda x: x[1], reverse=True)[:max_features]
        sparse = dict(sorted_items)
    else:
        # 文档模式：每个 term 的权重 = tf'(t,d)
        dl = len(tokens)
        avgdl = _get_avgdl(stats)
        counter = Counter(tokens)

        sparse = {}
        for term, tf in counter.most_common(max_features):
            h = _hash_term(term)
            # BM25 TF 饱和度
            tf_prime = tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl))
            sparse[h] = sparse.get(h, 0.0) + float(tf_prime)

    # L2 归一化
    if sparse:
        norm = np.sqrt(sum(v * v for v in sparse.values()))
        if norm > 1e-9:
            sparse = {k: v / norm for k, v in sparse.items()}

    return sparse


def generate_sparse_vectors(
    texts: list[str],
    is_query: bool = False,
    max_features: int = SPARSE_MAX_FEATURES,
) -> list[dict[int, float]]:
    """
    批量生成 BM25 稀疏向量

    :param texts: 文本列表
    :param is_query: True=查询模式, False=文档模式
    :param max_features: 每文档最大特征数
    :return: 稀疏向量字典列表
    """
    logger.info(f"开始为 {len(texts)} 条文本生成 BM25 稀疏向量 (mode={'query' if is_query else 'doc'})")
    results = [generate_sparse_vector(t, is_query, max_features) for t in texts]
    non_empty = sum(1 for r in results if r)
    logger.success(f"BM25 稀疏向量完成: {non_empty}/{len(texts)} 条非空")
    return results


def update_corpus_stats(texts: list[str]):
    """
    用新导入的文档更新语料库统计（文档数 N、总长度、DF）

    每次导入完成后调用，使 BM25 统计逐步累积。

    :param texts: 新文档文本列表
    """
    if not texts:
        return

    stats = _load_corpus_stats()

    for text in texts:
        tokens = _tokenize(text)
        if not tokens:
            continue
        stats["N"] = stats.get("N", 0) + 1
        stats["total_dl"] = stats.get("total_dl", 0) + len(tokens)

        # 更新文档频率（每个 term 在每个文档中只计一次）
        unique_hashes = set(_hash_term(t) for t in tokens)
        df = stats.setdefault("df", {})
        for h in unique_hashes:
            df[str(h)] = df.get(str(h), 0) + 1

    _save_corpus_stats(stats)
    logger.info(
        f"BM25 语料库统计已更新: N={stats['N']}, "
        f"avgdl={_get_avgdl(stats):.0f}, vocab={len(stats['df'])}"
    )
