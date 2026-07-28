"""
Embedding工具模块 — DashScope API 稠密向量 + BM25 本地稀疏向量

稠密向量：阿里云 DashScope text-embedding-v3（1024维，语义匹配）
稀疏向量：BM25 字符 n-gram 哈希（关键词匹配，无需 GPU）
"""
import time
import requests
from app.core.logger import logger
from app.conf.embedding_config import embedding_config
from app.lm.sparse_embedding_utils import generate_sparse_vectors

# 请求限速：每秒最多N个请求（DashScope免费版默认限制）
_RATE_LIMIT_INTERVAL = 0.05  # 20 QPS


def _call_embedding_api(texts: list[str]) -> list[list[float]]:
    """
    调用DashScope Embedding API（OpenAI兼容格式）生成稠密向量
    """
    url = f"{embedding_config.base_url}/embeddings"
    headers = {
        "Authorization": f"Bearer {embedding_config.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": embedding_config.embedding_model,
        "input": texts,
        "dimensions": embedding_config.embedding_dim,
    }

    resp = requests.post(url, json=payload, headers=headers, timeout=60)
    if resp.status_code != 200:
        err_text = resp.text[:500].replace("{", "{{").replace("}", "}}")
        raise RuntimeError(
            f"Embedding API返回错误 status={resp.status_code}: {err_text}"
        )

    data = resp.json()
    sorted_items = sorted(data["data"], key=lambda x: x["index"])
    return [item["embedding"] for item in sorted_items]


def generate_embeddings(texts: list[str], is_query: bool = False) -> dict:
    """
    为文本列表生成稠密+稀疏混合向量

    :param texts: 文本列表
    :param is_query: True=查询模式（BM25 IDF分量）, False=文档模式（BM25 TF分量）
    :return: {"dense": [[float,...],...], "sparse": [{int:float},...]}
    """
    if not isinstance(texts, list) or len(texts) == 0:
        logger.warning("生成向量入参不合法，texts必须为非空列表")
        raise ValueError("参数texts必须是包含文本的非空列表")

    logger.info(
        f"开始为{len(texts)}条文本生成混合向量 "
        f"(DashScope稠密 + BM25稀疏{'查询' if is_query else '文档'}模式)"
    )

    try:
        # 1. 稠密向量（DashScope API）
        batch_size = 10
        all_dense = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            if i > 0:
                time.sleep(_RATE_LIMIT_INTERVAL)
            batch_dense = _call_embedding_api(batch)
            all_dense.extend(batch_dense)

        # 2. 稀疏向量（BM25 本地）
        all_sparse = generate_sparse_vectors(texts, is_query=is_query)

        result = {"dense": all_dense, "sparse": all_sparse}
        logger.success(f"{len(texts)}条文本混合向量生成完成")
        return result

    except Exception as e:
        logger.error(f"文本向量生成失败：{str(e)}", exc_info=True)
        raise
