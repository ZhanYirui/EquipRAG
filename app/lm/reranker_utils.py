"""
Reranker工具模块 — 使用阿里云DashScope Rerank API替代本地BGE Reranker

DashScope gte-rerank:
- 端点: https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
- 模型: gte-rerank
"""
import requests
from app.core.logger import logger
from app.conf.reranker_config import reranker_config


def compute_rerank_scores(query: str, documents: list[str]) -> list[float]:
    """
    调用DashScope Rerank API计算相关性分数
    :param query: 查询字符串
    :param documents: 待重排序文档文本列表
    :return: 相关性分数列表，与documents顺序一一对应
    """
    if not documents:
        return []

    url = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    headers = {
        "Authorization": f"Bearer {reranker_config.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": reranker_config.rerank_model,
        "input": {
            "query": query,
            "documents": documents,
        },
        "parameters": {
            "top_n": len(documents),
            "return_documents": False,
        },
    }

    logger.info(f"调用DashScope Rerank API: 模型={reranker_config.rerank_model}, 文档数={len(documents)}")

    resp = requests.post(url, json=payload, headers=headers, timeout=60)
    if resp.status_code != 200:
        logger.error(f"Rerank API返回错误 status={resp.status_code}: {resp.text[:500]}")
        # 降级：返回零分
        return [0.0] * len(documents)

    data = resp.json()
    results = data.get("output", {}).get("results", [])

    # 构建 index -> score 映射
    score_map = {r["index"]: r["relevance_score"] for r in results}

    # 按原始顺序返回分数
    scores = [score_map.get(i, 0.0) for i in range(len(documents))]
    logger.info(f"Rerank API调用成功，返回{len(scores)}条分数")
    return scores
