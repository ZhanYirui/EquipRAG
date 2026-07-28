"""
Embedding工具模块 — 使用阿里云DashScope Embedding API替代本地BGE-M3

DashScope text-embedding-v3:
- 端点: {OPENAI_BASE_URL}/embeddings (OpenAI兼容格式)
- 模型: text-embedding-v3
- 维度: 1024 (可配置)
- 仅返回稠密向量（无稀疏向量），检索简化为稠密向量搜索
"""
import time
import requests
from app.core.logger import logger
from app.conf.embedding_config import embedding_config

# 请求限速：每秒最多N个请求（DashScope免费版默认限制）
_RATE_LIMIT_INTERVAL = 0.05  # 20 QPS


def _call_embedding_api(texts: list[str]) -> list[list[float]]:
    """
    调用DashScope Embedding API（OpenAI兼容格式）生成稠密向量
    :param texts: 文本列表
    :return: 稠密向量列表，每个向量为float列表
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
    # 按index排序确保返回顺序与输入一致
    sorted_items = sorted(data["data"], key=lambda x: x["index"])
    return [item["embedding"] for item in sorted_items]


def generate_embeddings(texts: list[str]) -> dict:
    """
    为文本列表生成向量嵌入（兼容原BGE-M3接口签名）

    重要变更：仅返回稠密向量，不再返回稀疏向量。
    返回格式保持兼容：{"dense": [[float, ...], ...], "sparse": [{}, ...]}

    :param texts: 要生成嵌入的文本列表
    :return: 字典格式 {"dense": [...], "sparse": [...]}，其中sparse为空字典列表（占位兼容）
    """
    if not isinstance(texts, list) or len(texts) == 0:
        logger.warning("生成向量入参不合法，texts必须为非空列表")
        raise ValueError("参数texts必须是包含文本的非空列表")

    logger.info(f"开始为{len(texts)}条文本生成向量嵌入（DashScope API）")

    try:
        # 分批处理：DashScope text-embedding-v3 单次最多10条
        batch_size = 10
        all_dense = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            if i > 0:
                time.sleep(_RATE_LIMIT_INTERVAL)  # 限速

            batch_dense = _call_embedding_api(batch)
            all_dense.extend(batch_dense)
            logger.debug(f"批次 {i//batch_size + 1}: {len(batch)}条文本向量生成成功")

        # 为每个文本生成空稀疏向量（占位，保持接口兼容）
        all_sparse = [{} for _ in texts]

        result = {
            "dense": all_dense,
            "sparse": all_sparse,
        }
        logger.success(f"{len(texts)}条文本向量生成完成（DashScope API）")
        return result

    except Exception as e:
        logger.error(f"文本向量生成失败：{str(e)}", exc_info=True)
        raise
