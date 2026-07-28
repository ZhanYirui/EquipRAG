"""
Milvus客户端工具模块 — 稠密搜索 + 混合搜索（稠密+稀疏）

稠密向量（DashScope API）：语义匹配
稀疏向量（BM25本地）：关键词匹配
混合搜索：WeightedRanker 加权融合两种检索结果
"""
from pymilvus import MilvusClient, AnnSearchRequest, WeightedRanker
from app.conf.milvus_config import milvus_config
from app.core.logger import logger

# 全局Milvus客户端实例
_milvus_client = None


def get_milvus_client():
    """Milvus客户端单例获取"""
    try:
        global _milvus_client
        if _milvus_client is None:
            milvus_uri = milvus_config.milvus_url
            if not milvus_uri:
                logger.error("Milvus客户端连接失败：缺少MILVUS_URL环境变量配置")
                return None
            _milvus_client = MilvusClient(uri=milvus_uri, timeout=5)
            logger.info("Milvus客户端连接成功")
        return _milvus_client
    except Exception as e:
        logger.error(f"Milvus客户端连接异常：{str(e)}", exc_info=True)
        return None


def _coerce_int64_ids(ids):
    """转换chunk_id为INT64类型"""
    ok, bad = [], []
    for x in (ids or []):
        if x is None:
            continue
        try:
            ok.append(int(x))
        except Exception:
            bad.append(x)
    return ok, bad


def fetch_chunks_by_chunk_ids(client, collection_name: str, chunk_ids, *, output_fields=None, batch_size: int = 100):
    """通过chunk_id主键批量查询"""
    if client is None or not collection_name:
        return []
    if output_fields is None:
        output_fields = ["chunk_id", "content", "title", "parent_title", "item_name"]

    ok_ids, bad_ids = _coerce_int64_ids(chunk_ids)
    if bad_ids:
        logger.warning(f"无效chunk_id: {bad_ids}")
    if not ok_ids:
        return []

    results = []
    for i in range(0, len(ok_ids), batch_size):
        batch = ok_ids[i : i + batch_size]
        if hasattr(client, "get"):
            try:
                got = client.get(collection_name=collection_name, ids=batch, output_fields=output_fields)
                if got:
                    results.extend(got)
                continue
            except Exception as e:
                logger.warning(f"get失败，回退query: {e}")
        try:
            expr = f"chunk_id in [{', '.join(str(x) for x in batch)}]"
            q = client.query(collection_name=collection_name, filter=expr, output_fields=output_fields)
            if q:
                results.extend(q)
        except Exception as e:
            logger.error(f"query失败: {e}", exc_info=True)
    return results


def dense_search(client, collection_name: str, dense_vector: list[float], *, expr: str = None, limit: int = 5,
                 output_fields: list[str] = None, metric_type: str = "COSINE", search_params: dict = None):
    """
    纯稠密向量搜索
    """
    try:
        if output_fields is None:
            output_fields = ["item_name"]
        if search_params is None:
            search_params = {"ef": 200}

        res = client.search(
            collection_name=collection_name,
            data=[dense_vector],
            anns_field="dense_vector",
            limit=limit,
            filter=expr,
            output_fields=output_fields,
            search_params={"metric_type": metric_type, "params": search_params},
        )
        logger.info(f"稠密搜索完成 [{collection_name}]: {len(res[0])}条")
        return res
    except Exception as e:
        logger.error(f"稠密搜索失败 [{collection_name}]: {e}", exc_info=True)
        return None


def create_hybrid_search_requests(dense_vector, sparse_vector, *, expr=None, limit=10):
    """
    构建混合搜索请求（稠密 + 稀疏）

    :param dense_vector: 1024维稠密向量
    :param sparse_vector: BM25稀疏向量 {dim: weight}
    :param expr: 过滤表达式
    :param limit: 单路召回数量
    :return: [dense_req, sparse_req]
    """
    dense_req = AnnSearchRequest(
        data=[dense_vector],
        anns_field="dense_vector",
        param={"metric_type": "COSINE"},
        expr=expr,
        limit=limit,
    )
    sparse_req = AnnSearchRequest(
        data=[sparse_vector],
        anns_field="sparse_vector",
        param={"metric_type": "IP"},
        expr=expr,
        limit=limit,
    )
    return [dense_req, sparse_req]


def hybrid_search(client, collection_name: str, reqs, ranker_weights=(0.8, 0.2), norm_score=True,
                  limit=5, output_fields=None, search_params=None):
    """
    混合搜索：稠密 + 稀疏加权融合

    :param client: MilvusClient
    :param collection_name: 集合名
    :param reqs: create_hybrid_search_requests 返回的请求列表
    :param ranker_weights: (稠密权重, 稀疏权重)，默认 0.8/0.2
    :param norm_score: 是否归一化评分后再融合
    :param limit: 最终返回数量
    :param output_fields: 返回字段
    :param search_params: 搜索参数
    :return: 混合搜索结果，失败返回 None
    """
    try:
        if output_fields is None:
            output_fields = ["item_name"]

        rerank = WeightedRanker(ranker_weights[0], ranker_weights[1], norm_score=norm_score)
        res = client.hybrid_search(
            collection_name=collection_name,
            reqs=reqs,
            ranker=rerank,
            limit=limit,
            output_fields=output_fields,
            search_params=search_params,
        )
        logger.info(f"混合搜索完成 [{collection_name}]: {len(res[0])}条 (权重={ranker_weights})")
        return res
    except Exception as e:
        logger.error(f"混合搜索失败 [{collection_name}]: {e}", exc_info=True)
        return None
