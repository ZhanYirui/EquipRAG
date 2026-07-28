"""
Milvus客户端工具模块 — 简化版（仅稠密向量搜索）

重要变更：
- 移除了混合搜索（稠密+稀疏），改为纯稠密向量搜索
- 不再依赖稀疏向量（因为用DashScope API替代了BGE-M3）
"""
from pymilvus import MilvusClient
from app.conf.milvus_config import milvus_config
from app.core.logger import logger

# 全局Milvus客户端实例，实现单例复用
_milvus_client = None


def get_milvus_client():
    """
    Milvus客户端单例获取方法
    :return: MilvusClient实例，连接失败返回None
    """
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
    """
    转换chunk_id为Milvus要求的INT64类型
    """
    ok, bad = [], []
    for x in (ids or []):
        if x is None:
            continue
        try:
            ok.append(int(x))
        except Exception:
            bad.append(x)
    return ok, bad


def fetch_chunks_by_chunk_ids(
    client,
    collection_name: str,
    chunk_ids,
    *,
    output_fields=None,
    batch_size: int = 100,
):
    """
    通过chunk_id主键批量查询Milvus中的切片数据
    """
    if client is None:
        return []
    if not collection_name:
        return []
    if output_fields is None:
        output_fields = ["chunk_id", "content", "title", "parent_title", "item_name"]

    ok_ids, bad_ids = _coerce_int64_ids(chunk_ids)
    if bad_ids:
        logger.warning(f"存在无法转换为INT64的chunk_id，将跳过查询：{bad_ids}")

    if not ok_ids:
        return []

    results = []
    for i in range(0, len(ok_ids), batch_size):
        batch = ok_ids[i : i + batch_size]

        # 优先使用主键get方法
        if hasattr(client, "get"):
            try:
                got = client.get(
                    collection_name=collection_name,
                    ids=batch,
                    output_fields=output_fields,
                )
                if got:
                    results.extend(got)
                continue
            except Exception as e:
                logger.warning(f"Milvus get方法查询失败，将回退至query方法：{str(e)}")

        # 回退：filter查询
        try:
            expr = f"chunk_id in [{', '.join(str(x) for x in batch)}]"
            q = client.query(
                collection_name=collection_name,
                filter=expr,
                output_fields=output_fields,
            )
            if q:
                results.extend(q)
        except Exception as e:
            logger.error(f"Milvus query方法批量查询chunk_id失败：{str(e)}", exc_info=True)

    return results


def dense_search(
    client,
    collection_name: str,
    dense_vector: list[float],
    *,
    expr: str = None,
    limit: int = 5,
    output_fields: list[str] = None,
    metric_type: str = "COSINE",
    search_params: dict = None,
):
    """
    执行Milvus稠密向量搜索（替代原来的混合搜索）

    :param client: MilvusClient实例
    :param collection_name: 集合名称
    :param dense_vector: 稠密向量（浮点数列表）
    :param expr: 过滤表达式
    :param limit: 返回结果数量
    :param output_fields: 需要返回的字段列表
    :param metric_type: 相似度度量类型，默认COSINE
    :param search_params: 搜索参数，如{"ef": 200}
    :return: 搜索结果列表（list of list），搜索失败返回None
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
            search_params={
                "metric_type": metric_type,
                "params": search_params,
            },
        )

        logger.info(
            f"Milvus稠密搜索完成，集合[{collection_name}]共检索到{len(res[0])}条结果"
        )
        return res
    except Exception as e:
        logger.error(
            f"Milvus稠密搜索执行失败，集合[{collection_name}]：{str(e)}", exc_info=True
        )
        return None
