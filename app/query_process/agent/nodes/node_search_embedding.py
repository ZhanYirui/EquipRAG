import sys
import os
from app.utils.task_utils import add_running_task, add_done_task
from app.lm.embedding_utils import generate_embeddings
from app.clients.milvus_utils import create_hybrid_search_requests, hybrid_search, dense_search, get_milvus_client
from app.core.logger import logger
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())


def node_search_embedding(state):
    """
    核心节点函数：基于已确认商品名+改写后的用户问题，执行Milvus稠密向量检索

    重要变更：简化为纯稠密向量搜索（不再使用稀疏向量/混合搜索）
    """
    logger.info("---search_embedding 开始处理---")
    add_running_task(
        state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream")
    )

    # 1. 提取核心入参
    query = state.get("rewritten_query")
    item_names = state.get("item_names")

    logger.info(f"核心入参提取: query='{query}', item_names={item_names}")

    # 2. 向量化用户问题
    logger.info(f"开始为查询文本获取嵌入值: {query[:50] if query else ''}...")
    embeddings = generate_embeddings([query], is_query=True)
    dense_vec = embeddings.get("dense")[0]
    sparse_vec = embeddings.get("sparse")[0]
    logger.debug(f"双向量生成成功: dense_dim={len(dense_vec)}, sparse_len={len(sparse_vec)}")

    # 3. 准备Milvus集合
    collection_name = os.environ.get("CHUNKS_COLLECTION")
    logger.info(f"正在连接到 Milvus 并准备集合 '{collection_name}'...")

    # 4. 构造过滤表达式
    if not item_names:
        logger.warning("item_names 为空，跳过检索，返回空结果")
        return {"embedding_chunks": []}

    quoted = ", ".join(f'"{v}"' for v in item_names)
    expr = f"item_name in [{quoted}]"
    logger.info(f"搜索过滤表达式: {expr}")

    # 5. 执行Milvus混合检索（稠密0.8 + 稀疏0.2）；失败则降级为纯稠密搜索
    logger.info("开始执行 Milvus 混合搜索（稠密+BM25稀疏）...")
    client = get_milvus_client()
    res = None
    if sparse_vec:
        try:
            reqs = create_hybrid_search_requests(dense_vec, sparse_vec, expr=expr, limit=10)
            res = hybrid_search(
                client=client, collection_name=collection_name, reqs=reqs,
                ranker_weights=(0.8, 0.2), limit=5,
                output_fields=["chunk_id", "content", "item_name"],
            )
        except Exception as e:
            logger.warning(f"混合搜索失败，降级为纯稠密搜索: {e}")
    if res is None:
        res = dense_search(
            client=client, collection_name=collection_name, dense_vector=dense_vec,
            expr=expr, limit=5, output_fields=["chunk_id", "content", "item_name"],
        )

    # 6. 构造返回结果
    hit_count = len(res[0]) if res and len(res) > 0 else 0
    logger.info(f"节点 search_embedding 处理成功，检索到 {hit_count} 条相关片段")
    if hit_count > 0:
        logger.debug(f"Top1 检索结果示例: {res[0][0]}")

    add_done_task(
        state["session_id"],
        sys._getframe().f_code.co_name,
        state.get("is_stream"),
    )

    return {"embedding_chunks": res[0] if res else []}


if __name__ == "__main__":
    test_state = {
        "session_id": "test_search_embedding_001",
        "rewritten_query": "HAK 180 烫金机使用说明",
        "item_names": ["HAK 180 烫金机"],
        "is_stream": False,
    }

    print("\n>>> 开始测试 node_search_embedding 节点...")
    try:
        result = node_search_embedding(test_state)
        chunks = result.get("embedding_chunks", [])
        print(f"\n>>> 测试完成！检索到 {len(chunks)} 条结果")
        if chunks:
            print(f">>> Top 1 结果: {chunks[0]}")
    except Exception as e:
        logger.error(f"测试运行失败: {e}", exc_info=True)
