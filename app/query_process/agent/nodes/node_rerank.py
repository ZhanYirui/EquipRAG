"""
Rerank节点 — 使用DashScope Rerank API替代本地BGE Reranker
"""
from app.utils.task_utils import *
from app.lm.reranker_utils import compute_rerank_scores
from app.core.logger import logger
import sys

# 动态 TopK 硬上限
RERANK_MAX_TOPK: int = 10
RERANK_MIN_TOPK: int = 1
RERANK_GAP_RATIO: float = 0.25
RERANK_GAP_ABS: float = 0.5


def step_1_merge_docs(state):
    """
    阶段一：文档合并与标准化
    将多路召回（本地知识库 + 联网搜索）统一合并为标准格式
    """
    rrf_docs = state.get("rrf_chunks") or []
    web_docs = state.get("web_search_docs") or []

    logger.info(
        f"Step 1: 开始合并文档 - 本地RRF源: {len(rrf_docs)}条, 联网Web源: {len(web_docs)}条"
    )
    doc_items = []

    # 处理本地知识库文档
    for i, doc in enumerate(rrf_docs):
        entity = doc.get("entity") if isinstance(doc, dict) and "entity" in doc else doc

        if not isinstance(entity, dict):
            logger.warning(f"本地文档格式异常 (index={i}): {type(entity)}")
            continue

        content = entity.get("content")
        if not content:
            logger.debug(f"跳过无内容文档 (index={i})")
            continue

        doc_id = entity.get("chunk_id") or entity.get("id")
        title = entity.get("title") or entity.get("item_name") or ""

        doc_items.append(
            {
                "text": content,
                "doc_id": doc_id,
                "chunk_id": doc_id,
                "title": title,
                "url": "",
                "source": "local",
            }
        )

    # 处理联网搜索文档
    for i, doc in enumerate(web_docs):
        text = (doc.get("snippet") or doc.get("content") or "").strip()
        url = (doc.get("url") or "").strip()
        title = (doc.get("title") or "").strip()

        if not text:
            logger.debug(f"跳过无内容联网结果 (index={i})")
            continue

        doc_items.append(
            {
                "text": text,
                "doc_id": None,
                "chunk_id": None,
                "title": title,
                "url": url,
                "source": "web",
            }
        )

    logger.info(f"Step 1: 文档合并完成，共输出 {len(doc_items)} 条标准化文档")
    return doc_items


def step_2_rerank_docs(state, doc_items):
    """
    阶段二：使用DashScope Rerank API对文档进行重排序
    """
    question = state.get("rewritten_query") or state.get("original_query") or ""

    if not doc_items or not question:
        logger.warning("Step 2: 跳过重排序 (无文档或无问题)")
        return []

    logger.info(f"Step 2: 开始重排序 (DashScope Rerank API), 待排序文档数: {len(doc_items)}")

    texts = [x["text"] for x in doc_items]

    try:
        # 调用DashScope Rerank API
        scores = compute_rerank_scores(question, texts)

        # 将得分与文档配对并排序
        scored_docs = []
        for item, text, score in zip(doc_items, texts, scores):
            scored_docs.append(
                {
                    "text": text,
                    "score": float(score),
                    "source": item.get("source") or "",
                    "chunk_id": item.get("chunk_id"),
                    "doc_id": item.get("doc_id"),
                    "url": item.get("url") or "",
                    "title": item.get("title") or "",
                }
            )

        scored_docs.sort(key=lambda x: x["score"], reverse=True)
        return scored_docs

    except Exception as e:
        logger.error(f"Step 2: 重排序过程发生异常: {e}", exc_info=True)
        # 降级：返回原始文档顺序
        fallback_docs = [
            {
                "text": x.get("text"),
                "score": 0.0,
                "source": x.get("source") or "",
                "chunk_id": x.get("chunk_id"),
                "doc_id": x.get("doc_id"),
                "url": x.get("url") or "",
                "title": x.get("title") or "",
            }
            for x in doc_items
        ]
        return fallback_docs


def step_3_topk(scored_docs):
    """
    阶段三：动态 TopK（最多10条）
    """
    max_topk = min(RERANK_MAX_TOPK, len(scored_docs))
    min_topk = RERANK_MIN_TOPK
    gap_ratio = RERANK_GAP_RATIO
    gap_abs = RERANK_GAP_ABS

    topk = max_topk
    if topk > min_topk:
        for i in range(min_topk - 1, max_topk - 1):
            s1 = scored_docs[i].get("score")
            s2 = scored_docs[i + 1].get("score")
            gap = s1 - s2
            rel = gap / (abs(s1) + 1e-6)

            if gap >= gap_abs or rel >= gap_ratio:
                logger.info(
                    f"Step 3: 触发断崖截断 @ index={i} (Score {s1:.4f} -> {s2:.4f}, Gap={gap:.4f})"
                )
                topk = i + 1
                break

    topk_docs = scored_docs[:topk]
    logger.info(f"Step 3: 截断完成，保留前 {len(topk_docs)} 条文档 (TopK={topk})")

    if topk_docs:
        preview = ", ".join(
            [
                f"{d.get('chunk_id') or 'Web'}({d.get('score'):.3f})"
                for d in topk_docs[:3]
            ]
        )
        logger.debug(f"Step 3: Top3 文档预览: {preview}")

    return topk_docs


def node_rerank(state):
    """
    Rerank节点：对检索到的文档进行重新排序
    """
    logger.info("---Rerank (重排序) 节点开始处理---")
    add_running_task(
        state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream")
    )

    # 阶段一：合并文档
    doc_items = step_1_merge_docs(state)
    # 阶段二：重排序（DashScope API）
    scored_docs = step_2_rerank_docs(state, doc_items)
    # 阶段三：动态 TopK
    topk_docs = step_3_topk(scored_docs)

    logger.info(f"Rerank 节点处理结束, 最终输出 {len(topk_docs)} 条文档")

    add_done_task(
        state["session_id"],
        sys._getframe().f_code.co_name,
        state.get("is_stream"),
    )
    return {"reranked_docs": topk_docs}


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print(">>> 启动 node_rerank 本地测试")
    print("=" * 50)

    mock_rrf_chunks = [
        {
            "chunk_id": "local_1",
            "content": "RRF是一种倒数排名融合算法",
            "title": "算法介绍",
            "score": 0.9,
        },
        {
            "chunk_id": "local_2",
            "content": "BGE是一个强大的重排序模型",
            "title": "模型介绍",
            "score": 0.8,
        },
    ]

    mock_web_docs = [
        {
            "title": "Rerank技术详解",
            "url": "http://web.com/1",
            "snippet": "Rerank即重排序，常用于RAG系统的第二阶段",
        },
    ]

    mock_state = {
        "session_id": "test_rerank_session",
        "rewritten_query": "什么是RRF和Rerank？",
        "rrf_chunks": mock_rrf_chunks,
        "web_search_docs": mock_web_docs,
        "is_stream": False,
    }

    try:
        result = node_rerank(mock_state)
        reranked = result.get("reranked_docs", [])
        print(f"输出文档总数: {len(reranked)}")
        for i, doc in enumerate(reranked, 1):
            print(
                f"Rank {i}: Source={doc.get('source')}, Score={doc.get('score'):.4f}"
            )
        print("=" * 50)
    except Exception as e:
        logger.exception(f"测试运行期间发生未捕获异常: {e}")
