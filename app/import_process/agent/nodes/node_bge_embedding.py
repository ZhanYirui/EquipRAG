import sys
import os
from typing import Any, List, Dict

from app.import_process.agent.state import ImportGraphState
from app.lm.embedding_utils import generate_embeddings
from app.lm.sparse_embedding_utils import update_corpus_stats
from app.utils.task_utils import add_running_task, add_done_task
from app.core.logger import logger

# ==========================================
# 文本向量化核心节点（使用DashScope Embedding API）
# 核心能力：将文本切片转换为稠密向量，为Milvus向量检索提供数据基础
# 依赖服务：阿里云DashScope text-embedding-v3（1024维稠密向量）
# 重要变更：不再生成稀疏向量，Milvus检索简化为纯稠密向量搜索
# ==========================================
def node_bge_embedding(state: ImportGraphState) -> ImportGraphState:
    """
    LangGraph核心节点：文本向量化处理（DashScope API）
    主流程：
        1. 输入校验：验证chunks有效性
        2. 批量向量化：拼接文本、生成稠密向量，为切片绑定向量字段
        3. 状态更新：将带向量的chunks更新回全局状态，供下游Milvus入库节点使用
    """
    current_node = sys._getframe().f_code.co_name
    logger.info(f">>> 开始执行LangGraph节点：{current_node}")

    add_running_task(state.get("task_id", ""), current_node)
    logger.info("--- 文本向量化处理启动（DashScope API） ---")

    try:
        # 步骤1：输入数据校验
        texts_to_embed = step_1_validate_input(state)

        # 步骤2：批量生成稠密向量
        output_data = step_2_generate_embeddings(texts_to_embed)

        logger.info(f"--- 向量化处理完成，共处理 {len(output_data)} 条文本切片 ---")
        add_done_task(state.get("task_id", ""), current_node)

        # 更新BM25语料库统计（增量累积，提升后续检索精度）
        input_texts_for_stats = [
            f"商品：{d.get('item_name', '')}，介绍：{d.get('content', '')}" if d.get("item_name") else d.get("content", "")
            for d in texts_to_embed
        ]
        try:
            update_corpus_stats(input_texts_for_stats)
        except Exception as e:
            logger.warning(f"BM25语料库统计更新失败（不影响主流程）: {e}")

        # 返回部分状态更新（显式 dict，LangGraph 自动合并）
        return {"chunks": output_data}
    except Exception as e:
        logger.error(f"向量化节点执行失败：{str(e)}", exc_info=True)
        return {}


def step_1_validate_input(state: ImportGraphState) -> List[Dict[str, Any]]:
    """
    向量化前置步骤：输入数据有效性校验
    """
    texts_to_embed = state.get("chunks")
    if not isinstance(texts_to_embed, list) or not texts_to_embed:
        logger.error("向量化输入校验失败：chunks字段为空或非有效列表")
        raise ValueError("错误: 无有效文本切片数据，无法执行向量化处理")

    logger.info(f"向量化输入校验通过，待处理文本切片数量：{len(texts_to_embed)}")
    return texts_to_embed


def step_2_generate_embeddings(texts_to_embed: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    向量化核心步骤：批量生成稠密向量（DashScope API）
    核心逻辑：
        1. 文本拼接：item_name（商品名）+ 内容，强化核心特征
        2. 批量调用：通过DashScope API生成稠密向量
        3. 向量绑定：为每个切片新增dense_vector字段
    """
    output_data = []
    batch_size = 10  # DashScope text-embedding-v3 单次最多10条
    success_count = 0

    total = len(texts_to_embed)
    for i in range(0, total, batch_size):
        batch_texts = texts_to_embed[i : i + batch_size]
        start_idx, end_idx = i + 1, min(i + len(batch_texts), total)

        try:
            # 构造模型输入文本：拼接商品名+切片内容，增强核心特征
            input_texts = []
            for doc in batch_texts:
                item_name = doc.get("item_name", "")
                content = doc.get("content", "")
                text = f"商品：{item_name}，介绍：{content}" if item_name else content
                input_texts.append(text)

            # 调用DashScope API生成批量向量
            docs_embeddings = generate_embeddings(input_texts)
            if not docs_embeddings or not docs_embeddings.get("dense"):
                logger.warning(f"第{start_idx}-{end_idx}条切片：向量生成返回空，保留原数据")
                output_data.extend(batch_texts)
                continue

            # 为当前批次每个切片绑定稠密+稀疏双向量
            for j, doc in enumerate(batch_texts):
                item = doc.copy()
                item["dense_vector"] = docs_embeddings["dense"][j]
                item["sparse_vector"] = docs_embeddings["sparse"][j]
                output_data.append(item)

            success_count += len(batch_texts)
            logger.info(f"第{start_idx}-{end_idx}条切片：双向量生成成功")

        except Exception as e:
            logger.error(
                f"第{start_idx}-{end_idx}条切片：向量生成失败 | 错误原因：{str(e)}",
                exc_info=True,
            )
            output_data.extend(batch_texts)
            continue

    if success_count == 0:
        raise RuntimeError(f"所有{total}条切片向量生成均失败，请检查DashScope API配置")

    if success_count < total:
        logger.warning(f"部分切片向量生成失败：{success_count}/{total} 成功，失败切片将无法入库")

    return output_data


# ==========================================
# 本地单元测试入口
# ==========================================
if __name__ == '__main__':
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    test_state = ImportGraphState({
        "task_id": "test_task_embedding_001",
        "chunks": [
            {
                "content": "这是一个测试文档的内容，用于验证向量化是否成功。",
                "title": "测试文档标题",
                "item_name": "测试项目",
                "file_title": "测试文件.pdf"
            },
            {
                "content": "这是第二个测试文档的内容，用于验证批量处理逻辑。",
                "title": "测试文档标题2",
                "item_name": "测试项目",
                "file_title": "测试文件.pdf"
            }
        ]
    })

    logger.info("=== 向量化节点本地单元测试启动 ===")
    try:
        result_state = node_bge_embedding(test_state)
        result_chunks = result_state.get("chunks", [])
        logger.info(f"=== 向量化节点本地测试完成 ===")
        logger.info(f"处理切片数：{len(result_chunks)}")

        for idx, chunk in enumerate(result_chunks):
            has_dense = "dense_vector" in chunk
            dim = len(chunk.get("dense_vector", []))
            logger.info(f"第{idx + 1}条切片：稠密向量{'已' if has_dense else '未'}生成，维度={dim}")
    except Exception as e:
        logger.error(f"=== 向量化节点本地测试失败 === {str(e)}", exc_info=True)
