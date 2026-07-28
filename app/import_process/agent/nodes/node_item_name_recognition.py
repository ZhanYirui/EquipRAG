import os
import sys
from typing import List, Dict, Any, Tuple

from pymilvus import MilvusClient, DataType
from langchain_core.messages import SystemMessage, HumanMessage

from app.import_process.agent.state import ImportGraphState
from app.clients.milvus_utils import get_milvus_client
from app.lm.lm_utils import get_llm_client
from app.lm.embedding_utils import generate_embeddings
from app.utils.task_utils import add_running_task
from app.core.logger import logger
from app.core.load_prompt import load_prompt
from app.utils.escape_milvus_string_utils import escape_milvus_string

# --- 配置参数 ---
DEFAULT_ITEM_NAME_CHUNK_K = 5
SINGLE_CHUNK_CONTENT_MAX_LEN = 800
CONTEXT_TOTAL_MAX_CHARS = 2500


def step_1_get_inputs(state: ImportGraphState) -> Tuple[str, List[Dict]]:
    """步骤1: 接收并校验流程输入"""
    file_title = state.get("file_title", "") or state.get("file_name", "")
    chunks = state.get("chunks") or []

    if not file_title:
        if chunks and isinstance(chunks[0], dict):
            file_title = chunks[0].get("file_title", "")
            logger.warning("state中无有效file_title，已从第一个切片中提取兜底标题")

    if not file_title:
        logger.warning("state中缺少file_title和file_name，后续大模型识别可能精度下降")

    if not isinstance(chunks, list) or not chunks:
        logger.warning("state中chunks为空或非列表类型，无法进行商品名称识别")
        return file_title, []

    logger.info(f"步骤1：输入校验完成，获取到{len(chunks)}个有效文本切片")
    return file_title, chunks


def step_2_build_context(
    chunks: List[Dict],
    k: int = DEFAULT_ITEM_NAME_CHUNK_K,
    max_chars: int = CONTEXT_TOTAL_MAX_CHARS,
) -> str:
    """步骤2: 构造大模型商品名称识别的标准化上下文"""
    if not chunks:
        return ""

    parts: List[str] = []
    total_chars = 0

    for idx, chunk in enumerate(chunks[:k]):
        if not isinstance(chunk, dict):
            continue

        chunk_title = chunk.get("title", "").strip()
        chunk_content = chunk.get("content", "").strip()

        if not (chunk_title or chunk_content):
            continue

        if len(chunk_content) > SINGLE_CHUNK_CONTENT_MAX_LEN:
            chunk_content = chunk_content[:SINGLE_CHUNK_CONTENT_MAX_LEN]

        piece = f"【切片{idx + 1}】\n标题：{chunk_title} \n内容：{chunk_content}"
        parts.append(piece)
        total_chars += len(piece)

        if total_chars > max_chars:
            logger.info(f"上下文总字符数即将超限（{max_chars}），已停止拼接后续切片")
            break

    context = "\n\n".join(parts).strip()
    final_context = context[:max_chars]
    logger.info(f"步骤2：上下文构建完成，最终长度{len(final_context)}字符")
    return final_context


def step_3_call_llm(file_title: str, context: str) -> str:
    """步骤3: 调用大模型实现商品名称/型号精准识别"""
    logger.info("开始执行步骤3：调用大模型识别商品名称")

    if not context:
        logger.warning("上下文为空，跳过大模型调用，直接使用文件标题作为商品名称")
        return file_title

    try:
        human_prompt = load_prompt(
            "item_name_recognition", file_title=file_title, context=context
        )
        system_prompt = load_prompt("product_recognition_system")

        llm = get_llm_client(json_mode=False)
        if not llm:
            logger.error("大模型客户端获取失败，使用文件标题兜底")
            return file_title

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]
        resp = llm.invoke(messages)

        item_name = getattr(resp, "content", "").strip()
        item_name = (
            item_name.replace(" ", "")
            .replace("\n", "")
            .replace("\r", "")
            .replace("\t", "")
        )

        if not item_name:
            logger.warning("大模型返回空内容，使用文件标题作为商品名称兜底")
            return file_title

        logger.info(f"步骤3：大模型识别商品名称成功，结果为：{item_name}")
        return item_name

    except Exception as e:
        logger.error(f"步骤3：大模型调用失败，原因：{str(e)}", exc_info=True)
        return file_title


def step_4_update_chunks(state: ImportGraphState, chunks: List[Dict], item_name: str):
    """步骤4: 回填商品名称到流程状态和所有文本切片"""
    state["item_name"] = item_name
    for chunk in chunks:
        chunk["item_name"] = item_name
    state["chunks"] = chunks
    logger.info(
        f"步骤4：商品名称回填完成，共为{len(chunks)}个切片添加item_name字段，值为：{item_name}"
    )


def step_5_generate_vector(item_name: str):
    """
    步骤5: 为商品名称生成稠密+稀疏双向量
    """
    logger.info(f"开始执行步骤5：为商品名称[{item_name}]生成双向量")

    if not item_name:
        logger.warning("商品名称为空，跳过向量生成")
        return None, None

    try:
        vector_result = generate_embeddings([item_name])

        if vector_result and "dense" in vector_result:
            dense_vector = vector_result["dense"][0]
            sparse_vector = vector_result["sparse"][0]
            logger.info("步骤5：稠密+稀疏双向量生成成功")
        else:
            logger.warning("步骤5：向量生成工具返回空结果")
            dense_vector, sparse_vector = None, None

    except Exception as e:
        logger.error(f"步骤5：向量生成失败，原因：{str(e)}", exc_info=True)
        dense_vector, sparse_vector = None, None

    return dense_vector, sparse_vector


def step_6_save_to_milvus(
    state: ImportGraphState, file_title: str, item_name: str, dense_vector, sparse_vector
):
    """
    步骤6: 将商品名称、文件标题、双向量持久化到Milvus
    """
    milvus_uri = os.environ.get("MILVUS_URL")
    collection_name = os.environ.get("ITEM_NAME_COLLECTION")

    if not all([milvus_uri, collection_name]):
        logger.warning("Milvus配置缺失（MILVUS_URL/ITEM_NAME_COLLECTION），跳过数据保存")
        return

    logger.info(
        f"开始执行步骤6：将商品名称[{item_name}]保存到Milvus集合[{collection_name}]"
    )

    try:
        client = get_milvus_client()
        if not client:
            logger.error("无法获取Milvus客户端，跳过数据保存")
            return

        # 集合初始化：不存在则创建（仅稠密向量）
        if not client.has_collection(collection_name=collection_name):
            logger.info(
                f"Milvus集合[{collection_name}]不存在，开始创建Schema和索引"
            )
            schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
            schema.add_field(
                field_name="pk",
                datatype=DataType.INT64,
                is_primary=True,
                auto_id=True,
            )
            schema.add_field(
                field_name="file_title",
                datatype=DataType.VARCHAR,
                max_length=65535,
            )
            schema.add_field(
                field_name="item_name",
                datatype=DataType.VARCHAR,
                max_length=65535,
            )
            schema.add_field(
                field_name="dense_vector",
                datatype=DataType.FLOAT_VECTOR,
                dim=1024,
            )
            schema.add_field(
                field_name="sparse_vector",
                datatype=DataType.SPARSE_FLOAT_VECTOR,
            )

            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_vector_index",
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200},
            )
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_vector_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"},
            )

            client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params,
            )
            logger.info(
                f"Milvus集合[{collection_name}]创建成功，包含稠密向量索引"
            )

        # 幂等性处理
        clean_item_name = (item_name or "").strip()
        if clean_item_name:
            client.load_collection(collection_name=collection_name)
            safe_item_name = escape_milvus_string(clean_item_name)
            filter_expr = f'item_name=="{safe_item_name}"'
            client.delete(collection_name=collection_name, filter=filter_expr)
            logger.info(
                f"Milvus幂等性处理完成，已删除集合中[{clean_item_name}]的历史数据"
            )

        # 构造插入数据
        data = {
            "file_title": file_title,
            "item_name": item_name,
        }
        if dense_vector is not None:
            data["dense_vector"] = dense_vector
        if sparse_vector is not None:
            data["sparse_vector"] = sparse_vector

        client.insert(collection_name=collection_name, data=[data])
        client.load_collection(collection_name=collection_name)

        state["item_name"] = item_name
        logger.info(
            f"步骤6：商品名称[{item_name}]成功存入Milvus集合[{collection_name}]"
        )

    except Exception as e:
        logger.error(f"步骤6：数据存入Milvus失败，原因：{str(e)}", exc_info=True)


def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:
    """
    【核心节点】商品主体名称识别
    """
    node_name = sys._getframe().f_code.co_name
    logger.info(f">>> 开始执行核心节点：【商品名称识别】{node_name}")
    add_running_task(state.get("task_id", ""), node_name)

    try:
        # 步骤1：提取并校验输入数据
        file_title, chunks = step_1_get_inputs(state)
        if not chunks:
            logger.warning(f">>> 节点执行警告：{node_name}（无有效切片数据），跳过识别")
            return state

        # 步骤2：构建大模型识别上下文
        context = step_2_build_context(chunks)

        # 步骤3：调用大模型识别商品名称
        item_name = step_3_call_llm(file_title, context)

        # 步骤4：回填商品名称到状态和切片
        step_4_update_chunks(state, chunks, item_name)

        # 步骤5：生成稠密+稀疏双向量
        dense_vector, sparse_vector = step_5_generate_vector(item_name)

        # 步骤6：存入Milvus向量数据库
        step_6_save_to_milvus(state, file_title, item_name, dense_vector, sparse_vector)

        logger.info(
            f">>> 核心节点执行完成：【商品名称识别】{node_name}，识别结果：{item_name}，已存入Milvus"
        )

    except Exception as e:
        logger.error(
            f">>> 核心节点执行失败：【商品名称识别】{node_name}，错误信息：{str(e)}",
            exc_info=True,
        )
        state["item_name"] = "未知商品"

    return state


def test_node_item_name_recognition():
    """本地测试方法"""
    logger.info("=== 开始执行商品名称识别节点本地测试 ===")
    try:
        mock_state = ImportGraphState(
            {
                "task_id": "test_task_123456",
                "file_title": "华为Mate60 Pro手机使用说明书",
                "file_name": "华为Mate60Pro说明书.pdf",
                "chunks": [
                    {
                        "title": "产品简介",
                        "content": "华为Mate60 Pro是华为公司2023年发布的旗舰智能手机，搭载麒麟9000S芯片。",
                    },
                    {
                        "title": "拍照功能",
                        "content": "华为Mate60 Pro后置5000万像素超光变摄像头。",
                    },
                ],
            }
        )

        result_state = node_item_name_recognition(mock_state)

        logger.info("=== 商品名称识别节点本地测试完成 ===")
        logger.info(f"最终识别商品名称：{result_state.get('item_name')}")
        logger.info(f"切片数量：{len(result_state.get('chunks', []))}")

        milvus_client = get_milvus_client()
        collection_name = os.environ.get("ITEM_NAME_COLLECTION")
        if milvus_client and collection_name:
            milvus_client.load_collection(collection_name)
            item_name = result_state.get("item_name")
            safe_name = escape_milvus_string(item_name)
            res = milvus_client.query(
                collection_name=collection_name,
                filter=f'item_name=="{safe_name}"',
                output_fields=["file_title", "item_name"],
            )
            logger.info(f"Milvus中检索到的数据：{res}")

    except Exception as e:
        logger.error(f"商品名称识别节点本地测试失败，原因：{str(e)}", exc_info=True)


if __name__ == "__main__":
    test_node_item_name_recognition()
