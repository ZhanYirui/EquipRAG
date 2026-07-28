import os
import sys
from typing import List, Dict, Any
from pymilvus import DataType
from app.import_process.agent.state import ImportGraphState
from app.clients.milvus_utils import get_milvus_client
from app.utils.task_utils import add_running_task
from app.core.logger import logger
from app.conf.milvus_config import milvus_config
from app.utils.escape_milvus_string_utils import escape_milvus_string

CHUNKS_COLLECTION_NAME = milvus_config.chunks_collection


# ==========================================
# Milvus切片数据入库核心节点（纯稠密向量版）
#
# 重要变更：
#   - 移除了 sparse_vector 字段（因为使用DashScope API只有稠密向量）
#   - Schema简化为仅含 dense_vector
# ==========================================
def node_import_milvus(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph核心节点：Milvus切片数据入库主流程
    """
    current_node = sys._getframe().f_code.co_name
    logger.info(f">>> 开始执行LangGraph节点：{current_node}（Milvus切片数据入库）")
    add_running_task(state["task_id"], current_node)
    logger.info("--- Milvus切片数据入库流程启动 ---")

    try:
        chunks_json_data, vector_dimension = step_1_check_input(state)
        client = step_2_prepare_collection(vector_dimension)
        step_3_clean_old_data(client, chunks_json_data)
        updated_chunks = step_4_insert_data(client, chunks_json_data)
        state["chunks"] = updated_chunks
        logger.info("--- Milvus切片数据入库流程完成 ---")
    except Exception as e:
        logger.error(f"Milvus切片数据入库节点执行失败：{str(e)}", exc_info=True)
        raise ValueError(f"Milvus 导入过程中发生错误: {e}")

    return state


def step_1_check_input(state: Dict[str, Any]) -> tuple:
    """
    步骤1：输入数据有效性校验
    """
    chunks_json_data = state.get("chunks")
    if not chunks_json_data:
        logger.error("Milvus入库校验失败：state中chunks字段为空")
        raise ValueError("错误: chunks为空，无法执行Milvus入库")
    if not isinstance(chunks_json_data, list) or len(chunks_json_data) == 0:
        logger.error("Milvus入库校验失败：chunks非列表类型或为空列表")
        raise ValueError("错误: chunks数据格式不正确，必须为非空列表")

    first_chunk = chunks_json_data[0]
    if "dense_vector" not in first_chunk:
        logger.error("Milvus入库校验失败：切片缺失dense_vector字段")
        raise ValueError("错误: 数据中缺失dense_vector字段，请检查上游向量化节点执行状态")

    vector_dimension = len(first_chunk["dense_vector"])
    item_name = first_chunk.get("item_name", "未知商品名")
    logger.info(
        f"Milvus入库校验通过，待入库切片数：{len(chunks_json_data)} | 向量维度：{vector_dimension} | 商品名称：{item_name}"
    )

    return chunks_json_data, vector_dimension


def create_collection(client, collection_name: str, vector_dimension: int):
    """
    创建Milvus集合Schema（仅含稠密向量字段，无稀疏向量）
    """
    schema = client.create_schema(auto_id=True, enable_dynamic_fields=True)

    schema.add_field(
        field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True
    )
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(
        field_name="parent_title", datatype=DataType.VARCHAR, max_length=65535
    )
    schema.add_field(field_name="part", datatype=DataType.INT8)
    schema.add_field(
        field_name="file_title", datatype=DataType.VARCHAR, max_length=65535
    )
    schema.add_field(
        field_name="item_name", datatype=DataType.VARCHAR, max_length=65535
    )
    schema.add_field(
        field_name="dense_vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=vector_dimension,
    )
    schema.add_field(
        field_name="sparse_vector",
        datatype=DataType.SPARSE_FLOAT_VECTOR,
    )

    # 创建稠密+稀疏双向量索引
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
        collection_name=collection_name, schema=schema, index_params=index_params
    )
    logger.info(f"Milvus集合创建成功：{collection_name}，稠密向量维度：{vector_dimension}")


def step_2_prepare_collection(vector_dimension: int):
    """
    步骤2：Milvus客户端连接+集合准备
    """
    logger.info(f"开始准备Milvus环境，目标集合：{CHUNKS_COLLECTION_NAME}")
    client = get_milvus_client()
    if client is None:
        logger.error("Milvus客户端获取失败")
        raise ValueError("Milvus 连接失败：get_milvus_client() 返回空")
    if not CHUNKS_COLLECTION_NAME:
        logger.error("Milvus集合名称未配置")
        raise ValueError("未配置CHUNKS_COLLECTION集合名称")

    if not client.has_collection(collection_name=CHUNKS_COLLECTION_NAME):
        logger.info(
            f"Milvus集合{CHUNKS_COLLECTION_NAME}不存在，开始自动创建Schema和索引"
        )
        create_collection(client, CHUNKS_COLLECTION_NAME, vector_dimension)
    else:
        logger.info(f"Milvus集合{CHUNKS_COLLECTION_NAME}已存在，直接复用")

    return client


def step_3_clean_old_data(client, chunks_json_data: List[Dict[str, Any]]):
    """
    步骤3：幂等性处理 - 基于item_name清理旧数据
    """
    item_names = sorted(
        {
            name
            for x in chunks_json_data or []
            if (name := str(x.get("item_name", "")).strip())
        }
    )

    if not item_names:
        logger.warning("Milvus幂等性清理跳过：切片中无有效item_name")
        return
    if len(item_names) > 1:
        logger.warning(
            f"Milvus幂等性清理：本次检测到多个item_name，将逐个清理：{item_names}"
        )

    for i_name in item_names:
        _clear_chunks_by_item_name(client, CHUNKS_COLLECTION_NAME, i_name)


def _clear_chunks_by_item_name(client, collection_name: str, item_name: str):
    """
    根据item_name删除Milvus中的旧切片数据
    """
    i_name = (item_name or "").strip()
    if not i_name:
        return
    if not collection_name:
        return

    try:
        if not client.has_collection(collection_name=collection_name):
            logger.info(f"Milvus单商品清理跳过：集合{collection_name}不存在")
            return

        safe_item_name = escape_milvus_string(i_name)
        filter_expr = f'item_name == "{safe_item_name}"'
        logger.info(
            f"Milvus幂等性清理：开始删除集合{collection_name}中item_name={i_name}的旧数据"
        )

        client.delete(collection_name=collection_name, filter=filter_expr)

        if hasattr(client, "flush"):
            try:
                client.flush(collection_name=collection_name)
            except Exception as e:
                logger.warning(f"Milvus flush操作失败: {str(e)}")

        logger.info(f"Milvus幂等性清理完成：成功删除item_name={i_name}的旧数据")
    except Exception as e:
        logger.error(
            f"Milvus幂等性清理失败：item_name={i_name} | 错误：{str(e)}", exc_info=True
        )
        raise ValueError(f"幂等清理失败（item_name={i_name}）: {e}")


def step_4_insert_data(client, chunks_json_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    步骤4：批量插入切片数据到Milvus+主键回填
    """
    data_to_insert = []
    for item in chunks_json_data:
        item_copy = item.copy()
        if isinstance(item_copy, dict) and "chunk_id" in item_copy:
            item_copy.pop("chunk_id", None)
        data_to_insert.append(item_copy)

    logger.info(f"Milvus数据插入：准备{len(data_to_insert)}条切片数据，开始批量插入")
    insert_result = client.insert(
        collection_name=CHUNKS_COLLECTION_NAME, data=data_to_insert
    )
    insert_count = insert_result.get("insert_count", 0)
    logger.info(f"Milvus数据插入完成：成功插入{insert_count}条数据")

    inserted_ids = insert_result.get("ids", [])
    if inserted_ids and len(inserted_ids) == len(chunks_json_data):
        logger.info(
            f"Milvus主键回填：开始将{len(inserted_ids)}个自增chunk_id回填到切片"
        )
        for idx, item in enumerate(chunks_json_data):
            item["chunk_id"] = str(inserted_ids[idx])
        logger.info("Milvus主键回填完成")
    else:
        logger.warning(
            f"Milvus主键回填失败：生成ID数量({len(inserted_ids)})与切片数量({len(chunks_json_data)})不一致"
        )

    return chunks_json_data


if __name__ == "__main__":
    import sys
    import os
    from dotenv import load_dotenv

    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    load_dotenv(os.path.join(project_root, ".env"))

    dim = 1024
    test_state = {
        "task_id": "test_milvus_task",
        "chunks": [
            {
                "content": "Milvus 测试文本 1",
                "title": "测试标题",
                "item_name": "测试项目_Milvus",
                "parent_title": "test.pdf",
                "part": 1,
                "file_title": "test.pdf",
                "dense_vector": [0.1] * dim,
            }
        ],
    }

    print("正在执行 Milvus 导入节点测试...")
    try:
        if not os.getenv("MILVUS_URL"):
            print("❌ 未设置 MILVUS_URL，无法连接 Milvus")
        elif not os.getenv("CHUNKS_COLLECTION"):
            print("❌ 未设置 CHUNKS_COLLECTION")
        else:
            result_state = node_import_milvus(test_state)
            chunks = result_state.get("chunks", [])
            if chunks and chunks[0].get("chunk_id"):
                print(f"✅ Milvus 导入测试通过，生成 ID: {chunks[0]['chunk_id']}")
            else:
                print("❌ 测试失败：未能获取 chunk_id")
    except Exception as e:
        print(f"❌ 测试失败: {e}")
