# 导入核心依赖：数据类、环境变量读取
from dataclasses import dataclass
import os
from dotenv import load_dotenv

# 提前加载.env配置文件
load_dotenv()


@dataclass
class RerankerConfig:
    api_key: str            # DashScope API Key
    rerank_model: str       # 重排序模型名称


reranker_config = RerankerConfig(
    api_key=os.getenv("OPENAI_API_KEY", ""),
    rerank_model=os.getenv("RERANK_MODEL", "gte-rerank-v2"),
)
