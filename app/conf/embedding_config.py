# 导入核心依赖：数据类、环境变量读取
from dataclasses import dataclass
import os
from dotenv import load_dotenv

# 提前加载.env配置文件
load_dotenv()

# 定义Embedding配置（使用阿里云DashScope Embedding API替代本地BGE-M3）
@dataclass
class EmbeddingConfig:
    api_key: str           # DashScope API Key
    base_url: str          # DashScope OpenAI兼容端点
    embedding_model: str   # Embedding模型名称
    embedding_dim: int     # 向量维度


embedding_config = EmbeddingConfig(
    api_key=os.getenv("OPENAI_API_KEY", ""),
    base_url=os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-v3"),
    embedding_dim=int(os.getenv("EMBEDDING_DIM", "1024")),
)
