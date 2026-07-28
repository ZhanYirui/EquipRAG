# EquipRAG — 企业级 RAG 知识库问答系统

基于 LangGraph + Milvus + DashScope API 的企业中文知识库检索增强生成（RAG）系统。支持 PDF/Markdown 文档的自动解析、向量化入库，以及自然语言问答。

## 架构概览

```
文档导入:  PDF/MD → MinerU解析 → 切片 → LLM识别商品名 → DashScope向量化 → Milvus入库
查询问答:  用户问题 → LLM改写 → 向量检索 → RRF融合 → Rerank重排 → LLM生成答案
```

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| LLM | 阿里云 DashScope (`qwen-flash`) | 问答生成、商品名识别 |
| Embedding | 阿里云 DashScope (`text-embedding-v3`) | 1024维稠密向量 |
| Reranker | 阿里云 DashScope (`gte-rerank-v2`) | 检索结果重排序 |
| 向量数据库 | Milvus 2.4 (Docker) | 稠密向量存储与检索 |
| 会话存储 | MongoDB 7 (Docker) | 对话历史 |
| 文件存储 | MinIO (Docker) | PDF/图片对象存储 |
| PDF解析 | MinerU API | PDF → Markdown |
| 工作流引擎 | LangGraph | 有状态流水线编排 |
| Web框架 | FastAPI + SSE | 导入服务 + 流式查询 |

## 快速开始

### 1. 环境要求

- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/) 包管理器
- Docker Desktop

### 2. 安装依赖

```bash
git clone <repo-url>
cd rag-agent

# 安装 Python 依赖
uv sync
```

### 3. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填入你的 API Key：

```ini
# 阿里云百炼 API（必填）
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxx
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# Embedding 模型（可选，默认即可）
EMBEDDING_MODEL=text-embedding-v3
EMBEDDING_DIM=1024

# Rerank 模型（可选，默认即可）
RERANK_MODEL=gte-rerank-v2

# MinerU PDF 解析 API（解析 PDF 必填）
MINERU_API_TOKEN=sk-xxxxxxxxxxxxxxxx
MINERU_BASE_URL=https://mineru.net/api/v4
```

> 申请 API Key：[阿里云百炼控制台](https://bailian.console.aliyun.com/) | [MinerU](https://mineru.net)

### 4. 启动本地服务（Docker）

```bash
docker compose up -d
```

启动 MongoDB、Milvus、MinIO、Neo4j。首次需要拉取镜像，约 2-3 分钟。

### 5. 启动应用

**终端 1 — 文档导入服务（端口 8002）：**

```bash
uv run uvicorn app.import_process.api.file_import_service:app --host 0.0.0.0 --port 8002
```

浏览器打开 `http://127.0.0.1:8002/import.html` 上传 PDF/Markdown 文件。

**终端 2 — 查询服务（端口 8001）：**

```bash
uv run uvicorn app.query_process.api.query_service:app --host 0.0.0.0 --port 8001
```

浏览器打开 `http://127.0.0.1:8001/chat.html` 开始提问。

### 6. 验证

```bash
# 健康检查
curl http://127.0.0.1:8002/health
curl http://127.0.0.1:8001/health

# 命令行导入文档
uv run python -c "
from app.import_process.agent.main_graph import kb_import_app
from app.import_process.agent.state import get_default_state
import os

state = get_default_state()
state['task_id'] = 'test'
state['local_dir'] = 'output/test'
state['local_file_path'] = 'doc/your_file.pdf'
os.makedirs(state['local_dir'], exist_ok=True)

for event in kb_import_app.stream(state):
    for name, _ in event.items():
        print(f'✅ {name}')
"
```

## 项目结构

```
├── app/
│   ├── conf/              # 配置（读取 .env）
│   ├── core/              # 日志、提示词加载
│   ├── lm/                # LLM / Embedding / Reranker 工具
│   ├── clients/           # Milvus / MongoDB / MinIO / Neo4j 客户端
│   ├── import_process/    # 文档导入管道
│   │   ├── agent/         # LangGraph 工作流 + 节点
│   │   ├── api/           # FastAPI 导入服务 (端口 8002)
│   │   └── page/          # 导入页面 (import.html)
│   ├── query_process/     # 查询管道
│   │   ├── agent/         # LangGraph 工作流 + 节点
│   │   ├── api/           # FastAPI 查询服务 (端口 8001)
│   │   └── page/          # 聊天页面 (chat.html)
│   └── utils/             # 工具函数
├── doc/                   # 待导入的文档
├── prompts/               # LLM 提示词模板
├── docker-compose.yml     # 本地开发 Docker 服务
├── pyproject.toml         # 项目依赖
└── .env                   # 环境变量配置
```

## 导入管道节点

```
node_entry → node_pdf_to_md → node_md_img → node_document_split
→ node_item_name_recognition → node_bge_embedding → node_import_milvus
```

| 节点 | 功能 |
|------|------|
| `node_entry` | 文件类型检测（PDF/MD） |
| `node_pdf_to_md` | MinerU API PDF→Markdown |
| `node_md_img` | 图片上传 MinIO + 多模态摘要 |
| `node_document_split` | 标题级文档切分 |
| `node_item_name_recognition` | LLM 识别商品/主体名称 |
| `node_bge_embedding` | DashScope API 1024维向量化 |
| `node_import_milvus` | 向量入库（幂等） |

## 查询管道节点

```
node_item_name_confirm → node_multi_search → [四路并发检索]
→ node_join → node_rrf → node_rerank → node_answer_output
```

| 检索路径 | 说明 |
|----------|------|
| `node_search_embedding` | 稠密向量检索（Milvus） |
| `node_search_embedding_hyde` | HyDE 增强检索 |
| `node_web_search_mcp` | 阿里云百炼联网搜索 |
| `node_query_kg` | Neo4j 知识图谱查询 |

## API 端点

### 导入服务 (port 8002)

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/import.html` | 文件上传页面 |
| POST | `/upload` | 上传文件（form-data） |
| GET | `/status/{task_id}` | 查询导入进度 |
| GET | `/health` | 健康检查 |

### 查询服务 (port 8001)

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/chat.html` | 聊天页面 |
| POST | `/query` | 提交问题 |
| GET | `/stream/{session_id}` | SSE 流式响应 |
| GET | `/history/{session_id}` | 历史记录 |
| DELETE | `/history/{session_id}` | 清除历史 |
| GET | `/health` | 健康检查 |

## macOS 注意事项

1. **本地网络权限**：系统设置 → 隐私与安全性 → 本地网络 → 允许浏览器访问
2. **端口冲突**：如果 8000 端口被 Docker 占用，导入服务用 8002
3. **Docker 镜像源**：国内用户可能需要配置镜像加速（`~/.docker/daemon.json`）

## License

MIT
