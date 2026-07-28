# EquipRAG — 企业级 RAG 知识库问答系统

基于 LangGraph + Milvus + DashScope API 的企业中文知识库检索增强生成（RAG）系统。支持 PDF/Markdown 文档的自动解析、向量化入库，以及自然语言问答。

## 架构概览

```
文档导入:  PDF/MD → MinerU解析 → 切片 → LLM识别商品名 → 双向量生成 → Milvus入库
                                    ┌─ DashScope API (1024维稠密，语义匹配)
                                    └─ BM25 本地 (稀疏向量，关键词匹配)

查询问答:  用户问题 → LLM改写 → 混合检索(稠密+稀疏) → RRF融合 → Rerank重排 → LLM生成答案
```

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| LLM | 阿里云 DashScope (`qwen-flash`) | 问答生成、商品名识别 |
| 稠密 Embedding | 阿里云 DashScope (`text-embedding-v3`) | 1024维稠密向量，语义匹配 |
| 稀疏 Embedding | BM25（本地） | 字符 n-gram 哈希，关键词匹配，无需 GPU |
| Reranker | 阿里云 DashScope (`gte-rerank-v2`) | 检索结果重排序 |
| 向量数据库 | Milvus 2.4 (Docker) | 混合检索：稠密 COSINE + 稀疏 IP |
| 会话存储 | MongoDB 7 (Docker) | 对话历史 |
| 文件存储 | MinIO (Docker) | PDF/图片对象存储 |
| PDF解析 | MinerU API | PDF → Markdown |
| 工作流引擎 | LangGraph | 有状态流水线编排 |
| Web框架 | FastAPI + SSE | 导入服务 + 流式查询 |

## 为什么用 BM25 + 稠密向量混合检索？

| 检索方式 | 优势 | 局限 |
|----------|------|------|
| 稠密向量 | 语义理解强，"WiFi"能匹配"无线网络" | 对精确型号/代号不敏感 |
| BM25 稀疏向量 | 关键词精准匹配，"BZD-AL00"精确命中 | 不理解同义词 |
| **混合检索** | 两者互补，0.8 语义 + 0.2 关键词 | — |

BM25 使用字符 n-gram 哈希技术，完全在本机 CPU 运行，不需要 GPU 或额外模型文件。

## 快速开始

### 1. 环境要求

- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/) 包管理器
- Docker Desktop

### 2. 安装依赖

```bash
git clone git@github.com:ZhanYirui/EquipRAG.git
cd EquipRAG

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
print('导入完成！')
"
```

## 项目结构

```
├── app/
│   ├── conf/              # 配置（读取 .env）
│   ├── core/              # 日志、提示词加载
│   ├── lm/                # LLM / Embedding / BM25稀疏向量 / Reranker
│   ├── clients/           # Milvus / MongoDB / MinIO / Neo4j 客户端
│   ├── import_process/    # 文档导入管道
│   │   ├── agent/         # LangGraph 工作流 + 7 个节点
│   │   ├── api/           # FastAPI 导入服务 (端口 8002)
│   │   └── page/          # 导入页面 (import.html)
│   ├── query_process/     # 查询管道
│   │   ├── agent/         # LangGraph 工作流 + 8 个节点
│   │   ├── api/           # FastAPI 查询服务 (端口 8001)
│   │   └── page/          # 聊天页面 (chat.html)
│   └── utils/             # 工具函数
├── prompts/               # LLM 提示词模板
├── docker-compose.yml     # 本地开发 Docker 服务
├── pyproject.toml         # 项目依赖
├── .env.example           # 环境变量模板
└── README.md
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
| `node_md_img` | 图片上传 MinIO + 多模态摘要（`qwen3-vl-flash`） |
| `node_document_split` | 标题级文档切分（长切短、短合并） |
| `node_item_name_recognition` | LLM 识别商品/主体名称，存入 `kb_item_names` |
| `node_bge_embedding` | 双向量生成：DashScope 稠密(1024维) + BM25 稀疏 |
| `node_import_milvus` | 双向量入库 Milvus，幂等性写入 |

## 查询管道节点

```
node_item_name_confirm → node_multi_search → [四路并发检索]
→ node_join → node_rrf → node_rerank → node_answer_output
```

| 检索路径 | 模式 | 说明 |
|----------|------|------|
| `node_search_embedding` | 混合检索 | 稠密(0.8) + BM25稀疏(0.2)，Milvus |
| `node_search_embedding_hyde` | 混合检索 | HyDE 假设文档增强 + 混合搜索 |
| `node_web_search_mcp` | 联网 | 阿里云百炼联网搜索 MCP |
| `node_query_kg` | 图查询 | Neo4j 知识图谱查询 |

> 混合检索在 `sparse_vector` 字段不可用时自动降级为纯稠密搜索。

## BM25 稀疏向量

BM25 稀疏向量用于关键词精准匹配，完全在本地 CPU 运行，无需 GPU 或外部模型。

### 工作原理

1. **分词**：中文字符 n-gram（单字+二字组）+ 英文/数字单词提取
2. **哈希**：MD5 哈希映射到 25000 维固定空间
3. **权重**：BM25 公式 — TF 饱和度 + 长度归一化 + IDF 逆文档频率
4. **语料库统计**：持久化到 `output/bm25_corpus_stats.json`，随导入逐步累积

### BM25 公式

```
文档端: tf'(t,d) = tf(t,d) * (k1+1) / (tf(t,d) + k1*(1-b+b*dl/avgdl))
查询端: weight(t) = IDF(t) = log((N-df(t)+0.5) / (df(t)+0.5) + 1)

混合检索: dot(query_vec, doc_vec) ≈ BM25(d,q)
Milvus:    WeightedRanker(0.8稠密, 0.2稀疏)
```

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

## Docker 服务

| 服务 | 端口 | 用途 |
|------|------|------|
| MongoDB 7 | `27017` | 会话历史 |
| Milvus 2.4 | `19530`, `9091` | 向量存储与混合检索 |
| etcd | 内部 | Milvus 元数据 |
| MinIO (Milvus) | 内部 | Milvus 内部存储 |
| MinIO (App) | `9000`, `9002` | 文件/图片对象存储 |
| Neo4j 5 | `7474`, `7687` | 知识图谱 |

```bash
docker compose up -d      # 启动
docker compose ps          # 状态
docker compose down        # 停止
docker compose down -v     # 停止并清空数据
```

## macOS 注意事项

1. **本地网络权限**：系统设置 → 隐私与安全性 → 本地网络 → 允许浏览器访问
2. **端口冲突**：如果 8000 端口被占用，导入服务用 8002
3. **Docker 镜像源**：国内用户可能需要配置镜像加速（`~/.docker/daemon.json`）
4. **内存占用**：全部 Docker 服务约 1.5GB，确保 Docker Desktop 分配足够内存

## License

MIT
