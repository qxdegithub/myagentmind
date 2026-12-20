# MyAgentMind

MyAgentMind 是一个面向个人与企业场景的多账号 AI Agent 工作台。项目采用前后端分离架构，将 QX 客服、比价多 Agent、个人知识库 RAG、文件提取、模型用量监控和统一 Trace 查询整合在同一套账号体系中。

每个账号都可以独立配置聊天模型、Embedding 模型和 Reranker 模型，账号资料、模型配置、对话记录、知识文档、向量元数据、调用日志和审批记录均按当前登录账号隔离。

## 技术栈

- 前端：React 18、TypeScript、Vite、React Router
- 后端：FastAPI、Pydantic、SSE
- Agent：LangChain、LangGraph
- 检索：Milvus、BM25、RRF、Parent-Child Chunk
- 数据：SQLite（WAL、账号隔离、统一单库）、Milvus
- 部署：Docker、Docker Compose、Nginx

## 模块概览

| 模块 | 页面 | 主要能力 |
| --- | --- | --- |
| 智能对话 | `/chat` | QX 客服 Agent、流式回答、账号级历史会话、工具调用、RAG、售后退款工作流与人工审批 |
| 比价助手 | `/price-compare` | LangGraph Supervisor 多 Agent、三平台演示比价、受控 NLP-to-SQL、完整 CRUD、人工确认、价格历史与黑板上下文 |
| 个人知识库 | `/knowledge` | 文档入库、Parent-Child Chunk、Milvus + BM25 混合检索、RRF、Reranker、引用合并、LangGraph 多跳问答 |
| 文件提取 | `/file-extract` | PDF/DOCX/图片解析、提示词生成与提示词库、字段级 JSON 提取、解析日志 |
| 用量看板 | `/monitor` | 账号级 Token、费用、延迟 P50/P90/P99、7 日趋势、调用明细与每日预算 |
| Trace 查询 | `/traces` | QX 客服、比价助手、个人知识库、文件提取的统一执行记录查询 |
| 账户设置 | `/settings` | 注册登录、聊天/Embedding/Reranker 三套独立模型配置、模型列表发现与本地模式切换 |

## 整体架构

```text
React + TypeScript
        │
        │ Bearer Token / SSE / REST
        ▼
FastAPI 应用服务
├── 账号认证与模型配置
├── QX 客服桥接 ───────────────► 独立 QX Agent 服务
│                                  └── LangChain + LangGraph + HITL
├── 比价多 Agent 服务
│                                  └── LangGraph StateGraph Supervisor
├── 个人知识库服务
│                                  └── LangGraph + Embedding + Reranker
├── 文件提取服务
│                                  └── OpenAI 兼容模型接口
└── 统一 Trace 查询

业务数据
├── SQLite  ├─ workmind.db：账号、会话、业务数据、用量与 Trace
└── Milvus   └─ 知识片段向量及账号元数据
```

## 比价多 Agent

比价助手位于 `/price-compare`，使用 LangGraph `StateGraph` 实现 Supervisor 编排：

```text
用户输入
   │
   ▼
main_agent
   ├── compare_agent          三平台商品采集与综合评分
   ├── query_agent            受控查询数据库
   ├── price_history_agent    价格变化查询
   ├── history_memory_agent   黑板历史回忆
   ├── report_agent           比较结论与风险提示
   ├── chat_agent             无业务数据需求时的普通问答
   └── human_approval_agent   写操作人工确认
   │
   └── 根据执行结果继续选择子 Agent 或进入 finalize
```

核心设计：

- Supervisor 模式：主 Agent 根据意图选择一个子 Agent，子 Agent 执行后返回主 Agent，再由主 Agent 决定继续循环还是输出最终结果。
- 黑板状态：`agent_context` 按账号和会话保存最近上下文，支持“把这些分析一下”“比较一下哪个更划算”等指代型追问。
- 模型调用：主 Agent、查库 Agent、报告 Agent 和聊天 Agent 使用当前账号的聊天模型；未配置、超时或输出非法时回退到确定性规则。
- NLP-to-SQL：模型只输出结构化查询条件，不直接生成 SQL。查询条件先经过 Pydantic 校验，再由白名单表和列模板生成参数绑定 SQL。
- 完整 CRUD：
  - Read：条件查询、`COUNT(*)` 统计、按记录 ID 查询和价格历史查询
  - Create：新增商品
  - Update：单条或批量条件修改商品
  - Delete：单条或批量条件删除
- HITL：所有 Create、Update、Delete 都先写入 `goods_audit_task`，人工批准后才执行；拒绝或补充信息不会修改商品数据。
- 可审计：写入操作为修改价格时记录 `goods_price_history`，审批结果写入 `op_log`，业务执行过程写入 `trace_log`。
- 历史会话：`price_chat_sessions` 和 `price_chat_messages` 持久化账号级历史，刷新后可恢复、继续追问或删除。

当前淘宝、拼多多、京东连接器是明确标注的演示数据源，尚未接入真实电商开放平台。系统已经实现模型路由、数据存储、查询计划、CRUD 和人工确认链路，后续只需要替换数据连接器。

## 个人知识库 RAG

个人知识库位于 `/knowledge`，实现了完整的个人文档 RAG 链路：

1. 支持粘贴正文或上传 TXT、Markdown、CSV、PDF。
2. 使用 Parent-Child Chunk 保留上下文结构，文档和 Chunk 都带 `user_id`。
3. 向量索引写入 Milvus，每条记录包含 `user_id` 元数据；检索时强制按当前账号过滤。
4. 检索结合 Milvus 向量召回和 BM25 关键词召回，通过 RRF 融合，再调用当前账号配置的 Reranker；远程服务不可用时回退本地哈希向量和本地规则重排。
5. 使用 LangGraph 编排 Query Rewrite、Retrieve、Rerank、多跳判断和 Answer。
6. 回答结果按主文档合并引用，同一文档的多个片段折叠在一个引用卡片中。
7. 文档状态、版本和生效时间在检索前过滤，旧版本不参与召回。
8. 问答过程写入 `rag_traces`，并统一展示在 `/traces`。

Milvus 暂时不可用时，系统保留 SQLite 中的向量字段作为本地回退，保证开发和演示环境仍可运行。

## QX 客服

智能对话页面位于 `/chat`，已切换为 QX 客服 Agent：

- 独立服务位于 `integrations/qx-agent/`。
- 通过 `POST /api/chat/qx/stream` 接入 FastAPI 并以 SSE 返回。
- 支持订单、物流、退货、退款等业务工具，以及政策 RAG 和 LangGraph 售后工作流。
- 高风险或需要执行的售后动作进入人工审批，前端通过继续/拒绝按钮恢复流程。
- 历史会话写入 `qx_chat_sessions` 和 `qx_chat_messages`。
- 每轮对话生成 `qtrace-*` Trace ID，写入 `qx_trace_runs` 和 `qx_trace_events`。
- 当前账号的聊天、Embedding、Reranker 配置会分别传给 QX Agent，三类 API Key 不混用。

## 文件提取

文件提取页面位于 `/file-extract`，不限定于合同场景：

- 支持 PDF、DOCX、图片；配置 `MINERU_API_URL` 时优先使用 MinerU，未配置时 PDF/DOCX 使用本地解析回退。
- 输入文件类型和字段清单后，可以由当前账号聊天模型生成提取提示词。
- 提示词库支持手动创建、系统自动生成、复制、编辑和软删除。
- 提示词元信息及正文统一存储在 `user_prompt_library.prompt_content`，不再写入独立文本文件。
- 字段提取结果要求为严格 JSON，无法确认的字段为 `null`。
- 解析、提示词生成、字段提取和错误步骤写入 `file_extract_log`，并汇入统一 Trace 查询。
- 上传的原始文件默认只用于本次解析，不长期保存原始二进制文件；提取结果和操作日志按账号保存。

## 账号隔离与模型配置

注册登录使用邮箱和密码，密码采用 PBKDF2-SHA256 加盐哈希；登录令牌只在数据库保存 SHA-256 摘要，默认 7 天过期。所有业务接口都从 Bearer Token 解析当前账号，不接受前端传入的可信 `user_id`。

账户设置提供三套完全独立的模型配置：

| 配置 | 用途 | 独立 Key | 本地回退 |
| --- | --- | --- | --- |
| 聊天模型 | 对话、比价 Agent、报告、文件提取 | 聊天 API Key | 本地演示模型 |
| Embedding | 个人知识库、QX 政策 RAG | Embedding API Key | 本地哈希向量 |
| Reranker | 个人知识库、QX 政策 RAG | Reranker API Key | 本地规则重排 |

设置页支持输入 Base URL 后调用兼容接口的 `/models` 获取模型列表，也支持手动填写模型名称。API Key 保存后不会原样返回浏览器，只返回前缀掩码。每个服务都有独立的本地/个人模式开关，关闭开关后即使保留云端配置也会固定使用本地回退。

账号隔离覆盖：

- `app_users`：账号、密码哈希和账号级模型配置 JSON
- `auth_tokens`：登录令牌摘要及有效期
- `qx_chat_*`、`price_chat_*`：会话和消息
- `knowledge_documents`、`knowledge_chunks`：文档与 Chunk
- `taobao_goods`、`pdd_goods`、`jd_goods`：三平台商品数据
- `agent_context`、`goods_audit_task`、`op_log`、`goods_price_history`：黑板、审批与审计
- `model_usage_calls`、`user_budgets`：模型用量与预算
- `user_prompt_library`、`file_extract_log`：提示词和文件提取日志
- `trace_log`、`rag_traces`、`qx_trace_*`：统一 Trace 数据源

## 统一 Trace 与隐私处理

`/traces` 统一聚合四类执行记录：

- `qx`：QX 客服 Agent、工具、RAG、工作流和人工审批
- `price`：比价主 Agent 与高层子 Agent 节点
- `knowledge`：个人知识库检索与问答
- `file`：文件解析、提示词生成和字段提取

Trace 查询只返回当前登录账号的数据，支持按 Trace ID 或会话 ID 搜索。比价模块只记录高层 Agent 节点，内部 HTTP、持久化和中间状态不再拆成大量噪音节点。

所有 Trace 在输出前经过 `trace_sanitizer.py` 递归脱敏，`system`、`system_prompt`、`system_message`、`system_content` 等字段统一替换为 `[已隐藏 System 提示词]`；新比价模型记录本身也不保存 System 提示词正文。

## 数据存储

业务持久化统一使用一个 SQLite 文件 `workmind.db`：

- 本地默认路径：`server/data/workmind.db`
- Docker 容器内路径：`/app/data/workmind.db`
- 可通过 `WORKMIND_DB_PATH` 显式指定

SQLite 启用 WAL 和忙等待，FastAPI 服务与 QX Agent 通过同一个 Docker volume 共享数据库文件。Milvus 负责大规模向量检索，etcd 和 MinIO 保存 Milvus 的元数据与对象数据。

启动时会执行幂等迁移：

1. 将旧 `users.json`、`auth_tokens.json` 迁入 `app_users`、`auth_tokens`。
2. 将旧 `monitor.json` 迁入 `model_usage_calls`、`user_budgets`。
3. 将旧 `sessions.json`、`profiles.json`、`cache.json`、`personas.json` 迁入 SQLite 兼容表。
4. 将 `prompt-library/{userId}/prompt-{id}.txt` 正文迁入 `user_prompt_library.prompt_content`。
5. 通过 `storage_migrations` 记录已完成迁移，重复启动不会重复导入。

迁移完成后应用不再写入上述 JSON 或提示词文本文件；旧文件可以人工备份后清理。

## 本地启动

前置环境：Python 3.11+、Node.js 18+、npm。

```bash
make install
cp server/.env.example server/.env
make dev
```

也可以分别启动：

```bash
cd server
.venv/bin/uvicorn app.main:app --reload --port 8000
```

```bash
cd frontend
npm run dev
```

访问地址：

- 前端：<http://127.0.0.1:5173>
- API 文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>

没有配置模型 Key 或没有在个人模型中填写配置时，系统使用本地演示模式。个人模型和演示模式可以在账户设置中随时切换。

## Docker 启动

服务器一键启动：

```bash
chmod +x start.sh
./start.sh
```

脚本会自动检查 Docker Compose、初始化 `.env`、构建镜像、后台启动并等待健康检查。默认由前端容器内置 Nginx 监听宿主机 `80` 端口。

也可以手动启动：

```bash
cp .env.example .env
docker compose up -d --build
```

常用服务：

| 服务 | 容器 | 默认端口 |
| --- | --- | --- |
| 前端 | `workmind-core-frontend` | `80`（可由 `HTTP_PORT` 修改） |
| FastAPI | `workmind-core-server` | `127.0.0.1:8000` |
| QX Agent | `workmind-core-qx-agent` | `127.0.0.1:18080` |
| Milvus | `workmind-core-milvus` | `127.0.0.1:19530`、`127.0.0.1:9091` |
| etcd | `workmind-core-etcd` | 内部访问 |
| MinIO | `workmind-core-minio` | 内部访问 |

常用环境变量：

| 变量 | 说明 |
| --- | --- |
| `DATA_DIR` | 服务数据目录，容器默认 `/app/data` |
| `WORKMIND_DB_PATH` | 统一 SQLite 路径，容器默认 `/app/data/workmind.db` |
| `DEEPSEEK_API_KEY` | 服务端默认聊天模型 Key |
| `LLM_BASE_URL` / `PRIMARY_MODEL` | 服务端默认聊天模型地址和模型名 |
| `AI_DEMO_MODE` | 服务端是否强制使用本地演示模型 |
| `MILVUS_URI` | Milvus 地址，Compose 内为 `http://milvus:19530` |
| `MILVUS_COLLECTION` | 向量集合名称 |
| `QX_AGENT_URL` | FastAPI 访问 QX Agent 的内部地址 |
| `MINERU_API_URL` | 可选的文件解析服务地址 |
| `AUTH_TOKEN_DAYS` | 登录令牌有效天数 |
| `FRONTEND_BIND` | 前端端口监听地址，默认 `0.0.0.0` |
| `HTTP_PORT` | 服务器 Web 入口端口，默认 `80` |
| `ALLOWED_ORIGINS` | 允许跨域访问 API 的来源列表 |

服务器部署步骤、宿主机 Nginx 反向代理和数据备份命令见 [DEPLOY_SERVER.md](DEPLOY_SERVER.md)。

查看 Docker 内 SQLite 数据：

```bash
docker compose exec server python -c \
  "import sqlite3; c=sqlite3.connect('/app/data/workmind.db'); print([r[0] for r in c.execute(\"select name from sqlite_master where type='table' order by name\")])"
```

## 验证

后端测试：

```bash
cd server
AI_DEMO_MODE=true pytest -q
```

前端类型检查和生产构建：

```bash
cd frontend
npm run build
```

一键验证：

```bash
make test
```

当前测试覆盖账号认证与模型配置、三类 Key 隔离、聊天与用量隔离、RAG 入库/检索/重排、比价多 Agent、NLP-to-SQL Pydantic 校验、CRUD HITL、统一 Trace 脱敏、QX 会话和文件提取。

## 目录结构

```text
workmind-core/
├── frontend/
│   ├── src/
│   │   ├── components/        # Layout、Markdown、提示词库弹窗
│   │   ├── context/           # 登录与全局状态
│   │   ├── pages/
│   │   │   ├── QxChatPage.tsx
│   │   │   ├── PriceComparePage.tsx
│   │   │   ├── KnowledgePage.tsx
│   │   │   ├── FileExtractPage.tsx
│   │   │   ├── MonitorPage.tsx
│   │   │   ├── TraceExplorerPage.tsx
│   │   │   └── SettingsPage.tsx
│   │   └── lib/api.ts
│   └── Dockerfile
├── server/
│   ├── app/
│   │   ├── auth.py            # 账号、Token、模型配置
│   │   ├── database.py        # SQLite 结构、迁移与事务
│   │   ├── routes/            # FastAPI 路由
│   │   └── services/          # 比价、RAG、QX 桥接、文件提取、监控、Trace
│   ├── tests/                 # 后端回归测试
│   └── Dockerfile
├── integrations/
│   └── qx-agent/              # 独立 QX 客服 Agent 服务
├── archive/
│   └── customer-service-v1/   # 旧版客服模块归档
├── docker-compose.yml
├── Makefile
└── README.md
```

## 当前边界

- 比价助手的三平台数据连接器是演示实现，未接入真实电商爬虫或开放平台；数据库、Agent 编排、查询安全层和人工审批链路已经可扩展。
- PDF/DOCX 使用本地解析回退；扫描图片依赖 MinerU，未配置时不会伪造 OCR 结果。
- 个人模型 API Key 当前按账号保存在本地 SQLite 中，适合本地开发和个人部署；生产环境应进一步接入 KMS 或加密字段。
- 旧版通用客服归档在 `archive/customer-service-v1/`，当前前端和侧栏不再展示该模块。
- 所有 System 提示词不会在 Trace 中展示；业务排查请查看公开输入、输出、校验结果和工具事件。

## 简历项目描述

以下内容可直接作为简历中的项目经历，按实际时间和系统名称微调。

### MyAgentMind 多账号 AI Agent 工作台

**项目角色：全栈开发 / AI 应用开发**

**技术栈：** React 18、TypeScript、FastAPI、LangChain、LangGraph、Milvus、SQLite、Docker Compose

**项目简介：**

独立设计并实现多账号 AI Agent 工作台，整合 QX 客服、比价多 Agent、个人知识库 RAG、文件提取、用量监控和统一 Trace 查询。系统以账号为隔离边界，不同账号拥有独立的模型配置、会话历史、知识文档、向量索引、业务数据和审计记录。

**核心工作与亮点：**

- 基于 LangGraph StateGraph 设计比价 Supervisor 多 Agent：主 Agent 根据意图调度比价、查库、价格历史、历史回忆、报告、聊天和人工确认子 Agent，子 Agent 结果回到主 Agent 继续决策。
- 设计受控 NLP-to-SQL 链路：大模型只输出结构化查询意图，使用 Pydantic 校验后用白名单表/列模板和参数绑定生成 SQL，避免执行模型自由生成的 SQL。
- 实现商品数据完整 CRUD 与 Human-in-the-Loop：新增、修改、删除操作先生成待审工单，人工确认后才执行；价格变更保留历史，审批结果和操作过程进入审计日志。
- 实现个人知识库 RAG：支持文档解析、Parent-Child Chunk、Milvus 向量检索、BM25、RRF 融合、可选 Reranker、账号级过滤、引用合并和 LangGraph 多跳问答。
- 实现三套独立模型服务配置：聊天、Embedding、Reranker 分别管理 Base URL、模型名和 API Key，支持 OpenAI 兼容模型发现接口，并在未配置或远程调用失败时回退本地模式。
- 设计统一 Trace 与脱敏机制：将 QX 客服、比价多 Agent、知识库和文件提取的执行过程统一查询，按账号隔离，并递归隐藏 System 提示词及敏感字段。
- 使用 FastAPI + SSE 实现流式对话，使用 SQLite WAL 与统一迁移层收口账号、会话、用量、提示词和 Trace 数据；使用 Docker Compose 编排 React、FastAPI、QX Agent、Milvus、etcd 和 MinIO。

### 简历关键词

`Python` `FastAPI` `React` `TypeScript` `LangChain` `LangGraph` `Multi-Agent` `Supervisor` `RAG` `Milvus` `Pydantic` `NLP-to-SQL` `HITL` `SSE` `SQLite` `Docker Compose`
