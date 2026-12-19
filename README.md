# MyAgentMind

MyAgentMind 是一个多账号 AI 应用平台，包含 QX 客服智能对话、个人知识库、比价多 Agent 和用量看板。它保留完整的前端交互、流式模型调用、缓存、SQLite/JSON 持久化和 Docker 运行方式。

## 当前范围

| 模块 | 页面 | 已有能力 |
| --- | --- | --- |
| 智能对话 | `/chat` | QX客服、LangChain 工具、RAG、LangGraph 售后退款与人工审批 |
| 比价助手 | `/price-compare` | 比价 / 查库 / 报告三 Agent、黑板多跳、价格历史、待审工单、链路回放 |
| 个人知识库 | `/knowledge` | 个人文档/正文入库、版本过滤、混合检索、RRF、重排、引用、Trace、LangGraph 多跳 |
| 文件提取 | `/file-extract` | PDF/DOCX/图片解析、提示词库、字段 JSON 提取、全链路日志 |
| 用量看板 | `/monitor` | Token、费用、延迟、7 日趋势、预算与调用明细 |
| 账户设置 | `/settings` | 注册登录、聊天模型、Embedding、Reranker 三套独立配置 |

当前未包含独立的任务 Agent、通用工作流、ERP、Prompt 调试模块。

## 保留的基础设施

- React 18 + TypeScript + Vite 前端
- FastAPI + LangChain 模型服务
- 本地演示模型，以及未配置 Key 或调用失败时的自动降级
- 用户级 DeepSeek/OpenAI 兼容模型配置
- 原子写入的 JSON 文件持久化层
- 模型响应缓存、接口限流和统一错误处理
- Milvus Standalone 向量检索，etcd 与 MinIO 持久化
- 前后端 Dockerfile、Nginx 反向代理和 Docker Compose

持久化数据位于 `server/data/`，目前只包含：

- `sessions.json`：对话记录
- `profiles.json`：用户画像
- `workmind.db`：SQLite 数据库，保存知识文档、Chunk、RAG Trace、QX Trace 和人设；旧版通用客服的 `cs_*` 表仅作为历史数据保留
- `workmind.db` 同时保存 QX 客服账号级历史会话 `qx_chat_sessions` 与消息 `qx_chat_messages`
- `workmind.db` 还包含比价模块的三平台商品表、价格历史、黑板 `agent_context`、审核工单、操作审计和 `trace_log`
- `workmind.db` 同时保存比价助手历史对话 `price_chat_sessions` 与 `price_chat_messages`，恢复时保留完整结构化结果、报告、Trace ID 和工单信息
- `workmind.db` 同时保存文件提示词元信息 `user_prompt_library` 与链路日志 `file_extract_log`
- `prompt-library/{userId}/prompt-{id}.txt`：账号隔离的文件提取提示词正文
- `monitor.json`：模型调用与每日预算
- `cache.json`：按账号隔离的响应缓存
- `users.json`：账号与个人模型配置
- `auth_tokens.json`：登录状态的令牌摘要
- `users/{userId}/`：预留给后续 RAG 个人文件的账号目录

## 账号与模型配置

打开页面后先注册账号。登录后进入“账户设置”，分别填写聊天模型与 Embedding 服务配置。

模型调用优先级为：当前账号配置、服务端默认配置、本地演示模型。设置页的“个人模型”开关开启时使用模型服务配置，关闭时固定使用本地演示模型并忽略个人和服务端配置。个人 API Key 保存后不会通过接口返回前端，页面只显示掩码。

模型名称支持手动填写，也可以点击“获取模型”。后端会使用当前账号的 API Key 请求兼容接口的 `/models`，列出服务商返回的可用模型；如果服务商不支持该接口，仍可手动输入模型名称。

聊天模型 API Key 与 Embedding API Key 完全分开，互不复用。个人知识库和 QX 客服共用当前账号的 Embedding 配置：填写 Embedding Base URL、模型名称和独立 API Key 并开启“个人 Embedding”后调用 OpenAI 兼容 `/embeddings` 接口；关闭开关时即使保留云端配置也固定使用本地哈希向量。配置不完整或调用失败时同样自动回退本地，rerank 仍使用本地规则。

Reranker 同样独立配置 Base URL、模型名称和 API Key，并提供“个人 Reranker”开关。开启后个人知识库与 QX 客服会把初召回候选发送到兼容的 `/rerank` 接口重新排序；未配置、关闭开关或调用失败时自动回退现有本地重排规则。聊天、Embedding、Reranker 三套凭据互不复用。

账号隔离由后端执行，接口不接受前端传入的用户 ID：

- 对话历史、用户画像和缓存按登录账号存储
- `/chat` 的当前登录账号会映射为 QX 客服的运行用户与会话命名空间
- 当前账号的聊天模型和 Embedding 配置会分别安全传入 QX 客服；缺失时使用确定性兜底
- 模型调用量、成本和每日预算按登录账号统计
- 登录令牌只以摘要形式保存，默认 7 天失效
- 后续 RAG 上传文件、解析记录与向量索引应使用 `users/{userId}/` 和用户级元数据隔离

人设数据库使用共享表和 `user_id` 分区，不为每个账号创建独立的物理表：

- `persona_accounts`：记录账号的人设是否已经初始化，避免删除默认人设后再次自动补回
- `personas`：存储账号、人设名称、图标、简介、系统提示词、默认标记和排序
- 注册时为账号写入“通用助手”和“技术顾问”
- 所有人设均可编辑和删除，包括默认人设

## QX客服

`/chat` 已整体替换为 QX客服，不再显示原人设切换与用户画像界面。

- 独立服务：`integrations/qx-agent`，运行在 `workmind-core-qx-agent`
- FastAPI 入口：`POST /api/chat/qx/stream`，把 Agent 结果转换为当前 SSE 协议
- 人工审批入口：`POST /api/chat/qx/resume`
- 展示意图、风险、工具调用、政策引用、售后 Workflow、节点历史和审批按钮
- 每轮对话生成唯一 `qtrace-*` Trace ID，并把全部公开事件写入数据库
- 对话消息、最终回答、工具步骤和 Agent 结果按账号持久化到 `qx_chat_sessions` / `qx_chat_messages`；左侧历史栏支持自动加载最近会话、切换、继续、审批回写和删除
- 侧栏 `/traces` 页面可按 Trace ID 或会话 ID 查询当前账号的执行过程
- 集成演示模式使用账号隔离的订单/商品事实镜像，不依赖外网业务后端
- 政策 RAG 使用当前账号的独立 Embedding 与 Reranker 配置；缺失或调用失败时回退本地向量与本地重排规则，模型话术继承当前账号聊天模型配置

## 比价多 Agent

- 页面路径：`/price-compare`，复用当前登录账号与后端 Bearer 鉴权。
- 使用 LangGraph StateGraph 实现 Supervisor 模式：输入先进入主 Agent，主 Agent 根据意图选择比价、查库、价格历史、历史回忆、报告或人工确认子 Agent；子 Agent 执行后回到主 Agent，由主 Agent 根据执行历史决定继续循环还是输出最终结果。三个业务 Agent 只通过黑板共享数据。
- 没有比价、查库、报告或历史诉求时，主 Agent 会路由到聊天 Agent；聊天 Agent 使用当前账号模型并结合最近对话回答，不编造价格、销量和库存。指代型追问（如“比较一下哪个更划算”）复用黑板已有结果进入报告 Agent，不重新取数。
- 比价页左侧提供账号级历史对话；刷新或重新登录后自动恢复最近会话，支持切换、继续追问和删除，并继续使用同一个 `session_id` 读取黑板上下文。
- 接入当前账号的聊天模型：模型负责路由判断、自然语言到结构化查库条件解析、报告表达润色；模型未配置、超时或输出非法时自动回退规则。路由、条件解析、报告润色分别按对应 Agent 记录到用量看板。
- 模型调用按 Agent 分开记录 Trace 与用量：主 Agent、查库 Agent、报告 Agent 的模型输入、原始输出、校验结果、Token 和耗时合并到对应高层节点；监控分类分别为主 Agent、查库 Agent、报告 Agent。
- 查库 Agent 只接受模型输出的结构化条件，SQL 仍由白名单表和列模板生成并使用绑定参数，不执行模型自由生成的 SQL。
- 报告先由确定性模板生成，模型只能润色表达；系统会校验四个固定标题和所有数字，模型引入模板外数字时自动回退模板报告。
- 比价 Agent 并发检索淘宝、拼多多、京东三平台（当前为明确标注的演示连接器），做商品名归一、min-max 归一、综合分排序并写入账号自己的商品表。
- 查库 Agent 支持平台、价格、评分、销量、条数、排序和时间条件，使用白名单表/列与绑定参数生成 SQL；缺参或 OR 歧义会先追问。
- CRUD 全链路均已覆盖：Read 支持条件查询、统计和按记录 ID 查询；Create、Update、Delete 的输入均经过 Pydantic 校验并进入人工确认，Update/Delete 同时支持单条 ID 和批量条件，Update 可修改名称、价格、店铺、销量、评分、链接和关键词。
- 报告 Agent 只读取黑板或当前批次数据，生成结论、对比、建议、风险四段内容；`把这些分析一下` 不再触发比价或查库。
- 价格变化写入 `goods_price_history`；写操作不直接执行，先进入 `goods_audit_task`，审核通过后才执行并写 `op_log`。
- 黑板 `agent_context` 按账号+会话保存，内存一级缓存 + 数据库兜底，保留最近 8 批、60 分钟过期。
- 每次请求生成 `price-*` Trace ID，但只记录高层节点：`http.request → main_agent.decision → 子 Agent run → main_agent.decision → output.response`。每个节点的模型输入输出放在该节点内部，不再为 `start / platform / persist / done` 等内部步骤单独写节点。完整链路统一进入现有 `/traces` 查询页。

## 文件提取

- 页面路径：`/file-extract`
- 支持上传 PDF、DOCX 和图片；配置 `MINERU_API_URL` 时优先调用 MinerU，否则 PDF/DOCX 使用本地解析回退。
- 支持系统自动生成提示词、选择已有提示词、手动新建提示词三条路径。
- 字段要求可选；字段名必填并校验重复。
- 提示词正文按 `prompt-library/{userId}/prompt-{id}.txt` 保存，数据库只保存元信息。
- 自动生成与字段提取继承当前账号模型配置；本地演示模式提供确定性提取兜底。
- 提示词库支持编辑、另存为、软删除及账号权限校验。
- `file_extract_log` 保存解析、提示词生成、字段提取和错误步骤的完整公开输入输出。
- 结果中的 Trace ID 可跳转到页面内“提取日志”查询。

## 个人知识库

- 文档、Chunk、索引和 Trace 都按 `user_id` 隔离。
- 支持粘贴正文或上传 TXT、Markdown、CSV、PDF。
- 使用 Parent-Child Chunk、Milvus 向量检索、BM25、RRF 与可选 Reranker；向量化和重排分别使用当前账号配置，失败时回退本地哈希与本地规则。
- 引用按主文档（`documentId`）合并展示，同一文档的多个命中片段收起在一个引用卡片内。
- Milvus 每条向量都写入 `user_id` 账号字段，检索时强制按当前账号过滤。
- 检索前过滤账号、状态和生效时间，旧版本文档不参与召回。
- LangGraph 编排 Query Rewrite、Retrieve、Rerank、多跳判断和 Answer。
- 回答返回引用、章节、版本、分数和每一步 Trace；证据不足时明确拒绝编造。
- `rag_traces` 已接入统一 `/traces` 查询页，支持按当前账号查看、按 Trace ID 回放；知识页回复和执行面板都可直接跳转完整 Trace。

旧版通用智能客服已下线，代码与设计逻辑归档在 `archive/customer-service-v1/`，运行环境不再注册 `/customer-service` 页面或 `/api/customer-service/*` 接口。

## 本地启动

安装一次依赖：

```bash
make install
cp server/.env.example server/.env
```

同时启动前后端：

```bash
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

访问：

- 前端：<http://localhost:5173>
- 后端接口文档：<http://localhost:8000/docs>

不配置模型 Key 时，系统自动使用本地演示模型；注册后也可以在“账户设置”中填写个人模型配置。

## Docker 启动

```bash
docker compose up -d --build
```

需要真实模型时，可在命令前传入环境变量，或复制根目录的 `.env.example` 为 `.env` 后填写：

```bash
cp .env.example .env
docker compose up -d --build
```

数据保存在 `workmind-core-data` Docker 卷中。

Milvus 相关组件：

```text
workmind-core-etcd     Milvus 元数据
workmind-core-minio    向量与索引对象存储
workmind-core-milvus   Milvus Standalone，19530
```

Milvus 控制台健康端口：<http://localhost:9091/healthz>。
Docker 内后端使用 `http://milvus:19530`；本机直接启动时可使用
`MILVUS_URI=http://localhost:19530`。

## 验证

```bash
make test
```

该命令会运行当前两个模块的后端测试和前端生产构建。

## 目录结构

```text
workmind-core/
├── frontend/
│   └── src/
│       ├── components/Layout.tsx
│       ├── context/AuthContext.tsx
│       ├── pages/ChatPage.tsx
│       ├── pages/MonitorPage.tsx
│       ├── pages/SettingsPage.tsx
│       ├── pages/AuthPage.tsx
│       └── lib/api.ts
├── server/
│   ├── app/
│   │   ├── ai.py
│   │   ├── auth.py
│   │   ├── cache.py
│   │   ├── storage.py
│   │   ├── routes/auth.py
│   │   ├── routes/chat.py
│   │   ├── routes/monitor.py
│   │   ├── services/chat.py
│   │   └── services/monitor.py
│   └── data/
├── docker-compose.yml
├── Makefile
└── README.md
```
