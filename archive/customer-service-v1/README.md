# Customer Service v1 Archive

这是 MyAgentMind 第一版通用智能客服模块的归档快照。它已从小哲电商客服 Agent 版本中下线，运行工程不再注册其前端路由或后端 API。

## 原页面与 API

- 前端页面：`/customer-service`
- `GET /api/customer-service/dashboard`
- `GET /api/customer-service/tickets`
- `POST /api/customer-service/message`
- `POST /api/customer-service/refund/review`

## 原设计逻辑

- 规则优先的 Intent Router 识别订单、物流、退款、投诉、工单和规则咨询。
- 订单与物流 Tool 从登录令牌取得账号，查询账号隔离的演示数据。
- 物流超过 24 小时未更新时自动创建 P2 工单并分派物流支持组。
- 退款使用 LangGraph，检查订单、重复退款、退款资格和高金额风险。
- 高金额退款通过 `interrupt/Command` 进入人工审批。
- 退款使用 `idempotency_key` 避免重复提交。
- 工单包含 P0-P3 优先级、处理组与 SLA。
- SQLite `cs_contexts` 保存当前订单、工单和主题。
- `cs_traces` 记录 Agent、Tool 与 Workflow 的公开执行 Trace。

## 归档文件

- `backend/routes/customer_service.py`：原 FastAPI 路由。
- `backend/services/customer_service.py`：原意图路由、业务 Tool、RAG、退款 Graph 与投诉处理。
- `frontend/CustomerServicePage.tsx`：原 `/customer-service` 页面。
- `frontend/types.ts`：原页面使用的数据结构。
- `frontend/styles.full-snapshot.css`：归档时的完整样式文件，其中 `Customer service agent` 标记段属于本模块。
- `database/schema.sql`：原 SQLite 表结构。
- `database/database.full-snapshot.py`：归档时的完整数据库初始化代码。
- `tests/test_api.full-snapshot.py`：归档时的完整 API 测试，其中包含旧模块的退款、工单和 Tool 测试。

## 数据保留

下线模块时没有删除运行数据库中的 `cs_*` 表和历史数据。如需恢复，可参考本目录的服务与路由代码，重新创建 API 路由和前端入口。
