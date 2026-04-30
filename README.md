# CS Agent — 智能客服工单分级与自动回复系统

基于 AutoGen 多智能体框架构建的智能客服工单处理 Agent，实时接入企业工单系统，自动识别客户情绪与问题类型，低复杂度工单直接生成个性化回复并自动发送，高冲突工单标记优先级并推送人工坐席。

## 业务指标

| 指标 | 数据 |
|---|---|
| 日均处理工单 | ~800 张 |
| 日均 Token 消耗 | ~200 万 |
| 一线客服平均处理时长 | 6 分钟 → 2 分钟（压缩 67%） |
| 人工介入率 | 降低 52% |

## 功能概览

- **情绪识别** — 识别愤怒、焦虑、平静、沮丧、紧急 5 种情绪，输出置信度与强度评分（1-10）
- **问题分类** — 归类为账单、技术、物流、账户、产品 6 大类型，评估复杂度（1-10）
- **自动回复** — 低复杂度工单生成个性化回复，支持 LLM 生成 + 预置模板双路径
- **智能升级** — 高冲突/高复杂度工单自动评分优先级并路由至对应人工团队
- **多渠道通知** — 升级工单通过 Slack/邮件/站内信推送给坐席
- **实时监控** — Prometheus 风格指标采集：处理量、Token 消耗、响应时间、自动回复率

## 快速开始

### 环境要求

- Python 3.10+
- OpenAI 兼容 API（GPT-4o 推荐）

### 安装

```bash
cd customer_service_agent
pip install -r requirements.txt
cp .env.example .env
# 编辑 .env 填入 OPENAI_API_KEY 等配置
```

### 运行

```bash
# Web 服务模式（推荐）
python main.py web --port 8080

# 轮询工单系统
python main.py poll --interval 30

# 单张工单测试
python main.py once '{"subject":"订单未收到","body":"已经两周了，这还是生日礼物！","customer_name":"张三"}'

# 批量处理 JSONL 文件
python main.py batch sample_tickets.jsonl
```

### API 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 健康检查 |
| `GET` | `/metrics` | 处理指标 |
| `POST` | `/webhook/ticket` | 工单 Webhook 接收 |
| `POST` | `/tickets/process` | 同步处理并返回结果 |

## 架构

```
┌──────────────┐     ┌─────────────────────────────────────────┐
│  工单系统 API  │────▶│              Orchestrator                │
│  (Webhook/    │     │  ┌──────────┐  ┌──────────┐  ┌────────┐ │
│   Poll)       │     │  │ Emotion  │─▶│Classifier│─▶│Decision│ │
└──────────────┘     │  │ Detector │  │          │  │ Gate   │ │
                     │  └──────────┘  └──────────┘  └───┬──┬─┘ │
                     │         AutoGen Agents             │  │   │
                     │  ┌────────────────┐  ┌────────────┐│  │   │
                     │  │ResponseGenerator│  │ Escalation ││  │   │
                     │  └───────┬────────┘  └──────┬─────┘│  │   │
                     └──────────│──────────────────│──────┘───┘
                                ▼                  ▼
                     ┌──────────────┐   ┌──────────────────┐
                     │  自动发送回复  │   │  通知人工坐席处理   │
                     └──────────────┘   └──────────────────┘
```

## 决策规则

| 条件 | 动作 |
|---|---|
| 情绪为 angry / urgent | 自动升级 |
| 情绪强度 ≥ 8 | 自动升级 |
| 问题复杂度 ≥ 7 | 自动升级 |
| 情绪强度 ≤ 6 且 复杂度 < 6 | 自动回复 |
| 情绪强度 = 7 或 复杂度 ≥ 6 | 人工复核 |

## 项目结构

```
customer_service_agent/
├── main.py                  # 入口：web / poll / once / batch
├── config.py                # 配置（LLM、工单系统、通知、阈值）
├── agents/
│   ├── orchestrator.py      # 编排器：串联全流程
│   ├── emotion_detector.py  # 情绪检测 Agent
│   ├── classifier.py        # 问题分类 Agent
│   ├── response_generator.py# 回复生成 Agent
│   └── escalation.py        # 升级路由 Agent
├── integrations/
│   ├── ticket_system.py     # 工单系统 HTTP 客户端
│   └── notification.py      # 通知服务（Slack/邮件）
├── models/
│   └── ticket.py            # 数据模型与枚举
├── utils/
│   ├── logger.py            # JSON 结构化日志
│   └── metrics.py           # 指标采集器
├── tests/                   # 单元测试（22 个）
├── sample_tickets.jsonl     # 示例工单
└── requirements.txt
```

## 运行测试

```bash
pytest tests/ -v
```
