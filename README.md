# FinGuard-AI：智能财务风控系统（v2.0 统一架构版）

> 一个面向跨境支付与财务结算场景的 AI 辅助风控系统，覆盖 **NL2SQL 智能查数、RAG 知识问答、Monthly Settlement 月结全链路** 三大核心能力。
> 
> 对外统一入口：`finguard.router.app.ask(query, session_id)`

---

## 1. 项目简介

FinGuard-AI 是基于 **10年财务系统 + 支付结算** 背景设计的个人项目，解决跨境支付场景下的四个真实痛点：

1. **数据查询门槛高**：非技术人员无法直接写 SQL 查数
2. **报告检索效率低**：大量历史报告无法快速定位关键信息
3. **月结对账耗时**：多渠道数据关联匹配、异常检测、报告生成全链路手工操作
4. **汇率/数据质量风险**：多币种结算时汇率漂移、脏数据导致对账偏差

---

## 2. 功能特性

### 2.1 四大模块

| 模块 | 路径 | 能力 | 一句话描述 |
|------|------|------|-----------|
| **NL2SQL** | `finguard/nl2sql/` | 自然语言 → SQL → 执行 → 解读 | "上个月苹果渠道收入多少" → 自动查数 |
| **RAG** | `core/rag/` | 检索增强生成 | "苹果渠道最近有什么问题" → 读报告回答 |
| **Monthly Settlement** | `finguard/monthly_settlement/` | 月结全链路自动化 | "生成11月月结报告" → 数据生成→匹配→计算→检测→报告 |
| **Router** | `finguard/router/` | 统一入口 + 意图路由 | 自动识别用户意图，分发到对应模块 |

### 2.2 底层框架（core/）

| 框架 | 路径 | 能力 |
|------|------|------|
| **统一异常检测** | `core/detectors/` + `core/strategies/` + `core/orchestrator.py` | 配置化检测：Detector（算法）+ Strategy（业务场景）+ Orchestrator（调度） |
| **LLM 集成** | `core/llm/` | SiliconFlow DeepSeek-V3（在线）/ Mock（离线）双模 |

---

## 3. 技术栈

- **Python 3.10+** | SQLite | YAML 配置驱动
- **NL2SQL**: Vanna + sqlparse + jieba（中文分词）
- **RAG**: TF-IDF + Jaccard + RRF 混合检索（无需向量库）
- **ML 检测**: sklearn (Isolation Forest, K-Means, StandardScaler)
- **月结**: 规则引擎 + ML 双轨检测（规则 100% 精确 + ML 覆盖未知）
- **LLM**: SiliconFlow DeepSeek-V3 API（Mock 兜底）

---

## 4. 快速开始

### 4.1 安装依赖

```bash
cd FinGuard-AI
pip install -r requirements.txt
```

### 4.2 配置 API Key（可选，默认 Mock 模式）

```bash
# 编辑 config.yaml
cat > config.yaml << 'EOF'
ai:
  api_key: "sk-your-siliconflow-key"
  model: "deepseek-ai/DeepSeek-V3"
  base_url: "https://api.siliconflow.cn/v1"
EOF
```

不配置也能跑，系统会自动使用 Mock 模式（离线可用）。

### 4.3 交互式对话入口（推荐）

```bash
python chat.py
```

启动后交互式提问：
```
❯ 苹果渠道2024年11月收入
📌 路由结果: nl2sql
💬 苹果渠道2024年11月收入为 35,557.53 元。

❯ 现在是什么日期？
📌 路由结果: general
💬 今天是 2026-07-18，星期五。

❯ /help
/help     显示可用指令
/quit     退出
/schema   查看数据库Schema（带语义注释）
/clear    清空对话历史
```

### 4.4 命令行入口

```bash
python main.py nl2sql    # NL2SQL 自然语言查数演示
python main.py rag       # RAG 知识问答演示
python main.py recon     # 月结对账演示
python main.py all       # 全部运行
```

### 4.5 编程接口

```python
from finguard.router.app import ask

# 1. 月结报告
result = ask("生成2024年11月月结报告", session_id="demo")
print(result["intent"])   # "monthly"
print(result["answer"][:200])  # Markdown 报告开头

# 2. 数据查询
result = ask("上个月苹果渠道收入多少", session_id="demo")
print(result["intent"])   # "nl2sql"
print(result["answer"])   # "2024年11月苹果渠道收入为 xxx 元..."

# 3. 报告问答
result = ask("苹果渠道最近有什么问题", session_id="demo")
print(result["intent"])   # "rag"
print(result["answer"])   # 基于历史报告的分析
```

### 4.6 运行月结 Demo（独立）

```bash
# 生成数据 → 训练 → 检测 → 报告
python -m finguard.monthly_settlement.demo
```

### 4.7 运行测试

```bash
python -m pytest tests/ -v
```

---

## 5. 目录结构

```
FinGuard-AI/
├── config.yaml                  # 全局业务配置（API Key等）
├── detection_config.yaml        # 统一异常检测框架配置
├── requirements.txt             # Python 依赖
├── README.md                    # 本文件
│
├── core/                        # 🔧 底层框架（模块共享）
│   ├── llm/                     # LLM 集成层（SiliconFlow / Mock）
│   │   ├── client.py            # LLMClient 统一接口
│   │   └── prompts.py           # 提示词模板
│   ├── rag/                     # RAG 引擎
│   │   ├── pipeline.py          # RAGPipeline 对外接口
│   │   ├── engine.py            # RAGEngine 核心逻辑
│   │   ├── store.py             # 混合检索（TF-IDF+Jaccard+RRF）
│   │   ├── guard.py             # FinGuard 风控检查
│   │   └── session.py           # 查询缓存（L1/L2）
│   ├── detectors/               # 通用检测算法
│   │   ├── base.py              # BaseDetector 抽象类
│   │   ├── zscore.py            # 滚动 Z-Score
│   │   ├── cusum.py             # CUSUM 累积和
│   │   ├── isolation_forest.py  # 孤立森林
│   │   ├── psi.py               # 群体稳定性指标
│   │   └── ...                  # 更多检测器
│   ├── strategies/              # 业务策略
│   │   ├── base.py              # BaseStrategy
│   │   ├── exchange_rate.py     # 汇率策略
│   │   ├── report_integrity.py  # 报表完整性
│   │   └── cross_recon.py       # 交叉对账 ML 增强
│   ├── orchestrator.py          # 调度器
│   ├── models.py                # 数据模型（AnomalyResult等）
│   └── factories.py             # 工厂模式
│
├── finguard/                    # 🏗️ 业务模块
│   ├── router/                  # 统一入口
│   │   ├── app.py               # 对外暴露 ask() 函数
│   │   ├── query_router.py      # QueryRouter 类（意图路由）
│   │   ├── result_interpreter.py # 结果→自然语言
│   │   └── session_manager.py   # 对话历史管理
│   │
│   ├── nl2sql/                  # NL2SQL 自然语言查数
│   │   ├── pipeline.py          # NL2SQLPipeline 主流程
│   │   ├── intent_classifier.py # 意图识别（规则版）
│   │   ├── schema_manager.py    # Schema Registry 管理
│   │   ├── table_retrieval.py   # 表检索
│   │   ├── sql_generator.py     # SQL 生成（LLM）
│   │   ├── sql_validator.py     # SQL 校验（语法+安全）
│   │   ├── sql_executor.py      # SQL 执行
│   │   └── demo.py              # 独立演示
│   │
│   └── monthly_settlement/      # 月结全链路
│       ├── monthly_pipeline.py  # 月结主流程编排
│       ├── data_generator.py    # 模拟数据生成 + 异常注入
│       ├── matcher.py           # 关联匹配
│       ├── calculator.py        # 财务计算
│       ├── ml_detector.py       # L2 ML 异常检测（双轨：规则+ML）
│       ├── pattern_detector.py  # L4 模式发现（K-Means）
│       ├── predictor.py         # L1 预测（基线区间）
│       ├── anomaly_detector.py  # 异常汇总（规则+ML）
│       ├── reconciler.py        # 平衡核对（7项核对）
│       ├── report_generator.py  # 报告生成（LLM）
│       └── demo.py              # 独立演示
│
├── module_a/                    # 汇率哨兵（已迁移至 core 框架）
├── module_b/                    # 数据质量官（已迁移至 core 框架）
├── module_c/                    # 智能对账官（已接入 CrossReconStrategy）
│
├── tests/                       # pytest 测试
├── docs/                        # 📚 架构文档
│   ├── architecture.md          # 整体架构图
│   ├── interfaces.md            # 模块接口清单
│   └── data_dictionary.md       # 数据字典
│
├── data/                        # 数据文件
│   ├── finguard.db              # NL2SQL 测试数据 + RAG 知识库
│   ├── monthly_settlement.db    # 月结数据
│   ├── rag_index/               # RAG 持久化索引
│   └── ml_model/                # ML 模型（.pkl）
│
└── dashboard/                   # Streamlit 看板（可选）
```

---

## 6. 架构设计

详见 [docs/architecture.md](docs/architecture.md)，包含：

- 四层整体架构图（用户层 → 路由层 → 模块层 → 结果层）
- 数据流全景（Mermaid 图）
- NL2SQL / RAG / Monthly 三个子架构详细流程
- Core 统一检测框架设计
- 模块依赖关系图
- 关键设计决策（为什么用规则路由？为什么双轨检测？）

---

## 7. 各模块入口说明

### 7.1 统一入口（推荐）

```python
from finguard.router.app import ask

result = ask("生成2024年11月月结报告", session_id="user_001")
# result = {
#   "query": "生成2024年11月月结报告",
#   "intent": "monthly",
#   "answer": "# 2024年11月月结报告...",
#   "data": {...},
#   "sources": ["monthly_settlement"],
#   "warnings": [],
#   "execution_time_ms": 1234.56,
# }
```

### 7.2 NL2SQL（独立使用）

```python
from finguard.nl2sql.pipeline import NL2SQLPipeline
from finguard.nl2sql.schema_manager import build_schema_registry

pipeline = NL2SQLPipeline(db_path="./data/finguard.db")
registry = build_schema_registry("./data/finguard.db")
pipeline.train_schema(registry)

result = pipeline.run("上个月苹果渠道收入多少")
# result = {
#   "sql_generated": {"sql": "SELECT SUM(amount)..."},
#   "execution": {"success": True, "rows": [...], "columns": [...]},
#   "tables": [...],
# }
```

### 7.3 RAG（独立使用）

```python
from core.rag.pipeline import RAGPipeline

rag = RAGPipeline(persist_dir="./data/rag_index")
result = rag.run("苹果渠道最近有什么问题", session_id="user_001")
# result = {
#   "success": True,
#   "answer": "根据历史报告...",
#   "sources": [{"content": "...", "source": "report_2024_11.md"}],
#   "confidence": 0.95,
# }
```

### 7.4 Monthly Settlement（独立使用）

```python
from finguard.monthly_settlement.monthly_pipeline import run_monthly_settlement

result = run_monthly_settlement("2024-11")
# result = {
#   "month": "2024-11",
#   "report_path": "monthly_report_2024-11.md",
#   "ml_result": {"high_confidence": 9, "low_confidence": 9, ...},
#   "anomaly_result": {"p0_count": 1, "p1_count": 3, ...},
#   ...
# }
```

---

## 8. 项目亮点（面试核心）

1. **业务场景真实**：基于某公司海外游戏支付结算经验，覆盖内部信息流、渠道回调、资金结算、财务账面四层级对账
2. **统一入口设计**：`ask()` 一个函数对接所有场景，意图路由自动分发
3. **双轨检测架构**：规则层（100% 精确，0 误报）+ ML 层（覆盖未知），各司其职
4. **财务闭环完整**：从交易发生 → 渠道确认 → 资金到账 → 财务确认，覆盖全链路
5. **统一异常检测框架**：Detector + Strategy + Orchestrator，新增场景只需加 YAML 配置
6. **RAG 风控设计**：数字校验 + 日期校验 + 概念校验，防止 LLM  hallucination

---

## 9. 接口清单

详见 [docs/interfaces.md](docs/interfaces.md)。

## 10. 数据字典

详见 [docs/data_dictionary.md](docs/data_dictionary.md)。

---

## 许可证

MIT
