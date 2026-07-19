# FinGuard-AI：智能财务风控系统

> 一个面向跨境支付与财务结算场景的 AI 辅助风控系统。

---

## 1. 项目简介

FinGuard-AI 聚焦跨境支付场景下的四类真实痛点：

1. **汇率波动不可控**：多币种结算时汇率异常导致结算金额偏差
2. **数据质量不可信**：多渠道数据接入时脏数据导致对账基础不牢
3. **对账差异难归因**：内部系统、支付渠道、银行流水、财务账面四方数据口径不一致
4. **智能查询门槛高**：非技术人员难以直接查数、读报告

当前版本已实现 **统一异常检测框架**、原三模块迁移接入，以及 **NL2SQL 自然语言查数 / RAG 报告问答 / Monthly Settlement 月结全链路** 上层能力。所有模块均可独立运行，并可通过 `chat.py` / `main.py` 统一入口访问。

---

## 2. 已实现能力

### 2.1 Core 统一异常检测框架

| 路径 | 能力 | 状态 |
|------|------|------|
| `core/detectors/` | 通用检测算法：Z-Score、CUSUM、PSI、Isolation Forest、Caliber Cluster 等 | ✅ |
| `core/strategies/` | 业务策略：汇率策略、报表完整性、交叉对账 | ✅ |
| `core/orchestrator.py` | 配置化调度器 | ✅ |
| `core/llm/` | LLM 统一封装（SiliconFlow / Mock 双模） | ✅ |

### 2.2 原三模块（已迁移接入 core 框架）

| 模块 | 路径 | 能力 | 状态 |
|------|------|------|------|
| Module A 汇率哨兵 | `module_a/` | 多源汇率抓取、交叉验证、时序异常检测、ARIMA 预测 | ✅ |
| Module B 数据质量官 | `module_b/` | 1万行订单生成、脏数据注入、ETL 清洗、聚合校验 | ✅ |
| Module C 智能对账官 | `module_c/` | 四场景对账、口径适配、规则引擎、AI 归因 | ✅ |

### 2.3 v2.0 上层能力

| 能力 | 路径 | 设计目标 | 状态 |
|------|------|---------|------|
| NL2SQL 自然语言查数 | `finguard/nl2sql/` | 自然语言 → SQL → 执行 → 解读 | ✅ |
| RAG 报告问答 | `core/rag/` | 检索增强生成，回答历史报告问题 | ✅ |
| Monthly Settlement 月结 | `finguard/monthly_settlement/` | 数据生成 → 匹配 → 计算 → 检测 → 报告 | ✅ |
| 统一对话入口 | `chat.py` / `finguard/router/` | 自动意图路由，分发到对应模块 | ✅ |

**注意**：NL2SQL 和 RAG 在**未配置 API Key 时走 Mock 模式**（基于规则模板），配置 `SILICONFLOW_API_KEY` 后可调用真实 LLM。RAG 当前实现为 TF-IDF + Jaccard + RRF，语义匹配能力较 `docs/RAG架构设计` 中规划的向量方案弱。

---

## 3. 技术栈

- **Python 3.10+** | SQLite | YAML 配置驱动
- **统计检测**：CUSUM、滚动 Z-Score、变异系数自适应、PSI
- **机器学习**：scikit-learn（Isolation Forest、K-Means、StandardScaler）
- **LLM**：SiliconFlow DeepSeek-V3 / Mock 兜底
- **架构模式**：规则引擎 + 场景路由 + 配置化检测

---

## 4. 快速开始

### 4.1 安装依赖

```bash
cd /path/to/FinGuard-AI
source venv/bin/activate
pip install -r requirements.txt
```

### 4.2 配置 API Key（可选）

```bash
# 编辑 config.yaml
ai:
  api_key: "sk-your-siliconflow-key"
  model: "deepseek-ai/DeepSeek-V3"
  base_url: "https://api.siliconflow.cn/v1"
```

未配置时系统会使用 Mock 模式，离线可用。

### 4.3 统一对话入口（推荐）

```bash
# 交互式对话
python chat.py

# 命令行统一入口
python main.py nl2sql --demo   # NL2SQL 演示
python main.py rag             # RAG 演示
python main.py recon --month 2024-11  # 月度对账
python main.py all             # 全部运行
```

### 4.4 编程接口

```python
from finguard.router.app import ask

# 数据查询
result = ask("苹果渠道2024年11月收入多少", session_id="demo")

# 报告分析
result = ask("苹果渠道最近有什么问题", session_id="demo")

# 月结报告
result = ask("生成2024年11月月结报告", session_id="demo")
```

### 4.5 运行旧版独立模块

```bash
# 统一异常检测框架测试
pytest tests/test_core_framework.py -v
pytest tests/test_module_a_migration.py -v
pytest tests/test_module_c_migration.py -v

# 汇率哨兵
python module_a/run_fetch.py

# 数据质量官
python module_b/run_stepwise.py

# 智能对账官
python module_c/run_reconcile.py --scene ACCOUNTING --period 2026-07
```

---

## 5. 目录结构

```
FinGuard-AI/
├── README.md                       # 本文件
├── config.yaml                     # 全局业务配置
├── detection_config.yaml           # 统一异常检测框架配置
├── requirements.txt                # Python 依赖
├── run_all.py                      # 项目骨架入口
│
├── core/                           # 🔧 统一异常检测框架（已实现）
│   ├── config_loader.py
│   ├── models.py                   # AnomalyResult 等数据模型
│   ├── orchestrator.py             # 配置化调度器
│   ├── factories.py                # Detector / Strategy 工厂
│   ├── detectors/                  # 通用检测算法
│   │   ├── base.py
│   │   ├── zscore.py
│   │   ├── cusum.py
│   │   ├── volatility_ratio.py
│   │   ├── psi.py
│   │   ├── isolation_forest.py
│   │   ├── channel_drift.py
│   │   ├── completeness_drift.py
│   │   ├── time_pattern.py
│   │   ├── rare_combination.py
│   │   ├── mean_shift.py
│   │   ├── caliber_cluster.py
│   │   ├── fuzzy_match.py
│   │   ├── severity_rank.py
│   │   ├── root_cause_cluster.py
│   │   └── arrival_time_predictor.py
│   ├── strategies/                 # 业务策略
│   │   ├── base.py
│   │   ├── exchange_rate.py
│   │   ├── report_integrity.py
│   │   └── cross_recon.py
│   ├── llm/                        # LLM 封装
│   │   ├── client.py
│   │   ├── prompts.py
│   │   └── llm_detectors.py
│   └── rag/                        # ✅ RAG 引擎（TF-IDF + Jaccard + RRF）
│       ├── __init__.py
│       ├── engine.py
│       ├── models.py
│       ├── store.py
│       ├── guard.py
│       ├── session.py
│       └── pipeline.py
│
├── finguard/                       # 🏗️ 上层业务模块（已实现）
│   ├── router/                     # 统一入口与意图路由
│   │   ├── __init__.py
│   │   ├── app.py                  # 统一入口 ask()
│   │   ├── query_router.py
│   │   ├── result_interpreter.py
│   │   └── session_manager.py
│   ├── nl2sql/                     # 自然语言查数
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── pipeline.py
│   │   ├── intent_classifier.py
│   │   ├── pre_query_analyzer.py
│   │   ├── schema_manager.py
│   │   ├── table_retrieval.py
│   │   ├── sql_generator.py
│   │   ├── sql_validator.py
│   │   ├── sql_executor.py
│   │   └── post_query_verifier.py
│   └── monthly_settlement/         # 月结全链路
│       ├── __init__.py
│       ├── monthly_pipeline.py
│       ├── data_generator.py
│       ├── matcher.py
│       ├── calculator.py
│       ├── predictor.py
│       ├── ml_detector.py
│       ├── pattern_detector.py
│       ├── anomaly_detector.py
│       ├── reconciler.py
│       └── report_generator.py
│
├── module_a/                       # 汇率哨兵（兼容层）
├── module_b/                       # 数据质量官（兼容层）
├── module_c/                       # 智能对账官（兼容层）
│
├── tests/                          # pytest 测试
│   ├── conftest.py
│   ├── test_core_framework.py      # ✅ 14 passed
│   ├── test_module_a_migration.py  # ✅ 9 passed
│   ├── test_module_c_migration.py  # ✅ 5 passed
│   └── test_rag.py                 # ⚠️ 需同步更新字段名
│
├── docs/                           # 📚 文档
│   ├── ARCHITECTURE.md             # 架构设计
│   ├── ARCHITECTURE_v1.md          # 旧版架构
│   ├── SYSTEM_ARCHITECTURE_AND_TECHNICAL_DOCUMENT.md
│   ├── PROJECT_STATUS.md           # 项目现状说明（本文档必读）
│   ├── RAG架构设计
│   ├── module_a_technical_article.md
│   ├── module_b_technical_article.md
│   ├── project_article.md
│   ├── article_finguard_evolution.md
│   ├── 公众号文章_财务AI落地实践.md
│   └── 模块A技术文档-原始材料.md
│
├── data/                           # 数据文件
│   ├── exchange_rates.db
│   ├── module_a/
│   ├── module_b/
│   └── module_c/
│
└── dashboard/                      # Streamlit 看板（可选）
    └── app.py
```

---

## 6. 架构设计

详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

当前架构已实现四层设计：

1. **用户层**：`chat.py` / `main.py`
2. **路由层**：`finguard/router/`
3. **模块层**：`finguard/nl2sql/`、`core/rag/`、`finguard/monthly_settlement/`
4. **结果层**：统一返回自然语言/报告/Markdown

底层 `core/` 框架提供统一异常检测能力，上层模块可独立运行也可通过统一入口调度。

---

## 7. 模块入口说明

### 7.1 统一入口（已实现）

```python
from finguard.router.app import ask

# 数据查询
result = ask("苹果渠道2024年11月收入多少", session_id="user_001")
print(result["intent"])   # "nl2sql"
print(result["answer"])   # "119,187.59"

# 报告分析
result = ask("苹果渠道最近有什么问题", session_id="user_001")
print(result["intent"])   # "rag"

# 月结报告
result = ask("生成2024年11月月结报告", session_id="user_001")
print(result["intent"])   # "monthly"
```

### 7.2 Module A / B / C（当前可用）

```bash
python module_a/run_fetch.py
python module_b/run_stepwise.py
python module_c/run_reconcile.py --scene ACCOUNTING --period 2026-07
```

### 7.3 Core 框架编程接口

```python
from core.orchestrator import Orchestrator
from core.config_loader import load_config

config = load_config("detection_config.yaml")
orchestrator = Orchestrator(config)
result = orchestrator.run(df)
```

---

## 8. 项目亮点

1. **统一异常检测框架**：Detector（算法）+ Strategy（业务场景）+ Orchestrator（调度），新增场景只需改 YAML 配置
2. **业务场景真实**：覆盖跨境支付中的汇率、数据质量、对账三大财务痛点
3. **财务闭环完整**：从交易发生 → 渠道确认 → 资金到账 → 财务确认，覆盖全链路
4. **模块可独立运行**：Module A/B/C 既可独立使用，也可通过 core 框架被上层统一调度
5. **防御性设计**：Decimal 零值陷阱处理、双边匹配率取最小值、操作符硬编码避免配置错误

---

## 9. 已知限制

- RAG 当前实现为 **TF-IDF + Jaccard + RRF**，语义匹配能力较 `docs/RAG架构设计` 中规划的 Chroma + 向量 + BM25 方案弱，但已可运行。
- NL2SQL / RAG 在**未配置 API Key 时走 Mock 模式**（基于规则模板），配置 `SILICONFLOW_API_KEY` 后可调用真实 LLM。
- `tests/test_rag.py` 仍需同步更新字段名以适配当前 `core.rag.models`。

完整现状清单见 [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md)。

---

## 10. 下一步计划

1. **RAG 向量检索升级**：按 `docs/RAG架构设计` 迁移到 Chroma + sentence-transformers + BM25（可选）
2. **LLM 真实调用验证**：配置 `SILICONFLOW_API_KEY` 后验证真实 LLM 链路
3. **测试覆盖**：修复 `tests/test_rag.py`，为 `finguard/` 模块补充 pytest
4. **工程完善**：清理缓存、统一日志、减少 FutureWarning

---

## 许可证

MIT
