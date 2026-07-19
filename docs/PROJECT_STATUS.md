# FinGuard-AI 项目现状说明

> 本文档记录截至 2026-07-19 的项目真实代码状态，用于对齐 README / ARCHITECTURE 等文档与实现。

---

## 1. 整体状态概览

| 模块 | 状态 | 说明 |
|------|------|------|
| `core/` 统一异常检测框架 | ✅ 已实现 | Detector + Strategy + Orchestrator，28 个 pytest 用例通过 |
| `module_a/` 汇率哨兵 | ✅ 可运行 | 已接入 `core` 框架，作为兼容层保留 |
| `module_b/` 数据质量官 | ✅ 可运行 | 已接入 `core` 框架，作为兼容层保留 |
| `module_c/` 智能对账官 | ✅ 可运行 | 已接入 `core` 框架，作为兼容层保留 |
| `finguard/router/` | ✅ 已实现 | `app.py` 统一入口、`query_router.py`、`result_interpreter.py`、`session_manager.py` |
| `finguard/nl2sql/` | ✅ 已实现 | `pipeline.py` + `sql_generator.py` + `sql_validator.py` + `sql_executor.py` + `post_query_verifier.py` + `table_retrieval.py` + `schema_manager.py` |
| `finguard/monthly_settlement/` | ✅ 已实现 | `monthly_pipeline.py` + `data_generator.py` + `matcher.py` + `calculator.py` + `ml_detector.py` + `pattern_detector.py` + `predictor.py` + `anomaly_detector.py` + `reconciler.py` + `report_generator.py` |
| `core/rag/` | ✅ 已实现 | `engine.py` + `models.py` + `store.py` + `guard.py` + `session.py` + `pipeline.py` |
| `chat.py` / `main.py` | ✅ 可运行 | 统一入口已打通 |
| `run_all.py` | ✅ 可运行 | 项目骨架入口 |

---

## 2. 已验证可运行的命令

```bash
cd /path/to/FinGuard-AI
source venv/bin/activate

# 1. 统一异常检测框架测试
pytest tests/test_core_framework.py -v          # 14 passed
pytest tests/test_module_a_migration.py -v      # 9 passed
pytest tests/test_module_c_migration.py -v      # 5 passed

# 2. 统一入口
python chat.py
python main.py nl2sql --demo
python main.py rag
python main.py recon --month 2024-11
python main.py all

# 3. 旧版独立入口
python module_a/run_fetch.py
python module_b/run_stepwise.py
python module_c/run_reconcile.py --scene ACCOUNTING --period 2026-07

# 4. 项目信息骨架
python run_all.py
```

---

## 3. 已知限制

| 限制 | 说明 |
|------|------|
| RAG 检索方案 | 当前 `core/rag/` 使用 **TF-IDF + Jaccard + RRF**，而非 `docs/RAG架构设计` 中规划的 Chroma + 向量 + BM25。已可运行，但语义匹配能力有限。 |
| LLM 模式 | 未配置 API Key 时走 Mock 模式，回答基于规则模板，非真实 LLM 生成。配置 `SILICONFLOW_API_KEY` 后可调用真实模型。 |
| 月结数据 | 使用 `data/monthly_settlement.db` 中的模拟数据，首次运行 `recon` 会自动生成。 |
| NL2SQL SQL 生成 | 无 API Key 时走 Mock 规则生成，覆盖常见查询；有 Key 后走 LLM 生成。 |

---

## 4. 关键文件清单

### 4.1 `finguard/router/`

- `app.py` — 统一对外入口 `ask()` / `reset_session()`
- `query_router.py` — 意图路由 + 各链路处理器
- `result_interpreter.py` — 结果格式化
- `session_manager.py` — 会话历史管理

### 4.2 `finguard/nl2sql/`

- `config.py` — NL2SQL 配置（数据库路径、LLM 配置、安全关键词）
- `pipeline.py` — 主流程
- `schema_manager.py` — Schema 读取与语义注释
- `table_retrieval.py` — 表检索
- `sql_generator.py` — SQL 生成（LLM + Mock 兜底）
- `sql_validator.py` — SQL 安全校验
- `sql_executor.py` — SQL 执行
- `post_query_verifier.py` — 查后核验与结果格式化
- `pre_query_analyzer.py` — 查前语义分析
- `intent_classifier.py` — 意图分类

### 4.3 `finguard/monthly_settlement/`

- `monthly_pipeline.py` — 月结主流程
- `data_generator.py` — 模拟数据生成
- `matcher.py` — 交易流水与渠道账单关联匹配
- `calculator.py` — 财务计算（channel_fee / net_revenue / 时间特征）
- `predictor.py` — L1 预测与偏差比较
- `ml_detector.py` — L2 ML 异常检测（规则 + Isolation Forest）
- `pattern_detector.py` — L4 模式发现（K-Means 聚类）
- `anomaly_detector.py` — 异常汇总
- `reconciler.py` — 7 项核对
- `report_generator.py` — 报告生成

### 4.4 `core/rag/`

- `__init__.py`
- `engine.py` — RAG 主引擎
- `models.py` — 数据模型
- `store.py` — 文档存储与混合检索（TF-IDF + Jaccard + RRF）
- `guard.py` — 风控与事实校验
- `session.py` — 缓存与会话管理
- `pipeline.py` — `RAGPipeline` 封装

### 4.5 顶层文件

- `demo_rag.py` — RAG 演示入口

---

## 5. 测试覆盖现状

| 测试文件 | 状态 |
|---------|------|
| `tests/test_core_framework.py` | ✅ 14 passed |
| `tests/test_module_a_migration.py` | ✅ 9 passed |
| `tests/test_module_c_migration.py` | ✅ 5 passed |
| `tests/test_rag.py` | ⚠️ 仍依赖旧 `core.rag.models` 字段名，需同步更新 |
| `finguard/` 模块测试 | ⚠️ 尚未补充 |

---

## 6. 建议后续行动

### P1：增强与优化
1. **RAG 向量检索升级**：当前 TF-IDF 方案可运行，但长期建议按 `docs/RAG架构设计` 迁移到 Chroma + sentence-transformers + BM25
2. **LLM 真实调用**：配置 `SILICONFLOW_API_KEY` 后验证真实 LLM 链路
3. **测试覆盖**：为 `finguard/nl2sql`、`finguard/monthly_settlement`、`finguard/router` 补充 pytest
4. **修复 `tests/test_rag.py`**：使其与当前 `core.rag.models` 字段名一致

### P2：工程完善
1. 清理 `__pycache__` 和 `.pytest_cache`
2. 统一日志输出，减少 jieba/sklearn 的 FutureWarning
3. 数据库路径统一走配置，减少硬编码

---

## 7. 历史备注

- `rag_system/` 目录曾在 2026-07-13 前后按 `docs/RAG架构设计` 实现过一套完整 RAG 源码（含 `models.py`、`config.py`、`cache.py`、`guard.py`、`retriever.py`、`llm.py`、`session.py`、`knowledge.py`、`rag.py`、`demo.py` 及 pytest 测试），但在当前文件系统快照中未保留源码，仅有 `.pyc` 缓存残留。
- 当前 `core/rag/` 为重新实现的可用版本，与 `rag_system/` 设计目标一致但实现不同。

---

*最后更新：2026-07-19*
