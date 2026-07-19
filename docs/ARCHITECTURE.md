# FinGuard-AI 架构设计

> 本文档描述 FinGuard-AI 的整体架构设计，并区分**已实现部分**与**v2.0 设计目标**。
> 版本: v2.0-draft | 最后更新: 2026-07-18

---

## 1. 架构现状

当前项目分为两个层次：

```
┌─────────────────────────────────────────────────────────────────────┐
│              上层业务模块（v2.0 设计目标，部分实现）                  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────────┐ │
│  │ NL2SQL      │  │ RAG         │  │ Monthly Settlement          │ │
│  │ 自然语言查数 │  │ 报告问答    │  │ 月结全链路                   │ │
│  │ finguard/   │  │ core/rag/   │  │ finguard/monthly_settlement/│ │
│  │ nl2sql/     │  │             │  │                             │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────────┘ │
│                              │                                      │
│                    ┌─────────┴─────────┐                            │
│                    │  Router 统一入口   │                            │
│                    │ finguard/router/   │                            │
│                    └─────────┬─────────┘                            │
└──────────────────────────────┼──────────────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│              底层统一框架（已实现并测试通过）                         │
│                         core/                                       │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ Orchestrator  +  Strategy  +  Detector  +  LLM Client       │   │
│  │ 配置化调度      业务场景组合      通用算法      大模型封装    │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### 已实现部分

- `core/` 统一异常检测框架
- `module_a/b/c/` 兼容层，已接入 core 框架
- `tests/test_core_framework.py` 等 28 个测试用例通过

### 设计目标部分

- `finguard/router/` 统一入口
- `finguard/nl2sql/` 自然语言查数
- `finguard/monthly_settlement/` 月结全链路
- `core/rag/` 检索增强问答

完整四层架构见第 2 节。

---

## 2. 目标四层架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                         用户层 (User Layer)                          │
│  自然语言输入                                                        │
│  "上个月苹果渠道收入多少"                                            │
│  "生成2024年11月月结报告"                                            │
│  "苹果渠道最近有什么问题"                                            │
└────────────────────────────────────┬────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      路由层 (Router Layer)                           │
│              finguard/router/                                        │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  QueryRouter                                                 │   │
│  │  ├── 意图识别 (intent_classifier.classify)                  │   │
│  │  │      'nl2sql' | 'rag' | 'mixed' | 'monthly'             │   │
│  │  ├── 关键词拦截                                              │   │
│  │  ├── 会话管理                                                │   │
│  │  └── 结果解读                                                │   │
│  └─────────────────────────────────────────────────────────────┘   │
└────────────────────────────────────┬────────────────────────────────┘
                                     ▼
┌──────────────┬──────────────┬─────────────────────────────────────────┐
│   NL2SQL     │     RAG      │           Monthly Settlement            │
│  查数链路    │  读报告链路  │              月结链路                    │
│  finguard/   │   core/rag/  │         finguard/monthly_settlement/     │
│   nl2sql/    │              │                                          │
└──────────────┴──────────────┴─────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    结果解读层 (Result Layer)                         │
│  ┌───────────────┬───────────────┬────────────────────────────────┐ │
│  │ NL2SQL 结果   │ RAG 结果      │ Monthly 结果                   │ │
│  │ 数字→自然语言  │ 文本+来源标注 │ Markdown 完整报告              │ │
│  └───────────────┴───────────────┴────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

**当前状态**：路由层与三个模块层的源码尚未补齐，`core/` 框架层已完整实现。

---

## 3. 数据流设计

```mermaid
flowchart TB
    subgraph User["👤 用户"]
        Q["自然语言提问"]
    end

    subgraph Router["🔄 路由层 (finguard/router/)"]
        IC["意图识别"]
        KW["关键词拦截"]
        SM["会话管理"]
    end

    subgraph NL2SQL["📊 NL2SQL (finguard/nl2sql/)"]
        TM["表检索"]
        SG["SQL生成"]
        SV["SQL校验"]
        SE["SQL执行"]
        RI["结果解读"]
    end

    subgraph RAG["📚 RAG (core/rag/)"]
        CACHE["缓存"]
        GUARD["风控"]
        RET["混合检索"]
        CTX["上下文组装"]
        LLM1["LLM生成"]
        FACT["事实校验"]
    end

    subgraph Monthly["📅 月结 (finguard/monthly_settlement/)"]
        DG["数据生成"]
        MA["关联匹配"]
        CA["财务计算"]
        L2["ML检测"]
        REC["核对"]
        REP["报告生成"]
    end

    subgraph Core["🔧 Core 框架"]
        ORCH["Orchestrator"]
        DET["Detectors"]
        STRAT["Strategies"]
        LLMC["LLMClient"]
    end

    subgraph DB["💾 数据源"]
        S1["SQLite"]
        RAG_IDX["RAG Index"]
    end

    Q --> IC
    IC --> KW
    KW -->|nl2sql| TM
    KW -->|rag| CACHE
    KW -->|monthly| DG

    TM --> SG --> SV --> SE --> RI
    CACHE --> GUARD --> RET --> CTX --> LLM1 --> FACT
    DG --> MA --> CA --> L2 --> REC --> REP

    SE --> S1
    RET --> RAG_IDX
    DG --> S1

    LLM1 --> LLMC
    L2 --> DET
    ORCH --> DET --> STRAT
```

**当前状态**：图中灰色/虚线模块（路由层、NL2SQL pipeline、RAG pipeline、月结 pipeline）源码缺失，仅有局部实现。

---

## 4. Core 统一异常检测框架（已实现）

### 4.1 架构

```
输入数据 (DataFrame / List[dict])
    ↓
┌──────────────────────────────────────────────────────────────┐
│ Orchestrator (core/orchestrator.py)                          │
│  - 读取 detection_config.yaml                                │
│  - 按配置创建 Strategy + Detector 实例                     │
└──────────────────────────────────────────────────────────────┘
    ↓
┌──────────────────────────────────────────────────────────────┐
│ Strategy (core/strategies/)                                  │
│  - ExchangeRateStrategy      : 汇率三层检测                  │
│  - ReportIntegrityStrategy   : 报表完整性校验                │
│  - CrossReconStrategy        : 交叉对账 ML 增强            │
│  - 每个 Strategy 组合多个 Detector                          │
└──────────────────────────────────────────────────────────────┘
    ↓
┌──────────────────────────────────────────────────────────────┐
│ Detector (core/detectors/)                                   │
│  - ZScoreDetector            : 滚动 Z-Score                 │
│  - CUSUMDetector             : CUSUM 累积和                 │
│  - VolatilityRatioDetector   : 波动率自适应                  │
│  - PSIDetector               : 群体稳定性指标               │
│  - IsolationForestDetector   : 孤立森林                     │
│  - CaliberClusterDetector    : 口径聚类                     │
│  - FuzzyMatchDetector        : 模糊匹配                     │
│  - ...                                                       │
│  每个 Detector 只实现算法，不关心业务                         │
└──────────────────────────────────────────────────────────────┘
    ↓
输出: AnomalyResult (list)
    ↓
OrchestratorResult (汇总 + 告警规则评估)
    ↓
LLM 归因简报 (可选)
```

### 4.2 配置示例

见 `detection_config.yaml`：

```yaml
strategies:
  - name: "exchange_rate_monitor"
    business_scene: "汇率波动监控"
    detectors:
      - type: "z_score"
        params:
          threshold: 3.0
          window_size: 30
      - type: "cusum"
        params:
          threshold: 5.0
          drift: 0.005
```

### 4.3 测试结果

```bash
pytest tests/test_core_framework.py -v          # 14 passed
pytest tests/test_module_a_migration.py -v      # 9 passed
pytest tests/test_module_c_migration.py -v      # 5 passed
```

---

## 5. 上层模块设计（v2.0 目标）

### 5.1 NL2SQL：Schema → SQL → 结果

```
用户问题: "上个月苹果渠道收入多少"
    ↓
Step 1: 意图确认（路由层）
    ↓
Step 2: 表检索 → 筛选相关表
    ↓
Step 3: Schema 组装 → 带语义注释的 DDL
    ↓
Step 4: SQL 生成 → LLM 生成 SQL
    ↓
Step 5: SQL 校验 → 语法 + 安全校验
    ↓
Step 6: SQL 执行 → SQLite 执行
    ↓
Step 7: 结果解读 → 自然语言总结
```

**当前状态**：
- `schema_manager.py`：可读取 SQLite PRAGMA 生成带语义注释的 DDL ✅
- `intent_classifier.py`：规则意图分类 ✅
- `pre_query_analyzer.py`：查前 LLM 语义分析 ⚠️ 依赖 `config.py` 缺失
- `pipeline.py`、`sql_generator.py`、`sql_validator.py`、`sql_executor.py`：缺失 ❌

### 5.2 RAG：检索 + 生成 + 校验

```
用户问题: "苹果渠道最近有什么问题"
    ↓
Step 1: 缓存检查
    ↓
Step 2: FinGuard 风控检查
    ↓
Step 3: 混合检索 → TF-IDF + Jaccard / 向量 + BM25
    ↓
Step 4: 上下文组装
    ↓
Step 5: LLM 生成
    ↓
Step 6: 事实校验
    ↓
输出: {"answer": "...", "sources": [...], "confidence": 0.95}
```

**当前状态**：
- `core/rag/engine.py`：存在，采用 TF-IDF + Jaccard + RRF ⚠️ 依赖 `core/rag/models.py` 等缺失
- `docs/RAG架构设计`：描述 Chroma + 向量 + BM25 方案，对应源码未实现

### 5.3 Monthly Settlement：月结全链路

```
输入月份: "2024-11"
    ↓
Layer 0: 数据生成
    ↓
Layer 1: L1 预测
    ↓
Layer 2: 关联匹配
    ↓
Layer 3: 财务计算
    ↓
Layer 4: L2 ML 检测（规则 + ML 双轨）
    ↓
Layer 5: L4 模式发现
    ↓
Layer 6: 核对
    ↓
Layer 7: 异常汇总
    ↓
Layer 8: 预测偏差
    ↓
Layer 9: 报告生成
```

**当前状态**：
- `matcher.py`、`report_generator.py`：存在 ✅
- `monthly_pipeline.py`、`data_generator.py`、`calculator.py`、`ml_detector.py` 等：缺失 ❌

---

## 6. 模块依赖关系

### 已实现依赖

```
core/
    ├── config_loader.py
    ├── models.py
    ├── factories.py
    ├── orchestrator.py
    ├── detectors/
    ├── strategies/
    └── llm/

module_a/  →  core/detectors, core/models, core/orchestrator
module_b/  →  core/orchestrator
module_c/  →  core/models, core/orchestrator
tests/     →  core/, module_a/, module_c/
```

### 设计目标依赖

```
finguard/router/
    ├── app.py                  → 统一入口 ask()
    ├── query_router.py         → 意图识别
    ├── result_interpreter.py   → 结果解读
    └── session_manager.py      → 对话历史
        │
        ├─ finguard/nl2sql/pipeline.py
        ├─ core/rag/pipeline.py
        └─ finguard/monthly_settlement/monthly_pipeline.py
```

**当前状态**：上述上层依赖模块源码缺失。

---

## 7. 关键设计决策

### 7.1 为什么 Detector 与 Strategy 分离？

- **Detector** 只实现通用算法，不关心业务场景
- **Strategy** 定义业务场景下使用哪些 Detector 及告警规则
- 新增业务场景只需新增 YAML 配置和 Strategy 类，无需修改算法

### 7.2 为什么规则 + ML 双轨检测？

- **规则层**：已知必犯的确定性规则，0 误报
- **ML 层**：未知可疑的统计离群，覆盖边界 case
- 规则异常直接 P0 报警，ML 异常抽样复核

### 7.3 为什么 Module A/B/C 作为兼容层保留？

- 已有独立的入口和测试
- 通过桥接代码接入 core 框架
- 便于上层统一调度时逐步替换

### 7.4 为什么 RAG 当前未完整实现？

- `core/rag/engine.py` 采用了 TF-IDF + Jaccard 方案
- `docs/RAG架构设计` 规划了 Chroma + 向量 + BM25 方案
- 两种方案尚未统一，需后续决策并补齐源码

---

## 8. 演进路线

| 版本 | 时间 | 变化 | 状态 |
|------|------|------|------|
| v1.0 | 2024 Q4 | 三模块独立（module_a/b/c） | ✅ 已保留为兼容层 |
| v1.5 | 2025 Q1 | 统一检测框架（core/） | ✅ 已实现 |
| v2.0 | 2025 Q2 | 规划 NL2SQL、RAG、Monthly、统一路由入口 | ⚠️ 源码补齐中 |
| v2.1 | 2025 Q3 | 向量检索升级、意图分类模型化 | 📋 规划中 |
| v3.0 | 2025 Q4 | 多租户、RBAC、审计日志、SSO | 📋 规划中 |

---

## 9. 参考文档

- [docs/PROJECT_STATUS.md](PROJECT_STATUS.md) — 项目真实代码状态
- [docs/RAG架构设计](../RAG架构设计) — RAG 设计方案
- [README.md](../README.md) — 项目入口说明

---

*本文档已按当前代码实际状态更新，区分了"已实现"与"设计目标"。*
