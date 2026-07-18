# FinGuard-AI 项目说明

> 一个面向跨境支付与财务结算的 AI 辅助智能对账系统。覆盖 **NL2SQL 智能查数、RAG 知识问答、Monthly Settlement 月结全链路** 三大核心能力。

---

## 功能模块

### 1. NL2SQL — 自然语言查数

让业务同事用自然语言查询财务数据，无需写 SQL。

**核心链路：**
```
用户Query → 意图识别 → Schema语义分析 → SQL生成 → 语法/安全校验 → 执行 → 结果解读
```

**三层防御（防幻觉）：**
- **Layer 1**（Pre-Query Analyzer）：查前语义分析，判断 Schema 是否支持
- **Layer 2**（NL2SQL Pipeline）：SQL 生成 + 执行
- **Layer 3**（Post-Query Verifier）：查后核验，确认结果合理性

**Schema 语义增强：** 从数据库动态读取 DDL，自动嵌入字段级中文注释（如 `channel TEXT /* 渠道（apple=苹果...） */`），LLM 直接理解业务术语与数据库字段的映射。

### 2. RAG — 知识库问答

基于财务对账知识库（检测策略、费率说明、异常报告等）的智能问答。

**核心能力：**
- 混合检索：TF-IDF + Jaccard + RRF 融合排序，无需向量库
- 多轮对话：保留最近 5 轮上下文
- 数字精度校验：抽取金额/百分比与原文比对，防 LLM 幻觉
- 降级策略：LLM API 异常时返回检索摘要，不让用户卡住

### 3. Monthly Settlement — 月结全链路

从数据生成 → 匹配 → 计算 → 检测 → 报告生成的全自动月结流程。

**L1-L4 四层防御：**
- **L1（预测）**：基线区间预测，超限即告警
- **L2（ML）**：孤立森林 + K-Means，覆盖未知异常
- **L3（规则）**：6 项规则校验，100% 精确
- **L4（模式）**：K-Means 聚类，发现系统性问题

### 4. Router — 统一入口

一个 `ask(query, session_id)` 函数处理所有请求，自动识别意图：

| 意图 | 触发词 | 处理方式 |
|------|--------|---------|
| `nl2sql` | 多少、收入、查询、统计 | 数据库查询 |
| `rag` | 问题、异常、为什么、分析 | 知识库检索 |
| `mixed` | 怎么样、有什么问题 | NL2SQL + RAG 并行合并 |
| `monthly` | 月结、月度报告、月报 | 月结全链路 |
| `general` | 你好、日期、帮助 | 直接回答（时间/问候/帮助） |

**交互入口：** `chat.py`（交互式 CLI）、`main.py`（命令行子命令）

---

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 交互式对话入口（推荐）
python chat.py

# 3. 命令行入口
python main.py nl2sql    # NL2SQL 演示
python main.py rag       # RAG 演示
python main.py recon     # 月结对账演示
python main.py all       # 全部运行

# 4. 独立模块演示
python -m finguard.monthly_settlement.demo   # 月结
python -m finguard.nl2sql.demo               # NL2SQL
python demo_rag.py                           # RAG

# 5. 测试
python -m pytest tests/ -v
```

---

## 目录结构

```
FinGuard-AI/
├── chat.py                      # 交互式对话入口
├── main.py                      # 命令行统一入口
├── config.yaml                  # 全局配置
├── requirements.txt
├── README.md
│
├── core/                        # 底层框架
│   ├── llm/                     # LLM 集成（SiliconFlow / Kimi / Mock）
│   ├── rag/                     # RAG 引擎（TF-IDF + Jaccard）
│   ├── detectors/               # 通用检测算法
│   ├── strategies/              # 业务策略
│   └── orchestrator.py          # 调度器
│
├── finguard/                    # 业务模块
│   ├── router/                  # 统一入口 + 意图路由
│   ├── nl2sql/                  # NL2SQL 自然语言查数
│   └── monthly_settlement/      # 月结全链路
│
├── module_a/                    # 汇率哨兵（已迁移至 core）
├── module_b/                    # 数据质量官（已迁移至 core）
├── module_c/                    # 智能对账官（已接入 core）
│
├── tests/                       # 测试用例
├── docs/                        # 文档
└── data/                        # 数据文件（SQLite + RAG 索引）
```

---

## 技术栈

- **Python 3.10+** | SQLite | YAML 配置驱动
- **NL2SQL**: Vanna + sqlparse + jieba（中文分词）
- **RAG**: TF-IDF + Jaccard + RRF（无需向量库）
- **ML**: sklearn (Isolation Forest, K-Means)
- **LLM**: Kimi moonshot-v1-8k / SiliconFlow DeepSeek-V3（Mock 兜底）

---

## 许可证

MIT
