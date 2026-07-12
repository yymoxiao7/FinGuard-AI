# FinGuard-AI：智能财务风控系统

> 一个面向跨境支付与财务结算场景的 AI 辅助风控系统，覆盖汇率异常检测、数据质量校验、智能对账三大核心能力。

## 项目简介

FinGuard-AI 是我在准备架构师面试期间，基于 **10年财务系统 + 支付结算** 背景设计的个人项目。

项目核心解决跨境支付场景下的三个真实痛点：
1. **汇率波动不可控**：多币种结算时，汇率异常（漂移/尖峰/周期性波动）导致结算金额偏差
2. **数据质量不可信**：多渠道数据接入时，脏数据（缺失/异常/重复）导致对账基础不牢
3. **对账差异难归因**：内部系统、支付渠道、银行流水、财务账面四方数据口径不一致，差异根因排查耗时

## 核心能力

| 模块 | 名称 | 能力 | 技术亮点 |
|------|------|------|----------|
| Module A | 汇率哨兵 | 三源爬取 + 交叉验证 + 三层检测（ZScore/CUSUM/波动率自适应） | CUSUM基线重置、VR自适应阈值、LLM归因简报、**已迁移至统一检测框架** |
| Module B | 数据质量官 | 四步校验引擎（完整性/一致性/业务规则/AI诊断） | 脏数据分类归因、AI诊断摘要、SQLite持久化、**配置化 Strategy** |
| Module C | 智能对账官 | 四场景对账 + ML 增强 | 口径适配、相对差异率、Module A联动、汇兑损益、**CrossReconStrategy ML 增强** |

## 技术栈

- **Python 3.10+** | SQLite | YAML 配置驱动
- **统一异常检测框架**：Detector（算法）+ Strategy（业务场景）+ Orchestrator（调度），全部通过 `detection_config.yaml` 配置
- **统计检测**：CUSUM、滚动 Z-Score、变异系数自适应、PSI、Isolation Forest
- **ML 对账增强**：口径聚类、模糊匹配、动态 Severity、到账时间预测、根因聚类
- **LLM**：SiliconFlow DeepSeek-V3（Mock兜底双模）
- **架构模式**：规则引擎 + 场景路由 + 分层适配 + 配置化检测框架

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key（可选，默认 Mock 模式）
# 编辑 config.yaml，设置 ai.api_key

# 3. 运行三模块
python module_a/run_fetch.py          # 汇率爬取 + 检测
python module_b/run_stepwise.py       # 数据质量校验
python module_c/run_reconcile.py --scene ACCOUNTING --period 2026-07  # 账务对账

# 4. 运行测试
python -m pytest tests/ -v
```

## 项目亮点（面试核心）

1. **业务场景真实**：基于腾讯海外游戏支付结算经验，覆盖内部信息流、渠道回调、资金结算、财务账面四层级对账
2. **架构分层清晰**：数据接入 → 口径适配 → 场景路由 → 规则引擎 → AI归因，每层职责单一
3. **汇率联动设计**：Module A 的汇率异常信号直接注入 Module C 的对账上下文，降低误报率
4. **财务闭环完整**：从交易发生（INTERNAL）→ 渠道确认（EXTERNAL_TRADE）→ 资金到账（EXTERNAL_FUND）→ 财务确认（ACCOUNTING），覆盖全链路
5. **统一异常检测框架**：Module A/B/C 共享 `core/` 框架，业务场景通过 `detection_config.yaml` 配置，新增场景只需加 YAML
6. **ML 对账增强**：Module C 匹配后调用 `CrossReconStrategy`，自动发现口径模式、动态分级、预测到账、根因聚类

## 统一异常检测框架

```
输入数据
  ↓
Orchestrator (core/orchestrator.py)
  ↓ 读取 detection_config.yaml
Strategy（业务场景）
  ↓ 组合多个 Detector
Detector（纯算法）
  ↓ 返回 AnomalyResult
OrchestratorResult（汇总 + 告警规则）
```

- **Detector**：只实现算法，不关心业务。如 `ZScoreDetector`、`CaliberClusterDetector`。
- **Strategy**：定义场景用什么 Detector 组合。如 `ExchangeRateStrategy`、`CrossReconStrategy`。
- **Orchestrator**：读取配置，创建 Strategy，执行检测，评估告警规则。

配置示例见 `detection_config.yaml`。

## 目录结构

```
FinGuard-AI/
├── config.yaml              # 全局业务配置
├── detection_config.yaml    # 统一异常检测框架配置
├── requirements.txt         # 依赖
├── README.md                # 本文件
├── core/                    # 统一异常检测框架
│   ├── detectors/           # 通用检测器（ZScore/CUSUM/PSI/口径聚类等）
│   ├── strategies/          # 业务策略（汇率/报表完整性/交叉对账）
│   ├── llm/                 # LLM 集成层
│   ├── config_loader.py
│   ├── factories.py
│   ├── models.py
│   └── orchestrator.py
├── module_a/                # 汇率哨兵（已迁移至 core 框架）
├── module_b/                # 数据质量官（已迁移至 core 框架）
├── module_c/                # 智能对账官（已接入 CrossReconStrategy）
├── tests/                   # pytest 测试
├── docs/                    # 文档
│   ├── ARCHITECTURE.md
│   └── INTERVIEW.md
└── dashboard/               # Streamlit 看板
```

## 许可证

MIT
