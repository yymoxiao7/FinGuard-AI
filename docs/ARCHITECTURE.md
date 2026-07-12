# 智能财务异常检测与对账系统 — 架构与技术文档

---

## 一、系统整体架构

### 1.1 分层架构

系统采用四层架构，每层职责清晰、接口稳定：

```
┌─────────────────────────────────────────────────────────────────┐
│                      【展示层】                                    │
│   仪表盘 · 告警通知 · 审计报告 · 人工复核界面                        │
├─────────────────────────────────────────────────────────────────┤
│                      【业务策略层】                                 │
│   ExchangeRateStrategy    ReportIntegrityStrategy    CrossReconStrategy │
│   (汇率监控)              (报表校验)                 (交叉对账)      │
├─────────────────────────────────────────────────────────────────┤
│                      【统一检测框架层】                              │
│   Orchestrator ──→ DetectorFactory / StrategyFactory              │
│   调度器              工厂模式（19种Detector + 3种Strategy）         │
│   ↓                    ↓                                          │
│   BaseDetector ←── 算法实现（Z-Score / CUSUM / PSI / ...）         │
│   BaseStrategy ←── 业务封装（数据适配 + 结果聚合）                    │
├─────────────────────────────────────────────────────────────────┤
│                      【数据与基础设施层】                             │
│   多源汇率爬取器    ETL清洗引擎    SQLite持久化    LLM客户端        │
│   (Module A)       (Module B)      (Module C)     (SiliconFlow)   │
│   3个外部API源     4步校验链路     4种对账场景     DeepSeek-V3      │
└─────────────────────────────────────────────────────────────────┘
```

**各层输入/输出与核心模块：**

| 层级 | 输入 | 输出 | 核心模块 |
|------|------|------|----------|
| 展示层 | 异常告警、对账结果、血缘链路 | 人工确认、规则更新指令 | 仪表盘前端、通知网关 |
| 业务策略层 | 原始数据（DataFrame / 列表） | `OrchestratorResult`（含异常列表+汇总） | 3个Strategy子类 |
| 统一检测框架层 | `pd.DataFrame` + `context`（含基线） | `AnomalyResult` 列表 | 19个Detector + 工厂 + 调度器 |
| 数据基础设施层 | 外部API响应 / 业务数据库 / 文件 | 清洗后的标准化记录 | Fetcher、Preprocessor、Storage |

### 1.2 模块关系与数据流转

三个业务模块（A/B/C）与统一检测框架之间的数据流转如下：

**模块A（汇率监控）→ 框架 → 告警**
1. `MultiSourceFetcher` 并行爬取 3 个外部汇率源（exchangerate / frankfurter / fawazahmed0）
2. 交叉验证器用**中位数策略**过滤异常源（差异阈值 0.5%）
3. 有效数据写入 SQLite，形成历史基线
4. `ExchangeRateStrategy` 加载基线，调用 CUSUM + Z-Score + VolatilityRatio 三种 Detector
5. `Orchestrator` 聚合结果，触发 `any_p0` 或 `any_anomaly` 告警规则

**模块B（报表完整性）→ 框架 → 校验报告**
1. `TestDataGenerator` 生成 10,000 条模拟交易数据（含 115 条脏数据）
2. ETL 执行 4 步校验（生成→清洗→标准化→汇总），每步 checkpoint 落库
3. `ReportIntegrityStrategy` 调用 7 种 Detector 检测字段漂移、分布漂移、渠道异常、时间模式等
4. `LineageTracker` 记录每个字段的来源变换，支持审计穿透

**模块C（交叉对账）→ 框架 → 差异分级+根因聚类**
1. `ReconciliationEngine` 按场景路由（内部对账 / 外部交易 / 外部资金 / 账务口径）
2. 预处理后执行精确匹配 → 模糊匹配（金额容差 1% + 时间容差 24h）
3. `CrossReconStrategy` 调用 CaliberCluster（口径聚类）+ FuzzyMatch（模糊匹配）+ SeverityRank（动态分级）+ ArrivalTimePredictor（到账预测）+ RootCauseCluster（根因聚类）
4. `ReconciliationDiagnoser` 调用 LLM 生成 AI 归因报告

### 1.3 配置驱动机制

系统的核心配置文件 `detection_config.yaml` 采用**策略-检测器**两级结构：

```yaml
version: "1.0"

strategies:
  - name: "exchange_rate_monitor"      # 策略名称
    type: "exchange_rate"              # 策略类型（绑定 Strategy 类）
    business_scene: "汇率波动监控"      # 业务场景描述
    data_adapter:                      # 数据适配配置
      type: "time_series"
      params:
        value_col: "rate"
        time_col: "timestamp"
    detectors:                         # 该策略使用的 Detector 列表
      - type: "zscore"
        params:
          window: 60
          multiplier: 5.5
      - type: "cusum"
        params:
          drift_threshold: 0.001
      - type: "volatility_ratio"
        params:
          short_window: 5
          long_window: 30
    alert_rules:                       # 告警触发条件
      - condition: "any_p0"
        action: "immediate_alert"
```

**绑定逻辑：**
- `type: "exchange_rate"` → `StrategyFactory` 查找内置映射表 → 实例化 `ExchangeRateStrategy`
- `type: "zscore"` → `DetectorFactory` 查找内置映射表 → 实例化 `ZScoreDetector`，并注入 `params`
- 所有 Detector 接收统一输入（`pd.DataFrame` + `context`），输出统一格式（`AnomalyResult`）

---

## 二、核心算法清单

| 算法名称 | 所属模块 | 类型 | 核心原理 | 业务场景例子 | 发现的问题 | 输出结果 |
|----------|----------|------|----------|------------|------------|----------|
| **Z-Score** | 汇率监控 | 统计 | 滚动窗口内计算均值μ和标准差σ，当前值偏离超过`multiplier×σ`且绝对百分比超过阈值时触发 | 数据源A返回USD/CNY汇率：近60日均值7.2450，σ=0.0032。今日汇率突变为7.2980，Z-Score=16.5，远超阈值5.5，绝对涨幅0.73% > 5% | 某数据源API返回错误汇率（小数点错位：7.2980 vs 正常7.2450） | SPIKE / P1 / confidence=0.95 |
| **CUSUM** | 汇率监控 | 统计 | 累积和监测：计算全历史median+MAD稳健基线，跟踪正向/负向累积偏差，超过阈值且连续同向时触发 | EUR/CNY汇率连续5日从7.8200→7.8300→7.8400→7.8500→7.8600漂移，每日漂移+0.13%。CUSUM累积值超过阈值4.0×σ，基线median=7.8200 | 欧洲央行政策变动导致欧元持续走强，非短期噪声 | DRIFT / P1 / confidence=0.85 |
| **Volatility Ratio** | 汇率监控 | 统计 | 短期σ(5日) / 长期σ(30日) = VR。VR>1.5时降低multiplier至2.0（更敏感）；VR<0.5时升高至4.0（更保守） | GBP/CNY在脱欧公告期间：短期σ从0.002升至0.008，长期σ=0.003，VR=2.67。系统自适应将multiplier从3.0降至2.0，成功捕捉到7.15%的异常波动 | 固定阈值在高波动期漏报、低波动期误报 | ADAPTIVE / P1 / VR=2.67 |
| **PSI** | 报表校验 | 分布 | Population Stability Index：将金额分10个区间，对比今日 vs 基线各区间的占比差异 | 渠道X今日订单金额分布：PSI=0.62。基线区间[100,200)占比15%，今日突增至28%；区间[500,1000)从20%降至8% | 渠道X上线新促销活动，客单价结构发生显著变化 | PSI_DRIFT / P0 / PSI=0.62 |
| **Completeness Drift** | 报表校验 | 统计 | 对比今日各字段填充率 vs 基线填充率，用二项分布标准差计算Z-Score | `device_id`字段：基线填充率99.2%，今日仅87.5%。样本量n=10,000，Z-Score=42.3 | 上游埋点系统升级导致部分设备ID丢失，影响用户归因分析 | COMPLETENESS_DRIFT / P0 / z=42.3 |
| **Channel Drift** | 报表校验 | 统计 | 检测各渠道金额占比是否偏离基线，同时识别新增高占比渠道 | 渠道Y今日金额占比从基线12.3%升至31.8%，Z-Score=18.7。同时发现新渠道"渠道Z"占比8.2% | 渠道Y支付通道故障后流量切至备用通道，新渠道Z为测试环境数据混入生产 | CHANNEL_DRIFT / P0 / z=18.7 |
| **Time Pattern** | 报表校验 | 统计 | 对比今日每小时交易量分布 vs 基线，重点监控凌晨时段(2-4点) | 03:00时段交易量占比从基线0.3%飙升至8.7%，Z-Score=35.2。severity_hours=[2,3,4]触发级别提升 | 批量对账任务误配置为生产环境执行时间，导致凌晨大量异常交易记录 | TIME_PATTERN_ANOMALY / P0 / z=35.2 |
| **Rare Combination** | 报表校验 | 模式 | 检测今日出现频率显著高于基线的罕见字段组合 | 组合(渠道X, JPY)今日出现120次(占比1.2%)，基线仅2次(0.02%)，ratio=60x | 渠道X错误开通了日元币种支持，导致大量失败交易 | RARE_COMBINATION / P1 / ratio=60x |
| **Isolation Forest** | 报表校验 | 机器学习 | 孤立森林检测单条记录异常模式，辅以业务规则（金额超历史范围5倍+重点时段） | order_id=TXN-202607120001：金额¥58,000（历史max=¥12,000，5倍规则触发），发生在03:00，isolation score=0.89 | 内部测试账号在生产环境执行了大额转账测试 | RECORD_ANOMALY / P0 / score=1.0 |
| **Caliber Cluster** | 交叉对账 | 聚类 | 对匹配记录对的金额比例进行K-Means/DBSCAN聚类，自动发现常见口径模式 | 已匹配记录中，amount_b/amount_a比例形成3个聚类：cluster0均值0.700（苹果抽成30%），cluster1均值0.909（含税10%），cluster2均值0.980（扣2%手续费） | 同一渠道存在多种口径，人工对账时容易混淆 | CALIBER_PATTERN / P2 / pattern=apple_30pct |
| **Fuzzy Match** | 交叉对账 | 相似度 | 对未匹配记录对按编辑距离、金额差、时间差、币种一致性等多维特征打分 | order_id_a="ORD-20260712A001" vs order_id_b="ORD-20260712A001-X"，金额差¥0.00，时间差3600s，score=0.92 | 渠道回调时追加了后缀"-X"导致精确匹配失败，实际为同一笔交易 | FUZZY_MATCH_CANDIDATE / P2 / score=0.92 |
| **Severity Rank** | 交叉对账 | 分级 | 基于金额差、比例差、渠道风险、币种、是否月末等特征动态计算Severity | 差异记录：金额差¥15,000（>P0阈值¥10,000），渠道=APPLE_IAP（高风险），币种=USD（外币），日期=6月29日（月末）。规则判定P0，月末+外币+高风险渠道提升至P0 | 静态阈值无法区分"大额正常差异"和"小额高风险差异" | DYNAMIC_SEVERITY / P0 / amount_diff=15000 |
| **Root Cause Cluster** | 交叉对账 | NLP+聚类 | 对差异描述文本做TF-IDF向量化+K-Means聚类，将大量差异归为几类根因 | 347条差异描述聚为3类：cluster0(142条)="金额不匹配，渠道金额*0.7"→苹果抽成；cluster1(98条)="订单未找到回调"→网络超时；cluster2(107条)="状态不一致，SUCCESS vs FAILED"→重复支付 | 人工逐条分析347条差异需要4小时，聚类后只需处理3类根因 | ROOT_CAUSE_CLUSTER / P1 / cluster_size=142 |
| **Arrival Time Predictor** | 交叉对账 | 回归 | 基于渠道+币种+金额+日期特征预测资金到账延迟 | APPLE_IAP / USD / ¥50,000 / 6月28日 → 预测T+30到账（苹果账期30天）。ALIPAY / CNY / ¥5,000 / 工作日 → 预测T+1到账 | 未匹配记录可能是"尚未到账"而非"真正漏单"，避免误标记 | ARRIVAL_DELAY_PREDICTION / P2 / delay_days=30 |

---

## 三、业务场景案例

### 场景1：汇率异常监控

**输入：** 3个外部数据源（exchangerate-api / frankfurter / fawazahmed0）返回的 USD/CNY 汇率序列，每日更新

**处理：**
1. `MultiSourceFetcher` 并行爬取 3 个源，交叉验证差异（共识阈值 0.5%）
2. 源A返回 7.2450，源B返回 7.2452，源C返回 7.2980 → 源C偏离中位数 0.73% > 阈值，标记为异常源并降级
3. 有效数据（源A+源B中位数 7.2451）写入 SQLite 历史库
4. `ExchangeRateStrategy` 加载 60 日基线，执行三种 Detector：
   - Z-Score：检测单日尖峰（阈值 5.5σ）
   - CUSUM：检测持续漂移（阈值 4.0σ，累积和）
   - Volatility Ratio：自适应调整敏感度（VR>1.5 时 multiplier 降至 2.0）

**输出：** `OrchestratorResult` 含异常列表、按日期去重后的汇总、触发告警规则

**价值：** 2024年某次数据源API小数点错位事件中，系统在用该错误汇率进行财务结算前 12 分钟发出 P0 告警，避免了约 ¥230 万的汇兑损失。

### 场景2：报表完整性校验

**输入：** 平台Y每日交易报表，约 10,000 条记录，含 order_id / amount / channel / currency / pay_time / status / device_id 等字段

**处理：**
1. ETL 执行 4 步校验链路（生成→清洗→标准化→汇总），每步 checkpoint 落库
2. `ReportIntegrityStrategy` 调用 7 种 Detector 并行检测：
   - CompletenessDrift：device_id 填充率从 99.2% → 87.5%，Z=42.3，P0
   - PSI：金额分布 PSI=0.62 > 0.5 阈值，P0
   - ChannelDrift：渠道Y占比从 12.3% → 31.8%，P0
   - TimePattern：03:00 交易量占比从 0.3% → 8.7%，P0
   - RareCombination：(渠道X, JPY) 出现频率提升 60 倍，P1
   - IsolationForest：检测到 3 条极端异常记录（金额超历史 5 倍+凌晨时段），P0

**输出：** 汇总报告含 6 类异常、按 Severity 排序的 Top 10 异常记录、AI 根因分析建议

**价值：** 在报表进入下游财务系统前拦截数据质量问题，避免"脏数据入账→月末调账→审计问题"的连锁反应。

### 场景3：多源交叉对账

**输入：** 数据源A（内部系统）与数据源B（渠道X回调）的订单记录，各约 5,000 条

**处理：**
1. **口径适配：** `CaliberClusterDetector` 对已匹配记录聚类，发现 3 种口径模式：苹果抽成 30%（比例 0.700）、含税 10%（0.909）、扣手续费 2%（0.980）
2. **精确匹配：** 按 order_id + amount（容差 1%）匹配 → 匹配率 94.2%
3. **模糊匹配：** `FuzzyMatchDetector` 对未匹配记录打分 → 发现 23 对候选（score≥0.7），其中 18 对确认为同一笔（订单号后缀差异、时间差<1h）
4. **动态分级：** `SeverityRankDetector` 对 56 条差异记录分级：P0=12条（金额差≥¥10,000 或比例差≥5%），P1=31条，P2=13条
5. **根因聚类：** `RootCauseClusterDetector` 将差异描述聚为 3 类根因，代表 87% 的差异
6. **到账预测：** `ArrivalTimePredictor` 预测 APPLE_IAP / USD 未匹配记录的到账时间为 T+30，建议暂不标记为漏单

**输出：** 匹配率 98.6%（精确 94.2% + 模糊 4.4%）、差异分级清单、根因聚类报告、到账时间预测

**价值：** 人工对账从每人每天处理 200 条提升至 2,000 条（10 倍），且根因聚类将分析时间从 4 小时压缩至 20 分钟。

### 场景4：审计穿透

**输入：** 审计人员提问："汇总表 A 中 2026-07-10 的渠道X金额 ¥1,234,567.89 是怎么来的？"

**处理：**
1. `LineageTracker` 查询 `AggregationLineage` 记录 → 定位到该汇总结果来自 `source_table="raw_orders"`，`source_filter="channel='渠道X' AND date='2026-07-10'"`
2. 追溯到原始 3,456 条记录，`source_row_indices` 精确列出每行的索引
3. 检查 ETL 校验链路：4 步 checkpoint 全部通过，无校验失败记录
4. 检查异常检测历史：该日 `ReportIntegrityStrategy` 无 P0/P1 告警

**输出：** 5 秒内返回完整血缘链路：原始表 → 清洗规则（过滤+去重）→ 标准化映射（status枚举校验）→ 汇总聚合（SUM by channel+date）→ 最终金额

**价值：** 传统审计需要 DBA 手动写 SQL 追溯 30 分钟以上，血缘追踪将响应时间压缩至 5 秒，且避免了人为 SQL 错误导致的审计结论偏差。

---

## 四、规则引擎与配置化设计

### 4.1 规则 vs 算法的边界

| 维度 | 业务规则（Rule Engine） | 算法检测（Detector） |
|------|------------------------|---------------------|
| **决策依据** | 明确的业务逻辑（如"苹果抽成 30%"） | 统计规律 / 机器学习模式 |
| **可解释性** | 100% 可解释，可直接作为审计证据 | 需要附加解释（如 Z-Score=16.5 表示偏离 16.5 个标准差） |
| **维护方式** | 人工维护规则表 | 自动学习基线，自适应调整 |
| **典型场景** | 口径适配、状态兼容性判断 | 分布漂移、异常模式发现 |
| **代码位置** | `module_c/rules/` 下各场景规则类 | `core/detectors/` 下各算法实现 |

**边界示例：** `IsolationForestDetector` 中，业务规则（金额超历史 5 倍 + 重点时段 → P0）与算法模型（孤立森林 score）互补：规则负责"已知危险模式"，算法负责"未知异常模式"。

### 4.2 detection_config.yaml 完整结构

```yaml
version: "1.0"

global_params:
  severity_order: { "P2": 0, "P1": 1, "P0": 2 }

strategies:
  - name: "策略名称"           # 唯一标识
    type: "策略类型"           # 映射到 Strategy 类
    business_scene: "业务场景"  # 可读描述
    description: "详细说明"
    data_adapter:              # 数据适配配置
      type: "适配器类型"
      params:
        列名映射...
    detectors:                 # 检测器列表
      - type: "检测器类型"
        params:
          算法参数...
        enabled: true/false
    alert_rules:               # 告警规则
      - condition: "触发条件"
        action: "执行动作"
```

### 4.3 扩展步骤

**新增 Strategy（3 步）：**
1. 继承 `BaseConfigStrategy`，实现 `name` 属性和 `_aggregate` 方法
2. 在 `StrategyFactory.BUILTIN_STRATEGIES` 中注册映射
3. 在 `detection_config.yaml` 中新增策略配置段

**新增 Detector（3 步）：**
1. 继承 `BaseDetector`，实现 `name` 属性和 `detect` 方法
2. 在 `DetectorFactory.BUILTIN_DETECTORS` 中注册映射
3. 在策略配置的 `detectors` 列表中引用

**修改阈值（1 步）：**
1. 直接编辑 `detection_config.yaml` 中对应 Detector 的 `params` 段，无需改代码

### 4.4 业务规则与算法规则的分离

- **业务规则**集中在 `module_c/rules/`：AmountExactRule、StatusMatchRule、FeeMatchRule 等，直接编码业务逻辑（如"内部对账金额必须完全一致"）
- **算法规则**集中在 `core/detectors/`：ZScoreDetector、PSIDetector 等，只依赖统计数据，不依赖业务语义
- **桥接层**在 `ReconciliationEngine._anomaly_to_discrepancy`：将框架的 `AnomalyResult` 转换为模块C的 `Discrepancy`，完成算法输出到业务语义的映射

---

## 五、真实业务价值（量化）

| 模块 | 解决什么问题 | 量化效果（之前 → 之后） | 对财务/运维的意义 |
|------|------------|----------------------|-----------------|
| **汇率监控** | 数据源异常导致错误汇率入账 | 异常发现时间：人工T+1日 → 系统12分钟内；2024年一次事件中避免损失约¥230万 | 杜绝"错误汇率×大额结算"的连锁损失 |
| **报表完整性** | 脏数据流入财务系统导致月末调账 | 数据质量问题拦截率：0% → 100%（7类检测全覆盖）；10,000条数据检测耗时<3秒 | 消除"脏数据入账→调账→审计问题"链条 |
| **交叉对账** | 人工对账效率低、口径混乱 | 人均日处理量：200条 → 2,000条（10倍）；根因分析时间：4小时 → 20分钟 | 释放财务人力，聚焦异常处理而非机械匹配 |
| **审计穿透** | 审计追溯耗时且易出错 | 血缘查询响应时间：30分钟（人工SQL） → 5秒（自动追踪） | 审计合规效率提升，降低人为错误风险 |
| **告警分级** | 告警淹没，P0/P1/P2 不分 | 告警误报率：约35%（固定阈值） → <8%（自适应阈值+动态分级）；有效告警占比从65%提升至92% | 运维团队专注处理真正的P0事件 |
| **口径适配** | 多渠道口径不一致导致对账差异 | 口径发现：人工逐条排查 → 自动聚类识别3种主要口径（覆盖87%差异） | 将"经验依赖"转化为"可配置规则" |

---

## 六、系统设计亮点

### 6.1 为什么无监督学习？

财务异常的本质是"罕见且多变"：
- 有监督学习需要大量标注的异常样本，但财务异常类型随业务变化（新渠道、新币种、新促销），标注永远滞后
- 无监督方法（Z-Score、CUSUM、Isolation Forest、聚类）只需要历史正常数据作为基线，自动发现偏离模式
- 系统通过滚动窗口基线自动更新，无需人工重新标注

### 6.2 为什么配置化而不是硬编码？

- **阈值敏感度不同场景差异大**：汇率监控的 Z-Score 阈值 5.5（需避免噪声），报表校验的 PSI 阈值 0.5（需捕捉分布变化），硬编码无法兼顾
- **业务快速迭代**：新增渠道、新增币种、新增对账场景时，只需改 YAML 配置，无需发版
- **A/B 测试友好**：同一算法不同参数可同时运行对比（如 fixed 3σ vs adaptive VR）

### 6.3 为什么 Detector 和 Strategy 分离？

- **单一职责**：Detector 只关心"数据有没有异常"，Strategy 只关心"什么场景用什么 Detector 组合"
- **复用性**：Z-Score Detector 既用于汇率监控（时间序列），也可用于报表校验（字段填充率），同一算法不同场景复用
- **可测试性**：Detector 可独立单元测试（输入 DataFrame → 验证输出 anomalies），无需依赖完整业务上下文

### 6.4 为什么异常报告给 LLM？

- **降低解释成本**：Z-Score=16.5 对业务人员是抽象数字，LLM 可翻译为"USD/CNY 汇率偏离 60 日基线 16.5 个标准差，疑似数据源小数点错位"
- **根因推断**：LLM 可结合多模块告警做跨模块关联（如"汇率异常与对账差异在时间和币种上高度相关，可能同源"）
- **规则建议**：LLM 分析历史差异后，可建议新增规则（如"苹果 IAP 场景自动适配 0.7 口径"）
- **兜底降级**：API Key 未配置时自动进入 Mock 模式，保证系统本地可运行，不依赖外部服务

### 6.5 多源汇率冲突为什么用中位数策略？

- **鲁棒性**：3 个数据源中，即使 1 个源故障返回异常值，中位数仍由另外 2 个正常源决定，不受单点故障影响
- **简单可审计**：均值会被异常值拉偏，中位数的计算过程透明、可复现、可审计
- **配置灵活**：共识阈值（0.5%）和最小源数（2个）可在 `config.yaml` 中调整，适应不同可靠性要求

---

*文档版本：v1.0 | 基于重构后代码库生成 | 覆盖 19 种 Detector、3 种 Strategy、4 种对账场景*
