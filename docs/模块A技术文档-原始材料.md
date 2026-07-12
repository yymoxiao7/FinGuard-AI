# 模块A技术文档 —— 汇率抓取与校验系统

## 1. 业务流程

### 1.1 核心职责

模块A负责从多个公开汇率数据源抓取目标币种对的即期汇率，通过多源交叉验证识别数据源故障与真实市场波动，最终输出经过标准化的汇率时序数据和异常告警。系统维护一个本地SQLite时序数据库，存储原始汇率、多源验证结果和异常记录，并为上层模块提供历史汇率查询接口。

### 1.2 端到端流程

整个链路从命令触发到最终输出，经历以下步骤：

1. **配置加载与初始化**
   - 读取配置文件，获取数据源列表、币种对、爬取超时、重试次数、校验阈值等参数。
   - 初始化存储层，确保数据库表（`exchange_rates`、`cross_validation_results`、`rate_anomalies`）已创建。

2. **汇率抓取**
   - 根据运行模式选择抓取策略：
     - **主备回退模式**：按数据源优先级依次请求，第一个成功即返回。
     - **多源并行模式**：同时请求所有启用数据源，用于交叉验证。
   - 对每个数据源进行重试（默认3次），解析JSON响应，统一为标准化记录格式。

3. **多源交叉验证**
   - 将多源结果按币种对聚合，计算各源汇率的最大差异百分比（`max_diff_pct`）。
   - 根据阈值判定：
     - 差异小于共识阈值 → `CONSENSUS`
     - 差异较大且可定位单个异常源 → `SOURCE_DISCREPANCY`
     - 差异较大但无法定位单源 → `REAL_VOLATILITY`
     - 数据源不足 → `INSUFFICIENT_DATA`

4. **共识汇率写入**
   - 多源模式下，无论是否发生分歧，均计算多源均值作为共识汇率写入主表。
   - 若发生`SOURCE_DISCREPANCY`，共识汇率的来源字段标记为`CONSENSUS`。

5. **异常检测**
   - 读取每个币种对最近N天历史汇率。
   - 运行一组统计检测器：
     - **CUSUM**：检测持续同向漂移。
     - **自适应Sigma**：根据波动率动态调整阈值。
     - **标准Sigma**：检测小时级尖峰。
   - 结合多源验证结果对异常分级（P0/P1/P2）。

6. **异常报告生成**
   - 查询未报告的异常记录，构造LLM输入上下文。
   - 调用大模型生成面向财务决策者的自然语言简报（200字以内）。
   - 无API Key时自动降级为基于规则的Mock简报。
   - 将报告回填到异常记录。

### 1.3 每个步骤的输入输出

| 步骤 | 输入 | 输出 |
|------|------|------|
| 配置加载 | `config.yaml` | 配置字典、数据库路径 |
| 汇率抓取 | 币种对列表、数据源URL | 标准化汇率记录（currency_pair, base, target, rate, timestamp, source_api） |
| 交叉验证 | 多源汇率记录 | `cross_validation_results`表记录，含每对币种的多源差异和分类 |
| 共识写入 | 交叉验证结果 | `exchange_rates`表记录，source_api=CONSENSUS |
| 异常检测 | 历史汇率 + 最新交叉验证结果 | `rate_anomalies`表记录，含异常级别、类型、根因、建议动作 |
| 报告生成 | 未报告的异常记录 + 历史统计上下文 | `report_summary`字段更新 + `reported_at`时间戳 |

---

## 2. 代码架构

### 2.1 核心类/模块依赖关系

```
run_fetch.py（统一入口）
    ├── MultiSourceFetcher（汇率抓取）
    │       ├── exchangerate 源
    │       ├── frankfurter 源
    │       └── fawazahmed0 源（支持USD反转兜底）
    ├── CrossValidator（交叉验证）
    ├── MultiSourceAnomalyDetector（异常检测）
    │       ├── CUSUMDetector
    │       ├── AdaptiveSigmaDetector
    │       └── SigmaDetector
    ├── RateStorage（SQLite存储）
    └── Reporter（LLM简报生成）

辅助脚本：
    ├── generate_history.py（模拟历史数据生成）
    └── evaluate_detector.py（检测器效果评估）
```

### 2.2 核心类/函数职责

| 类/模块 | 职责 |
|---------|------|
| `run_fetch.py` | 命令行入口，根据参数调度抓取、验证、检测、报告、评估等模式。 |
| `MultiSourceFetcher` | 多源汇率抓取，支持主备回退与全源并行两种模式，统一输出格式。 |
| `CrossValidator` | 对多源汇率进行差异计算和异常分类（CONSENSUS/SOURCE_DISCREPANCY/REAL_VOLATILITY/INSUFFICIENT_DATA）。 |
| `MultiSourceAnomalyDetector` | 组合多种统计检测器，结合交叉验证结果输出分级异常。 |
| `CUSUMDetector` | 使用累积和控制图检测汇率持续漂移。 |
| `AdaptiveSigmaDetector` | 基于短期/长期波动率比（VR）动态调整Sigma乘数，在日级聚合数据上检测异常。 |
| `SigmaDetector` | 在滚动窗口上计算Z-Score，检测小时级尖峰。 |
| `RateStorage` | SQLite存储层，负责建表、写入、查询汇率/验证结果/异常记录。 |
| `Reporter` | 为异常生成LLM简报，支持Mock兜底。 |
| `HistoryGenerator` | 基于几何布朗运动生成模拟历史数据，可注入SPIKE/DRIFT/PERIODIC异常。 |
| `DetectorEvaluator` | 对比注入异常真值与检测结果，输出召回率、精确率、F1等指标。 |

### 2.3 关键配置项

配置文件示例（已脱敏）：

```yaml
module_a:
  data_dir: "data/module_a"
  sqlite_db: "data/module_a/exchange_rates.db"

  fetch:
    base_currency: "CNY"
    target_currencies: ["USD", "EUR", "JPY", "HKD", "GBP"]
    timeout: 10
    retry_times: 3

  sources:
    exchangerate:
      enabled: true
      priority: 1
      url_template: "https://api.xxx.com/v4/latest/{base}"
      timeout: 10
    frankfurter:
      enabled: true
      priority: 2
      url_template: "https://api.yyy.app/latest?from={base}&to={targets}"
      timeout: 10
    fawazahmed0:
      enabled: true
      priority: 3
      url_template: "https://cdn.zzz.net/npm/.../{base}.json"
      timeout: 15

  cross_validation:
    consensus_threshold: 0.005      # 多源达成共识的最大差异
    discrepancy_threshold: 0.01     # 判定SOURCE_DISCREPANCY的阈值
    min_sources_required: 2         # 最少需要2个源

  anomaly_detection:
    enabled: true
    rolling_window_days: 60
    sigma_multiplier: 5.5
    sigma_min_abs_pct: 0.05
    min_neighbors_days: 2

  cusum:
    drift_threshold: 0.001
    threshold_multiplier: 4.0
    warmup_days: 5
    min_consecutive_days: 1
    isolation_window_days: 2

  adaptive_sigma:
    short_window: 5
    long_window: 30
    vr_high: 1.5
    vr_low: 0.5
    mult_high: 2.0
    mult_low: 4.0
    mult_normal: 3.0

  llm:
    provider: "siliconflow"
    model: "deepseek-ai/DeepSeek-V3"
    api_key: "YOUR_API_KEY_HERE"
    max_tokens: 500
    temperature: 0.3
    timeout: 30
```

---

## 3. 异常报告机制

### 3.1 异常筛选与排序

#### 异常如何筛选出来

1. **统计检测层**：三种检测器分别输出异常点，按币种对+日期去重，保留最严重的级别。
2. **孤立点过滤**：异常点前后N天内无相邻异常，则视为噪声并丢弃（P0和DRIFT类型保留）。
3. **多源验证层**：将统计异常与交叉验证结果匹配：
   - `SOURCE_DISCREPANCY` → P0
   - `INSUFFICIENT_DATA` → P2
   - `CONSENSUS` → P1（真实市场波动）
   - 其他 → P2

#### Top3异常排序逻辑

报告生成时按 `created_at DESC` 取最新未报告异常，`limit` 参数控制数量（默认10）。单条异常内部不单独排序，仅按时间倒序处理。

### 3.2 报告给大模型时的输入格式

上下文字段由 `Reporter._build_context()` 构造，控制在1200 Token以内：

```python
{
    "currency_pair": "CNY/USD",
    "timestamp": "2026-07-10T12:00:00+00:00",
    "rate": 0.1380,
    "expected_lower": 0.1350,
    "expected_upper": 0.1410,
    "deviation_sigma": 3.5,
    "anomaly_level": "P1",
    "anomaly_type": "STATISTICAL+SPIKE",
    "source_a": "exchangerate", "source_a_rate": 0.1380,
    "source_b": "frankfurter", "source_b_rate": 0.1381,
    "source_c": "fawazahmed0", "source_c_rate": 0.1379,
    "max_diff_pct": 0.0014,
    "consensus": True,
    "volatility_30d": 0.045,
    "today_volatility": 0.012,
    "max_daily_change_1y": 0.035,
    "percentile": 0.92,
    "impact_10m": 15000.0,
    "pending_payout": 10000000.0,
}
```

### 3.3 大模型提示词（完整提取）

```text
你是一位资深外汇风控分析师，拥有10年跨境支付和汇率风险管理经验。

【异常摘要】
- 币种对: {currency_pair}
- 异常时间: {timestamp}
- 当前汇率: {rate} (正常区间: {expected_lower} ~ {expected_upper})
- 偏离程度: {deviation_sigma:.1f}σ
- 异常分级: {anomaly_level} ({anomaly_type})

【多源验证】
- 主源报价: {source_a_rate} ({source_a})
- 备源报价: {source_b_rate} ({source_b})
- 验证源报价: {source_c_rate} ({source_c})
- 最大差异: {max_diff_pct:.2%}
- 多源共识: {consensus_text}

【历史对比】
- 近30日波动率: {volatility_30d:.2%}
- 今日波动率: {today_volatility:.2%}
- 近1年最大单日波动: {max_daily_change_1y:.2%}
- 当前波动历史百分位: {percentile_text}

【业务影响】
- 按1000万CNY兑换估算: 汇损/汇益约 {impact_10m:,.2f} 元
- 今日待付该币种金额: {pending_payout:,.2f} 元

请生成一段面向财务总监的简报（200字以内），严格包含：
1. 异常本质（一句话，技术+业务）
2. 数据源可信度（真实波动还是数据错误）
3. 业务影响（金额/风险等级）
4. 建议动作（立即对冲/观察/无需动作）
5. 置信度（高/中/低）

约束：
- 不要编造不存在的市场事件
- 如果信息不足，明确说"信息不足"
- 输出纯文本，不要 Markdown
- 如果多源未共识，优先判定为数据源故障而非市场波动
```

### 3.4 大模型输出格式

输出为纯文本自然语言简报，无固定JSON结构，要求包含5个要素：

1. 异常本质
2. 数据源可信度
3. 业务影响
4. 建议动作
5. 置信度

简报被保存到 `rate_anomalies.report_summary` 字段，同时记录 `reported_at` 和 `source`（LLM或MOCK）。

---

## 4. 关键设计决策

### 4.1 为什么选择多源？主从策略是什么？

**原因**：公开免费汇率源存在单点故障、数据延迟、格式变更等风险。多源设计可以在数据源异常时识别并降级，提高系统可用性和数据可信度。

**主从策略**：
- 默认主备回退模式：按 `priority` 字段从小到大依次尝试，第一个成功即使用。
- 定时任务推荐多源并行模式：同时抓取所有启用源，用于交叉验证和共识计算。
- 优先级可在配置中调整，`enabled` 字段可单独关闭某个源。

### 4.2 汇率冲突时怎么解决？

冲突判定逻辑：
- 若多源最大差异百分比 < `consensus_threshold`：直接取算术均值作为共识汇率。
- 若最大差异 >= `discrepancy_threshold` 且可定位单个异常源：判定为 `SOURCE_DISCREPANCY`，仍取其他源的均值作为共识汇率，并将异常源数据标记为脏数据。
- 若差异大但无法定位单源：判定为 `REAL_VOLATILITY`，取均值但降低置信度。
- 数据源不足：标记为 `INSUFFICIENT_DATA`，使用缓存数据并告警。

### 4.3 历史汇率怎么存储？怎么查询？

**存储**：使用单文件SQLite，核心表为：
- `exchange_rates`：原始/共识汇率记录
- `cross_validation_results`：多源验证结果
- `rate_anomalies`：异常检测与报告结果

每条汇率记录包含 `(currency_pair, timestamp)` 唯一索引，避免重复写入。

**查询接口**（RateStorage提供）：
- `get_latest(pair)`：获取最新汇率
- `get_history(pair, days=30)`：获取最近N天历史
- `get_latest_validation(pair)`：获取最新交叉验证结果
- `get_unreported_anomalies(limit, level)`：获取未报告异常
- `get_anomalies(pair, days)`：获取最近N天异常

### 4.4 兜底策略：某个源挂了怎么办？

1. **主备回退模式**：主源失败自动降级到备源，直到所有源都失败才抛出 `ALL_SOURCES_FAILED` 异常。
2. **多源模式**：单个源失败返回空列表，其他源继续参与验证和共识计算。
3. **重试机制**：每个源默认重试3次，错误类型包括超时、HTTP错误、连接错误、JSON解析错误。
4. **fawazahmed0特殊兜底**：若请求本币base失败，自动转请求USD base并将结果反转。
5. **历史数据兜底**： Reporter在汇率缺失时，会从 `exchange_rates` 表查找5分钟内的最近记录补全。
6. **LLM Mock兜底**：无有效API Key或LLM调用失败时，使用基于规则生成简报，确保本地可运行。
