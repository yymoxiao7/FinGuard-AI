# FinGuard-AI 项目文档

## 项目概述

FinGuard-AI 是一个面向金融风控场景的轻量级原型系统，采用纯本地 SQLite + CSV 的运行方式，便于快速验证与演示。

## 模块说明

### Module A：汇率采集与异常检测

负责从公开 API 获取美元汇率，存入 SQLite，并进行异常值检测与简单预测。

### Module B：订单数据 ETL 模拟器

生成 1 万条模拟订单，故意注入脏数据，执行清洗与聚合，输出三张 CSV：

- `raw_orders.csv`：原始订单数据
- `cleaned_orders.csv`：清洗后数据
- `daily_summary.csv`：按日期与状态汇总

### Module C：对账差异模拟与 AI 归因

模拟多渠道交易记录，生成对账差异，并通过 SiliconFlow API 进行自然语言归因解释。

### Dashboard

基于 Streamlit 的本地可视化看板，展示各模块结果。

## 后续计划

1. 完善 Module A 汇率历史补种逻辑。
2. 实现 Module C AI 归因与本地兜底策略。
3. 扩展 Dashboard 多页面交互。
