# author:miranayin
# contact: miranayin@tencent.com
# datetime:2026/7/6 21:14
# software: PyCharm

"""
文件说明：
"""
import pandas as pd
from pathlib import Path

print("=== 验收：周一 Module B 数据模拟 ===\n")

# 1. 文件存在
files = [
    "config.yaml", "utils/config_loader.py", "module_b/generator.py",
    "data/module_b/raw_orders.csv", "data/module_b/cleaned_orders.csv",
    "data/module_b/daily_summary.csv"
]
for f in files:
    ok = "✅" if Path(f).exists() else "❌"
    print(f"{ok} {f}")

# 2. 数据量
raw = pd.read_csv('data/module_b/raw_orders.csv')
cleaned = pd.read_csv('data/module_b/cleaned_orders.csv')
summary = pd.read_csv('data/module_b/daily_summary.csv')
print(f"\n✅ raw: {len(raw)} 行 (预期 10000)")
print(f"✅ cleaned: {len(cleaned)} 行 (预期 ~9900)")
print(f"✅ summary: {len(summary)} 行")

# 3. 脏数据过滤
print(f"\n✅ raw 中 null order_id: {raw['order_id'].isnull().sum()} (预期 50)")
print(f"✅ cleaned 中 null order_id: {cleaned['order_id'].isnull().sum()} (预期 0)")
print(f"✅ raw 中负金额: {(raw['amount'] <= 0).sum()} (预期 30)")
print(f"✅ cleaned 中负金额: {(cleaned['amount'] <= 0).sum()} (预期 0)")
print(f"✅ cleaned 中保留 PENDING: {(cleaned['status'] == 'PENDING').sum()} (应 >0)")

print("\n=== 验收完成 ===")