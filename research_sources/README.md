# A股公开策略素材库

本目录用于沉淀公开策略思路和后续聚宽回测接入素材。当前阶段只整理研究线索、因子口径、过滤条件和可行性，不输出完整交易策略，也不承诺收益。

## 文件索引

| 策略类别 | Markdown说明 | CSV素材表 |
| --- | --- | --- |
| RPS强者恒强 | `rps_strong_get_stronger.md` | `rps_strong_get_stronger.csv` |
| ETF主线轮动 | `etf_theme_rotation.md` | `etf_theme_rotation.csv` |
| 小市值+动量 | `small_cap_momentum.md` | `small_cap_momentum.csv` |
| 新国九条小市值过滤 | `new_nine_rules_small_cap_filters.md` | `new_nine_rules_small_cap_filters.csv` |
| 质量成长 | `quality_growth.md` | `quality_growth.csv` |
| 基本面+事件驱动 | `fundamental_event_driven.md` | `fundamental_event_driven.csv` |

## CSV字段

`source_name, strategy_type, market_logic, core_factors, filters, rebalance_freq, holding_count, risk_control, data_needed, joinquant_feasibility, overfit_risk, priority, notes, source_url, source_type, source_reliability`

`source_url` records a public reference location, `source_type` describes the
reference category, and `source_reliability` is a conservative research-use
assessment rather than a return forecast.

## 后续接入建议

1. 先用 `joinquant_strategy_framework.py` 中的单因子模块做横截面统计，不急于组合多个信号。
2. 每接入一类素材，只新增对应打分函数和参数，不改动调仓执行层。
3. 对每个策略保留两个版本：原始公开口径、加入A股可交易约束后的保守口径。
4. 新国九条相关过滤应作为全局风险约束，而不是单独收益增强因子。
