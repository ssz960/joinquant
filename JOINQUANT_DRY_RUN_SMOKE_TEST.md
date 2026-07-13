# JoinQuant Dry-Run Smoke Test

## Purpose

Validate that the framework can execute inside JoinQuant without placing any
orders. This is a runtime and data-shape test, not a performance backtest.

## Required Configuration

In `joinquant_strategy_framework.py`, keep the following settings before
starting a backtest:

```python
CONFIG["execution"]["enable_order"] = False
CONFIG["logging"]["dry_run_report"] = True
CONFIG["logging"]["show_top_n"] = 10
```

Run one mode at a time. The three available strategy modes are:

```python
CONFIG["strategy_mode"] = "etf_rps"
CONFIG["strategy_mode"] = "small_cap_rps"
CONFIG["strategy_mode"] = "quality_rps"
```

The default `manual_holding_limit` is 6. It is an operator advisory rather
than a hard cap. A later `target_count` of 10 remains valid, but the log will
recommend split rebalancing or reviewed automated execution.

Use a valid JoinQuant backtest date range with enough daily history for the
selected mode. For the default RPS settings, use at least 270 trading days.

## Scheduling Checks

Set exactly one supported schedule before running:

```python
CONFIG["rebalance"]["frequency"] = "daily"
CONFIG["rebalance"]["frequency"] = "weekly"
CONFIG["rebalance"]["frequency"] = "monthly"
```

For weekly mode, confirm `weekday` is an integer from 1 to 5. For monthly
mode, confirm `monthday` is a valid JoinQuant trading-day selector. The log
must include `Scheduled rebalance` with the selected frequency.

## Acceptance Output

The rebalance log must contain these dry-run outputs and must not contain any
order submission result:

1. `Candidate pool count`: initial and final candidate counts.
2. `Filter count`: the total removed count and stage counts.
3. `Top10 scores`: the top ten rows of the active mode's score table.
4. `Target holdings`: codes and target weights, or an empty mapping.
5. `Dry-run failure reasons`: `none` or explicit data/scheduling reasons.

For `etf_rps`, candidate counts refer to the ETF universe and valid ETF strength
rows. For stock modes, they refer to the stock universe after listing, trading,
liquidity, and New Nine Rules filters.

## Pass Criteria

The smoke test passes when the selected scheduled callback runs, produces all
five acceptance outputs, and no `order_target_percent` or `order_target_value`
call is made. An empty candidate or target set is acceptable only when the log
contains the associated failure reason.

## Common Failure Reasons

| Log reason | Interpretation | First check |
| --- | --- | --- |
| `no_stock_candidates` | Filters removed the whole stock universe. | Listing, liquidity, and New Nine Rules thresholds. |
| `missing_price_data` | `get_price` returned no usable close panel. | Backtest date range and security universe. |
| `missing_fundamental_data` | Fundamental snapshot is empty. | Query fields and date availability. |
| `no_valid_factor_scores` | The active factor has no usable ranks. | Required lookback history and factor columns. |
| `no_etf_target_after_strength_filter` | No ETF met the liquidity or strength checks. | ETF universe and amount threshold. |
| `missing_portfolio_total_value_for_order_target_value` | Live value-order fallback lacks total assets. | Keep dry-run enabled; inspect portfolio context before live use. |
