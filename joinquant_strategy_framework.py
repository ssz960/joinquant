# -*- coding: utf-8 -*-
"""
JoinQuant A-share strategy research framework.

This is a research skeleton, not a production trading strategy.  It keeps the
data pipeline, factor scoring, portfolio construction, and rebalance execution
separate so individual strategy modules can be connected and tested one by one.

Default behavior is dry-run logging.  Set CONFIG["execution"]["enable_order"] to
True only after a specific strategy module has been reviewed and backtested.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


CONFIG = {
    "meta": {
        "name": "a_share_research_framework",
        "version": "0.4.0",
        "description": "Daily-line single-strategy backtest framework for ETF, quality, and small-cap RPS.",
    },
    "benchmark": "000300.XSHG",
    # Keep exactly one of the three AGENTS.md strategy modes active per run.
    "strategy_mode": "quality_rps",
    "stock_pool": {
        "index_code": "000985.XSHG",
        "min_listed_days": 180,
        "exclude_st": True,
        "exclude_paused": True,
        "exclude_limit_up_down": True,
        "min_price": 3.0,
        "min_avg_amount": 20_000_000,
        "avg_amount_window": 20,
    },
    "new_nine_rules_filter": {
        "enabled": True,
        "exclude_negative_equity": True,
        "exclude_recent_losses": True,
        "max_debt_to_asset": 0.85,
        "min_operating_cashflow_to_profit": -1.0,
        "min_market_cap": 2_000_000_000,
    },
    "rps": {
        "enabled": True,
        "lookbacks": [20, 60, 120, 250],
        "weights": {20: 0.15, 60: 0.25, 120: 0.35, 250: 0.25},
        "min_history": 260,
    },
    "etf_strength": {
        "enabled": True,
        "universe": [
            "510300.XSHG",  # CSI 300 ETF
            "510500.XSHG",  # CSI 500 ETF
            "512100.XSHG",  # CSI 1000 ETF
            "159915.XSHE",  # ChiNext ETF
            "512880.XSHG",  # Securities ETF
            "512760.XSHG",  # Semiconductor ETF
            "512690.XSHG",  # Liquor ETF
            "518880.XSHG",  # Gold ETF
            "511010.XSHG",  # Treasury bond ETF
        ],
        "lookbacks": [20, 60, 120],
        "weights": {20: 0.25, 60: 0.45, 120: 0.30},
        "min_avg_amount": 30_000_000,
        "trend_fast_ma": 20,
        "trend_slow_ma": 60,
        "min_rps": 55.0,
        "defensive_assets": ["518880.XSHG", "511010.XSHG"],
    },
    "etf_strategy": {
        "target_count": 2,
        "max_weight": 0.40,
        "cash_reserve": 0.10,
    },
    "small_cap": {
        "enabled": True,
        "market_cap_field": "circulating_market_cap",
        "size_weight": 0.35,
        "rps_weight": 0.45,
        "liquidity_weight": 0.20,
        "market_cap_percentile_min": 0.05,
        "market_cap_percentile_max": 0.35,
        "min_rps": 55.0,
        "target_count": 5,
    },
    "quality": {
        "enabled": True,
        "profitability_weight": 0.35,
        "growth_weight": 0.30,
        "cashflow_weight": 0.20,
        "leverage_weight": 0.15,
        "industry_neutral": False,
        "rps_weight": 0.35,
        "quality_weight": 0.45,
        "event_proxy_weight": 0.20,
        "min_roe": 0.0,
        "min_revenue_growth": 0.0,
        "min_operating_cashflow": 0.0,
        "max_debt_to_asset": 0.70,
        "target_count": 5,
    },
    "event_proxy": {
        "enabled": True,
        "price_volume_weight": 0.35,
        "fundamental_change_weight": 0.45,
        "theme_strength_weight": 0.20,
        "external_event_table": None,
    },
    "portfolio": {
        "target_count": 5,
        # Advisory only: 4-8 is preferred below CNY 100k; 10-12 is allowed
        # when the reason, concentration, weights, and risk warning are logged.
        "suggested_holding_min": 4,
        "suggested_holding_max": 8,
        "review_holding_max": 12,
        "max_weight": 0.20,
        "cash_reserve": 0.10,
        "score_floor": None,
        # Placeholder: maximum number of holdings in one industry.  None keeps
        # the constraint disabled until a stable industry mapping is selected.
        "industry_limit": None,
        "industry_classification": "sw_l1",
    },
    "rebalance": {
        "frequency": "weekly",
        "weekday": 1,
        "monthday": 1,
        "time": "09:45",
    },
    "execution": {
        "enable_order": False,
        "use_order_target_percent": True,
        "sell_first": True,
    },
    "logging": {
        "show_top_n": 10,
        "verbose": True,
        "dry_run_report": True,
    },
}


def initialize(context):
    """JoinQuant entry point."""
    context.strategy_config = copy.deepcopy(CONFIG)
    context.factor_cache = {}
    context.target_weights = {}

    _jq_call("set_benchmark", context.strategy_config["benchmark"])
    _jq_call("set_option", "use_real_price", True)

    schedule_rebalance(context)

    log_output(
        "Framework initialized: mode=%s dry_run=%s"
        % (
            context.strategy_config["strategy_mode"],
            not context.strategy_config["execution"]["enable_order"],
        )
    )


def after_code_changed(context):
    """Keep state shape stable when code is reloaded in JoinQuant."""
    context.strategy_config = merge_config_defaults(
        CONFIG,
        getattr(context, "strategy_config", {}),
    )
    if not hasattr(context, "factor_cache"):
        context.factor_cache = {}
    if not hasattr(context, "target_weights"):
        context.target_weights = {}
    if not hasattr(context, "rebalance_report"):
        context.rebalance_report = {}


def before_trading_start(context):
    """Prepare a light pre-market snapshot."""
    config = get_config(context)
    if config["logging"]["verbose"]:
        log_output("Pre-market check for %s" % get_context_date(context))


def handle_data(context, data):
    """Minute hook intentionally unused: every signal is daily-line based."""
    return None


def schedule_rebalance(context):
    """Schedule with the configured JoinQuant frequency instead of always daily."""
    config = get_config(context)
    schedule_config = config["rebalance"]
    frequency = str(schedule_config.get("frequency", "weekly")).lower()
    time = schedule_config.get("time", "09:45")

    try:
        if frequency == "daily":
            if "run_daily" not in globals():
                raise RuntimeError("run_daily is unavailable")
            run_daily(rebalance, time=time)
        elif frequency == "weekly":
            if "run_weekly" not in globals():
                raise RuntimeError("run_weekly is unavailable")
            run_weekly(rebalance, weekday=int(schedule_config.get("weekday", 1)), time=time)
        elif frequency == "monthly":
            if "run_monthly" not in globals():
                raise RuntimeError("run_monthly is unavailable")
            run_monthly(rebalance, monthday=int(schedule_config.get("monthday", 1)), time=time)
        else:
            raise ValueError("Unsupported rebalance frequency: %s" % frequency)
        log_output("Scheduled rebalance: frequency=%s time=%s" % (frequency, time))
    except Exception as exc:
        log_output("Rebalance scheduling failed: %s" % exc, level="warn")


def rebalance(context):
    """JoinQuant scheduled entry point; dispatch using CONFIG['strategy_mode']."""
    return rebalance_by_mode(context)


def rebalance_etf_rps(context):
    """Independent entry point for ETF RPS main-line research."""
    return rebalance_by_mode(context, strategy_mode="etf_rps")


def rebalance_small_cap_rps(context):
    """Independent entry point for small-cap RPS research."""
    return rebalance_by_mode(context, strategy_mode="small_cap_rps")


def rebalance_quality_rps(context):
    """Independent entry point for quality, event-proxy, and RPS research."""
    return rebalance_by_mode(context, strategy_mode="quality_rps")


def rebalance_by_mode(context, strategy_mode: Optional[str] = None):
    """Run one deliberately simple strategy mode and optionally send orders."""
    config = get_config(context)
    mode = strategy_mode or config.get("strategy_mode", "quality_rps")
    target_weights = {}
    start_rebalance_report(context, mode)
    log_output("Start rebalance: mode=%s date=%s" % (mode, get_context_date(context)))

    try:
        if mode == "etf_rps":
            target_weights = run_etf_rps_mode(context, config)
        elif mode == "small_cap_rps":
            target_weights = run_small_cap_rps_mode(context, config)
        elif mode == "quality_rps":
            target_weights = run_quality_rps_mode(context, config)
        else:
            record_rebalance_failure(context, "unsupported_strategy_mode:%s" % mode)

        context.target_weights = target_weights
        if target_weights:
            execute_rebalance(context, target_weights, config)
        else:
            record_rebalance_failure(context, "empty_target_portfolio")
    except Exception as exc:
        record_rebalance_failure(context, "rebalance_exception:%s" % exc)
        log_output("Rebalance failed: %s" % exc, level="warn")
    finally:
        log_dry_run_summary(context, target_weights, config)

    return target_weights


def run_small_cap_rps_mode(context, config: Mapping) -> Dict[str, float]:
    """Small-cap plus RPS strategy with conservative financial filters."""
    candidates, diagnostics = get_stock_pool(context, config, return_diagnostics=True)
    log_pool_diagnostics(context, diagnostics)
    if not candidates:
        record_rebalance_failure(context, "no_small_cap_rps_candidates")
        return {}

    price_panel, fundamentals = fetch_stock_inputs(candidates, context, config)
    candidates = filter_small_cap_mode_candidates(candidates, fundamentals, price_panel, context, config)
    if not candidates:
        record_rebalance_failure(context, "no_small_cap_candidates_after_mode_filters")
        return {}
    scores = combine_factor_scores(
        candidates,
        price_panel,
        fundamentals,
        context,
        config,
        components=("rps", "small_cap"),
    )
    mode_portfolio = copy.deepcopy(config["portfolio"])
    mode_portfolio["target_count"] = config["small_cap"].get("target_count", 5)
    return finalize_stock_selection(context, scores, fundamentals, config, mode_portfolio)


def run_quality_rps_mode(context, config: Mapping) -> Dict[str, float]:
    """Quality growth, event proxy, and RPS strategy."""
    candidates, diagnostics = get_stock_pool(context, config, return_diagnostics=True)
    log_pool_diagnostics(context, diagnostics)
    if not candidates:
        record_rebalance_failure(context, "no_quality_rps_candidates")
        return {}

    price_panel, fundamentals = fetch_stock_inputs(candidates, context, config)
    candidates = filter_quality_mode_candidates(candidates, fundamentals, context, config)
    if not candidates:
        record_rebalance_failure(context, "no_quality_candidates_after_mode_filters")
        return {}
    scores = combine_factor_scores(
        candidates,
        price_panel,
        fundamentals,
        context,
        config,
        components=("rps", "quality", "event_proxy"),
    )
    mode_portfolio = copy.deepcopy(config["portfolio"])
    mode_portfolio["target_count"] = config["quality"].get("target_count", 5)
    return finalize_stock_selection(context, scores, fundamentals, config, mode_portfolio)


def run_etf_rps_mode(context, config: Mapping) -> Dict[str, float]:
    """ETF-only entry point; avoids stock filters and stock fundamentals."""
    etf_codes = list(config["etf_strength"].get("universe", []))
    record_candidate_stage(context, "etf_universe", len(etf_codes))
    if not etf_codes:
        record_rebalance_failure(context, "empty_etf_universe")
        return {}

    etf_table = calculate_etf_strength(etf_codes, context, config["etf_strength"])
    scores = etf_table.copy()
    defensive = set(config["etf_strength"].get("defensive_assets", []))
    risk_scores = scores.loc[[code for code in scores.index if code not in defensive]].copy()
    qualified = risk_scores[
        risk_scores["trend_ok"].fillna(False)
        & (risk_scores["etf_strength"] >= config["etf_strength"].get("min_rps", 55.0))
    ]
    if qualified.empty:
        record_exclusion_reason(context, "risk_etf_weak_or_below_trend", len(risk_scores))
        scores = scores.loc[[code for code in scores.index if code in defensive]].copy()
        scores["selection_regime"] = "defensive"
    else:
        record_exclusion_reason(context, "risk_etf_failed_trend_or_rps", len(risk_scores) - len(qualified))
        scores = qualified
        scores["selection_regime"] = "risk_on"
    scores["combined_score"] = normalize_score(scores.get("etf_strength", pd.Series(dtype=float)))
    scores = scores.sort_values("combined_score", ascending=False)
    record_candidate_stage(context, "etf_strength_valid", int(scores["combined_score"].notna().sum()))

    etf_portfolio_config = copy.deepcopy(config["portfolio"])
    etf_portfolio_config["target_count"] = config["etf_strategy"].get("target_count", 3)
    etf_portfolio_config["max_weight"] = config["etf_strategy"].get("max_weight", 0.35)
    etf_portfolio_config["cash_reserve"] = config["etf_strategy"].get("cash_reserve", 0.10)
    target_weights = build_portfolio(
        scores,
        pd.DataFrame(index=scores.index),
        context,
        etf_portfolio_config,
        apply_industry_constraint=False,
    )

    if not hasattr(context, "factor_cache"):
        context.factor_cache = {}
    context.factor_cache["latest_scores"] = scores
    log_factor_table(scores, config)
    log_portfolio_snapshot(context, target_weights, config)
    log_selection_reasons(context, scores, target_weights)
    if not target_weights:
        record_rebalance_failure(context, "no_etf_target_after_strength_filter")
    return target_weights


def get_config(context) -> Dict:
    """Return strategy config from context with a fallback for local tests."""
    return merge_config_defaults(CONFIG, getattr(context, "strategy_config", {}))


def merge_config_defaults(defaults: Mapping, overrides: Mapping) -> Dict:
    """Merge new defaults into persisted JoinQuant context configuration."""
    merged = copy.deepcopy(defaults)
    for key, value in (overrides or {}).items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = merge_config_defaults(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def get_stock_pool(context, config: Optional[Mapping] = None, return_diagnostics: bool = False):
    """Build the base A-share universe before factor scoring."""
    config = config or CONFIG
    pool_config = config["stock_pool"]
    date = get_context_date(context)

    diagnostics = {}
    securities = get_index_members_safe(pool_config["index_code"], date)
    if not securities:
        securities = get_all_stocks_safe(date)
    diagnostics["raw_universe"] = len(securities)

    securities = filter_listed_days(securities, date, pool_config["min_listed_days"])
    diagnostics["listed_days"] = len(securities)
    record_exclusion_reason(context, "new_listing", diagnostics["raw_universe"] - diagnostics["listed_days"])
    securities = filter_current_status(securities, pool_config)
    diagnostics["trade_status"] = len(securities)
    record_exclusion_reason(context, "st_paused_or_limit_locked", diagnostics["listed_days"] - diagnostics["trade_status"])
    securities = filter_price_and_liquidity(securities, context, pool_config)
    diagnostics["price_liquidity"] = len(securities)
    record_exclusion_reason(context, "low_price_or_liquidity", diagnostics["trade_status"] - diagnostics["price_liquidity"])

    if config["new_nine_rules_filter"]["enabled"]:
        fundamentals = fetch_fundamental_snapshot(securities, context, config)
        securities = apply_new_nine_rules_filters(securities, fundamentals, config["new_nine_rules_filter"])
    diagnostics["new_nine_rules"] = len(securities)
    record_exclusion_reason(context, "base_financial_risk", diagnostics["price_liquidity"] - diagnostics["new_nine_rules"])

    result = list(securities)
    if return_diagnostics:
        return result, diagnostics
    return result


def get_index_members_safe(index_code: str, date=None) -> List[str]:
    """Fetch index members in JoinQuant, returning an empty list outside JQ."""
    try:
        if "get_index_stocks" in globals():
            return list(get_index_stocks(index_code, date=date))
    except Exception as exc:
        log_output("get_index_stocks failed: %s" % exc, level="warn")
    return []


def get_all_stocks_safe(date=None) -> List[str]:
    """Fallback universe when an index pool is unavailable."""
    try:
        if "get_all_securities" in globals():
            all_sec = get_all_securities(types=["stock"], date=date)
            return list(all_sec.index)
    except Exception as exc:
        log_output("get_all_securities failed: %s" % exc, level="warn")
    return []


def filter_listed_days(securities: Sequence[str], date, min_listed_days: int) -> List[str]:
    """Remove newly listed stocks when listing dates are available."""
    if not securities or min_listed_days <= 0 or "get_security_info" not in globals():
        return list(securities)

    kept = []
    for security in securities:
        try:
            info = get_security_info(security)
            start_date = getattr(info, "start_date", None)
            if start_date is None or date is None:
                kept.append(security)
                continue
            if (pd.Timestamp(date) - pd.Timestamp(start_date)).days >= min_listed_days:
                kept.append(security)
        except Exception:
            kept.append(security)
    return kept


def filter_current_status(securities: Sequence[str], pool_config: Mapping) -> List[str]:
    """Filter ST, paused, and limit-up/down names using current_data when available."""
    if not securities or "get_current_data" not in globals():
        return list(securities)

    current_data = get_current_data()
    kept = []
    for security in securities:
        item = current_data.get(security)
        if item is None:
            kept.append(security)
            continue
        if pool_config.get("exclude_st") and (getattr(item, "is_st", False) or "ST" in getattr(item, "name", "")):
            continue
        if pool_config.get("exclude_paused") and getattr(item, "paused", False):
            continue
        if pool_config.get("exclude_limit_up_down"):
            last_price = getattr(item, "last_price", None)
            high_limit = getattr(item, "high_limit", None)
            low_limit = getattr(item, "low_limit", None)
            if last_price is not None and high_limit is not None and last_price >= high_limit:
                continue
            if last_price is not None and low_limit is not None and last_price <= low_limit:
                continue
        kept.append(security)
    return kept


def filter_price_and_liquidity(securities: Sequence[str], context, pool_config: Mapping) -> List[str]:
    """Apply simple price and amount filters."""
    if not securities:
        return []

    panel = fetch_price_panel(
        securities,
        context=context,
        count=pool_config.get("avg_amount_window", 20),
        fields=["close", "money"],
    )
    close = extract_field_panel(panel, "close")
    money = extract_field_panel(panel, "money")
    if close.empty:
        return list(securities)

    last_price = close.iloc[-1]
    avg_amount = money.mean() if not money.empty else pd.Series(index=last_price.index, data=np.nan)

    mask = pd.Series(True, index=last_price.index)
    min_price = pool_config.get("min_price")
    min_avg_amount = pool_config.get("min_avg_amount")
    if min_price is not None:
        mask &= last_price >= min_price
    if min_avg_amount is not None and not avg_amount.isna().all():
        mask &= avg_amount >= min_avg_amount

    return list(mask[mask].index)


def fetch_price_panel(securities: Sequence[str], context=None, count: int = 260, fields: Optional[Sequence[str]] = None):
    """Fetch price data from JoinQuant.

    The return shape can differ by JoinQuant API options.  Downstream helpers
    normalize common DataFrame and dict-like shapes into field panels.
    """
    fields = list(fields or ["close"])
    securities = list(securities)
    if not securities or "get_price" not in globals():
        return pd.DataFrame()

    try:
        return get_price(
            securities,
            count=count,
            end_date=get_signal_date(context),
            frequency="daily",
            fields=fields,
            skip_paused=False,
            fq="pre",
        )
    except TypeError:
        return get_price(securities, count=count, frequency="daily", fields=fields, fq="pre")
    except Exception as exc:
        log_output("get_price failed: %s" % exc, level="warn")
        return pd.DataFrame()


def fetch_fundamental_snapshot(securities: Sequence[str], context=None, config: Optional[Mapping] = None) -> pd.DataFrame:
    """Fetch a single-date fundamental snapshot."""
    securities = list(securities)
    if not securities:
        return pd.DataFrame()

    if "get_fundamentals" not in globals() or "query" not in globals():
        return pd.DataFrame(index=securities)

    try:
        q = query(
            valuation.code,
            valuation.market_cap,
            valuation.circulating_market_cap,
            valuation.pe_ratio,
            valuation.pb_ratio,
            indicator.roe,
            indicator.roa,
            indicator.gross_profit_margin,
            indicator.inc_revenue_year_on_year,
            indicator.inc_net_profit_year_on_year,
            balance.total_assets,
            balance.total_liability,
            balance.total_owner_equities,
            income.net_profit,
            cash_flow.net_operate_cash_flow,
        ).filter(valuation.code.in_(securities))
        df = get_fundamentals(q, date=get_context_date(context))
        if df is None or df.empty:
            return pd.DataFrame(index=securities)
        return df.drop_duplicates("code").set_index("code")
    except Exception as exc:
        log_output("get_fundamentals failed: %s" % exc, level="warn")
        return pd.DataFrame(index=securities)


def apply_new_nine_rules_filters(
    securities: Sequence[str],
    fundamentals: pd.DataFrame,
    filter_config: Mapping,
) -> List[str]:
    """Apply conservative small-cap risk filters inspired by post-2024 rules."""
    if fundamentals is None or fundamentals.empty:
        return list(securities)

    df = fundamentals.reindex(securities).copy()
    mask = pd.Series(True, index=df.index)

    if filter_config.get("min_market_cap") is not None and "market_cap" in df:
        mask &= df["market_cap"].fillna(0) * 100_000_000 >= filter_config["min_market_cap"]
    if filter_config.get("exclude_negative_equity") and "total_owner_equities" in df:
        mask &= df["total_owner_equities"].fillna(0) > 0
    if filter_config.get("exclude_recent_losses") and "net_profit" in df:
        mask &= df["net_profit"].fillna(-1) > 0
    if filter_config.get("max_debt_to_asset") is not None and {"total_liability", "total_assets"}.issubset(df.columns):
        debt_to_asset = safe_divide(df["total_liability"], df["total_assets"])
        mask &= debt_to_asset.fillna(1) <= filter_config["max_debt_to_asset"]
    if (
        filter_config.get("min_operating_cashflow_to_profit") is not None
        and {"net_operate_cash_flow", "net_profit"}.issubset(df.columns)
    ):
        cashflow_to_profit = safe_divide(df["net_operate_cash_flow"], df["net_profit"].abs())
        mask &= cashflow_to_profit.fillna(-999) >= filter_config["min_operating_cashflow_to_profit"]

    return list(mask[mask].index)


def filter_quality_mode_candidates(
    securities: Sequence[str], fundamentals: pd.DataFrame, context, config: Mapping
) -> List[str]:
    """Require observable quality, growth, cash flow, and moderate leverage."""
    if fundamentals is None or fundamentals.empty:
        record_rebalance_failure(context, "quality_filter_missing_fundamentals")
        return []
    qcfg = config["quality"]
    df = fundamentals.reindex(securities)
    mask = pd.Series(True, index=df.index)
    rules = []
    rules.append(("roe_below_min", df.get("roe", pd.Series(index=df.index, data=np.nan)) >= qcfg.get("min_roe", 0.0)))
    rules.append(("revenue_growth_below_min", df.get("inc_revenue_year_on_year", pd.Series(index=df.index, data=np.nan)) >= qcfg.get("min_revenue_growth", 0.0)))
    rules.append(("operating_cashflow_nonpositive", df.get("net_operate_cash_flow", pd.Series(index=df.index, data=np.nan)) > qcfg.get("min_operating_cashflow", 0.0)))
    if {"total_liability", "total_assets"}.issubset(df.columns):
        debt_ratio = safe_divide(df["total_liability"], df["total_assets"])
    else:
        debt_ratio = pd.Series(index=df.index, data=np.nan)
    rules.append(("debt_ratio_too_high", debt_ratio <= qcfg.get("max_debt_to_asset", 0.70)))
    for reason, rule_mask in rules:
        failed = mask & ~rule_mask.fillna(False)
        record_exclusion_reason(context, reason, int(failed.sum()))
        mask &= rule_mask.fillna(False)
    record_candidate_stage(context, "quality_mode_filtered", int(mask.sum()))
    return list(mask[mask].index)


def filter_small_cap_mode_candidates(
    securities: Sequence[str], fundamentals: pd.DataFrame, price_panel, context, config: Mapping
) -> List[str]:
    """Keep liquid lower-cap names while excluding the extreme micro-cap tail."""
    if fundamentals is None or fundamentals.empty:
        record_rebalance_failure(context, "small_cap_filter_missing_fundamentals")
        return []
    scfg = config["small_cap"]
    df = fundamentals.reindex(securities)
    cap_field = scfg.get("market_cap_field", "circulating_market_cap")
    cap = df.get(cap_field, df.get("market_cap", pd.Series(index=df.index, data=np.nan)))
    cap_pct = cap.rank(pct=True)
    cap_ok = cap_pct.between(
        scfg.get("market_cap_percentile_min", 0.05),
        scfg.get("market_cap_percentile_max", 0.35),
    )
    record_exclusion_reason(context, "outside_small_cap_percentile_or_extreme_microcap", int((~cap_ok.fillna(False)).sum()))
    rps = calculate_rps(price_panel, config["rps"]).reindex(df.index)
    rps_ok = rps >= scfg.get("min_rps", 55.0)
    record_exclusion_reason(context, "small_cap_rps_below_min", int((cap_ok.fillna(False) & ~rps_ok.fillna(False)).sum()))
    mask = cap_ok.fillna(False) & rps_ok.fillna(False)
    record_candidate_stage(context, "small_cap_mode_filtered", int(mask.sum()))
    return list(mask[mask].index)


def fetch_stock_inputs(candidates: Sequence[str], context, config: Mapping):
    """Fetch stock prices and fundamentals once for a selected stock mode."""
    price_panel = fetch_price_panel(
        candidates,
        context=context,
        count=max(config["rps"]["min_history"], config["stock_pool"]["avg_amount_window"]) + 5,
        fields=["close", "high", "low", "volume", "money"],
    )
    fundamentals = fetch_fundamental_snapshot(candidates, context, config)

    if extract_field_panel(price_panel, "close").empty:
        record_rebalance_failure(context, "missing_price_data")
    if fundamentals is None or fundamentals.empty:
        record_rebalance_failure(context, "missing_fundamental_data")
    return price_panel, fundamentals


def make_single_factor_score_table(
    candidates: Sequence[str],
    factor_scores: pd.Series,
    column_name: str,
) -> pd.DataFrame:
    """Adapt a standalone factor into the standard portfolio-construction table."""
    score_table = pd.DataFrame(index=list(candidates))
    score_table[column_name] = factor_scores.reindex(score_table.index)
    score_table["combined_score"] = normalize_score(score_table[column_name])
    return score_table.sort_values("combined_score", ascending=False)


def finalize_stock_selection(
    context,
    scores: pd.DataFrame,
    fundamentals: pd.DataFrame,
    config: Mapping,
    portfolio_config: Optional[Mapping] = None,
) -> Dict[str, float]:
    """Store, log, and convert stock scores into a target portfolio."""
    if scores is None or scores.empty or scores.get("combined_score", pd.Series(dtype=float)).dropna().empty:
        record_rebalance_failure(context, "no_valid_factor_scores")
        log_factor_table(scores, config)
        return {}

    target_weights = build_portfolio(scores, fundamentals, context, portfolio_config or config["portfolio"])
    if not hasattr(context, "factor_cache"):
        context.factor_cache = {}
    context.factor_cache["latest_scores"] = scores
    log_factor_table(scores, config)
    log_portfolio_snapshot(context, target_weights, config)
    log_selection_reasons(context, scores, target_weights)
    return target_weights


def start_rebalance_report(context, mode: str):
    """Initialize the dry-run facts that must be visible in JoinQuant logs."""
    context.rebalance_report = {
        "mode": mode,
        "candidate_stages": {},
        "failure_reasons": [],
        "exclusion_reasons": {},
    }


def record_candidate_stage(context, stage: str, count: int):
    """Record a candidate-count checkpoint without affecting strategy decisions."""
    report = getattr(context, "rebalance_report", None)
    if report is None:
        start_rebalance_report(context, "unknown")
        report = context.rebalance_report
    report["candidate_stages"][stage] = int(count)


def record_rebalance_failure(context, reason: str):
    """Keep an auditable reason for dry-run and live execution failures."""
    report = getattr(context, "rebalance_report", None)
    if report is None:
        start_rebalance_report(context, "unknown")
        report = context.rebalance_report
    failures = report["failure_reasons"]
    if reason not in failures:
        failures.append(reason)


def record_exclusion_reason(context, reason: str, count: int):
    """Aggregate explainable filter removals for the dry-run report."""
    if count <= 0:
        return
    report = getattr(context, "rebalance_report", None)
    if report is None:
        start_rebalance_report(context, "unknown")
        report = context.rebalance_report
    reasons = report["exclusion_reasons"]
    reasons[reason] = reasons.get(reason, 0) + int(count)


def log_pool_diagnostics(context, diagnostics: Mapping):
    """Log base-pool and filter counts for a stock-mode rebalance."""
    for stage, count in diagnostics.items():
        record_candidate_stage(context, stage, count)

    initial = int(diagnostics.get("raw_universe", 0))
    final = int(diagnostics.get("new_nine_rules", diagnostics.get("price_liquidity", 0)))
    filtered = max(0, initial - final)
    log_output("Candidate pool count: initial=%s final=%s" % (initial, final))
    log_output("Filter count: %s stages=%s" % (filtered, dict(diagnostics)))


def log_dry_run_summary(context, target_weights: Mapping[str, float], config: Mapping):
    """Emit only the operational facts needed by a no-order smoke test."""
    if config["execution"].get("enable_order") or not config["logging"].get("dry_run_report", True):
        return

    report = getattr(context, "rebalance_report", {})
    stages = report.get("candidate_stages", {})
    initial = stages.get("raw_universe", stages.get("etf_universe", 0))
    final = stages.get(
        "quality_mode_filtered",
        stages.get("small_cap_mode_filtered", stages.get("etf_strength_valid", stages.get("new_nine_rules", initial))),
    )
    filtered = max(0, int(initial) - int(final))
    failures = report.get("failure_reasons", [])
    exclusions = report.get("exclusion_reasons", {})

    log_output("Dry-run candidate pool count: %s" % initial)
    log_output("Dry-run filter count: %s" % filtered)
    log_output("Dry-run target holdings: %s" % dict(target_weights or {}))
    log_output("Exclusion reasons: %s" % (exclusions or {"none": 0}))
    log_output("Dry-run failure reasons: %s" % (failures or ["none"]))


def combine_factor_scores(
    candidates: Sequence[str],
    price_panel,
    fundamentals: pd.DataFrame,
    context,
    config: Mapping,
    components: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Calculate enabled factor modules and combine them into a score table."""
    score_table = pd.DataFrame(index=list(candidates))
    component_weights = {}
    components = set(components or ("rps", "small_cap", "quality", "event_proxy"))

    if "rps" in components and config["rps"]["enabled"]:
        rps_scores = calculate_rps(price_panel, config["rps"])
        score_table["rps_score"] = rps_scores.reindex(score_table.index)
        if "small_cap" in components:
            component_weights["rps_score"] = config["small_cap"].get("rps_weight", 0.45)
        elif "quality" in components:
            component_weights["rps_score"] = config["quality"].get("rps_weight", 0.35)
        else:
            component_weights["rps_score"] = 1.0

    if "small_cap" in components and config["small_cap"]["enabled"]:
        small_cap_scores = calculate_small_cap_scores(fundamentals, price_panel, config["small_cap"])
        score_table["small_cap_score"] = small_cap_scores.reindex(score_table.index)
        component_weights["small_cap_score"] = (
            config["small_cap"].get("size_weight", 0.35)
            + config["small_cap"].get("liquidity_weight", 0.20)
        )

    if "quality" in components and config["quality"]["enabled"]:
        quality_scores = calculate_quality_scores(fundamentals, config["quality"])
        score_table["quality_score"] = quality_scores.reindex(score_table.index)
        component_weights["quality_score"] = config["quality"].get("quality_weight", 0.45)

    if "event_proxy" in components and config["event_proxy"]["enabled"]:
        event_scores = calculate_event_proxy_scores(candidates, price_panel, fundamentals, context, config["event_proxy"])
        score_table["event_proxy_score"] = event_scores.reindex(score_table.index)
        component_weights["event_proxy_score"] = config["quality"].get("event_proxy_weight", 0.20)

    score_table = score_table.apply(lambda col: normalize_score(col), axis=0)
    score_table["combined_score"] = weighted_sum(score_table, component_weights)
    score_table = score_table.sort_values("combined_score", ascending=False)
    return score_table


def calculate_rps(price_panel, rps_config: Mapping) -> pd.Series:
    """Calculate weighted relative price strength scores from close prices."""
    close = extract_field_panel(price_panel, "close")
    if close.empty:
        return pd.Series(dtype=float)

    scores = []
    weights = []
    for lookback in rps_config.get("lookbacks", []):
        if len(close) <= lookback:
            continue
        returns = close.iloc[-1] / close.iloc[-lookback - 1] - 1
        rps = returns.rank(pct=True) * 100.0
        scores.append(rps)
        weights.append(rps_config.get("weights", {}).get(lookback, 1.0))

    if not scores:
        return pd.Series(index=close.columns, dtype=float)

    aligned = pd.concat(scores, axis=1)
    weights_array = np.array(weights, dtype=float)
    weights_array = weights_array / weights_array.sum()
    return pd.Series(np.dot(aligned.fillna(0).values, weights_array), index=aligned.index)


def calculate_etf_strength(etf_codes: Sequence[str], context, etf_config: Mapping) -> pd.DataFrame:
    """Calculate ETF main-line strength table."""
    price_panel = fetch_price_panel(
        etf_codes,
        context=context,
        count=max(etf_config.get("lookbacks", [120])) + 5,
        fields=["close", "money"],
    )
    close = extract_field_panel(price_panel, "close")
    money = extract_field_panel(price_panel, "money")
    if close.empty:
        return pd.DataFrame(index=list(etf_codes), columns=["etf_strength"])

    strength = pd.Series(0.0, index=close.columns)
    total_weight = 0.0
    for lookback in etf_config.get("lookbacks", []):
        if len(close) <= lookback:
            continue
        ret = close.iloc[-1] / close.iloc[-lookback - 1] - 1
        rank = ret.rank(pct=True)
        weight = etf_config.get("weights", {}).get(lookback, 1.0)
        strength = strength.add(rank * weight, fill_value=0)
        total_weight += weight

    if total_weight > 0:
        strength = strength / total_weight * 100.0

    result = pd.DataFrame({"etf_strength": strength})
    fast = int(etf_config.get("trend_fast_ma", 20))
    slow = int(etf_config.get("trend_slow_ma", 60))
    if len(close) >= slow:
        fast_ma = close.tail(fast).mean()
        slow_ma = close.tail(slow).mean()
        result["close"] = close.iloc[-1]
        result["fast_ma"] = fast_ma
        result["slow_ma"] = slow_ma
        result["trend_ok"] = (result["close"] > fast_ma) & (fast_ma > slow_ma)
    else:
        result["trend_ok"] = False
    if not money.empty:
        result["avg_amount"] = money.mean()
        min_amount = etf_config.get("min_avg_amount")
        if min_amount is not None:
            result.loc[result["avg_amount"] < min_amount, "etf_strength"] = np.nan
    return result.sort_values("etf_strength", ascending=False)


def calculate_small_cap_scores(fundamentals: pd.DataFrame, price_panel, small_cap_config: Mapping) -> pd.Series:
    """Score non-extreme smaller and more liquid names; RPS is added separately."""
    if fundamentals is None or fundamentals.empty:
        return pd.Series(dtype=float)

    field = small_cap_config.get("market_cap_field", "circulating_market_cap")
    market_cap = fundamentals[field] if field in fundamentals else fundamentals.get("market_cap")
    if market_cap is None:
        return pd.Series(index=fundamentals.index, dtype=float)

    size_score = (-market_cap).rank(pct=True)

    money = extract_field_panel(price_panel, "money")
    if not money.empty:
        liquidity_score = money.mean().rank(pct=True).reindex(fundamentals.index)
    else:
        liquidity_score = pd.Series(index=fundamentals.index, data=np.nan)

    score = (
        size_score * small_cap_config.get("size_weight", 0.55)
        + liquidity_score.fillna(0.5) * small_cap_config.get("liquidity_weight", 0.20)
    )
    denominator = small_cap_config.get("size_weight", 0.35) + small_cap_config.get("liquidity_weight", 0.20)
    return score / denominator * 100.0 if denominator > 0 else score * 100.0


def calculate_quality_scores(fundamentals: pd.DataFrame, quality_config: Mapping) -> pd.Series:
    """Score profitability, growth, cashflow quality, and lower leverage."""
    if fundamentals is None or fundamentals.empty:
        return pd.Series(dtype=float)

    df = fundamentals.copy()
    profitability = average_available_ranks(df, ["roe", "roa", "gross_profit_margin"])
    growth = average_available_ranks(df, ["inc_revenue_year_on_year", "inc_net_profit_year_on_year"])

    if {"net_operate_cash_flow", "net_profit"}.issubset(df.columns):
        cashflow_quality = safe_divide(df["net_operate_cash_flow"], df["net_profit"].abs()).rank(pct=True)
    else:
        cashflow_quality = pd.Series(index=df.index, data=np.nan)

    if {"total_liability", "total_assets"}.issubset(df.columns):
        leverage = safe_divide(df["total_liability"], df["total_assets"])
        leverage_quality = (-leverage).rank(pct=True)
    else:
        leverage_quality = pd.Series(index=df.index, data=np.nan)

    score = (
        profitability.fillna(0.5) * quality_config.get("profitability_weight", 0.35)
        + growth.fillna(0.5) * quality_config.get("growth_weight", 0.30)
        + cashflow_quality.fillna(0.5) * quality_config.get("cashflow_weight", 0.20)
        + leverage_quality.fillna(0.5) * quality_config.get("leverage_weight", 0.15)
    )
    return score * 100.0


def calculate_event_proxy_scores(
    candidates: Sequence[str],
    price_panel,
    fundamentals: pd.DataFrame,
    context,
    event_config: Mapping,
) -> pd.Series:
    """Placeholder for event-driven proxy signals.

    Suggested future inputs:
    - external event table with event_date, publish_time, source, confidence;
    - fundamental change after confirmed report publication;
    - industry or ETF theme strength mapping.
    """
    index = list(candidates)
    close = extract_field_panel(price_panel, "close")
    money = extract_field_panel(price_panel, "money")

    if close.empty or money.empty or len(close) < 21:
        return pd.Series(index=index, data=50.0)

    price_change = close.iloc[-1] / close.iloc[-21] - 1
    volume_change = money.tail(5).mean() / money.tail(20).mean() - 1
    price_volume_score = average_series([price_change.rank(pct=True), volume_change.rank(pct=True)])

    fundamental_score = pd.Series(index=index, data=np.nan)
    if fundamentals is not None and not fundamentals.empty:
        growth_cols = [col for col in ["inc_revenue_year_on_year", "inc_net_profit_year_on_year"] if col in fundamentals]
        if growth_cols:
            fundamental_score = average_available_ranks(fundamentals, growth_cols)

    score = (
        price_volume_score.reindex(index).fillna(0.5) * event_config.get("price_volume_weight", 0.35)
        + fundamental_score.reindex(index).fillna(0.5) * event_config.get("fundamental_change_weight", 0.45)
        + pd.Series(index=index, data=0.5) * event_config.get("theme_strength_weight", 0.20)
    )
    return score * 100.0


def build_portfolio(
    score_table: pd.DataFrame,
    fundamentals: pd.DataFrame,
    context,
    portfolio_config: Mapping,
    apply_industry_constraint: bool = True,
) -> Dict[str, float]:
    """Convert score table into target weights."""
    if score_table is None or score_table.empty or "combined_score" not in score_table:
        return {}

    eligible = score_table.dropna(subset=["combined_score"]).copy()
    score_floor = portfolio_config.get("score_floor")
    if score_floor is not None:
        eligible = eligible[eligible["combined_score"] >= score_floor]

    if apply_industry_constraint:
        eligible = apply_industry_limit(eligible, context, portfolio_config)

    target_count = int(portfolio_config.get("target_count", 5))
    if target_count <= 0:
        return {}
    suggested_min = int(portfolio_config.get("suggested_holding_min", 4))
    suggested_max = int(portfolio_config.get("suggested_holding_max", 8))
    review_max = int(portfolio_config.get("review_holding_max", 12))
    if target_count < suggested_min or target_count > suggested_max:
        log_output(
            "Holding soft-constraint advisory: target_count=%s preferred_range=%s-%s "
            "review_range_max=%s; reason=single_strategy_rule, log industry concentration, "
            "single-name weights, and concentration risk."
            % (target_count, suggested_min, suggested_max, review_max),
            level="warn",
        )
    if target_count > review_max:
        log_output("Risk warning: target_count exceeds reviewed 10-12 holding range.", level="warn")
    selected = eligible.head(target_count)
    if selected.empty:
        return {}

    raw_weight = (1.0 - portfolio_config.get("cash_reserve", 0.02)) / len(selected)
    max_weight = portfolio_config.get("max_weight", raw_weight)
    weight = min(raw_weight, max_weight)
    return {security: weight for security in selected.index}


def apply_industry_limit(
    eligible: pd.DataFrame,
    context,
    portfolio_config: Mapping,
) -> pd.DataFrame:
    """Placeholder industry cap using JoinQuant get_industry when available."""
    limit = portfolio_config.get("industry_limit")
    if limit is None or int(limit) <= 0 or eligible.empty:
        return eligible

    labels = get_industry_labels_safe(
        eligible.index.tolist(),
        portfolio_config.get("industry_classification", "sw_l1"),
    )
    if labels is None:
        log_output("Industry constraint skipped: get_industry data is unavailable.", level="warn")
        return eligible

    kept = []
    counts = {}
    for security in eligible.index:
        # Missing classifications remain individually eligible rather than
        # accidentally treating the whole unknown set as one industry.
        industry = labels.get(security) or "UNCLASSIFIED:%s" % security
        if counts.get(industry, 0) >= int(limit):
            continue
        counts[industry] = counts.get(industry, 0) + 1
        kept.append(security)

    log_output(
        "Industry constraint placeholder: limit=%s kept=%s excluded=%s"
        % (limit, len(kept), len(eligible) - len(kept))
    )
    return eligible.loc[kept]


def get_industry_labels_safe(securities: Sequence[str], classification: str) -> Optional[Dict[str, str]]:
    """Read a best-effort industry label map without making it a hard dependency."""
    industry_func = globals().get("get_industry")
    if industry_func is None:
        return None

    try:
        raw_data = industry_func(list(securities))
    except Exception as exc:
        log_output("get_industry failed: %s" % exc, level="warn")
        return None

    if not isinstance(raw_data, Mapping):
        return None

    labels = {}
    for security in securities:
        item = raw_data.get(security, {})
        if not isinstance(item, Mapping):
            continue
        category = item.get(classification) or item.get("sw_l1") or item.get("jq_l1")
        if isinstance(category, Mapping):
            labels[security] = category.get("industry_name") or category.get("industry_code")
        elif category:
            labels[security] = str(category)
    return labels


def execute_rebalance(context, target_weights: Mapping[str, float], config: Mapping):
    """Send orders only when explicitly enabled."""
    if not config["execution"]["enable_order"]:
        log_output("Dry-run target weights: %s" % target_weights)
        return

    if "order_target_percent" not in globals() and "order_target_value" not in globals():
        log_output("Order functions are unavailable.", level="warn")
        return

    current_positions = get_current_positions(context)
    target_set = set(target_weights)

    if config["execution"].get("sell_first", True):
        for security in current_positions:
            if security not in target_set:
                order_to_target(context, security, 0.0, config)

    for security, weight in target_weights.items():
        order_to_target(context, security, weight, config)

    if not config["execution"].get("sell_first", True):
        for security in current_positions:
            if security not in target_set:
                order_to_target(context, security, 0.0, config)


def order_to_target(context, security: str, weight: float, config: Mapping):
    """Small wrapper around JoinQuant order APIs."""
    try:
        if config["execution"].get("use_order_target_percent", True) and "order_target_percent" in globals():
            order_target_percent(security, weight)
        elif "order_target_value" in globals():
            target_value = target_value_from_weight(context, weight)
            if target_value is None:
                record_rebalance_failure(context, "missing_portfolio_total_value_for_order_target_value")
                log_output("Skip order_target_value for %s: missing total portfolio value." % security, level="warn")
                return
            order_target_value(security, target_value)
        else:
            record_rebalance_failure(context, "order_function_unavailable")
    except Exception as exc:
        record_rebalance_failure(context, "order_failed:%s" % security)
        log_output("Order failed for %s: %s" % (security, exc), level="warn")


def target_value_from_weight(context, weight: float) -> Optional[float]:
    """Convert a target weight to value when percent orders are unavailable."""
    if weight <= 0:
        return 0.0

    portfolio = getattr(context, "portfolio", None)
    total_value = getattr(portfolio, "total_value", None) if portfolio is not None else None
    try:
        total_value = float(total_value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(total_value) or total_value <= 0:
        return None
    return total_value * float(weight)


def get_current_positions(context) -> List[str]:
    """Return current holding codes."""
    portfolio = getattr(context, "portfolio", None)
    positions = getattr(portfolio, "positions", {}) if portfolio is not None else {}
    return list(positions.keys())


def extract_field_panel(price_panel, field: str) -> pd.DataFrame:
    """Normalize common JoinQuant price shapes into date x security DataFrames."""
    if price_panel is None:
        return pd.DataFrame()

    if isinstance(price_panel, dict):
        value = price_panel.get(field)
        return value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame()

    if not isinstance(price_panel, pd.DataFrame) or price_panel.empty:
        return pd.DataFrame()

    if isinstance(price_panel.columns, pd.MultiIndex):
        if field in price_panel.columns.get_level_values(0):
            return price_panel[field].copy()
        if field in price_panel.columns.get_level_values(-1):
            return price_panel.xs(field, axis=1, level=-1).copy()

    if field in price_panel.columns and "code" in price_panel.columns:
        pivot_index = "time" if "time" in price_panel.columns else price_panel.index
        return price_panel.pivot(index=pivot_index, columns="code", values=field)

    if field == "close":
        numeric = price_panel.select_dtypes(include=[np.number])
        return numeric.copy()

    return pd.DataFrame()


def normalize_score(series: pd.Series) -> pd.Series:
    """Convert a raw factor to 0-100 percentile score."""
    if series is None or series.empty:
        return pd.Series(dtype=float)
    valid = series.replace([np.inf, -np.inf], np.nan)
    valid_count = valid.notna().sum()
    if valid_count == 0:
        return pd.Series(index=series.index, dtype=float)
    if valid_count == 1:
        return pd.Series(np.where(valid.notna(), 50.0, np.nan), index=series.index)
    return valid.rank(pct=True) * 100.0


def weighted_sum(score_table: pd.DataFrame, weights: Mapping[str, float]) -> pd.Series:
    """Weighted sum of available normalized score columns."""
    if not weights:
        return pd.Series(index=score_table.index, data=np.nan)

    result = pd.Series(index=score_table.index, data=0.0)
    used_weight = 0.0
    for column, weight in weights.items():
        if column not in score_table:
            continue
        values = score_table[column]
        if values.notna().sum() == 0:
            continue
        result = result.add(values.fillna(50.0) * weight, fill_value=0)
        used_weight += weight
    if used_weight <= 0:
        return pd.Series(index=score_table.index, data=np.nan)
    return result / used_weight


def average_available_ranks(df: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Average percentile ranks for columns that exist."""
    ranks = []
    for column in columns:
        if column in df:
            ranks.append(df[column].rank(pct=True))
    if not ranks:
        return pd.Series(index=df.index, data=np.nan)
    return pd.concat(ranks, axis=1).mean(axis=1)


def average_series(series_list: Sequence[pd.Series]) -> pd.Series:
    """Average aligned series with NaN tolerance."""
    clean = [item for item in series_list if item is not None and not item.empty]
    if not clean:
        return pd.Series(dtype=float)
    return pd.concat(clean, axis=1).mean(axis=1)


def safe_divide(numerator, denominator):
    """Vectorized divide that treats zero denominator as missing."""
    denom = pd.Series(denominator).replace(0, np.nan)
    return pd.Series(numerator).astype(float) / denom.astype(float)


def log_factor_table(score_table: pd.DataFrame, config: Mapping):
    """Log top factor rows for quick inspection."""
    if score_table is None or score_table.empty:
        log_output("Top10 scores: unavailable (score table is empty).", level="warn")
        return
    top_n = config["logging"].get("show_top_n", 10)
    log_output("Top%s scores:\n%s" % (top_n, score_table.head(top_n).round(2).to_string()))


def log_portfolio_snapshot(context, target_weights: Mapping[str, float], config: Mapping):
    """Log current target portfolio."""
    if not target_weights:
        log_output("Target holdings: {}", level="warn")
        return
    total_weight = sum(target_weights.values())
    log_output("Target count=%s total_weight=%.2f" % (len(target_weights), total_weight))
    log_output("Target holdings: %s" % dict(target_weights))
    labels = get_industry_labels_safe(list(target_weights), config["portfolio"].get("industry_classification", "sw_l1"))
    if labels:
        exposure = {}
        for security, weight in target_weights.items():
            industry = labels.get(security, "UNCLASSIFIED")
            exposure[industry] = exposure.get(industry, 0.0) + weight
        log_output("Industry concentration: %s" % {key: round(value, 4) for key, value in exposure.items()})
    else:
        log_output("Industry concentration: unavailable (ETF or missing industry data)", level="warn")
    log_output("Single-name weights: %s" % {key: round(value, 4) for key, value in target_weights.items()})


def log_selection_reasons(context, score_table: pd.DataFrame, target_weights: Mapping[str, float]):
    """Explain why each selected name reached the target portfolio."""
    reasons = {}
    mode = getattr(context, "rebalance_report", {}).get("mode", "unknown")
    for security in target_weights:
        row = score_table.loc[security]
        if mode == "etf_rps":
            reasons[security] = "RPS20/60/120 rank, daily MA trend, liquidity; regime=%s" % row.get(
                "selection_regime", "unknown"
            )
        elif mode == "quality_rps":
            reasons[security] = "RPS + profitability/growth + operating cash flow + low leverage + daily event proxy"
        else:
            reasons[security] = "small-cap percentile + RPS + liquidity, after financial-risk and micro-cap filters"
    log_output("Buy reasons: %s" % (reasons or {"none": "no target"}))


def log_output(message: str, level: str = "info"):
    """Use JoinQuant log when present, otherwise print."""
    jq_log = globals().get("log")
    if jq_log is not None and hasattr(jq_log, level):
        getattr(jq_log, level)(message)
    else:
        print("[%s] %s" % (level.upper(), message))


def get_context_date(context):
    """Return current backtest date if available."""
    current_dt = getattr(context, "current_dt", None) if context is not None else None
    if current_dt is None:
        return None
    return pd.Timestamp(current_dt).date()


def get_signal_date(context):
    """Use the last completed trading day for every daily price signal."""
    previous_date = getattr(context, "previous_date", None) if context is not None else None
    if previous_date is not None:
        return pd.Timestamp(previous_date).date()
    current_date = get_context_date(context)
    return current_date - pd.Timedelta(days=1) if current_date is not None else None


def _jq_call(name: str, *args, **kwargs):
    """Call a JoinQuant global function when running inside JQ."""
    func = globals().get(name)
    if func is None:
        return None
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        log_output("%s failed: %s" % (name, exc), level="warn")
        return None
