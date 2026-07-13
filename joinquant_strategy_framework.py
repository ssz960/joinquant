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
        "version": "0.1.0",
        "description": "Skeleton for RPS, ETF rotation, small-cap, quality, and event proxy research.",
    },
    "benchmark": "000300.XSHG",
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
    },
    "small_cap": {
        "enabled": True,
        "market_cap_field": "circulating_market_cap",
        "size_weight": 0.55,
        "momentum_weight": 0.35,
        "liquidity_weight": 0.10,
    },
    "quality": {
        "enabled": True,
        "profitability_weight": 0.35,
        "growth_weight": 0.30,
        "cashflow_weight": 0.20,
        "leverage_weight": 0.15,
        "industry_neutral": False,
    },
    "event_proxy": {
        "enabled": False,
        "price_volume_weight": 0.35,
        "fundamental_change_weight": 0.45,
        "theme_strength_weight": 0.20,
        "external_event_table": None,
    },
    "portfolio": {
        "target_count": 30,
        "max_weight": 0.05,
        "cash_reserve": 0.02,
        "score_floor": None,
        "industry_limit": None,
    },
    "rebalance": {
        "frequency": "weekly",
        "weekday": 1,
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
    },
}


def initialize(context):
    """JoinQuant entry point."""
    context.strategy_config = copy.deepcopy(CONFIG)
    context.factor_cache = {}
    context.target_weights = {}

    _jq_call("set_benchmark", context.strategy_config["benchmark"])
    _jq_call("set_option", "use_real_price", True)

    if "run_daily" in globals():
        run_daily(rebalance, time=context.strategy_config["rebalance"]["time"])

    log_output("Framework initialized in dry-run mode: %s" % (not context.strategy_config["execution"]["enable_order"]))


def after_code_changed(context):
    """Keep state shape stable when code is reloaded in JoinQuant."""
    if not hasattr(context, "strategy_config"):
        context.strategy_config = copy.deepcopy(CONFIG)
    if not hasattr(context, "factor_cache"):
        context.factor_cache = {}
    if not hasattr(context, "target_weights"):
        context.target_weights = {}


def before_trading_start(context):
    """Prepare a light pre-market snapshot."""
    config = get_config(context)
    if config["logging"]["verbose"]:
        log_output("Pre-market check for %s" % get_context_date(context))


def handle_data(context, data):
    """Minute-level hook intentionally left quiet."""
    return None


def rebalance(context):
    """Run the research pipeline and optionally send target orders."""
    config = get_config(context)
    today = get_context_date(context)
    log_output("Start rebalance pipeline: %s" % today)

    candidates = get_stock_pool(context, config)
    if not candidates:
        log_output("No stock candidates after base filters.", level="warn")
        return

    price_panel = fetch_price_panel(
        candidates,
        context=context,
        count=max(config["rps"]["min_history"], config["stock_pool"]["avg_amount_window"]) + 5,
        fields=["close", "high", "low", "volume", "money"],
    )
    fundamentals = fetch_fundamental_snapshot(candidates, context, config)

    scores = combine_factor_scores(candidates, price_panel, fundamentals, context, config)
    target_weights = build_portfolio(scores, fundamentals, context, config)

    context.factor_cache["latest_scores"] = scores
    context.target_weights = target_weights

    log_factor_table(scores, config)
    log_portfolio_snapshot(context, target_weights, config)
    execute_rebalance(context, target_weights, config)


def get_config(context) -> Dict:
    """Return strategy config from context with a fallback for local tests."""
    return getattr(context, "strategy_config", copy.deepcopy(CONFIG))


def get_stock_pool(context, config: Optional[Mapping] = None) -> List[str]:
    """Build the base A-share universe before factor scoring."""
    config = config or CONFIG
    pool_config = config["stock_pool"]
    date = get_context_date(context)

    securities = get_index_members_safe(pool_config["index_code"], date)
    if not securities:
        securities = get_all_stocks_safe(date)

    securities = filter_listed_days(securities, date, pool_config["min_listed_days"])
    securities = filter_current_status(securities, pool_config)
    securities = filter_price_and_liquidity(securities, context, pool_config)

    if config["new_nine_rules_filter"]["enabled"]:
        fundamentals = fetch_fundamental_snapshot(securities, context, config)
        securities = apply_new_nine_rules_filters(securities, fundamentals, config["new_nine_rules_filter"])

    return list(securities)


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
            end_date=get_context_date(context),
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


def combine_factor_scores(
    candidates: Sequence[str],
    price_panel,
    fundamentals: pd.DataFrame,
    context,
    config: Mapping,
) -> pd.DataFrame:
    """Calculate enabled factor modules and combine them into a score table."""
    score_table = pd.DataFrame(index=list(candidates))
    component_weights = {}

    if config["rps"]["enabled"]:
        rps_scores = calculate_rps(price_panel, config["rps"])
        score_table["rps_score"] = rps_scores.reindex(score_table.index)
        component_weights["rps_score"] = 0.30

    if config["small_cap"]["enabled"]:
        small_cap_scores = calculate_small_cap_scores(fundamentals, price_panel, config["small_cap"])
        score_table["small_cap_score"] = small_cap_scores.reindex(score_table.index)
        component_weights["small_cap_score"] = 0.25

    if config["quality"]["enabled"]:
        quality_scores = calculate_quality_scores(fundamentals, config["quality"])
        score_table["quality_score"] = quality_scores.reindex(score_table.index)
        component_weights["quality_score"] = 0.30

    if config["event_proxy"]["enabled"]:
        event_scores = calculate_event_proxy_scores(candidates, price_panel, fundamentals, context, config["event_proxy"])
        score_table["event_proxy_score"] = event_scores.reindex(score_table.index)
        component_weights["event_proxy_score"] = 0.15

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
    if not money.empty:
        result["avg_amount"] = money.mean()
        min_amount = etf_config.get("min_avg_amount")
        if min_amount is not None:
            result.loc[result["avg_amount"] < min_amount, "etf_strength"] = np.nan
    return result.sort_values("etf_strength", ascending=False)


def calculate_small_cap_scores(fundamentals: pd.DataFrame, price_panel, small_cap_config: Mapping) -> pd.Series:
    """Score smaller, liquid, positive-momentum names higher."""
    if fundamentals is None or fundamentals.empty:
        return pd.Series(dtype=float)

    field = small_cap_config.get("market_cap_field", "circulating_market_cap")
    market_cap = fundamentals[field] if field in fundamentals else fundamentals.get("market_cap")
    if market_cap is None:
        return pd.Series(index=fundamentals.index, dtype=float)

    size_score = (-market_cap).rank(pct=True)

    close = extract_field_panel(price_panel, "close")
    if len(close) > 60:
        momentum = close.iloc[-1] / close.iloc[-61] - 1
        momentum_score = momentum.rank(pct=True).reindex(fundamentals.index)
    else:
        momentum_score = pd.Series(index=fundamentals.index, data=np.nan)

    money = extract_field_panel(price_panel, "money")
    if not money.empty:
        liquidity_score = money.mean().rank(pct=True).reindex(fundamentals.index)
    else:
        liquidity_score = pd.Series(index=fundamentals.index, data=np.nan)

    score = (
        size_score * small_cap_config.get("size_weight", 0.55)
        + momentum_score.fillna(0.5) * small_cap_config.get("momentum_weight", 0.35)
        + liquidity_score.fillna(0.5) * small_cap_config.get("liquidity_weight", 0.10)
    )
    return score * 100.0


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
) -> Dict[str, float]:
    """Convert score table into target weights."""
    if score_table is None or score_table.empty or "combined_score" not in score_table:
        return {}

    eligible = score_table.dropna(subset=["combined_score"]).copy()
    score_floor = portfolio_config.get("score_floor")
    if score_floor is not None:
        eligible = eligible[eligible["combined_score"] >= score_floor]

    target_count = int(portfolio_config.get("target_count", 30))
    selected = eligible.head(target_count)
    if selected.empty:
        return {}

    raw_weight = (1.0 - portfolio_config.get("cash_reserve", 0.02)) / len(selected)
    max_weight = portfolio_config.get("max_weight", raw_weight)
    weight = min(raw_weight, max_weight)
    return {security: weight for security in selected.index}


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
                order_to_target(security, 0.0, config)

    for security, weight in target_weights.items():
        order_to_target(security, weight, config)

    if not config["execution"].get("sell_first", True):
        for security in current_positions:
            if security not in target_set:
                order_to_target(security, 0.0, config)


def order_to_target(security: str, weight: float, config: Mapping):
    """Small wrapper around JoinQuant order APIs."""
    try:
        if config["execution"].get("use_order_target_percent", True) and "order_target_percent" in globals():
            order_target_percent(security, weight)
        elif "order_target_value" in globals():
            order_target_value(security, 0.0)
    except Exception as exc:
        log_output("Order failed for %s: %s" % (security, exc), level="warn")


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
    if valid.notna().sum() <= 1:
        return pd.Series(index=series.index, data=50.0)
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
        result = result.add(score_table[column].fillna(50.0) * weight, fill_value=0)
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
        log_output("Score table is empty.", level="warn")
        return
    top_n = config["logging"].get("show_top_n", 10)
    log_output("Top factor scores:\n%s" % score_table.head(top_n).round(2).to_string())


def log_portfolio_snapshot(context, target_weights: Mapping[str, float], config: Mapping):
    """Log current target portfolio."""
    if not target_weights:
        log_output("Target portfolio is empty.", level="warn")
        return
    total_weight = sum(target_weights.values())
    log_output("Target count=%s total_weight=%.2f" % (len(target_weights), total_weight))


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
