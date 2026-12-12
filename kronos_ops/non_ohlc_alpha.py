"""E4 crypto cross-sectional signals, collateral accounting and audit evidence."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .fx_evidence import _circular_means, diebold_mariano_nw, holm_bonferroni


_PRIMARY = "xsec_perp_ridge_non_ohlc"
_OHLC = "ohlc_momentum_reversal"
_NAIVE = "naive_funding_premium_carry"
_COMPARATORS = ("cash", _OHLC, _NAIVE)
_COSTS = (2.0, 7.0, 10.0, 20.0)
_SEEDS = (76, 651, 2025)


def _matrix(values, shape=None):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not values.size or (shape is not None and values.shape != shape):
        raise ValueError("expected matching nonempty [date, asset] matrices")
    return values


def _ema_rate(half_life):
    if not np.isfinite(half_life) or half_life <= 0:
        raise ValueError("EMA half-life must be positive and finite")
    return 1.0 - 2.0 ** (-1.0 / half_life)


def _ema_step(previous, current, valid, rate):
    # A gap resets the history; the next observation initializes a new EMA.
    updated = np.where(np.isnan(previous), current, previous + rate * (current - previous))
    return np.where(valid, updated, np.nan)


def _waterfill(raw, budget, cap):
    """Freeze capped names and redistribute the residual in inverse-vol proportions."""
    if budget == raw.shape[1] * cap:
        return np.full_like(raw, cap)
    result = np.zeros_like(raw)
    remaining = np.full((len(raw), 1), budget, dtype=np.float64)
    while True:
        proposed = raw / raw.sum(axis=1, keepdims=True) * remaining
        over = proposed > cap
        if not over.any():
            return result + proposed
        result[over] = cap
        raw[over] = 0
        remaining -= cap * over.sum(axis=1, keepdims=True)


def _weight_paths(scores, rv22, valid, identities, half_life=3.0, n_enter=4, n_keep=6,
                  side_notional=0.50, max_weight=0.20):
    """Run one or more fixed identity assignments in parallel, with independent histories."""
    rate = _ema_rate(half_life)
    if (not isinstance(n_enter, (int, np.integer)) or not isinstance(n_keep, (int, np.integer))
            or not 1 <= n_enter <= n_keep or not np.isfinite([side_notional, max_weight]).all()
            or not 0 < side_notional <= n_enter * max_weight):
        raise ValueError("invalid membership limits or infeasible side notional and cap")
    if valid.shape != scores.shape or rv22.shape != scores.shape:
        raise ValueError("score, validity and RV matrices must match")
    if not (np.isfinite(scores[valid]).all() and np.isfinite(rv22[valid]).all() and (rv22[valid] > 0).all()):
        raise ValueError("valid assets require finite scores and positive finite RV")
    days, assets = scores.shape
    positions = np.arange(assets)
    inverse_vol = np.zeros_like(rv22)
    inverse_vol[valid] = 1.0 / np.sqrt(rv22[valid])
    weights = np.zeros((days, len(identities), assets))
    ema = np.full(identities.shape, np.nan)
    previous = np.zeros_like(ema)
    for t in range(days):
        available = valid[t] & valid[t, identities]
        ema = _ema_step(ema, scores[t, identities], available, rate)
        counts = available.sum(axis=1)
        live = np.flatnonzero(counts >= 2 * n_enter)
        if live.size:
            order = np.argsort(-ema[live], axis=1, kind="stable")
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, positions[None, :], axis=1)
            priority = np.where((previous[live] > 0) & (rank < n_keep), -1, rank)
            longs = np.argpartition(priority, n_enter - 1, axis=1)[:, :n_enter]
            bottom = counts[live, None] - 1 - rank
            priority = np.where((previous[live] < 0) & (bottom < n_keep), -1, bottom)
            priority[bottom < 0] = assets
            np.put_along_axis(priority, longs, assets, axis=1)
            shorts = np.argpartition(priority, n_enter - 1, axis=1)[:, :n_enter]
            for side, names in ((1, longs), (-1, shorts)):
                weights[t, live[:, None], names] = side * _waterfill(
                    inverse_vol[t, names], side_notional, max_weight,
                )
        previous = weights[t]
    return weights


def construct_hysteresis_weights(scores, rv22, valid, ema_half_life=3.0, n_enter=4,
                                 n_keep=6, side_notional=0.50, max_weight=0.20):
    """Rank by causal EMA, retain incumbents and independently cap each side."""
    scores = _matrix(scores)
    return _weight_paths(scores, _matrix(rv22), np.asarray(valid, dtype=bool),
                         np.arange(scores.shape[1])[None, :], ema_half_life, n_enter, n_keep,
                         side_notional, max_weight)[:, 0]


def _fee(cost_bps):
    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("one-way cost must be finite and nonnegative")
    return cost_bps * 1e-4


def _ledger(weights, fill, end, funding, cost_bps, charge_final_exit=True, *, spot=None, buy_hold=False):
    """Time-major paths share prices but carry their own equity and coin inventories."""
    fee = _fee(cost_bps)
    days, paths, assets = weights.shape
    shape = (days, assets)
    fill, end, funding = (_matrix(a, shape) for a in (fill, end, funding))
    if not np.isfinite(weights).all():
        raise ValueError("target weights must be finite")
    active = np.any(weights != 0, axis=1)
    traded = active.copy()
    traded[1:] |= active[:-1]
    prices = [(fill, end)]
    if spot is not None:
        prices.append(tuple(_matrix(a, shape) for a in spot))
    for start, finish in prices:
        if (not np.isfinite(start[traded]).all() or not (start[traded] > 0).all()
                or not np.isfinite(finish[active]).all() or not (finish[active] > 0).all()):
            raise ValueError("missing or invalid price for an open position or exit")
    if not np.isfinite(funding[active]).all():
        raise ValueError("missing funding for an open position")
    basis = trade_price = fill
    exit_price = end
    price_change = end - fill
    if spot is not None:
        start, finish = prices[1]
        # Reserve half the equity for each leg even when spot and perp differ.
        basis = np.maximum(fill, start)
        trade_price = start + fill
        exit_price = finish + end
        price_change = (finish - start) - price_change
        funding = -funding
    basis = np.where(active, basis, 1.0)
    trade_price = np.where(traded, trade_price, 0.0)
    price_change = np.where(active, price_change, 0.0)
    funding = np.where(active, funding, 0.0)
    streams = {key: np.empty((days, paths)) for key in (
        "gross_price_return", "funding_return", "cost_return", "net_return", "turnover",
    )}
    equity = np.empty((days + 1, paths))
    equity[0] = 1.0
    previous = np.zeros((paths, assets))
    if spot is not None:
        streams["spot_quantity"] = np.empty_like(weights)
    for t in range(days):
        capital = equity[t]
        quantity = previous if buy_hold and t else capital[:, None] * weights[t] / basis[t]
        if spot is not None:
            streams["spot_quantity"][t] = quantity
        notional = (np.abs(quantity - previous) * trade_price[t]).sum(axis=1)
        if charge_final_exit and t == days - 1:
            notional += (np.abs(quantity) * np.where(active[t], exit_price[t], 0.0)).sum(axis=1)
        price_pnl = (quantity * price_change[t]).sum(axis=1)
        funding_pnl = -(quantity * funding[t]).sum(axis=1)
        delta = price_pnl + funding_pnl - fee * notional
        equity[t + 1] = capital + delta
        if not np.isfinite(equity[t + 1]).all() or (equity[t + 1] <= 0).any():
            raise ValueError(f"bankrupt or nonfinite portfolio on day {t}")
        streams["gross_price_return"][t] = price_pnl / capital
        streams["funding_return"][t] = funding_pnl / capital
        streams["cost_return"][t] = -fee * notional / capital
        streams["net_return"][t] = delta / capital
        streams["turnover"][t] = notional / capital
        previous = quantity
    streams["equity"] = equity
    return streams


def _single_path(streams):
    return {key: values[:, 0] for key, values in streams.items()}


def simulate_perp_portfolio(target_weights, perp_fill_open, perp_next_fill_open,
                            funding_cash_per_unit, cost_bps=7.0, charge_final_exit=True):
    """Return signed daily attribution and T+1 equity levels including initial capital."""
    return _single_path(_ledger(_matrix(target_weights)[:, None, :], perp_fill_open,
                                perp_next_fill_open, funding_cash_per_unit, cost_bps, charge_final_exit))


def simulate_spot_perp_carry(score_carry, spot_fill_open, spot_next_fill_open, perp_fill_open,
                             perp_next_fill_open, funding_cash_per_unit, cost_bps=7.0, *,
                             valid=None, ema_half_life=3.0, charge_final_exit=True):
    """Enter above four one-way fees in trailing funding EMA; exit at two or below."""
    scores = _matrix(score_carry)
    valid = np.isfinite(scores) if valid is None else np.asarray(valid, dtype=bool)
    if valid.shape != scores.shape or not np.isfinite(scores[valid]).all():
        raise ValueError("expected finite trailing funding on valid assets")
    rate, fee = _ema_rate(ema_half_life), _fee(cost_bps)
    ema = np.full(scores.shape[1], np.nan)
    held = np.zeros(scores.shape[1], dtype=bool)
    weights = np.zeros_like(scores)
    for t in range(len(scores)):
        ema = _ema_step(ema, scores[t], valid[t], rate)
        held = ema > np.where(held, 2 * fee, 4 * fee)
        if held.any():
            weights[t, held] = 0.5 / held.sum()
    return _single_path(_ledger(weights[:, None, :], perp_fill_open, perp_next_fill_open,
                                funding_cash_per_unit, cost_bps, charge_final_exit,
                                spot=(spot_fill_open, spot_next_fill_open)))


def _sharpe(returns):
    mean = returns.mean(axis=0)
    vol = returns.std(axis=0, ddof=1)
    return np.divide(math.sqrt(365) * mean, vol, out=np.zeros_like(mean), where=vol > 0)


def _metrics(path, btc):
    net, equity = path["net_return"], path["equity"]
    centered = btc - btc.mean()
    variance = centered @ centered
    price = path["gross_price_return"]
    funding = path["funding_return"]
    price_pnl = float(price @ equity[:-1])
    funding_pnl = float(funding @ equity[:-1])
    gross = price_pnl + funding_pnl
    return {
        "net_sharpe": float(_sharpe(net)), "gross_sharpe": float(_sharpe(price + funding)),
        "mean_daily_net_return": float(net.mean()), "cagr": float(equity[-1] ** (365 / len(net)) - 1),
        "ann_vol": float(net.std(ddof=1) * math.sqrt(365)),
        "max_drawdown": float((1 - equity / np.maximum.accumulate(equity)).max()),
        "avg_daily_turnover": float(path["turnover"].mean()),
        "beta_btc": float(centered @ (net - net.mean()) / variance) if variance else None,
        "price_pnl_share": price_pnl / gross if gross else None,
        "funding_pnl_share": funding_pnl / gross if gross else None,
        "cost_drag_ann": float(-365 * path["cost_return"].mean()),
    }


def _split(alpha, indices):
    keys = ("rv22", "valid", "perp_fill_open", "perp_next_fill_open", "funding_cash_per_unit")
    return {key: alpha[key][indices] for key in keys}


def _prices(split):
    return split["perp_fill_open"], split["perp_next_fill_open"], split["funding_cash_per_unit"]


def _training_data(alpha, indices):
    valid = alpha["valid"][indices]
    returns = alpha["total_return_24h"][indices]
    counts = valid.sum(axis=1)
    if not counts.any() or not np.isfinite(returns[valid]).all():
        raise ValueError("training requires finite valid returns")
    means = np.divide(np.where(valid, returns, 0.0).sum(axis=1), counts,
                      out=np.zeros(len(indices)), where=counts > 0)
    target = (returns - means[:, None])[valid]
    features = {}
    for key, width in (("all_features", 14), ("ohlc_signal_features", 3)):
        x = alpha[key][indices][valid]
        if x.shape != (len(target), width) or not np.isfinite(x).all():
            raise ValueError(f"invalid training matrix: {key}")
        features[key] = x
    return features, target


def _ridge(x, y, penalty):
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def _ridge_scores(alpha, fit, refit, val, key):
    indices = alpha["split_indices"]
    x_val = alpha[key][indices["val"]]
    utilities = {}
    for penalty in (1.0, 10.0, 100.0):
        predictions = x_val @ _ridge(fit[0][key], fit[1], penalty)
        weights = construct_hysteresis_weights(predictions, val["rv22"], val["valid"])
        path = simulate_perp_portfolio(weights, *_prices(val), cost_bps=7.0)
        utilities[penalty] = float(_sharpe(path["net_return"]))
    selected = max(utilities, key=lambda p: (utilities[p], p))
    beta = _ridge(refit[0][key], refit[1], selected)
    return alpha[key][indices["audit"]] @ beta, {
        "alpha": selected, "net_sharpe_7bp": {str(int(k)): v for k, v in utilities.items()},
    }


def _mlp_scores(refit, features, device, steps, batch_size):
    x = torch.as_tensor(refit[0]["all_features"], dtype=torch.float32, device=device)
    y = torch.as_tensor(refit[1], dtype=torch.float32, device=device)
    audit = torch.as_tensor(features, dtype=torch.float32, device=device)
    scores = np.zeros(features.shape[:2])
    with torch.random.fork_rng(devices=[]):
        for seed in _SEEDS:
            torch.random.default_generator.manual_seed(seed)
            model = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 16),
                                  nn.SiLU(), nn.Linear(16, 1)).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
            batches = torch.randint(len(x), (steps, batch_size)).to(device)
            for rows in batches:
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.mse_loss(model(x[rows]).squeeze(-1), y[rows])
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                scores += model(audit).squeeze(-1).cpu().numpy()
    return scores / len(_SEEDS)


def _shuffle_test(scores, audit, observed, permutations, seed):
    rng = np.random.default_rng(seed)
    identities = np.stack([rng.permutation(scores.shape[1]) for _ in range(permutations)])
    exceedances = 0
    for start in range(0, permutations, 256):
        weights = _weight_paths(scores, audit["rv22"], audit["valid"], identities[start:start + 256])
        paths = _ledger(weights, *_prices(audit), cost_bps=7.0)
        exceedances += int((_sharpe(paths["net_return"]) >= observed).sum())
    return {"permutations": permutations, "seed": seed, "exceedances": exceedances,
            "p_value": (1 + exceedances) / (1 + permutations)}


def _contrasts(daily, resamples, seed):
    candidate = daily[_PRIMARY]
    excess = np.column_stack([candidate - daily[name] for name in _COMPARATORS])
    draws = _circular_means(excess, 28, resamples, seed)
    intervals = np.quantile(draws, [0.025, 0.975], axis=0)
    return {name: {
        "mean_excess": float(excess[:, i].mean()),
        "dm": diebold_mariano_nw(-candidate, -daily[name], lag=14),
        "bootstrap_interval": intervals[:, i].tolist(),
    } for i, name in enumerate(_COMPARATORS)}


def evaluate_alpha_gate(report, *, adjusted_pvalues=None):
    """Apply the supplied joint Holm family, or the three alpha contrasts in isolation."""
    result = {"clauses": {}, "selection_claim": False, "promotion_authorized": False}
    for key, decision in (("coverage_gate_passed", "INCONCLUSIVE_DATA"),
                          ("exact_mark_accounting", "INCONCLUSIVE_MARK_ACCOUNTING"),
                          ("leakage_checks_passed", "INCONCLUSIVE_CONTROL")):
        if not report[key]:
            return {**result, "decision": decision}
    if adjusted_pvalues is None:
        adjusted_pvalues = holm_bonferroni(report["primary_raw_pvalues"])
    primary = report["metrics"][_PRIMARY]
    base = primary["7"]
    beta = base["beta_btc"]
    clauses = {
        "sharpe": base["net_sharpe"] >= 1.0,
        "turnover": base["avg_daily_turnover"] <= 0.50,
        "btc_beta": beta is not None and abs(beta) <= 0.10,
        "cost_stress": primary["10"]["mean_daily_net_return"] > 0.0,
        "identity_shuffle": report["identity_shuffle_p"] < 0.05,
    }
    holm = {}
    for name in _COMPARATORS:
        value = adjusted_pvalues[("alpha", name)]
        p = float(value["adjusted_p"] if isinstance(value, dict) else value)
        holm[name] = p
        contrast = report["contrasts"][name]
        clauses[f"excess_vs_{name}"] = (0 <= p <= 0.05 and contrast["mean_excess"] > 0
                                         and contrast["bootstrap_interval"][0] > 0)
    return {**result, "decision": "PASS" if all(clauses.values()) else "NO-GO",
            "clauses": clauses, "adjusted_pvalues": holm}


def _purged(alpha):
    splits = alpha["split_indices"]
    decision, fill, end = (alpha[key] for key in ("decision_at", "fill_at", "next_fill_at"))
    for key in ("fit", "val", "pre_audit", "audit"):
        indices = splits[key]
        if (not len(indices) or np.any(np.diff(indices) <= 0) or indices[0] < 0
                or indices[-1] >= len(decision) or np.any(decision[indices] >= fill[indices])
                or np.any(fill[indices] >= end[indices])):
            return False
    fit, val, pre, audit = (splits[key] for key in ("fit", "val", "pre_audit", "audit"))
    return bool(np.all(np.diff(decision) > 0) and np.isin(fit, pre).all() and np.isin(val, pre).all()
                and end[fit].max() < decision[val[0]] and end[pre].max() < decision[audit[0]]
                and np.array_equal(end[audit[:-1]], fill[audit[1:]]))


def run_e4_alpha(alpha, *, device="cpu", steps=192, batch_size=256, bootstrap_resamples=10000,
                 shuffle_permutations=999, seed=651, leakage_checks_passed=True):
    """Fit and validate before the audit, then evaluate the frozen E4 alpha family."""
    splits = alpha["split_indices"]
    indices = splits["audit"]
    coverage = bool(alpha["coverage_gate_passed"] and len(indices) >= 28 and len(splits["val"]) >= 2)
    exact = bool(alpha["exact_mark_accounting"])
    controls = bool(leakage_checks_passed and alpha.get("leakage_checks_passed", True))
    if coverage and exact:
        controls = controls and _purged(alpha)
    report = {
        "coverage_gate_passed": coverage, "exact_mark_accounting": exact,
        "leakage_checks_passed": controls, "primary_candidate": _PRIMARY,
        "metrics": {}, "val_selection": {}, "daily_returns": {}, "primary_raw_pvalues": {},
        "selection_claim": False, "promotion_authorized": False,
    }
    if not (coverage and exact and controls):
        report["gate"] = evaluate_alpha_gate(report)
        return report
    if min(steps, batch_size, shuffle_permutations) < 1 or bootstrap_resamples < 2:
        raise ValueError("expected positive training and shuffle counts and at least two bootstrap draws")
    fit = _training_data(alpha, splits["fit"])
    refit = _training_data(alpha, splits["pre_audit"])
    val = _split(alpha, splits["val"])
    audit = _split(alpha, indices)
    valid = audit["valid"]
    scores = {}
    for model, key in ((_PRIMARY, "all_features"), (_OHLC, "ohlc_signal_features")):
        scores[model], report["val_selection"][model] = _ridge_scores(alpha, fit, refit, val, key)
    scores[_NAIVE] = alpha["naive_carry_score"][indices]
    scores["xsec_perp_mlp_non_ohlc"] = _mlp_scores(
        refit, alpha["all_features"][indices], device, steps, batch_size,
    )
    weights = {name: construct_hysteresis_weights(raw, audit["rv22"], valid)
               for name, raw in scores.items()}
    delayed = np.full(valid.shape, np.nan)
    delayed[7:] = np.where(valid[:-7], scores[_PRIMARY][:-7], np.nan)
    weights["delayed_7d_diagnostic"] = construct_hysteresis_weights(
        delayed, audit["rv22"], valid & np.isfinite(delayed),
    )
    weights["cash"] = np.zeros(valid.shape)
    counts = valid.sum(axis=1, keepdims=True)
    weights["equal_weight_long"] = np.divide(valid, counts, out=np.zeros(valid.shape), where=counts > 0)
    report["target_weights"] = weights
    btc = np.zeros(valid.shape)
    btc[:, alpha["instruments"].index("BTCUSDT")] = 1
    trailing = alpha["non_ohlc_features"][indices, :, alpha["feature_names"].index("funding_24h")]
    spot = alpha["spot_fill_open"][indices], alpha["spot_next_fill_open"][indices]
    prices = _prices(audit)
    for cost in _COSTS:
        paths = {name: simulate_perp_portfolio(w, *prices, cost_bps=cost) for name, w in weights.items()}
        paths["btc_buy_hold"] = _single_path(_ledger(btc[:, None, :], *prices, cost, buy_hold=True))
        paths["spot_perp_carry_secondary"] = simulate_spot_perp_carry(
            trailing, *spot, *prices, cost_bps=cost, valid=valid,
        )
        for name, path in paths.items():
            report["metrics"].setdefault(name, {})[str(int(cost))] = _metrics(
                path, paths["btc_buy_hold"]["net_return"],
            )
            if cost == 7.0:
                report["daily_returns"][name] = path["net_return"]
    placebo = _shuffle_test(scores[_PRIMARY], audit, report["metrics"][_PRIMARY]["7"]["net_sharpe"],
                            shuffle_permutations, seed)
    report["identity_shuffle_placebo"] = placebo
    report["identity_shuffle_p"] = placebo["p_value"]
    report["bootstrap"] = {"block_length": 28, "resamples": bootstrap_resamples, "seed": seed}
    report["contrasts"] = _contrasts(report["daily_returns"], bootstrap_resamples, seed)
    report["primary_raw_pvalues"] = {
        ("alpha", name): contrast["dm"]["p_value_one_sided"]
        for name, contrast in report["contrasts"].items()
    }
    report["gate"] = evaluate_alpha_gate(report)
    return report
