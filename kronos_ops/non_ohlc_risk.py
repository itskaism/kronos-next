"""Frozen E4 risk comparison: does contemporaneous microstructure improve next-session RV?"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn

from .fx_evidence import _integer, diebold_mariano_nw, holm_bonferroni, model_confidence_set, qlike_losses
from .intraday_rv_baselines import (
    _design, _features, _level, _nonlinear_inputs, _per_instrument_wls_weights, _positive,
    fit_garch, fit_log_har, fit_predict_hist_gbdt_qlike_sf, forecast_garch, predict_expanding_per_asset_har,
)
from .intraday_rv_evidence import _grid, _summarize, aggregate_panel_by_date, simultaneous_block_bootstrap
from .residual_volatility import qlike_loss


_DOMAINS = ("gold", "crypto")
_FRONTIER = ("cjq_ols_smear", "cjq_wls_smear", "expanding_log_har", "realized_garch",
             "ridge_cjq_ohlc", "hist_gbdt_ohlc", "mlp_ohlc")
_PRIMARY = "ridge_cjq_micro"
_SHUFFLED = "ridge_cjq_micro_shuffled"
_PAIRED = {"hist_gbdt_micro": "hist_gbdt_ohlc", "mlp_micro": "mlp_ohlc"}
_FEATURES = {"ohlc": "har_cjq_features", "micro": "full_features"}
_ALPHAS = (1.0, 10.0, 100.0)
_SEEDS = (76, 651, 2025)


def _standardize(x, test, *, keep_width=False):
    if not len(x) or x.shape[1] != test.shape[1]:
        raise ValueError("expected nonempty training rows and matching feature dimensions")
    mean, std = x.mean(axis=0), x.std(axis=0)
    keep = (std > 0) & (np.ptp(x, axis=0) > 0)

    def transform(values):
        z = (values[:, keep] - mean[keep]) / std[keep]
        if not keep_width or keep.all():
            return z
        result = np.zeros_like(values)
        result[:, keep] = z
        return result

    return transform(x), transform(test)


def fit_predict_ridge_sf(train_x, train_y, train_a22, test_x, test_a22, *, alpha=1.0):
    """Log-ratio ridge with a sum-of-squares penalty and in-fit Duan smearing."""
    x, ratio, test, scale = _nonlinear_inputs(train_x, train_y, train_a22, test_x, test_a22)
    x, test = _standardize(x, test)
    design = _design(x)
    y = np.log(ratio)
    gram = design.T @ design
    slopes = np.arange(1, len(gram))
    gram[slopes, slopes] += _positive(alpha, "ridge penalty")
    beta = np.linalg.solve(gram, design.T @ y)
    smear = _level(y - design @ beta).mean()
    return _level(_design(test) @ beta, scale, smear)


class ResidualMlp32x16(nn.Module):
    """Bounded multiplicative correction initialized at the supplied HAR anchor."""

    def __init__(self, d_in):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(d_in, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        self.head = nn.Linear(16, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, anchor):
        raw = self.head(self.hidden(features)).squeeze(-1)
        if raw.shape != anchor.shape:
            raise ValueError("expected one anchor per feature row")
        return anchor * torch.exp(2.0 * torch.tanh(raw))


def _balanced_batches(instruments, steps, batch_size, seed):
    rng = np.random.default_rng(seed)
    groups = np.unique(instruments)
    rows = np.empty(steps * batch_size, dtype=np.int64)
    for j, symbol in enumerate(groups):
        slots = rows[j::len(groups)]
        slots[:] = rng.choice(np.flatnonzero(instruments == symbol), size=slots.size)
    return rows.reshape(steps, batch_size)


def _mlp_pair(train, test, train_anchor, test_anchor, *, steps, batch_size, device):
    x, ratio, held, scale = _nonlinear_inputs(train["full_features"], train["target_rv"], train["a22"],
                                              test["full_features"], test["a22"])
    x, held = _standardize(x, held, keep_width=True)
    width = train["har_cjq_features"].shape[1]
    y, anchor, base, x, held = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in
                                (ratio, train_anchor / train["a22"], test_anchor / scale, x, held))
    masked_x, masked_held = x.clone(), held.clone()
    masked_x[:, width:] = 0
    masked_held[:, width:] = 0
    means = {key: np.zeros(len(scale)) for key in ("mlp_ohlc", "mlp_micro")}
    for seed in _SEEDS:
        batches = torch.as_tensor(_balanced_batches(train["instrument"], steps, batch_size, seed), device=device)
        for name, inputs, evaluation in (("mlp_ohlc", masked_x, masked_held), ("mlp_micro", x, held)):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                model = ResidualMlp32x16(x.shape[1]).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
            for rows in batches:
                optimizer.zero_grad(set_to_none=True)
                loss = qlike_loss(y[rows], model(inputs[rows], anchor[rows]))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                means[name] += model(evaluation, base).cpu().numpy()
    return {name: _positive(total / len(_SEEDS) * scale, name) for name, total in means.items()}


def fit_predict_tail_logistic_ridge(train_x, train_y, test_x, *, alpha=1.0, return_logits=False):
    """Fit binary events with an unpenalized intercept; retain logits for stable scoring."""
    x, test = _standardize(_features(train_x), _features(test_x))
    y = np.asarray(train_y, dtype=np.float64)
    if y.shape != (len(x),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("tail logistic ridge requires both binary classes")
    penalty = float(_positive(alpha, "logistic ridge penalty")) / len(x)
    features, labels = torch.from_numpy(x), torch.from_numpy(y)
    beta = torch.zeros(x.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([beta], max_iter=150, tolerance_grad=1e-9, tolerance_change=1e-13,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad(set_to_none=True)
        logits = features @ beta[1:] + beta[0]
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels) + 0.5 * penalty * beta[1:].square().sum()
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(beta.grad).all():
            raise FloatingPointError("nonfinite tail likelihood or gradient")
        return loss

    optimizer.step(closure)
    closure()
    if beta.grad.norm() > 1e-5:
        raise ValueError("tail logistic ridge did not converge")
    with torch.no_grad():
        logits = torch.from_numpy(test) @ beta[1:] + beta[0]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite tail prediction")
        return logits.numpy() if return_logits else logits.sigmoid().numpy()


def _tail_losses(logits, events):
    return {"brier": np.square(torch.from_numpy(logits).sigmoid().numpy() - events),
            "log_loss": np.logaddexp(0.0, np.where(events, -logits, logits))}


def _tail_report(splits, val_grid, audit_grid):
    fit, val, prior, audit = (splits[k] for k in ("fit", "val", "pre_audit", "audit"))
    for split in (fit, val, prior, audit):
        jump = split["target_jump_ratio"]
        if not np.isfinite(jump).all() or (jump < 0).any():
            raise ValueError("expected finite nonnegative jump ratios")
    fit_q, prior_q = (float(np.quantile(s["target_jump_ratio"], 0.95)) for s in (fit, prior))
    fit_y, val_y = (s["target_jump_ratio"] > fit_q for s in (fit, val))
    prior_y, audit_y = (s["target_jump_ratio"] > prior_q for s in (prior, audit))
    report = {"q95_fit": fit_q, "q95_pre_audit": prior_q, "audit_events": int(audit_y.sum()), "models": {}}
    if not fit_y.any() or not prior_y.any():
        return {**report, "status": "insufficient_training_events"}
    series = {}
    for arm, key in _FEATURES.items():
        name = f"tail_{arm}"
        scores = {}
        for alpha in _ALPHAS:
            logits = fit_predict_tail_logistic_ridge(fit[key], fit_y, val[key], alpha=alpha, return_logits=True)
            scores[alpha] = _summarize(val_grid, _tail_losses(logits, val_y)["log_loss"])[0]
        selected = min(scores, key=scores.get)
        logits = fit_predict_tail_logistic_ridge(prior[key], prior_y, audit[key], alpha=selected, return_logits=True)
        metrics = report["models"][name] = {"selected_alpha": selected, "val_log_loss_by_alpha": scores}
        series[name] = {}
        for metric, losses in _tail_losses(logits, audit_y).items():
            metrics[metric], series[name][metric] = _summarize(audit_grid, losses)
    contrasts = {metric: {"dm": diebold_mariano_nw(series["tail_micro"][metric], series["tail_ohlc"][metric], lag=43)}
                 for metric in ("brier", "log_loss")}
    return {**report, "status": "ok", "contrasts": contrasts}


def _ridge_validation(fit, val, grid):
    predictions, selection = {}, {}
    for arm, key in _FEATURES.items():
        name = f"ridge_cjq_{arm}"
        scores = {}
        for alpha in _ALPHAS:
            forecast = fit_predict_ridge_sf(fit[key], fit["target_rv"], fit["a22"], val[key], val["a22"], alpha=alpha)
            scores[alpha] = _summarize(grid, qlike_losses(val["target_rv"], forecast))[0]
            if alpha == min(scores, key=scores.get):
                predictions[name] = forecast
        selection[name] = {"selected_alpha": min(scores, key=scores.get), "val_qlike_by_alpha": scores}
    return predictions, selection


def _ridge_audit(prior, audit, selection, seed):
    predictions = {}
    for arm, key in _FEATURES.items():
        name = f"ridge_cjq_{arm}"
        predictions[name] = fit_predict_ridge_sf(prior[key], prior["target_rv"], prior["a22"], audit[key], audit["a22"],
                                                  alpha=selection[name]["selected_alpha"])
    rng = np.random.default_rng(seed)
    shuffled = prior["full_features"].copy()
    for symbol in np.unique(prior["instrument"]):
        rows = np.flatnonzero(prior["instrument"] == symbol)
        shuffled[rows, prior["har_cjq_features"].shape[1]:] = prior["micro_features"][rng.permutation(rows)]
    predictions[_SHUFFLED] = fit_predict_ridge_sf(shuffled, prior["target_rv"], prior["a22"], audit["full_features"],
                                                   audit["a22"], alpha=selection[_PRIMARY]["selected_alpha"])
    return predictions


def _garch(train, test, sessions):
    start = int(train["origin_date"].min())
    cutoff = int(train["label_end"].max())
    predictions = np.empty(len(test["instrument"]), dtype=np.float64)
    diagnostics = {}
    for symbol in np.unique(test["instrument"]):
        history = sessions[symbol]
        grid = {**history, "valid": history["valid"] & (history["date_epoch"] >= start)}
        report = diagnostics[str(symbol)] = fit_garch(grid, cutoff, model="realized_garch")
        if not report["converged"]:
            continue
        rows = test["instrument"] == symbol
        indices = test["session_index"][rows]
        try:
            predictions[rows] = forecast_garch(grid, report["params"], horizons=(1,))[1][indices]
        except (ValueError, FloatingPointError) as exc:
            report.update(converged=False, error=str(exc))
    return predictions if all(d["converged"] for d in diagnostics.values()) else None, diagnostics


def _forecast_panel(train, test, ridge, garch, *, neural_start, device, steps, batch_size):
    predictions = {**ridge, "realized_garch": garch,
                   "expanding_log_har": predict_expanding_per_asset_har(train, test)}
    wls = _per_instrument_wls_weights(train["instrument"], train["session_index"], half_life=756.0)
    design = _design(test["har_cjq_features"])
    for name, weights in (("cjq_wls_smear", wls), ("cjq_ols_smear", None)):
        beta, smear = fit_log_har(train["har_cjq_features"], train["target_rv"], scale_a22=train["a22"], weights=weights)
        predictions[name] = _level(design @ beta, test["a22"], smear)
    rows = train["origin_date"] >= neural_start
    neural = {k: train[k][rows] for k in ("instrument", "har_cjq_features", "full_features", "target_rv", "a22")}
    anchor = _level(_design(neural["har_cjq_features"]) @ beta, neural["a22"], smear)
    predictions.update(_mlp_pair(neural, test, anchor, predictions["cjq_ols_smear"],
                                 device=device, steps=steps, batch_size=batch_size))
    for arm, key in _FEATURES.items():
        predictions[f"hist_gbdt_{arm}"] = fit_predict_hist_gbdt_qlike_sf(
            train[key], train["target_rv"], train["a22"], test[key], test["a22"])
    return aggregate_panel_by_date(test["instrument"], test["asset_class"], test["origin_date"],
                                   test["target_rv"], test["a22"], predictions)


def _leakage_checks(panel):
    splits = panel["splits"]
    if not panel.get("leakage_checks_passed", True):
        return False
    for split in splits.values():
        if (not len(split["label_end"]) or np.any(split["label_end"] <= split["origin_close"])
                or split["label_end"].max() > 1767225599):
            return False
        width = split["har_cjq_features"].shape[1]
        if (not np.array_equal(split["full_features"][:, :width], split["har_cjq_features"])
                or not np.array_equal(split["full_features"][:, width:], split["micro_features"])):
            return False
        for symbol in np.unique(split["instrument"]):
            grid = panel["sessions"][symbol]
            rows = split["instrument"] == symbol
            idx = split["session_index"][rows]
            if ((idx < 0).any() or (idx >= len(grid["valid"])).any() or not grid["valid"][idx].all()
                    or not np.array_equal(grid["close_at"][idx], split["origin_close"][rows])):
                return False
    return all(splits[fit]["label_end"].max() <= splits[test]["origin_close"].min()
               for fit, test in (("fit", "val"), ("neural_fit", "val"), ("val", "audit"), ("pre_audit", "audit")))


def _contrasts(panels, candidate, comparators, resamples, seed):
    family = simultaneous_block_bootstrap(panels, candidate, dict.fromkeys(_DOMAINS, comparators),
                                          block_length=44, sensitivity_blocks=(22, 66), resamples=resamples, seed=seed)
    for domain, tests in family["contrasts"].items():
        series = panels[domain]["series"]
        for alias, canonical in family["deduplicated_aliases"][domain].items():
            tests[alias] = tests[canonical].copy()
        for name, test in tests.items():
            test["dm"] = diebold_mariano_nw(series[candidate]["qlike"], series[name]["qlike"], lag=43)
    return family["contrasts"]


def _inference(report, panels, bootstrap_resamples, mcs_resamples, seed):
    primary = _contrasts(panels, _PRIMARY, _FRONTIER, bootstrap_resamples, seed)
    shuffled = _contrasts(panels, _SHUFFLED, _FRONTIER, bootstrap_resamples, seed)
    paired = {name: _contrasts(panels, name, (comp,), bootstrap_resamples, seed) for name, comp in _PAIRED.items()}
    placebo_holm = holm_bonferroni({(d, comp): test["dm"]["p_value_one_sided"]
                                    for d, group in shuffled.items() for comp, test in group.items()})
    tail_p = {}
    for domain, data in report["domains"].items():
        panel = panels[domain]
        data["means"] = panel["means"]
        data["forecasts"] = panel["forecasts"]
        data["n_dates"] = len(panel["dates"])
        data["observations"] = dict(zip(panel["instruments"].tolist(), panel["counts"].tolist()))
        data["primary_contrasts"] = primary[domain]
        data["shuffled_contrasts"] = shuffled[domain]
        data["paired_contrasts"] = {name: {"comparator": comp, **paired[name][domain][comp]}
                                    for name, comp in _PAIRED.items()}
        for comp in _FRONTIER:
            report["primary_raw_pvalues"][f"risk:{domain}", comp] = primary[domain][comp]["dm"]["p_value_one_sided"]
            shuffled[domain][comp]["holm"] = placebo_holm[domain, comp]
        data["mcs"] = model_confidence_set({k: v["qlike"] for k, v in panel["series"].items() if k != _SHUFFLED},
                                           alpha=0.10, block_length=44, resamples=mcs_resamples, seed=seed)
        for metric, test in data["tail"].get("contrasts", {}).items():
            tail_p[domain, metric] = test["dm"]["p_value_one_sided"]
    if len(tail_p) == 4:
        for (domain, metric), holm in holm_bonferroni(tail_p).items():
            report["domains"][domain]["tail"]["contrasts"][metric]["holm"] = holm


def _significant(test, adjusted):
    return (0 <= adjusted <= 0.05 and test["simultaneous_interval"][1] < 0
            and all(test["sensitivity"][b]["simultaneous_interval"][1] < 0 for b in ("22", "66")))


def evaluate_risk_gate(report, *, adjusted_pvalues=None):
    """Re-evaluate the frozen gate with risk-only or joint risk/alpha Holm p-values."""
    integrity = {key: report[key] for key in ("coverage_gate_passed", "all_garch_converged", "leakage_checks_passed")}
    result = {**report, "selection_claim": False, "promotion_authorized": False, "clauses": {},
              "integrity": integrity, "primary_adjusted_pvalues": {}}
    if not integrity["coverage_gate_passed"]:
        return {**result, "decision": "INCONCLUSIVE_DATA"}
    if integrity["all_garch_converged"] is False:
        return {**result, "decision": "INCONCLUSIVE_BASELINE"}
    if not integrity["leakage_checks_passed"]:
        return {**result, "decision": "INCONCLUSIVE_CONTROL"}
    if not integrity["all_garch_converged"]:
        return {**result, "decision": "INCONCLUSIVE_BASELINE"}
    if adjusted_pvalues is None:
        adjusted_pvalues = holm_bonferroni(report["primary_raw_pvalues"])
    for domain in _DOMAINS:
        data = report["domains"][domain]
        scores = {name: stats["qlike"] for name, stats in data["means"].items()}
        limit = 0.98 * min(scores[name] for name in _FRONTIER)
        adjusted = {}
        for comp in _FRONTIER:
            value = adjusted_pvalues[f"risk:{domain}", comp]
            adjusted[comp] = value["adjusted_p"] if isinstance(value, Mapping) else value
        placebo = scores[_SHUFFLED] <= limit and all(
            _significant(data["shuffled_contrasts"][comp], data["shuffled_contrasts"][comp]["holm"]["adjusted_p"])
            for comp in _FRONTIER)
        result["clauses"][domain] = {
            "improvement_2pct": scores[_PRIMARY] <= limit,
            "simultaneous_ci_and_dm": all(_significant(data["primary_contrasts"][c], adjusted[c]) for c in _FRONTIER),
            "survives_mcs90": _PRIMARY in data["mcs"]["included"], "shuffled_control_failed": not placebo,
        }
        result["primary_adjusted_pvalues"][domain] = adjusted
    passed = all(all(clauses.values()) for clauses in result["clauses"].values())
    return {**result, "decision": "PASS" if passed else "NO-GO"}


def run_e4_risk(risk_panel, *, device="cpu", steps=192, batch_size=256, bootstrap_resamples=10000,
                mcs_resamples=5000, seed=651, global_holm_p=None, leakage_checks_passed=True):
    """Fit each asset class separately and reserve the audit exclusively for evaluation."""
    steps = _integer(steps, 1, "steps")
    batch_size = _integer(batch_size, 1, "batch_size")
    report = {"primary_candidate": _PRIMARY, "mandatory_frontier": list(_FRONTIER), "primary_raw_pvalues": {},
              "coverage_gate_passed": all(risk_panel[d]["coverage_gate_passed"] for d in _DOMAINS),
              "all_garch_converged": None, "leakage_checks_passed": None,
              "domains": {d: {"coverage": risk_panel[d]["coverage"]} for d in _DOMAINS},
              "settings": {"steps": steps, "batch_size": batch_size, "seeds": list(_SEEDS), "seed": seed,
                           "bootstrap_resamples": bootstrap_resamples, "mcs_resamples": mcs_resamples,
                           "block_length": 44, "sensitivity_blocks": [22, 66], "lag": 43}}
    if not report["coverage_gate_passed"]:
        return evaluate_risk_gate(report)
    report["leakage_checks_passed"] = leakage_checks_passed and all(_leakage_checks(risk_panel[d]) for d in _DOMAINS)
    if not report["leakage_checks_passed"]:
        return evaluate_risk_gate(report)
    garch = {}
    for domain, data in report["domains"].items():
        splits = risk_panel[domain]["splits"]
        data["garch"] = {}
        for train, test in (("fit", "val"), ("pre_audit", "audit")):
            garch[domain, test], data["garch"][test] = _garch(splits[train], splits[test], risk_panel[domain]["sessions"])
    report["all_garch_converged"] = all(values is not None for values in garch.values())
    if not report["all_garch_converged"]:
        return evaluate_risk_gate(report)
    panels = {}
    for domain, data in report["domains"].items():
        splits = risk_panel[domain]["splits"]
        fit, val, prior, audit = (splits[k] for k in ("fit", "val", "pre_audit", "audit"))
        grid = _grid(val["instrument"], val["asset_class"], val["origin_date"])
        ridge, selection = _ridge_validation(fit, val, grid)
        data["ridge_selection"] = selection
        settings = {"steps": steps, "batch_size": batch_size, "device": device,
                    "neural_start": splits["neural_fit"]["origin_date"].min()}
        data["val_means"] = _forecast_panel(fit, val, ridge, garch[domain, "val"], **settings)["means"]
        panels[domain] = _forecast_panel(prior, audit, _ridge_audit(prior, audit, selection, seed),
                                         garch[domain, "audit"], **settings)
        data["tail"] = _tail_report(splits, grid, panels[domain])
    _inference(report, panels, bootstrap_resamples, mcs_resamples, seed)
    return evaluate_risk_gate(report, adjusted_pvalues=global_holm_p)
