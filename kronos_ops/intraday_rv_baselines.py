"""Frozen pooled variance forecasts and separately fitted per-asset challengers."""
from __future__ import annotations

import numpy as np
import torch


_ADAPTATION = {
    "val": "adapt_dev",
    "audit_in_universe": "adapt_dev_pre_audit",
    "audit_unseen_instruments": "adapt_unseen_instruments",
    "audit_unseen_class": "adapt_unseen_class",
    "audit_crypto_native": "adapt_crypto_native",
}
_GARCH_MODELS = ("garch", "gjr_garch", "realized_garch")
_HAR_FAMILIES = (
    ("har", "har_std_features", False),
    ("sf_har", "har_sf_features", True),
    ("sf_har_rsv_cj", "har_cj_features", True),
    ("sf_har_rsv_cj_q", "har_cjq_features", True),
)
_FIT_ERRORS = (ValueError, FloatingPointError, np.linalg.LinAlgError)


def _positive(values, name, n=None):
    values = np.asarray(values, dtype=np.float64)
    if ((n is not None and values.shape != (n,)) or not np.isfinite(values).all()
            or (values <= 0).any()):
        raise ValueError(f"{name} requires aligned positive finite values")
    return values


def _features(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("expected a finite [rows, features] matrix")
    return x


def _design(x):
    return np.column_stack((np.ones(len(x)), _features(x)))


def _target(y, a22, n):
    if not n:
        raise ValueError("empty fit sample")
    y = _positive(y, "target", n)
    if a22 is None:
        return y
    with np.errstate(over="raise", divide="raise"):
        return _positive(y / _positive(a22, "A22", n), "variance ratio", n)


def _level(log_prediction, scale=None, smear=1.0):
    with np.errstate(over="raise", invalid="raise"):
        forecast = np.exp(log_prediction) * smear
        if scale is not None:
            forecast *= _positive(scale, "A22", len(forecast))
    return _positive(forecast, "forecast")


def fit_log_har(x, y, *, weights=None, smearing=True, scale_a22=None):
    """Fit one horizon; a supplied scale changes the response to log(Y / A22)."""
    design = _design(x)
    u = np.log(_target(y, scale_a22, len(x)))
    lhs, rhs = design, u
    if weights is not None:
        weights = _positive(weights, "WLS weights", len(x))
        weights = weights / weights.max()
        root = np.sqrt(weights)
        lhs, rhs = design * root[:, None], u * root
    beta, _, rank, _ = np.linalg.lstsq(lhs, rhs, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("HAR design is rank deficient")
    smear = np.average(_level(u - design @ beta), weights=weights) if smearing else 1.0
    return beta, float(_positive(smear, "smearing factor"))


def _per_instrument_wls_weights(instruments, session_index, half_life=756.0):
    instruments = np.asarray(instruments)
    sessions = np.asarray(session_index, dtype=np.float64)
    if (sessions.shape != instruments.shape or sessions.ndim != 1
            or not np.isfinite(half_life) or half_life <= 0):
        raise ValueError("WLS needs aligned sessions and a positive finite half-life")
    weights = np.empty_like(sessions)
    for symbol in np.unique(instruments):
        rows = instruments == symbol
        times = sessions[rows]
        weights[rows] = np.exp2((times - times.max()) / half_life)
    return _positive(weights, "recency weights")


def _evaluation_splits(cohorts):
    return [s for s in cohorts if s == "val" or s.startswith("audit_")]


def compute_prequential_sf_har_anchors(cohorts_h):
    """Use only labels known before January 1 for each training year's anchor."""
    fit, train = cohorts_h["baseline_fit"], cohorts_h["train"]
    metadata = {}

    def estimate(name, rows):
        beta, smear = fit_log_har(fit["har_sf_features"][rows], fit["target_rv"][rows],
                                  scale_a22=fit["a22"][rows])
        labels = fit["label_end"][rows]
        metadata[name] = {"n_rows": len(labels), "max_label_end": int(labels.max()),
                          "beta": beta.tolist(), "smear_factor": smear}
        return beta, smear

    years = train["origin_date"].astype("datetime64[s]").astype("datetime64[Y]")
    anchors = {"train": np.empty(len(years), dtype=np.float64)}
    for year in np.unique(years):
        cutoff = year.astype("datetime64[s]").astype(np.int64)
        beta, smear = estimate(str(year), fit["label_end"] < cutoff)
        rows = years == year
        anchors["train"][rows] = _level(_design(train["har_sf_features"][rows]) @ beta,
                                         train["a22"][rows], smear)
    beta, smear = estimate("frozen", slice(None))
    for name in _evaluation_splits(cohorts_h):
        split = cohorts_h[name]
        anchors[name] = _level(_design(split["har_sf_features"]) @ beta, split["a22"], smear)
    return anchors, metadata


def _expanding_fit(x, y, counts, test_x, min_obs):
    if counts.min() < min_obs:
        raise ValueError("insufficient matured observations for expanding HAR")
    # Centering on the first information set keeps the log-level normal equations stable.
    center = x[:counts.min()].mean(axis=0)
    x, test_x = _design(x - center), _design(test_x - center)
    log_y = np.log(_positive(y, "expanding target", len(x)))
    gram = np.cumsum(x[:, :, None] * x[:, None, :], axis=0)[counts - 1]
    rhs = np.cumsum(x * log_y[:, None], axis=0)[counts - 1]
    eigen = np.linalg.eigvalsh(gram)
    if (eigen[:, 0] <= eigen[:, -1] * 1e-12).any():
        raise ValueError("expanding HAR is rank deficient or ill-conditioned")
    beta = np.linalg.solve(gram, rhs[..., None])[..., 0]
    raw = _level(np.einsum("ij,ij->i", test_x, beta))
    # Blocks bound memory while each row uses its own coefficients and mature prefix.
    for start in range(0, len(counts), 64):
        block = slice(start, start + 64)
        n = counts[block]
        end = n[-1]
        residuals = beta[block] @ x[:end].T
        np.subtract(log_y[:end], residuals, out=residuals)
        residuals[np.arange(end) >= n[:, None]] = -np.inf
        np.exp(residuals, out=residuals)
        raw[block] *= residuals.sum(axis=1) / n
    return _positive(raw, "expanding HAR forecast")


def predict_expanding_per_asset_har(adapt_split, eval_split, *, min_obs=60):
    """Update sufficient statistics in label maturity order, including same-close labels."""
    predictions = np.empty(len(eval_split["instrument"]), dtype=np.float64)
    for symbol in np.unique(eval_split["instrument"]):
        prior = adapt_split["instrument"] == symbol
        rows = np.flatnonzero(eval_split["instrument"] == symbol)
        rows = rows[np.argsort(eval_split["origin_close"][rows])]

        def combine(key):
            return np.concatenate((adapt_split[key][prior], eval_split[key][rows]))

        ends = combine("label_end")
        order = np.argsort(ends, kind="stable")
        counts = np.searchsorted(ends[order], eval_split["origin_close"][rows], side="right")
        matured = order[:counts[-1]]
        predictions[rows] = _expanding_fit(
            combine("har_std_features")[matured], combine("target_rv")[matured], counts,
            eval_split["har_std_features"][rows], min_obs,
        )
    return predictions


def _nonlinear_inputs(train_x, train_y, train_a22, test_x, test_a22):
    x, test = _features(train_x), _features(test_x)
    if x.shape[1] != test.shape[1]:
        raise ValueError("train and test feature dimensions differ")
    return x, _target(train_y, train_a22, len(x)), test, _positive(test_a22, "A22", len(test))


def fit_predict_quad_ridge_sf(train_x, train_y, train_a22, test_x, test_a22):
    """Ridge on standardized main effects, all second-order terms and three hinges."""
    x, ratio, test, scale = _nonlinear_inputs(train_x, train_y, train_a22, test_x, test_a22)
    keep = np.ptp(x, axis=0) > 0
    x = x[:, keep]
    mean, std = x.mean(axis=0), x.std(axis=0)
    z = (x - mean) / std
    knots = np.quantile(z, (0.1, 0.5, 0.9), axis=0)
    i, j = np.triu_indices(z.shape[1])

    def basis(values):
        terms = [np.ones(len(values)), values, values[:, i] * values[:, j]]
        terms.extend(np.maximum(values - knot, 0) for knot in knots)
        return np.column_stack(terms)

    design = basis(z)
    u = np.log(ratio)
    gram = design.T @ design / len(u)
    penalized = np.arange(1, len(gram))
    gram[penalized, penalized] += 1e-2
    rhs = torch.from_numpy(design.T @ u / len(u))
    beta, info = torch.linalg.solve_ex(torch.from_numpy(gram), rhs)
    if info.item() != 0:
        raise ValueError("singular quadratic ridge system")
    beta = beta.numpy()
    smear = _level(u - design @ beta).mean()
    return _level(basis((test[:, keep] - mean) / std) @ beta, scale, smear)


def _bin_features(x, test):
    cuts = np.quantile(x, np.arange(1, 33) / 33, axis=0)
    train_bins = np.empty(x.T.shape, dtype=np.intp)
    test_bins = np.empty(test.T.shape, dtype=np.uint8)
    for j, thresholds in enumerate(cuts.T):
        edges = np.unique(thresholds)
        train_bins[j] = np.searchsorted(edges, x[:, j])
        test_bins[j] = np.searchsorted(edges, test[:, j])
    return train_bins, test_bins


def _hist_split(bins, gradient, hessian, min_child, penalty):
    hist = np.empty((3, len(bins), 33), dtype=np.float64)
    for j, values in enumerate(bins):
        hist[0, j] = np.bincount(values, minlength=33)
        hist[1, j] = np.bincount(values, gradient, minlength=33)
        hist[2, j] = np.bincount(values, hessian, minlength=33)
    counts, left_g, left_h = hist.cumsum(axis=2)
    right_g = left_g[:, -1:] - left_g
    right_h = left_h[:, -1:] - left_h
    gain = 0.5 * (left_g**2 / (left_h + penalty) + right_g**2 / (right_h + penalty)
                  - left_g[:, -1:]**2 / (left_h[:, -1:] + penalty))
    gain[(counts < min_child) | (len(gradient) - counts < min_child)] = -np.inf
    best = np.unravel_index(gain.argmax(), gain.shape)
    return best if gain[best] > 0 else None


def fit_predict_hist_gbdt_qlike_sf(train_x, train_y, train_a22, test_x, test_a22, *,
                                   n_rounds=64, max_depth=2, lr=0.05,
                                   min_child_samples=64, l2_reg=10.0):
    """Newton boosting of the log variance ratio under direct QLIKE loss."""
    x, ratio, test, scale = _nonlinear_inputs(train_x, train_y, train_a22, test_x, test_a22)
    bins, test_bins = _bin_features(x, test)
    base = np.log(ratio.mean())
    u, predicted = np.full(len(x), base), np.full(len(test), base)

    def grow(train_bins, g, h, rows, held, depth):
        split = None
        if depth < max_depth and len(g) >= 2 * min_child_samples:
            split = _hist_split(train_bins, g, h, min_child_samples, l2_reg)
        if split is None:
            step = -lr * g.sum() / (h.sum() + l2_reg)
            u[rows] += step
            predicted[held] += step
            return
        feature, threshold = split
        left = train_bins[feature] <= threshold
        left_test = test_bins[feature, held] <= threshold
        for mask, test_mask in ((left, left_test), (~left, ~left_test)):
            child_bins = train_bins[:, mask] if depth + 1 < max_depth else None
            grow(child_bins, g[mask], h[mask], rows[mask], held[test_mask], depth + 1)

    rows, held = np.arange(len(x)), np.arange(len(test))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for _ in range(n_rounds):
            h = _positive(ratio / np.exp(u), "QLIKE Hessian")
            grow(bins, 1.0 - h, h, rows, held, 0)
            np.clip(u, -10.0, 10.0, out=u)
            np.clip(predicted, -10.0, 10.0, out=predicted)
    return _level(predicted, scale)


def _garch_parameters(theta, model):
    softplus = torch.nn.functional.softplus
    slack = theta.new_zeros(1)
    if model != "realized_garch":
        shares = 0.998 * torch.softmax(torch.cat((theta[1:], slack)), dim=0)
        return {"omega": softplus(theta[0]) + 1e-8, "alpha": shares[0], "beta": shares[1],
                "gamma": 2 * shares[2] if model == "gjr_garch" else theta.new_zeros(())}
    beta, product, _ = 0.998 * torch.softmax(torch.cat((theta[1:3], slack)), dim=0)
    phi = softplus(theta[3])
    gamma = product / phi
    # Parameterize both unconditional means in centered units.
    return {"omega": (1 - beta) * theta[0] - gamma * theta[4], "beta": beta, "gamma": gamma,
            "xi": theta[4] - phi * theta[0], "phi": phi, "tau1": theta[5],
            "tau2": 0.4999 - softplus(theta[6]), "sigma_u": softplus(theta[7])}


def _persistence(p):
    if "phi" in p:
        return p["beta"] + p["gamma"] * p["phi"]
    return p["alpha"] + p["beta"] + 0.5 * p["gamma"]


def _unconditional(p):
    intercept = p["omega"] + p["gamma"] * p["xi"] if "phi" in p else p["omega"]
    return intercept / (1 - _persistence(p))


def _scan_masks(positions):
    # A lag contributes only when the whole interval is free of invalid sessions.
    masks = []
    lag = 1
    while lag < len(positions):
        masks.append(torch.from_numpy(positions[lag:] - positions[:-lag] == lag))
        lag *= 2
    return masks


def _prior_states(drive, beta, initial, masks):
    """Parallel prefix evaluation of v[t+1] = drive[t] + beta * v[t]."""
    if not masks:
        return initial.reshape(1)
    delta = drive - (1 - beta) * initial
    power = beta
    for i, mask in enumerate(masks):
        lag = 1 << i
        tail = delta[lag:] + power * (delta[:-lag] * mask)
        delta = torch.cat((delta[:lag], tail))
        power = power.square()
    return torch.cat((initial.reshape(1), initial + delta[:-1] * masks[0]))


def _qmle_loss(p, r, x, masks):
    if x is None:
        r2 = r.square()
        drive = p["omega"] + (p["alpha"] + p["gamma"] * (r < 0)) * r2
        v = _prior_states(drive, p["beta"], _unconditional(p), masks)
        return 0.5 * (v.log() + r2 / v).mean()
    drive = p["omega"] + p["gamma"] * x
    ell = _prior_states(drive, p["beta"], _unconditional(p), masks)
    z = r * torch.exp(-0.5 * ell)
    z2 = z.square()
    noise = x - p["xi"] - p["phi"] * ell - p["tau1"] * z - p["tau2"] * (z2 - 1)
    return 0.5 * (ell + z2 + 2 * p["sigma_u"].log() + (noise / p["sigma_u"]).square()).mean()


def _starts(model, r, x):
    def logits(*shares):
        return np.log(np.array(shares) / (0.998 - sum(shares)))

    variance = np.mean(r**2)
    if model == "realized_garch":
        for beta, product in ((0.55, 0.4), (0.85, 0.12), (0.25, 0.5)):
            yield [np.log(variance), *logits(beta, product), np.log(np.expm1(1.0)),
                   0.0, 0.0, np.log(np.expm1(0.4499)), np.log(np.expm1(x.std()))]
    else:
        for alpha, beta, asym in ((0.08, 0.87, 0.025), (0.16, 0.60, 0.1), (0.03, 0.94, 0.01)):
            shares = (alpha, beta, asym) if model == "gjr_garch" else (alpha, beta)
            yield [np.log(np.expm1(variance * (1 - sum(shares)))), *logits(*shares)]


def _restore_units(params, log_scale, model):
    p = {key: float(value.detach()) for key, value in params.items()}
    if model == "realized_garch":
        p["omega"] += (1 - p["beta"] - p["gamma"]) * log_scale
        p["xi"] += (1 - p["phi"]) * log_scale
    else:
        p["omega"] *= np.exp(log_scale)
    return p


def _validate_parameters(p):
    if not np.isfinite(list(p.values())).all() or not 0 <= _persistence(p) <= 0.998:
        raise ValueError("nonfinite or nonstationary GARCH parameters")
    if "phi" in p:
        if min(p["beta"], p["gamma"], p["phi"]) < 0 or p["sigma_u"] <= 0:
            raise ValueError("invalid realized GARCH dynamics")
        # Every other MGF power lies in [0, phi * gamma] and phi * gamma <= pi.
        if 1 - 2 * p["tau2"] <= 1e-4:
            raise ValueError("realized GARCH outside Gaussian MGF domain")
    elif p["omega"] <= 0 or min(p["alpha"], p["beta"], p["gamma"]) < 0:
        raise ValueError("invalid GARCH dynamics")


def _optimize_start(start, model, r, x, masks, log_scale):
    theta = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([theta], max_iter=100, tolerance_grad=1e-7,
                                  tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = _qmle_loss(_garch_parameters(theta, model), r, x, masks)
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(theta.grad).all():
            raise FloatingPointError("nonfinite QMLE loss or gradient")
        return loss

    optimizer.step(closure)
    nll = float(closure().detach()) + 0.5 * log_scale
    grad_norm = float(theta.grad.norm())
    params = _restore_units(_garch_parameters(theta, model), log_scale, model)
    _validate_parameters(params)
    rho = float(_persistence(params))
    return {"converged": grad_norm <= 1e-5, "nll": nll, "grad_norm": grad_norm,
            "rho": rho, "stationarity_margin": 1 - rho, "params": params}


def fit_garch(sessions, fit_end_epoch, *, model="garch"):
    """Fit three deterministic Gaussian QMLE starts; report parameters in original units."""
    if model not in _GARCH_MODELS:
        raise ValueError("unknown GARCH model")
    positions = np.flatnonzero(sessions["valid"] & (sessions["close_at"] <= fit_end_epoch))
    report = {"converged": False, "fit_end_epoch": int(fit_end_epoch), "n_obs": len(positions),
              "nll": None, "grad_norm": None, "rho": None, "stationarity_margin": None,
              "params": None, "start_disagreement": None, "starts": []}
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            r = np.asarray(sessions["ret"][positions], dtype=np.float64)
            if len(r) < 2 or not np.isfinite(r).all() or r.std() <= 0:
                raise ValueError("insufficient or degenerate return history")
            x = None
            if model == "realized_garch":
                x = np.log(_positive(sessions["rv"][positions], "realized variance", len(r)))
                if x.std() <= 0:
                    raise ValueError("degenerate realized variance history")
                log_scale = float(x.mean())
                x -= log_scale
            else:
                log_scale = float(2 * np.log(r.std()))
            r = r * np.exp(-0.5 * log_scale)
            masks = _scan_masks(positions)
            returns = torch.from_numpy(r)
            measures = None if x is None else torch.from_numpy(x)
            for start in _starts(model, r, x):
                try:
                    result = _optimize_start(start, model, returns, measures, masks, log_scale)
                except _FIT_ERRORS as error:
                    result = {"converged": False, "error": str(error)}
                report["starts"].append(result)
    except _FIT_ERRORS as error:
        report["error"] = str(error)
        return report
    good = [s for s in report["starts"] if s["converged"]]
    if not good:
        report["error"] = "no stationary finite start met the QMLE gradient tolerance"
        return report
    report.update(min(good, key=lambda s: s["nll"]))
    report["start_disagreement"] = max(s["nll"] for s in good) - report["nll"]
    return report


def realized_garch_forecast(next_log_var, params, horizons=(1, 5, 22)):
    """Conditional means of future realized variances, including innovation convexity."""
    p = params
    _validate_parameters(p)
    pi = _persistence(p)

    def log_mgf(a):
        d = 1 - 2 * a * p["tau2"]
        return (-a * p["tau2"] - 0.5 * np.log(d)
                + 0.5 * a**2 * (p["tau1"]**2 / d + p["sigma_u"]**2))

    m = np.asarray(next_log_var, dtype=np.float64)
    correction = log_mgf(1.0)
    total = np.zeros_like(m)
    forecasts = {}
    with np.errstate(over="raise", invalid="raise"):
        for j in range(1, max(horizons) + 1):
            total += _level(p["xi"] + p["phi"] * m + correction)
            if j in horizons:
                forecasts[j] = total / j
            m = p["omega"] + p["gamma"] * p["xi"] + pi * m
            correction += log_mgf(p["phi"] * p["gamma"] * pi**(j - 1))
    return forecasts


def forecast_garch(sessions, params, horizons=(1, 5, 22)):
    """Filter fixed parameters through the session grid, restarting after each gap."""
    p = params
    _validate_parameters(p)
    initial = state = _unconditional(p)
    valid = sessions["valid"]
    states = np.empty(len(valid), dtype=np.float64)
    realized = "phi" in p
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if realized:
            updates = p["gamma"] * np.log(_positive(sessions["rv"][valid], "realized variance"))
        else:
            r = sessions["ret"][valid]
            updates = (p["alpha"] + p["gamma"] * (r < 0)) * r**2
        drive = np.empty_like(states)
        drive[valid] = p["omega"] + updates
        for i, observed in enumerate(valid):
            state = drive[i] + p["beta"] * state if observed else initial
            states[i] = state
        if realized:
            return realized_garch_forecast(states, p, horizons)
        rho = _persistence(p)
        return {h: _positive(initial + (states - initial) * ((1 - rho**h) / (h * (1 - rho))),
                             "GARCH forecast") for h in horizons}


def _har_predictions(train, test, *, pooled):
    wls = _per_instrument_wls_weights(train["instrument"], train["session_index"])
    prefix = "pooled" if pooled else "per_asset"
    forecasts = {}
    for family, key, sf in _HAR_FAMILIES:
        if not pooled and family == "sf_har":
            continue
        design = _design(test[key])
        for method, weights in (("ols", None), ("wls", wls)):
            beta, smear = fit_log_har(train[key], train["target_rv"], weights=weights,
                                      scale_a22=train["a22"] if sf else None)
            raw = _level(design @ beta, test["a22"] if sf else None)
            name = f"{prefix}_{family}_{method}"
            if family in ("har", "sf_har"):
                forecasts[f"{name}_raw"] = raw
            forecasts[f"{name}_smear"] = _positive(raw * smear, "smeared HAR")
    return forecasts


def _pooled_forecasts(fit, splits):
    keys = ("a22", *(key for _, key, _ in _HAR_FAMILIES))
    test = {k: np.concatenate([s[k] for s in splits.values()]) for k in keys}
    forecasts = _har_predictions(fit, test, pooled=True)
    inputs = (fit["har_cjq_features"], fit["target_rv"], fit["a22"], test["har_cjq_features"], test["a22"])
    forecasts["pooled_quad_ridge_sf"] = fit_predict_quad_ridge_sf(*inputs)
    forecasts["pooled_hist_gbdt_qlike_sf"] = fit_predict_hist_gbdt_qlike_sf(*inputs)
    train_mean = float(_positive(fit["target_rv"], "constant train mean").mean())
    result = {}
    offset = 0
    for name, split in splits.items():
        end = offset + len(split["a22"])
        out = {model: values[offset:end] for model, values in forecasts.items()}
        out["constant_train_mean"] = np.full(end - offset, train_mean, dtype=np.float64)
        for model, key in (("rv_persistence", "rv_persistence"), ("ma22", "a22"), ("ewma_094", "ewma_094")):
            out[model] = _positive(split[key], model, end - offset)
        result[name] = out
        offset = end
    return result


def _adapted_har(adapt, split):
    out = {}
    features = ("a22", "har_std_features", "har_cj_features", "har_cjq_features")
    keys = (*features, "instrument", "session_index", "target_rv")
    for symbol in np.unique(split["instrument"]):
        rows = split["instrument"] == symbol
        prior = adapt["instrument"] == symbol
        if not prior.any() or adapt["label_end"][prior].max() > split["origin_close"][rows].min():
            raise ValueError(f"missing or noncausal adaptation history for {symbol}")
        train = {k: adapt[k][prior] for k in keys}
        test = {k: split[k][rows] for k in features}
        for model, forecast in _har_predictions(train, test, pooled=False).items():
            if model not in out:
                out[model] = np.empty(len(rows), dtype=np.float64)
            out[model][rows] = forecast
    out["per_asset_har_expanding_ols_smear"] = predict_expanding_per_asset_har(adapt, split)
    return out


def _add_garch(panel, name, predictions, horizons):
    mode = "native_247" if name == "audit_crypto_native" else "matched_core"
    splits = {h: panel["cohorts"][h][name] for h in horizons}
    adapt_name = _ADAPTATION[name]
    adapt_ends = [panel["cohorts"][h][adapt_name]["label_end"] for h in horizons if len(panel["cohorts"][h][adapt_name]["label_end"])]
    if not adapt_ends:
        raise ValueError(f"missing adaptation history for {name}")
    cutoff = int(max(ends.max() for ends in adapt_ends))
    eval_starts = [s["origin_close"].min() for s in splits.values() if len(s["origin_close"])]
    if eval_starts and cutoff >= int(min(eval_starts)):
        cutoff = int(min(eval_starts)) - 1
    symbols = np.unique(np.concatenate([s["instrument"] for s in splits.values()]))
    reports = {}
    for model in _GARCH_MODELS:
        forecasts = {h: np.empty(len(s["instrument"]), dtype=np.float64) for h, s in splits.items()}
        for symbol in symbols:
            sessions = panel["sessions"][mode][symbol]
            report = fit_garch(sessions, cutoff, model=model)
            reports.setdefault(str(symbol), {})[model] = report
            if not report["converged"]:
                continue
            try:
                grid = forecast_garch(sessions, report["params"], horizons)
                for h, split in splits.items():
                    rows = split["instrument"] == symbol
                    indices = split["session_index"][rows]
                    if (not sessions["valid"][indices].all() or not np.array_equal(
                            sessions["close_at"][indices], split["origin_close"][rows])):
                        raise ValueError("GARCH grid does not match evaluation origins")
                    forecasts[h][rows] = grid[h][indices]
            except _FIT_ERRORS as error:
                report.update(converged=False, error=str(error))
        if all(models[model]["converged"] for models in reports.values()):
            for h in horizons:
                predictions[h][name][model] = forecasts[h]
    return reports


def fit_predict_all_baselines(panel, *, horizons=(1, 5, 22), include_garch=True):
    """Fit each direct horizon separately and reuse each filtered GARCH path across horizons."""
    predictions, regimes, anchors, metadata, diagnostics, failures = {}, {}, {}, {}, {}, {}
    for h in horizons:
        cohorts = panel["cohorts"][h]
        splits = {name: cohorts[name] for name in _evaluation_splits(cohorts)}
        try:
            anchors[h], metadata[h] = compute_prequential_sf_har_anchors(cohorts)
            predictions[h] = _pooled_forecasts(cohorts["baseline_fit"], splits)
        except _FIT_ERRORS as error:
            failures[f"h{h}:pooled"] = str(error)
            continue
        for name, split in splits.items():
            out = predictions[h][name]
            regimes.update(dict.fromkeys(out, "zero_shot"))
            try:
                adapted = _adapted_har(cohorts[_ADAPTATION[name]], split)
            except _FIT_ERRORS as error:
                failures[f"h{h}:{name}:adapted"] = str(error)
                continue
            out.update(adapted)
            regimes.update(dict.fromkeys(adapted, "adapted"))
    if include_garch and predictions:
        regimes.update(dict.fromkeys(_GARCH_MODELS, "adapted"))
        for name in next(iter(predictions.values())):
            diagnostics[name] = _add_garch(panel, name, predictions, tuple(predictions))
    converged = bool(include_garch and predictions and not failures and diagnostics) and all(
        report["converged"] for panel_reports in diagnostics.values()
        for models in panel_reports.values() for report in models.values()
    )
    return {"predictions": predictions, "regimes": regimes, "prequential_anchors": anchors,
            "anchor_fit_metadata": metadata, "garch_diagnostics": diagnostics,
            "fit_failures": failures, "all_baselines_converged": converged}
