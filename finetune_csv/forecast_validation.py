"""Schema3 development-only, live-model terminal-price checkpoint selection.

Policy ``validation-price-v2``: every frozen origin is forecast with the paper's
price decoding, per-origin absolute terminal-close errors are kept, and each
candidate is compared pairwise against the untouched pretrained predictor and
against last-close persistence with bootstrap intervals. Timeframes with fewer
than ``macro_min_origins`` origins are reported but never scored or enforced.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from finetune.utils.exact_resume import ExactResume, json_digest, rng_state, restore_rng, state_digest, unwrap
from model import KronosPredictor
from model.forecast import ForecastResult
from finetune.utils.predictor_options import encode_frozen
from finetune.utils.token_cache import cached_encode
from model.kronos import max_forecast_batch
from .preprocessing import FEATURES, load_managed_ohlc

COHORT_SCHEMA = 2
POLICY = 'validation-price-v2'
MAX_FORECAST_CHUNK = 32


@contextmanager
def isolated_validation(*models):
    """Do not let diagnostics change training RNG or any submodule's mode."""
    state = rng_state()
    modes = [(module, module.training) for model in models for module in model.modules()]
    try:
        for model in models:
            model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training
        restore_rng(state)


def rank_zero_call(function):
    """Broadcast rank-zero outcomes, including errors, before any rank proceeds."""
    distributed = dist.is_available() and dist.is_initialized()
    payload = [None]
    if not distributed or dist.get_rank() == 0:
        try:
            payload[0] = {"result": function(), "error": None}
        except Exception as exc:
            payload[0] = {"result": None, "error": f"{type(exc).__name__}: {exc}"}
    if distributed:
        dist.broadcast_object_list(payload, src=0)
    if payload[0]["error"] is not None:
        raise ValueError(f"Forecast validation failed: {payload[0]['error']}")
    return payload[0]["result"]


def deterministic_ce(model, tokenizer, loader, device, *, token_cache=None):
    """Exact teacher-forced S1 targets, with the original target ownership mask."""
    model = unwrap(model)
    total, count = 0.0, 0
    by_frame = {name: [0.0, 0] for name in getattr(loader.dataset, 'names', ())}
    with isolated_validation(model, tokenizer):
        for x, stamps, excluded in loader:
            x, stamps, excluded = (value.to(device, non_blocking=True) for value in (x, stamps, excluded))
            first, second = cached_encode(tokenizer, x, token_cache)
            logits = model(first[:, :-1], second[:, :-1], stamps[:, :-1],
                           use_teacher_forcing=True, s1_targets=first[:, 1:])
            owned = int((~excluded[:, 1:]).sum().item())
            if not owned:
                continue
            loss, _, _ = model.head.compute_loss(*logits, first[:, 1:], second[:, 1:],
                                                padding_mask=excluded[:, 1:])
            weighted = float(loss.item()) * owned
            if not math.isfinite(weighted):
                raise ValueError('Teacher-forced validation produced nonfinite loss')
            total += weighted
            count += owned
            if by_frame:
                from model.timeframes import TIMEFRAME_NAMES
                name = TIMEFRAME_NAMES[int(stamps[0, 0, -1].item())]
                by_frame[name][0] += weighted
                by_frame[name][1] += owned
    return total, count, by_frame


def _error_vector(item, name):
    errors = item.get('errors')
    if (type(item.get('origin_count')) is not int or item['origin_count'] <= 0
            or not isinstance(errors, list) or len(errors) != item['origin_count']
            or any(type(value) not in (float, int) or isinstance(value, bool) or not math.isfinite(value) or value < 0
                   for value in errors)
            or any(type(item.get(key)) not in (float, int) or not math.isfinite(item[key]) or item[key] < 0
                   for key in ('mae', 'mean_abs_actual_terminal_close'))):
        raise ValueError(f'{name}: invalid forecast evidence')
    return np.asarray(errors, dtype=np.float64)


def block_weights(blocks_by_timeframe, rng, resamples):
    """Joint ISO-week block bootstrap weights, one origin-weight matrix per timeframe.

    Blocks are resampled once per draw and shared by every timeframe, so
    simultaneous market moves across timeframes and autocorrelation inside a
    week stay in the interval instead of being averaged away.
    """
    universe = sorted({block for blocks in blocks_by_timeframe.values() for block in blocks})
    position = {block: index for index, block in enumerate(universe)}
    draws = rng.integers(0, len(universe), size=(int(resamples), len(universe)))
    counts = np.zeros((int(resamples), len(universe)), dtype=np.float64)
    np.add.at(counts, (np.repeat(np.arange(int(resamples)), len(universe)), draws.ravel()), 1.0)
    weights = {}
    for name, blocks in blocks_by_timeframe.items():
        membership = np.zeros((len(universe), len(blocks)), dtype=np.float64)
        membership[[position[block] for block in blocks], np.arange(len(blocks))] = 1.0
        weights[name] = counts @ membership
    return weights, len(universe)


def paired_ratio(candidate, reference, actual_scale, weights):
    """Relative MAE score ``1 + (candidate - reference) / reference`` with a paired block-bootstrap CI95.

    The positive floor keeps a zero-error reference finite and leaves identical
    zero errors at exactly one. Draws that select none of this timeframe's
    blocks are undefined and excluded from the interval.
    """
    floor = max(float(actual_scale) * 1e-8, 1e-8)
    reference_mean = reference.mean()
    point = float(1.0 + (candidate.mean() - reference_mean) / max(reference_mean, floor))
    mass = weights.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        candidate_means = (weights @ candidate) / mass
        reference_means = (weights @ reference) / mass
        boot = 1.0 + (candidate_means - reference_means) / np.maximum(reference_means, floor)
    boot[mass == 0] = np.nan
    if np.isnan(boot).all():
        raise ValueError('Block bootstrap never selected this timeframe')
    interval = [float(np.nanquantile(boot, 0.025)), float(np.nanquantile(boot, 0.975))]
    return point, interval, boot


def score_candidate(baseline, persistence, candidate, *, max_regression, macro_min_origins, resamples, seed):
    """Pairwise scores against pretrained and persistence; only evidenced timeframes gate."""
    if not baseline or set(candidate) != set(baseline) or set(persistence) != set(baseline):
        raise ValueError('Forecast candidate must contain every baseline timeframe')
    rng = np.random.default_rng(int(seed))
    vectors = {}
    for name, reference in baseline.items():
        current, naive = candidate[name], persistence[name]
        errors = [_error_vector(item, name) for item in (reference, current, naive)]
        if (current['origin_count'] != reference['origin_count'] or naive['origin_count'] != reference['origin_count']
                or current['input_identity'] != reference['input_identity'] or naive['input_identity'] != reference['input_identity']
                or current['mean_abs_actual_terminal_close'] != reference['mean_abs_actual_terminal_close']
                or current.get('blocks') != reference.get('blocks') or naive.get('blocks') != reference.get('blocks')
                or not isinstance(reference.get('blocks'), list) or len(reference['blocks']) != reference['origin_count']
                or not all(isinstance(block, str) and block for block in reference['blocks'])):
            raise ValueError(f'{name}: baseline/candidate cohort mismatch')
        vectors[name] = errors
    weights, block_count = block_weights({name: baseline[name]['blocks'] for name in baseline}, rng, resamples)
    per_timeframe, rejections, warnings, scored, exploratory = {}, [], [], [], []
    pretrained_boots, persistence_boots = [], []
    for name, reference in baseline.items():
        current, naive = candidate[name], persistence[name]
        reference_errors, current_errors, naive_errors = vectors[name]
        score, score_ci, pretrained_boot = paired_ratio(
            current_errors, reference_errors, reference['mean_abs_actual_terminal_close'], weights[name])
        persistence_score, persistence_ci, persistence_boot = paired_ratio(
            current_errors, naive_errors, reference['mean_abs_actual_terminal_close'], weights[name])
        evidenced = current['origin_count'] >= macro_min_origins
        per_timeframe[name] = dict(
            current, baseline_mae=reference['mae'], persistence_mae=naive['mae'], scored=evidenced,
            score=score, score_ci95=score_ci, persistence_score=persistence_score,
            persistence_score_ci95=persistence_ci,
            wins_vs_pretrained=int(np.sum(current_errors < reference_errors)),
            wins_vs_persistence=int(np.sum(current_errors < naive_errors)))
        limit = 1.0 + max_regression
        if evidenced:
            scored.append(name)
            pretrained_boots.append(pretrained_boot)
            persistence_boots.append(persistence_boot)
            if score_ci[0] > limit:
                rejections.append(f'{name}: significant relative MAE regression exceeds {max_regression:g}')
            elif score > limit:
                warnings.append(f'{name}: point regression exceeds {max_regression:g} but its CI95 includes the limit')
        else:
            exploratory.append(name)
            if score > limit:
                warnings.append(f'{name}: exploratory regression exceeds {max_regression:g}; '
                                f'not enforced below {macro_min_origins} origins')
    if not scored:
        raise ValueError(f'No timeframe reaches {macro_min_origins} validation origins; macro score undefined')
    macro = float(np.mean([per_timeframe[name]['score'] for name in scored]))
    # Scored timeframes span many weeks, so joint draws leave no scored macro entry undefined.
    macro_boot = np.mean(pretrained_boots, axis=0)
    macro_ci = [float(np.nanquantile(macro_boot, 0.025)), float(np.nanquantile(macro_boot, 0.975))]
    persistence_macro = float(np.mean([per_timeframe[name]['persistence_score'] for name in scored]))
    persistence_macro_boot = np.mean(persistence_boots, axis=0)
    persistence_macro_ci = [float(np.nanquantile(persistence_macro_boot, 0.025)),
                            float(np.nanquantile(persistence_macro_boot, 0.975))]
    if not all(math.isfinite(value) for value in (macro, *macro_ci, persistence_macro, *persistence_macro_ci)):
        raise ValueError('Nonfinite macro forecast score')
    if macro >= 1.0:
        rejections.append('Macro relative MAE does not improve untouched pretrained baseline')
    elif macro_ci[1] >= 1.0:
        rejections.append('Macro improvement is not significant: CI95 upper bound reaches 1')
    return {'eligible': not rejections, 'score': macro, 'score_ci95': macro_ci,
            'persistence_score': persistence_macro, 'persistence_score_ci95': persistence_macro_ci,
            'beats_persistence': persistence_macro < 1.0 and persistence_macro_ci[1] < 1.0,
            'bootstrap': {'kind': 'paired ISO-week block bootstrap', 'blocks': block_count, 'resamples': int(resamples)},
            'scored_timeframes': scored, 'exploratory_timeframes': exploratory,
            'per_timeframe': per_timeframe, 'rejections': rejections, 'warnings': warnings}


class ForecastSelection:
    def __init__(self, config, model, tokenizer, device, save_dir):
        self.cohort = config.multitimeframe_manifest['validation_cohort']
        if self.cohort.get('schema') != COHORT_SCHEMA:
            raise ValueError('Forecast selection requires a paired-v2 validation cohort; curate the job again')
        self.manifest = config.multitimeframe_manifest
        self.root = Path(config.multitimeframe_root)
        self.path = Path(save_dir) / 'selection.json'
        self.device = device
        self.max_regression = config.max_validation_regression
        self.min_delta = config.early_stopping_min_delta
        self.patience = config.early_stopping_patience
        self.max_context = max(frame['lookback'] + frame['horizon'] for frame in self.cohort['frames'].values())
        if self.max_context > 512:
            raise ValueError('Full historical forecast context exceeds 512')
        self.frames = {}
        self.cache_dir = getattr(config, 'baseline_cache_dir', None)
        self.persistence = rank_zero_call(self._persistence)
        self.baseline = rank_zero_call(lambda: self._cached_baseline(model, tokenizer))
        self.report = {
            'schema': 2, 'policy': POLICY, 'cohort_identity': self.cohort['identity'],
            'decoding': {'temperature': self.cohort['temperature'], 'top_p': self.cohort['top_p'],
                         'sample_count': self.cohort['sample_count'], 'seed': self.cohort['seed']},
            'macro_min_origins': self.cohort['macro_min_origins'],
            'bootstrap_resamples': self.cohort['bootstrap_resamples'],
            'status': 'rejected', 'selected_epoch': None, 'selected_step': None, 'best_score': None,
            'stopped_early': False, 'stop_reason': None, 'epochs_completed': 0,
            'epochs_without_improvement': 0, 'persistence': self.persistence, 'baseline': self.baseline,
            'history': [],
        }

    def _frame(self, name):
        if name not in self.frames:
            spec = self.manifest['frames'][name]
            self.frames[name] = load_managed_ohlc(
                self.root / spec['fit_file'], dict(spec['contract'], expected_sha256=spec['fit_sha256']))
        return self.frames[name]

    def _origin_bounds(self, name, cohort, frame):
        lookback, horizon = cohort['lookback'], cohort['horizon']
        for origin in cohort['forecast_origins']:
            start, target = origin - lookback + 1, origin + horizon
            if start < 0 or origin < cohort['train_rows'] - 1 or target >= len(frame):
                raise ValueError(f'{name}: forecast origin crosses frozen fit bounds')
            yield origin, start, target

    @staticmethod
    def _blocks(frame, origins):
        """ISO-week identity of each origin timestamp; the joint bootstrap resamples these."""
        calendar = frame.timestamps.iloc[list(origins)].dt.isocalendar()
        return [f'{int(year)}-W{int(week):02d}' for year, week in zip(calendar.year, calendar.week)]

    @staticmethod
    def _summary(name, cohort, errors, actuals, blocks):
        count = len(errors)
        if not count or len(blocks) != count:
            raise ValueError(f'{name}: no forecast origins')
        if not all(math.isfinite(value) for value in (*errors, *actuals)):
            raise ValueError(f'{name}: nonfinite terminal close')
        return {'origin_count': count, 'errors': [float(value) for value in errors], 'blocks': list(blocks),
                'mae': float(sum(errors) / count), 'error_sum': float(sum(errors)),
                'mean_abs_actual_terminal_close': float(sum(actuals) / count),
                'input_identity': json_digest(cohort)}

    def _persistence(self):
        """Last observed close carried to the terminal target; model-free control."""
        results = {}
        for name in self.cohort['timeframes']:
            cohort = self.cohort['frames'][name]
            frame = self._frame(name)
            close = frame.close.to_numpy(dtype=np.float64)
            errors, actuals = [], []
            for origin, _, target in self._origin_bounds(name, cohort, frame):
                errors.append(abs(float(close[origin]) - float(close[target])))
                actuals.append(abs(float(close[target])))
            results[name] = self._summary(name, cohort, errors, actuals,
                                          self._blocks(frame, cohort['forecast_origins']))
        return results

    def _baseline(self, model, tokenizer):
        return {'cohort_identity': self.cohort['identity'], 'model_identity': state_digest(unwrap(model)),
                'tokenizer_identity': state_digest(tokenizer), 'sample_count': self.cohort['sample_count'],
                'seed': self.cohort['seed'], 'per_timeframe': self._forecast(model, tokenizer)}

    def _cached_baseline(self, model, tokenizer):
        """Reuse the untouched-pretrained forecast when cohort, weights and decoding are identical.

        The cache key binds every input that determines the forecast; the stored
        body is digest-checked, so a damaged or foreign file recomputes instead
        of silently changing the reference.
        """
        if not self.cache_dir:
            return self._baseline(model, tokenizer)
        key = json_digest({'policy': POLICY, 'cohort': self.cohort['identity'],
                           'model': state_digest(unwrap(model)), 'tokenizer': state_digest(tokenizer),
                           'max_context': self.max_context, 'chunk': MAX_FORECAST_CHUNK,
                           'device_type': torch.device(self.device).type})
        directory = Path(self.cache_dir)
        path = directory / f'{key}.json'
        if directory.is_symlink():
            raise ValueError('Baseline cache directory must not be a symlink')
        if path.is_file() and not path.is_symlink():
            try:
                stored = json.loads(path.read_text())
            except ValueError:
                stored = None
            if (isinstance(stored, dict) and stored.get('key') == key
                    and stored.get('baseline_sha256') == json_digest(stored.get('baseline'))):
                return stored['baseline']
        baseline = self._baseline(model, tokenizer)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        # A private temporary name per writer; the final rename is atomic and never follows links.
        descriptor, temporary = tempfile.mkstemp(dir=directory, prefix='.baseline-', suffix='.tmp')
        try:
            with os.fdopen(descriptor, 'w') as stream:
                json.dump({'key': key, 'baseline_sha256': json_digest(baseline), 'baseline': baseline},
                          stream, sort_keys=True, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return baseline

    def _forecast(self, model, tokenizer):
        model = unwrap(model)
        conditioned = bool(getattr(model, 'timeframes', ()))
        sample_count = self.cohort['sample_count']
        results = {}
        with isolated_validation(model, tokenizer):
            predictor = KronosPredictor(model, tokenizer, device=str(self.device), max_context=self.max_context)
            predictor.pin_checkpoint_identity()
            for name in self.cohort['timeframes']:
                cohort = self.cohort['frames'][name]
                frame = self._frame(name)
                close = frame.close.to_numpy(dtype=np.float64)
                lookback, horizon = cohort['lookback'], cohort['horizon']
                chunk = min(MAX_FORECAST_CHUNK, max_forecast_batch(
                    model, tokenizer, sample_count=sample_count, max_context=self.max_context, history=lookback))
                origins = list(self._origin_bounds(name, cohort, frame))
                errors, actuals = [], []
                for first in range(0, len(origins), chunk):
                    group = origins[first:first + chunk]
                    histories, context_times, future_times = [], [], []
                    for origin, start, target in group:
                        history = frame.iloc[start:origin + 1].copy()
                        for feature in FEATURES[4:]:
                            history[feature] = 0.0
                        histories.append(history[FEATURES])
                        context_times.append(frame.timestamps.iloc[start:origin + 1])
                        future_times.append(frame.timestamps.iloc[origin + 1:target + 1])
                    result = predictor.forecast_batch(
                        histories, context_times, future_times, horizon,
                        T=self.cohort['temperature'], top_p=self.cohort['top_p'], sample_count=sample_count,
                        seed=(self.cohort['seed'] + group[0][0]) % 2**32, verbose=False,
                        timeframes=[name] * len(group) if conditioned else None)
                    if (not isinstance(result, ForecastResult)
                            or result.raw_paths.shape != (len(group), sample_count, horizon, 6)):
                        raise ValueError(f'{name}: forecast did not produce canonical sample paths')
                    terminal = result.repaired_paths[:, :, -1, 3].astype(np.float64).mean(axis=1)
                    for (origin, _, target), forecast in zip(group, terminal):
                        actual = float(close[target])
                        errors.append(abs(float(forecast) - actual))
                        actuals.append(abs(actual))
                results[name] = self._summary(name, cohort, errors, actuals,
                                              self._blocks(frame, cohort['forecast_origins']))
        return results

    def restore(self, report):
        if (report.get('policy') != POLICY or report.get('cohort_identity') != self.cohort['identity']
                or report.get('baseline') != self.baseline or report.get('persistence') != self.persistence):
            raise ValueError('Resumed forecast selection baseline/cohort mismatch')
        self.report = copy.deepcopy(report)
        self.publish()

    def evaluate(self, model, tokenizer, *, epoch, step, ce=None, partial=False):
        """Score the live model; ``partial`` marks a mid-epoch evaluation that may select but never counts patience."""
        candidate = rank_zero_call(lambda: self._forecast(model, tokenizer))
        entry = score_candidate(self.baseline['per_timeframe'], self.persistence, candidate,
                                max_regression=self.max_regression,
                                macro_min_origins=self.cohort['macro_min_origins'],
                                resamples=self.cohort['bootstrap_resamples'],
                                seed=self.cohort['seed'] + step)
        best = self.report['best_score']
        accepted = step > 0 and entry['eligible'] and (best is None or best - entry['score'] > self.min_delta)
        entry.update(epoch=epoch, step=step, accepted=accepted, ce=ce, partial=bool(partial))
        if entry['eligible'] and not accepted:
            entry['rejections'].append('Candidate does not exceed selected-score min_delta')
        self.report['history'].append(entry)
        if accepted:
            self.report['improved_in_epoch'] = True
        if epoch > 0 and not partial:
            self.report['epochs_completed'] = epoch
            improved = accepted or self.report.get('improved_in_epoch', False)
            self.report['epochs_without_improvement'] = 0 if improved else self.report['epochs_without_improvement'] + 1
            self.report['improved_in_epoch'] = False
        if accepted:
            self.report.update(status='accepted', selected_epoch=epoch, selected_step=step, best_score=entry['score'],
                               beats_persistence=entry['beats_persistence'],
                               persistence_score=entry['persistence_score'])
        if self.patience and self.report['epochs_without_improvement'] >= self.patience:
            self.report.update(stopped_early=True, stop_reason='early_stopping_patience')
        self.publish()
        return accepted

    def publish(self):
        def save():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            ExactResume._json(self.path, self.report)
        rank_zero_call(save)

    def finish(self):
        if self.report['stop_reason'] is None:
            self.report['stop_reason'] = 'completed' if self.report['best_score'] is not None else 'no_eligible_candidate'
        self.publish()
