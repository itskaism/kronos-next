"""Optional reusable native backend. The process client remains available for isolation."""
import json
import math
import secrets

from .rust_client import _validate_response

_PRICE_COLS = ('open', 'high', 'low', 'close')
_VALID_GENERATORS = ('torch_multinomial', 'native_splitmix64_inverse_cdf')
_MAX_NATIVE_BATCH = 64


class NativeForecastEngine:
    """Load a local predictor/tokenizer once; forecast independent schema-v1 batches."""

    def __init__(self, model_dir, tokenizer_dir, *, device='cpu', max_context=512, clip=5., evidence=False):
        import torch  # Register the application's libtorch before loading the extension.
        if torch.__version__.split('+')[0] != '2.13.0':
            raise RuntimeError('native inference requires torch 2.13.0')
        from _kronos_native import NativeEngine
        self._engine = NativeEngine(model_dir, tokenizer_dir, device=device, max_context=max_context, clip=clip,
                                    evidence=evidence)

    @property
    def evidence_json(self):
        """JSON-serialized checkpoint identity and engine settings, or None without evidence."""
        return self._engine.evidence_json

    @property
    def loaded_files(self):
        """SHA-256 identities of the exact config/weights buffers consumed, or None without evidence."""
        value = self._engine.evidence_json
        return None if value is None else json.loads(value)['files']

    @property
    def timeframes(self):
        value = self._engine.evidence_json
        return () if value is None else tuple(json.loads(value)['supported_timeframes'])

    def forecast(self, request):
        payload = json.dumps(request, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
        return _validate_response(json.loads(self._engine.forecast_json(payload)), request)

    def forecast_results(self, request, *, provenance=None):
        """Canonical ForecastResult per series; all identities refer to this invocation's snapshot."""
        import numpy as np
        import pandas as pd
        from model.forecast import COLUMNS, ForecastResult, json_safe
        from .forecast_receipt import content_hash

        loaded = self._engine.evidence_json
        if loaded is None:
            raise ValueError('forecast_results requires evidence=True when loading checkpoints')
        settings = json.loads(loaded)
        identities = {
            role: {'kind': 'native_loaded_files_v1', 'sha256': content_hash(files),
                   'config_sha256': files['config.json'], 'weights_sha256': files['model.safetensors']}
            for role, files in settings.pop('files').items()
        }
        if provenance is not None and not isinstance(provenance, dict):
            raise ValueError('provenance must be a JSON-safe dictionary')
        declared = json_safe(provenance or {})
        payload = json.dumps(request, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
        # Forecasting releases the GIL. Bind the same bytes Rust parsed, not subsequent caller mutations.
        snapshot = json.loads(payload)
        response = _validate_response(json.loads(self._engine.forecast_json(payload)), snapshot)
        results = {}
        for spec, row in zip(snapshot['series'], response['series']):
            tail = slice(-settings['max_context'], None)
            index = pd.DatetimeIndex(row['timestamps'])
            forecast_times = [t.isoformat() for t in index]
            context = [t.isoformat() for t in pd.DatetimeIndex(spec['timestamps'][tail])]
            width = len(spec['values'][0])
            series = {'id': row['id'], 'data_hash_kind': 'native_v1_supplied_columns_and_consumed_rows',
                      'data_sha256': content_hash({'columns': list(COLUMNS[:width]), 'values': spec['values'][tail]}),
                      'context_timestamps': context, 'forecast_timestamps': forecast_times,
                      'timestamp_sha256': content_hash({'context': context, 'forecast': forecast_times,
                                                        'timezone': str(index.tz)}),
                      'imputed': (['volume=zeros'] if width == 4 else []) +
                                 (['amount=volume*mean_ohlc'] if width < 6 else [])}
            sampling = {'generator': 'native_splitmix64_inverse_cdf', 'seed': spec['seed'],
                        'sample_count': spec['sample_count'], 'temperature': 1., 'top_k': 0, 'top_p': .9,
                        **spec.get('sampling', {})}
            if 'chunks' in row:
                sampling['chunks'] = row['chunks']
            metadata = {'backend': 'native_libtorch', 'request_id': snapshot['request_id'],
                        'checkpoints': identities, 'series': [series], 'declared_provenance': declared,
                        'sampling': sampling, 'raw_quantiles': 'uncalibrated',
                        'use_cache': snapshot.get('use_cache', False), **settings}
            if spec.get('timeframe') is not None:
                from model.timeframes import TIMEFRAME_IDS
                metadata['conditioning'] = {'kind': 'additive_timeframe_embedding', 'registry': dict(TIMEFRAME_IDS),
                                            'supported_timeframes': settings['supported_timeframes'],
                                            'timeframes': [spec['timeframe']], 'joint_context_fusion': False}
            results[row['id']] = ForecastResult(np.asarray(row['raw_paths'], dtype=np.float32)[None],
                                                np.asarray(row['repaired_paths'], dtype=np.float32)[None],
                                                (index,), metadata)
        return results


def _validate_generator(generator):
    if not isinstance(generator, str) or generator not in _VALID_GENERATORS:
        raise ValueError(f'generator must be one of {_VALID_GENERATORS}, got {generator!r}')
    return generator


def _validate_seed(seed):
    import numpy as np

    if seed is None:
        return secrets.randbits(63)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**63:
        raise ValueError('seed must be an integer in [0, 2**63).')
    return int(seed)


def _as_datetime_index(value, label):
    import pandas as pd

    if isinstance(value, pd.DatetimeIndex):
        idx = value.copy(deep=True)
    elif isinstance(value, pd.Series):
        if pd.api.types.is_numeric_dtype(value.dtype):
            raise ValueError(f'{label} must contain datetime values, not numeric dtype {value.dtype}')
        try:
            idx = pd.DatetimeIndex(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{label} must be datetime-like') from exc
    else:
        try:
            idx = pd.DatetimeIndex(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{label} must be a DatetimeIndex or Series of timestamps') from exc
    if len(idx) == 0 or idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing:
        raise ValueError('Timestamps must be finite, unique and increasing.')
    return idx


def _format_wall_clock_iso(idx):
    if (idx.microsecond != 0).any() or (idx.nanosecond != 0).any():
        raise ValueError('Native predictor requires whole-second timestamps without sub-second fractions.')
    naive = idx.tz_localize(None) if idx.tz is not None else idx
    if not naive.is_unique or not naive.is_monotonic_increasing:
        raise ValueError('Local wall-clock timestamps must be unique and strictly increasing.')
    formatted = []
    for ts in naive:
        if ts.year <= 0:
            raise ValueError('Timestamps must have a positive Gregorian year.')
        formatted.append(
            f'{ts.year:04d}-{ts.month:02d}-{ts.day:02d}T{ts.hour:02d}:{ts.minute:02d}:{ts.second:02d}'
        )
    return naive, formatted


def _extract_series_values(df_tail):
    import numpy as np

    has_vol = 'volume' in df_tail.columns
    has_amt = 'amount' in df_tail.columns
    try:
        if has_vol and has_amt:
            arr = df_tail[['open', 'high', 'low', 'close', 'volume', 'amount']].to_numpy(dtype=np.float64)
            imputed = []
        elif has_vol:
            arr = df_tail[['open', 'high', 'low', 'close', 'volume']].to_numpy(dtype=np.float64)
            imputed = ['amount=volume*mean_ohlc']
        elif has_amt:
            ohlc = df_tail[list(_PRICE_COLS)].to_numpy(dtype=np.float64)
            vol = np.zeros((len(df_tail), 1), dtype=np.float64)
            amt = df_tail[['amount']].to_numpy(dtype=np.float64)
            arr = np.concatenate([ohlc, vol, amt], axis=1)
            imputed = ['volume=zeros']
        else:
            arr = df_tail[list(_PRICE_COLS)].to_numpy(dtype=np.float64)
            imputed = ['volume=zeros', 'amount=volume*mean_ohlc']
    except (TypeError, ValueError) as exc:
        raise ValueError('Input DataFrame contains non-numeric price/volume values.') from exc
    with np.errstate(over='ignore', invalid='ignore'):
        finite = bool(np.isfinite(arr).all() and np.isfinite(arr.astype(np.float32)).all())
    if not finite:
        raise ValueError('Input DataFrame contains NaN or infinite price/volume values.')
    return arr.tolist(), imputed


def _native_checkpoint_identities(loaded_files):
    from .forecast_receipt import content_hash

    return {
        role: {
            'kind': 'native_loaded_files_v1',
            'sha256': content_hash(files),
            'config_sha256': files['config.json'],
            'weights_sha256': files['model.safetensors'],
        }
        for role, files in loaded_files.items()
    }


def _merge_checkpoint_identities(native_checkpoints, pinned):
    merged = {role: dict(meta) for role, meta in native_checkpoints.items()}
    if not pinned:
        return merged
    for role, extra in pinned.items():
        if role in merged:
            # Never overwrite the native file hashes or kind with caller-supplied labels.
            merged[role] = {**extra, **merged[role]}
        else:
            merged[role] = dict(extra)
    return merged


class NativeKronosPredictor:
    """Drop-in pandas/ForecastResult interface over NativeForecastEngine."""

    def __init__(self, model_dir, tokenizer_dir, *, device='cpu', max_context=512, clip=5.0,
                 generator='torch_multinomial'):
        _validate_generator(generator)
        if isinstance(max_context, bool) or not isinstance(max_context, int) or max_context <= 0:
            raise ValueError('max_context must be a positive integer.')
        if isinstance(clip, bool) or not isinstance(clip, (int, float)) or not math.isfinite(float(clip)) or float(clip) <= 0:
            raise ValueError('clip must be finite and positive.')
        engine = NativeForecastEngine(model_dir, tokenizer_dir, device=device, max_context=max_context,
                                      clip=float(clip), evidence=True)
        self._init_from_engine(engine, generator)

    @classmethod
    def from_engine(cls, engine, *, generator='torch_multinomial'):
        """Wrap an existing evidence-enabled NativeForecastEngine without reloading weights."""
        _validate_generator(generator)
        instance = cls.__new__(cls)
        instance._init_from_engine(engine, generator)
        return instance

    def _init_from_engine(self, engine, generator):
        _validate_generator(generator)
        if engine.loaded_files is None or engine.evidence_json is None:
            raise ValueError('NativeKronosPredictor requires an engine constructed with evidence=True')
        settings = json.loads(engine.evidence_json)
        self._engine = engine
        self._generator = generator
        self._device = str(settings['device'])
        self._max_context = int(settings['max_context'])
        self._clip = float(settings['clip'])
        self._pinned_checkpoints = None

    @property
    def device(self):
        return self._device

    @property
    def max_context(self):
        return self._max_context

    @property
    def clip(self):
        return self._clip

    @property
    def generator(self):
        return self._generator

    @property
    def loaded_files(self):
        return self._engine.loaded_files

    @property
    def timeframes(self):
        return tuple(self._engine.timeframes)

    @property
    def engine(self):
        return self._engine

    def pin_checkpoint_identity(self, identities=None):
        """Pin checkpoint role metadata merged alongside native loaded file hashes."""
        from model.forecast import json_safe

        native = _native_checkpoint_identities(self._engine.loaded_files)
        if identities is None:
            self._pinned_checkpoints = {}
            return json_safe(native)
        if not isinstance(identities, dict):
            raise ValueError('identities must be a dictionary of checkpoint role metadata.')
        for role, meta in identities.items():
            if not isinstance(role, str) or not role:
                raise ValueError('Checkpoint identity role names must be non-empty strings.')
            if not isinstance(meta, dict):
                raise ValueError(f'Checkpoint identity for role {role!r} must be a dictionary.')
        sanitized = json_safe(identities)
        self._pinned_checkpoints = sanitized
        return json_safe(_merge_checkpoint_identities(native, sanitized))

    def unpin_checkpoint_identity(self):
        self._pinned_checkpoints = None

    def forecast(self, df, x_timestamp, y_timestamp, pred_len, T=1.0, top_k=0, top_p=0.9,
                 sample_count=1, verbose=False, seed=None, use_cache=False, provenance=None,
                 timeframe=None, chunk_size=None):
        """Forecast B=1 as a canonical ForecastResult; conditioned models require a supported timeframe."""
        return self.forecast_batch(
            [df], [x_timestamp], [y_timestamp], pred_len, T=T, top_k=top_k, top_p=top_p,
            sample_count=sample_count, verbose=verbose, seed=seed, use_cache=use_cache,
            provenance=provenance, timeframes=None if timeframe is None else [timeframe],
            chunk_size=chunk_size,
        )

    def forecast_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len, T=1.0,
                       top_k=0, top_p=0.9, sample_count=1, verbose=False, seed=None,
                       use_cache=False, provenance=None, timeframes=None, chunk_size=None):
        """Forecast [B,N,H,6] paths as one canonical ForecastResult via schema-v1 native batches."""
        import numpy as np
        import pandas as pd
        from model.forecast import ForecastResult, json_safe
        from model.timeframes import TIMEFRAME_IDS, timeframe_id
        from .forecast_receipt import content_hash

        if not isinstance(use_cache, bool):
            raise ValueError('use_cache must be boolean.')
        if not isinstance(verbose, bool):
            raise ValueError('verbose must be boolean.')
        if isinstance(pred_len, bool) or not isinstance(pred_len, (int, np.integer)) or int(pred_len) <= 0:
            raise ValueError('pred_len must be a positive integer.')
        if isinstance(sample_count, bool) or not isinstance(sample_count, (int, np.integer)) or int(sample_count) <= 0:
            raise ValueError('sample_count must be a positive integer.')
        if isinstance(T, bool) or not isinstance(T, (int, float, np.number)) or not math.isfinite(float(T)) or float(T) <= 0:
            raise ValueError('T must be finite and positive.')
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 0:
            raise ValueError('top_k must be a nonnegative integer.')
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float, np.number)) or not math.isfinite(float(top_p)) or not 0 < float(top_p) <= 1:
            raise ValueError('top_p must be in (0, 1].')
        if chunk_size is not None:
            if isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer)) or int(chunk_size) <= 0:
                raise ValueError('chunk_size must be a positive integer.')
            chunk_size = int(chunk_size)

        pred_len = int(pred_len)
        sample_count = int(sample_count)
        temperature = float(T)
        top_k = int(top_k)
        top_p = float(top_p)
        resolved_seed = _validate_seed(seed)

        if not all(isinstance(v, (list, tuple)) for v in (df_list, x_timestamp_list, y_timestamp_list)):
            raise ValueError('df_list, x_timestamp_list, y_timestamp_list must be list or tuple types.')
        if not (len(df_list) == len(x_timestamp_list) == len(y_timestamp_list)) or not df_list:
            raise ValueError('Forecast batch lists must have consistent, nonzero lengths.')

        supported = self.timeframes
        if supported:
            if not isinstance(timeframes, (list, tuple)) or len(timeframes) != len(df_list):
                raise ValueError('Conditioned prediction requires one timeframe name per series.')
            for name in timeframes:
                timeframe_id(name)
                if name not in supported:
                    raise ValueError(f'Timeframe {name!r} is not supported by this conditioned model.')
        elif timeframes is not None:
            raise ValueError('Legacy model does not accept timeframe conditioning.')

        if provenance is not None and not isinstance(provenance, dict):
            raise ValueError('provenance must be a JSON-safe dictionary.')
        declared = json_safe(provenance or {})

        specs = []
        x_tails = []
        y_indices = []
        imputed_lists = []
        for i, (source, xt, yt) in enumerate(zip(df_list, x_timestamp_list, y_timestamp_list)):
            if not isinstance(source, pd.DataFrame):
                raise ValueError('Input must be a pandas DataFrame.')
            if not source.columns.is_unique or not all(col in source.columns for col in _PRICE_COLS):
                raise ValueError(f'Price columns {list(_PRICE_COLS)} not found or duplicated in DataFrame.')
            if len(source) == 0:
                raise ValueError('Input DataFrame must be non-empty.')
            x_idx = _as_datetime_index(xt, 'x_timestamp')
            y_idx = _as_datetime_index(yt, 'y_timestamp')
            if len(source) != len(x_idx):
                raise ValueError('Input DataFrame must contain the same number of rows as x_timestamp; pass only historical context rows.')
            if len(y_idx) != pred_len:
                raise ValueError(f'y_timestamp length should equal pred_len={pred_len}, got {len(y_idx)}.')
            if str(x_idx.tz) != str(y_idx.tz) or y_idx[0] <= x_idx[-1]:
                raise ValueError('Forecast timestamps must follow context with the same timezone.')

            # Validate whole-second precision on full inputs before slicing consumed history.
            _format_wall_clock_iso(x_idx)
            y_wall, y_wall_iso = _format_wall_clock_iso(y_idx)

            if len(source) > self._max_context:
                df_tail = source.iloc[-self._max_context:]
                x_tail = x_idx[-self._max_context:]
            else:
                df_tail = source
                x_tail = x_idx

            x_wall, x_wall_iso = _format_wall_clock_iso(x_tail)
            if y_wall[0] <= x_wall[-1]:
                raise ValueError('Local wall-clock forecast timestamps must strictly follow context timestamps.')

            values, imputed = _extract_series_values(df_tail)
            spec = {
                'id': f's{i}',
                'timestamps': x_wall_iso,
                'values': values,
                'future_timestamps': y_wall_iso,
                'sample_count': sample_count,
                'seed': resolved_seed,
                'sampling': {
                    'temperature': temperature,
                    'top_k': top_k,
                    'top_p': top_p,
                    'generator': self._generator,
                },
            }
            if chunk_size is not None:
                spec['chunk_size'] = chunk_size
            if timeframes is not None:
                spec['timeframe'] = timeframes[i]

            specs.append(spec)
            x_tails.append(x_tail)
            y_indices.append(y_idx)
            imputed_lists.append(imputed)

        per_series_results = []
        request_ids = []
        for start in range(0, len(specs), _MAX_NATIVE_BATCH):
            chunk_specs = specs[start:start + _MAX_NATIVE_BATCH]
            request_id = f'native-predictor-{secrets.token_hex(8)}'
            request_ids.append(request_id)
            request = {
                'schema_version': 1,
                'request_id': request_id,
                'use_cache': use_cache,
                'series': chunk_specs,
            }
            chunk_map = self._engine.forecast_results(request, provenance=declared)
            for spec in chunk_specs:
                per_series_results.append(chunk_map[spec['id']])

        raw_paths = np.concatenate([res.raw_paths for res in per_series_results], axis=0).astype(np.float32, copy=False)
        repaired_paths = np.concatenate([res.repaired_paths for res in per_series_results], axis=0).astype(np.float32, copy=False)

        base_meta = dict(per_series_results[0].metadata)
        base_meta.pop('forecast_timestamp_timezones', None)
        base_meta['request_id'] = request_ids[0]
        if len(request_ids) > 1:
            base_meta['request_ids'] = request_ids
        base_meta['checkpoints'] = _merge_checkpoint_identities(
            base_meta['checkpoints'], self._pinned_checkpoints
        )

        combined_series = []
        for i, (res, x_tail, y_idx, imputed) in enumerate(zip(per_series_results, x_tails, y_indices, imputed_lists)):
            entry = dict(res.metadata['series'][0])
            orig_context = [t.isoformat() for t in x_tail]
            orig_forecast = [t.isoformat() for t in y_idx]
            tz_str = str(y_idx.tz)
            entry['context_timestamps'] = orig_context
            entry['forecast_timestamps'] = orig_forecast
            entry['timezone'] = tz_str
            entry['timestamp_sha256'] = content_hash({
                'context': orig_context,
                'forecast': orig_forecast,
                'timezone': tz_str,
            })
            entry['imputed'] = imputed
            if timeframes is not None:
                entry['timeframe'] = timeframes[i]
                entry['timeframe_id'] = timeframe_id(timeframes[i])
            if 'chunks' in res.metadata.get('sampling', {}):
                entry['chunks'] = res.metadata['sampling']['chunks']
            combined_series.append(entry)

        base_meta['series'] = combined_series
        if supported:
            base_meta['conditioning'] = {
                'kind': 'additive_timeframe_embedding',
                'registry': dict(TIMEFRAME_IDS),
                'supported_timeframes': list(supported),
                'timeframes': list(timeframes),
                'joint_context_fusion': False,
            }

        timestamps = tuple(y_idx.copy(deep=True) for y_idx in y_indices)
        return ForecastResult(raw_paths, repaired_paths, timestamps, base_meta)

    def predict(self, df, x_timestamp, y_timestamp, pred_len, T=1.0, top_k=0, top_p=0.9,
                sample_count=1, verbose=False, seed=None, use_cache=False, provenance=None,
                timeframe=None, chunk_size=None):
        """Forecast one series and return the repaired-path mean DataFrame indexed by y_timestamp."""
        return self.forecast(
            df, x_timestamp, y_timestamp, pred_len, T=T, top_k=top_k, top_p=top_p,
            sample_count=sample_count, verbose=verbose, seed=seed, use_cache=use_cache,
            provenance=provenance, timeframe=timeframe, chunk_size=chunk_size,
        ).mean_frame(kind='repaired')

    def predict_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len, T=1.0,
                      top_k=0, top_p=0.9, sample_count=1, verbose=False, seed=None,
                      use_cache=False, provenance=None, timeframes=None, chunk_size=None):
        """Forecast several series and return one repaired-path mean DataFrame per series."""
        result = self.forecast_batch(
            df_list, x_timestamp_list, y_timestamp_list, pred_len, T=T, top_k=top_k, top_p=top_p,
            sample_count=sample_count, verbose=verbose, seed=seed, use_cache=use_cache,
            provenance=provenance, timeframes=timeframes, chunk_size=chunk_size,
        )
        return [result.mean_frame(i, kind='repaired') for i in range(len(df_list))]
