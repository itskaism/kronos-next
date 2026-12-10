"""Optional reusable native backend. The process client remains available for isolation."""
import json

from .rust_client import _validate_response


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
