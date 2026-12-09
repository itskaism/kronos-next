"""Optional reusable native backend. The process client remains available for isolation."""
import json

from .rust_client import _validate_response


class NativeForecastEngine:
    """Load a local predictor/tokenizer once; forecast independent schema-v1 batches."""

    def __init__(self, model_dir, tokenizer_dir, *, device='cpu', max_context=512, clip=5.):
        import torch  # Register the application's libtorch before loading the extension.
        if torch.__version__.split('+')[0] != '2.13.0':
            raise RuntimeError('native inference requires torch 2.13.0')
        from _kronos_native import NativeEngine
        self._engine = NativeEngine(model_dir, tokenizer_dir, device=device, max_context=max_context, clip=clip)

    def forecast(self, request):
        payload = json.dumps(request, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
        return _validate_response(json.loads(self._engine.forecast_json(payload)), request)
