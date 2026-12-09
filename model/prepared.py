"""Reusable input computation over caller-owned, unchanged native models."""
from __future__ import annotations

from kronos_ops.checkpoint_pairing import require_pair


def _signature(predictor):
    """Catch ordinary tensor updates, replacements, device moves and input settings.

    As with pin_checkpoint_identity, callers own the fixed-weight/configuration
    invariant. Arbitrary private changes or .data writes are outside the contract.
    """
    versions = tuple((id(root), tuple(
        (name, id(value), value.data_ptr(), value._version, str(value.device),
         str(value.dtype), tuple(value.shape))
        for name, value in root.state_dict(keep_vars=True).items()))
        for root in (predictor.model, predictor.tokenizer))
    return (versions, predictor.max_context, predictor.clip, str(predictor.device),
            tuple(predictor.model.timeframes), predictor.model.s1_bits, predictor.model.s2_bits,
            predictor.model.n_heads, predictor.model.n_layers,
            predictor.tokenizer.s1_bits, predictor.tokenizer.s2_bits, predictor.tokenizer.n_heads)


class PreparedForecast:
    """Input/token snapshot referencing the original predictor, without copying it.

    Create with predictor.prepare/prepare_batch. Only sampling parameters may
    change between draws. Do not train, mutate or concurrently use its modules.
    """

    def __init__(self, predictor, df_list, x_timestamp_list, y_timestamp_list, pred_len, *,
                 use_cache=False, provenance=None, timeframes=None):
        from model.kronos import Kronos, KronosTokenizer

        if not isinstance(predictor.model, Kronos) or not isinstance(predictor.tokenizer, KronosTokenizer):
            raise ValueError("Prepared forecasts require native PyTorch Kronos models; ONNX is unsupported.")
        if not isinstance(use_cache, bool):
            raise ValueError("use_cache must be boolean.")
        require_pair(predictor.model, predictor.tokenizer)
        self._predictor = predictor
        self._signature = _signature(predictor)
        self._use_cache = use_cache
        self._inputs = predictor._prepare_forecast_inputs(
            df_list, x_timestamp_list, y_timestamp_list, pred_len,
            provenance=provenance, timeframes=timeframes)
        self._generation = predictor._prepare_generation(self._inputs, use_cache)
        self._identities = {"model": predictor._checkpoint_identity(predictor.model),
                            "tokenizer": predictor._checkpoint_identity(predictor.tokenizer)}
        self._check()

    def _check(self):
        if self._predictor is None:
            raise RuntimeError("Prepared forecast is closed.")
        if self._signature != _signature(self._predictor):
            raise RuntimeError("Predictor state changed; prepare the input again after changing weights or settings.")
        return self._predictor

    def forecast(self, *, T=1.0, top_k=0, top_p=0.9, sample_count=1, verbose=False, seed=None):
        predictor = self._check()
        try:
            return predictor._forecast_prepared(
                self._inputs, T, top_k, top_p, sample_count, verbose, seed, self._use_cache,
                generation=self._generation, identities=self._identities)
        finally:
            self._check()

    def close(self):
        """Release this input's cached tensors and its predictor reference."""
        self._predictor = self._inputs = self._generation = self._identities = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()
