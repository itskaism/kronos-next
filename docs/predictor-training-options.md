# Predictor training options

Both CSV and Qlib predictor trainers accept `s1_conditioning`. CSV users set it
under `training` in YAML; Qlib users set the same key in their JSON overrides.
The default, `sampled`, preserves the historical training objective: S2 is
conditioned on an S1 token sampled from detached model probabilities.
`teacher_forced` conditions S2 on the true S1 token at the same target step:

```yaml
training:
  s1_conditioning: teacher_forced
```

Teacher forcing implements the conditional factor in
`p(s1, s2 | history) = p(s1 | history) * p(s2 | history, s1)`.
It does not expose future steps to attention or change the target ownership
mask. Forecast rollout still samples its own S1 tokens.

Validation token CE now always uses true S1 in **both** trainers, including
ordinary single-file CSV training. This removes S1 sampling noise from that
diagnostic. Historical Qlib/single-file CSV validation CE and checkpoint
selection are therefore not directly comparable. Managed price-based selection
continues to evaluate actual forecast rollouts; token CE is only diagnostic.

The resolved training and validation policies are bound to exact-resume
identity and included in `training_options.json` beside inference weights.
Changing policy requires a new run. Predictor checkpoints created before this
identity was recorded cannot be resumed with this trainer; their inference
weights remain usable as a new run's starting point. Tokenizer recovery is
unchanged.

For an ablation, fix windows, splits, seed list, optimizer-step budget and
decoding, then compare the two training policies on paired later forecast
origins. Report all declared seeds and compare with untouched pretrained weights
and persistence (or the target's stronger baseline). Deterministic likelihood
is not evidence of forecasting improvement. No quality or speed improvement is
claimed by introducing this option.

## Predictor precision

`predictor_precision: fp32` remains the default. `bf16` enables CUDA autocast
for predictor training forward and loss only. It requires native BF16 support
on the selected CUDA device and fails before data loading if unavailable;
there is no emulation or CPU fallback.

```yaml
training:
  s1_conditioning: sampled
  predictor_precision: bf16
```

Model parameters and AdamW state remain FP32. The frozen tokenizer runs in FP32
outside autocast: small numerical changes around binary quantizer boundaries
can change token identities. Validation token CE and forecast rollouts remain
FP32 so a candidate is assessed with the ordinary inference arithmetic.
BF16 does not use an FP16 gradient scaler. Exact resume binds the resolved
precision policy; changing precision requires a new experiment.

Measure optimizer-step latency, peak VRAM and throughput on the actual GPU,
along with finite gradients, later forecast metrics and pause/resume behavior.
The CUDA test is skipped on machines without native BF16. CPU objective tests
and capability-rejection tests are not GPU performance evidence. No speed or
accuracy improvement is asserted without those measurements.

## LoRA target selection

`adapter_targets` optionally lists projection leaf names from `q_proj`,
`k_proj`, `v_proj`, `out_proj`, `w1`, `w2`, `w3`. `adapter_layers` optionally
lists zero-based indices of predictor transformer blocks:

```yaml
training:
  adapter_rank: 8
  adapter_alpha: 8
  adapter_targets: [q_proj, v_proj]
  adapter_layers: [2, 3]
```

Omitting both filters retains the historical set of attention, feed-forward and
dependency-layer adapters. An explicit block list selects **only** those
transformer blocks, excluding the separate dependency layer. Every requested
module name must match; unsupported names, duplicate/out-of-range blocks, empty
lists and filters with rank zero fail before the model is frozen or modified.
Timeframe embeddings retain their existing trainable behavior on conditioned
models. `adapter_lineage.json` records both requested filters and every resolved
module path; exact resume also binds these settings.

Use a small declared grid (for example rank 4/8 and attention-only versus
attention-plus-FFN) after fixing the data/selection protocol. More trainable
parameters are not evidence of a better forecast. Merge tests check inference
algebra; real-data comparisons are still required to choose a target set.

## Exact frozen-tokenizer cache

`token_cache_max_bytes: 0` disables caching by default. A positive value enables
an in-memory, per-process LRU cache of frozen tokenizer outputs, limited by both
CPU token payload bytes and `token_cache_max_entries` (default 128, maximum 4096).
This is most relevant to repeated deterministic validation batches; shuffled
training batches may have few hits.

```yaml
training:
  token_cache_max_bytes: 67108864  # 64 MiB of retained CPU token tensors per rank
  token_cache_max_entries: 128
```

The unit is the **entire exact normalized window batch**, including row order,
shape, strides and device. Keys bind source/cohort hashes, lookback/clip policy,
tokenizer weights/architecture and runtime arithmetic. Global one-token-per-bar
caching is invalid because normalization depends on each lookback. Reusing a
cached window under a different batch shape is also deliberately avoided.

Cached outputs are cloned before returning them. Changing tokenizer weights,
dtype, training mode or gradient ownership fails before serving an entry. Each
lookup verifies a full tokenizer state hash, including writes that bypass tensor
version counters. This and copying normalized inputs to CPU have a real cost;
measure end-to-end runtime and hit/miss counters before enabling the cache for
a study. The budget covers retained token tensors, not model weights, Python
metadata or temporary hashing/encoding buffers; the entry cap bounds metadata
growth. Cache entries are never written to disk and are rebuilt after resume.
Epoch-end recovery metrics include cache counters. The cache is an optional
engineering experiment, not a reported speedup.

Each lookup also checks the captured constructor configuration and stable module
settings, so non-tensor attention/configuration changes cannot serve stale
tokens. Normal RoPE table growth is permitted; its allocation-length counter
does not change the tokenizer's semantics.

## Exact exported tokenizer pairing

Predictor training binds the full frozen tokenizer state, initial predictor
state and both constructor configurations. Exports add a schema-2
`checkpoint_pairing` object to `training_options.json`, with the SHA-256 of the
actual exported predictor (merged weights for LoRA) and the frozen tokenizer,
plus the constructor-configuration digest for each. Constructor options such as
dropout probabilities are not represented by named tensor state; changing
those probabilities changes training even when the tensor bytes are identical.
The `named_tensors_sha256_v1` recipe is the existing exact-resume state digest:
sorted state names, dtype/shape identity and contiguous tensor bytes. The
`constructor_config_sha256_v1` recipe hashes compact sorted JSON containing the
native class name and the Hugging Face mixin's captured constructor arguments
and defaults; JSON normalizes tuples and lists. These identities are also part
of exact-resume training options. Schema-1 sidecars from earlier exports bind
only named tensor state and retain that weaker, explicit meaning. LoRA
exports retain base lineage and resolved adapter targets as well. Ordinary
upstream checkpoints without a training sidecar remain valid inputs.
