# Reproducible predictor ablations

`finetune.utils.ablation` declares a finite paired study and retains every trial
outcome. It does not launch training, tune on the final holdout or automatically
select a winner. The command-line interface is available without CUDA:

```bash
python -m finetune.utils.ablation plan --spec /private/spec.json --output /private/study.json
python -m finetune.utils.ablation record --manifest /private/study.json --ledger /private/trials.jsonl --result /private/result.json
python -m finetune.utils.ablation summary --manifest /private/study.json --ledger /private/trials.jsonl
```

`spec.json` is the keyword object for `build_training_ablation`:

| Field | Meaning |
| --- | --- |
| `base_config` | The resolved CSV/Qlib-style experiment configuration, with a `training` object and one frozen tokenizer |
| `arms` | Two to 32 named dictionaries of predictor option changes |
| `seeds` | One shared, distinct seed list; every arm receives every seed |
| `max_optimizer_steps` | A positive budget, copied to every trial's `training.stop_after_step` |
| `identities` | Full data, split, evaluation cohort, tokenizer state, predictor state SHA-256 values and full code revision |
| `evaluation` | Target, primary metric, declared baseline names and `selection_region: development` |

For example, compare `sampled: {s1_conditioning: sampled}` with
`teacher: {s1_conditioning: teacher_forced}` using seeds `[17, 18, 19]` and the
same optimizer budget. Other allowed axes are predictor precision, learning
rate, LoRA rank/alpha/targets/layers and tokenizer cache limits. Resolve one
question at a time; a large grid does not become statistically free because a
tool can enumerate it. Duplicate effective arms and per-arm seed changes fail.

The identity keys are `data_sha256`, `split_sha256`,
`evaluation_cohort_sha256`, `tokenizer_state_sha256`,
`predictor_state_sha256` and `code_revision`. Supply hashes from the actual
source/split/cohort and exact checkpoint identities. The planner labels these
**caller-declared hashes**: syntax validation is not independent verification
of corpus membership, source rights or correct data construction.

The required baseline depends on `evaluation.target`: `persistence` for
`price`, `train_up_rate` for `direction`, `log_har` for `volatility`, and
`historical_quantiles` for `quantiles`. Additional baselines are welcome.
`evaluation.primary_metric` names the metric every completed candidate and
baseline must provide. Use the existing paired evaluation pipeline to compute
them on the declared origins; the ledger does not calculate a trading return
or turn token CE into forecast evidence.

## Running and recording

Every trial in `study.json` contains its resolved configuration, seed and hash.
Run each from the same declared starting checkpoints, using a separate output
directory per `trial_id`. The planner does not choose filesystem paths or
launch workers. Preserve the declared training/data settings when adapting the
configuration to CSV or Qlib entry points. An optimizer-step stop may occur
before epoch-end validation, so evaluate the saved candidate through the same
declared evaluator rather than inventing a score. Resume only that same trial.

`result.json` contains `trial_id`, `status`, `metrics`, `baseline_metrics`,
`artifacts`, optional `resources` and an explicit `evidence_kind` of `synthetic`
or `market`. A completed outcome requires the primary metric for the candidate
and every declared baseline, plus at least one existing local report file.
Artifact bytes are hashed when recorded. Resource measurements may include
device/runtime, elapsed time and peak VRAM; they remain caller-reported
measurements, not independently benchmarked facts. Label fixtures `synthetic`.

Failed or skipped trials require a reason and no performance metrics. The
append-only, file-locked JSONL ledger refuses unknown or duplicate trial IDs,
changed manifests, broken hash chains and nonfinite metrics. The summary keeps
unrecorded, failed and skipped seeds visible instead of ranking only successful
seeds. Hashes detect accidental change; someone who can rewrite the whole
ledger can also rewrite its hashes. Keep the manifest and ledger in your normal
reviewed experiment history.

Study completeness is not statistical significance. Use paired dependence-aware
intervals, nested selection and a separate untouched final holdout. Declaring a
study after inspecting its results does not make it preregistered. These helpers
provide an auditable record; they do not change the repository's existing
forecast-quality or promotion decision.
