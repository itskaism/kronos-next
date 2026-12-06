# Verification scope (2026-10-24 and 2026-10-25)

Maintainer research record from the private development phase, moved from the
README on 2026-12-06. The figures are as recorded on those dates.

Local verification on 2026-10-24 used the frozen Python 3.12 environment with
PyTorch 2.13.0+cu130. The offline suite passed, as did 14 pinned-checkpoint
reference cases and four hand-computed controls. The independent reference
uses each checkpoint's stored RoPE frequencies instead of regenerating them
with a differently rounded FP32 formula; parity tolerances are unchanged.
[CI](../../.github/workflows/tests.yml) covers Python 3.11–3.12, isolated wheel builds
and installed-package smoke checks, and strict dependency audits including
every extra.

All four training entry points ran on one RTX 4090. Eighteen interrupted/resumed
comparisons across six training configurations matched the uninterrupted state
bitwise. Checks also exercised LoRA, selected-best artifact recovery, and four
ONNX graphs. Earlier browser verification covered 318 path bars.

The four-timeframe research matrix completed 96/96 model-fold runs: 64 CUDA
adaptations and 32 pretrained-mode evaluations, shared across 192/192 strategy
trials and 384/384 validation trial-folds. All 16 selected holdout seed-trials
completed; replaying the consumed holdout was refused. This synthetic control
used permissive selection gates to exercise the workflow, not to qualify a
trading strategy.

Earlier GPU and ONNX acceptance used synthetic bars and small locally initialized
checkpoints. The pinned upstream checkpoint cases establish mathematical
parity, not forecast quality. These checks do not establish market calibration,
physical multi-GPU correctness, long-running training stability, or alpha. Test
warnings remain visible; this is not an authenticated public trading service.

The 2026-10-25 policy repair passed 3,718 offline cases with CUDA hidden
(21 skips, 31 external-checkpoint/package cases deselected). Separate targeted
checks exercised real CUDA schema3 resume; a controlled-selection, real-optimizer
test proved that the exported best weights match the selected epoch and differ
from later optimizer weights, including resume after selection. Browser checks
submitted the real CUDA run and forecast all nine schema3 datasets with the
unchanged pretrained baseline. These are execution/integrity checks, not evidence
that the new training runs improved forecast quality.
