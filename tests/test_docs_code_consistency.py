"""Static docs/code consistency guard.

These tests are local, read-only, and English-only. They scope a small
set of Markdown files and assert the documentation stays aligned with
the code and evidence that ship in the repository.

The checks are deliberately coarse to avoid brittle false positives:
Markdown -> module references walk only a known list of docs and
resolve any ``kronos_ops/<name>.py`` token to a real file on disk.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
KRONOS_OPS_DIR = REPO_ROOT / "kronos_ops"

SCOPED_DOCS = (
    "model-research-decision.md",
    "data-taxonomy.md",
    "checkpoint-evidence.md",
)

KRONOS_OPS_PY_REF = re.compile(r"kronos_ops/([A-Za-z0-9_]+)\.py")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_kronos_ops_module_refs_in_scoped_docs_exist() -> None:
    missing: list[tuple[str, str]] = []
    for doc_name in SCOPED_DOCS:
        path = DOCS_DIR / doc_name
        assert path.exists(), f"scoped doc missing: {doc_name}"
        body = _read(path)
        for match in KRONOS_OPS_PY_REF.finditer(body):
            module = match.group(1)
            module_file = KRONOS_OPS_DIR / f"{module}.py"
            if not module_file.exists():
                missing.append((doc_name, module))
    assert not missing, (
        f"scoped docs reference non-existent kronos_ops modules: {sorted(set(missing))}"
    )


def _assert_all_tokens_in_body(
    doc_name: str, body: str, tokens: tuple[str, ...]
) -> None:
    missing = [token for token in tokens if token not in body]
    assert not missing, (
        f"{doc_name} must mention all of these tokens: missing {missing}"
    )


def test_checkpoint_evidence_doc_pins_manifest_and_fail_closed_authorization() -> None:
    body = _read(DOCS_DIR / "checkpoint-evidence.md")
    _assert_all_tokens_in_body(
        "checkpoint-evidence.md",
        body,
        (
            "evidence/checkpoint-manifest.json",
            "kronos_ops/checkpoint_manifest.py",
            "scripts/verify_checkpoint_manifest.py",
            "checkpoint_promotion_authorized=false",
            "redistribution_authorized=false",
            "no_leakage_claim=false",
        ),
    )


def test_security_exception_retirement_records_receipt_scope() -> None:
    body = _read(DOCS_DIR / "security-exceptions.md")
    _assert_all_tokens_in_body(
        "security-exceptions.md",
        body,
        (
            "research_use_only: true",
            "checkpoint_promotion_authorized: false",
            "redistribution_authorized: false",
            "no_leakage_claim: false",
            "parity for the four pinned fixtures",
            "does not prove bit-identical behavior",
        ),
    )


def test_model_research_decision_pins_current_negative_results_and_scope() -> None:
    body = _read(DOCS_DIR / "model-research-decision.md")
    _assert_all_tokens_in_body(
        "model-research-decision.md",
        body,
        (
            "24/96 windows",
            "[17.4%, 34.5%]",
            "12/12 cells",
            "0/12 cells",
            "Log-HAR",
            "QLIKE",
            "Model Confidence Set",
            "Do not derive volatility from an averaged price path",
            "mandatory volatility benchmark baseline",
            "no-look-ahead harness control",
            "does not establish checkpoint",
            "corpus leakage clearance",
            "checkpoint_promotion_authorized=false",
            "redistribution_authorized=false",
            "no_leakage_claim=false",
            "research_use_only=true",
            "Current API note (2026-12-06)",
            "`KronosPredictor.forecast` returns",
            "`ForecastResult` with individual sampled paths",
            "returns their repaired mean as a DataFrame",
            "historical measurement and negative research decision",
        ),
    )


TRAINING_RECORD = "docs/research/2026-10-25-pretrained-gpu-training.md"


def test_training_docs_pin_v2_evidence_and_historical_limits() -> None:
    for relative in (TRAINING_RECORD, "webui/README.md", "finetune_csv/README.md"):
        body = " ".join(_read(REPO_ROOT / relative).split())
        _assert_all_tokens_in_body(
            relative,
            body,
            (
                "validation-price-v2",
                "validation_origins_per_timeframe",
                "256",
                "32–1024",
                "T=0.6",
                "top_p=0.9",
                "10 sampled paths",
                "paired bootstrap CI95",
                "2,000 resamples",
                "at least 32 origins",
                "W1/MN1 are exploratory, report-only",
                "CI95 upper bound",
                "CI95 lower bound",
                "beats_persistence",
                'approved=false',
                'price_gate="not_applied"',
                "not an unseen holdout",
            ),
        )
    record = _read(REPO_ROOT / TRAINING_RECORD)
    for token in ("1,554", "9/9", "1.189", "1.145", "4,000", "45.25–46.35%"):
        assert token in record
    assert "not a measured false-rejection rate" in record
