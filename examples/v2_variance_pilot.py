"""Run one registered variance pilot from explicit local source snapshots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kronos_ops.local_io import parse_json_strict, read_regular_bytes_nofollow
from kronos_ops.session_variance import BAR_LIMIT, SESSION_LIMIT, build_session_variance
from kronos_ops.variance_pilot import run_variance_pilot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "sessions", "bars"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("baseline-end", "train-end", "test-end", "score-as-of"):
        parser.add_argument(f"--{name}", type=int, required=True, help="UTC epoch seconds")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 22])
    parser.add_argument("--seed", type=int, default=651)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = parser.parse_args(argv)
    def read(path, limit):
        raw = read_regular_bytes_nofollow(path, max_bytes=limit)
        if raw is None:
            raise FileNotFoundError(path)
        return raw
    manifest = parse_json_strict(read(a.manifest, 64_000).decode("utf-8"), label="pilot data manifest")
    data = build_session_variance(read(a.sessions, SESSION_LIMIT), read(a.bars, BAR_LIMIT), manifest=manifest)
    report = run_variance_pilot(data, baseline_end=a.baseline_end, train_end=a.train_end,
                                test_end=a.test_end, score_as_of=a.score_as_of, horizons=tuple(a.horizons),
                                seed=a.seed, steps=a.steps, device=a.device)
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
