"""Forecast from a retained V2 research bundle, then score frozen receipts separately."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kronos_ops.context_outcomes import score_context_forecasts
from kronos_ops.context_replay import forecast_context_candidate
from kronos_ops.context_snapshot import SNAPSHOT_LIMIT
from kronos_ops.local_io import parse_json_strict, read_regular_bytes_nofollow


BUNDLE_LIMIT = 3_100_000


def _read(path, limit):
    raw = read_regular_bytes_nofollow(Path(path), max_bytes=limit)
    if raw is None:
        raise FileNotFoundError(path)
    return raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    predict = sub.add_parser("forecast", help="replay without outcome labels")
    for name in ("bundle", "bundle-sha256", "snapshot", "snapshot-sha256"):
        predict.add_argument(f"--{name}", required=True)
    predict.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    score = sub.add_parser("score", help="compare exact frozen forecast receipts")
    score.add_argument("--forecast", nargs=3, metavar=("NAME", "PATH", "SHA256"), action="append", required=True)
    score.add_argument("--outcomes", required=True)
    score.add_argument("--outcomes-sha256", required=True)
    score.add_argument("--score-as-of", required=True, type=int)
    score.add_argument("--baseline", required=True)
    args = parser.parse_args(argv)
    if args.command == "forecast":
        bundle = parse_json_strict(_read(args.bundle, BUNDLE_LIMIT).decode("utf-8"), label="research bundle")
        result = forecast_context_candidate(bundle, expected_bundle_sha256=args.bundle_sha256,
                                            snapshot=_read(args.snapshot, SNAPSHOT_LIMIT),
                                            expected_snapshot_sha256=args.snapshot_sha256, device=args.device)
    else:
        if not 1 <= len(args.forecast) <= 16 or len({row[0] for row in args.forecast}) != len(args.forecast):
            parser.error("require 1..16 uniquely named forecast receipts")
        forecasts = {name: (_read(path, SNAPSHOT_LIMIT), digest) for name, path, digest in args.forecast}
        result = score_context_forecasts(forecasts, outcomes=_read(args.outcomes, SNAPSHOT_LIMIT),
                                         outcomes_sha256=args.outcomes_sha256, score_as_of=args.score_as_of,
                                         baseline=args.baseline)
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
