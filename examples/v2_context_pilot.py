"""Run a byte-pinned prepared context return experiment from local artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kronos_ops.context_snapshot import (PROTOCOL_LIMIT, SNAPSHOT_LIMIT,
                                         decode_context_protocol, decode_context_snapshot)
from kronos_ops.context_training import run_context_return_pilot
from kronos_ops.local_io import read_regular_bytes_nofollow


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "protocol"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args(argv)

    def read(path, limit):
        raw = read_regular_bytes_nofollow(path, max_bytes=limit)
        if raw is None:
            raise FileNotFoundError(path)
        return raw

    data, receipt = decode_context_snapshot(read(args.snapshot, SNAPSHOT_LIMIT), expected_sha256=args.snapshot_sha256)
    protocol, digest = decode_context_protocol(read(args.protocol, PROTOCOL_LIMIT), expected_sha256=args.protocol_sha256)
    data["protocol_sha256"] = digest
    result = run_context_return_pilot(data, **protocol)
    result["input_receipt"] = receipt
    result["protocol_sha256"] = digest
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
