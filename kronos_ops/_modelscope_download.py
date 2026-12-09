"""Private worker for anonymous public ModelScope downloads.

Only modelscope_loader starts this worker. A child environment disables the
SDK's metadata/peer-region probes without changing the calling process.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys


def download(arguments):
    result_file = Path(arguments["result_file"])
    try:
        from modelscope_hub import HubApi, HubConfig
    except ImportError:
        result_file.write_text(json.dumps({"missing_dependency": True}), encoding="utf-8")
        return

    config = HubConfig(endpoint="https://modelscope.cn", token="",
                       config_dir=Path(arguments["config_dir"]))
    snapshot = HubApi(config=config).download_repo(
        arguments["repo_id"], "model", revision=arguments["revision"],
        cache_dir=arguments["cache_dir"],
        allow_patterns=["config.json", "model.safetensors"],
    )
    result_file.write_text(json.dumps(str(snapshot)), encoding="utf-8")


if __name__ == "__main__":
    download(json.loads(sys.argv[1]))
