from __future__ import annotations

from pathlib import Path

import pytest


def test_config_hash_is_canonical_for_yaml_order(tmp_path: Path):
    from kronos_ops.config_hash import hash_config_file, hash_mapping

    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    first.write_text(
        """
model:
  name: Kronos-small
  context: 512
training:
  batch_size: 8
  lr: 0.001
""".strip(),
        encoding="utf-8",
    )
    second.write_text(
        """
training:
  lr: 0.001
  batch_size: 8
model:
  context: 512
  name: Kronos-small
""".strip(),
        encoding="utf-8",
    )

    assert hash_config_file(first) == hash_config_file(second)
    assert hash_mapping({"b": 2, "a": [1, 2]}) == hash_mapping({"a": [1, 2], "b": 2})


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ('{"model":"first","model":"second"}', "duplicate key"),
        ('{"learning_rate":NaN}', "non-finite"),
    ],
)
def test_json_config_hash_rejects_ambiguous_json(
    tmp_path: Path, payload: str, match: str
) -> None:
    from kronos_ops.config_hash import hash_config_file

    path = tmp_path / "config.json"
    path.write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        hash_config_file(path)
