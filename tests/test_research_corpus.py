import hashlib
import json

import pytest

from kronos_ops.research_corpus import decode_corpus_manifest, verify_corpus_shard


def sha(b):
    return hashlib.sha256(b).hexdigest()


def manifest():
    rows = []
    for i, layer in enumerate(("bronze", "silver", "gold")):
        data = layer.encode()
        rows.append(dict(id=layer, layer=layer, format="parquet", sha256=sha(data),
                         size_bytes=len(data), instrument="EURUSD", domain="forex", timeframe="H1",
                         source="fixture", rights_reference="declared test rights", kind="market",
                         availability_basis="observed", captured_at=100+i,
                         parents=[] if i == 0 else [rows[-1]["id"]]))
    return {"schema_version": 1, "shards": rows}


def decode(obj):
    raw = json.dumps(obj).encode()
    return decode_corpus_manifest(raw, expected_sha256=sha(raw))


def test_manifest_is_order_independent_for_lineage_and_verifies_each_payload():
    obj = manifest()
    obj["shards"].reverse()
    m = decode(obj)
    assert len(m.shards) == 3
    receipt = verify_corpus_shard(m, "gold", b"gold")
    assert receipt["manifest_sha256"] == m.sha256 and receipt["layer"] == "gold"
    assert not receipt["rights_verified"] and not receipt["semantics_verified"]
    for key, payload in (("gold", b"gOld"), ("gold", b"gold!"), ("absent", b"gold")):
        with pytest.raises(ValueError):
            verify_corpus_shard(m, key, payload)


def test_manifest_digest_and_strict_json():
    raw = json.dumps(manifest()).encode()
    with pytest.raises(ValueError):
        decode_corpus_manifest(raw + b" ", expected_sha256=sha(raw))
    raw = b'{"schema_version":1,"schema_version":1,"shards":[]}'
    with pytest.raises(ValueError):
        decode_corpus_manifest(raw, expected_sha256=sha(raw))


@pytest.mark.parametrize("kind", ["id", "duplicate_id", "duplicate_payload", "missing_parent", "cycle",
                                 "skip_layer", "upgrade", "kind", "capture", "rights", "size", "schema"])
def test_invalid_manifest_rejected(kind):
    obj = manifest(); b, s, g = obj["shards"]
    if kind == "id":
        b["id"] = "../path"
    elif kind == "duplicate_id":
        s["id"] = b["id"]
    elif kind == "duplicate_payload":
        s["sha256"] = b["sha256"]
    elif kind == "missing_parent":
        g["parents"] = ["missing"]
    elif kind == "cycle":
        s["parents"] = ["gold"]
    elif kind == "skip_layer":
        g["parents"] = ["bronze"]
    elif kind == "upgrade":
        b["availability_basis"] = "assumed"
    elif kind == "kind":
        b.update(kind="synthetic", availability_basis="synthetic")
    elif kind == "capture":
        g["captured_at"] = 0
    elif kind == "rights":
        s["rights_reference"] = ""
    elif kind == "size":
        b["size_bytes"] = True
    else:
        obj["schema_version"] = True
    with pytest.raises(ValueError):
        decode(obj)


def test_assumed_lineage_can_remain_assumed():
    obj = manifest()
    for shard in obj["shards"]:
        shard["availability_basis"] = "assumed"
    assert verify_corpus_shard(decode(obj), "gold", b"gold")["availability_basis"] == "assumed"
