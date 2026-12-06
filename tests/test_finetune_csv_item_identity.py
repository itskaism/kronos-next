"""What one item of the single-file CSV dataset is, pinned bit for bit.

The digests were recorded from the implementation that builds every item from the pandas frame.  Any
change to the normalisation, clipping, the context-row loss mask, the padding rule, dtypes, shapes or
the train-window rotation across epochs changes a digest; so does any change to ``cohort_identity``,
which a run started earlier needs to resume.  Made-up bars.
"""
import hashlib

import numpy as np
import pandas as pd
import pytest

from finetune_csv.finetune_base_model import CustomKlineDataset
from finetune_csv.multitimeframe import EPOCH_SEED_STRIDE

ROWS = 900
EPOCHS = (0, 3, 2 * EPOCH_SEED_STRIDE)
CONTRACT = {
    "instrument": "XAUUSD", "market_type": "cfd", "feed": "project-generated synthetic test bars",
    "quote_convention": "mid", "price_unit": "synthetic price units",
    "timezone": "UTC", "bar_timestamp": "close", "bar_interval": "5min",
    "volume": "tick_count", "amount": "absent", "missing_feature_encoding": "zero_sentinel",
}
TIME_SPLIT = {"split_mode": "time", "train_end_time": "2024-01-02 12:00:00",
              "val_end_time": "2024-01-03 00:00:00", "test_end_time": "2024-01-03 23:00:00"}
RATIO_SPLIT = {"train_ratio": .6, "val_ratio": .2, "test_ratio": .2}

# name: (with contract, split arguments, lookback, predict, boundary context, kinds)
CASES = {
    "ratio": (False, RATIO_SPLIT, 20, 5, True, ("train", "val", "test")),
    "ratio_no_context": (False, RATIO_SPLIT, 20, 5, False, ("val", "test")),
    "ratio_long_lookback": (False, RATIO_SPLIT, 160, 8, True, ("train", "val")),
    "time_contract": (True, TIME_SPLIT, 24, 6, True, ("train", "val", "test")),
    "time_contract_no_context": (True, TIME_SPLIT, 24, 6, False, ("val", "test")),
}

EXPECTED = {
    "ratio/train": {
        "cohort": "1e4e8cb352158035ec70cfc2a8f8f88b2bd65f27065d9b6fb91ddc0ada317336",
        "samples": 515,
        "items": ["e5db5765ca9ac3651da89016146e8012219d61eb1397f56267da58884b1e11ad",
                  "33d3d29e3d1672aa562185fdecdc1da6a3afd85ffa75a656abcec8b31010c56b",
                  "d35fafb33a6d52873d2d78e97e5c90ba8d80581bff49d6bf3c8ee125b6a76972"],
    },
    "ratio/val": {
        "cohort": "0ecedafd801f91d42182b2f08a7110e4ffc37b918413411f5d3d43594aea958f",
        "samples": 175,
        "items": ["15d7291e042b02acef820dd628ec08da017cfd66863b14c01e73455677bee929",
                  "15d7291e042b02acef820dd628ec08da017cfd66863b14c01e73455677bee929",
                  "15d7291e042b02acef820dd628ec08da017cfd66863b14c01e73455677bee929"],
    },
    "ratio/test": {
        "cohort": "5412d4ec0f8008432aa3110ae10d5497edb3ef6ce138f94f38fb5d542c18ce38",
        "samples": 175,
        "items": ["0038910c0b81786d75b1c6674d452d53b226ca9f0abdcb364bcba674680e3de8",
                  "0038910c0b81786d75b1c6674d452d53b226ca9f0abdcb364bcba674680e3de8",
                  "0038910c0b81786d75b1c6674d452d53b226ca9f0abdcb364bcba674680e3de8"],
    },
    "ratio_no_context/val": {
        "cohort": "8413833d2cfcf94831fe14c696393f1c5bca2859e28c50409e61018998a1238a",
        "samples": 155,
        "items": ["f3439be96f6cccf62c6dfc0b68eb87a0377baab40554a2c6ada07cbc4e0c5666",
                  "f3439be96f6cccf62c6dfc0b68eb87a0377baab40554a2c6ada07cbc4e0c5666",
                  "f3439be96f6cccf62c6dfc0b68eb87a0377baab40554a2c6ada07cbc4e0c5666"],
    },
    "ratio_no_context/test": {
        "cohort": "e321032e96908c025961ffa5c9055a484b5dd4379e645924ea2209615e5e8b09",
        "samples": 155,
        "items": ["260d1c22fec232023f04d02ab757a0159f5c0adf39d5d1c892dacd80100873d0",
                  "260d1c22fec232023f04d02ab757a0159f5c0adf39d5d1c892dacd80100873d0",
                  "260d1c22fec232023f04d02ab757a0159f5c0adf39d5d1c892dacd80100873d0"],
    },
    "ratio_long_lookback/train": {
        "cohort": "6041546a23ff0f3d6ead9f47beb13dd6cc6047c823171877f58c86d3a01b8613",
        "samples": 372,
        "items": ["729d9e8637ee37c0df3993803cbb2386894554f53ce0917886448a95f7ab161b",
                  "c4c644fe759c0a11593b27b33b38436046db6d9a04ad21eca8fb385f8b49f9ac",
                  "9907ce1396fa7d492d3db40ae40c4d93ffb41eceb18b0967bb8f29367b4773c9"],
    },
    "ratio_long_lookback/val": {
        "cohort": "e585600b0a4b2e8542cc65bc38230570d200033800a9047d581ca41ca4c1e7bd",
        "samples": 172,
        "items": ["b95aa1d6beb855142046e8946c4a34b1dec156bc8844cfc41241202d9778c553",
                  "b95aa1d6beb855142046e8946c4a34b1dec156bc8844cfc41241202d9778c553",
                  "b95aa1d6beb855142046e8946c4a34b1dec156bc8844cfc41241202d9778c553"],
    },
    "time_contract/train": {
        "cohort": "40fa0db6f11ae21665401ffe7a4e7eaed7436a6bfd17225ee8f7340a0f574051",
        "samples": 403,
        "items": ["4b8df49a78a96fca8a2758e6efc41131bb87d3fa40c28cbca963c88ecce91ded",
                  "ec4c263931a193dac5656304ee312fc4fc4585fe05b1b94c168526d31b323865",
                  "65807a3ada894560cd52549d0db794b06174045d74b433e8980a0f9575e74662"],
    },
    "time_contract/val": {
        "cohort": "a8a653d359856315703d52e33018b59aea6c8b3dbfefa6a6bfa856dab3efd38a",
        "samples": 138,
        "items": ["c3b04f3348ee703ec703392efc8a966c8ff3ac0a72449e1bf769209ff0e8c1c7",
                  "c3b04f3348ee703ec703392efc8a966c8ff3ac0a72449e1bf769209ff0e8c1c7",
                  "c3b04f3348ee703ec703392efc8a966c8ff3ac0a72449e1bf769209ff0e8c1c7"],
    },
    "time_contract/test": {
        "cohort": "c0d50e481697e5be12043eb30c6d0b6bb9fed1567afedc51e7032fc624776989",
        "samples": 270,
        "items": ["f059a4d3c89cace4bd3d1cb9e87c3ca9278ca0e6256f0830a99e1684720e1222",
                  "f059a4d3c89cace4bd3d1cb9e87c3ca9278ca0e6256f0830a99e1684720e1222",
                  "f059a4d3c89cace4bd3d1cb9e87c3ca9278ca0e6256f0830a99e1684720e1222"],
    },
    "time_contract_no_context/val": {
        "cohort": "c778271ddf6cccdf112cd3b78f9c76a8c011e0e655ea417980efbb417a0f9bdd",
        "samples": 114,
        "items": ["5f2c3f3587425390c96bc177c626ad29facc23c41bd22b5d6cdb7c6e767f4d41",
                  "5f2c3f3587425390c96bc177c626ad29facc23c41bd22b5d6cdb7c6e767f4d41",
                  "5f2c3f3587425390c96bc177c626ad29facc23c41bd22b5d6cdb7c6e767f4d41"],
    },
    "time_contract_no_context/test": {
        "cohort": "eb2d719df23f68eeaec57bc9bb3daf27685ce201c36210f5ef0ab1489e8c8cd1",
        "samples": 246,
        "items": ["ba836764e54c03851c553f51def8b76c8fe83e5f87491e447e7c743743890551",
                  "ba836764e54c03851c553f51def8b76c8fe83e5f87491e447e7c743743890551",
                  "ba836764e54c03851c553f51def8b76c8fe83e5f87491e447e7c743743890551"],
    },
}


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    rng = np.random.default_rng(15)
    close = np.round(2000 + np.cumsum(rng.normal(0, 1.5, ROWS)), 2)
    open_ = np.round(close + rng.normal(0, .5, ROWS), 2)
    high = np.round(np.maximum(open_, close) + rng.uniform(0, 2, ROWS), 2)
    low = np.round(np.minimum(open_, close) - rng.uniform(0, 2, ROWS), 2)
    volume = rng.integers(1, 500, ROWS)
    frame = pd.DataFrame({"timestamps": pd.date_range("2024-01-01", periods=ROWS, freq="5min"),
                          "open": open_, "high": high, "low": low, "close": close, "volume": volume})
    folder = tmp_path_factory.mktemp("item-identity")
    observed = frame.assign(amount=np.round(close * volume, 2))
    observed.to_csv(folder / "generic.csv", index=False)
    frame.to_csv(folder / "contract.csv", index=False)  # no amount column: declared absent
    return {False: folder / "generic.csv", True: folder / "contract.csv"}


def tensor_digest(digest, tensor):
    array = tensor.numpy()
    digest.update(f"{array.dtype.str}{array.shape}".encode())
    digest.update(np.ascontiguousarray(array).tobytes())


def item_digest(dataset, epoch):
    dataset.set_epoch_seed(epoch)
    count = len(dataset)
    indices = sorted({0, 1, count // 3, count // 2, count - 2, count - 1})
    digest = hashlib.sha256()
    for index in [*indices, (count // 2, True), (0, True)]:
        for tensor in dataset[index]:
            tensor_digest(digest, tensor)
    return digest.hexdigest()


def observe(sources):
    observed = {}
    for name, (contracted, split, lookback, predict, context, kinds) in CASES.items():
        for kind in kinds:
            dataset = CustomKlineDataset(sources[contracted], data_type=kind, lookback_window=lookback,
                                         predict_window=predict, clip=5.0, seed=100,
                                         data_contract=CONTRACT if contracted else None,
                                         boundary_context=context, **split)
            observed[f"{name}/{kind}"] = {"cohort": dataset.cohort_identity, "samples": len(dataset),
                                          "items": [item_digest(dataset, epoch) for epoch in EPOCHS]}
    return observed


def test_items_and_cohorts_match_the_recorded_digests(sources):
    assert observe(sources) == EXPECTED
