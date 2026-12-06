"""Local XAUUSD examples use YAML validation bars, not an untouched test set.

Pass --timeframe for conditioned checkpoints; legacy checkpoints may omit it.
"""

import argparse
from pathlib import Path

import pandas as pd

from finetune_csv.config_loader import ConfigLoader
from finetune_csv.preprocessing import FEATURES, load_csv_frame
from kronos_ops.checkpoint_pairing import require_pair
from model import Kronos, KronosPredictor, KronosTokenizer


def prediction_inputs(description, *, batches=1, ohlc_only=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Completed XAUUSD training YAML; contains data.contract")
    parser.add_argument("--tokenizer", required=True, type=Path, help="Existing local tokenizer checkpoint directory")
    parser.add_argument("--model", required=True, type=Path, help="Existing local predictor checkpoint directory")
    parser.add_argument("--device", default="cpu", help="Inference device; training remains CUDA-only")
    parser.add_argument("--timeframe", help="Checkpoint timeframe (e.g. H1); required for conditioned models")
    parser.add_argument("--lookback", type=int, default=400)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--samples", type=int, default=5,
                        help="Sample paths to keep; more than one request holds are drawn in chunks")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.lookback <= 0 or args.horizon <= 0 or args.samples <= 0:
        parser.error("--lookback, --horizon and --samples must be positive")
    for path in (args.tokenizer, args.model):
        if not path.is_dir():
            parser.error(f"Local checkpoint directory not found: {path}; no model downloads are performed")
    config = ConfigLoader(args.config)
    data = config.get_data_config()
    contract = data.get("contract")
    if contract is None:
        parser.error("Set data.contract in the YAML from the actual XAUUSD feed documentation")
    csv_path = data.get("data_path")
    if not csv_path or not Path(csv_path).is_file():
        parser.error("Set data.data_path to an existing user-owned CSV; no bundled market data is supplied")
    if ohlc_only and (contract.get("volume") != "absent" or contract.get("amount") != "absent"):
        parser.error("The OHLC-only example requires volume: absent and amount: absent; it does not discard observed columns")
    frame = load_csv_frame(csv_path, contract)
    if data.get("split_mode") != "time" or any(data.get(key) is None for key in ("train_end_time", "val_end_time")):
        parser.error("Set split_mode: time and train_end_time/val_end_time for the validation partition")
    boundaries = []
    for key in ("train_end_time", "val_end_time"):
        stamp = pd.Timestamp(data[key])
        timezone = frame["timestamps"].dt.tz
        boundaries.append(stamp.tz_localize(timezone) if stamp.tzinfo is None else stamp.tz_convert(timezone))
    train_end, val_end = boundaries
    if train_end >= val_end:
        parser.error("train_end_time must be before val_end_time")
    frame = frame.loc[(frame["timestamps"] > train_end) & (frame["timestamps"] <= val_end)].copy()
    frame.attrs["partition"] = "validation"
    required_rows = batches * (args.lookback + args.horizon)
    if len(frame) < required_rows:
        parser.error(f"Need {required_rows} rows for {batches} disjoint validation windows; validation partition has {len(frame)}")
    tokenizer = KronosTokenizer.from_pretrained(str(args.tokenizer.resolve()), strict=True)
    model = Kronos.from_pretrained(str(args.model.resolve()), strict=True)
    try:
        require_pair(model, tokenizer, model_source=args.model.resolve(), tokenizer_source=args.tokenizer.resolve())
    except ValueError as error:
        parser.error(str(error))
    if getattr(model, "timeframes", ()) and args.timeframe is None:
        parser.error("--timeframe is required for this conditioned checkpoint")
    predictor = KronosPredictor(model, tokenizer, device=args.device,
                                max_context=data.get("max_context", 512))
    print("Source semantics:", contract)
    print(f"Window provenance: validation partition ({train_end}, {val_end}]; may have been used for checkpoint selection")
    print("Absent channels (zero model sentinels, not observed data):", frame.attrs["absent_features"])
    return args, frame, predictor


def history_window(frame, start, lookback, horizon):
    history = frame.iloc[start:start + lookback]
    future = frame.iloc[start + lookback:start + lookback + horizon]
    # Both optional channels are explicit, so inference never derives amount from volume.
    return history[FEATURES], history["timestamps"], future["timestamps"]


def show_prediction(frame, pred_df, *, plot=False):
    prediction = pred_df.drop(columns=frame.attrs["absent_features"])
    print(prediction.to_string())
    if plot:
        import matplotlib.pyplot as plt
        plt.plot(frame["timestamps"], frame["close"], label="Observed close")
        plt.plot(prediction.index, prediction["close"], label="Forecast close")
        plt.legend()
        plt.ylabel(frame.attrs["data_contract"]["price_unit"])
        plt.tight_layout()
        plt.show()
