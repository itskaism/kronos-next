"""Opt-in converter from old pickle Qlib dataset files to the data-only frames format.

Loading a pickle file runs whatever code the file contains. This command does
exactly that, once per file, so use it only on files you created yourself.
The training and backtest scripts never load pickle files.
"""
import argparse
import pickle
import sys
from pathlib import Path

from finetune.qlib_frames import LEGACY_SUFFIX, SUFFIX, save_frames

ACKNOWLEDGEMENT = "--i-created-this-file"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m finetune.convert_legacy_dataset",
        description=(
            "Convert Qlib dataset or prediction files written with Python pickle (*.pkl) to the "
            "data-only frames format (*.npz) that the fine-tuning and backtest scripts read. "
            "WARNING: this runs the pickle, and unpickling executes any code stored in the file. "
            "Use it only on files you created yourself; for anything else, rerun "
            "finetune/qlib_data_preprocess.py instead."
        ),
    )
    parser.add_argument("sources", nargs="+", type=Path, metavar="FILE.pkl",
                        help="pickle files you created; each is written next to itself as FILE.npz")
    parser.add_argument(ACKNOWLEDGEMENT, dest="acknowledged", action="store_true",
                        help="required: confirm you created these files and accept that they are unpickled")
    args = parser.parse_args(argv)
    if not args.acknowledged:
        parser.error(f"refusing to unpickle without {ACKNOWLEDGEMENT}; see --help")
    return args


def convert(source: Path) -> Path:
    if source.suffix != LEGACY_SUFFIX:
        raise ValueError(f"{source} does not end in {LEGACY_SUFFIX}")
    destination = source.with_suffix(SUFFIX)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; remove it first to convert again")
    with open(source, "rb") as stream:
        frames = pickle.load(stream)  # Runs code from the file: the reason this command is opt-in.
    if not isinstance(frames, dict):
        raise ValueError(f"{source} holds a {type(frames).__name__}, not a mapping of names to DataFrames")
    save_frames(destination, frames)
    return destination


def main(argv=None) -> int:
    args = parse_args(argv)
    for source in args.sources:
        print(f"Converted {source} -> {convert(source)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
