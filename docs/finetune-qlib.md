# Finetuning with Qlib

The Qlib example prepares Chinese A-share data, finetunes the tokenizer and
predictor, and runs a top-K backtest. It is a demonstration, not a production
trading strategy. For CSV inputs, use the [CSV training guide](../finetune_csv/README.md).

The finetuning process is divided into four main steps:

1.  **Configuration**: Set up paths and hyperparameters.
2.  **Data Preparation**: Process and split your data using Qlib.
3.  **Model Finetuning**: Finetune the Tokenizer and the Predictor models.
4.  **Backtesting**: Evaluate the finetuned model's performance.

## Prerequisites

1. Install the repository environment and verify CUDA as described in the [README](../README.md#install).
2. Install the optional Qlib dependency in that environment:
    ```shell
    uv pip install pyqlib
    ```
3.  You will need to prepare your Qlib data. Follow the [official Qlib guide](https://github.com/microsoft/qlib) to download and set up your data locally. The example scripts assume you are using daily frequency data.

## Step 1: Configure Your Experiment

All settings for data, training, and model paths are centralized in `finetune/config.py`. Before running any scripts, please **modify the following paths** according to your environment:

*   `qlib_data_path`: Path to your local Qlib data directory.
*   `dataset_path`: Directory where the processed train/validation/test dataset files will be saved.
*   `save_path`: Base directory for saving model checkpoints.
*   `backtest_result_path`: Directory for saving backtesting results.
*   `pretrained_tokenizer_path` and `pretrained_predictor_path`: Paths to the pre-trained models you want to start from (can be local paths or Hugging Face model names).

You can also adjust other parameters like `instrument`, `train_time_range`, `epochs`, and `batch_size` to fit your specific task. If you don't use [Comet.ml](https://www.comet.com/), set `use_comet = False`.

## Step 2: Prepare the Dataset

Run the data preprocessing script. This script will load raw market data from your Qlib directory, process it, split it into training, validation, and test sets, and save them to disk.

```shell
python finetune/qlib_data_preprocess.py
```

After running, you will find `train_data.npz`, `val_data.npz`, and `test_data.npz` in the directory specified by `dataset_path` in your config.

These files are data only: a NumPy archive per split holding the numeric
arrays plus a JSON entry with the symbol names, column labels, dtypes, and
index. The training and backtest scripts read them with `numpy.load` and its
default `allow_pickle=False`, which refuses object arrays, so loading a dataset
file never runs code from it. The format is implemented in
`finetune/qlib_frames.py`.

Earlier versions wrote these files with Python `pickle` (`*.pkl`), and loading
a pickle runs any code stored in it (upstream issues
[#216](https://github.com/shiyu-coder/Kronos/issues/216) and
[#377](https://github.com/shiyu-coder/Kronos/issues/377)). The scripts now
refuse `.pkl` files and print a conversion command. Regenerating the files with
the preprocessing script is the safe option. If you created the old files
yourself and want to keep them, convert them once:

```shell
python -m finetune.convert_legacy_dataset --i-created-this-file \
    data/processed_datasets/train_data.pkl data/processed_datasets/val_data.pkl data/processed_datasets/test_data.pkl
```

The converter unpickles each file, so it runs whatever code the file holds.
Never use it on files you downloaded or received from someone else. It writes
`FILE.npz` next to each `FILE.pkl` and does not overwrite an existing `.npz`.

Training datasets return `(x, timestamps, loss_exclude)`, where `True` excludes
a row from the objective, not from attention. Validation can retain historical
training context, but scored next-token and reconstruction targets must be
strictly later than `train_time_range[1]`. Normalization uses the lookback only.
Capped training and validation subsets are drawn without replacement from the
full canonical symbol pool; training selection changes deterministically by
epoch and is shared across ranks and workers.

Validation is weighted by owned targets. Distributed padding still participates
in forward passes but contributes no score; a globally empty validation set
fails instead of producing a best checkpoint. Tokenizer checkpoint selection
uses reconstruction loss only, not the training BSQ auxiliary loss.

## Step 3: Run the Finetuning

The finetuning process consists of two stages: finetuning the tokenizer and then the predictor. Both training scripts are designed for multi-GPU training using `torchrun`.

These entry points require CUDA and NCCL; unavailable CUDA is an error, not a
CPU fallback. `use_comet=False` also avoids importing the optional Comet client.
Tokenizer `accumulation_steps` partitions one loaded batch, including remainder
rows, and cannot exceed its actual size. BSQ batch entropy is evaluated per
microbatch, so partitioned training is not an exact global-batch BSQ objective.
Under DDP, gradients are all-reduced once per optimizer step: every microbatch
except the last runs inside `no_sync()`.

### 3.1 Finetune the Tokenizer

This step adjusts the tokenizer to the data distribution of your specific domain.

```shell
# Replace NUM_GPUS with the number of GPUs you want to use (e.g., 2)
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_tokenizer.py
```

The best tokenizer checkpoint will be saved to the path configured in `config.py` (derived from `save_path` and `tokenizer_save_folder_name`).

### 3.2 Finetune the Predictor

This step finetunes the main Kronos model for the forecasting task.

```shell
# Replace NUM_GPUS with the number of GPUs you want to use (e.g., 2)
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_predictor.py
```

The best predictor checkpoint will be saved to the path configured in `config.py`.

### Exact recovery and predictor adapters

The Qlib entrypoints accept `--config overrides.json`; CSV entrypoints accept
their YAML configuration. All four trainers support `--resume-from DIR`,
`--checkpoint-interval N`, and `--stop-after-step N` (an absolute optimizer
step). Recovery roots are `<save_dir>/resume`; a committed checkpoint child
can also be selected. Epoch-end saves are always enabled, while interval zero
disables only periodic intra-epoch saves.

Recovery restores model, optimizer, scheduler, active RNGs, cursor, metrics,
and the selected best inference export. It binds input content/cohort,
numerical configuration, initial model/tokenizer state, runtime settings,
CUDA visibility, and world size. Output locations may change; training epochs
may not, because that changes the OneCycle schedule. Every rank must agree
before applying state. Schema 2 rejects older checkpoint schemas rather than
guessing a migration.

For predictor LoRA, set `adapter_rank` to a positive integer and choose
`adapter_alpha`; rank zero retains full finetuning. Original predictor
parameters are frozen. The selected export includes merged standard model
weights, `adapter.safetensors`, and `adapter_lineage.json`; inference loads the
merged `best_model`, not the training wrappers.

Recovery files use safe weights-only loading and content digests. They must
still come from a trusted directory: hashes are not signatures. Persistent
workers share deterministic epoch selection; distributed training omits
trailing samples rather than duplicating rank ownership.

See [CSV training](../finetune_csv/README.md) for sequential-stage recovery.

## Step 4: Evaluate with Backtesting

Finally, run the backtesting script to evaluate your finetuned model. This script loads the models, performs inference on the test set, generates prediction signals (e.g., forecasted price change), and runs a simple top-K strategy backtest.

```shell
# Specify the GPU for inference
python finetune/qlib_test.py --device cuda:0
```

The prediction signals are saved as `predictions.npz` in the same data-only
format, in the `backtest_save_folder_name` folder under `backtest_result_path`.

The script will output a detailed performance analysis in your console and generate a plot showing the cumulative return curves of your strategy against the benchmark, similar to the one below:

<p align="center">
    <img src="../figures/backtest_result_example.png" alt="Backtest Example" align="center" width="700px" />
</p>
<p align="center">Example backtest plot from the original Kronos repository.</p>

## Interpreting backtests

Forecasts are raw signals, not demonstrated alpha. Evaluate transaction costs,
slippage, market impact, portfolio constraints, and risk exposures before
drawing strategy conclusions. Adapt data preparation to the instrument and
venue; do not reuse the example calendar or splits without checking them.
The figures in this guide are upstream illustrations, not performance results
for this version.
