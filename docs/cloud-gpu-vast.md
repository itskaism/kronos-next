# Running on a Vast.ai GPU instance

Already have a GPU session? Run the [one-command forecast](../README.md#run-a-forecast-on-a-cloud-gpu).
You do not need the provider CLI or any of the rental steps below.

This guide uses the official Vast.ai CLI to rent an NVIDIA GPU instance, prepare
the locked Kronos environment, check CUDA with real tensor operations, export
results and end the rental. The CLI belongs on the operator's machine; Kronos
does not need a Vast API key or a provider dependency.

The CUDA preflight passed on a local RTX 4090. The rental commands were
checked against Vast.ai CLI 1.14.0, but have not been tested end to end on
a rented host. [Issue #66](https://github.com/itskaism/kronos-next/issues/66)
tracks that run, including result export and confirmation that billing ends.

## Choose the workload before renting

| Workload | Allocation | Evidence needed |
| --- | --- | --- |
| CUDA inference, benchmark or Rust/Python parity | One compatible NVIDIA GPU | Preflight, exact source commit, runtime versions and the workload's results |
| Two-GPU DDP timing ([issue #5](https://github.com/itskaism/kronos-next/issues/5)) | Two GPUs in one offer/instance | Actual two-GPU collectives, equal training results and timings with and without `no_sync` |
| CSV fine-tuning | Size for the model, context, batch and optimizer | The [CSV training guide](../finetune_csv/README.md), data identity and resumable outputs |

Two visible devices do not prove that NCCL/DDP works. Preflight checks each
device separately and is not a training benchmark or a forecast-quality claim.
Start with on-demand rental for a bounded validation run. Interruptible rentals
need a separate recovery/resume plan.

## 1. Prepare the operator's machine

These commands use Bash, `jq`, an OpenSSH client, Python 3.12 and
[uv](https://docs.astral.sh/uv/).
Install the provider CLI in an isolated tool environment, outside the Kronos
project environment:

```bash
uv tool install --python 3.12 'vastai==1.14.0'
vastai --version
```

Create an API key in the [Vast console](https://cloud.vast.ai/manage-keys/).
Enter it locally, without putting it in shell history, the repository, a chat,
or the rented container:

```bash
read -r -s -p 'Vast API key: ' VAST_API_KEY
export VAST_API_KEY
```

Use a scoped key where practical. `instance_write` allows renting instances and
therefore spending credit even without `billing_write`; the broad `misc` scope
also includes operations beyond offer search. See Vast's
[permission model](https://docs.vast.ai/cli/permissions) before granting scopes.

Register a dedicated **public** SSH key before creating an instance. Keep its
private key on the operator's machine:

```bash
read -r -p 'Dedicated SSH private key path: ' KRONOS_VAST_SSH_KEY
vastai create ssh-key "${KRONOS_VAST_SSH_KEY}.pub"
```

The public key file must exist beside the private key with the `.pub` suffix.

## 2. Search and review a quote

The following values are an example search, not a current price quote or a
recommended budget. Change the hourly ceiling and storage allocation to your
own limits. Set `KRONOS_VAST_GPUS=2` for the two-GPU job.

```bash
KRONOS_VAST_GPUS=1
KRONOS_VAST_MIN_VRAM_GB=16
KRONOS_VAST_DISK_GB=80
KRONOS_VAST_MAX_HOURLY_USD=0.50

vastai search offers \
  "verified=true rentable=true rented=false cpu_arch=amd64 gpu_arch=nvidia num_gpus=${KRONOS_VAST_GPUS} gpu_ram>=${KRONOS_VAST_MIN_VRAM_GB} cuda_vers>=13.0 direct_port_count>=1 dph_total<=${KRONOS_VAST_MAX_HOURLY_USD}" \
  --type on-demand --storage "$KRONOS_VAST_DISK_GB" \
  --order dph_total --limit 10 --raw
```

This selects x86-64 offers, which matches the documented build, rather than
also selecting ARM machines. CLI `gpu_ram` is in GB. `--storage` includes the
chosen allocation in the price calculation; use the same number with `--disk`
when creating the instance. Inspect CPU/RAM, available disk, host reliability,
remaining offer duration and transfer charges before choosing an offer.

The current Linux project lock uses CUDA 13 libraries. NVIDIA documents driver
family 580 or later for CUDA 13 minor-version compatibility, with additional
constraints for PTX and newer features. `cuda_vers>=13.0` is only a search
filter: verify the actual driver and run the preflight on the rented host.
Do not try to replace the provider's host driver inside the container.

Estimate the quoted hourly rate times the planned rental duration, then allow
for transfers and any separately rented storage. The search ceiling is not a
provider-enforced total-spend cap. `duration` describes the offer's available
rental duration, not an automatic shutdown timer. `--bid_price` creates an
interruptible bid; it is not a spending limit for an on-demand instance.

## 3. Rent one reviewed offer

Run this only after selecting the offer and accepting its current quote. The
official Ubuntu image keeps the initial environment small; the project lock
will provide Python/CUDA user libraries. Record the resolved image digest when
available because `ubuntu:24.04` is a mutable tag.

```bash
read -r -p 'Reviewed offer ID: ' KRONOS_VAST_OFFER_ID
KRONOS_VAST_LABEL="kronos-gpu-$(date -u +%Y%m%dT%H%M%SZ)"
set -o pipefail
command -v jq >/dev/null || exit 1
KRONOS_VAST_INSTANCE_ID=$(
  vastai --retry 1 create instance "$KRONOS_VAST_OFFER_ID" \
    --image ubuntu:24.04 --disk "$KRONOS_VAST_DISK_GB" \
    --ssh --direct --cancel-unavail --label "$KRONOS_VAST_LABEL" --raw |
    jq -er 'select(.success == true) | .new_contract | select(type == "number" and . > 0 and . == floor)'
)
```

Continue only if creation returned a positive instance ID. Keep that ID and
the label together. If the response is missing or uncertain, inspect the
instance list for that label instead of issuing another create. In CLI 1.14.0,
`--retry 1` makes one attempt; the default can retry an uncertain request.

```bash
vastai show instance "$KRONOS_VAST_INSTANCE_ID"
vastai ssh-url "$KRONOS_VAST_INSTANCE_ID"
```

Inspect `actual_status` and use a bounded setup deadline. Loading/scheduling is
not proof that the workload is running. An offline or failed host needs an
explicit cleanup decision, not an unbounded polling loop. Connect using the
returned host and port with your dedicated SSH key. Keep these connection
values on the operator's machine for result export:

```bash
read -r -p 'Host returned by ssh-url: ' KRONOS_VAST_SSH_HOST
read -r -p 'Port returned by ssh-url: ' KRONOS_VAST_SSH_PORT
ssh -i "$KRONOS_VAST_SSH_KEY" -p "$KRONOS_VAST_SSH_PORT" \
  "root@${KRONOS_VAST_SSH_HOST}"
```

Verify the host identity before accepting its key. Do not disable SSH host-key
checking; the export below requires the previously accepted host key.

## 4. Prepare the rented instance

The remaining setup commands in this section run **inside the new Ubuntu
container**. GPU device access and the NVIDIA driver come from the host.

```bash
nvidia-smi
apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl git python3.12 python3.12-venv build-essential pkg-config
python3.12 -m venv /opt/kronos-tools
/opt/kronos-tools/bin/python -m pip install 'uv==0.11.21'
export PATH="/opt/kronos-tools/bin:$PATH"
```

Select the full 40-character commit that you intend to test. Review it before
running its code. The commit must include `scripts/gpu_preflight.py`; for an
older target, invoke that script from a separate checkout with the target's
Python interpreter and record both revisions.

```bash
read -r -p 'Reviewed Kronos commit SHA: ' KRONOS_SOURCE_COMMIT
[[ "$KRONOS_SOURCE_COMMIT" =~ ^[0-9a-f]{40}$ ]] || exit 1
git clone https://github.com/itskaism/kronos-next.git /workspace/kronos-next
cd /workspace/kronos-next
git fetch origin "$KRONOS_SOURCE_COMMIT"
git checkout --detach "$KRONOS_SOURCE_COMMIT"
uv sync --python 3.12 --frozen --all-extras

mkdir -p /workspace/kronos-results
git rev-parse HEAD > /workspace/kronos-results/source-commit.txt
git status --porcelain > /workspace/kronos-results/source-status.txt
sha256sum uv.lock > /workspace/kronos-results/uv-lock.sha256
nvidia-smi > /workspace/kronos-results/nvidia-smi.txt
df -h /dev/shm > /workspace/kronos-results/shared-memory.txt

timeout 120s .venv/bin/python scripts/gpu_preflight.py \
  --min-gpus 1 --output /workspace/kronos-results/gpu-preflight.json
```

Use `--min-gpus 2` for the DDP allocation. Preflight exits nonzero when PyTorch
or CUDA is missing, the visible count is too small, a tensor is placed on CPU,
or a device operation/result/synchronization fails. It exercises every visible
GPU and reports Python/PyTorch/CUDA versions, device names, VRAM and individual
results. A timeout also fails the check; a process timeout does not stop rental
billing.

## 5. Run and record the selected workload

For a first offline inference smoke/latency run, use the existing benchmark
with random weights and fixed synthetic inputs:

```bash
HF_HUB_OFFLINE=1 timeout 15m .venv/bin/python scripts/bench_forecast.py \
  --random-init --device cuda --context 64 --horizon 8 --samples 1 \
  --cache off --warmup 1 --repeats 3 --json \
  > /workspace/kronos-results/random-init-benchmark.json
```

These timings describe the architecture on invented data, not released-weight
parity, training speed or prediction quality. For released checkpoints, use
the [checkpoint evidence verifier](checkpoint-evidence.md) and keep its receipt
with the result before running offline inference/parity.

For native Rust parity, follow [the Rust build and parity guide](../rust/README.md).
The Rust dependency `tch 0.24.0` requires a separate **CUDA-enabled libtorch
2.11.0**; the project's Python torch 2.13 is not a substitute. The ordinary
GitHub Rust workflow intentionally uses CPU libtorch, so moving that workflow
unchanged onto a GPU does not test native CUDA.

When verifying [PR #53](https://github.com/itskaism/kronos-next/pull/53), check
out the reviewed PR commit and use both `--devices cpu,cuda --require-cuda`
for its golden generator and `KRONOS_REQUIRE_CUDA=1` for its native parity tests.
Those flags belong to that revision; do not assume older main has them.

For [issue #5](https://github.com/itskaism/kronos-next/issues/5), use a host
already approved for two physical GPUs on the same node. A one-GPU rental does
not qualify. From the project root, with the pinned base tokenizer cached:

```bash
set -euo pipefail
TOKENIZER_DIR=$(.venv/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("NeoQuasar/Kronos-Tokenizer-base", revision="0e0117387f39004a9016484a186a908917e22426", local_files_only=True))')
HF_HUB_OFFLINE=1 .venv/bin/python -m torch.distributed.run --standalone \
  --nproc-per-node=2 -m scripts.bench_ddp_accumulation --tokenizer-dir "$TOKENIZER_DIR"
```

The benchmark verifies the tokenizer hashes and distinct full GPU identities.
Both ranks compare gradients, parameters after one optimizer update, and
gradient bucket reductions before timing. Four uninstrumented FP32 trials
alternate in balanced order (always sync, defer, defer, always sync); each
records elapsed seconds per optimizer step on the slower rank after warmup.
Record the source SHA and full JSON. The timings exclude loading and cover a
fixed synthetic batch, not an epoch of real market data. CPU/Gloo checks and
the one-GPU refusal do not establish a two-GPU result.

## 6. Export results and finish the rental

Back on the **operator's machine**, copy results before deleting the instance:

```bash
scp -r -P "$KRONOS_VAST_SSH_PORT" -i "$KRONOS_VAST_SSH_KEY" \
  -o StrictHostKeyChecking=yes \
  "root@${KRONOS_VAST_SSH_HOST}:/workspace/kronos-results" \
  "./kronos-results-${KRONOS_VAST_INSTANCE_ID}"
```

This uses OpenSSH directly: the reviewed Vast CLI 1.14.0 local-copy helper
disables host-key checking and does not propagate the transfer process's exit
status. Wait for `scp` to succeed and verify the local files. Export any
fine-tuned weights/resume state separately if you created them. Keep provider
account responses, API keys and private datasets out of public CI artifacts.

When the required data is safe, match **both** the ID returned by creation
and its label against the account's live list. A stale ID alone must not
authorize deletion. Keep `pipefail` enabled in the operator's shell.

```bash
if vastai show instances --raw |
  jq -e --argjson id "$KRONOS_VAST_INSTANCE_ID" --arg label "$KRONOS_VAST_LABEL" \
    'type == "array" and (map(select(.id == $id and .label == $label)) | length) == 1' >/dev/null
then
  vastai --retry 1 destroy instance "$KRONOS_VAST_INSTANCE_ID" --yes
else
  echo "Instance ID and label not confirmed; nothing destroyed." >&2
  false
fi &&

vastai show instances --raw |
  jq -e --argjson id "$KRONOS_VAST_INSTANCE_ID" \
    'type == "array" and all(.[]; (.id | type) == "number" and .id != $id)' &&
  unset VAST_API_KEY
```

Do not treat a zero CLI exit status or an empty destroy response as sufficient
proof of deletion. Check the provider state. Stopping an instance preserves
its storage and continues storage billing; destruction ends that instance's
rental. Separately rented volumes need their own lifecycle management. A lost
SSH connection, successful test, shell `trap`, or job timeout is not a
provider-enforced deadline. An unattended rental needs an external cleanup
watchdog and reconciliation, beyond this operator-run recipe.

## Optional GitHub Actions connection

The instance can also run a self-hosted Actions runner in an owner-controlled
**private test repository** that checks out the selected public Kronos commit.
Keep the Vast rental key on the controller, outside the machine executing
project/PR code. Register the runner with a short-lived registration token and
a `gpu` label; the workflow must perform the same CUDA preflight before tests.

Use a clean instance for a job. GitHub's `--ephemeral` registration only removes
the runner after one job: it does not destroy the Vast instance or end charges.
Do not attach an everyday machine with private credentials to workflows from
this public repository. See GitHub's
[runner setup](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners)
and [security guidance](https://docs.github.com/en/actions/reference/security/secure-use#hardening-for-self-hosted-runners).

## References

- [Vast CLI quickstart](https://docs.vast.ai/cli/hello-world),
  [search offers](https://docs.vast.ai/cli/reference/search-offers),
  [create instance](https://docs.vast.ai/cli/reference/create-instance),
  [instance management](https://docs.vast.ai/guides/instances/manage-instances).
- [Vast CLI 1.14.0](https://pypi.org/project/vastai/1.14.0/) and
  [official source](https://github.com/vast-ai/vast-cli).
- [Official Ubuntu image](https://hub.docker.com/_/ubuntu).
- [NVIDIA CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).
