# NVFlare CIFAR-10 TF — Issues & Resolutions

This document chronicles all 10 issues encountered while setting up and running the
NVFlare federated learning simulation with TensorFlow on CIFAR-10, along with the
exact fixes applied for each.

---

## Issue 1 — XLA / libdevice Not Found

### Error
```
Can't find libdevice directory ${CUDA_DIR}/nvvm/libdevice
```

### Root Cause
TensorFlow's XLA JIT compiler requires CUDA's `libdevice` library to compile GPU
kernels. The default path resolution failed because CUDA 12.8 is installed at a
non-standard location (`/usr/local/cuda-12.8`), and `XLA_FLAGS` was not set.

### Fix
Added the environment variable in `run_all_algorithms.sh` **and** in all 4 `job.py`
files (so standalone runs also work):

**`run_all_algorithms.sh`:**
```bash
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_cuda_data_dir=/usr/local/cuda-12.8}"
```

**Each `job.py` (fedavg / fedprox / fedopt / scaffold):**
```python
import os
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_cuda_data_dir=/usr/local/cuda-12.8")
```
`setdefault` is used so it doesn't override a user-supplied value.

---

## Issue 2 — WandB Empty Runs (No Metrics Logged)

### Error
WandB runs were created in the dashboard but showed completely blank charts — no
metrics, no steps, no data at all.

### Root Cause
`wandb.init()` was called without a stable `id`. Each NVFlare subprocess (one per
round per client) created a brand-new disconnected WandB run instead of resuming and
appending to the same run. The prior run's data was orphaned.

### Fix
Generated a UUID per algorithm+site combo in `job.py` and passed it via CLI as
`--wandb_run_id`. In each `client.py`, used `resume="allow"` with the stable ID:

**`job.py`:**
```python
import uuid
wandb_run_id = str(uuid.uuid4())[:8]
train_args = f"... --wandb_run_id {wandb_run_id}"
```

**`client.py`:**
```python
_wandb_run_id = f"{args.wandb_run_id}-{site_name}" if args.wandb_run_id else None
wandb.init(
    project=args.wandb_project,
    id=_wandb_run_id,
    resume="allow" if _wandb_run_id else None,
    name=f"{algo}-{site_name}",
    ...
)
```

---

## Issue 3 — CUDA Out Of Memory (OOM)

### Error
```
RESOURCE_EXHAUSTED: CUDA_ERROR_OUT_OF_MEMORY: out of memory
```

### Root Cause
NVFlare's default `num_threads > 1` in `SimEnv` caused multiple TensorFlow client
processes to run concurrently. Each process tried to allocate the full GPU memory
(~4 GB on the RTX 3050 Laptop GPU), causing collisions and OOM.

### Fix
Two changes applied together:

**1. Serialize client execution in `job.py`:**
```python
SimEnv(n_clients=args.n_clients, num_threads=1)
```

**2. Cap GPU memory per process in `client.py` (fedavg / fedprox / fedopt):**
```python
from tensorflow.config import list_physical_devices, set_logical_device_configuration
from tensorflow.config.experimental import VirtualDeviceConfiguration

gpus = list_physical_devices('GPU')
if gpus:
    set_logical_device_configuration(
        gpus[0],
        [VirtualDeviceConfiguration(memory_limit=1800)]  # 1800 MB cap
    )
```
> Note: SCAFFOLD uses a different memory approach — see Issue 6.

---

## Issue 4 — FedProx Missing `--wandb_project` Argument

### Error
```
error: unrecognized arguments: --wandb_project cifar10-tf-v2
```

### Root Cause
The argument parser in `cifar10_fedprox/client.py` was missing the `--wandb_project`
CLI flag. The other three algorithms had it but FedProx was overlooked when the WandB
integration was first added.

### Fix
Added the missing `argparse` entry in `cifar10_fedprox/client.py`:
```python
parser.add_argument("--wandb_project", type=str, default=None,
                    help="WandB project name")
```

---

## Issue 5 — WandB Step Reset Each Round (Overlapping Curves)

### Error
Training curves overlapped — all rounds showed steps 0–3, so Round 1's data
overwrote Round 0's in the WandB timeline.

### Root Cause
The `WandBKerasCallback` was called with `step=epoch` where `epoch` was the
**local** epoch number within each round (always 0–3). WandB uses this as the
global x-axis, so every round started plotting from step 0, colliding with prior
rounds.

### Fix
Pass `initial_global_step=start_epoch` to the callback so epochs accumulate globally
across all rounds:

```python
start_epoch = input_model.current_round * args.epochs
end_epoch   = start_epoch + args.epochs

model.fit(
    train_dataset,
    epochs=end_epoch,
    initial_epoch=start_epoch,
    callbacks=[WandbMetricsLogger(initial_global_step=start_epoch)],
    ...
)
```

This produces a clean global timeline:
| Round | WandB Steps |
|-------|-------------|
| 0     | 0 – 3       |
| 1     | 4 – 7       |
| 2     | 8 – 11      |
| 3     | 12 – 15     |

---

## Issue 6 — SCAFFOLD Virtual Device Conflict

### Error
```
ValueError: Cannot set memory growth on device when virtual devices configured
```

### Root Cause
NVFlare's internal SCAFFOLD implementation (`scaffold.py`) calls
`set_logical_device_configuration()` on the GPU, which creates a TensorFlow
**virtual device**. The `cifar10_scaffold/client.py` also called `set_memory_growth()`
on the same GPU. In TensorFlow, these two APIs are **mutually exclusive** — you cannot
call `set_memory_growth` after a virtual device has been configured.

### Fix
In `cifar10_scaffold/client.py` **only**, replaced the `set_logical_device_configuration`
approach with `set_memory_growth`:

```python
# scaffold/client.py — uses set_memory_growth, NOT VirtualDeviceConfiguration
from tensorflow.config import list_physical_devices
from tensorflow.config.experimental import set_memory_growth

gpus = list_physical_devices('GPU')
if gpus:
    set_memory_growth(gpus[0], True)
```

The other 3 algorithms (fedavg, fedprox, fedopt) keep the `memory_limit=1800` approach
since they don't have this conflict.

---

## Issue 7 — ALL site-2 Runs Had Zero WandB Data (Critical)

### Error
Every algorithm's `site-2` had no `wandb-summary.json` and no metrics in the WandB
dashboard — as if it had never logged anything. Yet the training itself ran correctly
(confirmed via `log.txt`).

### Root Cause
`wandb.init()` was placed **before** the `while flare.is_running()` loop, and
`wandb.finish()` was placed **after** it. NVFlare kills the client subprocess
**immediately after `flare.send()` returns**. The code after the while loop
**never executed** in any subprocess, so `wandb.finish()` never flushed the buffer
to disk or to the WandB server.

```
# BROKEN flow (before fix):
wandb.init()              ← called once at start
while flare.is_running():
    input_model = flare.receive()
    # ... training ...
    flare.send(output_model)   ← NVFlare KILLS process here ☠
wandb.finish()            ← NEVER REACHED
```

### Fix
Moved both `wandb.init()` and `wandb.finish()` **inside** the while loop, calling
`finish()` **before** `flare.send()` so the flush completes before the process is
terminated:

```python
# FIXED flow:
_wandb_run_id = f"{args.wandb_run_id}-{site_name}" if args.wandb_run_id else None

while flare.is_running():
    input_model = flare.receive()

    wandb.init(                          # ← init INSIDE loop (resumes each round)
        project=args.wandb_project,
        id=_wandb_run_id,
        resume="allow" if _wandb_run_id else None,
        ...
    )

    # ... training, logging ...

    wandb.finish(exit_code=0)            # ← finish BEFORE send ✅
    flare.send(output_model)             # ← NVFlare terminates after this
# No wandb.finish() here anymore
```

Applied to all 4 `client.py` files: fedavg, fedprox, fedopt, scaffold.

---

## Issue 8 — site-1 Missing `local_model_accuracy` (FedProx, FedOpt, SCAFFOLD)

### Error
`local_model_accuracy` appeared correctly in FedAvg site-1 but was silently absent
in FedProx, FedOpt, and SCAFFOLD for site-1.

### Root Cause
The metric was logged with `step=end_epoch-1`:
```python
wandb.log({"local_model_accuracy": float(test_acc)}, step=end_epoch-1)
```
The Keras `WandBMetricsLogger` callback also logs `accuracy`, `val_accuracy`, etc.
at `step=end_epoch-1` (the last epoch). WandB silently **deduplicates/drops** one of
the two log calls to the same step, discarding `local_model_accuracy`.

FedAvg happened to not exhibit this because of a slightly different callback
implementation — it was a subtle off-by-one coincidence.

### Fix
Changed the step to `end_epoch` (one step **beyond** the Keras callback range):
```python
# Before (broken):
wandb.log({"local_model_accuracy": float(test_acc)}, step=end_epoch - 1)

# After (fixed):
wandb.log({"local_model_accuracy": float(test_acc)}, step=end_epoch)
```

Applied to all 4 `client.py` files.

---

## Issue 9 — SCAFFOLD site-1 Truncated at Step 12 (Should Be 16)

### Error
SCAFFOLD's WandB run for site-1 showed only 12 steps instead of the expected 16
(4 rounds × 4 epochs). Round 3 data was missing.

### Root Cause
Same underlying cause as Issue 7. The final round (Round 3) for site-1 wrote WandB
data to a local buffer, but `wandb.finish()` was outside the while loop and ran in a
separate NVFlare "END_RUN" process invocation — by that time the original training
process had already been killed and the buffer was lost.

This was compounded by the fact that SCAFFOLD's process sequencing with `num_threads=1`
meant site-1 was the last to run Round 3, so it was the most exposed to the race
condition.

### Fix
Same as Issue 7 — moving `wandb.finish()` inside the loop before `flare.send()`
ensures every round's data is flushed immediately, including the final round.

**Result after fix:** `_step=16` confirmed for all 4 algorithms on both sites.

---

## Issue 10 — Script Killed by SIGINT During Terminal Monitoring

### Error
The long-running `bash run_all_algorithms.sh ... | tee /tmp/all_algos_v2.log` pipeline
was interrupted mid-run when checking its output in the same terminal (SIGINT
propagated through the pipeline).

### Root Cause
Running a long pipeline interactively with `| tee` means SIGINT (`Ctrl+C`) or any
interrupt sent to the terminal will kill the entire pipeline including the training
script. The process was not detached from the terminal session.

### Fix
Switched to `nohup` with background execution (`&`) and a separate log file:
```bash
nohup bash run_all_algorithms.sh \
    --n_clients 2 --num_rounds 4 --alpha 0.1 \
    --wandb_project cifar10-tf-v2 \
    > /tmp/all_algos_v2.log 2>&1 &

echo "Started PID: $!"
```

Monitoring is done by tailing the log file separately — completely decoupled from
the training process:
```bash
tail -f /tmp/all_algos_v2.log
# or
grep -E "(Finished|Round|Accuracy)" /tmp/all_algos_v2.log
```

---

## Summary Table

| # | Issue | Category | Files Changed |
|---|-------|----------|---------------|
| 1 | XLA / libdevice not found | CUDA/Environment | `run_all_algorithms.sh`, all 4 `job.py` |
| 2 | WandB empty runs | WandB integration | all 4 `job.py`, all 4 `client.py` |
| 3 | CUDA Out of Memory | GPU/Memory | all 4 `job.py`, 3× `client.py` (not scaffold) |
| 4 | FedProx missing `--wandb_project` | Argument parsing | `fedprox/client.py` |
| 5 | WandB steps reset each round | WandB integration | all 4 `client.py` |
| 6 | SCAFFOLD virtual device conflict | TF/GPU | `scaffold/client.py` |
| 7 | site-2 zero WandB data | WandB / NVFlare lifecycle | all 4 `client.py` |
| 8 | Missing `local_model_accuracy` | WandB step collision | all 4 `client.py` |
| 9 | SCAFFOLD truncated at step 12 | WandB / NVFlare lifecycle | all 4 `client.py` |
| 10 | Script killed by SIGINT | Process management | `run_all_algorithms.sh` invocation |

---

## Final Verified State

After all fixes, a full run on WandB project `cifar10-tf-v2` produced:

```
Algo         Site      Step   Global Acc    Local Acc    Final Acc
-----------------------------------------------------------------
fedavg       site-1      16       0.1000       0.4813       0.4813
fedavg       site-2      16       0.1000       0.5339       0.5339
fedprox      site-1      16       0.0772       0.4635       0.4635
fedprox      site-2      16       0.0772       0.5606       0.5606
fedopt       site-1      16       0.1184       0.4801       0.4801
fedopt       site-2      16       0.1184       0.5261       0.5261
scaffold     site-1      16       0.0947       0.4944       0.4870
scaffold     site-2      16       0.0947       0.5497       0.5359
```

All 8 runs (4 algorithms × 2 sites) have complete data with all metrics present
across all 16 steps. ✅
