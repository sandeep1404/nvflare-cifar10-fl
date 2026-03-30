# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import os
import sys
import uuid

# ──────────────────────────────────────────────────────────────────────────────

# ~/.local packages (jax, matplotlib, sklearn, …) were compiled against NumPy 1.x
# but this venv ships NumPy 2.x, causing "binary incompatibility" crashes inside
# TF's Keras/Lite import chain.
#
# PYTHONNOUSERSITE=1  → stops Python from adding ~/.local/lib/pythonX.Y/site-packages
#                       to sys.path for THIS process AND all child processes it spawns
#                       (NVFlare's simulator server/client subprocesses inherit this).
#
# We also strip it from the current sys.path in case it was already inserted
# before this line executed (e.g. by the site module at interpreter start-up).
os.environ["PYTHONNOUSERSITE"] = "1"
# Tell XLA/TF where to find libdevice.10.bc — needed for GPU kernel compilation.
# setdefault preserves any value already exported in the calling shell.
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_cuda_data_dir=/usr/local/cuda-12.8")
_local_pkgs = os.path.normpath(os.path.expanduser("~/.local/lib/python3.10/site-packages"))
sys.path = [p for p in sys.path if os.path.normpath(p) != _local_pkgs]

# WandBReceiver spawns a multiprocessing.Process per site to call wandb.init().
# That child process does not reliably re-read ~/.netrc, so it gets a 401.
# Propagate the API key as WANDB_API_KEY so every subprocess inherits it.
if "WANDB_API_KEY" not in os.environ:
    try:
        import netrc as _netrc
        _auth = _netrc.netrc().authenticators("api.wandb.ai")
        if _auth:
            os.environ["WANDB_API_KEY"] = _auth[2]
    except Exception:
        pass  # no ~/.netrc or key missing — wandb will fall back to offline
# ──────────────────────────────────────────────────────────────────────────────

# Add src directory to path to import data and model modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data.cifar10_data_utils import cifar10_split
from model import ModerateTFNet

# TF was imported by the lines above.  Enable memory-growth so the job.py
# setup (model creation, etc.) uses minimal GPU memory and clients running
# in the same SimEnv process can actually use the GPU for training.
import tensorflow as _tf
for _gpu in _tf.config.list_physical_devices("GPU"):
    _tf.config.experimental.set_memory_growth(_gpu, True)

try:
    # Prefer the explicit submodule where FedAvgRecipe is implemented
    from nvflare.app_opt.tf.recipes.fedavg import FedAvgRecipe
except Exception:
    try:
        from nvflare.app_opt.tf.recipes import FedAvgRecipe
    except Exception:
        import nvflare.app_opt.tf.recipes as _recipes

        for _name in ("FedAvgRecipe", "FedAvg"):
            if hasattr(_recipes, _name):
                FedAvgRecipe = getattr(_recipes, _name)
                break
        else:
            raise ImportError(
                "Could not find FedAvgRecipe in nvflare.app_opt.tf.recipes. "
                f"Available symbols: {', '.join(sorted(dir(_recipes)))}"
            )

from nvflare.recipe import SimEnv

SPLIT_DIR = "/tmp/cifar10_splits"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_clients", type=int, default=8)
    parser.add_argument("--num_rounds", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--wandb_project", type=str, default="cifar10-tf-fresh")
    parser.add_argument("--name", type=str, default="", help="Optional job name")

    args = parser.parse_args()

    job_name = args.name if args.name else f"cifar10_tf_fedavg_alpha{args.alpha}"
    train_split_root = f"{SPLIT_DIR}/clients{args.n_clients}_alpha{args.alpha}"

    print(f"Running FedAvg ({args.num_rounds} rounds) with alpha = {args.alpha} and {args.n_clients} clients")

    # Prepare data splits
    if args.alpha > 0.0:
        print(f"Preparing CIFAR10 and doing data split with alpha = {args.alpha}")
        train_idx_paths = cifar10_split(num_sites=args.n_clients, alpha=args.alpha, split_dir=train_split_root)
        print(train_idx_paths)
    else:
        raise ValueError("Alpha must be greater than 0 for federated settings")

    # Create initial model
    initial_model = ModerateTFNet(input_shape=(None, 32, 32, 3))

    # Create FedAvg recipe.
    # num_rounds, n_clients, alpha are forwarded to client.py so it can log them
    # in the WandB run config.
    recipe = FedAvgRecipe(
        name=job_name,
        model=initial_model,
        min_clients=args.n_clients,
        num_rounds=args.num_rounds,
        train_script=os.path.join(os.path.dirname(__file__), "client.py"),
        train_args=(
            f"--batch_size {args.batch_size} --epochs {args.epochs} "
            f"--train_idx_root {train_split_root} "
            f"--num_rounds {args.num_rounds} --n_clients {args.n_clients} --alpha {args.alpha} "
            f"--wandb_run_id {uuid.uuid4().hex[:8]} "
            f"--wandb_project {args.wandb_project}"
        ),
    )

    # Run using SimEnv. Use a single thread so clients run sequentially
    # (prevents multiple clients from competing for limited GPU memory).
    env = SimEnv(num_clients=args.n_clients, num_threads=1)
    run = recipe.execute(env)
    print()
    print("Job Status is:", run.get_status())
    print("Result can be found in:", run.get_result())
    print()


if __name__ == "__main__":
    main()
