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

import tensorflow as tf
import wandb


class WandBKerasCallback(tf.keras.callbacks.Callback):
    """Keras callback that logs per-epoch training metrics directly to WandB in real-time."""

    def on_epoch_end(self, epoch: int, logs=None):
        # step=epoch gives deterministic x-axis positions across all FL rounds
        wandb.log({k: float(v) for k, v in (logs or {}).items()}, step=epoch)


# SCAFFOLD uses set_memory_growth (NOT set_logical_device_configuration) because
# NVFlare's nvflare/app_opt/tf/scaffold.py calls set_memory_growth at import time.
# Configuring a virtual device first would cause:
#   "ValueError: Cannot set memory growth on device when virtual devices configured"
# Since num_threads=1 ensures only one client runs at a time, memory growth
# without a hard cap is safe — no concurrent GPU contention.
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except RuntimeError as e:
        print(e)

# Add src directory to path to import data and model modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.cifar10_data_utils import load_site_data, preprocess_dataset
from model import ModerateTFNet
from tensorflow.keras import losses

import nvflare.client as flare
from nvflare.app_common.app_constant import AlgorithmConstants
from nvflare.app_opt.tf.scaffold import ScaffoldCallback, TFScaffoldHelper, get_lr_values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--train_idx_root", type=str, default="/tmp/cifar10_splits")
    parser.add_argument("--clip_norm", type=float, default=1.55)
    parser.add_argument("--num_rounds", type=int, default=50)
    parser.add_argument("--n_clients", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--wandb_run_id", type=str, default="",
                        help="Job-scoped ID from job.py; all rounds resume into the same W&B run")
    parser.add_argument("--wandb_project", type=str, default="cifar10-tf-fresh")
    args = parser.parse_args()

    # Initialize NVFlare client API
    flare.init()
    site_name = flare.get_site_name()

    # Per-site WandB run ID. wandb.init/finish are called inside the FL loop so
    # every round flushes before NVFlare can terminate the process.
    _wandb_run_id = f"{args.wandb_run_id}-{site_name}" if args.wandb_run_id else None

    # Load site-specific data
    train_images, train_labels, test_images, test_labels = load_site_data(
        site_name, args.train_idx_root
    )

    # Convert to datasets
    train_ds = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
    test_ds = tf.data.Dataset.from_tensor_slices((test_images, test_labels))

    # Preprocessing
    train_ds = preprocess_dataset(
        train_ds, is_training=True, batch_size=args.batch_size, dataset_size=train_images.shape[0]
    )
    test_ds = preprocess_dataset(
        test_ds, is_training=False, batch_size=args.batch_size, dataset_size=test_images.shape[0]
    )

    # Create model
    model = ModerateTFNet()
    model.build(input_shape=(None, 32, 32, 3))

    loss = losses.SparseCategoricalCrossentropy(from_logits=True)
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, clipnorm=args.clip_norm)

    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    model.summary()

    # Initialize SCAFFOLD helper
    scaffold_helper = TFScaffoldHelper()
    scaffold_helper.init(model=model)

    while flare.is_running():
        # Receive model from server
        input_model = flare.receive()
        print(f"current_round={input_model.current_round}")

        # Re-init WandB each round. resume="allow" + fixed run_id accumulates every
        # round into ONE remote run. finish() before flare.send() guarantees data
        # is flushed even if NVFlare terminates this process after sending.
        wandb.init(
            project=args.wandb_project,
            id=_wandb_run_id,
            resume="allow" if _wandb_run_id else None,
            name=f"scaffold-{site_name}",
            group=f"scaffold-alpha{args.alpha}",
            tags=["cifar10", "scaffold", "tensorflow"],
            job_type="train",
            config={
                "algorithm": "SCAFFOLD",
                "architecture": "ModerateTFNet",
                "dataset": "CIFAR-10",
                "optimizer": "SGD",
                "learning_rate": 0.01,
                "momentum": 0.9,
                "clip_norm": args.clip_norm,
                "batch_size": args.batch_size,
                "epochs_per_round": args.epochs,
                "num_rounds": args.num_rounds,
                "n_clients": args.n_clients,
                "alpha": args.alpha,
                "site": site_name,
            },
        )

        # Load model weights
        for k, v in input_model.params.items():
            model.get_layer(k).set_weights(v)

        # Load SCAFFOLD global controls
        global_ctrl_weights = input_model.meta.get(AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL)
        if not global_ctrl_weights:
            raise ValueError("global_ctrl_weights were empty!")

        scaffold_helper.load_global_controls(weights=global_ctrl_weights)
        c_global_para, c_local_para = scaffold_helper.get_params()

        # Clone global model for SCAFFOLD
        model_global = tf.keras.models.clone_model(model)
        model_global.set_weights(model.get_weights())

        # Evaluate global model
        _, test_global_acc = model.evaluate(x=test_ds, verbose=2)

        start_epoch = args.epochs * input_model.current_round
        end_epoch = start_epoch + args.epochs
        wandb.log({"global_model_accuracy": float(test_global_acc)}, step=start_epoch)
        print(
            f"Accuracy of the received model on round {input_model.current_round}: "
            f"{test_global_acc * 100:.2f}%"
        )

        # Train
        print(f"Train from epoch {start_epoch} to {end_epoch}")
        model.fit(
            x=train_ds,
            epochs=end_epoch,
            validation_data=test_ds,
            callbacks=[WandBKerasCallback(), ScaffoldCallback(scaffold_helper)],
            initial_epoch=start_epoch,
            validation_freq=1,
        )

        curr_lr = get_lr_values(optimizer=optimizer)

        print("Finished Training")

        # Update SCAFFOLD terms
        scaffold_helper.terms_update(
            model=model,
            curr_lr=curr_lr,
            c_global_para=c_global_para,
            c_local_para=c_local_para,
            model_global=model_global,
        )

        # Evaluate local model
        _, test_acc = model.evaluate(x=test_ds, verbose=2)

        wandb.log({"local_model_accuracy": float(test_acc)}, step=end_epoch)
        print(f"Accuracy of the model: {test_acc * 100:.2f}%")

        # Flush WandB BEFORE sending — safe even if NVFlare kills us immediately after.
        wandb.finish(exit_code=0)

        # Send model back to server with SCAFFOLD controls
        output_model = flare.FLModel(
            params={layer.name: layer.get_weights() for layer in model.layers},
            metrics={"accuracy": test_global_acc},
            meta={
                AlgorithmConstants.SCAFFOLD_CTRL_DIFF: scaffold_helper.get_delta_controls(),
            },
        )
        flare.send(output_model)


if __name__ == "__main__":
    main()
