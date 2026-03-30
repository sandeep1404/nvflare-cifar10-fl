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
    """Keras callback that logs per-epoch training metrics directly to WandB in real-time.

    Calls wandb.log() straight from the client process — no NVFlare streaming layer —
    so metrics appear on the dashboard as each epoch finishes.
    """

    def on_epoch_end(self, epoch: int, logs=None):
        """Called at the end of each epoch.

        Args:
            epoch: Absolute (global) epoch number passed by Keras when initial_epoch is set.
            logs: Dict containing training metrics (loss, accuracy, val_loss, val_accuracy).
        """
        # Use Keras's absolute epoch number (provided by initial_epoch) as the
        # WandB step so all rounds map to deterministic x-axis positions:
        #   round 0 → steps 0‥epochs-1, round 1 → steps epochs‥2*epochs-1, …
        # This gives exactly num_rounds*epochs steps for val_loss in the dashboard.
        wandb.log({k: float(v) for k, v in (logs or {}).items()}, step=epoch)

# Hard-cap each client process to 1800 MB so two clients share the 4 GB GPU
# without OOM when NVFlare runs them concurrently or back-to-back in the
# same simulator process.  set_memory_growth=True is intentionally NOT used
# here because it lets TF grab all available VRAM.
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=1800)]
        )
    except RuntimeError as e:
        print(e)



# Add src directory to path to import data and model modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data.cifar10_data_utils import load_site_data, preprocess_dataset
from model import ModerateTFNet
from tensorflow.keras import losses

import nvflare.client as flare

# gpu_devices = tf.config.experimental.list_physical_devices("GPU")
# for device in gpu_devices:
#     tf.config.experimental.set_memory_growth(device, True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--train_idx_root", type=str, default="/tmp/cifar10_splits")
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

    # Per-site WandB run ID (constant across rounds). wandb.init/finish are called
    # inside the FL loop so every round flushes before NVFlare can kill the process.
    _wandb_run_id = f"{args.wandb_run_id}-{site_name}" if args.wandb_run_id else None

    # Load site-specific data
    train_images, train_labels, test_images, test_labels = load_site_data(site_name, args.train_idx_root)

    # Convert to datasets
    
    train_ds = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
    test_ds = tf.data.Dataset.from_tensor_slices((test_images, test_labels))


    # # Convert to datasets using a generator to avoid materializing large tensors
    # def _dataset_from_numpy(images, labels):
    #     def gen():
    #         for img, lbl in zip(images, labels):
    #             yield img, int(lbl)

    #     return tf.data.Dataset.from_generator(
    #         gen,
    #         output_signature=(
    #             tf.TensorSpec(shape=(32, 32, 3), dtype=tf.uint8),
    #             tf.TensorSpec(shape=(), dtype=tf.int32),
    #         ),
    #     )

    # train_ds = _dataset_from_numpy(train_images, train_labels)
    # test_ds = _dataset_from_numpy(test_images, test_labels)

    # Preprocessing
    train_ds = preprocess_dataset(train_ds, is_training=True, batch_size=args.batch_size, dataset_size=train_images.shape[0])
    test_ds = preprocess_dataset(test_ds, is_training=False, batch_size=args.batch_size, dataset_size=test_images.shape[0])

    # Create model
    model = ModerateTFNet()
    model.build(input_shape=(None, 32, 32, 3))

    loss = losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9), loss=loss, metrics=["accuracy"])
    model.summary()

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
            name=f"fedavg-{site_name}",
            group=f"fedavg-alpha{args.alpha}",
            tags=["cifar10", "fedavg", "tensorflow"],
            job_type="train",
            config={
                "algorithm": "FedAvg",
                "architecture": "ModerateTFNet",
                "dataset": "CIFAR-10",
                "optimizer": "SGD",
                "learning_rate": 0.01,
                "momentum": 0.9,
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

        # Evaluate global model
        _, test_global_acc = model.evaluate(x=test_ds, verbose=2)

        start_epoch = args.epochs * input_model.current_round
        end_epoch = start_epoch + args.epochs
        # Merge global accuracy into the first epoch's step for this round
        wandb.log({"global_model_accuracy": float(test_global_acc)}, step=start_epoch)
        print(f"Accuracy of the received model on round {input_model.current_round}: {test_global_acc * 100:.2f}%")

        # Train

        print(f"Train from epoch {start_epoch} to {end_epoch}")
        model.fit(
            x=train_ds,
            epochs=end_epoch,
            validation_data=test_ds,
            callbacks=[WandBKerasCallback()],
            initial_epoch=start_epoch,
            validation_freq=1,
        )

        print("Finished Training")

        # Evaluate local model
        _, test_acc = model.evaluate(x=test_ds, verbose=2)

        # Use step=end_epoch (one past the last Keras callback step end_epoch-1)
        # to avoid step conflicts with the WandBKerasCallback.
        wandb.log({"local_model_accuracy": float(test_acc)}, step=end_epoch)
        print(f"Accuracy of the model: {test_acc * 100:.2f}%")

        # Flush WandB BEFORE sending — safe even if NVFlare kills us immediately after.
        wandb.finish(exit_code=0)

        # Send model back to server
        output_model = flare.FLModel(
            params={layer.name: layer.get_weights() for layer in model.layers}, metrics={"accuracy": test_global_acc}
        )
        flare.send(output_model)


if __name__ == "__main__":
    main()
