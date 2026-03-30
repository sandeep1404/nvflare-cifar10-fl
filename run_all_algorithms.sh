#!/usr/bin/env bash
# ============================================================================
# run_all_algorithms.sh
#
# Runs FedAvg, FedProx, FedOpt, and SCAFFOLD sequentially on CIFAR-10
# with the SAME data split so that WandB results are directly comparable.
#
# All runs log to the same WandB project (controlled via --wandb_project, default: cifar10-tf-fresh).
# Each algorithm creates its own group (fedavg-alpha…, fedprox-alpha…, …)
# and within a group each site gets its own run.
#
# Usage:
#   bash run_all_algorithms.sh                       # defaults
#   bash run_all_algorithms.sh --n_clients 2 --num_rounds 4 --alpha 0.1
# ============================================================================

set -euo pipefail

# ── Fix: tell XLA/TensorFlow where to find libdevice.10.bc ─────────────────
# Without this, GPU graph execution fails with "libdevice not found at ./libdevice.10.bc"
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_cuda_data_dir=/usr/local/cuda-12.8}"

# ── Defaults (overridable via CLI) ─────────────────────────────────────────
N_CLIENTS=${N_CLIENTS:-2}
NUM_ROUNDS=${NUM_ROUNDS:-5}
BATCH_SIZE=${BATCH_SIZE:-32}
EPOCHS=${EPOCHS:-4}
ALPHA=${ALPHA:-0.1}
WANDB_PROJECT=${WANDB_PROJECT:-cifar10-tf-fresh}

# Parse optional CLI overrides
while [[ $# -gt 0 ]]; do
    case "$1" in
        --n_clients)      N_CLIENTS="$2";      shift 2 ;;
        --num_rounds)     NUM_ROUNDS="$2";     shift 2 ;;
        --batch_size)     BATCH_SIZE="$2";     shift 2 ;;
        --epochs)         EPOCHS="$2";         shift 2 ;;
        --alpha)          ALPHA="$2";          shift 2 ;;
        --wandb_project)  WANDB_PROJECT="$2";  shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMON_ARGS="--n_clients ${N_CLIENTS} --num_rounds ${NUM_ROUNDS} --batch_size ${BATCH_SIZE} --epochs ${EPOCHS} --alpha ${ALPHA} --wandb_project ${WANDB_PROJECT}"

echo "============================================================"
echo " CIFAR-10 TF — Federated Algorithm Comparison"
echo "============================================================"
echo " n_clients   = ${N_CLIENTS}"
echo " num_rounds  = ${NUM_ROUNDS}"
echo " batch_size  = ${BATCH_SIZE}"
echo " epochs/rnd  = ${EPOCHS}"
echo " alpha       = ${ALPHA}"
echo " WandB proj  = ${WANDB_PROJECT}"
echo "============================================================"
echo ""

# ── 1. FedAvg ──────────────────────────────────────────────────────────────
echo "▶ [1/4] Running FedAvg …"
cd "${SCRIPT_DIR}/cifar10_fedavg"
python job.py ${COMMON_ARGS}
echo "✓ FedAvg completed."
echo ""

# ── 2. FedProx ─────────────────────────────────────────────────────────────
echo "▶ [2/4] Running FedProx …"
cd "${SCRIPT_DIR}/cifar10_fedprox"
python job.py ${COMMON_ARGS}
echo "✓ FedProx completed."
echo ""

# ── 3. FedOpt ──────────────────────────────────────────────────────────────
echo "▶ [3/4] Running FedOpt …"
cd "${SCRIPT_DIR}/cifar10_fedopt"
python job.py ${COMMON_ARGS}
echo "✓ FedOpt completed."
echo ""

# ── 4. SCAFFOLD ────────────────────────────────────────────────────────────
echo "▶ [4/4] Running SCAFFOLD …"
cd "${SCRIPT_DIR}/cifar10_scaffold"
python job.py ${COMMON_ARGS}
echo "✓ SCAFFOLD completed."
echo ""

echo "============================================================"
echo " All 4 algorithms finished!"
echo ""
echo " Open the WandB project to compare:"
echo "   https://wandb.ai/<your-entity>/cifar10-tf-comparison"
echo ""
echo " Suggested comparisons in the WandB dashboard:"
echo "   • Group by config.algorithm → overlay global_model_accuracy"
echo "   • Panel per site → loss / accuracy convergence curves"
echo "   • Table view → final local_model_accuracy per algo × site"
echo "============================================================"
