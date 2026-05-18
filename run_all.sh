#!/bin/bash
set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate cv_hw

cd ~/cv_hw2

echo "============================================="
echo "Starting all CIFAR-100 experiments"
echo "Start time: $(date)"
echo "============================================="

EXPERIMENTS=(
    "e1_baseline"
    "e2_baseline_bn"
    "e3_baseline_aug"
    "e4_resnet"
    "e5_resnet_se"
    "e6_wrn"
)

for exp in "${EXPERIMENTS[@]}"; do
    echo ""
    echo "============================================="
    echo "Running: $exp"
    echo "Time: $(date)"
    echo "============================================="

    python scripts/train.py --exp "$exp" --wandb

    echo ""
    echo "Finished: $exp at $(date)"
done

echo ""
echo "============================================="
echo "All experiments completed!"
echo "End time: $(date)"
echo "============================================="

# Generate plots
echo ""
echo "Generating result plots..."
python scripts/plot_results.py

echo "Done!"
