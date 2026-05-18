#!/bin/bash
set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate cv_hw

cd ~/cv_hw2

echo "============================================="
echo "Starting new experiments (ResNet-50, SE-ResNet-50, DenseNet-121, DenseNet-169)"
echo "Start time: $(date)"
echo "============================================="

EXPERIMENTS=(
    "e7_resnet50"
    "e8_seresnet50"
    "e9_densenet121"
    "e10_densenet169"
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
echo "All new experiments completed!"
echo "End time: $(date)"
echo "============================================="

# Generate plots
echo ""
echo "Generating result plots..."
python scripts/plot_results.py

echo "Done!"
