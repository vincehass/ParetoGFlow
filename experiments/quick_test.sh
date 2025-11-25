#!/bin/bash

# Quick test experiment with W&B
# Run this first to verify W&B integration

set -e

echo "============================================================"
echo "ParetoGFlow - Quick Test with W&B"
echo "Entity: nadhirvincenthassen"
echo "============================================================"
echo ""

# Check wandb login
if ! wandb whoami &> /dev/null; then
    echo "⚠ Please login to Weights & Biases first:"
    echo "  wandb login"
    exit 1
fi

echo "✓ Logged in as: $(wandb whoami)"
echo ""

# Run quick test
echo "Running quick test (200 iterations)..."
echo ""

python src/train.py \
    --log_path data/real/running_example.xes \
    --output_dir checkpoints/quick_test \
    --n_iterations 200 \
    --batch_size 8 \
    --n_preferences 5 \
    --hidden_dim 128 \
    --learning_rate 0.001 \
    --eval_interval 50 \
    --device cuda \
    --use_wandb \
    --wandb_project ParetoGFlow-Tests \
    --wandb_entity nadhirvincenthassen \
    --wandb_name "quick_test_$(date +%Y%m%d_%H%M%S)" \
    --wandb_tags test quick

echo ""
echo "============================================================"
echo "✓ Quick test complete!"
echo "============================================================"
echo ""
echo "Check your results at:"
echo "  https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests"
echo ""
echo "If successful, run full experiments with:"
echo "  ./experiments/run_experiments.sh"
echo ""

