#!/bin/bash

# ParetoGFlow - Quick Test with Environment Configuration
# Fast verification test before running full experiments

set -e

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

# Load environment variables
if [ -f .env ]; then
    echo "Loading environment from .env..."
    export $(cat .env | grep -v '^#' | grep -v '^$' | xargs)
else
    echo "⚠ Warning: .env file not found"
    echo "Using default values."
    WANDB_ENTITY="nadhirvincenthassen"
    WANDB_PROJECT="ParetoGFlow-Tests"
    DEVICE="cuda"
fi

# Source experiment configuration
source experiments/experiment_config.sh

echo "============================================================"
echo "ParetoGFlow - Quick Test"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  W&B Entity: ${WANDB_ENTITY}"
echo "  W&B Project: ${WANDB_PROJECT}-Tests"
echo "  Device: ${DEVICE}"
echo ""

# Check W&B login (if not offline/disabled)
if [ "$WANDB_MODE" != "disabled" ] && [ "$WANDB_MODE" != "offline" ]; then
    echo "Checking W&B login..."
    if python -c "import wandb; print('✓ W&B available')" 2>/dev/null; then
        echo "✓ W&B is configured"
    else
        echo "⚠ W&B not available - continuing anyway"
    fi
fi

# Check if data exists
if [ ! -f "data/real/running_example.xes" ]; then
    echo "Data not found. Downloading..."
    python scripts/download_data.py
fi

echo ""
echo "Running quick test (200 iterations, ~2-3 minutes)..."
echo ""

# Build command using quick test configuration
cmd=$(build_train_command \
    "data/real/running_example.xes" \
    "checkpoints/quick_test" \
    "QUICK" \
    "quick_test_$(date +%Y%m%d_%H%M%S)" \
    "test quick verification" \
    "${WANDB_PROJECT}-Tests")

echo "Command:"
echo "$cmd"
echo ""

# Run the command
eval "$cmd"

echo ""
echo "============================================================"
echo "✓ Quick test complete!"
echo "============================================================"
echo ""

if [ "$WANDB_MODE" != "disabled" ]; then
    echo "View results at:"
    echo "  https://wandb.ai/${WANDB_ENTITY}/${WANDB_PROJECT}-Tests"
    echo ""
fi

echo "If successful, run full experiments with:"
echo "  ./experiments/run_all_experiments.sh"
echo ""

