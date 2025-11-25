#!/bin/bash

# ParetoGFlow Experiment Runner with Weights & Biases
# Entity: nadhirvincenthassen
# This script runs a comprehensive set of experiments for the paper

set -e

echo "============================================================"
echo "ParetoGFlow Experiments with Weights & Biases"
echo "Entity: nadhirvincenthassen"
echo "============================================================"
echo ""

# Check if wandb is logged in
if ! wandb whoami &> /dev/null; then
    echo "⚠ Please login to Weights & Biases first:"
    echo "  wandb login"
    exit 1
fi

echo "✓ Logged in to W&B as: $(wandb whoami)"
echo ""

# Activate environment
if [ -n "$CONDA_DEFAULT_ENV" ]; then
    echo "✓ Conda environment: $CONDA_DEFAULT_ENV"
elif [ -d "venv" ]; then
    source venv/bin/activate
    echo "✓ Virtual environment activated"
fi

# Configuration
PROJECT="ParetoGFlow"
ENTITY="nadhirvincenthassen"
DEVICE="cuda"  # Change to "cpu" if no GPU

echo "Configuration:"
echo "  Project: $PROJECT"
echo "  Entity: $ENTITY"
echo "  Device: $DEVICE"
echo ""

# ============================================================
# Experiment 1: Baseline on Synthetic Logs
# ============================================================

echo "=================================================="
echo "Experiment 1: Synthetic Process Patterns"
echo "=================================================="
echo ""

# Sequential process
echo "[1/5] Training on Sequential Process..."
python src/train.py \
    --log_path data/synthetic/sequential.xes \
    --output_dir checkpoints/exp1_sequential \
    --n_iterations 500 \
    --batch_size 16 \
    --n_preferences 10 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project $PROJECT \
    --wandb_entity $ENTITY \
    --wandb_name "exp1_sequential" \
    --wandb_tags exp1 synthetic sequential baseline

# Choice process
echo "[2/5] Training on Choice Process..."
python src/train.py \
    --log_path data/synthetic/choice.xes \
    --output_dir checkpoints/exp1_choice \
    --n_iterations 500 \
    --batch_size 16 \
    --n_preferences 10 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project $PROJECT \
    --wandb_entity $ENTITY \
    --wandb_name "exp1_choice" \
    --wandb_tags exp1 synthetic choice baseline

# Parallel process
echo "[3/5] Training on Parallel Process..."
python src/train.py \
    --log_path data/synthetic/parallel.xes \
    --output_dir checkpoints/exp1_parallel \
    --n_iterations 500 \
    --batch_size 16 \
    --n_preferences 10 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project $PROJECT \
    --wandb_entity $ENTITY \
    --wandb_name "exp1_parallel" \
    --wandb_tags exp1 synthetic parallel baseline

# Loop process
echo "[4/5] Training on Loop Process..."
python src/train.py \
    --log_path data/synthetic/loop.xes \
    --output_dir checkpoints/exp1_loop \
    --n_iterations 500 \
    --batch_size 16 \
    --n_preferences 10 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project $PROJECT \
    --wandb_entity $ENTITY \
    --wandb_name "exp1_loop" \
    --wandb_tags exp1 synthetic loop baseline

# Complex process
echo "[5/5] Training on Complex Process..."
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --output_dir checkpoints/exp1_complex \
    --n_iterations 1000 \
    --batch_size 32 \
    --n_preferences 20 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project $PROJECT \
    --wandb_entity $ENTITY \
    --wandb_name "exp1_complex" \
    --wandb_tags exp1 synthetic complex baseline

echo "✓ Experiment 1 Complete"
echo ""

# ============================================================
# Experiment 2: Real-World Logs
# ============================================================

echo "=================================================="
echo "Experiment 2: Real-World Process Logs"
echo "=================================================="
echo ""

# Running example
echo "[1/2] Training on Running Example..."
python src/train.py \
    --log_path data/real/running_example.xes \
    --output_dir checkpoints/exp2_running \
    --n_iterations 500 \
    --batch_size 8 \
    --n_preferences 10 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project $PROJECT \
    --wandb_entity $ENTITY \
    --wandb_name "exp2_running_example" \
    --wandb_tags exp2 real running_example

# Receipt process
echo "[2/2] Training on Receipt Process..."
python src/train.py \
    --log_path data/real/receipt.xes \
    --output_dir checkpoints/exp2_receipt \
    --n_iterations 1000 \
    --batch_size 32 \
    --n_preferences 20 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --max_tree_size 50 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project $PROJECT \
    --wandb_entity $ENTITY \
    --wandb_name "exp2_receipt" \
    --wandb_tags exp2 real receipt

echo "✓ Experiment 2 Complete"
echo ""

# ============================================================
# Experiment 3: Ablation Studies
# ============================================================

echo "=================================================="
echo "Experiment 3: Ablation Studies"
echo "=================================================="
echo ""

# With energy filter (default)
echo "[1/2] With Energy Filter..."
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --output_dir checkpoints/exp3_with_energy \
    --n_iterations 1000 \
    --batch_size 32 \
    --n_preferences 20 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --beta_min 0.1 --beta_max 10.0 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project "${PROJECT}-Ablation" \
    --wandb_entity $ENTITY \
    --wandb_name "ablation_energy_ON" \
    --wandb_tags exp3 ablation energy_filter_on

# Without energy filter
echo "[2/2] Without Energy Filter..."
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --output_dir checkpoints/exp3_no_energy \
    --n_iterations 1000 \
    --batch_size 32 \
    --n_preferences 20 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --beta_min 0.0 --beta_max 0.0 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project "${PROJECT}-Ablation" \
    --wandb_entity $ENTITY \
    --wandb_name "ablation_energy_OFF" \
    --wandb_tags exp3 ablation energy_filter_off

echo "✓ Experiment 3 Complete"
echo ""

# ============================================================
# Experiment 4: Hyperparameter Sensitivity
# ============================================================

echo "=================================================="
echo "Experiment 4: Hyperparameter Sensitivity"
echo "=================================================="
echo ""

# Different network sizes
echo "[1/3] Small Network (hidden_dim=128)..."
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --output_dir checkpoints/exp4_small \
    --n_iterations 1000 \
    --batch_size 32 \
    --n_preferences 20 \
    --hidden_dim 128 \
    --learning_rate 0.001 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project "${PROJECT}-Hyperparameters" \
    --wandb_entity $ENTITY \
    --wandb_name "hyperparam_hidden128" \
    --wandb_tags exp4 hyperparameter hidden_dim small

echo "[2/3] Medium Network (hidden_dim=256)..."
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --output_dir checkpoints/exp4_medium \
    --n_iterations 1000 \
    --batch_size 32 \
    --n_preferences 20 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project "${PROJECT}-Hyperparameters" \
    --wandb_entity $ENTITY \
    --wandb_name "hyperparam_hidden256" \
    --wandb_tags exp4 hyperparameter hidden_dim medium

echo "[3/3] Large Network (hidden_dim=512)..."
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --output_dir checkpoints/exp4_large \
    --n_iterations 1000 \
    --batch_size 32 \
    --n_preferences 20 \
    --hidden_dim 512 \
    --learning_rate 0.001 \
    --device $DEVICE \
    --use_wandb \
    --wandb_project "${PROJECT}-Hyperparameters" \
    --wandb_entity $ENTITY \
    --wandb_name "hyperparam_hidden512" \
    --wandb_tags exp4 hyperparameter hidden_dim large

echo "✓ Experiment 4 Complete"
echo ""

# ============================================================
# Summary
# ============================================================

echo "============================================================"
echo "All Experiments Complete!"
echo "============================================================"
echo ""
echo "View your results at:"
echo "  https://wandb.ai/$ENTITY/$PROJECT"
echo ""
echo "Experiment Summary:"
echo "  Experiment 1: Synthetic patterns (5 runs)"
echo "  Experiment 2: Real-world logs (2 runs)"
echo "  Experiment 3: Ablation studies (2 runs)"
echo "  Experiment 4: Hyperparameters (3 runs)"
echo ""
echo "Total runs: 12"
echo ""
echo "Next steps:"
echo "  1. View runs in W&B dashboard"
echo "  2. Compare metrics across experiments"
echo "  3. Download best models"
echo "  4. Generate reports for publication"
echo ""

