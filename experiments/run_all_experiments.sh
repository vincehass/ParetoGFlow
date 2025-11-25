#!/bin/bash

# ParetoGFlow - Complete Experiment Runner
# This script runs all experiments with proper configuration management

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
    echo "Using default values. Create .env from .env.example for custom configuration."
fi

# Source experiment configuration
source experiments/experiment_config.sh

# ============================================================
# SETUP
# ============================================================

echo "============================================================"
echo "ParetoGFlow - Complete Experiment Suite"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  W&B Entity: ${WANDB_ENTITY}"
echo "  W&B Project: ${WANDB_PROJECT}"
echo "  W&B Mode: ${WANDB_MODE}"
echo "  Device: ${DEVICE}"
echo "  Seed: ${DEFAULT_SEED}"
echo ""

# Check W&B login
if [ "$WANDB_MODE" != "disabled" ] && [ "$WANDB_MODE" != "offline" ]; then
    if ! python -c "import wandb; wandb.login()" 2>/dev/null; then
        echo "⚠ W&B login required. Please run: wandb login"
        echo "Or set WANDB_MODE=offline in .env"
        read -p "Continue anyway? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi
fi

# Create output directories
mkdir -p "$CHECKPOINT_DIR"
mkdir -p "$RESULTS_DIR"
mkdir -p "$LOG_DIR"

# Log file
LOGFILE="$LOG_DIR/experiments_$(date +%Y%m%d_%H%M%S).log"
echo "Logging to: $LOGFILE"
echo ""

# ============================================================
# EXPERIMENT 1: Synthetic Process Patterns
# ============================================================

echo "============================================================"
echo "EXPERIMENT 1: Synthetic Process Patterns"
echo "============================================================"
echo ""

EXPERIMENT_NUM=1

for dataset_name in "${!SYNTHETIC_DATASETS[@]}"; do
    dataset_path="${SYNTHETIC_DATASETS[$dataset_name]}"
    
    print_experiment_info \
        "Exp${EXPERIMENT_NUM}: ${dataset_name}" \
        "$dataset_path" \
        "DEFAULT"
    
    cmd=$(build_train_command \
        "$dataset_path" \
        "$CHECKPOINT_DIR/exp1_${dataset_name}" \
        "DEFAULT" \
        "exp1_${dataset_name}" \
        "exp1 synthetic ${dataset_name} baseline" \
        "$WANDB_PROJECT")
    
    echo "Command: $cmd"
    echo ""
    
    eval "$cmd" 2>&1 | tee -a "$LOGFILE"
    
    echo "✓ Completed: ${dataset_name}"
    echo ""
done

# ============================================================
# EXPERIMENT 2: Real-World Logs
# ============================================================

echo "============================================================"
echo "EXPERIMENT 2: Real-World Process Logs"
echo "============================================================"
echo ""

EXPERIMENT_NUM=2

for dataset_name in "${!REAL_DATASETS[@]}"; do
    dataset_path="${REAL_DATASETS[$dataset_name]}"
    
    print_experiment_info \
        "Exp${EXPERIMENT_NUM}: ${dataset_name}" \
        "$dataset_path" \
        "DEFAULT"
    
    cmd=$(build_train_command \
        "$dataset_path" \
        "$CHECKPOINT_DIR/exp2_${dataset_name}" \
        "DEFAULT" \
        "exp2_${dataset_name}" \
        "exp2 real ${dataset_name}" \
        "$WANDB_PROJECT")
    
    echo "Command: $cmd"
    echo ""
    
    eval "$cmd" 2>&1 | tee -a "$LOGFILE"
    
    echo "✓ Completed: ${dataset_name}"
    echo ""
done

# ============================================================
# EXPERIMENT 3: Ablation Studies
# ============================================================

echo "============================================================"
echo "EXPERIMENT 3: Ablation Studies"
echo "============================================================"
echo ""

EXPERIMENT_NUM=3
ABLATION_DATASET="data/synthetic/complex.xes"

# With energy filter
print_experiment_info \
    "Exp${EXPERIMENT_NUM}: Energy Filter ON" \
    "$ABLATION_DATASET" \
    "DEFAULT"

cmd=$(build_train_command \
    "$ABLATION_DATASET" \
    "$CHECKPOINT_DIR/exp3_energy_on" \
    "DEFAULT" \
    "exp3_energy_ON" \
    "exp3 ablation energy_filter_on" \
    "${WANDB_PROJECT}-Ablation")

echo "Command: $cmd"
echo ""

eval "$cmd" 2>&1 | tee -a "$LOGFILE"

echo "✓ Completed: Energy Filter ON"
echo ""

# Without energy filter
print_experiment_info \
    "Exp${EXPERIMENT_NUM}: Energy Filter OFF" \
    "$ABLATION_DATASET" \
    "NO_ENERGY"

cmd=$(build_train_command \
    "$ABLATION_DATASET" \
    "$CHECKPOINT_DIR/exp3_energy_off" \
    "NO_ENERGY" \
    "exp3_energy_OFF" \
    "exp3 ablation energy_filter_off" \
    "${WANDB_PROJECT}-Ablation")

echo "Command: $cmd"
echo ""

eval "$cmd" 2>&1 | tee -a "$LOGFILE"

echo "✓ Completed: Energy Filter OFF"
echo ""

# ============================================================
# EXPERIMENT 4: Hyperparameter Sensitivity
# ============================================================

echo "============================================================"
echo "EXPERIMENT 4: Hyperparameter Sensitivity"
echo "============================================================"
echo ""

EXPERIMENT_NUM=4
HYPERPARAM_DATASET="data/synthetic/complex.xes"

# Test different network sizes
for config_name in "SMALL" "DEFAULT" "LARGE"; do
    config_lower=$(echo "$config_name" | tr '[:upper:]' '[:lower:]')
    
    print_experiment_info \
        "Exp${EXPERIMENT_NUM}: ${config_name} Network" \
        "$HYPERPARAM_DATASET" \
        "$config_name"
    
    cmd=$(build_train_command \
        "$HYPERPARAM_DATASET" \
        "$CHECKPOINT_DIR/exp4_${config_lower}" \
        "$config_name" \
        "exp4_${config_lower}" \
        "exp4 hyperparameter network_size ${config_lower}" \
        "${WANDB_PROJECT}-Hyperparameters")
    
    echo "Command: $cmd"
    echo ""
    
    eval "$cmd" 2>&1 | tee -a "$LOGFILE"
    
    echo "✓ Completed: ${config_name} Network"
    echo ""
done

# ============================================================
# SUMMARY
# ============================================================

echo "============================================================"
echo "ALL EXPERIMENTS COMPLETE!"
echo "============================================================"
echo ""
echo "Summary:"
echo "  Experiment 1: Synthetic patterns (${#SYNTHETIC_DATASETS[@]} runs)"
echo "  Experiment 2: Real-world logs (${#REAL_DATASETS[@]} runs)"
echo "  Experiment 3: Ablation studies (2 runs)"
echo "  Experiment 4: Hyperparameters (3 runs)"
echo ""
echo "Total runs: $((${#SYNTHETIC_DATASETS[@]} + ${#REAL_DATASETS[@]} + 5))"
echo ""
echo "Results:"
echo "  Checkpoints: $CHECKPOINT_DIR"
echo "  Logs: $LOGFILE"
echo ""

if [ "$WANDB_MODE" != "disabled" ]; then
    echo "W&B Dashboards:"
    echo "  Main: https://wandb.ai/${WANDB_ENTITY}/${WANDB_PROJECT}"
    echo "  Ablation: https://wandb.ai/${WANDB_ENTITY}/${WANDB_PROJECT}-Ablation"
    echo "  Hyperparameters: https://wandb.ai/${WANDB_ENTITY}/${WANDB_PROJECT}-Hyperparameters"
fi

echo ""
echo "Next steps:"
echo "  1. View results in W&B dashboard"
echo "  2. Compare metrics across experiments"
echo "  3. Download best models"
echo "  4. Generate publication reports"
echo ""

