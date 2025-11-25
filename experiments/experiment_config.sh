#!/usr/bin/env bash

# ParetoGFlow Experiment Configuration
# This file defines all experiment configurations
# Compatible with bash 3.2+ (macOS default)

# Load environment variables
if [ -f .env ]; then
    export $(cat .env | grep -v '^#' | grep -v '^$' | xargs)
fi

# ============================================================
# HELPER FUNCTIONS TO GET CONFIG VALUES
# ============================================================

get_config_value() {
    local config_name=$1
    local param_name=$2
    
    case "$config_name:$param_name" in
        # QUICK Configuration
        QUICK:hidden_dim) echo "128" ;;
        QUICK:n_preferences) echo "5" ;;
        QUICK:n_neighbors) echo "2" ;;
        QUICK:learning_rate) echo "0.001" ;;
        QUICK:batch_size) echo "8" ;;
        QUICK:n_iterations) echo "200" ;;
        QUICK:eval_interval) echo "50" ;;
        QUICK:max_tree_size) echo "30" ;;
        QUICK:beta_min) echo "0.1" ;;
        QUICK:beta_max) echo "5.0" ;;
        
        # DEFAULT Configuration
        DEFAULT:hidden_dim) echo "256" ;;
        DEFAULT:n_preferences) echo "20" ;;
        DEFAULT:n_neighbors) echo "3" ;;
        DEFAULT:learning_rate) echo "0.001" ;;
        DEFAULT:batch_size) echo "32" ;;
        DEFAULT:n_iterations) echo "1000" ;;
        DEFAULT:eval_interval) echo "100" ;;
        DEFAULT:max_tree_size) echo "50" ;;
        DEFAULT:beta_min) echo "0.1" ;;
        DEFAULT:beta_max) echo "10.0" ;;
        
        # SMALL Configuration
        SMALL:hidden_dim) echo "128" ;;
        SMALL:n_preferences) echo "10" ;;
        SMALL:n_neighbors) echo "2" ;;
        SMALL:learning_rate) echo "0.001" ;;
        SMALL:batch_size) echo "32" ;;
        SMALL:n_iterations) echo "1000" ;;
        SMALL:eval_interval) echo "100" ;;
        SMALL:max_tree_size) echo "50" ;;
        SMALL:beta_min) echo "0.1" ;;
        SMALL:beta_max) echo "10.0" ;;
        
        # LARGE Configuration
        LARGE:hidden_dim) echo "512" ;;
        LARGE:n_preferences) echo "30" ;;
        LARGE:n_neighbors) echo "5" ;;
        LARGE:learning_rate) echo "0.0005" ;;
        LARGE:batch_size) echo "32" ;;
        LARGE:n_iterations) echo "1500" ;;
        LARGE:eval_interval) echo "100" ;;
        LARGE:max_tree_size) echo "100" ;;
        LARGE:beta_min) echo "0.1" ;;
        LARGE:beta_max) echo "15.0" ;;
        
        # NO_ENERGY Configuration (Ablation)
        NO_ENERGY:hidden_dim) echo "256" ;;
        NO_ENERGY:n_preferences) echo "20" ;;
        NO_ENERGY:n_neighbors) echo "3" ;;
        NO_ENERGY:learning_rate) echo "0.001" ;;
        NO_ENERGY:batch_size) echo "32" ;;
        NO_ENERGY:n_iterations) echo "1000" ;;
        NO_ENERGY:eval_interval) echo "100" ;;
        NO_ENERGY:max_tree_size) echo "50" ;;
        NO_ENERGY:beta_min) echo "0.0" ;;
        NO_ENERGY:beta_max) echo "0.0" ;;
        
        *) echo "" ;;
    esac
}

# Function to build training command
build_train_command() {
    local log_path=$1
    local output_dir=$2
    local config_name=$3
    local wandb_name=$4
    local wandb_tags=$5
    local wandb_project=${6:-$WANDB_PROJECT}
    
    # Build command
    local cmd="python src/train.py"
    cmd="$cmd --log_path $log_path"
    cmd="$cmd --output_dir $output_dir"
    cmd="$cmd --hidden_dim $(get_config_value $config_name hidden_dim)"
    cmd="$cmd --n_preferences $(get_config_value $config_name n_preferences)"
    cmd="$cmd --n_neighbors $(get_config_value $config_name n_neighbors)"
    cmd="$cmd --learning_rate $(get_config_value $config_name learning_rate)"
    cmd="$cmd --batch_size $(get_config_value $config_name batch_size)"
    cmd="$cmd --n_iterations $(get_config_value $config_name n_iterations)"
    cmd="$cmd --eval_interval $(get_config_value $config_name eval_interval)"
    cmd="$cmd --max_tree_size $(get_config_value $config_name max_tree_size)"
    cmd="$cmd --beta_min $(get_config_value $config_name beta_min)"
    cmd="$cmd --beta_max $(get_config_value $config_name beta_max)"
    cmd="$cmd --device ${DEVICE:-cuda}"
    cmd="$cmd --seed ${DEFAULT_SEED:-42}"
    
    # Add W&B if enabled
    if [ "$WANDB_MODE" != "disabled" ]; then
        cmd="$cmd --use_wandb"
        cmd="$cmd --wandb_entity ${WANDB_ENTITY}"
        cmd="$cmd --wandb_project $wandb_project"
        cmd="$cmd --wandb_name \"$wandb_name\""
        [ -n "$wandb_tags" ] && cmd="$cmd --wandb_tags $wandb_tags"
    fi
    
    echo "$cmd"
}

# Function to print experiment info
print_experiment_info() {
    local exp_name=$1
    local dataset=$2
    local config=$3
    
    echo "=================================================="
    echo "Experiment: $exp_name"
    echo "=================================================="
    echo "Dataset: $dataset"
    echo "Configuration: $config"
    echo "W&B Entity: ${WANDB_ENTITY}"
    echo "W&B Project: ${WANDB_PROJECT}"
    echo "Device: ${DEVICE}"
    echo "=================================================="
    echo ""
}

# Export functions for use in other scripts
export -f build_train_command
export -f print_experiment_info
export -f get_config_value

