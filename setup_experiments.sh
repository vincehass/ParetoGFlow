#!/bin/bash

# ParetoGFlow Experiment Setup Script
# This script helps you set up everything needed to run experiments

set -e

echo "============================================================"
echo "ParetoGFlow Experiment Setup"
echo "============================================================"
echo ""

# Step 1: Check .env file
if [ ! -f .env ]; then
    echo "Creating .env file from template..."
    cp .env.example .env
    echo "✓ Created .env file"
    echo ""
    echo "⚠️  IMPORTANT: Edit .env and add your WANDB_API_KEY"
    echo "   Get your API key from: https://wandb.ai/authorize"
    echo ""
    read -p "Press Enter when you've added your API key to .env..."
else
    echo "✓ .env file exists"
fi

# Step 2: Check W&B API key
echo ""
echo "Checking W&B configuration..."
if grep -q "WANDB_API_KEY=$" .env || grep -q "WANDB_API_KEY=your_api_key" .env; then
    echo "⚠️  Warning: WANDB_API_KEY not set in .env"
    echo "   Get your key from: https://wandb.ai/authorize"
    echo ""
    read -p "Do you want to continue anyway? (y/n) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo "✓ WANDB_API_KEY is configured"
fi

# Step 3: Load environment
echo ""
echo "Loading environment variables..."
export $(cat .env | grep -v '^#' | grep -v '^$' | xargs)
echo "✓ Environment loaded"
echo "  Entity: $WANDB_ENTITY"
echo "  Project: $WANDB_PROJECT"
echo "  Device: $DEVICE"

# Step 4: Check Python and dependencies
echo ""
echo "Checking Python environment..."
if python -c "import wandb, torch, pm4py" 2>/dev/null; then
    echo "✓ All dependencies installed"
else
    echo "⚠️  Some dependencies missing"
    read -p "Install dependencies now? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        pip install -r requirements.txt
    fi
fi

# Step 5: Check/download data
echo ""
echo "Checking data files..."
if [ -f "data/real/running_example.xes" ]; then
    echo "✓ Data files exist"
else
    echo "Downloading sample data..."
    python scripts/download_data.py
    echo "✓ Data downloaded"
fi

if [ -f "data/synthetic/complex.xes" ]; then
    echo "✓ Synthetic data exists"
else
    echo "Generating synthetic logs..."
    python scripts/generate_synthetic_logs.py --n_traces 50
    echo "✓ Synthetic data generated"
fi

# Step 6: Login to W&B
echo ""
echo "Checking W&B login..."
if python -c "import wandb; wandb.login()" 2>/dev/null; then
    echo "✓ Logged in to W&B"
else
    echo "Logging in to W&B..."
    wandb login
fi

# Step 7: Create directories
echo ""
echo "Creating output directories..."
mkdir -p checkpoints results logs
echo "✓ Directories created"

# Step 8: Make scripts executable
echo ""
echo "Making scripts executable..."
chmod +x experiments/*.sh
echo "✓ Scripts are executable"

# Summary
echo ""
echo "============================================================"
echo "✓ Setup Complete!"
echo "============================================================"
echo ""
echo "You're ready to run experiments!"
echo ""
echo "Next steps:"
echo ""
echo "1. Run quick test (2-3 minutes):"
echo "   ./experiments/run_quick_test.sh"
echo ""
echo "2. View results in W&B:"
echo "   https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT-Tests"
echo ""
echo "3. If successful, run full experiments (2-4 hours):"
echo "   ./experiments/run_all_experiments.sh"
echo ""
echo "4. Monitor all experiments:"
echo "   https://wandb.ai/$WANDB_ENTITY"
echo ""
echo "Configuration:"
echo "  - Environment: .env"
echo "  - Hyperparameters: configs/hyperparameters.yaml"
echo "  - Experiment config: experiments/experiment_config.sh"
echo ""
echo "Documentation:"
echo "  - EXPERIMENTS_GUIDE.md - Complete guide"
echo "  - WANDB_GUIDE.md - W&B integration details"
echo ""

