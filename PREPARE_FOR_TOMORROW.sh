#!/usr/bin/env bash

# ============================================================================
# PREPARATION SCRIPT FOR TOMORROW'S EXPERIMENTS
# ============================================================================
# This script prepares everything for running the complete workflow tomorrow
# ============================================================================

set -e

echo "========================================================================"
echo " PREPARING FOR TOMORROW'S EXPERIMENTS"
echo "========================================================================"
echo ""

# Step 1: Verify datasets
echo "1. Verifying datasets..."
if [ ! -d "data/real/healthcare" ]; then
    echo "  ⚠  Datasets not found! Generating now..."
    python scripts/download_real_world_datasets.py
fi

DATASET_COUNT=$(find data/real -name "*.xes" | wc -l)
echo "  ✓ Found $DATASET_COUNT real-world datasets"

SYNTHETIC_COUNT=$(find data/synthetic -name "*.xes" | wc -l)
echo "  ✓ Found $SYNTHETIC_COUNT synthetic datasets"

# Step 2: Verify environment
echo ""
echo "2. Verifying environment..."

if [ ! -f ".env" ]; then
    echo "  ⚠  .env file not found!"
    echo "  Please create .env with your WANDB_API_KEY"
    exit 1
fi

# Check if W&B is configured
if grep -q "WANDB_API_KEY=$" .env || grep -q "WANDB_API_KEY=your_api_key" .env; then
    echo "  ⚠  WANDB_API_KEY not configured in .env"
    echo "  Please add your API key from: https://wandb.ai/authorize"
    exit 1
else
    echo "  ✓ W&B API key configured"
fi

# Step 3: Verify Python dependencies
echo ""
echo "3. Verifying Python dependencies..."
python -c "import pm4py, torch, wandb" 2>/dev/null
if [ $? -eq 0 ]; then
    echo "  ✓ All dependencies installed"
else
    echo "  ⚠  Missing dependencies! Installing..."
    pip install -r requirements.txt
fi

# Step 4: Install package
echo ""
echo "4. Installing ParetoGFlow package..."
pip install -e . > /dev/null 2>&1
echo "  ✓ Package installed"

# Step 5: Make scripts executable
echo ""
echo "5. Making scripts executable..."
find experiments -name "*.sh" -type f -exec chmod +x {} \; 2>/dev/null || true
find scripts -name "*.sh" -type f -exec chmod +x {} \; 2>/dev/null || true
find . -maxdepth 1 -name "*.sh" -type f -exec chmod +x {} \; 2>/dev/null || true
echo "  ✓ Scripts are executable"

# Step 6: Create output directories
echo ""
echo "6. Creating output directories..."
mkdir -p logs/experiments
mkdir -p results/by_domain
mkdir -p checkpoints/by_domain
mkdir -p results/visualizations
echo "  ✓ Directories created"

# Step 7: Test quick run
echo ""
echo "7. Running quick test (optional)..."
read -p "Do you want to run a quick test? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "  Running 50-iteration test..."
    python src/train.py \
        --log_path data/real/healthcare/hospital_billing.xes \
        --output_dir checkpoints/test \
        --n_iterations 50 \
        --eval_interval 25 \
        --batch_size 4 \
        --n_preferences 3 \
        --device cpu \
        --use_wandb \
        --wandb_project ParetoGFlow-Test \
        --wandb_name preparation_test
    
    if [ $? -eq 0 ]; then
        echo "  ✓ Test successful!"
    else
        echo "  ✗ Test failed! Check errors above"
        exit 1
    fi
else
    echo "  Skipping test"
fi

# Step 8: Generate summary
echo ""
echo "========================================================================"
echo " ✅ PREPARATION COMPLETE!"
echo "========================================================================"
echo ""
echo "System Status:"
echo "  Datasets: $DATASET_COUNT real-world + $SYNTHETIC_COUNT synthetic"
echo "  Python: $(python --version)"
echo "  PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "  PM4Py: $(python -c 'import pm4py; print(pm4py.__version__)')"
echo "  W&B: Configured ✓"
echo ""
echo "Ready to run: 21 experiments across 7 domains"
echo ""
echo "========================================================================"
echo " TOMORROW'S WORKFLOW"
echo "========================================================================"
echo ""
echo "Option 1: Run Complete Workflow (All 21 experiments, 12-18 hours)"
echo "  Command: ./experiments/COMPLETE_WORKFLOW.sh"
echo ""
echo "Option 2: Run Domain-Specific Experiments"
echo "  Healthcare:    ./experiments/run_healthcare.sh"
echo "  Finance:       ./experiments/run_finance.sh"
echo "  Manufacturing: ./experiments/run_manufacturing.sh"
echo "  IT/Network:    ./experiments/run_it_network.sh"
echo "  Government:    ./experiments/run_government.sh"
echo "  Education:     ./experiments/run_education.sh"
echo ""
echo "Option 3: Run Subset"
echo "  Quick (1 hour):   ./experiments/run_quick_subset.sh"
echo "  Medium (4 hours): ./experiments/run_medium_subset.sh"
echo ""
echo "Monitoring:"
echo "  W&B Dashboard: https://wandb.ai/$(grep WANDB_ENTITY .env | cut -d'=' -f2)"
echo "  Live logs: tail -f logs/experiments/complete_workflow_*.log"
echo ""
echo "========================================================================"
echo " 🚀 EVERYTHING IS READY FOR TOMORROW!"
echo "========================================================================"
echo ""

