#!/bin/bash

# ParetoGFlow Automated Installation Script
# This script automates the entire setup process from the README

set -e  # Exit on error

echo "============================================================"
echo "ParetoGFlow Installation Script"
echo "============================================================"
echo ""

# Color codes for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to print colored output
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Check if conda is available
echo "Checking for Conda..."
if command -v conda &> /dev/null; then
    print_success "Conda is installed"
    USE_CONDA=true
else
    print_warning "Conda not found, will use venv instead"
    USE_CONDA=false
fi

# Step 1: Create Virtual Environment
echo ""
echo "Step 1: Creating virtual environment..."
echo "------------------------------------------------------------"

if [ "$USE_CONDA" = true ]; then
    # Check if environment already exists
    if conda env list | grep -q "pareto_gflow"; then
        print_warning "Environment 'pareto_gflow' already exists"
        read -p "Do you want to remove it and create a new one? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            conda env remove -n pareto_gflow -y
            conda create -n pareto_gflow python=3.9 -y
            print_success "Created new Conda environment 'pareto_gflow'"
        fi
    else
        conda create -n pareto_gflow python=3.9 -y
        print_success "Created Conda environment 'pareto_gflow'"
    fi
    
    # Activate environment
    eval "$(conda shell.bash hook)"
    conda activate pareto_gflow
    print_success "Activated environment 'pareto_gflow'"
else
    # Use venv
    if [ -d "venv" ]; then
        print_warning "Virtual environment 'venv' already exists"
        read -p "Do you want to remove it and create a new one? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            rm -rf venv
            python3.9 -m venv venv
            print_success "Created new virtual environment 'venv'"
        fi
    else
        python3.9 -m venv venv
        print_success "Created virtual environment 'venv'"
    fi
    
    # Activate environment
    source venv/bin/activate
    print_success "Activated virtual environment"
fi

# Step 2: Install PyTorch
echo ""
echo "Step 2: Installing PyTorch..."
echo "------------------------------------------------------------"

echo "Checking for CUDA..."
if command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
    print_success "CUDA detected (version: $CUDA_VERSION)"
    
    if [ "$USE_CONDA" = true ]; then
        conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y
    else
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    fi
    print_success "Installed PyTorch with CUDA support"
else
    print_warning "CUDA not detected, installing CPU version"
    
    if [ "$USE_CONDA" = true ]; then
        conda install pytorch torchvision cpuonly -c pytorch -y
    else
        pip install torch torchvision
    fi
    print_success "Installed PyTorch (CPU only)"
fi

# Step 3: Install Dependencies
echo ""
echo "Step 3: Installing dependencies..."
echo "------------------------------------------------------------"

pip install --upgrade pip
pip install -r requirements.txt
print_success "Installed all dependencies"

# Step 4: Install Package
echo ""
echo "Step 4: Installing ParetoGFlow package..."
echo "------------------------------------------------------------"

pip install -e .
print_success "Installed ParetoGFlow in development mode"

# Step 5: Create Directories
echo ""
echo "Step 5: Creating directory structure..."
echo "------------------------------------------------------------"

mkdir -p data/real data/synthetic checkpoints results benchmark_results
print_success "Created all necessary directories"

# Step 6: Download Data
echo ""
echo "Step 6: Downloading sample data..."
echo "------------------------------------------------------------"

python scripts/download_data.py
print_success "Downloaded sample event logs"

# Step 7: Generate Synthetic Logs
echo ""
echo "Step 7: Generating synthetic logs..."
echo "------------------------------------------------------------"

python scripts/generate_synthetic_logs.py --n_traces 50
print_success "Generated synthetic event logs"

# Step 8: Verify Setup
echo ""
echo "Step 8: Verifying installation..."
echo "------------------------------------------------------------"

python scripts/verify_setup.py

# Final Summary
echo ""
echo "============================================================"
echo "Installation Complete!"
echo "============================================================"
echo ""
echo "Environment: $(if [ "$USE_CONDA" = true ]; then echo "pareto_gflow (Conda)"; else echo "venv"; fi)"
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA: $(python -c 'import torch; print("Available" if torch.cuda.is_available() else "Not available")')"
echo ""
echo "Next steps:"
echo "  1. Activate environment: $(if [ "$USE_CONDA" = true ]; then echo "conda activate pareto_gflow"; else echo "source venv/bin/activate"; fi)"
echo "  2. Run example: python examples/simple_example.py"
echo "  3. Train on data: python src/train.py --log_path data/real/running_example.xes"
echo "  4. See QUICKSTART.md for more examples"
echo ""
echo "For help, see:"
echo "  - QUICKSTART.md - Quick start guide"
echo "  - SETUP_GUIDE.md - Detailed setup instructions"
echo "  - README.md - Full documentation"
echo ""

