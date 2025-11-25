# Complete Setup Guide for ParetoGFlow

This guide walks you through the complete setup process, including virtual environment creation, dependency installation, and working with real data.

---

## Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/ParetoGFlow.git
cd ParetoGFlow
```

---

## Step 2: Create Virtual Environment

### Using Conda (Recommended)

```bash
# Create environment with Python 3.9
conda create -n pareto_gflow python=3.9

# Activate environment
conda activate pareto_gflow
```

### Using venv (Alternative)

```bash
# Create virtual environment
python3.9 -m venv venv

# Activate on macOS/Linux
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

---

## Step 3: Install Dependencies

### Core Installation

```bash
# Install PyTorch (with CUDA if available)
# For CUDA 11.8
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# OR for CPU only
conda install pytorch torchvision cpuonly -c pytorch

# Install all requirements
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import pm4py; print(f'PM4Py: {pm4py.__version__}')"
python -c "import pymoo; print('Pymoo installed successfully')"
```

---

## Step 4: Download Real Event Logs

### Option 1: Download BPI Challenge Logs (Recommended)

```bash
# Create data directories
mkdir -p data/real data/synthetic

# Download BPI 2012 log (Hospital log)
wget https://data.4tu.nl/file/uuid:3926db30-f712-4394-aebc-75976070e91f/f2bacd5e-3cd5-4a60-a9f2-ed4f7c8d8f8e -O data/real/bpi_2012.xes.gz
gunzip data/real/bpi_2012.xes.gz

# Download BPI 2013 Incidents (Smaller, good for testing)
wget https://data.4tu.nl/file/uuid:500573e6-accc-4b0c-9576-aa5468b10cee/71a8d25e-32d1-41e5-ab51-d098c7f44801 -O data/real/bpi_2013_incidents.xes.gz
gunzip data/real/bpi_2013_incidents.xes.gz

# Download BPI 2020 (Travel Permits)
wget https://data.4tu.nl/file/uuid:52fb97d4-4588-43c9-9d04-3604d4613b51/69e2de37-a64b-4d9f-9afe-2f1e30629c8d -O data/real/bpi_2020_domestic.xes.gz
gunzip data/real/bpi_2020_domestic.xes.gz
```

### Option 2: Use PM4Py Sample Logs

Python script to download sample logs:

```python
import pm4py
import os

# Create directory
os.makedirs('data/real', exist_ok=True)

# Download and save sample logs
print("Downloading sample logs...")

# Running example (small, good for testing)
log = pm4py.read_xes('https://raw.githubusercontent.com/pm4py/pm4py-core/release/tests/input_data/running-example.xes')
pm4py.write_xes(log, 'data/real/running_example.xes')
print("✓ Running example saved")

# Receipt log
log = pm4py.read_xes('https://raw.githubusercontent.com/pm4py/pm4py-core/release/tests/input_data/receipt.xes')
pm4py.write_xes(log, 'data/real/receipt.xes')
print("✓ Receipt log saved")

print("Sample logs downloaded successfully!")
```

### Option 3: Use the Provided Download Script

```bash
python scripts/download_data.py
```

---

## Step 5: Generate Synthetic Data (Optional)

```bash
python scripts/generate_synthetic_logs.py --output data/synthetic
```

---

## Step 6: Verify Setup

Run the quick verification script:

```bash
python scripts/verify_setup.py
```

This will check:

- ✓ Python version
- ✓ All dependencies installed
- ✓ CUDA availability (if applicable)
- ✓ Data files present
- ✓ Environment properly configured

---

## Step 7: Run Simple Example

```bash
python examples/simple_example.py
```

Expected output:

```
ParetoGFlow Simple Example
Creating synthetic log...
   Created log with 50 traces
   Activities: ['A', 'B', 'C', 'D', 'End', 'Start']
Creating environment...
...
Training completed!
Found X solutions on Pareto front
```

---

## Step 8: Train on Real Data

### Quick Training (Small Log)

```bash
python src/train.py \
    --log_path data/real/running_example.xes \
    --output_dir checkpoints/running_example \
    --n_iterations 500 \
    --batch_size 16 \
    --n_preferences 10 \
    --device cuda
```

### Full Training (Large Log)

```bash
python src/train.py \
    --log_path data/real/bpi_2012.xes \
    --output_dir checkpoints/bpi_2012 \
    --n_iterations 2000 \
    --batch_size 32 \
    --n_preferences 20 \
    --max_tree_size 100 \
    --device cuda
```

---

## Step 9: Evaluate Results

```bash
python src/evaluate.py \
    --model_path checkpoints/running_example/pareto_gflow.pt \
    --log_path data/real/running_example.xes \
    --output_dir results/running_example \
    --n_samples 100 \
    --plot \
    --export_trees
```

Check results in `results/running_example/`:

- `evaluation_metrics.json` - Quantitative metrics
- `pareto_front.json` - Detailed Pareto solutions
- `pareto_fitness_precision.png` - 2D visualization
- `objectives_summary.png` - All objectives
- `pareto_trees/` - Discovered process trees

---

## Step 10: Run Full Benchmark

Compare ParetoGFlow against all baselines:

```bash
python experiments/benchmark_real.py \
    --log_path data/real/running_example.xes \
    --output_dir benchmark_results \
    --n_iterations 1000 \
    --device cuda
```

This will run:

- ParetoGFlow (our method)
- Inductive Miner (IM, IMf, IMd)
- Evolutionary Tree Miner (ETM)
- Constructs Competition Miner (CCM)
- Differential Evolution (DE)

Results saved in `benchmark_results/benchmark_summary.json`

---

## Troubleshooting

### Issue: ImportError for torch

```bash
# Reinstall PyTorch
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Issue: PM4Py errors

```bash
# Upgrade PM4Py
pip install --upgrade pm4py
```

### Issue: CUDA out of memory

```bash
# Use smaller batch size
python src/train.py ... --batch_size 8 --device cuda

# OR use CPU
python src/train.py ... --device cpu
```

### Issue: Log file too large

```bash
# Subsample the log
python experiments/benchmark_real.py \
    --log_path data/real/large_log.xes \
    --subsample 1000 \
    --device cuda
```

### Issue: Module not found

```bash
# Add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# OR reinstall package
pip install -e .
```

---

## Directory Structure After Setup

```
ParetoGFlow/
├── data/
│   ├── real/
│   │   ├── bpi_2012.xes
│   │   ├── bpi_2013_incidents.xes
│   │   ├── running_example.xes
│   │   └── receipt.xes
│   └── synthetic/
│       ├── simple_sequence.xes
│       ├── complex_choice.xes
│       └── parallel_activities.xes
├── checkpoints/
│   └── running_example/
│       ├── pareto_gflow.pt
│       ├── config.json
│       └── final_metrics.json
├── results/
│   └── running_example/
│       ├── evaluation_metrics.json
│       ├── pareto_front.json
│       ├── pareto_fitness_precision.png
│       └── pareto_trees/
└── benchmark_results/
    └── benchmark_summary.json
```

---

## Next Steps

1. **Explore Results**: Check the generated plots and metrics
2. **Experiment**: Try different hyperparameters
3. **Compare**: Run benchmarks on different logs
4. **Extend**: Add custom objectives or operators
5. **Research**: Use for your process mining research

---

## Quick Reference Commands

```bash
# Activate environment
conda activate pareto_gflow

# Train on new log
python src/train.py --log_path data/real/my_log.xes --output_dir checkpoints/my_experiment

# Evaluate model
python src/evaluate.py --model_path checkpoints/my_experiment/pareto_gflow.pt --log_path data/real/my_log.xes --plot

# Run benchmark
python experiments/benchmark_real.py --log_path data/real/my_log.xes

# Deactivate environment
conda deactivate
```

---

## Support

For issues:

1. Check this guide first
2. Review QUICKSTART.md
3. Check code docstrings
4. Open GitHub issue

Happy Process Mining! 🎉
