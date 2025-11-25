# 🚀 Complete Experiment Guide with Configuration Management

## Overview

This guide shows you how to run ParetoGFlow experiments with proper configuration management, environment variables, and hyperparameter tracking.

---

## 📁 New File Structure

```
ParetoGFlow/
├── .env                          # ⭐ Your credentials (DO NOT COMMIT)
├── .env.example                  # Template for .env
├── configs/
│   └── hyperparameters.yaml      # ⭐ All hyperparameter configs
├── experiments/
│   ├── experiment_config.sh      # ⭐ Experiment configuration
│   ├── run_quick_test.sh         # ⭐ Quick test with env vars
│   └── run_all_experiments.sh    # ⭐ Complete suite with env vars
└── logs/                         # Experiment logs
```

---

## 🔧 Step 1: Setup Environment

### Create Your .env File

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# Copy the example
cp .env.example .env

# Edit .env with your credentials
nano .env  # or use your favorite editor
```

### Configure .env:

```bash
# Weights & Biases Configuration
WANDB_ENTITY=nadhirvincenthassen
WANDB_API_KEY=your_api_key_from_https://wandb.ai/authorize
WANDB_PROJECT=ParetoGFlow
WANDB_MODE=online  # online, offline, or disabled

# Hardware Configuration
DEVICE=cuda  # cuda or cpu

# Experiment Defaults
DEFAULT_SEED=42
```

**Important:** The `.env` file is already in `.gitignore` - your credentials are safe!

---

## 🎯 Step 2: Run Quick Test

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# Run quick test (reads from .env automatically)
./experiments/run_quick_test.sh
```

**This will:**
- ✅ Load credentials from .env
- ✅ Use QUICK configuration (200 iterations)
- ✅ Train on running_example.xes
- ✅ Log to W&B automatically
- ✅ Complete in 2-3 minutes

---

## 🧪 Step 3: Run Full Experiments

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# Run all experiments (12 total)
./experiments/run_all_experiments.sh
```

**This runs:**

### Experiment 1: Synthetic Patterns (5 runs)
- Sequential, Choice, Parallel, Loop, Complex
- Uses DEFAULT configuration
- Logs to: `ParetoGFlow` project

### Experiment 2: Real-World Logs (2 runs)
- Running example, Receipt process
- Uses DEFAULT configuration
- Logs to: `ParetoGFlow` project

### Experiment 3: Ablation Studies (2 runs)
- With energy filter (β: 0.1→10.0)
- Without energy filter (β: 0.0)
- Logs to: `ParetoGFlow-Ablation` project

### Experiment 4: Hyperparameters (3 runs)
- SMALL network (h=128)
- DEFAULT network (h=256)
- LARGE network (h=512)
- Logs to: `ParetoGFlow-Hyperparameters` project

---

## ⚙️ Hyperparameter Configurations

All configurations are defined in `configs/hyperparameters.yaml`:

### Available Configurations:

1. **default**: Standard configuration (h=256, p=20)
2. **quick_test**: Fast verification (h=128, p=5, 200 iter)
3. **small**: Small network (h=128)
4. **large**: Large network (h=512)
5. **ablation_no_energy**: No energy filter (β=0)
6. **real_world**: For large real logs (2000 iter)

### Example Configuration:

```yaml
default:
  hidden_dim: 256
  n_preferences: 20
  n_neighbors: 3
  learning_rate: 0.001
  batch_size: 32
  n_iterations: 1000
  eval_interval: 100
  max_tree_size: 50
  beta_min: 0.1
  beta_max: 10.0
```

---

## 📊 Monitoring Experiments

### Your W&B Dashboards:

1. **Main Experiments:**  
   https://wandb.ai/nadhirvincenthassen/ParetoGFlow

2. **Quick Tests:**  
   https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

3. **Ablation Studies:**  
   https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Ablation

4. **Hyperparameter Sweeps:**  
   https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Hyperparameters

### View All Projects:
https://wandb.ai/nadhirvincenthassen/projects

---

## 🔍 Experiment Logs

All experiments are logged to:
```
logs/experiments_YYYYMMDD_HHMMSS.log
```

View logs:
```bash
# View latest log
tail -f logs/experiments_*.log

# Search logs
grep "Hypervolume" logs/experiments_*.log
```

---

## 🎨 Customizing Experiments

### Option 1: Modify .env

Change global settings:
```bash
# Edit .env
DEVICE=cpu  # Use CPU instead of GPU
WANDB_MODE=offline  # Run offline
```

### Option 2: Modify configs/hyperparameters.yaml

Add new configurations:
```yaml
my_custom_config:
  hidden_dim: 384
  n_preferences: 25
  learning_rate: 0.0005
  # ... other params
```

### Option 3: Run Custom Command

```bash
# Source the config
source experiments/experiment_config.sh

# Build custom command
cmd=$(build_train_command \
    "data/your_log.xes" \
    "checkpoints/my_experiment" \
    "DEFAULT" \
    "my_experiment_name" \
    "my_tag1 my_tag2" \
    "ParetoGFlow")

# Run it
eval "$cmd"
```

---

## 🚀 Quick Start Workflow

```bash
# 1. Setup environment
cp .env.example .env
nano .env  # Add your WANDB_API_KEY

# 2. Download data (if needed)
python scripts/download_data.py
python scripts/generate_synthetic_logs.py

# 3. Run quick test
./experiments/run_quick_test.sh

# 4. Check results
# Open: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

# 5. If successful, run full suite
./experiments/run_all_experiments.sh

# 6. Monitor progress
# Open: https://wandb.ai/nadhirvincenthassen/ParetoGFlow
```

---

## 📈 Expected Runtime

### With GPU (CUDA):
- Quick test: 2-3 minutes
- Single experiment: 15-30 minutes
- Full suite (12 experiments): 2-4 hours

### With CPU:
- Quick test: 10-15 minutes
- Single experiment: 1-2 hours
- Full suite: 12-24 hours

---

## 🔒 Security Notes

✅ **Safe Files (committed to git):**
- `.env.example` - Template only
- `experiment_config.sh` - Configuration logic
- `hyperparameters.yaml` - Parameter definitions

❌ **Secret Files (NOT committed):**
- `.env` - Contains your API key
- `.env.local` - Local overrides

The `.gitignore` file is configured to protect your credentials!

---

## 🛠️ Troubleshooting

### .env not loading?

```bash
# Check file exists
ls -la .env

# Check format (no spaces around =)
cat .env

# Manually source it
export $(cat .env | grep -v '^#' | xargs)
```

### W&B not logging?

```bash
# Check .env settings
cat .env | grep WANDB

# Test W&B
python -c "import wandb; print(wandb.__version__)"

# Login manually
wandb login
```

### Wrong configuration?

```bash
# View available configs
cat configs/hyperparameters.yaml

# Check what's being used
cat experiments/experiment_config.sh | grep "CONFIG_"
```

---

## 📚 Files Reference

| File | Purpose |
|------|---------|
| `.env` | Your credentials and settings |
| `.env.example` | Template for .env |
| `configs/hyperparameters.yaml` | All experiment configurations |
| `experiments/experiment_config.sh` | Configuration management |
| `experiments/run_quick_test.sh` | Quick verification test |
| `experiments/run_all_experiments.sh` | Complete experiment suite |
| `logs/` | Experiment execution logs |

---

## ✅ Checklist

Before running experiments:

- [ ] Created `.env` from `.env.example`
- [ ] Added `WANDB_API_KEY` to `.env`
- [ ] Verified `WANDB_ENTITY=nadhirvincenthassen`
- [ ] Set `DEVICE=cuda` or `cpu`
- [ ] Downloaded data (or will auto-download)
- [ ] Made scripts executable (`chmod +x`)
- [ ] Ran quick test successfully
- [ ] Checked W&B dashboard

---

## 🎉 Ready to Run!

```bash
# All-in-one setup and run
cp .env.example .env
# (Add your API key to .env)

./experiments/run_quick_test.sh
./experiments/run_all_experiments.sh
```

**Monitor at:** https://wandb.ai/nadhirvincenthassen

Happy experimenting! 🚀

