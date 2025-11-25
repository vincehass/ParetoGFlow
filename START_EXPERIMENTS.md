# 🚀 START EXPERIMENTS - Complete Workflow

## ✨ New Professional Setup

Your experiments now use:
- ✅ `.env` file for credentials (secure, not committed to git)
- ✅ `configs/hyperparameters.yaml` for all configurations
- ✅ Organized bash scripts with proper config management
- ✅ Automatic W&B logging with proper project organization
- ✅ Complete experiment tracking and logging

---

## 🎯 Quick Start (Copy & Paste)

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# 1. Run automated setup
./setup_experiments.sh

# 2. Add your W&B API key to .env
nano .env  # Add WANDB_API_KEY from https://wandb.ai/authorize

# 3. Run quick test
./experiments/run_quick_test.sh

# 4. Run full experiments
./experiments/run_all_experiments.sh
```

---

## 📁 What's Been Created

### Configuration Files:
```
.env                              # ⭐ Your credentials (secure)
.env.example                      # Template
configs/hyperparameters.yaml      # ⭐ All experiment configs
```

### Experiment Scripts:
```
experiments/
├── experiment_config.sh          # ⭐ Configuration management
├── run_quick_test.sh            # ⭐ Quick verification (2-3 min)
└── run_all_experiments.sh       # ⭐ Full suite (12 experiments)
```

### Helper Scripts:
```
setup_experiments.sh              # ⭐ Automated setup
```

---

## 🔧 Step 1: Setup

### Option A: Automated Setup (Recommended)

```bash
./setup_experiments.sh
```

This will:
- Create .env file
- Check dependencies
- Download data
- Login to W&B
- Create directories
- Make everything executable

### Option B: Manual Setup

```bash
# 1. Create .env
cp .env.example .env

# 2. Edit .env
nano .env  # Add your WANDB_API_KEY

# 3. Login to W&B
wandb login

# 4. Download data
python scripts/download_data.py
python scripts/generate_synthetic_logs.py
```

---

## 🎯 Step 2: Configure .env

Edit `.env` file:

```bash
nano .env
```

Add your API key (get from https://wandb.ai/authorize):

```bash
# Weights & Biases Configuration
WANDB_ENTITY=nadhirvincenthassen
WANDB_API_KEY=<YOUR_KEY_HERE>  # ⭐ Add your key
WANDB_PROJECT=ParetoGFlow
WANDB_MODE=online

# Hardware Configuration
DEVICE=cuda  # or cpu

# Experiment Defaults
DEFAULT_SEED=42
```

**Save and exit** (Ctrl+X, Y, Enter in nano)

---

## 🚀 Step 3: Run Quick Test

```bash
./experiments/run_quick_test.sh
```

**What this does:**
- Loads config from .env
- Uses QUICK configuration (200 iterations)
- Trains on running_example.xes
- Logs to: `ParetoGFlow-Tests` project
- Completes in: 2-3 minutes

**Monitor at:**
👉 https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

---

## 🧪 Step 4: Run Full Experiments

```bash
./experiments/run_all_experiments.sh
```

**This runs 12 experiments:**

### Experiment 1: Synthetic Patterns (5 runs)
- Sequential, Choice, Parallel, Loop, Complex
- Config: DEFAULT
- Time: ~15-30 min each

### Experiment 2: Real-World Logs (2 runs)
- Running example, Receipt
- Config: DEFAULT  
- Time: ~15-30 min each

### Experiment 3: Ablation Studies (2 runs)
- Energy filter ON (β: 0.1→10.0)
- Energy filter OFF (β: 0.0)
- Config: DEFAULT vs NO_ENERGY
- Time: ~30 min each

### Experiment 4: Hyperparameters (3 runs)
- SMALL network (h=128)
- DEFAULT network (h=256)
- LARGE network (h=512)
- Time: ~20-40 min each

**Total time:** 2-4 hours with GPU

---

## 📊 Step 5: Monitor Results

### Your W&B Dashboards:

1. **All Projects:**  
   👉 https://wandb.ai/nadhirvincenthassen

2. **Quick Tests:**  
   👉 https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

3. **Main Experiments:**  
   👉 https://wandb.ai/nadhirvincenthassen/ParetoGFlow

4. **Ablation Studies:**  
   👉 https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Ablation

5. **Hyperparameters:**  
   👉 https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Hyperparameters

### What You'll See:

- ✅ Real-time training losses
- ✅ Evaluation metrics (hypervolume, Pareto size)
- ✅ Quality metrics (fitness, precision, simplicity)
- ✅ Loss curves and plots
- ✅ System monitoring (GPU usage)
- ✅ Model checkpoints
- ✅ Pareto front visualizations

---

## ⚙️ Hyperparameter Configurations

All configs in `configs/hyperparameters.yaml`:

| Config | Hidden Dim | Preferences | Iterations | Use Case |
|--------|-----------|-------------|-----------|----------|
| **quick_test** | 128 | 5 | 200 | Verification |
| **small** | 128 | 10 | 1000 | Small network |
| **default** | 256 | 20 | 1000 | Standard |
| **large** | 512 | 30 | 1500 | Large network |
| **ablation_no_energy** | 256 | 20 | 1000 | No energy filter |

---

## 📝 Experiment Logs

All experiments are logged to:
```
logs/experiments_YYYYMMDD_HHMMSS.log
```

View logs:
```bash
# Watch logs in real-time
tail -f logs/experiments_*.log

# Search for specific metrics
grep "Hypervolume" logs/experiments_*.log

# View latest log
ls -lt logs/ | head -2
```

---

## 🎨 Customizing Experiments

### Change Device (GPU/CPU):

Edit `.env`:
```bash
DEVICE=cpu  # or cuda
```

### Change W&B Mode:

Edit `.env`:
```bash
WANDB_MODE=offline  # Run without internet
# or
WANDB_MODE=disabled  # Disable W&B completely
```

### Modify Hyperparameters:

Edit `configs/hyperparameters.yaml`:
```yaml
my_custom_config:
  hidden_dim: 384
  n_preferences: 25
  learning_rate: 0.0005
  # ... other params
```

---

## 🔒 Security

Your credentials are safe:
- ✅ `.env` is in `.gitignore`
- ✅ API keys never committed
- ✅ `.env.example` has no real keys

---

## 🛠️ Troubleshooting

### .env not working?

```bash
# Check file exists
ls -la .env

# View contents
cat .env

# Manually load
export $(cat .env | grep -v '^#' | xargs)
```

### W&B not logging?

```bash
# Check login
python -c "import wandb; wandb.login()"

# Relogin
wandb login

# Check .env
cat .env | grep WANDB
```

### Experiments failing?

```bash
# Check data
ls data/real/
ls data/synthetic/

# Download if needed
python scripts/download_data.py

# Check logs
tail logs/experiments_*.log
```

---

## 📚 Complete Documentation

| File | Purpose |
|------|---------|
| **START_EXPERIMENTS.md** | ⭐ This file |
| **EXPERIMENTS_GUIDE.md** | Complete guide |
| **WANDB_GUIDE.md** | W&B details |
| **setup_experiments.sh** | Automated setup |
| `.env` | Your credentials |
| `configs/hyperparameters.yaml` | All configs |

---

## ✅ Quick Checklist

Before running:
- [ ] Ran `./setup_experiments.sh`
- [ ] Added `WANDB_API_KEY` to `.env`
- [ ] Verified W&B login works
- [ ] Data files exist
- [ ] Scripts are executable
- [ ] Ran quick test successfully

---

## 🎉 Ready to Run!

```bash
# Complete workflow
./setup_experiments.sh              # Setup everything
nano .env                           # Add API key
./experiments/run_quick_test.sh     # Verify (2-3 min)
./experiments/run_all_experiments.sh # Run all (2-4 hours)
```

**Monitor your experiments:**
👉 https://wandb.ai/nadhirvincenthassen

**Good luck with your experiments!** 🚀🎉

