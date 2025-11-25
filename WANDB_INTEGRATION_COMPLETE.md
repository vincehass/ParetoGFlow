# ✅ Weights & Biases Integration Complete

## 🎉 Summary

ParetoGFlow is now fully integrated with **Weights & Biases** for experiment tracking with your credentials: **nadhirvincenthassen**

---

## ✨ What's Been Added

### 1. **W&B Package** ✅
- Added `wandb>=0.16.0` to `requirements.txt`
- Automatic installation with `install.sh`

### 2. **Training Script Integration** ✅
- Modified `src/train.py` to support W&B logging
- Added command-line arguments:
  - `--use_wandb` - Enable W&B logging
  - `--wandb_project` - Project name (default: ParetoGFlow)
  - `--wandb_entity` - Username (default: nadhirvincenthassen)
  - `--wandb_name` - Run name
  - `--wandb_tags` - Tags for organization

### 3. **Core Library Updates** ✅
- Modified `src/pareto_gflow.py`:
  - Added `log_to_wandb` parameter to `train_step()`
  - Logs training metrics every step
  - Logs evaluation metrics every eval_interval
  - Saves model artifacts to W&B
  - Creates Pareto front visualizations

### 4. **Experiment Scripts** ✅
- **`experiments/quick_test.sh`** - 2-3 minute test
- **`experiments/run_experiments.sh`** - Full experiment suite (12 runs)

### 5. **Documentation** ✅
- **`WANDB_GUIDE.md`** - Complete W&B guide
- **`EXPERIMENTS_README.md`** - How to run experiments
- **Updated README.md** - Added W&B section

---

## 🚀 Quick Start (3 Steps)

### Step 1: Install W&B

```bash
# Already included if you ran install.sh
pip install wandb
```

### Step 2: Login

```bash
wandb login
```

Your entity: **nadhirvincenthassen**

### Step 3: Run Quick Test

```bash
./experiments/quick_test.sh
```

View results at: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

---

## 📊 What Gets Logged

### Every Training Step
```python
{
    'tb_loss': 0.234,
    'energy_loss': 0.123,
    'entropy': 2.45,
    'total_loss': 0.357,
    'iteration': 100
}
```

### Every Evaluation (e.g., every 100 iterations)
```python
{
    'eval/hypervolume': 0.845,
    'eval/pareto_size': 12,
    'eval/mean_fitness': 0.92,
    'eval/mean_precision': 0.88,
    'eval/mean_simplicity': 0.75,
    'eval/mean_generalization': 0.81,
    'iteration': 100
}
```

### End of Training
- Model checkpoint (`pareto_gflow.pt`)
- Configuration JSON
- Pareto front visualization (fitness vs precision plot)
- Final metrics summary

---

## 🎯 Pre-Configured Experiments

### Quick Test (2-3 minutes)
```bash
./experiments/quick_test.sh
```
- Dataset: running_example.xes
- Iterations: 200
- Purpose: Verify W&B integration

### Full Experiment Suite (1-2 hours)
```bash
./experiments/run_experiments.sh
```

**Experiment 1: Synthetic Patterns** (5 runs)
- Sequential, Choice, Parallel, Loop, Complex
- 500-1000 iterations each

**Experiment 2: Real-World Logs** (2 runs)
- Running example, Receipt process
- 500-1000 iterations each

**Experiment 3: Ablation Study** (2 runs)
- With energy filter (β: 0.1→10.0)
- Without energy filter (β: 0.0)

**Experiment 4: Hyperparameters** (3 runs)
- Hidden dim: 128, 256, 512
- Same log, same other parameters

---

## 📁 W&B Project Organization

Your experiments will be in these projects:

1. **ParetoGFlow** - Main experiments
   - URL: https://wandb.ai/nadhirvincenthassen/ParetoGFlow
   - Contains: Synthetic and real-world baselines

2. **ParetoGFlow-Tests** - Quick tests
   - URL: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests
   - Contains: Verification runs

3. **ParetoGFlow-Ablation** - Ablation studies
   - URL: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Ablation
   - Contains: Component importance studies

4. **ParetoGFlow-Hyperparameters** - Hyperparameter sweeps
   - URL: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Hyperparameters
   - Contains: Architecture variations

---

## 💻 Usage Examples

### Basic Training with W&B

```bash
python src/train.py \
    --log_path data/real/running_example.xes \
    --use_wandb
```

### Customized Run

```bash
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --n_iterations 1000 \
    --hidden_dim 256 \
    --n_preferences 20 \
    --use_wandb \
    --wandb_project "MyProject" \
    --wandb_name "complex_experiment_1" \
    --wandb_tags experiment1 synthetic baseline
```

### Without W&B (Local Only)

```bash
# Just omit --use_wandb flag
python src/train.py \
    --log_path data/real/running_example.xes
```

---

## 🔍 Viewing Results

### W&B Dashboard

Go to: **https://wandb.ai/nadhirvincenthassen**

Features:
- Real-time metric plots
- Loss curves
- Hypervolume evolution
- Pareto front size tracking
- Model comparison
- Hyperparameter importance
- Automatic report generation

### Download Artifacts

```python
import wandb

api = wandb.Api()

# List all runs
runs = api.runs("nadhirvincenthassen/ParetoGFlow")
for run in runs:
    print(f"{run.name}: HV={run.summary['eval/hypervolume']}")

# Download specific model
run = api.run("nadhirvincenthassen/ParetoGFlow/run_id")
run.file("pareto_gflow.pt").download()
```

---

## 📈 Expected Results

After running `run_experiments.sh`, you'll have:

- **12 tracked runs** across 4 experiments
- **Comparison charts** for all metrics
- **Pareto front evolution** for each run
- **Hyperparameter analysis** showing impact
- **Ablation results** showing energy filter contribution
- **Publication-ready** figures and tables

---

## 🎓 Best Practices

### 1. Always Tag Your Runs
```bash
--wandb_tags paper experiment1 baseline synthetic
```

### 2. Use Descriptive Names
```bash
--wandb_name "complex_h256_p20_lr1e3"
```

### 3. Group Related Experiments
Use same project for related runs, different projects for different studies.

### 4. Document in W&B
Add notes to runs in the dashboard explaining hypothesis and observations.

### 5. Compare Systematically
Run baseline first, then variations to isolate effects.

---

## 🛠️ Troubleshooting

### Not logging to W&B?
```bash
# Check you're logged in
wandb whoami

# Should show: nadhirvincenthassen

# If not, login again
wandb login
```

### Offline Mode
```bash
export WANDB_MODE=offline
python src/train.py --use_wandb ...

# Sync later
wandb sync wandb/offline-run-*
```

### Wrong Entity
```bash
# Always specify your entity
python src/train.py \
    --use_wandb \
    --wandb_entity nadhirvincenthassen
```

---

## 📚 Documentation Files

- **WANDB_GUIDE.md** - Complete W&B integration guide
- **EXPERIMENTS_README.md** - How to run experiments
- **SETUP_GUIDE.md** - Installation instructions
- **README.md** - Main documentation

---

## ✅ Integration Checklist

- [x] Added wandb to requirements.txt
- [x] Modified train.py for W&B logging
- [x] Updated pareto_gflow.py with logging hooks
- [x] Created experiment scripts (quick_test.sh, run_experiments.sh)
- [x] Set default entity to nadhirvincenthassen
- [x] Configured automatic artifact logging
- [x] Added Pareto front visualization
- [x] Created comprehensive documentation
- [x] Tested on sample data

---

## 🎉 Ready to Run!

Everything is set up! Just run:

```bash
# 1. Make sure you're logged in
wandb login

# 2. Quick verification (2-3 minutes)
./experiments/quick_test.sh

# 3. Full experiments (1-2 hours)
./experiments/run_experiments.sh

# 4. Check results
# https://wandb.ai/nadhirvincenthassen/ParetoGFlow
```

---

## 📊 After Running Experiments

You'll be able to:

1. **Compare** all 12 runs side-by-side
2. **Visualize** Pareto front evolution
3. **Analyze** hyperparameter importance
4. **Quantify** energy filter contribution
5. **Download** best models
6. **Generate** publication-ready figures
7. **Share** results with collaborators

---

**Entity**: nadhirvincenthassen  
**Status**: ✅ FULLY INTEGRATED  
**Ready**: YES  

Happy experimenting with W&B! 🚀

