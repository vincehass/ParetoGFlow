# 🧪 Running Experiments with Weights & Biases

This guide shows you how to run the complete ParetoGFlow experiments with W&B tracking.

---

## 🚀 Quick Start (5 minutes)

### Step 1: Login to W&B

```bash
# First time setup
wandb login
```

Enter your API key from: https://wandb.ai/authorize

Your entity: **nadhirvincenthassen**

### Step 2: Run Quick Test

```bash
# Verify W&B integration (2-3 minutes)
./experiments/quick_test.sh
```

This will:

- Train on running_example.xes (small, fast)
- Log to W&B project: `ParetoGFlow-Tests`
- Complete in ~2-3 minutes

### Step 3: View Results

Go to: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

You should see:

- Training loss curves
- Evaluation metrics
- Pareto front visualization
- Model checkpoint

---

## 🎯 Running Full Experiments

### Option 1: Automated Experiment Suite

```bash
# Run all 12 experiments (will take 1-2 hours with GPU)
./experiments/run_experiments.sh
```

This runs:

- **Experiment 1**: Synthetic patterns (5 runs)
  - Sequential, Choice, Parallel, Loop, Complex
- **Experiment 2**: Real-world logs (2 runs)
  - Running example, Receipt process
- **Experiment 3**: Ablation studies (2 runs)
  - With/without energy filter
- **Experiment 4**: Hyperparameters (3 runs)
  - Hidden dim: 128, 256, 512

### Option 2: Run Individual Experiments

#### Experiment 1: Synthetic Patterns

```bash
# Sequential process
python src/train.py \
    --log_path data/synthetic/sequential.xes \
    --n_iterations 500 \
    --use_wandb \
    --wandb_name "synthetic_sequential"

# Complex process
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --n_iterations 1000 \
    --use_wandb \
    --wandb_name "synthetic_complex"
```

#### Experiment 2: Real-World Logs

```bash
# Receipt process
python src/train.py \
    --log_path data/real/receipt.xes \
    --n_iterations 1000 \
    --batch_size 32 \
    --use_wandb \
    --wandb_name "real_receipt"
```

#### Experiment 3: Ablation Study

```bash
# With energy filter
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --beta_min 0.1 --beta_max 10.0 \
    --use_wandb \
    --wandb_name "ablation_energy_ON" \
    --wandb_tags ablation energy_on

# Without energy filter
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --beta_min 0.0 --beta_max 0.0 \
    --use_wandb \
    --wandb_name "ablation_energy_OFF" \
    --wandb_tags ablation energy_off
```

#### Experiment 4: Hyperparameter Study

```bash
# Small network
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --hidden_dim 128 \
    --use_wandb \
    --wandb_name "hyperparam_h128"

# Large network
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --hidden_dim 512 \
    --use_wandb \
    --wandb_name "hyperparam_h512"
```

---

## 📊 W&B Projects Structure

Your experiments will be organized in these projects:

1. **ParetoGFlow** - Main experiments

   - https://wandb.ai/nadhirvincenthassen/ParetoGFlow

2. **ParetoGFlow-Tests** - Quick tests

   - https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

3. **ParetoGFlow-Ablation** - Ablation studies

   - https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Ablation

4. **ParetoGFlow-Hyperparameters** - Hyperparameter sweeps
   - https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Hyperparameters

---

## 🎓 Training Options

### Basic Usage

```bash
python src/train.py \
    --log_path data/your_log.xes \
    --use_wandb
```

### Full Options

```bash
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --output_dir checkpoints/my_experiment \
    --n_iterations 1000 \
    --batch_size 32 \
    --n_preferences 20 \
    --hidden_dim 256 \
    --learning_rate 0.001 \
    --beta_min 0.1 \
    --beta_max 10.0 \
    --max_tree_size 50 \
    --eval_interval 100 \
    --seed 42 \
    --device cuda \
    --use_wandb \
    --wandb_project ParetoGFlow \
    --wandb_entity nadhirvincenthassen \
    --wandb_name "my_experiment" \
    --wandb_tags experiment1 synthetic
```

---

## 📈 What Gets Logged to W&B

### Every Training Step

- Training losses (TB, energy, entropy, total)
- Iteration number

### Every Evaluation (default: every 100 iterations)

- Hypervolume indicator
- Pareto front size
- Mean fitness, precision, simplicity, generalization

### End of Training

- Model checkpoint
- Configuration file
- Pareto front visualization
- Final metrics summary

---

## 🔍 Analyzing Results

### In W&B Dashboard

1. **View single run**: Click on run name
2. **Compare runs**: Select multiple → "Compare"
3. **Create charts**: Use Charts tab for custom visualizations
4. **Generate reports**: Reports tab for publication-ready figures

### Download Results

```python
import wandb

# Download model
api = wandb.Api()
run = api.run("nadhirvincenthassen/ParetoGFlow/run_id")
run.file("pareto_gflow.pt").download()

# Get metrics
history = run.history()
print(history['eval/hypervolume'])
```

---

## ⏱️ Expected Runtime

With GPU (CUDA):

- Quick test: 2-3 minutes
- Single synthetic log (500 iter): 10-15 minutes
- Complex synthetic (1000 iter): 20-30 minutes
- Real log (1000 iter): 30-60 minutes
- Full experiment suite: 1-2 hours

With CPU:

- 5-10x slower than GPU

---

## 💡 Tips for Best Results

### 1. Start Small

```bash
# Test on small log first
./experiments/quick_test.sh
```

### 2. Use Descriptive Names

```bash
--wandb_name "complex_h256_p20_lr1e3_$(date +%Y%m%d)"
```

### 3. Tag Your Experiments

```bash
--wandb_tags paper experiment1 synthetic baseline
```

### 4. Monitor Progress

Check W&B dashboard while training to catch issues early.

### 5. Compare Incrementally

Run baseline first, then variations.

---

## 🛠️ Troubleshooting

### W&B not logging?

```bash
# Check login
wandb whoami

# Relogin if needed
wandb login --relogin
```

### Run offline (no internet)?

```bash
export WANDB_MODE=offline
python src/train.py --use_wandb ...

# Later sync
wandb sync wandb/offline-run-*
```

### Change device to CPU?

```bash
python src/train.py ... --device cpu
```

### Out of memory?

```bash
# Reduce batch size
python src/train.py ... --batch_size 8

# Reduce network size
python src/train.py ... --hidden_dim 128
```

---

## 📚 Related Documentation

- **WANDB_GUIDE.md** - Complete W&B integration guide
- **SETUP_GUIDE.md** - Installation and setup
- **QUICKSTART.md** - Basic usage examples
- **README.md** - Full methodology

---

## 🎉 Ready to Run!

```bash
# 1. Login
wandb login

# 2. Quick test
./experiments/quick_test.sh

# 3. Full experiments
./experiments/run_experiments.sh

# 4. View results
# https://wandb.ai/nadhirvincenthassen/ParetoGFlow
```

Happy experimenting! 🚀
