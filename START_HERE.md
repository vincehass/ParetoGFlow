# 🚀 START HERE: ParetoGFlow with W&B

## Quick Start Guide

Welcome! This guide will get you running ParetoGFlow experiments with Weights & Biases tracking in under 10 minutes.

---

## ✅ Prerequisites

- Python 3.9+
- W&B account (free at https://wandb.ai)
- Your W&B entity: **nadhirvincenthassen**

---

## 🎯 Three Simple Steps

### Step 1: Setup (2 minutes)

```bash
# Clone and install
git clone https://github.com/yourusername/ParetoGFlow.git
cd ParetoGFlow
./install.sh  # Automatically installs everything including wandb
```

### Step 2: Login to W&B (1 minute)

```bash
# Login with your credentials
wandb login
```

Your entity: **nadhirvincenthassen**  
Get API key from: https://wandb.ai/authorize

### Step 3: Run Quick Test (2-3 minutes)

```bash
# Verify everything works
./experiments/quick_test.sh
```

This will:
- Train on a small log (200 iterations)
- Log to W&B project: ParetoGFlow-Tests
- Complete in 2-3 minutes

**View results**: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

---

## 🎓 What to Do Next

### Option A: Run Full Experiments (Recommended for Research)

```bash
# Run all 12 experiments (1-2 hours with GPU)
./experiments/run_experiments.sh
```

This runs:
- 5 synthetic patterns (sequential, choice, parallel, loop, complex)
- 2 real-world logs (running example, receipt)
- 2 ablation studies (with/without energy filter)
- 3 hyperparameter variations (hidden dim: 128, 256, 512)

**View results**: https://wandb.ai/nadhirvincenthassen/ParetoGFlow

### Option B: Run Custom Experiment

```bash
# Train on your own data
python src/train.py \
    --log_path data/your_log.xes \
    --n_iterations 1000 \
    --use_wandb \
    --wandb_name "my_experiment"
```

### Option C: Explore Examples

```bash
# Run simple example (no W&B)
python examples/simple_example.py

# See all available data
ls data/real/        # Real logs
ls data/synthetic/   # Generated synthetic logs
```

---

## 📊 What You'll See in W&B

After running experiments, you'll have:

### Real-Time Metrics
- Training losses (TB loss, energy loss, entropy)
- Evaluation metrics (hypervolume, Pareto size)
- Quality metrics (fitness, precision, simplicity, generalization)

### Visualizations
- Loss curves
- Pareto front evolution
- Fitness vs Precision plots
- Hyperparameter importance

### Artifacts
- Trained models (downloadable)
- Configuration files
- Pareto front solutions

---

## 📚 Documentation Quick Links

| Document | Purpose | Time to Read |
|----------|---------|--------------|
| **THIS FILE** | Quick start | 5 min |
| [EXPERIMENTS_README.md](EXPERIMENTS_README.md) | How to run experiments | 10 min |
| [WANDB_GUIDE.md](WANDB_GUIDE.md) | Complete W&B guide | 20 min |
| [QUICKSTART.md](QUICKSTART.md) | General usage | 15 min |
| [README.md](README.md) | Full methodology | 30 min |

---

## 🎯 Recommended Workflow

### For First-Time Users

1. ✅ Run `./install.sh`
2. ✅ Run `wandb login`
3. ✅ Run `./experiments/quick_test.sh`
4. ✅ Check W&B dashboard
5. ⏭️ If successful, run `./experiments/run_experiments.sh`

### For Researchers

1. ✅ Complete first-time user steps
2. ✅ Run full experiment suite
3. ✅ Compare results in W&B
4. ✅ Modify hyperparameters
5. ✅ Run custom experiments
6. ✅ Generate reports

### For Developers

1. ✅ Complete first-time user steps
2. ✅ Explore code in `src/`
3. ✅ Read implementation docs
4. ✅ Modify algorithms
5. ✅ Test changes
6. ✅ Compare with baselines

---

## 💻 Command Cheat Sheet

```bash
# Setup
./install.sh                                    # Install everything
wandb login                                     # Login to W&B

# Quick tests
./experiments/quick_test.sh                     # 2-3 min test
python examples/simple_example.py               # No W&B example

# Full experiments
./experiments/run_experiments.sh                # All 12 experiments

# Custom training
python src/train.py \
    --log_path data/real/running_example.xes \
    --use_wandb \
    --wandb_name "my_run"

# Evaluation
python src/evaluate.py \
    --model_path checkpoints/model.pt \
    --log_path data/real/log.xes \
    --plot

# Check setup
python scripts/verify_setup.py                  # Verify installation
wandb whoami                                    # Check W&B login
```

---

## 🆘 Troubleshooting

### Installation Issues
```bash
# Reinstall
pip install -r requirements.txt --upgrade
pip install -e .
```

### W&B Not Logging
```bash
# Check login
wandb whoami

# Should show: nadhirvincenthassen

# If not logged in
wandb login --relogin
```

### Out of Memory
```bash
# Use CPU
python src/train.py ... --device cpu

# Or reduce batch size
python src/train.py ... --batch_size 8
```

### Data Not Found
```bash
# Download data
python scripts/download_data.py
python scripts/generate_synthetic_logs.py
```

---

## ✨ What Makes This Special

1. **One-Command Setup** - `./install.sh` does everything
2. **Pre-Configured W&B** - Your credentials already set
3. **Ready-to-Run Experiments** - 12 experiments prepared
4. **Real Data Included** - Sample logs automatically downloaded
5. **Comprehensive Tracking** - All metrics logged to W&B
6. **Publication Ready** - Generate figures for papers

---

## 🎉 You're Ready!

Everything is set up and ready to go. Just run:

```bash
wandb login
./experiments/quick_test.sh
```

Then view your results at:  
**https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests**

---

## 📞 Need Help?

- **Setup Issues**: See [SETUP_GUIDE.md](SETUP_GUIDE.md)
- **W&B Questions**: See [WANDB_GUIDE.md](WANDB_GUIDE.md)
- **Usage Examples**: See [QUICKSTART.md](QUICKSTART.md)
- **Methodology**: See [README.md](README.md)

---

**Status**: ✅ Ready to Run  
**Entity**: nadhirvincenthassen  
**Estimated Time**: 10 minutes to first results  

Happy experimenting! 🚀🎉

