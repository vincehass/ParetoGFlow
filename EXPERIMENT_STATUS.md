# 🚀 ParetoGFlow Experiments - Live Status

**Last Updated:** November 25, 2025 - 03:25 AM

---

## ✅ Completed Experiments

### 1. Quick Test ✓
- **Status:** COMPLETED
- **Dataset:** Running Example (42 traces, 8 activities)
- **Config:** QUICK (200 iterations, 5 preferences)
- **Results:**
  - Hypervolume: 8888.04
  - Pareto Size: 275 models
  - Mean Fitness: 1.0 (perfect)
  - Mean Precision: 1.0 (perfect)
  - Mean Simplicity: 0.5
  - Mean Generalization: 0.65
- **Dashboard:** https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

---

## 🔄 Currently Running

### Experiment 3: Ablation Study - Energy Filter ON
- **Status:** IN PROGRESS (50% - 499/1000 iterations)
- **Dataset:** Complex Synthetic (286 traces, 9 activities)
- **Config:** DEFAULT (1000 iterations, 20 preferences)
- **Settings:**
  - Energy filter: β ∈ [0.1, 10.0] (annealing)
  - Hidden dim: 256
  - Learning rate: 0.001
  - Batch size: 32
- **Speed:** ~2.6 iterations/second
- **Estimated time remaining:** ~3 minutes
- **Dashboard:** https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Ablation/runs/b7lchucc

---

## 📋 Queued Experiments

### Remaining in Full Suite:

1. **Experiment 1: Synthetic Patterns (5 runs)**
   - Sequential pattern
   - Choice pattern (XOR)
   - Parallel pattern
   - Loop pattern
   - Complex pattern

2. **Experiment 2: Real-World Logs (2 runs)**
   - Running example
   - Receipt process

3. **Experiment 3: Ablation Studies (1 more run)**
   - ✓ Energy filter ON (current)
   - ⏳ Energy filter OFF

4. **Experiment 4: Hyperparameter Studies (3 runs)**
   - SMALL network (h=128)
   - DEFAULT network (h=256)
   - LARGE network (h=512)

**Total:** 11 experiments remaining
**Estimated total time:** 2-4 hours

---

## 📊 W&B Dashboards

Monitor all experiments in real-time:

| Project | Purpose | Link |
|---------|---------|------|
| **ParetoGFlow-Tests** | Quick verification runs | https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests |
| **ParetoGFlow** | Main experiments | https://wandb.ai/nadhirvincenthassen/ParetoGFlow |
| **ParetoGFlow-Ablation** | Ablation studies | https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Ablation |
| **ParetoGFlow-Hyperparameters** | Hyperparameter tuning | https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Hyperparameters |
| **Main Dashboard** | All projects | https://wandb.ai/nadhirvincenthassen |

---

## 📈 What's Being Tracked

Each experiment logs:

### Training Metrics
- Total loss (trajectory balance)
- Log Z (partition function estimates)
- Forward/Backward policy losses
- Exploration temperature

### Evaluation Metrics
- **Hypervolume:** Volume dominated by Pareto front
- **Pareto Size:** Number of non-dominated solutions
- **Coverage:** Quality of Pareto front coverage

### Quality Metrics (4 objectives)
- **Fitness [0,1]:** How well models replay the event log
- **Precision [0,1]:** How much extra behavior models allow
- **Simplicity [0,1]:** Inverse of structural complexity
- **Generalization [0,1]:** Ability to handle unseen traces

### System Metrics
- CPU/GPU usage
- Memory consumption
- Training speed (it/s)
- Time elapsed

---

## 🔧 Current Configuration

**Environment:**
- Device: CPU (MPS/CUDA not available)
- Seed: 42
- W&B Mode: Online

**Paths:**
- Logs: `logs/experiments_20251125_032058.log`
- Checkpoints: `checkpoints/`
- Data: `data/synthetic/` and `data/real/`

**Config Files:**
- Environment: `.env`
- Hyperparameters: `configs/hyperparameters.yaml`
- Experiment runner: `experiments/run_all_experiments.sh`

---

## 📝 Log Files

View real-time progress:

```bash
# Watch the log
tail -f logs/experiments_20251125_032058.log

# Check progress
grep -E "Iteration|Experiment" logs/experiments_20251125_032058.log

# Check current process
ps aux | grep src/train.py
```

---

## ⏹️ Control Commands

```bash
# Check status
ps aux | grep "run_all_experiments\|train.py"

# View logs
tail -100 logs/experiments_20251125_032058.log

# Stop all experiments (if needed)
pkill -f "run_all_experiments"
pkill -f "src/train.py"
```

---

## 🎯 Quick Links

- **Your W&B Profile:** https://wandb.ai/nadhirvincenthassen
- **Current Run:** https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Ablation/runs/b7lchucc
- **Project Dashboard:** https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Ablation

---

**Status:** 🟢 RUNNING SMOOTHLY

**Next milestone:** Experiment 3 completion in ~3 minutes

