# 🚀 RUN NOW: Quick Test with W&B

## Step-by-Step Guide to Start Your Experiments

---

## Step 1: Login to Weights & Biases

```bash
# In your terminal, run:
wandb login
```

**When prompted, enter your API key from:**  
👉 https://wandb.ai/authorize

Your username: **nadhirvincenthassen**

---

## Step 2: Activate Environment

```bash
# If using conda:
conda activate pareto_gflow

# If using venv:
source venv/bin/activate  # macOS/Linux
# OR
venv\Scripts\activate.bat  # Windows
```

---

## Step 3: Run Quick Test

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# Run the quick test (2-3 minutes)
./experiments/quick_test.sh
```

**This will:**
- Train for 200 iterations
- Log to W&B
- Complete in 2-3 minutes
- Verify everything works

---

## Step 4: Monitor Your Experiment

### 🎯 Your W&B Dashboard Links:

**Main Dashboard:**  
👉 https://wandb.ai/nadhirvincenthassen

**Quick Test Project:**  
👉 https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

**Main Experiments Project:**  
👉 https://wandb.ai/nadhirvincenthassen/ParetoGFlow

### What You'll See:

1. **Real-time metrics** updating as training progresses
2. **Loss curves** (TB loss, energy loss, total loss)
3. **Evaluation metrics** (hypervolume, Pareto size)
4. **System metrics** (GPU/CPU usage, memory)
5. **Pareto front visualization** at the end

---

## Step 5: If Quick Test Succeeds

```bash
# Run full experiment suite (1-2 hours)
./experiments/run_experiments.sh
```

This will run all 12 experiments and log everything to W&B!

---

## 🔍 Monitoring During Training

While your experiment runs, open these tabs:

1. **Overview Tab**: See all metrics at a glance
2. **Charts Tab**: Customize visualizations
3. **System Tab**: Monitor GPU/CPU usage
4. **Files Tab**: See generated artifacts
5. **Logs Tab**: View console output

---

## ⚡ Quick Commands Reference

```bash
# Check W&B login
wandb whoami

# Should show: nadhirvincenthassen

# Run quick test
./experiments/quick_test.sh

# Run full experiments
./experiments/run_experiments.sh

# Run single experiment
python src/train.py \
    --log_path data/real/running_example.xes \
    --use_wandb \
    --wandb_name "my_test"
```

---

## 📊 Expected Output

You should see output like:

```
============================================================
ParetoGFlow - Quick Test with W&B
Entity: nadhirvincenthassen
============================================================

✓ Logged in as: nadhirvincenthassen

Running quick test (200 iterations)...

============================================================
ParetoGFlow Training Script
============================================================

Loading event log from data/real/running_example.xes...
Loaded log with 6 traces and 5 activities

Creating environment...
Initializing ParetoGFlow...
✓ Weights & Biases initialized
  Project: ParetoGFlow-Tests
  Entity: nadhirvincenthassen
  Run: quick_test_20251125_123456
  URL: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests/runs/abc123xyz

Starting training...
Iterations: 200
Batch size: 8
...
```

---

## ✅ Success Indicators

Your quick test is successful if you see:

1. ✅ "Weights & Biases initialized" message
2. ✅ A W&B run URL printed
3. ✅ Training iterations completing
4. ✅ Metrics logging without errors
5. ✅ Checkpoint saved
6. ✅ "✓ Quick test complete!" at the end

---

## 🆘 Troubleshooting

### Issue: "wandb: ERROR authentication failed"
```bash
# Solution: Relogin
wandb login --relogin
```

### Issue: "conda: command not found"
```bash
# Use venv instead
source venv/bin/activate
```

### Issue: "CUDA out of memory"
```bash
# Edit quick_test.sh and change:
--device cuda
# to:
--device cpu
```

### Issue: "No such file or directory: data/real/running_example.xes"
```bash
# Download data first
python scripts/download_data.py
```

---

## 🎉 After Quick Test Succeeds

You're ready for full experiments! Run:

```bash
./experiments/run_experiments.sh
```

**This will run 12 experiments:**
- 5 synthetic patterns
- 2 real-world logs
- 2 ablation studies
- 3 hyperparameter variations

**Estimated time:** 1-2 hours with GPU, 5-10 hours with CPU

---

## 📈 Your Dashboard

**All your experiments will appear at:**

### Main Projects:
- 🔬 **Tests**: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests
- 🎯 **Main**: https://wandb.ai/nadhirvincenthassen/ParetoGFlow
- 🔍 **Ablation**: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Ablation
- ⚙️ **Hyperparameters**: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Hyperparameters

### Your Profile:
- 👤 **Profile**: https://wandb.ai/nadhirvincenthassen

---

## 💡 Pro Tips

1. **Keep dashboard open** during training to watch real-time metrics
2. **Check "System" tab** to monitor GPU usage
3. **Use "Compare" feature** after multiple runs
4. **Add notes** to runs for future reference
5. **Star important runs** for easy access

---

## 🎓 Next Steps After Quick Test

1. ✅ Verify quick test succeeded in W&B
2. ⏭️ Run full experiment suite
3. 📊 Analyze results in dashboard
4. 🔄 Run variations/ablations
5. 📝 Generate reports for paper

---

**Ready? Let's start!** 🚀

```bash
wandb login
./experiments/quick_test.sh
```

**Then open:** https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

