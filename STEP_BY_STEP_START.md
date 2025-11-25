# 🎯 STEP-BY-STEP: Start Your Experiments NOW

## Copy and paste these commands one by one:

---

## Step 1: Install Dependencies (if not done yet)

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# Install wandb if not installed
pip install wandb

# Or reinstall all dependencies
pip install -r requirements.txt
```

---

## Step 2: Login to Weights & Biases

```bash
# Login to W&B
wandb login
```

**When prompted:**
1. Go to: https://wandb.ai/authorize
2. Copy your API key
3. Paste it when asked

**Your username:** nadhirvincenthassen

---

## Step 3: Download Data (if not done yet)

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# Download sample data
python scripts/download_data.py

# Generate synthetic logs
python scripts/generate_synthetic_logs.py --n_traces 50
```

---

## Step 4: Run Quick Test

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# Make script executable (if needed)
chmod +x experiments/quick_test.sh

# Run quick test (2-3 minutes)
./experiments/quick_test.sh
```

**OR run directly with Python:**

```bash
python src/train.py \
    --log_path data/real/running_example.xes \
    --output_dir checkpoints/quick_test \
    --n_iterations 200 \
    --batch_size 8 \
    --n_preferences 5 \
    --hidden_dim 128 \
    --learning_rate 0.001 \
    --eval_interval 50 \
    --device cuda \
    --use_wandb \
    --wandb_project ParetoGFlow-Tests \
    --wandb_entity nadhirvincenthassen \
    --wandb_name "quick_test_$(date +%Y%m%d_%H%M%S)" \
    --wandb_tags test quick
```

---

## Step 5: Monitor Your Experiment

### 🎯 Your W&B Dashboard Links:

**While the experiment runs, open these links:**

1. **Your Profile:**  
   👉 https://wandb.ai/nadhirvincenthassen

2. **Quick Test Project:**  
   👉 https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

3. **All Projects:**  
   👉 https://wandb.ai/nadhirvincenthassen/projects

---

## Expected Output

You should see:

```
============================================================
ParetoGFlow - Quick Test with W&B
Entity: nadhirvincenthassen
============================================================

✓ Logged in as: nadhirvincenthassen

Running quick test (200 iterations)...

Loading event log from data/real/running_example.xes...
✓ Weights & Biases initialized
  Project: ParetoGFlow-Tests
  Entity: nadhirvincenthassen
  Run: quick_test_20251125_xxxxx
  URL: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests/runs/xxxxx

Starting training...
  0%|          | 0/200 [00:00<?, ?it/s]
 25%|██▌       | 50/200 [00:15<00:45, 3.3it/s]
...
```

---

## Troubleshooting

### If "wandb not found"
```bash
pip install wandb
```

### If "data file not found"
```bash
python scripts/download_data.py
```

### If "CUDA out of memory"
```bash
# Use CPU instead - add to command:
--device cpu
```

### If "permission denied"
```bash
chmod +x experiments/quick_test.sh
```

---

## After Quick Test

Once quick test completes successfully:

```bash
# Run full experiment suite
./experiments/run_experiments.sh
```

---

## 📊 Direct Links to Your Dashboards

### Main Dashboards:
- **Profile**: https://wandb.ai/nadhirvincenthassen
- **Tests**: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests  
- **Main Experiments**: https://wandb.ai/nadhirvincenthassen/ParetoGFlow
- **Ablation Studies**: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Ablation
- **Hyperparameters**: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Hyperparameters

---

## Quick Reference

```bash
# Check W&B status
python -c "import wandb; print(wandb.__version__)"

# Login
wandb login

# Run quick test
./experiments/quick_test.sh

# Run full experiments
./experiments/run_experiments.sh

# Run custom experiment
python src/train.py --log_path data/your_log.xes --use_wandb
```

---

**Ready? Start with Step 1!** 🚀

