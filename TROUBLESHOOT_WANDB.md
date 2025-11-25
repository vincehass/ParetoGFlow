# 🔧 W&B Dashboard Troubleshooting

## Issue: Project Not Showing in Dashboard

The project will only appear AFTER you run an experiment with `--use_wandb` flag.

---

## Step-by-Step Verification

### Step 1: Check if W&B is Logged In

```bash
# Check W&B status
python -c "import wandb; print('W&B version:', wandb.__version__); print('Logged in:', wandb.api.api_key is not None)"
```

**Expected output:**
```
W&B version: 0.21.1
Logged in: True
```

If it says `Logged in: False`, run:
```bash
wandb login
```

---

### Step 2: Verify You Have the API Key

```bash
# This will show if you're logged in
cat ~/.netrc | grep wandb || echo "Not logged in"
```

If not logged in:
```bash
wandb login
```

Then paste your API key from: **https://wandb.ai/authorize**

---

### Step 3: Run a Simple Test to Create the Project

Let's run the SIMPLEST possible experiment to create the project:

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# Run minimal test (just to create the project)
python -c "
import wandb

# Initialize W&B (this creates the project)
wandb.init(
    project='ParetoGFlow-Tests',
    entity='nadhirvincenthassen',
    name='initial_test'
)

# Log a simple metric
wandb.log({'test_metric': 1.0})

# Finish
wandb.finish()

print('✓ Project created! Check: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests')
"
```

**After running this, the project should appear!**

---

### Step 4: Now Run the Actual Quick Test

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# First, make sure data exists
ls -la data/real/running_example.xes || python scripts/download_data.py

# Run the quick test with W&B
python src/train.py \
    --log_path data/real/running_example.xes \
    --output_dir checkpoints/quick_test \
    --n_iterations 200 \
    --batch_size 8 \
    --n_preferences 5 \
    --hidden_dim 128 \
    --eval_interval 50 \
    --device cpu \
    --use_wandb \
    --wandb_project ParetoGFlow-Tests \
    --wandb_entity nadhirvincenthassen \
    --wandb_name "test_$(date +%Y%m%d_%H%M%S)"
```

**Important:** Notice the `--use_wandb` flag - this is required!

---

## Common Issues

### Issue 1: "Not logged in"

**Solution:**
```bash
wandb login
# Paste API key from: https://wandb.ai/authorize
```

### Issue 2: "Project still not showing"

**Possible causes:**
- W&B flag not used: Make sure you include `--use_wandb`
- Wrong entity: Make sure it's `nadhirvincenthassen`
- Training hasn't started yet: Wait a few seconds after starting

**Solution:**
```bash
# Run this simple test first
python -c "
import wandb
run = wandb.init(project='ParetoGFlow-Tests', entity='nadhirvincenthassen', name='test')
wandb.log({'metric': 1})
print(f'Run URL: {run.url}')
wandb.finish()
"
```

### Issue 3: "Experiment runs but no W&B logging"

**Check if you included the flag:**
```bash
# Wrong (no W&B logging):
python src/train.py --log_path data/real/running_example.xes

# Correct (with W&B logging):
python src/train.py --log_path data/real/running_example.xes --use_wandb
```

### Issue 4: "Permission/Authentication Error"

**Solution:**
```bash
# Logout and login again
wandb logout
wandb login
# Paste your API key
```

---

## Verification Commands

Run these to verify everything is working:

```bash
# 1. Check W&B installation
python -c "import wandb; print('✓ W&B installed:', wandb.__version__)"

# 2. Check if logged in
wandb login --relogin

# 3. Create test project
python -c "
import wandb
wandb.init(project='ParetoGFlow-Tests', entity='nadhirvincenthassen', name='verification')
wandb.log({'test': 42})
wandb.finish()
print('✓ Check dashboard: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests')
"

# 4. Check the dashboard
# Open: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests
```

---

## Quick Fix: Run This Complete Test

Copy and paste this entire block:

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

# Ensure you're logged in
echo "Logging in to W&B..."
wandb login

# Download data if needed
echo "Checking data..."
[ ! -f data/real/running_example.xes ] && python scripts/download_data.py

# Run a minimal training with W&B
echo "Starting training with W&B logging..."
python src/train.py \
    --log_path data/real/running_example.xes \
    --output_dir checkpoints/test_wandb \
    --n_iterations 50 \
    --batch_size 4 \
    --n_preferences 3 \
    --hidden_dim 64 \
    --eval_interval 25 \
    --device cpu \
    --use_wandb \
    --wandb_project ParetoGFlow-Tests \
    --wandb_entity nadhirvincenthassen \
    --wandb_name "verification_run"

echo ""
echo "✓ Training complete!"
echo "Check your dashboard: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests"
```

---

## Expected W&B Output

When training starts with W&B, you should see:

```
✓ Weights & Biases initialized
  Project: ParetoGFlow-Tests
  Entity: nadhirvincenthassen
  Run: verification_run
  URL: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests/runs/abc123xyz

View run at: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests/runs/abc123xyz
```

**The project appears as soon as the first run starts!**

---

## Direct Links to Check

After running the command above, check these links:

1. **Your homepage:**  
   https://wandb.ai/nadhirvincenthassen

2. **Test project:**  
   https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests

3. **All projects:**  
   https://wandb.ai/nadhirvincenthassen/projects

4. **If nothing works, check:**  
   https://wandb.ai/home

---

## Still Not Working?

### Option 1: Test W&B Directly

```python
# Save as test_wandb.py and run: python test_wandb.py
import wandb

print("Testing W&B...")
print(f"W&B version: {wandb.__version__}")

# Initialize
run = wandb.init(
    project="ParetoGFlow-Tests",
    entity="nadhirvincenthassen",
    name="direct_test"
)

print(f"Run URL: {run.url}")
print(f"Run ID: {run.id}")

# Log some data
for i in range(10):
    wandb.log({"test_metric": i * 0.1, "step": i})

# Finish
wandb.finish()

print("\n✓ Test complete!")
print(f"Check: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests")
```

### Option 2: Check W&B Status Page

Go to: **https://status.wandb.ai/**

Make sure W&B services are operational.

### Option 3: Use W&B Offline Mode

If you just want to test locally first:

```bash
export WANDB_MODE=offline

# Run training
python src/train.py --log_path data/real/running_example.xes --use_wandb

# Later, sync to cloud
wandb sync wandb/offline-run-*
```

---

## Summary: What You Need

1. ✅ W&B installed (you have 0.21.1)
2. ✅ Logged in (`wandb login`)
3. ✅ Run training with `--use_wandb` flag
4. ✅ Wait a few seconds for project to appear

**The project ONLY appears after you run an experiment with `--use_wandb`!**

---

## Final Test Command

Run this RIGHT NOW:

```bash
cd /Users/nhassen/Documents/AIML/ProcessMining/repo/ParetoGFlow

python -c "
import wandb
print('Creating W&B project...')
run = wandb.init(
    project='ParetoGFlow-Tests',
    entity='nadhirvincenthassen',
    name='initialization_test'
)
wandb.log({'initialization': True, 'value': 1.0})
print(f'✓ Run created: {run.url}')
print(f'✓ Check dashboard: https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests')
wandb.finish()
"
```

**After running this, refresh your browser at:**  
👉 **https://wandb.ai/nadhirvincenthassen/ParetoGFlow-Tests**

The project should appear! 🎉

