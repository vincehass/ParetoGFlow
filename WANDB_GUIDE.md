# Weights & Biases Integration Guide

ParetoGFlow is fully integrated with [Weights & Biases](https://wandb.ai) for experiment tracking, visualization, and model management.

---

## 🚀 Quick Start

### 1. Install W&B

```bash
pip install wandb
```

(Already included in `requirements.txt`)

### 2. Login to W&B

```bash
wandb login
```

Enter your API key when prompted, or use:

```bash
wandb login --relogin
```

Your entity/username: **nadhirvincenthassen**

### 3. Run Training with W&B

```bash
python src/train.py \
    --log_path data/real/running_example.xes \
    --output_dir checkpoints/wandb_test \
    --n_iterations 500 \
    --use_wandb \
    --wandb_project ParetoGFlow \
    --wandb_entity nadhirvincenthassen \
    --wandb_name "test_run"
```

---

## 📊 What Gets Logged

### Training Metrics (Every Step)
- `tb_loss` - Trajectory Balance loss
- `energy_loss` - Energy predictor loss
- `entropy` - Policy entropy
- `total_loss` - Combined loss
- `iteration` - Current iteration

### Evaluation Metrics (Every eval_interval)
- `eval/hypervolume` - Hypervolume indicator
- `eval/pareto_size` - Number of solutions on Pareto front
- `eval/mean_fitness` - Average fitness across Pareto front
- `eval/mean_precision` - Average precision
- `eval/mean_simplicity` - Average simplicity
- `eval/mean_generalization` - Average generalization

### Artifacts
- **Model Checkpoint** - Saved model weights
- **Config File** - Training configuration
- **Pareto Front Visualization** - 2D scatter plot

---

## 🧪 Experiment Examples

### Basic Training

```bash
python src/train.py \
    --log_path data/real/running_example.xes \
    --use_wandb \
    --wandb_name "baseline_run"
```

### Hyperparameter Sweep

```bash
# Run 1: Small network
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --hidden_dim 128 \
    --n_preferences 10 \
    --use_wandb \
    --wandb_name "small_network" \
    --wandb_tags experiment1 small

# Run 2: Large network
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --hidden_dim 512 \
    --n_preferences 30 \
    --use_wandb \
    --wandb_name "large_network" \
    --wandb_tags experiment1 large

# Run 3: Different learning rate
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --learning_rate 0.0001 \
    --use_wandb \
    --wandb_name "low_lr" \
    --wandb_tags experiment1 low_lr
```

### Comparing Different Logs

```bash
# Sequential process
python src/train.py \
    --log_path data/synthetic/sequential.xes \
    --use_wandb \
    --wandb_name "sequential_process" \
    --wandb_tags synthetic sequential

# Complex process
python src/train.py \
    --log_path data/synthetic/complex.xes \
    --use_wandb \
    --wandb_name "complex_process" \
    --wandb_tags synthetic complex

# Real process
python src/train.py \
    --log_path data/real/receipt.xes \
    --use_wandb \
    --wandb_name "receipt_process" \
    --wandb_tags real receipt
```

### Energy Filter Ablation

```bash
# With energy filter (default)
python src/train.py \
    --log_path data/synthetic/choice.xes \
    --beta_min 0.1 --beta_max 10.0 \
    --use_wandb \
    --wandb_name "with_energy_filter" \
    --wandb_tags ablation energy_on

# Without energy filter (beta=0)
python src/train.py \
    --log_path data/synthetic/choice.xes \
    --beta_min 0.0 --beta_max 0.0 \
    --use_wandb \
    --wandb_name "without_energy_filter" \
    --wandb_tags ablation energy_off
```

---

## 📁 W&B Project Structure

Your experiments will be organized at:

```
https://wandb.ai/nadhirvincenthassen/ParetoGFlow
```

### Recommended Tags

- **Dataset type**: `synthetic`, `real`
- **Dataset name**: `sequential`, `choice`, `complex`, `receipt`, etc.
- **Experiment type**: `baseline`, `ablation`, `hyperparameter_sweep`
- **Model variant**: `small`, `large`, `energy_on`, `energy_off`

---

## 🔍 Analyzing Results in W&B

### 1. Compare Runs

In the W&B dashboard:
1. Select multiple runs
2. Click "Compare"
3. View metrics side-by-side
4. Generate comparison reports

### 2. Create Custom Charts

- **Pareto Front Evolution**: Track `eval/pareto_size` over time
- **Quality vs Complexity**: Plot `eval/mean_fitness` vs `eval/mean_simplicity`
- **Loss Curves**: Monitor training stability

### 3. Download Artifacts

```python
import wandb

# Download a trained model
api = wandb.Api()
run = api.run("nadhirvincenthassen/ParetoGFlow/run_id")
run.file("pareto_gflow.pt").download()
```

---

## 🎯 Running Full Benchmark Suite

Create a benchmark script with W&B:

```bash
# experiments/run_wandb_benchmark.py
python experiments/benchmark_synthetic.py \
    --log_path data/synthetic/sequential.xes \
    --use_wandb \
    --wandb_project ParetoGFlow-Benchmarks \
    --wandb_name "benchmark_sequential"

python experiments/benchmark_synthetic.py \
    --log_path data/synthetic/choice.xes \
    --use_wandb \
    --wandb_project ParetoGFlow-Benchmarks \
    --wandb_name "benchmark_choice"

python experiments/benchmark_synthetic.py \
    --log_path data/synthetic/parallel.xes \
    --use_wandb \
    --wandb_project ParetoGFlow-Benchmarks \
    --wandb_name "benchmark_parallel"
```

---

## 🧬 Hyperparameter Sweep Configuration

Create a sweep configuration file `sweep_config.yaml`:

```yaml
program: src/train.py
method: bayes
metric:
  name: eval/hypervolume
  goal: maximize
parameters:
  log_path:
    value: data/synthetic/complex.xes
  hidden_dim:
    values: [128, 256, 512]
  n_preferences:
    values: [10, 20, 30]
  learning_rate:
    min: 0.0001
    max: 0.01
    distribution: log_uniform
  beta_min:
    values: [0.05, 0.1, 0.2]
  beta_max:
    values: [5.0, 10.0, 20.0]
  use_wandb:
    value: true
  wandb_project:
    value: ParetoGFlow-Sweeps
  wandb_entity:
    value: nadhirvincenthassen
```

Run the sweep:

```bash
wandb sweep sweep_config.yaml
wandb agent nadhirvincenthassen/ParetoGFlow-Sweeps/sweep_id
```

---

## 📈 Advanced Logging

### Custom Metrics

You can log additional metrics by modifying `src/pareto_gflow.py`:

```python
if log_to_wandb:
    import wandb
    wandb.log({
        'custom_metric': value,
        'another_metric': another_value
    })
```

### Log Pareto Front Dynamics

```python
if use_wandb and (iteration + 1) % eval_interval == 0:
    trees, energies, metrics = model.get_pareto_front()
    
    # Log Pareto front as table
    table = wandb.Table(columns=["Tree", "Fitness", "Precision", "Simplicity"])
    for tree, m in zip(trees, metrics):
        table.add_data(
            tree.to_string(),
            m['fitness'],
            m['precision'],
            m['simplicity']
        )
    wandb.log({"pareto_front_table": table})
```

---

## 💡 Tips & Best Practices

### 1. Consistent Naming
Use descriptive run names that include key parameters:
```bash
--wandb_name "complex_h256_p20_lr1e3"
```

### 2. Use Tags Effectively
Tags help organize and filter runs:
```bash
--wandb_tags experiment1 baseline synthetic
```

### 3. Log Early and Often
Enable W&B from the start to avoid losing experiment data.

### 4. Document Experiments
Add notes to your runs in the W&B dashboard explaining:
- Hypothesis
- Observations
- Next steps

### 5. Compare Baselines
Always run a baseline without new features to compare against.

---

## 🔧 Troubleshooting

### Issue: Not logged in
```bash
wandb login
# Enter API key from https://wandb.ai/authorize
```

### Issue: Wrong entity
```bash
python src/train.py ... --wandb_entity nadhirvincenthassen
```

### Issue: Offline mode
```bash
# To run without internet
export WANDB_MODE=offline
python src/train.py --use_wandb ...

# Later sync
wandb sync wandb/offline-run-*
```

### Issue: Disable W&B temporarily
```bash
# Simply don't use --use_wandb flag
python src/train.py --log_path data/...
```

---

## 📚 Useful Commands

```bash
# View all runs
wandb projects

# View run details
wandb run nadhirvincenthassen/ParetoGFlow/run_id

# Download run data
wandb pull nadhirvincenthassen/ParetoGFlow/run_id

# Delete a run
wandb delete nadhirvincenthassen/ParetoGFlow/run_id

# Export run data
wandb export nadhirvincenthassen/ParetoGFlow
```

---

## 🌐 W&B Dashboard

Access your experiments at:
**https://wandb.ai/nadhirvincenthassen/ParetoGFlow**

Features:
- Real-time metric visualization
- Model comparison
- Hyperparameter importance analysis
- Automatic report generation
- Collaboration tools

---

## 📊 Example Analysis Workflow

1. **Run experiments** with different configurations
2. **Compare runs** in W&B dashboard
3. **Identify best hyperparameters** using parallel coordinates
4. **Generate report** for publication
5. **Share findings** with collaborators

---

## 🎓 Next Steps

1. Login to W&B: `wandb login`
2. Run your first tracked experiment
3. Explore the dashboard
4. Set up a hyperparameter sweep
5. Compare against baselines

For more information:
- W&B Documentation: https://docs.wandb.ai
- ParetoGFlow README: See main README.md
- Training Guide: See SETUP_GUIDE.md

