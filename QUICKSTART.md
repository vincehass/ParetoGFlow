# ParetoGFlow Quick Start Guide

This guide will help you get started with ParetoGFlow quickly.

## Installation

### 1. Create Environment

```bash
conda create -n pareto_gflow python=3.9
conda activate pareto_gflow
```

### 2. Install Dependencies

```bash
cd ParetoGFlow
pip install -e .
```

Or install requirements directly:

```bash
pip install -r requirements.txt
```

## Basic Usage

### Training on Your Own Log

```bash
python src/train.py \
    --log_path data/your_log.xes \
    --output_dir checkpoints/my_experiment \
    --n_iterations 1000 \
    --batch_size 32 \
    --n_preferences 20
```

### Evaluating a Trained Model

```bash
python src/evaluate.py \
    --model_path checkpoints/my_experiment/pareto_gflow.pt \
    --log_path data/your_log.xes \
    --output_dir results/my_experiment \
    --n_samples 100 \
    --plot \
    --export_trees
```

### Running Benchmarks

For synthetic logs:
```bash
python experiments/benchmark_synthetic.py \
    --log_path data/synthetic/log.xes \
    --output_dir benchmark_results \
    --n_iterations 1000
```

For real logs:
```bash
python experiments/benchmark_real.py \
    --log_path data/real/bpi_2012.xes \
    --output_dir benchmark_results_real \
    --n_iterations 2000 \
    --max_tree_size 100
```

## Python API Usage

```python
import pm4py
from src.env.process_tree import ProcessTreeEnv
from src.pareto_gflow import ParetoGFlow

# Load event log
log = pm4py.read_xes('data/your_log.xes')

# Extract activities
activities = set()
for trace in log:
    for event in trace:
        activities.add(event['concept:name'])

# Create environment
env = ProcessTreeEnv(activities=activities, max_tree_size=50)

# Initialize ParetoGFlow
model = ParetoGFlow(
    env=env,
    n_objectives=4,
    n_preferences=20,
    hidden_dim=256,
    device='cuda'  # or 'cpu'
)

# Train
model.train(
    log_data=log,
    n_iterations=1000,
    batch_size=32,
    save_path='checkpoints/model.pt'
)

# Get Pareto front
trees, energies, metrics = model.get_pareto_front()

print(f"Found {len(trees)} solutions on Pareto front")
for i, (tree, metrics_dict) in enumerate(zip(trees, metrics)):
    print(f"\nSolution {i+1}:")
    print(f"  Fitness: {metrics_dict['fitness']:.3f}")
    print(f"  Precision: {metrics_dict['precision']:.3f}")
    print(f"  Simplicity: {metrics_dict['simplicity']:.3f}")
    print(f"  Tree: {tree.to_string()}")
```

## Running Baselines Only

```python
from baselines.inductive_miner import InductiveMiner
from baselines.etm import EvolutionaryTreeMiner
from baselines.ccm import ConstructsCompetitionMiner

# Inductive Miner
im = InductiveMiner()
state, metrics, energy = im.discover_and_evaluate(log)

# ETM
etm = EvolutionaryTreeMiner(population_size=50, num_generations=100)
trees, energies, metrics_list = etm.discover_pareto_front(log, n_runs=5)

# CCM
ccm = ConstructsCompetitionMiner(env=env, heuristic='fitness')
state, metrics, energy = ccm.discover_and_evaluate(log)
```

## Key Parameters

### Training Parameters

- `n_iterations`: Number of training iterations (1000-2000 typical)
- `batch_size`: Trajectories per iteration (32 typical)
- `learning_rate`: Learning rate (1e-3 typical)
- `n_preferences`: Number of preference vectors (20 typical)
- `n_neighbors`: Neighbors for NPE (3 typical)

### Architecture Parameters

- `hidden_dim`: Neural network hidden size (256 typical)
- `beta_min`, `beta_max`: Energy filter temperature range (0.1, 10.0)

### Environment Parameters

- `max_tree_size`: Maximum nodes in tree (50 for synthetic, 100 for real)

## Tips

1. **For small logs (< 100 traces)**: Use fewer iterations (500-1000)
2. **For large logs (> 1000 traces)**: Increase iterations (2000-5000)
3. **GPU recommended**: Training is much faster on GPU
4. **Memory issues**: Reduce `batch_size` or `max_tree_size`
5. **Evaluation**: Use `--plot` and `--export_trees` to visualize results

## Troubleshooting

### Import Errors
Make sure you're in the project root and have installed the package:
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### CUDA Out of Memory
```bash
# Reduce batch size
python src/train.py ... --batch_size 16

# Or use CPU
python src/train.py ... --device cpu
```

### PM4Py Errors
Ensure PM4Py is installed correctly:
```bash
pip install --upgrade pm4py
```

## Example Workflow

1. **Prepare your log**: Place `.xes` or `.csv` file in `data/`
2. **Train**: Run `python src/train.py --log_path data/mylog.xes`
3. **Evaluate**: Run `python src/evaluate.py --model_path checkpoints/pareto_gflow.pt --log_path data/mylog.xes`
4. **Visualize**: Check `results/` for plots and trees
5. **Compare**: Run benchmarks to compare against baselines

For more details, see the full README.md and code documentation.

