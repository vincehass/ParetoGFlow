# ParetoGFlow: Energy-Guided Generative Flow Networks for Multi-Objective Process Discovery

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange.svg)](https://pytorch.org/)
[![PM4Py](https://img.shields.io/badge/Process%20Mining-PM4Py-green)](https://pm4py.fit.fraunhofer.de/)

## 📖 Abstract

**ParetoGFlow** recasts process discovery as a generative modeling problem. Unlike deterministic miners that produce a single greedy solution, or evolutionary algorithms that rely on inefficient black-box mutations, ParetoGFlow learns a single **Generative Flow Network (GFlowNet)** policy. This policy constructs process models (Process Trees) sequentially, sampling proportional to their reward across the entire Pareto front of conflicting objectives (Fitness, Precision, Simplicity, Generalization).

This repository implements the ParetoGFlow framework, featuring:

1.  **Multi-Head Energy Prediction:** A global heuristic network to overcome greedy myopia.
2.  **Neighboring Policy Evolution (NPE):** Collaborative exploration sharing knowledge between similar objective preferences.
3.  **Energy-Based Soft Predictive Filtering:** A progressive guidance mechanism to handle non-convex Pareto fronts.

---

## 🛠️ Installation & Requirements

### Quick Automated Installation (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/ParetoGFlow.git
cd ParetoGFlow

# Run the automated installation script
# For macOS/Linux:
./install.sh

# For Windows:
install.bat
```

The script will automatically:

- ✓ Create virtual environment (conda or venv)
- ✓ Install PyTorch with CUDA support (if available)
- ✓ Install all dependencies
- ✓ Download sample data
- ✓ Generate synthetic logs
- ✓ Verify installation

### Manual Installation

If you prefer to install manually, follow these steps:

```bash
# Clone the repository
git clone https://github.com/yourusername/ParetoGFlow.git
cd ParetoGFlow

# Create a virtual environment
conda create -n pareto_gflow python=3.9
conda activate pareto_gflow

# Install PyTorch (with CUDA if available)
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia
# OR for CPU only: conda install pytorch torchvision cpuonly -c pytorch

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .

# Download sample data
python scripts/download_data.py

# Generate synthetic logs
python scripts/generate_synthetic_logs.py

# Verify installation
python scripts/verify_setup.py
```

### Required Packages

- **PyTorch** (≥2.0.0) - For GFlowNet neural networks
- **PM4Py** (≥2.7.0) - For process mining metrics and baselines
- **Pymoo** (≥0.6.0) - For Differential Evolution baseline
- **NumPy, Pandas, Matplotlib, SciPy** - Scientific computing
- **tqdm, scikit-learn, networkx** - Utilities

---

## 📂 Repository Structure

The codebase is organized to separate the core GFlowNet logic from the standard process mining baselines.

```text
ParetoGFlow/
├── data/                   # Event logs (.xes, .csv)
│   ├── synthetic/          # Generated logs with ground truth trees
│   └── real/               # BPI Challenge logs
├── src/
│   ├── env/                # MDP Definitions
│   │   ├── process_tree.py # The Process Tree Construction MDP (States/Actions)
│   │   └── graph.py        # DFG MDP (Optional extension)
│   ├── gflownet/           # Core GFN Logic
│   │   ├── agent.py        # The GFlowNet Agent
│   │   ├── trajectory.py   # Trajectory sampling and balance
│   │   └── loss.py         # Trajectory Balance (TB) Loss
│   ├── models/             # Neural Architectures
│   │   ├── policy.py       # Forward/Backward Policy Networks
│   │   └── energy.py       # Multi-Head Energy Prediction Network (E_hat)
│   ├── utils/              # Helper functions
│   │   ├── metrics.py      # Fitness, Precision, Simplicity calculations
│   │   └── pareto.py       # Hypervolume and dominance checks
│   └── pareto_gflow.py     # Main class implementing NPE and Soft Filtering
├── baselines/              # State-of-the-Art Comparisons
│   ├── inductive_miner.py  # Wrapper for PM4Py IM
│   ├── etm.py              # Wrapper for PM4Py ETM
│   ├── ccm.py              # Constructs Competition Miner (Greedy Policy)
│   └── differential_evo.py # Differential Evolution (DE) implementation
├── experiments/            # Runner scripts
│   ├── benchmark_synthetic.py
│   └── benchmark_real.py
└── README.md
```

---

## 🧠 Mathematical Methodology & Implementation Details

### 1. The Markov Decision Process (MDP)

We define the generation of a **Process Tree** as a trajectory $\tau = (s_0 \to \dots \to x)$.

- **State ($s$):** A partial process tree with unexpanded placeholders (leaves).
- **Action ($a$):** Replace a placeholder with an operator $\bigoplus \in \{\to, \times, \wedge\}$ or an activity $a \in \mathcal{A}$.
- **Implementation:** Located in `src/env/process_tree.py`. This class must track the tree structure and valid expansions.

### 2. Multi-Objective GFlowNet (MOGFN)

We aim to learn a policy $P_F(a|s, \mathbf{w})$ conditioned on a preference vector $\mathbf{w}$. The training objective is the **Trajectory Balance Loss**:

$$ \mathcal{L}_{TB}(\tau) = \left( \log Z + \sum_{t=0}^{n-1} \log P*F(s*{t+1}|s*t, \mathbf{w}) - \log R(x|\mathbf{w}) - \sum*{t=0}^{n-1} \log P*B(s_t|s*{t+1}, \mathbf{w}) \right)^2 $$

- **Reward:** $R(x|\mathbf{w}) = e^{-\mathbf{w} \cdot \mathbf{E}(M)}$, where $\mathbf{E}(M)$ is the energy (negative log quality) vector.

### 3. Energy-Guided Exploration (The Core Innovation)

Instead of standard $\epsilon$-greedy, we implement the **Energy-Augmented Behavior Policy** ($\mu_{EBM}$).

#### A. Multi-Head Energy Predictor ($\hat{\mathbf{E}}$)

Implemented in `src/models/energy.py`. A neural network taking state $s$ (embedded tree) and predicting the final energy vector for all objectives.
$$ Q\_{energy}(s, a; \mathbf{w}) = \mathbf{w} \cdot \hat{\mathbf{E}}(s, a) $$

#### B. Neighboring Policy Evolution (NPE)

Implemented in `src/pareto_gflow.py`. Instead of random exploration, we mix policies from similar preference vectors $\mathcal{N}(i)$.
$$ \bar{P}_F(a|s, \mathcal{N}(i)) = \frac{1}{K} \sum_{j \in \mathcal{N}(i)} P_F(a|s, \mathbf{w}^j) $$

#### C. Soft Progressive Predictive Filtering

Implemented in `src/gflownet/agent.py`. We filter actions using a Gibbs distribution based on predicted energy, with a temperature schedule $\beta_{filter}(t)$ that increases as the tree grows (annealing).

$$ P*{filter}(a|s, \mathbf{w}^i, t) \propto e^{-\beta*{filter}(t) Q\_{energy}(s, a; \mathbf{w}^i)} $$

**Final Behavior Policy:**
$$ \mu*{EBM}(a|s, \mathbf{w}^i, t) \propto \bar{P}\_F(a|s, \mathcal{N}(i)) \cdot P*{filter}(a|s, \mathbf{w}^i, t) $$

---

## 📊 Baselines Implementation

To validate ParetoGFlow, we compare against the following methods defined in `baselines/`:

### 1. Inductive Miner (IM)

- **Type:** Deterministic, Greedy.
- **Implementation:** Uses `pm4py`.
- **Why:** State-of-the-art for sound, block-structured models.
- **Code Reference:**
  ```python
  import pm4py
  log = pm4py.read_xes("data.xes")
  tree = pm4py.discover_process_tree_inductive(log)
  ```

### 2. Constructs Competition Miner (CCM)

- **Type:** Deterministic, Greedy (Local Search).
- **Implementation:** In our framework, CCM is conceptually a **greedy policy** on our MDP.
- **Reference:** _Redlich et al. (2014)_.
- **Logic:** At every state $s$, select $a = \text{argmax}_{a} H_a(s)$, where $H$ is a local heuristic (e.g., exclusively measuring fitness of the split). We implement this as a static agent in `baselines/ccm.py`.

### 3. Evolutionary Tree Miner (ETM)

- **Type:** Stochastic, Evolutionary (Genetic Algorithm).
- **Implementation:** Uses `pm4py`.
- **Why:** Represents the standard for population-based search in Process Mining.
- **Code Reference:**
  ```python
  from pm4py.algo.discovery.etm import algorithm as etm
  tree = etm.apply(log, parameters={...})
  ```

### 4. Differential Evolution (DE)

- **Type:** Multi-Objective Metaheuristic.
- **Implementation:** Custom implementation using `pymoo` or `scipy`.
- **Reference:** _Zhian et al. (2025)_.
- **Logic:** Optimizes parameters of a constructive heuristic (or SDAG weights) to find the Pareto front. We adapt `pymoo` to optimize a vector representing tree split thresholds.

---

## 🚀 Usage & Workflow

### 1. Installation

**Option A: Automated (Recommended)**

```bash
git clone https://github.com/yourusername/ParetoGFlow.git
cd ParetoGFlow
./install.sh  # macOS/Linux
# OR install.bat for Windows
```

**Option B: Manual**

```bash
# Clone repository
git clone https://github.com/yourusername/ParetoGFlow.git
cd ParetoGFlow

# Create virtual environment
conda create -n pareto_gflow python=3.9
conda activate pareto_gflow

# Install PyTorch with CUDA (if available)
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# Install all dependencies
pip install -r requirements.txt
pip install -e .

# Download data and verify
python scripts/download_data.py
python scripts/verify_setup.py
```

### 2. Quick Start

Run the simple example to verify installation:

```bash
python examples/simple_example.py
```

### 3. Training ParetoGFlow

Train the agent on your event log:

```bash
python src/train.py \
    --log_path data/your_log.xes \
    --output_dir checkpoints/my_experiment \
    --n_iterations 1000 \
    --batch_size 32 \
    --n_preferences 20 \
    --learning_rate 0.001 \
    --beta_min 0.1 --beta_max 10.0
```

### 4. Evaluation

Evaluate the trained model:

```bash
python src/evaluate.py \
    --model_path checkpoints/my_experiment/pareto_gflow.pt \
    --log_path data/your_log.xes \
    --output_dir results/my_experiment \
    --n_samples 100 \
    --plot \
    --export_trees
```

### 5. Running Benchmarks

Compare against baselines on synthetic data:

```bash
python experiments/benchmark_synthetic.py \
    --log_path data/synthetic/log.xes \
    --output_dir benchmark_results \
    --n_iterations 1000
```

For real-world logs:

```bash
python experiments/benchmark_real.py \
    --log_path data/real/bpi_2012.xes \
    --output_dir benchmark_results_real \
    --n_iterations 2000 \
    --max_tree_size 100
```

### 6. Python API

```python
import pm4py
from src.env.process_tree import ProcessTreeEnv
from src.pareto_gflow import ParetoGFlow

# Load log
log = pm4py.read_xes('data/your_log.xes')

# Extract activities
activities = set()
for trace in log:
    for event in trace:
        activities.add(event['concept:name'])

# Create environment and model
env = ProcessTreeEnv(activities=activities, max_tree_size=50)
model = ParetoGFlow(env=env, n_objectives=4, n_preferences=20, device='cuda')

# Train
model.train(log_data=log, n_iterations=1000, batch_size=32)

# Get Pareto front
trees, energies, metrics = model.get_pareto_front()
```

For more details, see [QUICKSTART.md](QUICKSTART.md).

### 7. Experiment Tracking with Weights & Biases

Track your experiments with W&B (username: **nadhirvincenthassen**):

```bash
# Login to W&B
wandb login

# Run with W&B logging
python src/train.py \
    --log_path data/real/running_example.xes \
    --use_wandb \
    --wandb_entity nadhirvincenthassen \
    --wandb_project ParetoGFlow

# Or run pre-configured experiment suite
./experiments/run_experiments.sh
```

See [WANDB_GUIDE.md](WANDB_GUIDE.md) and [EXPERIMENTS_README.md](EXPERIMENTS_README.md) for details.

---

## 📚 References

If you use this code, please cite the original paper and the following foundational works:

1.  **ParetoGFlow (Original Paper):** _ParetoGFlow: Energy-Guided Generative Flow Networks for Multi-Objective Process Discovery._
2.  **GFlowNets:** Bengio, Y., et al. "GFlowNet Foundations." _JMLR_ (2023).
3.  **Inductive Miner:** Leemans, S. J. J., et al. "Discovering block-structured process models from event logs." _Petri Nets_ (2013).
4.  **ETM:** Buijs, J. C. A. M., et al. "A genetic algorithm for discovering process trees." _IEEE CEC_ (2012).
5.  **CCM:** Redlich, D., et al. "Constructs Competition Miner." _BPM_ (2014).
6.  **PM4Py:** Berti, A., et al. "Process Mining for Python." (https://pm4py.fit.fraunhofer.de/)
