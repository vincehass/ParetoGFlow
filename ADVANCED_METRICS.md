# 📊 Advanced Metrics & Visualizations Guide

## Overview

ParetoGFlow now includes **state-of-the-art metrics and visualizations** specifically designed for multi-objective process discovery. This guide explains all available metrics and how to interpret them.

---

## 🎯 Process Discovery Quality Metrics

### Standard Metrics (Always Computed)

#### 1. **Fitness** ∈ [0, 1]

- **Definition:** How well the discovered model can replay the event log
- **Method:** Token-based replay using PM4Py
- **Interpretation:**
  - `1.0` = Perfect replay (all traces fit)
  - `0.8-0.99` = Good (most traces fit)
  - `< 0.8` = Poor (many deviations)
- **Use Case:** Ensures model captures observed behavior

#### 2. **Precision** ∈ [0, 1]

- **Definition:** How much extra behavior the model allows beyond the log
- **Method:** ETConformance token-based precision
- **Interpretation:**
  - `1.0` = No extra behavior (perfectly precise)
  - `0.8-0.99` = Good (minimal overgeneralization)
  - `< 0.8` = Poor (too permissive)
- **Use Case:** Prevents overfitting

#### 3. **Simplicity** ∈ [0, 1]

- **Definition:** Inverse of structural complexity
- **Method:** Custom tree complexity measure
- **Interpretation:**
  - `1.0` = Simplest possible
  - `0.5-0.8` = Moderate complexity
  - `< 0.5` = Very complex
- **Use Case:** Favors understandable models

#### 4. **Generalization** ∈ [0, 1]

- **Definition:** Ability to handle unseen behavior
- **Method:** Log splitting and cross-validation
- **Interpretation:**
  - `1.0` = Excellent generalization
  - `0.6-0.8` = Good
  - `< 0.6` = May overfit to training log
- **Use Case:** Ensures model robustness

---

### Advanced Metrics (Computed Periodically)

#### 5. **F-Score (F₁)** ∈ [0, 1]

- **Definition:** Harmonic mean of fitness and precision
- **Formula:** `F₁ = 2 × (fitness × precision) / (fitness + precision)`
- **Interpretation:**
  - `> 0.9` = Excellent balance
  - `0.7-0.9` = Good balance
  - `< 0.7` = Poor balance
- **Use Case:** Overall quality indicator

#### 6. **Behavioral Appropriateness** ∈ [0, 1]

- **Definition:** Geometric mean of fitness and precision
- **Formula:** `√(fitness × precision)`
- **Interpretation:**
  - Penalizes both underfitting and overfitting
  - More sensitive to imbalances than F-score
- **Use Case:** Balanced model quality

#### 7. **Structural Appropriateness** ∈ [0, 1]

- **Definition:** Quality of model structure
- **Considers:**
  - Operator balance
  - Tree depth balance
  - Activity distribution
- **Interpretation:**
  - `> 0.8` = Well-structured
  - `0.5-0.8` = Acceptable structure
  - `< 0.5` = Poorly structured
- **Use Case:** Model maintainability

#### 8. **Alignment Cost** ∈ [0, 1]

- **Definition:** Normalized cost to align log with model
- **Method:** PM4Py alignment algorithm
- **Interpretation:**
  - `0.0` = Perfect alignment
  - `< 0.2` = Good conformance
  - `> 0.5` = Poor conformance
- **Use Case:** Fine-grained conformance analysis

---

## 🎭 Pareto Front Quality Metrics

### Diversity Metrics

#### 1. **Spacing**

- **Definition:** Uniformity of solution distribution
- **Formula:** Standard deviation of nearest neighbor distances
- **Interpretation:**
  - `Lower is better` (0 = perfectly uniform)
  - High spacing = solutions clustered
- **Use Case:** Ensures even coverage

#### 2. **Spread**

- **Definition:** Extent of Pareto front in objective space
- **Formula:** Average range across objectives
- **Interpretation:**
  - `Higher is better`
  - Measures how well front spans objectives
- **Use Case:** Coverage of trade-off space

#### 3. **Coverage**

- **Definition:** Distribution quality
- **Formula:** Inverse of coefficient of variation
- **Interpretation:**
  - `1.0` = Perfectly covered
  - `< 0.5` = Sparse coverage
- **Use Case:** Solution distribution quality

#### 4. **Uniformity**

- **Definition:** Inverse of spacing
- **Interpretation:**
  - `Higher is better`
  - `1.0` = Perfectly uniform
- **Use Case:** Alternative to spacing

---

### Dominance Metrics

#### 1. **Dominance Count**

- **Definition:** Number of solutions each solution dominates
- **Range:** [0, n-1] where n = population size
- **Use Case:** Solution strength ranking

#### 2. **Dominated Count**

- **Definition:** Number of solutions that dominate each solution
- **Range:** [0, n-1]
- **Use Case:** Identify dominated solutions

#### 3. **Dominance Strength**

- **Definition:** Average objective improvement over dominated solutions
- **Interpretation:**
  - `Higher is better`
  - Measures quality of dominance
- **Use Case:** Weighted solution ranking

#### 4. **Pareto Rank**

- **Definition:** Layer in Pareto front hierarchy
- **Values:**
  - `0` = Pareto optimal (first front)
  - `1` = Second front
  - `2+` = Lower quality
- **Method:** Fast non-dominated sorting
- **Use Case:** Hierarchical solution classification

---

### Entropic Metrics

#### 1. **Solution Entropy**

- **Definition:** Diversity of solutions in objective space
- **Method:** Histogram-based entropy calculation
- **Interpretation:**
  - `Higher is better`
  - High entropy = diverse solutions
  - Low entropy = similar solutions
- **Use Case:** Exploration quality

#### 2. **Objective Entropy**

- **Definition:** Entropy for each objective separately
- **Returns:** Per-objective and mean entropy
- **Use Case:** Identify under-explored objectives

#### 3. **Entropic Relevance**

- **Definition:** Alignment with preference vectors
- **Method:** Information gain from preferences
- **Interpretation:**
  - `1.0` = Perfect alignment
  - `< 0.5` = Poor alignment
- **Use Case:** Preference-guided search quality

---

## 📈 Comprehensive Quality Metrics

### Hypervolume Indicator

- **Definition:** Volume dominated by Pareto front
- **Reference Point:** [10, 10, 10, 10] (worst case)
- **Interpretation:**
  - `Higher is better`
  - Combines convergence and diversity
- **Use Case:** Overall Pareto front quality

---

## 🎨 Visualizations

### 1. **3D Pareto Front**

- **Shows:** First 3 objectives (Fitness, Precision, Simplicity)
- **Colors:** Distance from ideal point
- **Use Case:** Spatial distribution of solutions

### 2. **Parallel Coordinates Plot**

- **Shows:** All 4 objectives simultaneously
- **Colors:** Average solution quality
- **Use Case:** Multi-dimensional trade-offs

### 3. **Process Quality Radar Chart**

- **Shows:** All 6 quality metrics
- **Shape:**
  - Regular hexagon = balanced quality
  - Irregular = imbalanced
- **Use Case:** Quick quality assessment

### 4. **Diversity Evolution Curves**

- **Plots:**
  - Spacing over time
  - Spread over time
  - Coverage over time
  - Uniformity over time
- **Use Case:** Training progress monitoring

### 5. **Entropic Metrics Evolution**

- **Plots:**
  - Entropic relevance
  - Solution entropy
- **Use Case:** Exploration effectiveness

### 6. **Hypervolume Curve**

- **Shows:** Hypervolume over training
- **Includes:**
  - Raw values
  - Moving average
  - Best value annotation
- **Use Case:** Convergence monitoring

### 7. **Dominance Heatmap**

- **Shows:** Which solutions dominate which
- **Colors:**
  - Green = dominates
  - Red = dominated
- **Use Case:** Solution relationship analysis

### 8. **Dominance Strength Distribution**

- **Plots:**
  - Violin plot by Pareto rank
  - Histogram of strengths
- **Use Case:** Solution quality distribution

---

## 🔄 When Metrics Are Computed

### Every Evaluation (every `eval_interval` iterations):

- ✅ Fitness, Precision, Simplicity, Generalization
- ✅ Hypervolume
- ✅ Pareto size

### Every 3rd Evaluation (every `3 × eval_interval` iterations):

- ✅ F-Score
- ✅ Behavioral Appropriateness
- ✅ Structural Appropriateness
- ✅ Diversity metrics (spacing, spread, coverage)
- ✅ Dominance metrics
- ✅ Entropic metrics
- ✅ **All visualizations**

This balances computational cost with comprehensive monitoring.

---

## 📊 W&B Dashboard Organization

### Tabs and Panels

#### 1. **Training Metrics**

- `train/tb_loss` - Trajectory balance loss
- `train/log_z_mean` - Partition function estimate
- `train/learning_rate` - Current learning rate

#### 2. **Evaluation Metrics**

- `eval/hypervolume` - Hypervolume indicator
- `eval/pareto_size` - Number of Pareto solutions
- `eval/mean_fitness` - Average fitness
- `eval/mean_precision` - Average precision
- `eval/mean_simplicity` - Average simplicity
- `eval/mean_generalization` - Average generalization

#### 3. **Advanced Metrics**

- `advanced/mean_f_score` - F-Score
- `advanced/mean_behavioral_appropriateness` - Behavioral quality
- `advanced/mean_structural_appropriateness` - Structural quality
- `advanced/pareto_spacing` - Solution spacing
- `advanced/pareto_spread` - Front spread
- `advanced/pareto_coverage` - Distribution coverage
- `advanced/pareto_uniformity` - Distribution uniformity
- `advanced/quality_solution_entropy` - Diversity entropy
- `advanced/quality_mean_entropic_relevance` - Preference alignment

#### 4. **Visualizations**

- `viz/pareto_front_3d` - 3D scatter plot
- `viz/quality_radar` - Radar chart
- `viz/parallel_coordinates` - Parallel coordinates
- `viz/diversity_curves` - Evolution curves
- `viz/hypervolume_curve` - Convergence curve

---

## 🎯 Interpretation Guidelines

### Ideal Process Discovery Model

```
Fitness:                    > 0.9
Precision:                  > 0.85
Simplicity:                 > 0.6
Generalization:             > 0.7
F-Score:                    > 0.87
Behavioral Appropriateness: > 0.87
Structural Appropriateness: > 0.7
```

### Ideal Pareto Front

```
Hypervolume:       > 5000 (depends on scale)
Pareto Size:       20-100 solutions
Spacing:           < 0.5
Spread:            > 0.5
Coverage:          > 0.8
Solution Entropy:  > 2.0
```

---

## 📚 References

1. **Process Mining Metrics:**

   - Buijs, J. C. A. M., van Dongen, B. F., & van der Aalst, W. M. P. (2012). "On the Role of Fitness, Precision, Generalization and Simplicity in Process Discovery."

2. **Pareto Front Quality:**

   - Zitzler, E., Deb, K., & Thiele, L. (2000). "Comparison of Multiobjective Evolutionary Algorithms: Empirical Results."
   - Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). "A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II."

3. **Conformance Checking:**

   - Adriansyah, A. (2014). "Aligning Observed and Modeled Behavior." PhD Thesis, TU Eindhoven.

4. **Diversity Metrics:**
   - Schütze, O., Esquivel, X., Lara, A., & Coello, C. A. C. (2012). "Using the Averaged Hausdorff Distance as a Performance Measure in Evolutionary Multiobjective Optimization."

---

## 🚀 Usage Example

```python
# Enable advanced metrics and visualizations
model.train(
    n_iterations=1000,
    eval_interval=100,  # Evaluate every 100 iterations
    use_wandb=True,
    # Advanced metrics computed every 300 iterations (3 × 100)
)

# Access metrics
metrics = model.evaluate(include_advanced=True)

# Check specific metrics
print(f"F-Score: {metrics['mean_f_score']}")
print(f"Diversity: {metrics['pareto_spacing']}")
print(f"Entropy: {metrics['quality_solution_entropy']}")
```

---

**Your experiments now track over 25 different metrics and generate 8+ types of visualizations automatically!** 🎉
