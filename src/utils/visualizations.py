"""
Advanced Visualizations for Process Mining and Pareto Analysis.

Implements comprehensive visualizations:
1. Pareto Front Evolution
2. Diversity Curves
3. Dominance Heatmaps
4. Entropic Relevance Plots
5. Multi-objective Trade-off Analysis
6. Process Quality Radar Charts
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from typing import List, Dict, Tuple, Optional
from scipy.interpolate import griddata
import wandb


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['figure.figsize'] = (10, 6)


def plot_pareto_front_2d(pareto_fronts: List[np.ndarray], 
                        labels: List[str],
                        objective_names: Tuple[str, str] = ("Objective 1", "Objective 2"),
                        title: str = "Pareto Front Evolution") -> plt.Figure:
    """
    Plot 2D Pareto fronts (for visualization, we project to 2D).
    
    Args:
        pareto_fronts: List of Pareto fronts at different iterations
        labels: Labels for each front
        objective_names: Names of the two objectives to plot
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Color gradient from early to late
    colors = plt.cm.viridis(np.linspace(0, 1, len(pareto_fronts)))
    
    for i, (front, label) in enumerate(zip(pareto_fronts, labels)):
        if len(front) > 0:
            # Plot first two objectives
            ax.scatter(front[:, 0], front[:, 1], 
                      c=[colors[i]], alpha=0.6, s=50, 
                      label=label, edgecolors='black', linewidth=0.5)
    
    ax.set_xlabel(objective_names[0], fontsize=12)
    ax.set_ylabel(objective_names[1], fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_pareto_front_3d(pareto_front: np.ndarray,
                        objective_names: Tuple[str, str, str] = ("Fitness", "Precision", "Simplicity"),
                        title: str = "3D Pareto Front") -> plt.Figure:
    """
    Plot 3D Pareto front visualization.
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    if len(pareto_front) > 0 and pareto_front.shape[1] >= 3:
        # Color by distance from ideal point
        ideal = np.max(pareto_front[:, :3], axis=0)
        distances = np.linalg.norm(pareto_front[:, :3] - ideal, axis=1)
        
        scatter = ax.scatter(pareto_front[:, 0], 
                           pareto_front[:, 1], 
                           pareto_front[:, 2],
                           c=distances, cmap='coolwarm', 
                           s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
        
        ax.set_xlabel(objective_names[0], fontsize=11)
        ax.set_ylabel(objective_names[1], fontsize=11)
        ax.set_zlabel(objective_names[2], fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        cbar = fig.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
        cbar.set_label('Distance from Ideal', fontsize=10)
    
    plt.tight_layout()
    return fig


def plot_diversity_curves(diversity_history: Dict[str, List[float]],
                         title: str = "Pareto Front Diversity Evolution") -> plt.Figure:
    """
    Plot evolution of diversity metrics over training.
    
    Args:
        diversity_history: Dictionary with metric name -> list of values
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    metrics = ['spacing', 'spread', 'coverage', 'uniformity']
    
    for idx, metric in enumerate(metrics):
        if metric in diversity_history and len(diversity_history[metric]) > 0:
            values = diversity_history[metric]
            iterations = list(range(len(values)))
            
            axes[idx].plot(iterations, values, linewidth=2, color='steelblue')
            axes[idx].fill_between(iterations, values, alpha=0.3, color='steelblue')
            axes[idx].set_xlabel('Iteration', fontsize=11)
            axes[idx].set_ylabel(metric.capitalize(), fontsize=11)
            axes[idx].set_title(f'{metric.capitalize()} Over Time', fontsize=12, fontweight='bold')
            axes[idx].grid(True, alpha=0.3)
            
            # Add trend line
            if len(values) > 1:
                z = np.polyfit(iterations, values, 1)
                p = np.poly1d(z)
                axes[idx].plot(iterations, p(iterations), "r--", alpha=0.5, linewidth=1.5, 
                             label=f'Trend: {z[0]:.4f}x + {z[1]:.4f}')
                axes[idx].legend(fontsize=9)
    
    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.00)
    plt.tight_layout()
    return fig


def plot_dominance_heatmap(dominance_matrix: np.ndarray,
                          title: str = "Solution Dominance Heatmap") -> plt.Figure:
    """
    Plot heatmap showing which solutions dominate which.
    
    Args:
        dominance_matrix: Binary matrix where [i,j]=1 means i dominates j
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    im = ax.imshow(dominance_matrix, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    
    ax.set_xlabel('Solution Index', fontsize=12)
    ax.set_ylabel('Solution Index', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Dominates', fontsize=11)
    
    plt.tight_layout()
    return fig


def plot_entropic_relevance(entropic_relevance_history: List[float],
                           solution_entropy_history: List[float],
                           title: str = "Entropic Metrics Evolution") -> plt.Figure:
    """
    Plot evolution of entropic metrics.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    iterations = list(range(len(entropic_relevance_history)))
    
    # Entropic Relevance
    if len(entropic_relevance_history) > 0:
        ax1.plot(iterations, entropic_relevance_history, linewidth=2.5, 
                color='darkorange', marker='o', markersize=4, markevery=max(1, len(iterations)//20))
        ax1.fill_between(iterations, entropic_relevance_history, alpha=0.3, color='darkorange')
        ax1.set_xlabel('Iteration', fontsize=11)
        ax1.set_ylabel('Entropic Relevance', fontsize=11)
        ax1.set_title('Entropic Relevance\n(Alignment with Preferences)', 
                     fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
    
    # Solution Entropy
    if len(solution_entropy_history) > 0:
        ax2.plot(iterations, solution_entropy_history, linewidth=2.5, 
                color='mediumseagreen', marker='s', markersize=4, markevery=max(1, len(iterations)//20))
        ax2.fill_between(iterations, solution_entropy_history, alpha=0.3, color='mediumseagreen')
        ax2.set_xlabel('Iteration', fontsize=11)
        ax2.set_ylabel('Solution Entropy', fontsize=11)
        ax2.set_title('Solution Entropy\n(Diversity in Objective Space)', 
                     fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


def plot_objective_parallel_coordinates(pareto_front: np.ndarray,
                                       objective_names: List[str],
                                       title: str = "Parallel Coordinates Plot") -> plt.Figure:
    """
    Plot parallel coordinates for multi-objective solutions.
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    n_objectives = pareto_front.shape[1]
    n_solutions = pareto_front.shape[0]
    
    # Normalize objectives to [0, 1]
    normalized = np.zeros_like(pareto_front)
    for i in range(n_objectives):
        obj_min = np.min(pareto_front[:, i])
        obj_max = np.max(pareto_front[:, i])
        if obj_max > obj_min:
            normalized[:, i] = (pareto_front[:, i] - obj_min) / (obj_max - obj_min)
        else:
            normalized[:, i] = 0.5
    
    # Color by solution quality (average objective value)
    quality = np.mean(normalized, axis=1)
    colors = plt.cm.viridis(quality)
    
    # Plot lines
    x = np.arange(n_objectives)
    for i in range(min(n_solutions, 200)):  # Limit to 200 for clarity
        ax.plot(x, normalized[i], color=colors[i], alpha=0.3, linewidth=1.5)
    
    ax.set_xticks(x)
    ax.set_xticklabels(objective_names, rotation=45, ha='right')
    ax.set_ylabel('Normalized Value', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap='viridis', 
                               norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label('Average Quality', fontsize=11)
    
    plt.tight_layout()
    return fig


def plot_process_quality_radar(metrics: Dict[str, float],
                               title: str = "Process Discovery Quality") -> plt.Figure:
    """
    Plot radar chart showing all process quality metrics.
    """
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    
    # Standard metrics
    categories = ['Fitness', 'Precision', 'Simplicity', 'Generalization', 
                 'F-Score', 'Behavioral\nAppropriateness']
    
    values = [
        metrics.get('fitness', 0),
        metrics.get('precision', 0),
        metrics.get('simplicity', 0),
        metrics.get('generalization', 0),
        metrics.get('f_score', 0),
        metrics.get('behavioral_appropriateness', 0)
    ]
    
    # Number of variables
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values += values[:1]  # Complete the circle
    angles += angles[:1]
    
    # Plot
    ax.plot(angles, values, 'o-', linewidth=2.5, color='steelblue', markersize=8)
    ax.fill(angles, values, alpha=0.25, color='steelblue')
    
    # Fix axis to go from 0 to 1
    ax.set_ylim(0, 1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Add grid circles
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
    ax.grid(True)
    
    plt.tight_layout()
    return fig


def plot_hypervolume_curve(hypervolume_history: List[float],
                          reference_points: Optional[List[float]] = None,
                          title: str = "Hypervolume Evolution") -> plt.Figure:
    """
    Plot hypervolume indicator over training with confidence bounds.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    iterations = list(range(len(hypervolume_history)))
    
    # Main curve
    ax.plot(iterations, hypervolume_history, linewidth=2.5, 
           color='darkblue', label='Hypervolume', marker='o', 
           markersize=5, markevery=max(1, len(iterations)//20))
    
    # Fill area
    ax.fill_between(iterations, hypervolume_history, alpha=0.3, color='skyblue')
    
    # Add moving average
    if len(hypervolume_history) > 10:
        window = min(10, len(hypervolume_history) // 5)
        moving_avg = np.convolve(hypervolume_history, 
                                np.ones(window)/window, mode='valid')
        avg_iterations = list(range(window-1, len(hypervolume_history)))
        ax.plot(avg_iterations, moving_avg, '--', linewidth=2, 
               color='red', alpha=0.7, label=f'Moving Avg (window={window})')
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Hypervolume', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    # Add annotations for best value
    if len(hypervolume_history) > 0:
        best_idx = np.argmax(hypervolume_history)
        best_val = hypervolume_history[best_idx]
        ax.annotate(f'Best: {best_val:.2f}', 
                   xy=(best_idx, best_val),
                   xytext=(10, 10), textcoords='offset points',
                   fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    plt.tight_layout()
    return fig


def plot_dominance_strength(dominance_strength: np.ndarray,
                           pareto_ranks: np.ndarray,
                           title: str = "Dominance Strength by Rank") -> plt.Figure:
    """
    Plot dominance strength distribution by Pareto rank.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Violin plot by rank
    unique_ranks = np.unique(pareto_ranks)
    data_by_rank = [dominance_strength[pareto_ranks == rank] for rank in unique_ranks]
    
    parts = ax1.violinplot(data_by_rank, positions=unique_ranks, 
                          showmeans=True, showextrema=True)
    
    for pc in parts['bodies']:
        pc.set_facecolor('steelblue')
        pc.set_alpha(0.7)
    
    ax1.set_xlabel('Pareto Rank', fontsize=12)
    ax1.set_ylabel('Dominance Strength', fontsize=12)
    ax1.set_title('Dominance Strength by Pareto Rank', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Histogram of dominance strength
    ax2.hist(dominance_strength, bins=30, color='teal', alpha=0.7, edgecolor='black')
    ax2.axvline(np.mean(dominance_strength), color='red', linestyle='--', 
               linewidth=2, label=f'Mean: {np.mean(dominance_strength):.3f}')
    ax2.set_xlabel('Dominance Strength', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Dominance Strength Distribution', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


def create_comprehensive_dashboard(pareto_front: np.ndarray,
                                  all_objectives: np.ndarray,
                                  metrics: Dict[str, float],
                                  diversity_history: Dict[str, List[float]],
                                  objective_names: List[str]) -> List[plt.Figure]:
    """
    Create a comprehensive dashboard with all visualizations.
    
    Returns:
        List of matplotlib figures for logging to W&B
    """
    figures = []
    
    # 1. 3D Pareto Front
    if pareto_front.shape[1] >= 3:
        fig = plot_pareto_front_3d(pareto_front, 
                                   objective_names=tuple(objective_names[:3]))
        figures.append(('pareto_front_3d', fig))
    
    # 2. Parallel Coordinates
    fig = plot_objective_parallel_coordinates(pareto_front, objective_names)
    figures.append(('parallel_coordinates', fig))
    
    # 3. Process Quality Radar
    fig = plot_process_quality_radar(metrics)
    figures.append(('process_quality_radar', fig))
    
    # 4. Diversity Curves
    if diversity_history and any(len(v) > 0 for v in diversity_history.values()):
        fig = plot_diversity_curves(diversity_history)
        figures.append(('diversity_curves', fig))
    
    # 5. Hypervolume Curve
    if 'hypervolume_history' in diversity_history:
        fig = plot_hypervolume_curve(diversity_history['hypervolume_history'])
        figures.append(('hypervolume_curve', fig))
    
    return figures


def log_figures_to_wandb(figures: List[Tuple[str, plt.Figure]], step: int):
    """
    Log all figures to Weights & Biases.
    
    Args:
        figures: List of (name, figure) tuples
        step: Current training step
    """
    log_dict = {}
    
    for name, fig in figures:
        log_dict[f'visualizations/{name}'] = wandb.Image(fig)
        plt.close(fig)  # Close to free memory
    
    if log_dict:
        wandb.log(log_dict, step=step)

