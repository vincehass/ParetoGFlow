"""
Metric Tracker for Process Mining Experiments.

Tracks comprehensive metrics over training including:
- Diversity metrics (spacing, spread, coverage)
- Entropic metrics (solution entropy, entropic relevance)
- Dominance metrics (strength, count, rank)
- Process discovery metrics (fitness, precision, F-score, etc.)
"""

import numpy as np
from typing import Dict, List, Optional
from collections import defaultdict
import json


class MetricTracker:
    """
    Comprehensive metric tracker for ParetoGFlow experiments.
    """
    
    def __init__(self):
        """Initialize metric tracker."""
        self.history = defaultdict(list)
        self.pareto_fronts = []  # Store Pareto fronts at different iterations
        self.iterations = []  # Track which iterations metrics were recorded
        
    def update(self, iteration: int, metrics: Dict[str, float]):
        """
        Update metrics for a given iteration.
        
        Args:
            iteration: Current iteration number
            metrics: Dictionary of metric name -> value
        """
        self.iterations.append(iteration)
        
        for key, value in metrics.items():
            self.history[key].append(value)
    
    def store_pareto_front(self, iteration: int, pareto_front: np.ndarray):
        """
        Store Pareto front at specific iteration for later analysis.
        
        Args:
            iteration: Current iteration
            pareto_front: Pareto front objectives array
        """
        self.pareto_fronts.append({
            'iteration': iteration,
            'front': pareto_front.copy()
        })
    
    def get_metric_history(self, metric_name: str) -> List[float]:
        """Get history of a specific metric."""
        return self.history.get(metric_name, [])
    
    def get_latest(self, metric_name: str) -> Optional[float]:
        """Get latest value of a metric."""
        history = self.get_metric_history(metric_name)
        return history[-1] if history else None
    
    def get_statistics(self, metric_name: str) -> Dict[str, float]:
        """
        Get statistics for a metric.
        
        Returns:
            Dictionary with mean, std, min, max, latest
        """
        history = self.get_metric_history(metric_name)
        
        if not history:
            return {
                'mean': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0,
                'latest': 0.0
            }
        
        return {
            'mean': float(np.mean(history)),
            'std': float(np.std(history)),
            'min': float(np.min(history)),
            'max': float(np.max(history)),
            'latest': float(history[-1])
        }
    
    def get_improvement(self, metric_name: str, window: int = 10) -> float:
        """
        Calculate improvement over last window iterations.
        
        Args:
            metric_name: Name of metric
            window: Number of iterations to consider
        
        Returns:
            Improvement rate (positive = improving)
        """
        history = self.get_metric_history(metric_name)
        
        if len(history) < 2:
            return 0.0
        
        # Get recent values
        recent = history[-min(window, len(history)):]
        
        if len(recent) < 2:
            return 0.0
        
        # Calculate linear trend
        x = np.arange(len(recent))
        y = np.array(recent)
        
        # Simple linear regression
        if len(x) > 1:
            slope = np.polyfit(x, y, 1)[0]
            return float(slope)
        
        return 0.0
    
    def get_all_metrics(self) -> Dict[str, List[float]]:
        """Get all tracked metrics."""
        return dict(self.history)
    
    def get_pareto_fronts_over_time(self) -> List[Dict]:
        """Get all stored Pareto fronts."""
        return self.pareto_fronts
    
    def compute_diversity_evolution(self) -> Dict[str, List[float]]:
        """
        Compute diversity metrics evolution across stored Pareto fronts.
        
        Returns:
            Dictionary with diversity metrics over time
        """
        from src.utils.advanced_metrics import calculate_pareto_diversity
        
        diversity_evolution = defaultdict(list)
        
        for entry in self.pareto_fronts:
            front = entry['front']
            
            if len(front) > 1:
                diversity = calculate_pareto_diversity(front)
                for key, value in diversity.items():
                    diversity_evolution[key].append(value)
            else:
                # Single point or empty
                for key in ['spacing', 'spread', 'coverage', 'uniformity']:
                    diversity_evolution[key].append(0.0)
                diversity_evolution['size'].append(len(front))
        
        return dict(diversity_evolution)
    
    def compute_entropic_evolution(self) -> Dict[str, List[float]]:
        """
        Compute entropic metrics evolution across stored Pareto fronts.
        
        Returns:
            Dictionary with entropic metrics over time
        """
        from src.utils.advanced_metrics import calculate_solution_entropy
        
        entropy_evolution = []
        
        for entry in self.pareto_fronts:
            front = entry['front']
            
            if len(front) > 1:
                entropy = calculate_solution_entropy(front)
                entropy_evolution.append(entropy)
            else:
                entropy_evolution.append(0.0)
        
        return {'solution_entropy': entropy_evolution}
    
    def save_to_file(self, filepath: str):
        """
        Save all metrics to a JSON file.
        
        Args:
            filepath: Path to save file
        """
        data = {
            'iterations': self.iterations,
            'metrics': {
                key: [float(v) for v in values]
                for key, values in self.history.items()
            },
            'statistics': {
                key: self.get_statistics(key)
                for key in self.history.keys()
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_from_file(self, filepath: str):
        """
        Load metrics from a JSON file.
        
        Args:
            filepath: Path to load from
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.iterations = data['iterations']
        self.history = defaultdict(list)
        
        for key, values in data['metrics'].items():
            self.history[key] = values
    
    def get_summary(self) -> Dict[str, Dict[str, float]]:
        """
        Get summary of all metrics.
        
        Returns:
            Dictionary with statistics for each metric
        """
        summary = {}
        
        for metric_name in self.history.keys():
            summary[metric_name] = self.get_statistics(metric_name)
        
        return summary
    
    def plot_all_metrics(self, save_path: Optional[str] = None):
        """
        Plot all tracked metrics.
        
        Args:
            save_path: Optional path to save figure
        """
        import matplotlib.pyplot as plt
        
        metrics = list(self.history.keys())
        n_metrics = len(metrics)
        
        if n_metrics == 0:
            return
        
        # Determine grid size
        n_cols = 3
        n_rows = (n_metrics + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        
        if n_rows == 1:
            axes = [axes]
        if n_cols == 1:
            axes = [[ax] for ax in axes]
        
        axes = [ax for row in axes for ax in row]  # Flatten
        
        for idx, metric_name in enumerate(metrics):
            ax = axes[idx]
            values = self.history[metric_name]
            iterations = self.iterations[:len(values)]
            
            ax.plot(iterations, values, linewidth=2)
            ax.set_xlabel('Iteration')
            ax.set_ylabel(metric_name)
            ax.set_title(f'{metric_name}')
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_metrics, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def reset(self):
        """Reset all tracked metrics."""
        self.history = defaultdict(list)
        self.pareto_fronts = []
        self.iterations = []

