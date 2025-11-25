"""
Evaluation script for ParetoGFlow.

Load a trained model and evaluate it on a test log.
"""

import argparse
import torch
import numpy as np
import pm4py
from pathlib import Path
import json
import matplotlib.pyplot as plt
from typing import List, Dict

from src.env.process_tree import ProcessTreeEnv, ProcessTreeState
from src.pareto_gflow import ParetoGFlow
from src.utils.pareto import calculate_hypervolume


def load_event_log(log_path: str):
    """Load event log from file."""
    log_path = Path(log_path)
    
    if log_path.suffix == '.xes':
        log = pm4py.read_xes(str(log_path))
    elif log_path.suffix == '.csv':
        import pandas as pd
        df = pd.read_csv(log_path)
        log = pm4py.convert_to_event_log(df)
    else:
        raise ValueError(f"Unsupported log format: {log_path.suffix}")
    
    return log


def extract_activities(log) -> set:
    """Extract unique activities from log."""
    activities = set()
    for trace in log:
        for event in trace:
            activities.add(event['concept:name'])
    return activities


def plot_pareto_front_2d(
    energies: np.ndarray,
    metrics_list: List[Dict],
    save_path: str,
    obj1: str = 'fitness',
    obj2: str = 'precision'
):
    """
    Plot 2D projection of Pareto front.
    
    Args:
        energies: (n_solutions, n_objectives)
        metrics_list: List of metric dictionaries
        save_path: Path to save plot
        obj1: First objective to plot
        obj2: Second objective to plot
    """
    obj_names = ['fitness', 'precision', 'simplicity', 'generalization']
    idx1 = obj_names.index(obj1)
    idx2 = obj_names.index(obj2)
    
    # Extract metrics (not energies)
    vals1 = [m[obj1] for m in metrics_list]
    vals2 = [m[obj2] for m in metrics_list]
    
    plt.figure(figsize=(10, 8))
    plt.scatter(vals1, vals2, s=100, alpha=0.6, c='blue', edgecolors='black')
    
    plt.xlabel(obj1.capitalize(), fontsize=14)
    plt.ylabel(obj2.capitalize(), fontsize=14)
    plt.title(f'Pareto Front: {obj1.capitalize()} vs {obj2.capitalize()}', fontsize=16)
    plt.grid(True, alpha=0.3)
    
    plt.xlim([0, 1.05])
    plt.ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {save_path}")
    plt.close()


def plot_all_objectives(
    metrics_list: List[Dict],
    save_path: str
):
    """
    Plot all objectives as bar chart.
    """
    obj_names = ['fitness', 'precision', 'simplicity', 'generalization']
    
    # Calculate statistics
    means = [np.mean([m[obj] for m in metrics_list]) for obj in obj_names]
    stds = [np.std([m[obj] for m in metrics_list]) for obj in obj_names]
    
    plt.figure(figsize=(12, 6))
    x = np.arange(len(obj_names))
    plt.bar(x, means, yerr=stds, capsize=5, alpha=0.7, color='skyblue', edgecolor='black')
    
    plt.xlabel('Objective', fontsize=14)
    plt.ylabel('Value', fontsize=14)
    plt.title('Mean Objective Values on Pareto Front', fontsize=16)
    plt.xticks(x, [o.capitalize() for o in obj_names])
    plt.ylim([0, 1.1])
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {save_path}")
    plt.close()


def export_pareto_trees(
    trees: List[ProcessTreeState],
    output_dir: Path
):
    """
    Export Pareto front trees to text files.
    """
    trees_dir = output_dir / 'pareto_trees'
    trees_dir.mkdir(exist_ok=True)
    
    for i, tree in enumerate(trees):
        tree_path = trees_dir / f'tree_{i+1}.txt'
        with open(tree_path, 'w') as f:
            f.write(tree.to_string())
    
    print(f"Exported {len(trees)} trees to {trees_dir}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate ParetoGFlow')
    
    # Model arguments
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--log_path', type=str, required=True,
                        help='Path to test event log')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save results')
    
    # Evaluation arguments
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Number of solutions to sample')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Sampling temperature')
    
    # Visualization arguments
    parser.add_argument('--plot', action='store_true',
                        help='Generate plots')
    parser.add_argument('--export_trees', action='store_true',
                        help='Export discovered trees')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Device
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Load log
    print(f"Loading event log from {args.log_path}...")
    log = load_event_log(args.log_path)
    activities = extract_activities(log)
    print(f"Loaded log with {len(log)} traces and {len(activities)} activities")
    
    # Load model configuration
    model_path = Path(args.model_path)
    config_path = model_path.parent / 'config.json'
    
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
        print("Loaded model configuration")
    else:
        print("Warning: No config file found, using default parameters")
        config = {
            'max_tree_size': 50,
            'n_objectives': 4,
            'n_preferences': 20,
            'hidden_dim': 256,
            'n_neighbors': 3,
            'beta_min': 0.1,
            'beta_max': 10.0
        }
    
    # Create environment
    print("Creating environment...")
    env = ProcessTreeEnv(
        activities=activities,
        max_tree_size=config.get('max_tree_size', 50)
    )
    
    # Create and load model
    print("Loading model...")
    model = ParetoGFlow(
        env=env,
        n_objectives=config.get('n_objectives', 4),
        n_preferences=config.get('n_preferences', 20),
        hidden_dim=config.get('hidden_dim', 256),
        n_neighbors=config.get('n_neighbors', 3),
        learning_rate=config.get('learning_rate', 1e-3),
        beta_min=config.get('beta_min', 0.1),
        beta_max=config.get('beta_max', 10.0),
        device=device
    )
    
    model.load(str(model_path))
    print("Model loaded successfully")
    
    # Sample solutions
    print(f"\nSampling {args.n_samples} solutions...")
    solutions = model.sample_diverse_solutions(
        log_data=log,
        n_samples=args.n_samples,
        temperature=args.temperature
    )
    
    print(f"Sampled {len(solutions)} valid solutions")
    
    # Get Pareto front
    print("\nExtracting Pareto front...")
    trees, energies, metrics_list = model.get_pareto_front()
    
    print(f"Pareto front size: {len(trees)}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Compute metrics
    print("\nComputing metrics...")
    eval_metrics = model.evaluate()
    
    print(f"Hypervolume: {eval_metrics['hypervolume']:.4f}")
    print(f"Mean Fitness: {eval_metrics['mean_fitness']:.4f}")
    print(f"Mean Precision: {eval_metrics['mean_precision']:.4f}")
    print(f"Mean Simplicity: {eval_metrics['mean_simplicity']:.4f}")
    print(f"Mean Generalization: {eval_metrics['mean_generalization']:.4f}")
    
    # Save metrics
    metrics_path = output_dir / 'evaluation_metrics.json'
    with open(metrics_path, 'w') as f:
        # Convert numpy types to native Python types
        eval_metrics_serializable = {
            k: float(v) if isinstance(v, (np.floating, np.integer)) else v
            for k, v in eval_metrics.items()
        }
        json.dump(eval_metrics_serializable, f, indent=2)
    
    print(f"\nMetrics saved to {metrics_path}")
    
    # Save Pareto front details
    pareto_details = []
    for i, (tree, energy, metrics) in enumerate(zip(trees, energies, metrics_list)):
        pareto_details.append({
            'id': i + 1,
            'energy': energy.tolist(),
            'metrics': metrics,
            'tree_size': tree.get_tree_size(),
            'tree_string': tree.to_string()
        })
    
    pareto_path = output_dir / 'pareto_front.json'
    with open(pareto_path, 'w') as f:
        json.dump(pareto_details, f, indent=2)
    
    print(f"Pareto front details saved to {pareto_path}")
    
    # Generate plots
    if args.plot and len(trees) > 0:
        print("\nGenerating plots...")
        
        # 2D projections
        plot_pareto_front_2d(
            energies, metrics_list,
            str(output_dir / 'pareto_fitness_precision.png'),
            'fitness', 'precision'
        )
        
        plot_pareto_front_2d(
            energies, metrics_list,
            str(output_dir / 'pareto_fitness_simplicity.png'),
            'fitness', 'simplicity'
        )
        
        # All objectives
        plot_all_objectives(
            metrics_list,
            str(output_dir / 'objectives_summary.png')
        )
    
    # Export trees
    if args.export_trees and len(trees) > 0:
        print("\nExporting trees...")
        export_pareto_trees(trees, output_dir)
    
    print("\nEvaluation completed!")
    print(f"Results saved to {output_dir}")


if __name__ == '__main__':
    main()

