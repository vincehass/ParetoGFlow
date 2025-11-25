"""
Training script for ParetoGFlow.

Train the GFlowNet agent on an event log to discover multi-objective process trees.
"""

import argparse
import torch
import numpy as np
import pm4py
from pathlib import Path
import json
import os
import wandb

from src.env.process_tree import ProcessTreeEnv
from src.pareto_gflow import ParetoGFlow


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
    
    print(f"Loaded log with {len(log)} traces")
    return log


def extract_activities(log) -> set:
    """Extract unique activities from log."""
    from pm4py.statistics.attributes.log import get as attr_get
    
    # Use PM4Py's built-in function to get all activity names
    activities_dict = attr_get.get_attribute_values(log, "concept:name")
    activities = set(activities_dict.keys())
    
    print(f"Found {len(activities)} unique activities")
    return activities


def main():
    parser = argparse.ArgumentParser(description='Train ParetoGFlow')
    
    # Data arguments
    parser.add_argument('--log_path', type=str, required=True,
                        help='Path to event log (.xes or .csv)')
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    
    # Model arguments
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='Hidden dimension for neural networks')
    parser.add_argument('--n_objectives', type=int, default=4,
                        help='Number of objectives')
    parser.add_argument('--n_preferences', type=int, default=20,
                        help='Number of preference vectors')
    parser.add_argument('--n_neighbors', type=int, default=3,
                        help='Number of neighbors for NPE')
    
    # Training arguments
    parser.add_argument('--n_iterations', type=int, default=1000,
                        help='Number of training iterations')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--beta_min', type=float, default=0.1,
                        help='Minimum filtering beta')
    parser.add_argument('--beta_max', type=float, default=10.0,
                        help='Maximum filtering beta')
    
    # Environment arguments
    parser.add_argument('--max_tree_size', type=int, default=50,
                        help='Maximum tree size')
    
    # Other arguments
    parser.add_argument('--eval_interval', type=int, default=100,
                        help='Evaluate every N iterations')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    
    # Weights & Biases arguments
    parser.add_argument('--use_wandb', action='store_true',
                        help='Use Weights & Biases for logging')
    parser.add_argument('--wandb_project', type=str, default='ParetoGFlow',
                        help='W&B project name')
    parser.add_argument('--wandb_entity', type=str, default='nadhirvincenthassen',
                        help='W&B entity/username')
    parser.add_argument('--wandb_name', type=str, default=None,
                        help='W&B run name')
    parser.add_argument('--wandb_tags', type=str, nargs='+', default=None,
                        help='W&B tags for the run')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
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
    
    # Create environment
    print("Creating environment...")
    env = ProcessTreeEnv(
        activities=activities,
        max_tree_size=args.max_tree_size
    )
    
    # Create ParetoGFlow
    print("Initializing ParetoGFlow...")
    model = ParetoGFlow(
        env=env,
        n_objectives=args.n_objectives,
        n_preferences=args.n_preferences,
        hidden_dim=args.hidden_dim,
        n_neighbors=args.n_neighbors,
        learning_rate=args.learning_rate,
        beta_min=args.beta_min,
        beta_max=args.beta_max,
        device=device,
        preference_sampling='structured'
    )
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    config = vars(args)
    config_path = output_dir / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Configuration saved to {config_path}")
    
    # Initialize Weights & Biases
    if args.use_wandb:
        wandb_name = args.wandb_name or f"train_{Path(args.log_path).stem}"
        
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=wandb_name,
            config=config,
            tags=args.wandb_tags or ['training'],
            dir=str(output_dir)
        )
        
        print(f"✓ Weights & Biases initialized")
        print(f"  Project: {args.wandb_project}")
        print(f"  Entity: {args.wandb_entity}")
        print(f"  Run: {wandb.run.name}")
        print(f"  URL: {wandb.run.url}")
    
    # Train
    print("\nStarting training...")
    print(f"Iterations: {args.n_iterations}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Preferences: {args.n_preferences}")
    print("-" * 60)
    
    save_path = output_dir / 'pareto_gflow.pt'
    
    model.train(
        log_data=log,
        n_iterations=args.n_iterations,
        batch_size=args.batch_size,
        eval_interval=args.eval_interval,
        save_path=str(save_path),
        verbose=True,
        use_wandb=args.use_wandb
    )
    
    print("\nTraining completed!")
    print(f"Model saved to {save_path}")
    
    # Final evaluation
    print("\nFinal evaluation...")
    eval_metrics = model.evaluate()
    
    print(f"Pareto Front Size: {eval_metrics['pareto_size']}")
    print(f"Hypervolume: {eval_metrics['hypervolume']:.4f}")
    print(f"Mean Fitness: {eval_metrics['mean_fitness']:.4f}")
    print(f"Mean Precision: {eval_metrics['mean_precision']:.4f}")
    print(f"Mean Simplicity: {eval_metrics['mean_simplicity']:.4f}")
    print(f"Mean Generalization: {eval_metrics['mean_generalization']:.4f}")
    
    # Save final metrics
    metrics_path = output_dir / 'final_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(eval_metrics, f, indent=2)
    
    print(f"\nMetrics saved to {metrics_path}")
    
    # Finish W&B run
    if args.use_wandb:
        # Log final artifacts
        wandb.log(eval_metrics)
        
        # Log model artifact
        if save_path.exists():
            artifact = wandb.Artifact(
                name=f"model_{Path(args.log_path).stem}",
                type="model",
                description=f"Trained ParetoGFlow model on {Path(args.log_path).stem}"
            )
            artifact.add_file(str(save_path))
            wandb.log_artifact(artifact)
        
        # Log Pareto front visualization
        trees, energies, metrics_list = model.get_pareto_front()
        if len(trees) > 0:
            import matplotlib.pyplot as plt
            
            # Create Pareto front plot
            fitness_vals = [m['fitness'] for m in metrics_list]
            precision_vals = [m['precision'] for m in metrics_list]
            
            plt.figure(figsize=(10, 8))
            plt.scatter(fitness_vals, precision_vals, s=100, alpha=0.6)
            plt.xlabel('Fitness')
            plt.ylabel('Precision')
            plt.title('Pareto Front')
            plt.grid(True, alpha=0.3)
            
            wandb.log({"pareto_front": wandb.Image(plt)})
            plt.close()
        
        wandb.finish()
        print("\n✓ Weights & Biases run completed")


if __name__ == '__main__':
    main()

