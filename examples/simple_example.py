"""
Simple example demonstrating ParetoGFlow usage.

This script shows how to:
1. Create a simple synthetic log
2. Train ParetoGFlow
3. Evaluate and visualize results
"""

import pm4py
from pm4py.objects.log.obj import EventLog, Trace, Event
import torch
import numpy as np

from src.env.process_tree import ProcessTreeEnv
from src.pareto_gflow import ParetoGFlow


def create_simple_synthetic_log(n_traces: int = 50) -> EventLog:
    """
    Create a simple synthetic event log for demonstration.
    
    Process: Start -> (A -> B -> C) XOR (A -> D -> C) -> End
    """
    log = EventLog()
    
    for i in range(n_traces):
        trace = Trace()
        trace.attributes['concept:name'] = f'case_{i}'
        
        # Start
        event = Event()
        event['concept:name'] = 'Start'
        event['time:timestamp'] = f'2024-01-01 00:00:00'
        trace.append(event)
        
        # A (common)
        event = Event()
        event['concept:name'] = 'A'
        event['time:timestamp'] = f'2024-01-01 00:01:00'
        trace.append(event)
        
        # Choice: either B or D
        if np.random.random() < 0.5:
            # Path 1: B
            event = Event()
            event['concept:name'] = 'B'
            event['time:timestamp'] = f'2024-01-01 00:02:00'
            trace.append(event)
        else:
            # Path 2: D
            event = Event()
            event['concept:name'] = 'D'
            event['time:timestamp'] = f'2024-01-01 00:02:00'
            trace.append(event)
        
        # C (common)
        event = Event()
        event['concept:name'] = 'C'
        event['time:timestamp'] = f'2024-01-01 00:03:00'
        trace.append(event)
        
        # End
        event = Event()
        event['concept:name'] = 'End'
        event['time:timestamp'] = f'2024-01-01 00:04:00'
        trace.append(event)
        
        log.append(trace)
    
    return log


def main():
    print("="*60)
    print("ParetoGFlow Simple Example")
    print("="*60)
    
    # 1. Create synthetic log
    print("\n1. Creating synthetic log...")
    log = create_simple_synthetic_log(n_traces=50)
    print(f"   Created log with {len(log)} traces")
    
    # Extract activities
    activities = set()
    for trace in log:
        for event in trace:
            activities.add(event['concept:name'])
    
    print(f"   Activities: {sorted(activities)}")
    
    # 2. Create environment
    print("\n2. Creating environment...")
    env = ProcessTreeEnv(activities=activities, max_tree_size=30)
    print(f"   Environment ready (state dim: {env.get_state_dim()})")
    
    # 3. Initialize ParetoGFlow
    print("\n3. Initializing ParetoGFlow...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   Using device: {device}")
    
    model = ParetoGFlow(
        env=env,
        n_objectives=4,
        n_preferences=10,  # Small for quick demo
        hidden_dim=128,    # Small for quick demo
        n_neighbors=2,
        learning_rate=1e-3,
        beta_min=0.1,
        beta_max=5.0,
        device=device
    )
    
    print("   Model initialized")
    print(f"   Preferences: {model.n_preferences}")
    
    # 4. Train
    print("\n4. Training ParetoGFlow...")
    print("   (This may take a few minutes)")
    
    model.train(
        log_data=log,
        n_iterations=200,  # Small for quick demo
        batch_size=16,
        eval_interval=50,
        save_path=None,
        verbose=True
    )
    
    # 5. Get Pareto front
    print("\n5. Extracting Pareto front...")
    trees, energies, metrics_list = model.get_pareto_front()
    
    print(f"\n   Found {len(trees)} solutions on Pareto front!")
    
    # 6. Display results
    print("\n6. Results:")
    print("="*60)
    
    for i, (tree, energy, metrics) in enumerate(zip(trees, energies, metrics_list)):
        print(f"\nSolution {i+1}:")
        print(f"  Fitness:        {metrics['fitness']:.3f}")
        print(f"  Precision:      {metrics['precision']:.3f}")
        print(f"  Simplicity:     {metrics['simplicity']:.3f}")
        print(f"  Generalization: {metrics['generalization']:.3f}")
        print(f"  Tree size:      {tree.get_tree_size()} nodes")
        print(f"  Tree structure: {tree.to_string()}")
    
    # 7. Evaluation metrics
    print("\n7. Evaluation Metrics:")
    print("="*60)
    
    eval_metrics = model.evaluate()
    print(f"Hypervolume:          {eval_metrics['hypervolume']:.4f}")
    print(f"Pareto Front Size:    {eval_metrics['pareto_size']}")
    print(f"Mean Fitness:         {eval_metrics['mean_fitness']:.3f}")
    print(f"Mean Precision:       {eval_metrics['mean_precision']:.3f}")
    print(f"Mean Simplicity:      {eval_metrics['mean_simplicity']:.3f}")
    print(f"Mean Generalization:  {eval_metrics['mean_generalization']:.3f}")
    
    # 8. Compare with baseline
    print("\n8. Baseline Comparison (Inductive Miner):")
    print("="*60)
    
    from baselines.inductive_miner import InductiveMiner
    
    im = InductiveMiner(variant='IM')
    im_state, im_metrics, im_energy = im.discover_and_evaluate(log)
    
    print(f"IM Fitness:        {im_metrics['fitness']:.3f}")
    print(f"IM Precision:      {im_metrics['precision']:.3f}")
    print(f"IM Simplicity:     {im_metrics['simplicity']:.3f}")
    print(f"IM Generalization: {im_metrics['generalization']:.3f}")
    print(f"IM Tree size:      {im_state.get_tree_size()} nodes")
    print(f"IM Tree structure: {im_state.to_string()}")
    
    print("\n" + "="*60)
    print("Example completed successfully!")
    print("="*60)


if __name__ == '__main__':
    main()

