"""
Benchmark script for synthetic event logs.

Compares ParetoGFlow against baselines on synthetic data with known ground truth.
"""

import argparse
import torch
import numpy as np
import pm4py
from pathlib import Path
import json
import time
from typing import Dict, List

from src.env.process_tree import ProcessTreeEnv
from src.pareto_gflow import ParetoGFlow
from baselines.inductive_miner import InductiveMiner, run_inductive_miner_variants
from baselines.etm import EvolutionaryTreeMiner
from baselines.ccm import ConstructsCompetitionMiner, compare_ccm_variants
from baselines.differential_evo import DifferentialEvolution
from src.utils.pareto import calculate_hypervolume, get_pareto_front


def load_event_log(log_path: str):
    """Load event log."""
    log_path = Path(log_path)
    if log_path.suffix == '.xes':
        return pm4py.read_xes(str(log_path))
    elif log_path.suffix == '.csv':
        import pandas as pd
        df = pd.read_csv(log_path)
        return pm4py.convert_to_event_log(df)
    else:
        raise ValueError(f"Unsupported format: {log_path.suffix}")


def extract_activities(log) -> set:
    """Extract activities from log."""
    activities = set()
    for trace in log:
        for event in trace:
            activities.add(event['concept:name'])
    return activities


def benchmark_pareto_gflow(
    log,
    env: ProcessTreeEnv,
    n_iterations: int = 1000,
    device: torch.device = None
) -> Dict:
    """Run ParetoGFlow and return results."""
    print("\n" + "="*60)
    print("Running ParetoGFlow...")
    print("="*60)
    
    start_time = time.time()
    
    # Initialize model
    model = ParetoGFlow(
        env=env,
        n_objectives=4,
        n_preferences=20,
        hidden_dim=256,
        n_neighbors=3,
        learning_rate=1e-3,
        beta_min=0.1,
        beta_max=10.0,
        device=device,
        preference_sampling='structured'
    )
    
    # Train
    model.train(
        log_data=log,
        n_iterations=n_iterations,
        batch_size=32,
        eval_interval=200,
        save_path=None,
        verbose=True
    )
    
    # Get Pareto front
    trees, energies, metrics_list = model.get_pareto_front()
    
    training_time = time.time() - start_time
    
    # Calculate hypervolume
    reference_point = np.array([10.0] * 4)
    hv = calculate_hypervolume(energies, reference_point) if len(energies) > 0 else 0.0
    
    print(f"\nParetoGFlow Results:")
    print(f"  Pareto Front Size: {len(trees)}")
    print(f"  Hypervolume: {hv:.4f}")
    print(f"  Training Time: {training_time:.2f}s")
    
    return {
        'method': 'ParetoGFlow',
        'pareto_size': len(trees),
        'hypervolume': hv,
        'training_time': training_time,
        'trees': trees,
        'energies': energies,
        'metrics': metrics_list
    }


def benchmark_baselines(log, env: ProcessTreeEnv) -> List[Dict]:
    """Run all baseline methods."""
    results = []
    
    # 1. Inductive Miner variants
    print("\n" + "="*60)
    print("Running Inductive Miner Variants...")
    print("="*60)
    
    start_time = time.time()
    im_results = run_inductive_miner_variants(log)
    im_time = time.time() - start_time
    
    for variant, (state, metrics, energy) in im_results.items():
        results.append({
            'method': f'IM-{variant}',
            'pareto_size': 1,
            'hypervolume': 0.0,  # Single solution
            'training_time': im_time / len(im_results),
            'trees': [state],
            'energies': [energy],
            'metrics': [metrics]
        })
    
    # 2. CCM variants
    print("\n" + "="*60)
    print("Running Constructs Competition Miner...")
    print("="*60)
    
    start_time = time.time()
    ccm_results = compare_ccm_variants(log, env)
    ccm_time = time.time() - start_time
    
    for variant, (state, metrics, energy) in ccm_results.items():
        results.append({
            'method': f'CCM-{variant}',
            'pareto_size': 1,
            'hypervolume': 0.0,
            'training_time': ccm_time / len(ccm_results),
            'trees': [state],
            'energies': [energy],
            'metrics': [metrics]
        })
    
    # 3. ETM
    print("\n" + "="*60)
    print("Running Evolutionary Tree Miner...")
    print("="*60)
    
    start_time = time.time()
    etm = EvolutionaryTreeMiner(
        population_size=50,
        num_generations=100
    )
    etm_trees, etm_energies, etm_metrics = etm.discover_pareto_front(log, n_runs=5)
    etm_time = time.time() - start_time
    
    if len(etm_trees) > 0:
        reference_point = np.array([10.0] * 4)
        etm_hv = calculate_hypervolume(etm_energies, reference_point)
    else:
        etm_hv = 0.0
    
    results.append({
        'method': 'ETM',
        'pareto_size': len(etm_trees),
        'hypervolume': etm_hv,
        'training_time': etm_time,
        'trees': etm_trees,
        'energies': etm_energies,
        'metrics': etm_metrics
    })
    
    # 4. Differential Evolution
    print("\n" + "="*60)
    print("Running Differential Evolution...")
    print("="*60)
    
    start_time = time.time()
    de = DifferentialEvolution(
        env=env,
        population_size=50,
        n_generations=50
    )
    de_trees, de_energies, de_metrics = de.discover_pareto_front(
        log, max_steps=50, n_runs=3, verbose=True
    )
    de_time = time.time() - start_time
    
    if len(de_trees) > 0:
        reference_point = np.array([10.0] * 4)
        de_hv = calculate_hypervolume(de_energies, reference_point)
    else:
        de_hv = 0.0
    
    results.append({
        'method': 'DE',
        'pareto_size': len(de_trees),
        'hypervolume': de_hv,
        'training_time': de_time,
        'trees': de_trees,
        'energies': de_energies,
        'metrics': de_metrics
    })
    
    return results


def save_results(all_results: List[Dict], output_dir: Path):
    """Save benchmark results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Summary statistics
    summary = []
    for result in all_results:
        summary.append({
            'method': result['method'],
            'pareto_size': result['pareto_size'],
            'hypervolume': float(result['hypervolume']),
            'training_time': float(result['training_time']),
            'mean_fitness': float(np.mean([m['fitness'] for m in result['metrics']])) if result['metrics'] else 0.0,
            'mean_precision': float(np.mean([m['precision'] for m in result['metrics']])) if result['metrics'] else 0.0,
            'mean_simplicity': float(np.mean([m['simplicity'] for m in result['metrics']])) if result['metrics'] else 0.0,
            'mean_generalization': float(np.mean([m['generalization'] for m in result['metrics']])) if result['metrics'] else 0.0
        })
    
    # Save summary
    summary_path = output_dir / 'benchmark_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to {summary_path}")
    
    # Print summary table
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)
    print(f"{'Method':<20} {'Pareto Size':<15} {'Hypervolume':<15} {'Time (s)':<15}")
    print("-"*80)
    for s in summary:
        print(f"{s['method']:<20} {s['pareto_size']:<15} {s['hypervolume']:<15.4f} {s['training_time']:<15.2f}")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description='Benchmark on synthetic logs')
    
    parser.add_argument('--log_path', type=str, required=True,
                        help='Path to synthetic event log')
    parser.add_argument('--output_dir', type=str, default='benchmark_results',
                        help='Output directory')
    parser.add_argument('--n_iterations', type=int, default=1000,
                        help='Training iterations for ParetoGFlow')
    parser.add_argument('--skip_baselines', action='store_true',
                        help='Skip baseline methods')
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
    print(f"Loading log from {args.log_path}...")
    log = load_event_log(args.log_path)
    activities = extract_activities(log)
    
    print(f"Log: {len(log)} traces, {len(activities)} activities")
    
    # Create environment
    env = ProcessTreeEnv(activities=activities, max_tree_size=50)
    
    # Run benchmarks
    all_results = []
    
    # ParetoGFlow
    pareto_gflow_result = benchmark_pareto_gflow(
        log, env, n_iterations=args.n_iterations, device=device
    )
    all_results.append(pareto_gflow_result)
    
    # Baselines
    if not args.skip_baselines:
        baseline_results = benchmark_baselines(log, env)
        all_results.extend(baseline_results)
    
    # Save results
    output_dir = Path(args.output_dir)
    save_results(all_results, output_dir)
    
    print("\nBenchmark completed!")


if __name__ == '__main__':
    main()

