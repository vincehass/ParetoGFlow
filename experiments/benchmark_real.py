"""
Benchmark script for real-world event logs (BPI Challenge logs).

Similar to synthetic benchmark but for real data without ground truth.
"""

import argparse
import torch
import numpy as np
import pm4py
from pathlib import Path
import json
import time

from experiments.benchmark_synthetic import (
    load_event_log,
    extract_activities,
    benchmark_pareto_gflow,
    benchmark_baselines,
    save_results
)
from src.env.process_tree import ProcessTreeEnv


def main():
    parser = argparse.ArgumentParser(description='Benchmark on real logs')
    
    parser.add_argument('--log_path', type=str, required=True,
                        help='Path to real event log')
    parser.add_argument('--output_dir', type=str, default='benchmark_results_real',
                        help='Output directory')
    parser.add_argument('--n_iterations', type=int, default=2000,
                        help='Training iterations for ParetoGFlow (more for real data)')
    parser.add_argument('--max_tree_size', type=int, default=100,
                        help='Maximum tree size (larger for real data)')
    parser.add_argument('--skip_baselines', action='store_true',
                        help='Skip baseline methods')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--subsample', type=int, default=None,
                        help='Subsample log to N traces (for faster experimentation)')
    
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
    
    # Subsample if requested
    if args.subsample is not None and args.subsample < len(log):
        print(f"Subsampling log from {len(log)} to {args.subsample} traces...")
        indices = np.random.choice(len(log), args.subsample, replace=False)
        from pm4py.objects.log.obj import EventLog
        log = EventLog([log[i] for i in indices])
    
    activities = extract_activities(log)
    
    print(f"Log: {len(log)} traces, {len(activities)} activities")
    
    # Create environment
    env = ProcessTreeEnv(activities=activities, max_tree_size=args.max_tree_size)
    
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

