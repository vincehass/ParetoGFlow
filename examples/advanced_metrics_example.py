"""
Advanced Metrics and Visualizations Example

Demonstrates how to use all the new advanced metrics and visualizations
for process mining experiments.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import pm4py
from pm4py.objects.log.importer.xes import importer as xes_importer

from src.env.process_tree import ProcessTreeEnv
from src.pareto_gflow import ParetoGFlow
from src.utils.advanced_metrics import (
    calculate_f_score,
    calculate_behavioral_appropriateness,
    calculate_structural_appropriateness,
    calculate_alignment_cost,
    calculate_pareto_diversity,
    calculate_dominance_metrics,
    calculate_pareto_rank,
    calculate_solution_entropy,
    calculate_entropic_relevance,
    evaluate_pareto_quality
)
from src.utils.visualizations import (
    plot_pareto_front_3d,
    plot_diversity_curves,
    plot_dominance_heatmap,
    plot_entropic_relevance,
    plot_objective_parallel_coordinates,
    plot_process_quality_radar,
    plot_hypervolume_curve,
    plot_dominance_strength,
    create_comprehensive_dashboard
)
from src.utils.metric_tracker import MetricTracker


def main():
    print("="*70)
    print("ParetoGFlow - Advanced Metrics and Visualizations Example")
    print("="*70)
    print()
    
    # ============================================================
    # 1. SETUP
    # ============================================================
    
    print("1. Loading event log...")
    log_path = "data/real/running_example.xes"
    
    if not os.path.exists(log_path):
        print(f"Error: Event log not found at {log_path}")
        print("Please run: python scripts/download_data.py")
        return
    
    log = xes_importer.apply(log_path)
    print(f"   ✓ Loaded {len(log)} traces")
    
    # ============================================================
    # 2. INITIALIZE MODEL WITH METRIC TRACKING
    # ============================================================
    
    print("\n2. Initializing ParetoGFlow with metric tracking...")
    
    # Extract activities
    from pm4py.statistics.attributes.log import get as attr_get
    activities_dict = attr_get.get_attribute_values(log, "concept:name")
    activities = list(activities_dict.keys())
    
    # Create environment
    env = ProcessTreeEnv(activities, max_depth=10)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ParetoGFlow(
        env=env,
        hidden_dim=128,
        n_preferences=5,
        n_neighbors=2,
        device=device
    )
    model.log = log  # Store log for advanced metrics
    
    # Initialize metric tracker
    tracker = MetricTracker()
    
    print(f"   ✓ Model initialized on {device}")
    print(f"   ✓ Tracking {len(activities)} activities")
    
    # ============================================================
    # 3. TRAIN WITH COMPREHENSIVE METRIC TRACKING
    # ============================================================
    
    print("\n3. Training model (100 iterations)...")
    print("   Computing advanced metrics every 30 iterations...")
    
    for iteration in range(100):
        # Sample and train
        trajectories = []
        for _ in range(4):  # Small batch
            pref_idx = np.random.randint(0, model.n_preferences)
            traj = model.agent.sample_trajectory(
                model.preference_vectors[pref_idx],
                epsilon=0.1
            )
            trajectories.append(traj)
        
        # Train step
        losses = model.train_step(trajectories)
        
        # Evaluate every 10 iterations
        if (iteration + 1) % 10 == 0:
            include_advanced = (iteration + 1) % 30 == 0
            metrics = model.evaluate(include_advanced=include_advanced)
            
            # Track metrics
            tracker.update(iteration + 1, metrics)
            
            # Store Pareto front for visualization
            _, pareto_energies = model.buffer.get_pareto_front()
            if len(pareto_energies) > 0:
                tracker.store_pareto_front(iteration + 1, pareto_energies)
            
            print(f"   Iteration {iteration + 1}:")
            print(f"     Hypervolume: {metrics['hypervolume']:.2f}")
            print(f"     Pareto Size: {metrics['pareto_size']}")
            
            if include_advanced and 'mean_f_score' in metrics:
                print(f"     F-Score: {metrics.get('mean_f_score', 0):.3f}")
                print(f"     Diversity (spacing): {metrics.get('pareto_spacing', 0):.3f}")
    
    print("   ✓ Training complete!")
    
    # ============================================================
    # 4. COMPUTE ALL ADVANCED METRICS
    # ============================================================
    
    print("\n4. Computing comprehensive advanced metrics...")
    
    final_metrics = model.evaluate(include_advanced=True)
    
    print("\n   📊 Process Discovery Quality:")
    print(f"     Fitness:                    {final_metrics['mean_fitness']:.3f}")
    print(f"     Precision:                  {final_metrics['mean_precision']:.3f}")
    print(f"     Simplicity:                 {final_metrics['mean_simplicity']:.3f}")
    print(f"     Generalization:             {final_metrics['mean_generalization']:.3f}")
    print(f"     F-Score:                    {final_metrics.get('mean_f_score', 0):.3f}")
    print(f"     Behavioral Appropriateness: {final_metrics.get('mean_behavioral_appropriateness', 0):.3f}")
    
    print("\n   🎭 Pareto Front Quality:")
    print(f"     Hypervolume:     {final_metrics['hypervolume']:.2f}")
    print(f"     Pareto Size:     {final_metrics['pareto_size']}")
    print(f"     Spacing:         {final_metrics.get('pareto_spacing', 0):.3f}")
    print(f"     Spread:          {final_metrics.get('pareto_spread', 0):.3f}")
    print(f"     Coverage:        {final_metrics.get('pareto_coverage', 0):.3f}")
    print(f"     Uniformity:      {final_metrics.get('pareto_uniformity', 0):.3f}")
    
    if 'quality_solution_entropy' in final_metrics:
        print("\n   🌀 Entropic Metrics:")
        print(f"     Solution Entropy:   {final_metrics['quality_solution_entropy']:.3f}")
        if 'quality_mean_entropic_relevance' in final_metrics:
            print(f"     Entropic Relevance: {final_metrics['quality_mean_entropic_relevance']:.3f}")
    
    # ============================================================
    # 5. COMPUTE DOMINANCE ANALYSIS
    # ============================================================
    
    print("\n5. Computing dominance analysis...")
    
    pareto_trajectories, pareto_energies = model.buffer.get_pareto_front()
    
    if len(pareto_energies) > 1:
        dominance = calculate_dominance_metrics(pareto_energies)
        ranks = calculate_pareto_rank(pareto_energies)
        
        print(f"   Mean dominance count:    {np.mean(dominance['dominance_count']):.2f}")
        print(f"   Mean dominance strength: {np.mean(dominance['dominance_strength']):.3f}")
        print(f"   Pareto ranks:            {np.unique(ranks, return_counts=True)}")
    
    # ============================================================
    # 6. GENERATE COMPREHENSIVE VISUALIZATIONS
    # ============================================================
    
    print("\n6. Generating visualizations...")
    
    import matplotlib.pyplot as plt
    
    # Get diversity and entropy evolution
    diversity_history = tracker.compute_diversity_evolution()
    entropy_history = tracker.compute_entropic_evolution()
    
    # Create comprehensive dashboard
    if len(pareto_energies) > 0:
        objective_names = ['Fitness', 'Precision', 'Simplicity', 'Generalization']
        
        # 3D Pareto Front
        print("   Creating 3D Pareto front...")
        fig = plot_pareto_front_3d(
            pareto_energies,
            objective_names=('Fitness', 'Precision', 'Simplicity'),
            title="Final Pareto Front"
        )
        plt.savefig('results/pareto_front_3d.png')
        plt.close(fig)
        
        # Parallel Coordinates
        print("   Creating parallel coordinates plot...")
        fig = plot_objective_parallel_coordinates(
            pareto_energies,
            objective_names,
            title="Multi-Objective Trade-offs"
        )
        plt.savefig('results/parallel_coordinates.png')
        plt.close(fig)
        
        # Process Quality Radar
        print("   Creating process quality radar...")
        fig = plot_process_quality_radar(
            final_metrics,
            title="Process Discovery Quality Profile"
        )
        plt.savefig('results/quality_radar.png')
        plt.close(fig)
        
        # Diversity Curves
        if diversity_history and len(diversity_history['spacing']) > 0:
            print("   Creating diversity evolution curves...")
            fig = plot_diversity_curves(
                diversity_history,
                title="Pareto Front Diversity Evolution"
            )
            plt.savefig('results/diversity_curves.png')
            plt.close(fig)
        
        # Hypervolume Curve
        hypervolume_history = tracker.get_metric_history('hypervolume')
        if len(hypervolume_history) > 0:
            print("   Creating hypervolume curve...")
            fig = plot_hypervolume_curve(
                hypervolume_history,
                title="Hypervolume Evolution"
            )
            plt.savefig('results/hypervolume_curve.png')
            plt.close(fig)
        
        # Entropic Metrics
        if entropy_history and len(entropy_history['solution_entropy']) > 0:
            print("   Creating entropic metrics visualization...")
            entropic_relevance = tracker.get_metric_history('quality_mean_entropic_relevance')
            if len(entropic_relevance) > 0:
                fig = plot_entropic_relevance(
                    entropic_relevance,
                    entropy_history['solution_entropy'],
                    title="Entropic Metrics Evolution"
                )
                plt.savefig('results/entropic_metrics.png')
                plt.close(fig)
        
        # Dominance Analysis
        if len(pareto_energies) > 1:
            print("   Creating dominance visualizations...")
            fig = plot_dominance_strength(
                dominance['dominance_strength'],
                ranks,
                title="Dominance Analysis"
            )
            plt.savefig('results/dominance_strength.png')
            plt.close(fig)
    
    print("   ✓ All visualizations saved to results/")
    
    # ============================================================
    # 7. SAVE COMPREHENSIVE METRICS
    # ============================================================
    
    print("\n7. Saving comprehensive metrics...")
    
    # Save tracker data
    tracker.save_to_file('results/metrics_history.json')
    
    # Get summary
    summary = tracker.get_summary()
    
    import json
    with open('results/metrics_summary.json', 'w') as f:
        json.dump({
            'final_metrics': final_metrics,
            'metrics_summary': summary,
            'total_iterations': len(tracker.iterations)
        }, f, indent=2)
    
    print("   ✓ Metrics saved to results/")
    
    # ============================================================
    # SUMMARY
    # ============================================================
    
    print("\n" + "="*70)
    print("✅ COMPLETE - Advanced Metrics Example")
    print("="*70)
    print("\nGenerated Files:")
    print("  📊 results/pareto_front_3d.png")
    print("  📊 results/parallel_coordinates.png")
    print("  📊 results/quality_radar.png")
    print("  📊 results/diversity_curves.png")
    print("  📊 results/hypervolume_curve.png")
    print("  📊 results/entropic_metrics.png")
    print("  📊 results/dominance_strength.png")
    print("  📄 results/metrics_history.json")
    print("  📄 results/metrics_summary.json")
    print("\nKey Metrics:")
    print(f"  • Final Hypervolume: {final_metrics['hypervolume']:.2f}")
    print(f"  • Pareto Front Size: {final_metrics['pareto_size']}")
    print(f"  • F-Score: {final_metrics.get('mean_f_score', 0):.3f}")
    print(f"  • Diversity (Coverage): {final_metrics.get('pareto_coverage', 0):.3f}")
    print("\n📚 See ADVANCED_METRICS.md for detailed metric explanations")
    print("="*70)


if __name__ == '__main__':
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    main()

