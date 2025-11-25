"""
Evolutionary Tree Miner (ETM) Baseline.

Wrapper for PM4Py's ETM algorithm.
Uses genetic algorithms to evolve process trees.
"""

import pm4py
from pm4py.objects.log.obj import EventLog
from pm4py.objects.process_tree.obj import ProcessTree
from typing import Dict, List, Optional
import numpy as np

from src.env.process_tree import ProcessTreeState, TreeNode
from src.utils.metrics import calculate_all_metrics, metrics_to_energy
from baselines.inductive_miner import pm4py_tree_to_our_format


class EvolutionaryTreeMiner:
    """
    Evolutionary Tree Miner (ETM) baseline.
    
    Discovers process trees using genetic algorithms.
    Can optimize for multiple objectives simultaneously.
    """
    
    def __init__(
        self,
        population_size: int = 20,
        num_generations: int = 100,
        crossover_prob: float = 0.7,
        mutation_prob: float = 0.2,
        elitism: int = 2
    ):
        """
        Initialize ETM.
        
        Args:
            population_size: Size of population
            num_generations: Number of generations to evolve
            crossover_prob: Probability of crossover
            mutation_prob: Probability of mutation
            elitism: Number of elite individuals to preserve
        """
        self.population_size = population_size
        self.num_generations = num_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.elitism = elitism
    
    def discover(self, log: EventLog) -> ProcessTreeState:
        """
        Discover a process tree using ETM.
        
        Args:
            log: Event log
        
        Returns:
            ProcessTreeState containing the discovered tree
        """
        try:
            from pm4py.algo.discovery.evolutionary import algorithm as evolutionary_tree_miner
            
            # Set parameters
            parameters = {
                'population_size': self.population_size,
                'max_iterations': self.num_generations,
                'crossover_probability': self.crossover_prob,
                'mutation_probability': self.mutation_prob,
                'elitism': self.elitism
            }
            
            # Discover tree
            pm4py_tree = evolutionary_tree_miner.apply(log, parameters=parameters)
            
            # Convert to our format
            our_tree = pm4py_tree_to_our_format(pm4py_tree)
            
            # Get activities
            activities = set()
            for trace in log:
                for event in trace:
                    activities.add(event['concept:name'])
            
            state = ProcessTreeState(root=our_tree, activities=activities)
            
            return state
        
        except ImportError:
            print("ETM not available in this PM4Py version. Using IM instead.")
            from baselines.inductive_miner import InductiveMiner
            im = InductiveMiner()
            return im.discover(log)
        
        except Exception as e:
            print(f"Error in ETM: {e}. Falling back to IM.")
            from baselines.inductive_miner import InductiveMiner
            im = InductiveMiner()
            return im.discover(log)
    
    def discover_multiple(
        self,
        log: EventLog,
        n_runs: int = 5
    ) -> List[ProcessTreeState]:
        """
        Run ETM multiple times to get diverse solutions.
        
        Args:
            log: Event log
            n_runs: Number of independent runs
        
        Returns:
            List of discovered trees
        """
        trees = []
        
        for i in range(n_runs):
            print(f"ETM run {i+1}/{n_runs}...")
            tree = self.discover(log)
            trees.append(tree)
        
        return trees
    
    def evaluate(self, log: EventLog) -> Dict[str, float]:
        """
        Discover tree and evaluate it.
        
        Args:
            log: Event log
        
        Returns:
            Dictionary of metrics
        """
        state = self.discover(log)
        metrics = calculate_all_metrics(state, log)
        return metrics
    
    def discover_and_evaluate(self, log: EventLog) -> tuple:
        """
        Discover tree and return both tree and metrics.
        
        Returns:
            (state, metrics, energy)
        """
        state = self.discover(log)
        metrics = calculate_all_metrics(state, log)
        energy = metrics_to_energy(metrics)
        
        return state, metrics, energy
    
    def discover_pareto_front(
        self,
        log: EventLog,
        n_runs: int = 20
    ) -> tuple:
        """
        Discover multiple trees and extract Pareto front.
        
        Args:
            log: Event log
            n_runs: Number of runs
        
        Returns:
            (pareto_trees, pareto_energies, pareto_metrics)
        """
        from src.utils.pareto import get_pareto_front
        
        trees = []
        energies = []
        all_metrics = []
        
        print(f"Running ETM {n_runs} times to find Pareto front...")
        
        for i in range(n_runs):
            try:
                state, metrics, energy = self.discover_and_evaluate(log)
                trees.append(state)
                energies.append(energy)
                all_metrics.append(metrics)
                
                if (i + 1) % 5 == 0:
                    print(f"  Completed {i+1}/{n_runs} runs")
            
            except Exception as e:
                print(f"  Run {i+1} failed: {e}")
                continue
        
        if len(energies) == 0:
            return [], np.array([]), []
        
        energies_array = np.stack(energies)
        
        # Extract Pareto front
        pareto_front, pareto_indices = get_pareto_front(energies_array, minimize=True)
        
        pareto_trees = [trees[i] for i in pareto_indices]
        pareto_metrics = [all_metrics[i] for i in pareto_indices]
        
        print(f"Found {len(pareto_trees)} solutions on Pareto front")
        
        return pareto_trees, pareto_front, pareto_metrics

