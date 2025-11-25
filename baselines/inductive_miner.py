"""
Inductive Miner (IM) Baseline.

Wrapper for PM4Py's Inductive Miner algorithm.
Deterministic, greedy approach for discovering block-structured process trees.
"""

import pm4py
from pm4py.objects.log.obj import EventLog
from pm4py.objects.process_tree.obj import ProcessTree
from typing import Dict, Optional
import numpy as np

from src.env.process_tree import ProcessTreeState, TreeNode
from src.utils.metrics import calculate_all_metrics, metrics_to_energy


def pm4py_tree_to_our_format(pm4py_tree: ProcessTree) -> TreeNode:
    """
    Convert PM4Py ProcessTree to our TreeNode format.
    """
    from pm4py.objects.process_tree.obj import Operator
    
    def convert_node(node: ProcessTree) -> TreeNode:
        if node.operator is not None:
            # It's an operator node
            operator_map = {
                Operator.SEQUENCE: '→',
                Operator.XOR: '×',
                Operator.PARALLEL: '∧',
                Operator.LOOP: '⟲'
            }
            
            our_node = TreeNode(
                node_type='operator',
                value=operator_map.get(node.operator, '→')
            )
            
            # Convert children
            for child in node.children:
                child_node = convert_node(child)
                child_node.parent = our_node
                our_node.children.append(child_node)
            
            return our_node
        
        elif node.label is not None:
            # It's an activity node
            return TreeNode(node_type='activity', value=node.label)
        else:
            # It's a tau (silent) node
            return TreeNode(node_type='tau', value='τ')
    
    return convert_node(pm4py_tree)


class InductiveMiner:
    """
    Inductive Miner baseline.
    
    Discovers sound, block-structured process trees using a divide-and-conquer
    approach based on cut detection.
    """
    
    def __init__(self, variant: str = 'IM', noise_threshold: float = 0.0):
        """
        Initialize Inductive Miner.
        
        Args:
            variant: 'IM' (classic) or 'IMf' (infrequent) or 'IMd' (directly-follows)
            noise_threshold: Noise threshold for filtering (0.0 = no filtering)
        """
        self.variant = variant
        self.noise_threshold = noise_threshold
    
    def discover(self, log: EventLog) -> ProcessTreeState:
        """
        Discover a process tree from the event log.
        
        Args:
            log: Event log
        
        Returns:
            ProcessTreeState containing the discovered tree
        """
        # Set parameters
        parameters = {}
        if self.noise_threshold > 0:
            parameters['noise_threshold'] = self.noise_threshold
        
        # Discover tree using PM4Py
        if self.variant == 'IM':
            pm4py_tree = pm4py.discover_process_tree_inductive(log, parameters=parameters)
        elif self.variant == 'IMf':
            from pm4py.algo.discovery.inductive import algorithm as inductive_miner
            pm4py_tree = inductive_miner.apply(
                log, 
                variant=inductive_miner.Variants.IMf,
                parameters=parameters
            )
        elif self.variant == 'IMd':
            from pm4py.algo.discovery.inductive import algorithm as inductive_miner
            pm4py_tree = inductive_miner.apply(
                log,
                variant=inductive_miner.Variants.IMd,
                parameters=parameters
            )
        else:
            raise ValueError(f"Unknown variant: {self.variant}")
        
        # Convert to our format
        our_tree = pm4py_tree_to_our_format(pm4py_tree)
        
        # Get activities from log
        activities = set()
        for trace in log:
            for event in trace:
                activities.add(event['concept:name'])
        
        # Create state
        state = ProcessTreeState(root=our_tree, activities=activities)
        
        return state
    
    def evaluate(self, log: EventLog) -> Dict[str, float]:
        """
        Discover a tree and evaluate it.
        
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


def run_inductive_miner_variants(log: EventLog) -> Dict[str, tuple]:
    """
    Run all IM variants and return results.
    
    Returns:
        Dictionary mapping variant name to (state, metrics, energy)
    """
    results = {}
    
    for variant in ['IM', 'IMf', 'IMd']:
        try:
            miner = InductiveMiner(variant=variant)
            state, metrics, energy = miner.discover_and_evaluate(log)
            results[variant] = (state, metrics, energy)
            print(f"{variant}: Fitness={metrics['fitness']:.3f}, "
                  f"Precision={metrics['precision']:.3f}, "
                  f"Simplicity={metrics['simplicity']:.3f}")
        except Exception as e:
            print(f"Error running {variant}: {e}")
    
    return results

