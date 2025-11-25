"""
Process Mining Quality Metrics.

Implements:
1. Fitness: How well the model can replay the log
2. Precision: How much behavior the model allows that's not in the log
3. Simplicity: Structural complexity of the model
4. Generalization: Ability to handle unseen traces
"""

import numpy as np
from typing import List, Dict, Set, Tuple
from collections import defaultdict
import pm4py
from pm4py.objects.log.obj import EventLog
from pm4py.objects.process_tree.obj import ProcessTree, Operator
from src.env.process_tree import ProcessTreeState, TreeNode


def convert_to_pm4py_tree(tree_state: ProcessTreeState) -> ProcessTree:
    """
    Convert our TreeNode representation to PM4Py ProcessTree format.
    """
    def convert_node(node: TreeNode) -> ProcessTree:
        if node.node_type == 'activity':
            return ProcessTree(label=node.value)
        elif node.node_type == 'tau':
            return ProcessTree(label=None)  # Silent transition
        elif node.node_type == 'operator':
            # Map our operators to PM4Py operators
            operator_map = {
                '→': Operator.SEQUENCE,
                '×': Operator.XOR,
                '∧': Operator.PARALLEL,
                '⟲': Operator.LOOP
            }
            op = operator_map.get(node.value, Operator.SEQUENCE)
            children = [convert_node(child) for child in node.children]
            tree = ProcessTree(operator=op)
            for child in children:
                child.parent = tree
            tree.children = children
            return tree
        else:
            # Placeholder - should not happen in complete trees
            return ProcessTree(label=None)
    
    return convert_node(tree_state.root)


def calculate_fitness(tree_state: ProcessTreeState, log: EventLog) -> float:
    """
    Calculate token-based replay fitness.
    
    Fitness ∈ [0, 1], where 1 means perfect replay.
    Uses PM4Py's token-based replay fitness.
    """
    try:
        pm4py_tree = convert_to_pm4py_tree(tree_state)
        
        # Convert process tree to Petri net (required for replay)
        from pm4py.objects.conversion.process_tree import converter as pt_converter
        net, initial_marking, final_marking = pt_converter.apply(pm4py_tree)
        
        # Use PM4Py's fitness calculation
        from pm4py.algo.evaluation.replay_fitness import algorithm as replay_fitness
        fitness_dict = replay_fitness.apply(log, net, initial_marking, final_marking, 
                                           variant=replay_fitness.Variants.TOKEN_BASED)
        
        # fitness_dict contains: average_trace_fitness, log_fitness, percentage_of_fitting_traces
        fitness = fitness_dict.get('log_fitness', 0.0)
        return max(0.0, min(1.0, fitness))
    
    except Exception as e:
        # If replay fails, return low fitness
        print(f"Fitness calculation error: {e}")
        return 0.0


def calculate_precision(tree_state: ProcessTreeState, log: EventLog) -> float:
    """
    Calculate precision using PM4Py's ETConformance.
    
    Precision ∈ [0, 1], where 1 means no extra behavior.
    """
    try:
        pm4py_tree = convert_to_pm4py_tree(tree_state)
        
        # Convert process tree to Petri net (required for precision)
        from pm4py.objects.conversion.process_tree import converter as pt_converter
        net, initial_marking, final_marking = pt_converter.apply(pm4py_tree)
        
        # Use PM4Py's precision calculation
        from pm4py.algo.evaluation.precision import algorithm as precision_evaluator
        precision = precision_evaluator.apply(log, net, initial_marking, final_marking,
                                            variant=precision_evaluator.Variants.ETCONFORMANCE_TOKEN)
        
        return max(0.0, min(1.0, precision))
    
    except Exception as e:
        print(f"Precision calculation error: {e}")
        return 0.0


def calculate_simplicity(tree_state: ProcessTreeState) -> float:
    """
    Calculate simplicity as inverse of tree complexity.
    
    Simplicity ∈ [0, 1], where 1 is simplest.
    
    Formula: simplicity = 1 / (1 + size + duplicate_count + depth_penalty)
    """
    size = tree_state.get_tree_size()
    depth = _get_tree_depth(tree_state.root)
    
    # Count duplicate activities (bad for simplicity)
    activity_counts = _count_activities(tree_state.root)
    duplicates = sum(max(0, count - 1) for count in activity_counts.values())
    
    # Depth penalty (deep trees are complex)
    depth_penalty = max(0, depth - 3) * 0.5
    
    complexity = size + duplicates + depth_penalty
    simplicity = 1.0 / (1.0 + complexity)
    
    return simplicity


def calculate_generalization(tree_state: ProcessTreeState, log: EventLog) -> float:
    """
    Calculate generalization score.
    
    Generalization ∈ [0, 1], where 1 means good generalization.
    
    Uses simplicity as a proxy (simpler models generalize better)
    and penalizes overfitting to log.
    """
    # Simple heuristic: balance between fitness and simplicity
    fitness = calculate_fitness(tree_state, log)
    simplicity = calculate_simplicity(tree_state)
    
    # Generalization favors models that are not overly complex
    # but still maintain good fitness
    generalization = 0.7 * simplicity + 0.3 * fitness
    
    return max(0.0, min(1.0, generalization))


def _get_tree_depth(node: TreeNode, current_depth: int = 0) -> int:
    """Calculate maximum depth of tree."""
    if node.is_leaf():
        return current_depth
    if len(node.children) == 0:
        return current_depth
    return max([_get_tree_depth(child, current_depth + 1) for child in node.children])


def _count_activities(node: TreeNode) -> Dict[str, int]:
    """Count occurrences of each activity in the tree."""
    counts = defaultdict(int)
    
    def count_dfs(n: TreeNode):
        if n.node_type == 'activity':
            counts[n.value] += 1
        for child in n.children:
            count_dfs(child)
    
    count_dfs(node)
    return dict(counts)


def calculate_all_metrics(tree_state: ProcessTreeState, log: EventLog) -> Dict[str, float]:
    """
    Calculate all quality metrics for a process tree.
    
    Returns:
        Dictionary with keys: fitness, precision, simplicity, generalization
    """
    return {
        'fitness': calculate_fitness(tree_state, log),
        'precision': calculate_precision(tree_state, log),
        'simplicity': calculate_simplicity(tree_state),
        'generalization': calculate_generalization(tree_state, log)
    }


def metrics_to_energy(metrics: Dict[str, float]) -> np.ndarray:
    """
    Convert quality metrics to energy vector.
    
    Energy = -log(metric) for each metric.
    Lower energy is better (similar to reward maximization).
    """
    energy_vector = []
    for key in ['fitness', 'precision', 'simplicity', 'generalization']:
        metric_val = metrics.get(key, 0.01)  # Avoid log(0)
        metric_val = max(0.01, min(0.99, metric_val))  # Clip to valid range
        energy = -np.log(metric_val)
        energy_vector.append(energy)
    
    return np.array(energy_vector, dtype=np.float32)


def energy_to_reward(energy: np.ndarray, preference: np.ndarray, temperature: float = 1.0) -> float:
    """
    Convert energy vector to scalar reward using preference vector.
    
    R(x|w) = exp(-w · E(x) / T)
    
    Args:
        energy: Energy vector (n_objectives,)
        preference: Preference weights (n_objectives,), should sum to 1
        temperature: Temperature parameter for reward scaling
    
    Returns:
        Scalar reward value
    """
    weighted_energy = np.dot(preference, energy)
    reward = np.exp(-weighted_energy / temperature)
    return reward

