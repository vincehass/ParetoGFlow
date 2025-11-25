"""
Advanced Process Discovery and Pareto Front Quality Metrics.

Implements state-of-the-art metrics for:
1. Process Discovery: F-score, Behavioral Appropriateness, Alignment Cost
2. Pareto Front Quality: Diversity, Spacing, Spread, Coverage
3. Dominance Analysis: Strength, Count, Rank
4. Entropic Measures: Solution Entropy, Objective Entropy
"""

import numpy as np
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict
import pm4py
from pm4py.objects.log.obj import EventLog
from pm4py.objects.process_tree.obj import ProcessTree
from scipy.spatial.distance import pdist, cdist
from scipy.stats import entropy
from src.env.process_tree import ProcessTreeState
from src.utils.metrics import (
    calculate_fitness, 
    calculate_precision, 
    calculate_simplicity,
    calculate_generalization,
    convert_to_pm4py_tree
)


# ============================================================
# ADDITIONAL PROCESS DISCOVERY METRICS
# ============================================================

def calculate_f_score(tree_state: ProcessTreeState, log: EventLog, 
                      beta: float = 1.0) -> float:
    """
    Calculate F-score (harmonic mean of fitness and precision).
    
    F_β = (1 + β²) * (fitness * precision) / (β² * fitness + precision)
    
    Args:
        tree_state: Process tree state
        log: Event log
        beta: Weight between fitness and precision (default 1.0 for F1-score)
    
    Returns:
        F-score ∈ [0, 1]
    """
    fitness = calculate_fitness(tree_state, log)
    precision = calculate_precision(tree_state, log)
    
    if fitness + precision == 0:
        return 0.0
    
    f_score = (1 + beta**2) * (fitness * precision) / (beta**2 * fitness + precision)
    return max(0.0, min(1.0, f_score))


def calculate_behavioral_appropriateness(tree_state: ProcessTreeState, 
                                         log: EventLog) -> float:
    """
    Calculate behavioral appropriateness (balance between fitness and precision).
    
    This metric penalizes both underfitting (low fitness) and overfitting (low precision).
    
    Returns:
        Behavioral appropriateness ∈ [0, 1]
    """
    fitness = calculate_fitness(tree_state, log)
    precision = calculate_precision(tree_state, log)
    
    # Behavioral appropriateness is the geometric mean
    behavioral_app = np.sqrt(fitness * precision)
    return max(0.0, min(1.0, behavioral_app))


def calculate_alignment_cost(tree_state: ProcessTreeState, log: EventLog) -> float:
    """
    Calculate normalized alignment cost.
    
    Alignment cost measures the minimal cost to align log traces with the model.
    Lower cost = better conformance.
    
    Returns:
        Normalized alignment cost ∈ [0, 1] (0 = perfect alignment)
    """
    try:
        from pm4py.objects.conversion.process_tree import converter as pt_converter
        from pm4py.algo.conformance.alignments.petri_net import algorithm as alignments
        
        pm4py_tree = convert_to_pm4py_tree(tree_state)
        net, initial_marking, final_marking = pt_converter.apply(pm4py_tree)
        
        # Calculate alignments
        aligned_traces = alignments.apply_log(log, net, initial_marking, final_marking)
        
        # Compute average normalized cost
        total_cost = 0
        total_events = 0
        
        for aligned_trace in aligned_traces:
            cost = aligned_trace['cost']
            events = len(aligned_trace['alignment'])
            total_cost += cost
            total_events += max(events, 1)
        
        avg_cost = total_cost / max(len(log), 1)
        avg_events = total_events / max(len(log), 1)
        
        # Normalize by average trace length
        normalized_cost = avg_cost / max(avg_events, 1)
        return max(0.0, min(1.0, normalized_cost))
        
    except Exception as e:
        # If alignment fails, return high cost
        return 1.0


def calculate_structural_appropriateness(tree_state: ProcessTreeState) -> float:
    """
    Calculate structural appropriateness (model structure quality).
    
    Considers:
    - Operator balance
    - Tree depth balance
    - Activity distribution
    
    Returns:
        Structural appropriateness ∈ [0, 1]
    """
    def analyze_structure(node):
        if node.node_type == 'activity':
            return {'activities': 1, 'operators': 0, 'depth': 0, 'balance': 1.0}
        elif node.node_type == 'operator':
            children_analysis = [analyze_structure(child) for child in node.children]
            
            total_activities = sum(c['activities'] for c in children_analysis)
            total_operators = sum(c['operators'] for c in children_analysis) + 1
            max_depth = max(c['depth'] for c in children_analysis) + 1
            
            # Calculate balance (uniform distribution among children)
            child_sizes = [c['activities'] + c['operators'] for c in children_analysis]
            if len(child_sizes) > 1 and sum(child_sizes) > 0:
                proportions = np.array(child_sizes) / sum(child_sizes)
                ideal = 1.0 / len(child_sizes)
                balance = 1.0 - np.mean(np.abs(proportions - ideal))
            else:
                balance = 1.0
            
            return {
                'activities': total_activities,
                'operators': total_operators,
                'depth': max_depth,
                'balance': balance
            }
        else:
            return {'activities': 0, 'operators': 0, 'depth': 0, 'balance': 1.0}
    
    analysis = analyze_structure(tree_state.root)
    
    # Combine factors
    balance_score = analysis['balance']
    
    # Penalize extreme depth
    depth_penalty = np.exp(-analysis['depth'] / 10.0)
    
    # Penalize operator/activity imbalance
    if analysis['activities'] + analysis['operators'] > 0:
        activity_ratio = analysis['activities'] / (analysis['activities'] + analysis['operators'])
        ratio_score = 1.0 - abs(activity_ratio - 0.6)  # Ideal is more activities than operators
    else:
        ratio_score = 0.0
    
    structural_app = (balance_score + depth_penalty + ratio_score) / 3.0
    return max(0.0, min(1.0, structural_app))


# ============================================================
# PARETO FRONT QUALITY METRICS
# ============================================================

def calculate_hypervolume(pareto_front: np.ndarray, 
                         reference_point: Optional[np.ndarray] = None) -> float:
    """
    Calculate hypervolume indicator (already implemented in pareto.py).
    This is a wrapper for consistency.
    """
    from src.utils.pareto import calculate_hypervolume as hv
    return hv(pareto_front, reference_point)


def calculate_spacing(pareto_front: np.ndarray) -> float:
    """
    Calculate spacing metric (uniformity of distribution).
    
    Lower spacing = more uniform distribution.
    
    Returns:
        Spacing metric (0 = perfectly uniform)
    """
    if len(pareto_front) < 2:
        return 0.0
    
    # Calculate distances to nearest neighbors
    distances = pdist(pareto_front, metric='euclidean')
    
    # For each point, find minimum distance to others
    dist_matrix = cdist(pareto_front, pareto_front, metric='euclidean')
    np.fill_diagonal(dist_matrix, np.inf)
    min_distances = np.min(dist_matrix, axis=1)
    
    # Calculate spacing
    d_mean = np.mean(min_distances)
    spacing = np.sqrt(np.sum((min_distances - d_mean)**2) / len(min_distances))
    
    return spacing


def calculate_spread(pareto_front: np.ndarray, 
                    ideal_point: Optional[np.ndarray] = None) -> float:
    """
    Calculate spread (extent of Pareto front).
    
    Measures how well the front spans the objective space.
    
    Returns:
        Spread metric ∈ [0, 1] (higher = better coverage)
    """
    if len(pareto_front) < 2:
        return 0.0
    
    n_objectives = pareto_front.shape[1]
    
    # Calculate range in each objective
    ranges = []
    for i in range(n_objectives):
        obj_range = np.max(pareto_front[:, i]) - np.min(pareto_front[:, i])
        ranges.append(obj_range)
    
    # Average normalized range
    spread = np.mean(ranges)
    return spread


def calculate_pareto_diversity(pareto_front: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive Pareto front diversity metrics.
    
    Returns:
        Dictionary with multiple diversity measures
    """
    if len(pareto_front) < 2:
        return {
            'spacing': 0.0,
            'spread': 0.0,
            'coverage': 0.0,
            'size': len(pareto_front)
        }
    
    spacing = calculate_spacing(pareto_front)
    spread = calculate_spread(pareto_front)
    
    # Coverage: How well distributed the solutions are
    # Use coefficient of variation of nearest neighbor distances
    dist_matrix = cdist(pareto_front, pareto_front, metric='euclidean')
    np.fill_diagonal(dist_matrix, np.inf)
    min_distances = np.min(dist_matrix, axis=1)
    
    if np.mean(min_distances) > 0:
        coverage = 1.0 / (1.0 + np.std(min_distances) / np.mean(min_distances))
    else:
        coverage = 0.0
    
    return {
        'spacing': spacing,
        'spread': spread,
        'coverage': coverage,
        'size': len(pareto_front),
        'uniformity': 1.0 / (1.0 + spacing)  # Inverse of spacing
    }


# ============================================================
# DOMINANCE METRICS
# ============================================================

def calculate_dominance_metrics(objectives: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Calculate dominance-based metrics for all solutions.
    
    Args:
        objectives: Array of shape (n_solutions, n_objectives)
    
    Returns:
        Dictionary with dominance metrics for each solution
    """
    n_solutions = len(objectives)
    
    dominance_count = np.zeros(n_solutions)  # How many solutions each dominates
    dominated_count = np.zeros(n_solutions)  # How many solutions dominate each
    dominance_strength = np.zeros(n_solutions)  # Strength of dominance
    
    for i in range(n_solutions):
        for j in range(n_solutions):
            if i == j:
                continue
            
            # Check if i dominates j (assuming maximization for all objectives)
            i_dominates_j = np.all(objectives[i] >= objectives[j]) and np.any(objectives[i] > objectives[j])
            j_dominates_i = np.all(objectives[j] >= objectives[i]) and np.any(objectives[j] > objectives[i])
            
            if i_dominates_j:
                dominance_count[i] += 1
                dominated_count[j] += 1
                
                # Strength: average difference in objectives
                diff = np.mean(objectives[i] - objectives[j])
                dominance_strength[i] += diff
            
            if j_dominates_i:
                dominated_count[i] += 1
    
    # Normalize strength
    if n_solutions > 1:
        dominance_strength /= (n_solutions - 1)
    
    return {
        'dominance_count': dominance_count,
        'dominated_count': dominated_count,
        'dominance_strength': dominance_strength,
        'dominance_ratio': dominance_count / max(n_solutions - 1, 1),
        'dominated_ratio': dominated_count / max(n_solutions - 1, 1)
    }


def calculate_pareto_rank(objectives: np.ndarray) -> np.ndarray:
    """
    Calculate Pareto rank for each solution using fast non-dominated sorting.
    
    Rank 0 = Pareto front
    Rank 1 = Second front
    etc.
    
    Returns:
        Array of ranks for each solution
    """
    n_solutions = len(objectives)
    ranks = np.zeros(n_solutions, dtype=int)
    
    # Track which solutions are assigned
    assigned = np.zeros(n_solutions, dtype=bool)
    current_rank = 0
    
    while not np.all(assigned):
        # Find non-dominated solutions among unassigned
        current_front = []
        
        for i in range(n_solutions):
            if assigned[i]:
                continue
            
            is_dominated = False
            for j in range(n_solutions):
                if assigned[j] or i == j:
                    continue
                
                # Check if j dominates i
                if np.all(objectives[j] >= objectives[i]) and np.any(objectives[j] > objectives[i]):
                    is_dominated = True
                    break
            
            if not is_dominated:
                current_front.append(i)
        
        # Assign rank to current front
        for i in current_front:
            ranks[i] = current_rank
            assigned[i] = True
        
        current_rank += 1
    
    return ranks


# ============================================================
# ENTROPIC METRICS
# ============================================================

def calculate_solution_entropy(pareto_front: np.ndarray, n_bins: int = 10) -> float:
    """
    Calculate entropy of solution distribution in objective space.
    
    Higher entropy = more diverse distribution.
    
    Args:
        pareto_front: Array of objectives
        n_bins: Number of bins for discretization
    
    Returns:
        Entropy value (higher = more diverse)
    """
    if len(pareto_front) < 2:
        return 0.0
    
    n_objectives = pareto_front.shape[1]
    total_entropy = 0.0
    
    # Calculate entropy for each objective dimension
    for obj_idx in range(n_objectives):
        obj_values = pareto_front[:, obj_idx]
        
        # Create histogram
        hist, _ = np.histogram(obj_values, bins=n_bins)
        
        # Normalize to get probabilities
        probs = hist / np.sum(hist)
        
        # Calculate entropy (filter out zeros)
        probs = probs[probs > 0]
        obj_entropy = entropy(probs)
        total_entropy += obj_entropy
    
    # Average entropy across objectives
    avg_entropy = total_entropy / n_objectives
    
    return avg_entropy


def calculate_objective_entropy(objectives: np.ndarray) -> Dict[str, float]:
    """
    Calculate entropy metrics for each objective separately.
    
    Returns:
        Dictionary with entropy for each objective
    """
    n_objectives = objectives.shape[1]
    entropies = {}
    
    for i in range(n_objectives):
        obj_values = objectives[:, i]
        
        # Normalize values
        if np.std(obj_values) > 0:
            normalized = (obj_values - np.min(obj_values)) / (np.max(obj_values) - np.min(obj_values))
        else:
            normalized = obj_values
        
        # Create histogram
        hist, _ = np.histogram(normalized, bins=10)
        probs = hist / max(np.sum(hist), 1)
        probs = probs[probs > 0]
        
        obj_entropy = entropy(probs) if len(probs) > 0 else 0.0
        entropies[f'objective_{i}_entropy'] = obj_entropy
    
    # Overall entropy
    entropies['mean_entropy'] = np.mean(list(entropies.values()))
    
    return entropies


def calculate_entropic_relevance(objectives: np.ndarray, 
                                 preference_vector: np.ndarray) -> float:
    """
    Calculate entropic relevance: how well solutions align with preferences.
    
    Measures the information gain from conditioning on preferences.
    
    Args:
        objectives: Array of objectives
        preference_vector: Desired preference weights
    
    Returns:
        Entropic relevance score
    """
    if len(objectives) < 2:
        return 0.0
    
    # Calculate weighted objectives
    weighted_objectives = objectives @ preference_vector
    
    # Calculate entropy of weighted distribution
    hist, _ = np.histogram(weighted_objectives, bins=10)
    probs = hist / max(np.sum(hist), 1)
    probs = probs[probs > 0]
    
    weighted_entropy = entropy(probs) if len(probs) > 0 else 0.0
    
    # Calculate base entropy
    base_entropy = calculate_solution_entropy(objectives)
    
    # Relevance is the reduction in entropy
    if base_entropy > 0:
        relevance = 1.0 - (weighted_entropy / base_entropy)
    else:
        relevance = 0.0
    
    return max(0.0, relevance)


# ============================================================
# COMPREHENSIVE EVALUATION
# ============================================================

def evaluate_pareto_quality(pareto_front: np.ndarray,
                           all_objectives: np.ndarray,
                           preference_vectors: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Comprehensive evaluation of Pareto front quality.
    
    Args:
        pareto_front: Objectives of Pareto-optimal solutions
        all_objectives: Objectives of all solutions
        preference_vectors: Optional preference vectors used
    
    Returns:
        Dictionary with all quality metrics
    """
    metrics = {}
    
    # Diversity metrics
    diversity = calculate_pareto_diversity(pareto_front)
    metrics.update(diversity)
    
    # Dominance metrics
    dominance = calculate_dominance_metrics(all_objectives)
    metrics['mean_dominance_count'] = np.mean(dominance['dominance_count'])
    metrics['mean_dominance_strength'] = np.mean(dominance['dominance_strength'])
    
    # Entropic metrics
    metrics['solution_entropy'] = calculate_solution_entropy(pareto_front)
    
    if preference_vectors is not None and len(preference_vectors) > 0:
        # Average entropic relevance across preferences
        relevances = [
            calculate_entropic_relevance(pareto_front, pref) 
            for pref in preference_vectors
        ]
        metrics['mean_entropic_relevance'] = np.mean(relevances)
    
    # Hypervolume
    metrics['hypervolume'] = calculate_hypervolume(pareto_front)
    
    return metrics

