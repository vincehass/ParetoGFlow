"""
Pareto Front Utilities.

Implements:
1. Dominance checking
2. Pareto front extraction
3. Hypervolume calculation
4. Preference vector sampling
"""

import numpy as np
from typing import List, Tuple, Set
from pymoo.indicators.hv import HV


def dominates(obj1: np.ndarray, obj2: np.ndarray, minimize: bool = True) -> bool:
    """
    Check if obj1 dominates obj2.
    
    For minimization: obj1 dominates obj2 if obj1[i] <= obj2[i] for all i,
    and obj1[j] < obj2[j] for at least one j.
    
    Args:
        obj1: First objective vector
        obj2: Second objective vector
        minimize: If True, minimization problem; if False, maximization
    
    Returns:
        True if obj1 dominates obj2
    """
    if minimize:
        at_least_one_better = np.any(obj1 < obj2)
        all_equal_or_better = np.all(obj1 <= obj2)
    else:
        at_least_one_better = np.any(obj1 > obj2)
        all_equal_or_better = np.all(obj1 >= obj2)
    
    return at_least_one_better and all_equal_or_better


def get_pareto_front(objectives: np.ndarray, minimize: bool = True) -> Tuple[np.ndarray, List[int]]:
    """
    Extract the Pareto front from a set of objective vectors.
    
    Args:
        objectives: Array of shape (n_solutions, n_objectives)
        minimize: If True, minimization problem
    
    Returns:
        Tuple of (pareto_front, pareto_indices)
    """
    n_solutions = objectives.shape[0]
    is_pareto = np.ones(n_solutions, dtype=bool)
    
    for i in range(n_solutions):
        for j in range(n_solutions):
            if i != j and is_pareto[i]:
                if dominates(objectives[j], objectives[i], minimize):
                    is_pareto[i] = False
                    break
    
    pareto_indices = np.where(is_pareto)[0].tolist()
    pareto_front = objectives[is_pareto]
    
    return pareto_front, pareto_indices


def calculate_hypervolume(pareto_front: np.ndarray, reference_point: np.ndarray) -> float:
    """
    Calculate the hypervolume indicator.
    
    Higher hypervolume indicates better Pareto front coverage.
    
    Args:
        pareto_front: Array of shape (n_solutions, n_objectives)
        reference_point: Reference point for hypervolume (worst point)
    
    Returns:
        Hypervolume value
    """
    if len(pareto_front) == 0:
        return 0.0
    
    try:
        # Use pymoo's hypervolume indicator
        ind = HV(ref_point=reference_point)
        hv = ind(pareto_front)
        return hv
    except Exception as e:
        print(f"Hypervolume calculation error: {e}")
        return 0.0


def sample_preference_vectors(n_vectors: int, n_objectives: int, method: str = 'uniform') -> np.ndarray:
    """
    Sample preference vectors for multi-objective optimization.
    
    Args:
        n_vectors: Number of preference vectors to sample
        n_objectives: Number of objectives
        method: Sampling method ('uniform', 'random', 'structured')
    
    Returns:
        Array of shape (n_vectors, n_objectives) where each row sums to 1
    """
    if method == 'uniform':
        # Uniform sampling on simplex using Dirichlet distribution
        preferences = np.random.dirichlet(np.ones(n_objectives), size=n_vectors)
    
    elif method == 'random':
        # Random sampling and normalize
        preferences = np.random.rand(n_vectors, n_objectives)
        preferences = preferences / preferences.sum(axis=1, keepdims=True)
    
    elif method == 'structured':
        # Structured grid sampling for better coverage
        if n_objectives == 2:
            # For 2D, sample along the line
            weights = np.linspace(0, 1, n_vectors)
            preferences = np.column_stack([weights, 1 - weights])
        elif n_objectives == 3:
            # For 3D, sample on a triangular grid
            preferences = []
            step = int(np.sqrt(n_vectors))
            for i in range(step):
                for j in range(step - i):
                    w1 = i / step
                    w2 = j / step
                    w3 = 1 - w1 - w2
                    if w3 >= 0:
                        preferences.append([w1, w2, w3])
            preferences = np.array(preferences[:n_vectors])
        else:
            # Fall back to Dirichlet for higher dimensions
            preferences = np.random.dirichlet(np.ones(n_objectives), size=n_vectors)
    
    else:
        raise ValueError(f"Unknown sampling method: {method}")
    
    # Ensure all preferences sum to 1
    preferences = preferences / preferences.sum(axis=1, keepdims=True)
    
    return preferences.astype(np.float32)


def find_nearest_neighbors(preferences: np.ndarray, k: int = 3) -> List[List[int]]:
    """
    Find k nearest neighbors for each preference vector.
    
    Used for Neighboring Policy Evolution (NPE).
    
    Args:
        preferences: Array of shape (n_vectors, n_objectives)
        k: Number of neighbors to find
    
    Returns:
        List of lists, where neighbors[i] contains indices of k nearest neighbors to i
    """
    n_vectors = preferences.shape[0]
    neighbors = []
    
    for i in range(n_vectors):
        # Calculate distances to all other vectors
        distances = np.linalg.norm(preferences - preferences[i], axis=1)
        distances[i] = np.inf  # Exclude self
        
        # Find k nearest
        nearest_indices = np.argsort(distances)[:k].tolist()
        neighbors.append(nearest_indices)
    
    return neighbors


def compute_crowding_distance(pareto_front: np.ndarray) -> np.ndarray:
    """
    Compute crowding distance for solutions on Pareto front.
    
    Used to measure diversity of solutions.
    
    Args:
        pareto_front: Array of shape (n_solutions, n_objectives)
    
    Returns:
        Crowding distances for each solution
    """
    n_solutions, n_objectives = pareto_front.shape
    
    if n_solutions <= 2:
        return np.full(n_solutions, np.inf)
    
    crowding = np.zeros(n_solutions)
    
    for obj_idx in range(n_objectives):
        # Sort by this objective
        sorted_indices = np.argsort(pareto_front[:, obj_idx])
        
        # Boundary points get infinite distance
        crowding[sorted_indices[0]] = np.inf
        crowding[sorted_indices[-1]] = np.inf
        
        # Calculate distances for interior points
        obj_range = pareto_front[sorted_indices[-1], obj_idx] - pareto_front[sorted_indices[0], obj_idx]
        
        if obj_range > 0:
            for i in range(1, n_solutions - 1):
                idx = sorted_indices[i]
                idx_next = sorted_indices[i + 1]
                idx_prev = sorted_indices[i - 1]
                
                distance = (pareto_front[idx_next, obj_idx] - pareto_front[idx_prev, obj_idx]) / obj_range
                crowding[idx] += distance
    
    return crowding


def compute_spacing_metric(pareto_front: np.ndarray) -> float:
    """
    Compute spacing metric (S) for Pareto front.
    
    Measures uniformity of solution distribution.
    Lower values indicate more uniform spacing.
    
    Args:
        pareto_front: Array of shape (n_solutions, n_objectives)
    
    Returns:
        Spacing metric value
    """
    n_solutions = pareto_front.shape[0]
    
    if n_solutions <= 1:
        return 0.0
    
    # Calculate minimum distance to nearest neighbor for each solution
    min_distances = []
    for i in range(n_solutions):
        distances = np.linalg.norm(pareto_front - pareto_front[i], axis=1)
        distances[i] = np.inf  # Exclude self
        min_distances.append(np.min(distances))
    
    min_distances = np.array(min_distances)
    
    # Spacing is standard deviation of minimum distances
    mean_distance = np.mean(min_distances)
    spacing = np.sqrt(np.mean((min_distances - mean_distance) ** 2))
    
    return spacing

