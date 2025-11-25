"""
Constructs Competition Miner (CCM) Baseline.

Greedy local search algorithm that selects actions based on
immediate heuristic value (fitness improvement).
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from pm4py.objects.log.obj import EventLog

from src.env.process_tree import ProcessTreeEnv, ProcessTreeState, Action
from src.utils.metrics import calculate_all_metrics, calculate_fitness, metrics_to_energy


class ConstructsCompetitionMiner:
    """
    Constructs Competition Miner (CCM).
    
    A greedy algorithm that builds a process tree by always selecting
    the action that maximizes an immediate heuristic (e.g., fitness).
    
    This represents the greedy baseline for sequential construction.
    """
    
    def __init__(
        self,
        env: ProcessTreeEnv,
        heuristic: str = 'fitness',
        max_steps: int = 100
    ):
        """
        Initialize CCM.
        
        Args:
            env: Process tree environment
            heuristic: Heuristic to use ('fitness', 'balance', 'random')
            max_steps: Maximum construction steps
        """
        self.env = env
        self.heuristic = heuristic
        self.max_steps = max_steps
    
    def compute_local_heuristic(
        self,
        state: ProcessTreeState,
        action: Action,
        log: EventLog
    ) -> float:
        """
        Compute local heuristic value for a state-action pair.
        
        For CCM, we use a simple heuristic based on:
        - Activity frequency in the log
        - Tree complexity penalty
        - Operator preference (prefer sequence and choice over parallel)
        """
        if self.heuristic == 'random':
            return np.random.random()
        
        # Base score
        score = 0.0
        
        if action.expansion_type == 'activity':
            # Activity: prefer frequent activities
            activity_freq = self._get_activity_frequency(log, action.value)
            score += activity_freq
            
        elif action.expansion_type == 'operator':
            # Operator: prefer simpler operators
            operator_scores = {
                '→': 1.0,  # Sequence is most common
                '×': 0.9,  # Choice is common
                '∧': 0.5,  # Parallel is less common
                '⟲': 0.3   # Loop is least common
            }
            score += operator_scores.get(action.value, 0.5)
        
        elif action.expansion_type == 'tau':
            # Tau: penalize (prefer concrete activities)
            score += 0.1
        
        # Complexity penalty
        complexity = state.get_tree_size()
        score -= 0.01 * complexity
        
        return score
    
    def _get_activity_frequency(self, log: EventLog, activity: str) -> float:
        """Get normalized frequency of an activity in the log."""
        total_events = sum(len(trace) for trace in log)
        activity_count = 0
        
        for trace in log:
            for event in trace:
                if event['concept:name'] == activity:
                    activity_count += 1
        
        return activity_count / max(total_events, 1)
    
    def discover(self, log: EventLog) -> ProcessTreeState:
        """
        Discover a process tree using greedy local search.
        
        Args:
            log: Event log
        
        Returns:
            Discovered ProcessTreeState
        """
        state = self.env.get_initial_state()
        
        for step in range(self.max_steps):
            if state.is_terminal():
                break
            
            # Get valid actions
            valid_actions = self.env.get_valid_actions(state)
            if len(valid_actions) == 0:
                break
            
            # Compute heuristic for each action
            action_scores = []
            for action in valid_actions:
                score = self.compute_local_heuristic(state, action, log)
                action_scores.append(score)
            
            # Select best action (greedy)
            best_idx = np.argmax(action_scores)
            best_action = valid_actions[best_idx]
            
            # Take action
            state = self.env.step(state, best_action)
        
        return state
    
    def discover_beam_search(
        self,
        log: EventLog,
        beam_width: int = 5
    ) -> ProcessTreeState:
        """
        Discover using beam search (keeps top-k candidates).
        
        Args:
            log: Event log
            beam_width: Number of candidates to keep
        
        Returns:
            Best discovered ProcessTreeState
        """
        # Initialize beam with initial state
        beam = [(self.env.get_initial_state(), 0.0)]
        
        for step in range(self.max_steps):
            # Check if all states are terminal
            if all(state.is_terminal() for state, _ in beam):
                break
            
            # Expand all states in beam
            candidates = []
            
            for state, score in beam:
                if state.is_terminal():
                    candidates.append((state, score))
                    continue
                
                valid_actions = self.env.get_valid_actions(state)
                
                for action in valid_actions:
                    next_state = self.env.step(state, action)
                    action_score = self.compute_local_heuristic(state, action, log)
                    total_score = score + action_score
                    
                    candidates.append((next_state, total_score))
            
            # Keep top beam_width candidates
            candidates.sort(key=lambda x: x[1], reverse=True)
            beam = candidates[:beam_width]
        
        # Return best state
        best_state = max(beam, key=lambda x: x[1])[0]
        
        return best_state
    
    def evaluate(self, log: EventLog) -> Dict[str, float]:
        """
        Discover tree and evaluate it.
        
        Args:
            log: Event log
        
        Returns:
            Dictionary of metrics
        """
        state = self.discover(log)
        
        if not state.is_terminal():
            # Force terminal by filling remaining placeholders with tau
            while not state.is_terminal():
                placeholders = state.get_placeholders()
                if len(placeholders) == 0:
                    break
                placeholder = placeholders[0]
                action = Action(
                    target_node_id=placeholder.node_id,
                    expansion_type='tau',
                    value='τ'
                )
                state = self.env.step(state, action)
        
        metrics = calculate_all_metrics(state, log)
        return metrics
    
    def discover_and_evaluate(self, log: EventLog) -> tuple:
        """
        Discover tree and return both tree and metrics.
        
        Returns:
            (state, metrics, energy)
        """
        state = self.discover(log)
        
        # Ensure terminal
        while not state.is_terminal():
            placeholders = state.get_placeholders()
            if len(placeholders) == 0:
                break
            placeholder = placeholders[0]
            action = Action(
                target_node_id=placeholder.node_id,
                expansion_type='tau',
                value='τ'
            )
            state = self.env.step(state, action)
        
        metrics = calculate_all_metrics(state, log)
        energy = metrics_to_energy(metrics)
        
        return state, metrics, energy


def compare_ccm_variants(log: EventLog, env: ProcessTreeEnv) -> Dict[str, tuple]:
    """
    Compare different CCM variants.
    
    Returns:
        Dictionary mapping variant to (state, metrics, energy)
    """
    results = {}
    
    variants = [
        ('Greedy-Fitness', 'fitness'),
        ('Greedy-Random', 'random'),
        ('Beam-Search', 'fitness')
    ]
    
    for variant_name, heuristic in variants:
        print(f"Running {variant_name}...")
        
        ccm = ConstructsCompetitionMiner(env=env, heuristic=heuristic)
        
        if variant_name == 'Beam-Search':
            state = ccm.discover_beam_search(log, beam_width=5)
        else:
            state = ccm.discover(log)
        
        # Ensure terminal
        while not state.is_terminal():
            placeholders = state.get_placeholders()
            if len(placeholders) == 0:
                break
            placeholder = placeholders[0]
            action = Action(
                target_node_id=placeholder.node_id,
                expansion_type='tau',
                value='τ'
            )
            state = env.step(state, action)
        
        metrics = calculate_all_metrics(state, log)
        energy = metrics_to_energy(metrics)
        
        results[variant_name] = (state, metrics, energy)
        
        print(f"  Fitness: {metrics['fitness']:.3f}, "
              f"Precision: {metrics['precision']:.3f}, "
              f"Simplicity: {metrics['simplicity']:.3f}")
    
    return results

