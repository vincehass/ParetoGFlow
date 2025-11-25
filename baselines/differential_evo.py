"""
Differential Evolution (DE) Baseline.

Multi-objective optimization using differential evolution.
Optimizes process tree construction parameters to find Pareto front.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pm4py.objects.log.obj import EventLog

from src.env.process_tree import ProcessTreeEnv, ProcessTreeState, Action
from src.utils.metrics import calculate_all_metrics, metrics_to_energy
from src.utils.pareto import get_pareto_front


class ProcessTreeProblem(Problem):
    """
    Optimization problem for DE.
    
    Encodes process tree construction as a sequence of action probabilities.
    """
    
    def __init__(
        self,
        env: ProcessTreeEnv,
        log: EventLog,
        max_steps: int = 50,
        n_objectives: int = 4
    ):
        """
        Initialize problem.
        
        Args:
            env: Process tree environment
            log: Event log for evaluation
            max_steps: Maximum construction steps
            n_objectives: Number of objectives to optimize
        """
        self.env = env
        self.log = log
        self.max_steps = max_steps
        
        # Decision variables: probabilities for selecting different action types
        # We encode: [activity_weights (n_activities), operator_weights (4), tau_weight]
        n_activities = len(env.activities)
        n_vars = n_activities + len(env.OPERATORS) + 1
        
        super().__init__(
            n_var=n_vars,
            n_obj=n_objectives,
            n_constr=0,
            xl=0.0,  # Lower bound
            xu=1.0   # Upper bound
        )
    
    def _decode_and_construct(self, x: np.ndarray) -> ProcessTreeState:
        """
        Decode decision variables and construct a tree.
        
        Args:
            x: Decision variables (weights for actions)
        
        Returns:
            Constructed ProcessTreeState
        """
        n_activities = len(self.env.activities)
        n_operators = len(self.env.OPERATORS)
        
        # Split decision variables
        activity_weights = x[:n_activities]
        operator_weights = x[n_activities:n_activities + n_operators]
        tau_weight = x[-1]
        
        # Normalize weights
        activity_weights = activity_weights / (activity_weights.sum() + 1e-10)
        operator_weights = operator_weights / (operator_weights.sum() + 1e-10)
        
        # Construct tree
        state = self.env.get_initial_state()
        
        for step in range(self.max_steps):
            if state.is_terminal():
                break
            
            valid_actions = self.env.get_valid_actions(state)
            if len(valid_actions) == 0:
                break
            
            # Compute action probabilities based on weights
            action_probs = []
            for action in valid_actions:
                if action.expansion_type == 'activity':
                    activity_idx = self.env.activities.index(action.value)
                    prob = activity_weights[activity_idx]
                elif action.expansion_type == 'operator':
                    operator_idx = self.env.OPERATORS.index(action.value)
                    prob = operator_weights[operator_idx]
                else:  # tau
                    prob = tau_weight
                
                action_probs.append(prob)
            
            # Normalize
            action_probs = np.array(action_probs)
            action_probs = action_probs / (action_probs.sum() + 1e-10)
            
            # Select action stochastically
            action_idx = np.random.choice(len(valid_actions), p=action_probs)
            action = valid_actions[action_idx]
            
            # Take action
            state = self.env.step(state, action)
        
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
        
        return state
    
    def _evaluate(self, x, out, *args, **kwargs):
        """
        Evaluate objective functions for decision variables.
        
        Args:
            x: (pop_size, n_var) decision variables
            out: Output dictionary
        """
        pop_size = x.shape[0]
        objectives = np.zeros((pop_size, self.n_obj))
        
        for i in range(pop_size):
            try:
                # Construct tree
                state = self._decode_and_construct(x[i])
                
                # Evaluate metrics
                metrics = calculate_all_metrics(state, self.log)
                
                # Convert to energy (we minimize energy)
                energy = metrics_to_energy(metrics)
                
                objectives[i] = energy
            
            except Exception as e:
                # If construction fails, assign high penalty
                objectives[i] = np.ones(self.n_obj) * 10.0
        
        out["F"] = objectives


class DifferentialEvolution:
    """
    Differential Evolution for multi-objective process discovery.
    
    Uses NSGA-II to find the Pareto front of process trees.
    """
    
    def __init__(
        self,
        env: ProcessTreeEnv,
        population_size: int = 100,
        n_generations: int = 50,
        crossover_prob: float = 0.9,
        mutation_prob: float = 0.1
    ):
        """
        Initialize DE.
        
        Args:
            env: Process tree environment
            population_size: Size of population
            n_generations: Number of generations
            crossover_prob: Crossover probability
            mutation_prob: Mutation probability
        """
        self.env = env
        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
    
    def discover_pareto_front(
        self,
        log: EventLog,
        max_steps: int = 50,
        n_runs: int = 1,
        verbose: bool = True
    ) -> Tuple[List[ProcessTreeState], np.ndarray, List[Dict]]:
        """
        Discover Pareto front using DE.
        
        Args:
            log: Event log
            max_steps: Maximum construction steps
            n_runs: Number of independent runs
            verbose: Print progress
        
        Returns:
            (pareto_trees, pareto_energies, pareto_metrics)
        """
        all_trees = []
        all_energies = []
        all_metrics = []
        
        for run in range(n_runs):
            if verbose:
                print(f"DE run {run + 1}/{n_runs}...")
            
            # Define problem
            problem = ProcessTreeProblem(
                env=self.env,
                log=log,
                max_steps=max_steps,
                n_objectives=4
            )
            
            # Define algorithm
            algorithm = NSGA2(
                pop_size=self.population_size,
                sampling=FloatRandomSampling(),
                crossover=SBX(prob=self.crossover_prob, eta=15),
                mutation=PM(prob=self.mutation_prob, eta=20),
                eliminate_duplicates=True
            )
            
            # Run optimization
            result = minimize(
                problem,
                algorithm,
                ('n_gen', self.n_generations),
                seed=run,
                verbose=verbose
            )
            
            # Extract solutions
            if result.X is not None:
                if result.X.ndim == 1:
                    # Single solution
                    result.X = result.X.reshape(1, -1)
                    result.F = result.F.reshape(1, -1)
                
                for i in range(len(result.X)):
                    try:
                        state = problem._decode_and_construct(result.X[i])
                        energy = result.F[i]
                        metrics = calculate_all_metrics(state, log)
                        
                        all_trees.append(state)
                        all_energies.append(energy)
                        all_metrics.append(metrics)
                    except:
                        continue
        
        if len(all_energies) == 0:
            return [], np.array([]), []
        
        # Extract Pareto front from all runs
        energies_array = np.stack(all_energies)
        pareto_front, pareto_indices = get_pareto_front(energies_array, minimize=True)
        
        pareto_trees = [all_trees[i] for i in pareto_indices]
        pareto_metrics = [all_metrics[i] for i in pareto_indices]
        
        if verbose:
            print(f"Found {len(pareto_trees)} solutions on Pareto front")
        
        return pareto_trees, pareto_front, pareto_metrics
    
    def discover_single(
        self,
        log: EventLog,
        preference: np.ndarray,
        max_steps: int = 50
    ) -> ProcessTreeState:
        """
        Discover a single tree optimized for specific preference.
        
        Args:
            log: Event log
            preference: Preference vector
            max_steps: Maximum construction steps
        
        Returns:
            Discovered ProcessTreeState
        """
        # Run DE and select solution closest to preference
        trees, energies, metrics = self.discover_pareto_front(
            log=log,
            max_steps=max_steps,
            n_runs=1,
            verbose=False
        )
        
        if len(trees) == 0:
            # Fallback to random construction
            return self.env.get_initial_state()
        
        # Find solution with minimum weighted energy
        weighted_energies = energies @ preference
        best_idx = np.argmin(weighted_energies)
        
        return trees[best_idx]

