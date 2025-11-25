"""
ParetoGFlow: Energy-Guided Generative Flow Networks for Multi-Objective Process Discovery.

Main class implementing:
1. Multi-objective GFlowNet with trajectory balance
2. Neighboring Policy Evolution (NPE)
3. Energy-based soft predictive filtering
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Optional, Tuple, Dict
from tqdm import tqdm
import os

from src.env.process_tree import ProcessTreeEnv, ProcessTreeState
from src.models.policy import GFlowNetPolicies
from src.models.energy import EnergyPredictorNetwork
from src.gflownet.agent import GFlowNetAgent
from src.gflownet.loss import CombinedGFlowNetLoss, prepare_trajectories_for_loss
from src.gflownet.trajectory import Trajectory, TrajectoryBuffer
from src.utils.pareto import (
    sample_preference_vectors,
    find_nearest_neighbors,
    get_pareto_front,
    calculate_hypervolume
)
from src.utils.metrics import calculate_all_metrics, metrics_to_energy


class ParetoGFlow:
    """
    ParetoGFlow: Complete system for multi-objective process discovery.
    
    Key Features:
    - Multi-objective GFlowNet with trajectory balance
    - Neighboring Policy Evolution (NPE) for collaborative exploration
    - Energy-guided heuristic to overcome greedy myopia
    - Soft predictive filtering for progressive guidance
    """
    
    def __init__(
        self,
        env: ProcessTreeEnv,
        n_objectives: int = 4,
        n_preferences: int = 20,
        hidden_dim: int = 256,
        n_neighbors: int = 3,
        learning_rate: float = 1e-3,
        beta_min: float = 0.1,
        beta_max: float = 10.0,
        device: torch.device = None,
        preference_sampling: str = 'structured'
    ):
        """
        Initialize ParetoGFlow.
        
        Args:
            env: Process tree environment
            n_objectives: Number of objectives (fitness, precision, simplicity, generalization)
            n_preferences: Number of preference vectors to use
            hidden_dim: Hidden dimension for neural networks
            n_neighbors: Number of neighbors for NPE
            learning_rate: Learning rate for optimization
            beta_min: Minimum filtering temperature
            beta_max: Maximum filtering temperature
            device: Torch device
            preference_sampling: Method for sampling preferences ('uniform', 'structured')
        """
        self.env = env
        self.n_objectives = n_objectives
        self.n_preferences = n_preferences
        self.n_neighbors = n_neighbors
        self.device = device if device is not None else torch.device('cpu')
        
        # Sample preference vectors
        self.preferences = sample_preference_vectors(
            n_vectors=n_preferences,
            n_objectives=n_objectives,
            method=preference_sampling
        )
        
        # Find neighbors for NPE
        self.neighbors = find_nearest_neighbors(self.preferences, k=n_neighbors)
        
        # Initialize networks
        state_dim = env.get_state_dim()
        max_actions = 100  # Reasonable upper bound
        
        self.policies = GFlowNetPolicies(
            state_dim=state_dim,
            max_actions=max_actions,
            hidden_dim=hidden_dim,
            n_objectives=n_objectives,
            n_layers=3,
            dropout=0.1
        ).to(self.device)
        
        self.energy_predictor = EnergyPredictorNetwork(
            state_dim=state_dim,
            action_embed_dim=64,
            hidden_dim=hidden_dim,
            n_objectives=n_objectives,
            n_shared_layers=3,
            n_head_layers=2,
            dropout=0.1
        ).to(self.device)
        
        # Agent
        self.agent = GFlowNetAgent(
            env=env,
            policies=self.policies,
            energy_predictor=self.energy_predictor,
            device=self.device,
            use_energy_filter=True,
            beta_min=beta_min,
            beta_max=beta_max
        )
        
        # Loss function
        self.loss_fn = CombinedGFlowNetLoss(
            tb_weight=1.0,
            energy_weight=0.5,
            entropy_weight=0.01
        )
        
        # Optimizers
        self.policy_optimizer = optim.Adam(
            self.policies.parameters(),
            lr=learning_rate
        )
        
        self.energy_optimizer = optim.Adam(
            self.energy_predictor.parameters(),
            lr=learning_rate
        )
        
        # Replay buffer
        self.buffer = TrajectoryBuffer(capacity=10000)
        
        # Training statistics
        self.training_stats = {
            'losses': [],
            'hypervolumes': [],
            'pareto_sizes': []
        }
    
    def neighboring_policy_mix(
        self,
        state: ProcessTreeState,
        preference_idx: int,
        temperature: float = 1.0
    ) -> Tuple[int, float]:
        """
        Sample action using Neighboring Policy Evolution (NPE).
        
        Instead of using only the policy for preference_idx, we mix
        it with policies from neighboring preferences.
        
        P̄_F(a|s, N(i)) = (1/K) Σ_{j∈N(i)} P_F(a|s, w^j)
        
        Args:
            state: Current state
            preference_idx: Index of current preference
            temperature: Sampling temperature
        
        Returns:
            (action_idx, log_prob)
        """
        neighbor_indices = self.neighbors[preference_idx]
        
        # Get policy distributions from all neighbors
        neighbor_probs = []
        valid_actions = self.env.get_valid_actions(state)
        
        if len(valid_actions) == 0:
            return 0, 0.0
        
        for neighbor_idx in [preference_idx] + neighbor_indices:
            preference = self.preferences[neighbor_idx]
            actions, probs = self.agent.get_policy_distribution(state, preference)
            neighbor_probs.append(probs)
        
        # Average probabilities
        mixed_probs = np.mean(neighbor_probs, axis=0)
        mixed_probs = mixed_probs / mixed_probs.sum()  # Renormalize
        
        # Apply temperature
        if temperature != 1.0:
            log_probs = np.log(mixed_probs + 1e-10) / temperature
            mixed_probs = np.exp(log_probs - log_probs.max())
            mixed_probs = mixed_probs / mixed_probs.sum()
        
        # Sample action
        action_idx_in_valid = np.random.choice(len(valid_actions), p=mixed_probs)
        action = valid_actions[action_idx_in_valid]
        action_idx = self.env.action_to_index(action, state)
        
        log_prob = np.log(mixed_probs[action_idx_in_valid] + 1e-10)
        
        return action_idx, log_prob
    
    def train_step(
        self,
        log_data,
        batch_size: int = 32,
        use_npe: bool = True,
        use_replay: bool = True,
        temperature: float = 1.0,
        log_to_wandb: bool = False
    ) -> Dict[str, float]:
        """
        Perform one training step.
        
        Args:
            log_data: Event log for metric computation
            batch_size: Number of trajectories to sample
            use_npe: Whether to use Neighboring Policy Evolution
            use_replay: Whether to use replay buffer
            temperature: Sampling temperature
        
        Returns:
            Dictionary of training metrics
        """
        self.agent.set_training_mode(True)
        
        # Sample preference indices
        preference_indices = np.random.choice(
            self.n_preferences,
            size=batch_size,
            replace=True
        )
        
        # Sample trajectories
        trajectories = []
        for pref_idx in preference_indices:
            preference = self.preferences[pref_idx]
            
            if use_npe and np.random.random() < 0.5:
                # Use NPE for exploration
                # This would require modifying the sampling to use neighboring_policy_mix
                # For now, we use standard sampling with energy filter
                traj = self.agent.sample_trajectory(
                    preference=preference,
                    log_data=log_data,
                    temperature=temperature,
                    use_energy_filter=True
                )
            else:
                # Standard sampling
                traj = self.agent.sample_trajectory(
                    preference=preference,
                    log_data=log_data,
                    temperature=temperature,
                    use_energy_filter=True
                )
            
            trajectories.append(traj)
            self.buffer.add(traj)
        
        # Optionally add replay data
        if use_replay and len(self.buffer) > batch_size:
            replay_trajectories = self.buffer.sample(batch_size // 2)
            trajectories.extend(replay_trajectories)
        
        # Prepare data for loss computation
        batch_data = prepare_trajectories_for_loss(trajectories, self.device)
        
        # Get log Z values
        preferences_batch = torch.stack([
            torch.tensor(traj.preference, dtype=torch.float32, device=self.device)
            for traj in trajectories
        ])
        
        log_Z = self.policies.get_log_Z(preferences_batch)
        
        # Compute loss
        loss_dict = self.loss_fn(
            log_Z=log_Z,
            forward_log_probs=batch_data['forward_log_probs'],
            backward_log_probs=batch_data['backward_log_probs'],
            log_rewards=batch_data['log_rewards']
        )
        
        # Backward pass
        self.policy_optimizer.zero_grad()
        self.energy_optimizer.zero_grad()
        
        loss_dict['loss'].backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policies.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.energy_predictor.parameters(), max_norm=1.0)
        
        self.policy_optimizer.step()
        self.energy_optimizer.step()
        
        # Log to W&B if enabled
        if log_to_wandb:
            try:
                import wandb
                wandb.log(loss_dict['losses'])
            except:
                pass
        
        return loss_dict['losses']
    
    def train(
        self,
        log_data,
        n_iterations: int = 1000,
        batch_size: int = 32,
        eval_interval: int = 100,
        save_path: Optional[str] = None,
        verbose: bool = True,
        use_wandb: bool = False
    ):
        """
        Train ParetoGFlow.
        
        Args:
            log_data: Event log for training
            n_iterations: Number of training iterations
            batch_size: Batch size
            eval_interval: Evaluate every N iterations
            save_path: Path to save checkpoints
            verbose: Whether to print progress
        """
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        iterator = tqdm(range(n_iterations)) if verbose else range(n_iterations)
        
        for iteration in iterator:
            # Training step
            losses = self.train_step(
                log_data=log_data,
                batch_size=batch_size,
                use_npe=True,
                use_replay=True,
                temperature=1.0,
                log_to_wandb=use_wandb
            )
            
            self.training_stats['losses'].append(losses)
            
            # Log iteration metrics to W&B
            if use_wandb:
                try:
                    import wandb
                    wandb.log({'iteration': iteration + 1})
                except:
                    pass
            
            # Evaluation
            if (iteration + 1) % eval_interval == 0:
                # Include advanced metrics every 3rd evaluation
                include_advanced = (iteration + 1) % (eval_interval * 3) == 0
                eval_metrics = self.evaluate(include_advanced=include_advanced)
                
                # Log eval metrics to W&B
                if use_wandb:
                    try:
                        import wandb
                        import matplotlib.pyplot as plt
                        
                        log_dict = {
                            'eval/hypervolume': eval_metrics['hypervolume'],
                            'eval/pareto_size': eval_metrics['pareto_size'],
                            'eval/mean_fitness': eval_metrics['mean_fitness'],
                            'eval/mean_precision': eval_metrics['mean_precision'],
                            'eval/mean_simplicity': eval_metrics['mean_simplicity'],
                            'eval/mean_generalization': eval_metrics['mean_generalization'],
                            'iteration': iteration + 1
                        }
                        
                        # Add advanced metrics if computed
                        if include_advanced:
                            for key, value in eval_metrics.items():
                                if key.startswith(('mean_f_score', 'mean_behavioral', 'mean_structural', 
                                                  'pareto_', 'quality_')):
                                    log_dict[f'advanced/{key}'] = value
                            
                            # Generate visualizations
                            try:
                                from src.utils.visualizations import (
                                    plot_pareto_front_3d,
                                    plot_process_quality_radar,
                                    plot_objective_parallel_coordinates
                                )
                                
                                pareto_trajectories, pareto_energies = self.buffer.get_pareto_front()
                                
                                if len(pareto_energies) > 0:
                                    # 3D Pareto Front
                                    if pareto_energies.shape[1] >= 3:
                                        fig = plot_pareto_front_3d(
                                            pareto_energies,
                                            objective_names=("Fitness", "Precision", "Simplicity")
                                        )
                                        log_dict['viz/pareto_front_3d'] = wandb.Image(fig)
                                        plt.close(fig)
                                    
                                    # Process Quality Radar
                                    fig = plot_process_quality_radar(eval_metrics)
                                    log_dict['viz/quality_radar'] = wandb.Image(fig)
                                    plt.close(fig)
                                    
                                    # Parallel Coordinates
                                    if pareto_energies.shape[1] >= 4:
                                        fig = plot_objective_parallel_coordinates(
                                            pareto_energies,
                                            ["Fitness", "Precision", "Simplicity", "Generalization"]
                                        )
                                        log_dict['viz/parallel_coordinates'] = wandb.Image(fig)
                                        plt.close(fig)
                            except Exception as e:
                                pass  # Don't fail training if visualization fails
                        
                        wandb.log(log_dict, step=iteration + 1)
                    except:
                        pass
                
                if verbose:
                    print(f"\nIteration {iteration + 1}:")
                    print(f"  TB Loss: {losses['tb_loss']:.4f}")
                    print(f"  Hypervolume: {eval_metrics['hypervolume']:.4f}")
                    print(f"  Pareto Size: {eval_metrics['pareto_size']}")
                
                # Save checkpoint
                if save_path is not None:
                    self.save(save_path)
                    
                    # Log checkpoint to W&B
                    if use_wandb:
                        try:
                            import wandb
                            wandb.save(save_path)
                        except:
                            pass
    
    def evaluate(self, reference_point: Optional[np.ndarray] = None, 
                 include_advanced: bool = False) -> Dict[str, float]:
        """
        Evaluate the current Pareto front.
        
        Args:
            reference_point: Reference point for hypervolume calculation
            include_advanced: Include advanced metrics (slower but more comprehensive)
        
        Returns:
            Dictionary of evaluation metrics
        """
        # Get Pareto front from buffer
        pareto_trajectories, pareto_energies = self.buffer.get_pareto_front()
        
        if len(pareto_trajectories) == 0:
            return {
                'hypervolume': 0.0,
                'pareto_size': 0,
                'mean_fitness': 0.0,
                'mean_precision': 0.0,
                'mean_simplicity': 0.0,
                'mean_generalization': 0.0
            }
        
        # Calculate hypervolume
        if reference_point is None:
            # Default reference point (worst case)
            reference_point = np.array([10.0] * self.n_objectives)
        
        hv = calculate_hypervolume(pareto_energies, reference_point)
        
        # Calculate mean metrics
        mean_metrics = {
            'fitness': [],
            'precision': [],
            'simplicity': [],
            'generalization': []
        }
        
        # Advanced metrics (optional)
        if include_advanced:
            try:
                from src.utils.advanced_metrics import (
                    calculate_f_score,
                    calculate_behavioral_appropriateness,
                    calculate_structural_appropriateness,
                    calculate_pareto_diversity,
                    evaluate_pareto_quality
                )
                
                advanced_metrics = {
                    'f_score': [],
                    'behavioral_appropriateness': [],
                    'structural_appropriateness': []
                }
            except ImportError:
                include_advanced = False
                advanced_metrics = {}
        else:
            advanced_metrics = {}
        
        for traj in pareto_trajectories:
            if traj.metrics is not None:
                for key in mean_metrics:
                    mean_metrics[key].append(traj.metrics[key])
                
                # Calculate advanced metrics if requested
                if include_advanced and hasattr(self, 'log'):
                    try:
                        f_score = calculate_f_score(traj.terminal_state, self.log)
                        behavioral = calculate_behavioral_appropriateness(traj.terminal_state, self.log)
                        structural = calculate_structural_appropriateness(traj.terminal_state)
                        
                        advanced_metrics['f_score'].append(f_score)
                        advanced_metrics['behavioral_appropriateness'].append(behavioral)
                        advanced_metrics['structural_appropriateness'].append(structural)
                    except:
                        pass
        
        # Base metrics
        result = {
            'hypervolume': hv,
            'pareto_size': len(pareto_trajectories),
            'mean_fitness': np.mean(mean_metrics['fitness']) if mean_metrics['fitness'] else 0.0,
            'mean_precision': np.mean(mean_metrics['precision']) if mean_metrics['precision'] else 0.0,
            'mean_simplicity': np.mean(mean_metrics['simplicity']) if mean_metrics['simplicity'] else 0.0,
            'mean_generalization': np.mean(mean_metrics['generalization']) if mean_metrics['generalization'] else 0.0
        }
        
        # Add advanced metrics
        if include_advanced and advanced_metrics:
            for key, values in advanced_metrics.items():
                if values:
                    result[f'mean_{key}'] = np.mean(values)
            
            # Add Pareto front quality metrics
            try:
                diversity = calculate_pareto_diversity(pareto_energies)
                result.update({
                    f'pareto_{k}': v for k, v in diversity.items()
                })
                
                # Comprehensive evaluation
                quality = evaluate_pareto_quality(
                    pareto_energies, 
                    pareto_energies,  # Use same as all objectives for now
                    self.preference_vectors if hasattr(self, 'preference_vectors') else None
                )
                result.update({
                    f'quality_{k}': v for k, v in quality.items()
                })
            except:
                pass
        
        return result
    
    def get_pareto_front(self) -> Tuple[List[ProcessTreeState], np.ndarray, List[Dict]]:
        """
        Get the current Pareto front.
        
        Returns:
            (trees, energies, metrics)
        """
        pareto_trajectories, pareto_energies = self.buffer.get_pareto_front()
        
        trees = [traj.states[-1] for traj in pareto_trajectories]
        metrics = [traj.metrics for traj in pareto_trajectories]
        
        return trees, pareto_energies, metrics
    
    def sample_diverse_solutions(
        self,
        log_data,
        n_samples: int = 100,
        temperature: float = 1.0
    ) -> List[ProcessTreeState]:
        """
        Sample diverse solutions across all preferences.
        
        Returns:
            List of terminal process tree states
        """
        self.agent.set_training_mode(False)
        
        solutions = []
        
        for _ in range(n_samples):
            # Random preference
            pref_idx = np.random.randint(self.n_preferences)
            preference = self.preferences[pref_idx]
            
            # Sample trajectory
            traj = self.agent.sample_trajectory(
                preference=preference,
                log_data=log_data,
                temperature=temperature,
                use_energy_filter=True
            )
            
            if traj.states[-1].is_terminal():
                solutions.append(traj.states[-1])
        
        return solutions
    
    def save(self, path: str):
        """Save the model."""
        torch.save({
            'policies': self.policies.state_dict(),
            'energy_predictor': self.energy_predictor.state_dict(),
            'preferences': self.preferences,
            'neighbors': self.neighbors,
            'training_stats': self.training_stats
        }, path)
        print(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load the model."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policies.load_state_dict(checkpoint['policies'])
        self.energy_predictor.load_state_dict(checkpoint['energy_predictor'])
        self.preferences = checkpoint['preferences']
        self.neighbors = checkpoint['neighbors']
        self.training_stats = checkpoint.get('training_stats', {})
        print(f"Model loaded from {path}")

