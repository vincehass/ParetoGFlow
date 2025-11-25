"""
GFlowNet Agent for Process Tree Discovery.

Integrates the policy networks, energy predictor, and sampling strategy.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple, List, Callable

from src.env.process_tree import ProcessTreeEnv, ProcessTreeState, Action
from src.models.policy import GFlowNetPolicies
from src.models.energy import EnergyPredictorNetwork, SoftPredictiveFilter
from src.gflownet.trajectory import Trajectory, TrajectorySampler
from src.utils.metrics import calculate_all_metrics, metrics_to_energy, energy_to_reward


class GFlowNetAgent:
    """
    GFlowNet Agent for multi-objective process discovery.
    
    Combines forward/backward policies, energy prediction, and
    soft predictive filtering to sample diverse high-quality process trees.
    """
    
    def __init__(
        self,
        env: ProcessTreeEnv,
        policies: GFlowNetPolicies,
        energy_predictor: EnergyPredictorNetwork,
        device: torch.device = None,
        use_energy_filter: bool = True,
        beta_min: float = 0.1,
        beta_max: float = 10.0
    ):
        self.env = env
        self.policies = policies
        self.energy_predictor = energy_predictor
        self.device = device if device is not None else torch.device('cpu')
        self.use_energy_filter = use_energy_filter
        
        # Soft predictive filter
        self.filter = SoftPredictiveFilter(beta_min=beta_min, beta_max=beta_max)
        
        # Move models to device
        self.policies.to(self.device)
        self.energy_predictor.to(self.device)
        
        # Sampler
        self.sampler = TrajectorySampler(env, device=self.device)
    
    def _state_to_features(self, state: ProcessTreeState) -> torch.Tensor:
        """Convert state to feature tensor."""
        features = self.env.state_to_tensor(state)
        return torch.tensor(features, dtype=torch.float32, device=self.device).unsqueeze(0)
    
    def _get_action_mask(self, state: ProcessTreeState) -> torch.Tensor:
        """Create action mask for valid actions."""
        valid_actions = self.env.get_valid_actions(state)
        mask = torch.zeros(self.policies.forward_policy.max_actions, dtype=torch.bool, device=self.device)
        
        for action in valid_actions:
            action_idx = self.env.action_to_index(action, state)
            if action_idx >= 0 and action_idx < len(mask):
                mask[action_idx] = True
        
        return mask.unsqueeze(0)
    
    def select_action(
        self,
        state: ProcessTreeState,
        preference: np.ndarray,
        temperature: float = 1.0,
        use_energy_filter: bool = None,
        return_all_probs: bool = False
    ) -> Tuple[int, float, Optional[torch.Tensor]]:
        """
        Select an action using the policy (with optional energy filtering).
        
        Args:
            state: Current state
            preference: Preference vector (n_objectives,)
            temperature: Sampling temperature
            use_energy_filter: Whether to use energy-based filtering
            return_all_probs: Whether to return all action probabilities
        
        Returns:
            (action_idx, log_prob, [all_probs])
        """
        if use_energy_filter is None:
            use_energy_filter = self.use_energy_filter
        
        self.policies.eval()
        self.energy_predictor.eval()
        
        with torch.no_grad():
            # Get state features
            state_features = self._state_to_features(state)
            preference_tensor = torch.tensor(
                preference, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            
            # Get action mask
            action_mask = self._get_action_mask(state)
            
            # Get policy probabilities
            log_probs = self.policies.forward_log_probs(
                state_features, preference_tensor, action_mask
            )
            probs = torch.exp(log_probs)
            
            # Apply energy filter if enabled
            if use_energy_filter:
                # Get valid action indices
                valid_action_indices = torch.where(action_mask[0])[0]
                
                # Predict energies for all valid actions
                Q_energies = torch.zeros_like(probs[0])
                
                if len(valid_action_indices) > 0:
                    # Batch predict energies
                    valid_indices_batch = valid_action_indices.unsqueeze(0)
                    predicted_energies = self.energy_predictor.predict_batch(
                        state_features, valid_indices_batch
                    )[0]  # (n_valid_actions, n_objectives)
                    
                    # Compute Q values: w · E_hat
                    Q_values = torch.sum(
                        preference_tensor[0].unsqueeze(0) * predicted_energies,
                        dim=-1
                    )
                    
                    Q_energies[valid_action_indices] = Q_values
                
                # Apply filter
                depth = state.get_tree_size()
                filter_probs = self.filter.filter_actions(
                    Q_energies.unsqueeze(0),
                    depth=depth,
                    temperature=temperature
                )
                
                # Combine policy and filter
                combined_probs = probs * filter_probs
                combined_probs = combined_probs / (combined_probs.sum(dim=-1, keepdim=True) + 1e-10)
                
                probs = combined_probs
            
            # Sample action
            action_idx = torch.multinomial(probs[0], num_samples=1).item()
            log_prob = torch.log(probs[0, action_idx] + 1e-10).item()
            
            if return_all_probs:
                return action_idx, log_prob, probs[0]
            else:
                return action_idx, log_prob, None
    
    def sample_trajectory(
        self,
        preference: np.ndarray,
        log_data,
        max_steps: int = 100,
        temperature: float = 1.0,
        use_energy_filter: bool = None
    ) -> Trajectory:
        """
        Sample a complete trajectory using the agent's policy.
        
        Args:
            preference: Preference vector for multi-objective optimization
            log_data: Event log for metric computation
            max_steps: Maximum number of steps
            temperature: Sampling temperature
            use_energy_filter: Whether to use energy-based filtering
        
        Returns:
            Complete trajectory
        """
        if use_energy_filter is None:
            use_energy_filter = self.use_energy_filter
        
        trajectory = Trajectory()
        trajectory.preference = preference
        
        state = self.env.get_initial_state()
        
        for step in range(max_steps):
            if state.is_terminal():
                break
            
            # Get state features
            state_features = self.env.state_to_tensor(state)
            
            # Select action
            action_idx, forward_log_prob, _ = self.select_action(
                state, preference, temperature, use_energy_filter
            )
            
            # Get the actual action
            valid_actions = self.env.get_valid_actions(state)
            if action_idx >= len(valid_actions):
                break
            
            action = self.env.index_to_action(action_idx, state)
            
            # Compute backward log prob (uniform for now)
            backward_log_prob = -np.log(len(valid_actions))
            
            # Take action
            next_state = self.env.step(state, action)
            
            # Add to trajectory
            trajectory.add_transition(
                state=state,
                action=action,
                state_features=state_features,
                action_idx=action_idx,
                forward_log_prob=forward_log_prob,
                backward_log_prob=backward_log_prob
            )
            
            state = next_state
        
        # Add terminal state
        trajectory.add_terminal_state(state)
        
        # Compute reward if terminal
        if state.is_terminal():
            metrics = calculate_all_metrics(state, log_data)
            energy = metrics_to_energy(metrics)
            reward = energy_to_reward(energy, preference)
            
            trajectory.set_terminal_reward(reward, energy, metrics)
        
        return trajectory
    
    def sample_batch(
        self,
        preferences: np.ndarray,
        log_data,
        batch_size: int,
        max_steps: int = 100,
        temperature: float = 1.0,
        use_energy_filter: bool = None
    ) -> List[Trajectory]:
        """
        Sample a batch of trajectories.
        
        Args:
            preferences: (batch_size, n_objectives)
            log_data: Event log
            batch_size: Number of trajectories
            max_steps: Maximum steps per trajectory
            temperature: Sampling temperature
            use_energy_filter: Whether to use energy filtering
        
        Returns:
            List of trajectories
        """
        trajectories = []
        
        for i in range(batch_size):
            traj = self.sample_trajectory(
                preference=preferences[i],
                log_data=log_data,
                max_steps=max_steps,
                temperature=temperature,
                use_energy_filter=use_energy_filter
            )
            trajectories.append(traj)
        
        return trajectories
    
    def evaluate_state_value(
        self,
        state: ProcessTreeState,
        preference: np.ndarray
    ) -> float:
        """
        Evaluate the expected value of a state under the current policy.
        
        Uses energy prediction as a heuristic.
        """
        self.energy_predictor.eval()
        
        with torch.no_grad():
            state_features = self._state_to_features(state)
            preference_tensor = torch.tensor(
                preference, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            
            # Get best action's predicted energy
            valid_actions = self.env.get_valid_actions(state)
            if len(valid_actions) == 0:
                return 0.0
            
            action_indices = torch.tensor(
                [self.env.action_to_index(a, state) for a in valid_actions],
                dtype=torch.long,
                device=self.device
            ).unsqueeze(0)
            
            # Predict energies
            energies = self.energy_predictor.predict_batch(
                state_features, action_indices
            )[0]
            
            # Compute Q values
            Q_values = torch.sum(
                preference_tensor[0].unsqueeze(0) * energies,
                dim=-1
            )
            
            # Best Q value (lower is better for energy)
            best_energy = Q_values.min().item()
            
            # Convert to value (higher is better)
            value = np.exp(-best_energy)
            
            return value
    
    def get_policy_distribution(
        self,
        state: ProcessTreeState,
        preference: np.ndarray
    ) -> Tuple[List[Action], np.ndarray]:
        """
        Get the full policy distribution over actions.
        
        Returns:
            (actions, probabilities)
        """
        valid_actions = self.env.get_valid_actions(state)
        if len(valid_actions) == 0:
            return [], np.array([])
        
        _, _, probs = self.select_action(
            state, preference, temperature=1.0, return_all_probs=True
        )
        
        # Extract probabilities for valid actions
        action_probs = []
        for action in valid_actions:
            action_idx = self.env.action_to_index(action, state)
            action_probs.append(probs[action_idx].item())
        
        action_probs = np.array(action_probs)
        action_probs = action_probs / action_probs.sum()  # Renormalize
        
        return valid_actions, action_probs
    
    def set_training_mode(self, mode: bool = True):
        """Set training mode for all networks."""
        if mode:
            self.policies.train()
            self.energy_predictor.train()
        else:
            self.policies.eval()
            self.energy_predictor.eval()
    
    def save(self, path: str):
        """Save agent state."""
        torch.save({
            'policies': self.policies.state_dict(),
            'energy_predictor': self.energy_predictor.state_dict()
        }, path)
    
    def load(self, path: str):
        """Load agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policies.load_state_dict(checkpoint['policies'])
        self.energy_predictor.load_state_dict(checkpoint['energy_predictor'])

