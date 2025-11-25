"""
Trajectory Sampling and Management for GFlowNet.

A trajectory τ = (s_0, a_0, s_1, ..., a_{n-1}, s_n) represents a complete
construction sequence from initial state to terminal state.
"""

import torch
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

from src.env.process_tree import ProcessTreeEnv, ProcessTreeState, Action


@dataclass
class Transition:
    """Single transition (s, a, s', r)."""
    state: ProcessTreeState
    action: Action
    next_state: ProcessTreeState
    reward: float = 0.0
    done: bool = False
    
    # Additional info for GFlowNet training
    state_features: Optional[np.ndarray] = None
    action_idx: Optional[int] = None
    forward_log_prob: Optional[float] = None
    backward_log_prob: Optional[float] = None


@dataclass
class Trajectory:
    """
    Complete trajectory from initial to terminal state.
    
    Contains the full sequence of states, actions, and associated info.
    """
    states: List[ProcessTreeState] = field(default_factory=list)
    actions: List[Action] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    
    # Features for neural network
    state_features: List[np.ndarray] = field(default_factory=list)
    action_indices: List[int] = field(default_factory=list)
    
    # Log probabilities (for trajectory balance)
    forward_log_probs: List[float] = field(default_factory=list)
    backward_log_probs: List[float] = field(default_factory=list)
    
    # Final reward and metrics
    terminal_reward: float = 0.0
    terminal_energy: Optional[np.ndarray] = None
    metrics: Optional[dict] = None
    
    # Preference vector used for this trajectory
    preference: Optional[np.ndarray] = None
    
    def __len__(self):
        return len(self.actions)
    
    def add_transition(
        self,
        state: ProcessTreeState,
        action: Action,
        state_features: np.ndarray,
        action_idx: int,
        forward_log_prob: float,
        backward_log_prob: float = 0.0
    ):
        """Add a transition to the trajectory."""
        self.states.append(state)
        self.actions.append(action)
        self.state_features.append(state_features)
        self.action_indices.append(action_idx)
        self.forward_log_probs.append(forward_log_prob)
        self.backward_log_probs.append(backward_log_prob)
    
    def add_terminal_state(self, terminal_state: ProcessTreeState):
        """Add the final terminal state."""
        self.states.append(terminal_state)
    
    def set_terminal_reward(self, reward: float, energy: np.ndarray, metrics: dict):
        """Set the final reward and associated info."""
        self.terminal_reward = reward
        self.terminal_energy = energy
        self.metrics = metrics
    
    def to_tensors(self, device: torch.device = None) -> dict:
        """
        Convert trajectory to tensors for batch processing.
        
        Returns:
            Dictionary containing tensor versions of trajectory data
        """
        if device is None:
            device = torch.device('cpu')
        
        return {
            'state_features': torch.tensor(
                np.stack(self.state_features[:-1]), 
                dtype=torch.float32, 
                device=device
            ),
            'action_indices': torch.tensor(
                self.action_indices, 
                dtype=torch.long, 
                device=device
            ),
            'forward_log_probs': torch.tensor(
                self.forward_log_probs, 
                dtype=torch.float32, 
                device=device
            ),
            'backward_log_probs': torch.tensor(
                self.backward_log_probs, 
                dtype=torch.float32, 
                device=device
            ),
            'terminal_reward': torch.tensor(
                self.terminal_reward, 
                dtype=torch.float32, 
                device=device
            ),
            'terminal_energy': torch.tensor(
                self.terminal_energy, 
                dtype=torch.float32, 
                device=device
            ) if self.terminal_energy is not None else None,
            'preference': torch.tensor(
                self.preference, 
                dtype=torch.float32, 
                device=device
            ) if self.preference is not None else None,
        }


class TrajectorySampler:
    """
    Samples trajectories from the environment using a policy.
    """
    
    def __init__(
        self,
        env: ProcessTreeEnv,
        device: torch.device = None
    ):
        self.env = env
        self.device = device if device is not None else torch.device('cpu')
    
    def sample_trajectory(
        self,
        policy_fn,
        preference: np.ndarray,
        compute_reward_fn,
        max_steps: int = 100,
        temperature: float = 1.0,
        return_all_info: bool = True
    ) -> Trajectory:
        """
        Sample a complete trajectory using the given policy.
        
        Args:
            policy_fn: Function (state_features, preference) -> (action_idx, log_prob)
            preference: Preference vector for multi-objective optimization
            compute_reward_fn: Function (terminal_state) -> (reward, energy, metrics)
            max_steps: Maximum number of steps
            temperature: Sampling temperature
            return_all_info: Whether to compute and return all trajectory info
        
        Returns:
            Complete Trajectory object
        """
        trajectory = Trajectory()
        trajectory.preference = preference
        
        # Start from initial state
        state = self.env.get_initial_state()
        
        for step in range(max_steps):
            # Check if terminal
            if state.is_terminal():
                break
            
            # Get state features
            state_features = self.env.state_to_tensor(state)
            
            # Sample action from policy
            valid_actions = self.env.get_valid_actions(state)
            if len(valid_actions) == 0:
                break
            
            action_idx, forward_log_prob = policy_fn(
                state_features, 
                preference, 
                temperature=temperature
            )
            
            # Get the actual action
            action = self.env.index_to_action(action_idx, state)
            
            # Compute backward log prob (for trajectory balance)
            # For now, use uniform backward (can be learned)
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
        
        # Compute terminal reward
        if return_all_info and state.is_terminal():
            reward, energy, metrics = compute_reward_fn(state, preference)
            trajectory.set_terminal_reward(reward, energy, metrics)
        
        return trajectory
    
    def sample_batch(
        self,
        policy_fn,
        preferences: np.ndarray,
        compute_reward_fn,
        batch_size: int,
        max_steps: int = 100,
        temperature: float = 1.0
    ) -> List[Trajectory]:
        """
        Sample a batch of trajectories with different preferences.
        
        Args:
            policy_fn: Policy function
            preferences: (batch_size, n_objectives)
            compute_reward_fn: Reward computation function
            batch_size: Number of trajectories to sample
            max_steps: Maximum steps per trajectory
            temperature: Sampling temperature
        
        Returns:
            List of Trajectory objects
        """
        trajectories = []
        
        for i in range(batch_size):
            pref = preferences[i]
            traj = self.sample_trajectory(
                policy_fn=policy_fn,
                preference=pref,
                compute_reward_fn=compute_reward_fn,
                max_steps=max_steps,
                temperature=temperature
            )
            trajectories.append(traj)
        
        return trajectories


class TrajectoryBuffer:
    """
    Replay buffer for storing and sampling trajectories.
    """
    
    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.trajectories: List[Trajectory] = []
        self.position = 0
    
    def add(self, trajectory: Trajectory):
        """Add a trajectory to the buffer."""
        if len(self.trajectories) < self.capacity:
            self.trajectories.append(trajectory)
        else:
            self.trajectories[self.position] = trajectory
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> List[Trajectory]:
        """Sample a batch of trajectories."""
        if len(self.trajectories) < batch_size:
            return self.trajectories.copy()
        
        indices = np.random.choice(len(self.trajectories), batch_size, replace=False)
        return [self.trajectories[i] for i in indices]
    
    def get_all(self) -> List[Trajectory]:
        """Get all trajectories."""
        return self.trajectories.copy()
    
    def __len__(self):
        return len(self.trajectories)
    
    def clear(self):
        """Clear the buffer."""
        self.trajectories = []
        self.position = 0
    
    def get_pareto_front(self) -> Tuple[List[Trajectory], np.ndarray]:
        """
        Extract trajectories on the Pareto front.
        
        Returns:
            (pareto_trajectories, pareto_energies)
        """
        if len(self.trajectories) == 0:
            return [], np.array([])
        
        # Collect energies
        energies = []
        valid_trajectories = []
        
        for traj in self.trajectories:
            if traj.terminal_energy is not None:
                energies.append(traj.terminal_energy)
                valid_trajectories.append(traj)
        
        if len(energies) == 0:
            return [], np.array([])
        
        energies = np.stack(energies)
        
        # Find Pareto front (minimization)
        from src.utils.pareto import get_pareto_front
        pareto_front, pareto_indices = get_pareto_front(energies, minimize=True)
        
        pareto_trajectories = [valid_trajectories[i] for i in pareto_indices]
        
        return pareto_trajectories, pareto_front

