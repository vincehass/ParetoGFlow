"""
GFlowNet Loss Functions.

Implements Trajectory Balance (TB) Loss:
L_TB(τ) = (log Z + Σ log P_F(s_{t+1}|s_t, w) - log R(x|w) - Σ log P_B(s_t|s_{t+1}, w))^2
"""

import torch
import torch.nn as nn
from typing import List, Optional
import numpy as np

from src.gflownet.trajectory import Trajectory


class TrajectoryBalanceLoss(nn.Module):
    """
    Trajectory Balance (TB) Loss for GFlowNet training.
    
    The TB loss ensures that the flow through each trajectory
    is conserved: forward flow × Z = backward flow × reward.
    """
    
    def __init__(self, epsilon: float = 1e-10):
        super().__init__()
        self.epsilon = epsilon
    
    def forward(
        self,
        log_Z: torch.Tensor,
        forward_log_probs: torch.Tensor,
        backward_log_probs: torch.Tensor,
        log_rewards: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute TB loss for a batch of trajectories.
        
        Args:
            log_Z: (batch_size,) - log partition function
            forward_log_probs: (batch_size, max_steps) - forward policy log probs
            backward_log_probs: (batch_size, max_steps) - backward policy log probs
            log_rewards: (batch_size,) - log of terminal rewards
        
        Returns:
            Scalar loss value
        """
        # Sum log probs over trajectory
        sum_forward_log_probs = forward_log_probs.sum(dim=-1)
        sum_backward_log_probs = backward_log_probs.sum(dim=-1)
        
        # TB equation: log Z + Σ log P_F = log R + Σ log P_B
        # Loss: squared difference
        forward_flow = log_Z + sum_forward_log_probs
        backward_flow = log_rewards + sum_backward_log_probs
        
        loss = (forward_flow - backward_flow) ** 2
        
        return loss.mean()
    
    def compute_detailed_loss(
        self,
        log_Z: torch.Tensor,
        forward_log_probs: torch.Tensor,
        backward_log_probs: torch.Tensor,
        log_rewards: torch.Tensor
    ) -> dict:
        """
        Compute loss and return detailed breakdown.
        """
        sum_forward_log_probs = forward_log_probs.sum(dim=-1)
        sum_backward_log_probs = backward_log_probs.sum(dim=-1)
        
        forward_flow = log_Z + sum_forward_log_probs
        backward_flow = log_rewards + sum_backward_log_probs
        
        imbalance = forward_flow - backward_flow
        loss = (imbalance ** 2).mean()
        
        return {
            'loss': loss,
            'mean_imbalance': imbalance.mean().item(),
            'abs_imbalance': torch.abs(imbalance).mean().item(),
            'mean_log_Z': log_Z.mean().item(),
            'mean_log_reward': log_rewards.mean().item(),
            'mean_forward_flow': forward_flow.mean().item(),
            'mean_backward_flow': backward_flow.mean().item()
        }


class SubTrajectoryBalanceLoss(nn.Module):
    """
    Sub-Trajectory Balance (SubTB) Loss.
    
    A more refined version that enforces balance at every step,
    not just the full trajectory.
    """
    
    def __init__(self, lambda_weight: float = 0.9):
        super().__init__()
        self.lambda_weight = lambda_weight
    
    def forward(
        self,
        log_Z: torch.Tensor,
        forward_log_probs: torch.Tensor,
        backward_log_probs: torch.Tensor,
        log_rewards: torch.Tensor,
        trajectory_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute SubTB loss.
        
        Args:
            log_Z: (batch_size,)
            forward_log_probs: (batch_size, max_steps)
            backward_log_probs: (batch_size, max_steps)
            log_rewards: (batch_size,)
            trajectory_lengths: (batch_size,) - actual length of each trajectory
        
        Returns:
            Scalar loss
        """
        batch_size, max_steps = forward_log_probs.shape
        
        total_loss = 0.0
        
        for i in range(batch_size):
            length = int(trajectory_lengths[i].item())
            
            # For each sub-trajectory from 0 to t
            for t in range(1, length + 1):
                # Forward flow up to t
                forward_flow = log_Z[i] + forward_log_probs[i, :t].sum()
                
                # Backward flow from t to end
                if t == length:
                    # Terminal: use reward
                    backward_flow = log_rewards[i] + backward_log_probs[i, t:length].sum()
                else:
                    # Non-terminal: use state flow (approximate)
                    backward_flow = backward_log_probs[i, t:length].sum()
                
                # Weighted by position (more weight on later steps)
                weight = self.lambda_weight ** (length - t)
                imbalance = (forward_flow - backward_flow) ** 2
                total_loss = total_loss + weight * imbalance
        
        return total_loss / batch_size


class DetailedBalanceLoss(nn.Module):
    """
    Detailed Balance (DB) Loss.
    
    Enforces balance at every state: F(s) = Σ_a P_F(a|s) * F(s').
    More strict than TB but harder to train.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(
        self,
        state_flows: torch.Tensor,
        next_state_flows: torch.Tensor,
        forward_probs: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute DB loss.
        
        Args:
            state_flows: (batch_size, max_steps) - flow at each state
            next_state_flows: (batch_size, max_steps) - flow at next states
            forward_probs: (batch_size, max_steps) - forward probabilities
        
        Returns:
            Scalar loss
        """
        # F(s) = P_F(a|s) * F(s')
        expected_flow = forward_probs * next_state_flows
        
        # Loss: squared difference
        loss = ((state_flows - expected_flow) ** 2).mean()
        
        return loss


class CombinedGFlowNetLoss(nn.Module):
    """
    Combined loss for ParetoGFlow training.
    
    Combines:
    1. Trajectory Balance loss for policy learning
    2. Energy prediction loss for the heuristic network
    """
    
    def __init__(
        self,
        tb_weight: float = 1.0,
        energy_weight: float = 0.5,
        entropy_weight: float = 0.01
    ):
        super().__init__()
        
        self.tb_loss = TrajectoryBalanceLoss()
        self.tb_weight = tb_weight
        self.energy_weight = energy_weight
        self.entropy_weight = entropy_weight
    
    def forward(
        self,
        # TB loss components
        log_Z: torch.Tensor,
        forward_log_probs: torch.Tensor,
        backward_log_probs: torch.Tensor,
        log_rewards: torch.Tensor,
        
        # Energy prediction components
        predicted_energies: Optional[torch.Tensor] = None,
        target_energies: Optional[torch.Tensor] = None,
        
        # Entropy regularization
        forward_probs: Optional[torch.Tensor] = None
    ) -> dict:
        """
        Compute combined loss.
        
        Returns:
            Dictionary with total loss and individual components
        """
        # Trajectory balance loss
        tb_loss = self.tb_loss(log_Z, forward_log_probs, backward_log_probs, log_rewards)
        
        total_loss = self.tb_weight * tb_loss
        
        losses = {
            'tb_loss': tb_loss.item(),
            'total_loss': total_loss.item()
        }
        
        # Energy prediction loss
        if predicted_energies is not None and target_energies is not None:
            energy_loss = torch.nn.functional.mse_loss(predicted_energies, target_energies)
            total_loss = total_loss + self.energy_weight * energy_loss
            losses['energy_loss'] = energy_loss.item()
        
        # Entropy regularization (encourage exploration)
        if forward_probs is not None and self.entropy_weight > 0:
            entropy = -(forward_probs * torch.log(forward_probs + 1e-10)).sum(dim=-1).mean()
            total_loss = total_loss - self.entropy_weight * entropy
            losses['entropy'] = entropy.item()
        
        losses['total_loss'] = total_loss.item()
        
        return {'loss': total_loss, 'losses': losses}


def prepare_trajectories_for_loss(
    trajectories: List[Trajectory],
    device: torch.device
) -> dict:
    """
    Prepare a batch of trajectories for loss computation.
    
    Handles variable-length trajectories by padding.
    
    Args:
        trajectories: List of Trajectory objects
        device: Device to place tensors on
    
    Returns:
        Dictionary of batched tensors
    """
    batch_size = len(trajectories)
    max_length = max(len(traj) for traj in trajectories)
    
    # Initialize tensors
    forward_log_probs = torch.zeros((batch_size, max_length), device=device)
    backward_log_probs = torch.zeros((batch_size, max_length), device=device)
    log_rewards = torch.zeros(batch_size, device=device)
    trajectory_lengths = torch.zeros(batch_size, dtype=torch.long, device=device)
    
    # Fill tensors
    for i, traj in enumerate(trajectories):
        length = len(traj)
        trajectory_lengths[i] = length
        
        if length > 0:
            forward_log_probs[i, :length] = torch.tensor(
                traj.forward_log_probs, 
                dtype=torch.float32, 
                device=device
            )
            backward_log_probs[i, :length] = torch.tensor(
                traj.backward_log_probs, 
                dtype=torch.float32, 
                device=device
            )
        
        # Log reward (avoid log(0))
        reward = max(traj.terminal_reward, 1e-10)
        log_rewards[i] = torch.log(torch.tensor(reward, dtype=torch.float32, device=device))
    
    return {
        'forward_log_probs': forward_log_probs,
        'backward_log_probs': backward_log_probs,
        'log_rewards': log_rewards,
        'trajectory_lengths': trajectory_lengths
    }

