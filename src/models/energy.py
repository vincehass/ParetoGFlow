"""
Multi-Head Energy Prediction Network.

The key innovation: predicts the final energy vector E(x) for all objectives
from intermediate state s and action a, providing a global heuristic
to overcome greedy myopia.

E_hat(s, a; θ) → [E_fitness, E_precision, E_simplicity, E_generalization]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class EnergyPredictorNetwork(nn.Module):
    """
    Multi-head energy predictor for ParetoGFlow.
    
    Predicts the final quality metrics (as energy) from intermediate states.
    This allows the agent to look ahead and avoid greedy local optima.
    
    Architecture:
    1. State-action encoder
    2. Shared trunk
    3. Multiple output heads (one per objective)
    """
    
    def __init__(
        self,
        state_dim: int,
        action_embed_dim: int = 64,
        hidden_dim: int = 256,
        n_objectives: int = 4,
        n_shared_layers: int = 3,
        n_head_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_embed_dim = action_embed_dim
        self.hidden_dim = hidden_dim
        self.n_objectives = n_objectives
        
        # State encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Action embedder (simple, since actions are categorical)
        # We'll use embedding for action indices
        self.action_embedder = nn.Embedding(1000, action_embed_dim)  # Max 1000 action types
        
        # Shared trunk (processes state + action)
        trunk_layers = []
        input_dim = hidden_dim + action_embed_dim
        
        for i in range(n_shared_layers):
            if i == 0:
                trunk_layers.extend([
                    nn.Linear(input_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
            else:
                trunk_layers.extend([
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
        
        self.shared_trunk = nn.Sequential(*trunk_layers)
        
        # Per-objective heads
        self.objective_heads = nn.ModuleList()
        for _ in range(n_objectives):
            head_layers = []
            for j in range(n_head_layers):
                if j == 0:
                    head_layers.extend([
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.ReLU(),
                        nn.Dropout(dropout)
                    ])
                else:
                    head_layers.extend([
                        nn.Linear(hidden_dim // 2, hidden_dim // 2),
                        nn.ReLU(),
                        nn.Dropout(dropout)
                    ])
            
            # Output layer: predict energy (positive scalar)
            head_layers.append(nn.Linear(hidden_dim // 2, 1))
            head_layers.append(nn.Softplus())  # Ensure positive energy
            
            self.objective_heads.append(nn.Sequential(*head_layers))
    
    def forward(
        self,
        state_features: torch.Tensor,
        action_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict energy vector for state-action pairs.
        
        Args:
            state_features: (batch_size, state_dim)
            action_indices: (batch_size,) - indices of actions
        
        Returns:
            predicted_energies: (batch_size, n_objectives)
        """
        # Encode state
        state_encoded = self.state_encoder(state_features)
        
        # Embed actions
        action_embedded = self.action_embedder(action_indices)
        
        # Combine
        combined = torch.cat([state_encoded, action_embedded], dim=-1)
        
        # Shared processing
        trunk_output = self.shared_trunk(combined)
        
        # Per-objective predictions
        energies = []
        for head in self.objective_heads:
            energy = head(trunk_output)
            energies.append(energy)
        
        # Stack into (batch_size, n_objectives)
        predicted_energies = torch.cat(energies, dim=-1)
        
        return predicted_energies
    
    def predict_batch(
        self,
        state_features: torch.Tensor,
        action_indices_batch: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict energies for a batch of actions from the same state.
        
        Args:
            state_features: (batch_size, state_dim)
            action_indices_batch: (batch_size, n_actions)
        
        Returns:
            predicted_energies: (batch_size, n_actions, n_objectives)
        """
        batch_size, n_actions = action_indices_batch.shape
        
        # Expand state features to match action batch
        state_expanded = state_features.unsqueeze(1).expand(batch_size, n_actions, -1)
        state_flat = state_expanded.reshape(batch_size * n_actions, -1)
        action_flat = action_indices_batch.reshape(batch_size * n_actions)
        
        # Predict
        energies_flat = self.forward(state_flat, action_flat)
        
        # Reshape
        energies = energies_flat.reshape(batch_size, n_actions, self.n_objectives)
        
        return energies
    
    def compute_Q_energy(
        self,
        state_features: torch.Tensor,
        action_indices: torch.Tensor,
        preference: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Q_energy(s, a; w) = w · E_hat(s, a)
        
        This is the energy-guided Q-value used for action filtering.
        
        Args:
            state_features: (batch_size, state_dim)
            action_indices: (batch_size,) or (batch_size, n_actions)
            preference: (batch_size, n_objectives)
        
        Returns:
            Q_values: (batch_size,) or (batch_size, n_actions)
        """
        if action_indices.dim() == 1:
            # Single action per state
            energies = self.forward(state_features, action_indices)
            Q = torch.sum(preference * energies, dim=-1)
        else:
            # Multiple actions per state
            energies = self.predict_batch(state_features, action_indices)
            # preference: (batch_size, n_objectives) → (batch_size, 1, n_objectives)
            preference_expanded = preference.unsqueeze(1)
            Q = torch.sum(preference_expanded * energies, dim=-1)
        
        return Q


class EnergyLoss(nn.Module):
    """
    Loss function for training the energy predictor.
    
    Supervises E_hat with actual computed energies from completed trajectories.
    """
    
    def __init__(self, loss_type: str = 'mse'):
        super().__init__()
        self.loss_type = loss_type
    
    def forward(
        self,
        predicted_energies: torch.Tensor,
        target_energies: torch.Tensor,
        weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute loss between predicted and target energies.
        
        Args:
            predicted_energies: (batch_size, n_objectives)
            target_energies: (batch_size, n_objectives)
            weights: Optional per-sample weights (batch_size,)
        
        Returns:
            scalar loss
        """
        if self.loss_type == 'mse':
            loss = F.mse_loss(predicted_energies, target_energies, reduction='none')
        elif self.loss_type == 'mae':
            loss = F.l1_loss(predicted_energies, target_energies, reduction='none')
        elif self.loss_type == 'huber':
            loss = F.smooth_l1_loss(predicted_energies, target_energies, reduction='none')
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        # Sum over objectives
        loss = loss.sum(dim=-1)
        
        # Apply weights if provided
        if weights is not None:
            loss = loss * weights
        
        return loss.mean()


class SoftPredictiveFilter:
    """
    Implements the soft progressive predictive filtering mechanism.
    
    P_filter(a|s, w, t) ∝ exp(-β_filter(t) * Q_energy(s, a; w))
    
    Where β_filter increases as tree construction progresses (annealing).
    """
    
    def __init__(
        self,
        beta_min: float = 0.1,
        beta_max: float = 10.0,
        max_depth: int = 20
    ):
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.max_depth = max_depth
    
    def get_beta(self, depth: int) -> float:
        """
        Compute filtering temperature based on construction depth.
        
        Beta increases linearly from beta_min to beta_max.
        """
        alpha = min(1.0, depth / self.max_depth)
        beta = self.beta_min + alpha * (self.beta_max - self.beta_min)
        return beta
    
    def filter_actions(
        self,
        Q_energies: torch.Tensor,
        depth: int,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Compute filtering probabilities for actions.
        
        Args:
            Q_energies: (batch_size, n_actions) - energy Q-values
            depth: Current tree depth
            temperature: Additional temperature scaling
        
        Returns:
            filter_probs: (batch_size, n_actions) - filtering probabilities
        """
        beta = self.get_beta(depth)
        
        # P_filter ∝ exp(-beta * Q_energy)
        logits = -beta * Q_energies / temperature
        
        # Softmax to get probabilities
        probs = F.softmax(logits, dim=-1)
        
        return probs
    
    def sample_with_filter(
        self,
        policy_probs: torch.Tensor,
        Q_energies: torch.Tensor,
        depth: int,
        temperature: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample actions using both policy and energy filter.
        
        μ_EBM(a|s, w, t) ∝ P_F(a|s, w) * P_filter(a|s, w, t)
        
        Args:
            policy_probs: (batch_size, n_actions) - forward policy probabilities
            Q_energies: (batch_size, n_actions) - energy Q-values
            depth: Current tree depth
            temperature: Sampling temperature
        
        Returns:
            (actions, log_probs): Sampled actions and log probabilities
        """
        # Get filter probabilities
        filter_probs = self.filter_actions(Q_energies, depth, temperature)
        
        # Combine (element-wise product, then normalize)
        combined_probs = policy_probs * filter_probs
        combined_probs = combined_probs / combined_probs.sum(dim=-1, keepdim=True)
        
        # Sample
        actions = torch.multinomial(combined_probs, num_samples=1).squeeze(-1)
        
        # Get log probs
        log_probs = torch.log(combined_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1) + 1e-10)
        
        return actions, log_probs

