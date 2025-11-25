"""
Policy Networks for GFlowNet.

Implements:
1. Forward Policy P_F(a|s, w): Probability of taking action a in state s given preference w
2. Backward Policy P_B(s|s', w): Probability of transitioning from s' to s
3. Log Z: Log partition function (scalar per preference)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class PolicyNetwork(nn.Module):
    """
    Base policy network with shared architecture.
    
    Takes as input:
    - State features (tree encoding)
    - Preference vector (objective weights)
    
    Outputs:
    - Action logits or probabilities
    """
    
    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 256,
        n_objectives: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.n_objectives = n_objectives
        
        # State encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Preference encoder
        self.preference_encoder = nn.Sequential(
            nn.Linear(n_objectives, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Fusion layers (combine state + preference)
        fusion_input_dim = hidden_dim + hidden_dim // 2
        layers = []
        for i in range(n_layers):
            if i == 0:
                layers.extend([
                    nn.Linear(fusion_input_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
            else:
                layers.extend([
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
        
        self.fusion = nn.Sequential(*layers)
        
        # Output head (to be defined in subclasses)
        self.output = None
    
    def encode_state_and_preference(
        self,
        state_features: torch.Tensor,
        preference: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode state and preference into a joint representation.
        
        Args:
            state_features: (batch_size, state_dim)
            preference: (batch_size, n_objectives)
        
        Returns:
            Joint encoding: (batch_size, hidden_dim)
        """
        state_encoded = self.state_encoder(state_features)
        pref_encoded = self.preference_encoder(preference)
        
        # Concatenate and fuse
        combined = torch.cat([state_encoded, pref_encoded], dim=-1)
        fused = self.fusion(combined)
        
        return fused


class ForwardPolicy(PolicyNetwork):
    """
    Forward policy P_F(a|s, w).
    
    Predicts action logits given state and preference.
    Uses dynamic output size based on number of valid actions.
    """
    
    def __init__(
        self,
        state_dim: int,
        max_actions: int = 100,
        hidden_dim: int = 256,
        n_objectives: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__(state_dim, hidden_dim, n_objectives, n_layers, dropout)
        
        self.max_actions = max_actions
        
        # Output layer for action logits
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, max_actions)
        )
    
    def forward(
        self,
        state_features: torch.Tensor,
        preference: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state_features: (batch_size, state_dim)
            preference: (batch_size, n_objectives)
            action_mask: (batch_size, max_actions) - binary mask for valid actions
        
        Returns:
            Action log probabilities: (batch_size, max_actions)
        """
        # Encode
        fused = self.encode_state_and_preference(state_features, preference)
        
        # Get logits
        logits = self.output(fused)
        
        # Apply mask if provided (set invalid actions to -inf)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool(), float('-inf'))
        
        # Return log probabilities
        log_probs = F.log_softmax(logits, dim=-1)
        
        return log_probs
    
    def sample_action(
        self,
        state_features: torch.Tensor,
        preference: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample an action from the policy.
        
        Args:
            state_features: (batch_size, state_dim)
            preference: (batch_size, n_objectives)
            action_mask: (batch_size, max_actions)
            temperature: Temperature for sampling
        
        Returns:
            (actions, log_probs): Sampled actions and their log probabilities
        """
        log_probs = self.forward(state_features, preference, action_mask)
        
        # Apply temperature
        if temperature != 1.0:
            log_probs = log_probs / temperature
            log_probs = F.log_softmax(log_probs, dim=-1)
        
        # Sample
        probs = torch.exp(log_probs)
        actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
        
        # Get log probs of sampled actions
        sampled_log_probs = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        
        return actions, sampled_log_probs


class BackwardPolicy(PolicyNetwork):
    """
    Backward policy P_B(s|s', w).
    
    Predicts probability of parent state given current state.
    For process trees, this is typically uniform over possible parent actions.
    """
    
    def __init__(
        self,
        state_dim: int,
        max_actions: int = 100,
        hidden_dim: int = 256,
        n_objectives: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__(state_dim, hidden_dim, n_objectives, n_layers, dropout)
        
        self.max_actions = max_actions
        
        # Output layer for backward logits
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, max_actions)
        )
    
    def forward(
        self,
        state_features: torch.Tensor,
        preference: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass for backward policy.
        
        Args:
            state_features: (batch_size, state_dim)
            preference: (batch_size, n_objectives)
            action_mask: (batch_size, max_actions) - mask for valid parent actions
        
        Returns:
            Log probabilities: (batch_size, max_actions)
        """
        # Encode
        fused = self.encode_state_and_preference(state_features, preference)
        
        # Get logits
        logits = self.output(fused)
        
        # Apply mask
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool(), float('-inf'))
        
        # Return log probabilities
        log_probs = F.log_softmax(logits, dim=-1)
        
        return log_probs


class LogPartitionFunction(nn.Module):
    """
    Log partition function Log Z(w).
    
    A scalar value per preference vector that represents the total flow
    from the initial state.
    """
    
    def __init__(
        self,
        n_objectives: int = 4,
        hidden_dim: int = 128,
        n_layers: int = 2
    ):
        super().__init__()
        
        self.n_objectives = n_objectives
        
        layers = []
        for i in range(n_layers):
            if i == 0:
                layers.extend([
                    nn.Linear(n_objectives, hidden_dim),
                    nn.ReLU()
                ])
            else:
                layers.extend([
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU()
                ])
        
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, preference: torch.Tensor) -> torch.Tensor:
        """
        Compute log Z for given preference.
        
        Args:
            preference: (batch_size, n_objectives)
        
        Returns:
            log_Z: (batch_size,)
        """
        log_z = self.network(preference).squeeze(-1)
        return log_z


class GFlowNetPolicies(nn.Module):
    """
    Combined module containing all GFlowNet policies.
    """
    
    def __init__(
        self,
        state_dim: int,
        max_actions: int = 100,
        hidden_dim: int = 256,
        n_objectives: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.forward_policy = ForwardPolicy(
            state_dim=state_dim,
            max_actions=max_actions,
            hidden_dim=hidden_dim,
            n_objectives=n_objectives,
            n_layers=n_layers,
            dropout=dropout
        )
        
        self.backward_policy = BackwardPolicy(
            state_dim=state_dim,
            max_actions=max_actions,
            hidden_dim=hidden_dim,
            n_objectives=n_objectives,
            n_layers=n_layers - 1,
            dropout=dropout
        )
        
        self.log_Z = LogPartitionFunction(
            n_objectives=n_objectives,
            hidden_dim=hidden_dim,
            n_layers=2
        )
    
    def forward_log_probs(
        self,
        state_features: torch.Tensor,
        preference: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.forward_policy(state_features, preference, action_mask)
    
    def backward_log_probs(
        self,
        state_features: torch.Tensor,
        preference: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.backward_policy(state_features, preference, action_mask)
    
    def get_log_Z(self, preference: torch.Tensor) -> torch.Tensor:
        return self.log_Z(preference)
    
    def sample_forward(
        self,
        state_features: torch.Tensor,
        preference: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_policy.sample_action(
            state_features, preference, action_mask, temperature
        )

