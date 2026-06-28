import torch
import torch.nn as nn
from torch.distributions import Normal

class PPOActorCritic(nn.Module):
    """
    Actor-Critic neural network architecture for Tier 2 agents.
    Handles continuous action spaces (speed percentage and steering angle adjustment).
    """
    def __init__(self, state_dim: int = 130, action_dim: int = 2, hidden_dim: int = 128):
        super(PPOActorCritic, self).__init__()
        
        # Shared feature extractor network
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        
        # Actor network (policy head) - outputs action mean
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, action_dim),
            nn.Tanh() # restricts outputs to [-1, 1] range
        )
        
        # Action standard deviation parameter (trainable log-std)
        self.actor_logstd = nn.Parameter(torch.zeros(action_dim))
        
        # Critic network (value head) - outputs state-value estimation
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, state: torch.Tensor):
        """Passes state through the shared feature extractor."""
        features = self.feature_extractor(state)
        return features

    def act(self, state: torch.Tensor):
        """
        Samples an action and computes its log probability for PPO execution steps.
        """
        features = self.forward(state)
        mean = self.actor_mean(features)
        
        # Compute standard deviation
        std = torch.exp(self.actor_logstd)
        
        # Create normal distribution
        dist = Normal(mean, std)
        
        # Sample action (using reparameterization trick or direct sampling)
        action = dist.sample()
        action_logprob = dist.log_prob(action).sum(dim=-1)
        
        return action, action_logprob

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        """
        Evaluates state value and action log probability for update steps.
        """
        features = self.forward(state)
        mean = self.actor_mean(features)
        
        std = torch.exp(self.actor_logstd)
        dist = Normal(mean, std)
        
        action_logprobs = dist.log_prob(action).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(features)
        
        return action_logprobs, state_values, dist_entropy
