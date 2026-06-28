import torch
import torch.nn as nn
import numpy as np

class TrajectoryEncoder(nn.Module):
    """
    LSTM-based unidirectional encoder for historical trajectory sequences (H_i^t).
    Encodes L steps of 2D coordinates into a latent vector z_i^t.
    """
    def __init__(self, input_dim: int = 2, hidden_dim: int = 64, num_layers: int = 1):
        super(TrajectoryEncoder, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: (batch_size, L, 2)
        returns z of shape: (batch_size, hidden_dim)
        """
        out, (h_n, c_n) = self.lstm(x)
        # Return the last hidden state of the LSTM
        return h_n[-1]


class EnvSocialUNet(nn.Module):
    """
    Conditional UNet Denoiser (representing EnvSocial-Diff).
    Predicts the corrective acceleration force conditioned on the agent's history,
    obstacle maps, OOI potential grids, and social interactions.
    """
    def __init__(self, action_dim: int = 2, cond_dim: int = 71, hidden_dim: int = 128):
        super(EnvSocialUNet, self).__init__()
        
        # Timestep embedding
        self.step_embed = nn.Sequential(
            nn.Linear(1, 16),
            nn.Mish(),
            nn.Linear(16, 16)
        )
        
        # UNet-style MLP architecture for denoising low-dimensional state/action
        self.input_layer = nn.Linear(action_dim + cond_dim + 16, hidden_dim)
        
        self.middle_blocks = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish()
        )
        
        # Cross-attention mock mechanism to blend obstacle/OOI visual information
        self.cross_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        
        self.output_layer = nn.Linear(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        x: Noisy acceleration of shape (batch, 2)
        timestep: Denoising step index (batch, 1)
        cond: Conditioning vector (batch, cond_dim)
        """
        # Embed step index
        t_emb = self.step_embed(timestep) # (batch, 16)
        
        # Concatenate inputs
        h = torch.cat([x, cond, t_emb], dim=-1) # (batch, 2 + cond_dim + 16)
        h = self.input_layer(h) # (batch, hidden_dim)
        
        # Apply middle layer blocks
        h_mid = self.middle_blocks(h) # (batch, hidden_dim)
        
        # Simple cross-attention over conditioning context
        # Formulate query from middle states and key/value from middle states
        h_q = h_mid.unsqueeze(1) # (batch, 1, hidden_dim)
        attn_out, _ = self.cross_attention(h_q, h_q, h_q)
        h_out = attn_out.squeeze(1) # (batch, hidden_dim)
        
        # Output layers predicting the noise/correction
        pred_noise = self.output_layer(h_out) # (batch, 2)
        return pred_noise
