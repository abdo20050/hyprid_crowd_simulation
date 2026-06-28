import torch
import numpy as np
from typing import List, Tuple
from .base_agent import BaseAgent
from crowd_synthesis.env.spatial_context import SpatialContext

class EnvDiffAgent(BaseAgent):
    """
    Tier 1 Agent (EnvSocial-Diff) that generates realistic baseline crowd trajectories
    by using a conditional diffusion denoising process outside RVO, combined with
    individual visual field constraints and group cohesion.
    """
    def __init__(self, agent_id: int, pos: np.ndarray, goal: np.ndarray, state: int = BaseAgent.STATE_NORMAL):
        super(EnvDiffAgent, self).__init__(agent_id, pos, goal, state)
        
        # Trajectory history configuration
        self.history_len = 8
        # Store past positions (absolute coordinates)
        self.history = [self.pos.copy() for _ in range(self.history_len)]
        
        # Social force parameters
        self.repulsion_scale = 1.5
        self.alignment_scale = 0.5
        self.cohesion_scale = 0.8
        
        # Group ID (default 0 means no group; group members have group_id > 0)
        self.group_id = 0

    def update_history(self):
        """Pushes the current position into the historical trajectory FIFO buffer."""
        self.history.append(self.pos.copy())
        if len(self.history) > self.history_len:
            self.history.pop(0)

    def compute_social_forces(self, neighbors: List['BaseAgent']) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes Individual and Group social forces using the multi-level social graph.
        - Individual: visual-attention-weighted interpersonal repulsion and alignment.
        - Group: Group CoM attraction force conditioned on alignment.
        """
        f_ind = np.zeros(2, dtype=np.float32)
        f_group = np.zeros(2, dtype=np.float32)
        
        num_neighbors_in_fov = 0
        group_neighbors_aligned = 0
        
        for other in neighbors:
            if other.id == self.id:
                continue
                
            # Check visual field constraint
            in_fov, att_w = self.is_in_fov(other.pos)
            if not in_fov:
                continue
                
            # --- Individual Level Forces ---
            diff = self.pos - other.pos
            dist = np.linalg.norm(diff)
            if dist < 1e-4:
                dist = 0.1
                diff = np.array([np.random.normal(), np.random.normal()], dtype=np.float32)
                diff = diff / np.linalg.norm(diff) * dist

            # Interpersonal Repulsion (Social Force style)
            # Scaling with the visual attention weight (att_w) from SocialCrowd state
            overlap = (self.radius + other.radius) - dist
            rep_mag = self.repulsion_scale * np.exp(overlap / 0.3) * att_w
            f_rep = (diff / dist) * rep_mag
            
            # Velocity Alignment
            f_align = self.alignment_scale * (other.vel - self.vel) * att_w / dist
            
            f_ind += f_rep + f_align
            num_neighbors_in_fov += 1
            
            # --- Group Level Forces (Cohesion) ---
            # If they belong to the same walking group (group_id > 0)
            if self.group_id > 0 and self.group_id == other.group_id:
                # Group level heading alignment angle difference check (< 30 deg)
                dot_val = np.clip(np.dot(self.heading, other.heading), -1.0, 1.0)
                angle = np.degrees(np.arccos(dot_val))
                if angle < 30.0:
                    f_group += (other.pos - self.pos)
                    group_neighbors_aligned += 1

        if group_neighbors_aligned > 0:
            # Attraction toward Center of Mass (CoM) scale
            f_group = (f_group / group_neighbors_aligned) * self.cohesion_scale

        return f_ind, f_group

    def run_diffusion_denoising(self, unet_model, encoder_model, cond_features: np.ndarray, 
                                steps: int = 5, device: str = 'cpu') -> np.ndarray:
        """
        Executes the reverse denoising process to predict corrective acceleration.
        Returns:
            a_diff: denoised 2D acceleration vector
        """
        unet_model.eval()
        encoder_model.eval()
        
        # Prepare condition tensor
        cond_t = torch.tensor(cond_features, dtype=torch.float32, device=device).unsqueeze(0) # (1, cond_dim)
        
        # Start with Gaussian noise for acceleration (batch=1, dim=2)
        x_m = torch.randn(1, 2, device=device)
        
        # Simplified reverse diffusion step schedule (linear denoising loop)
        for m in reversed(range(1, steps + 1)):
            t_t = torch.tensor([[float(m) / steps]], device=device) # normalized step index
            with torch.no_grad():
                # Predict noise/correction force
                eps_theta = unet_model(x_m, t_t, cond_t)
                
                # Denoising update step
                # x_m-1 = x_m - scale * eps_theta
                # Using a basic linear denoising scheduler
                beta = 0.1 * (float(m) / steps)
                x_m = x_m - beta * eps_theta
                
                # Add tiny noise for stochastic sampling (except last step)
                if m > 1:
                    x_m += 0.05 * torch.randn(1, 2, device=device)
                    
        return x_m.squeeze(0).cpu().numpy()

    def compute_preferred_velocity(self, spatial_ctx: SpatialContext, neighbors: List['BaseAgent'],
                                   unet_model, encoder_model, dt: float, device: str = 'cpu') -> np.ndarray:
        """
        Calculates preferred velocity using:
        1. LSTM encoder on translation-invariant trajectory history.
        2. Conditioning vectors from spatial and social elements.
        3. Denoising UNet output (Tier 1 core force).
        4. Long-term destination attraction applied outside the diffusion loop.
        """
        # 1. Trajectory History encoding
        # Formulate relative path (offsets from current position)
        rel_history = []
        for pos_hist in self.history:
            rel_history.append(pos_hist - self.pos)
        rel_history = np.array(rel_history, dtype=np.float32) # (L, 2)
        
        # Run encoder
        hist_t = torch.tensor(rel_history, dtype=torch.float32, device=device).unsqueeze(0) # (1, L, 2)
        with torch.no_grad():
            z_t = encoder_model(hist_t).squeeze(0).cpu().numpy() # (64,)
            
        # 2. Environmental Context C_env
        obs_dist = spatial_ctx.get_obstacle_distance(self.pos)
        ooi_pot = spatial_ctx.get_ooi_potential(self.pos)
        lighting_scale = spatial_ctx.get_lighting_scale(self.pos)
        
        # 3. Social Context C_soc
        f_ind, f_group = self.compute_social_forces(neighbors)
        
        # 4. Formulate conditioning vector (64 + 3 + 4 = 71 dimensions)
        # 64 (z_t) + 3 (env) + 4 (social)
        cond_features = np.zeros(71, dtype=np.float32)
        cond_features[0:64] = z_t
        cond_features[64] = obs_dist
        cond_features[65] = ooi_pot
        cond_features[66] = lighting_scale
        cond_features[67:69] = f_ind
        cond_features[69:71] = f_group
        
        # 5. Run Diffusion Loop
        a_diff = self.run_diffusion_denoising(unet_model, encoder_model, cond_features, steps=5, device=device)
        
        # 6. Destination attraction force (applied outside diffusion to preserve long-term objective intent)
        to_goal = self.goal - self.pos
        dist_goal = np.linalg.norm(to_goal)
        if dist_goal > 1e-4:
            f_dest = (to_goal / dist_goal) * self.target_speed
        else:
            f_dest = np.zeros(2, dtype=np.float32)
            
        # 7. Unified acceleration adjustment
        # f_dest guides direction, a_diff adds local denoised adjustments, f_group pulls toward group CoM
        a_total = f_dest + a_diff + f_group
        
        # Apply acceleration bounds
        max_accel = 3.0 # m/s^2
        accel_mag = np.linalg.norm(a_total)
        if accel_mag > max_accel:
            a_total = (a_total / accel_mag) * max_accel
            
        # Compute target preferred velocity
        pref_vel = self.vel + a_total * dt
        
        # 8. Scale velocity by lighting and clip by max speed
        # v_base = v0 * phi(M_L)
        base_speed = self.target_speed * lighting_scale
        pref_speed = np.linalg.norm(pref_vel)
        if pref_speed > base_speed:
            pref_vel = (pref_vel / pref_speed) * base_speed
            
        return pref_vel
