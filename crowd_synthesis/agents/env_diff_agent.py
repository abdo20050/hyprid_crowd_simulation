import torch
import numpy as np
import math
from typing import List, Tuple
from .base_agent import BaseAgent
from crowd_synthesis.env.spatial_context import SpatialContext

def compute_social_forces_gpu(pos_t: torch.Tensor, heading_t: torch.Tensor, vel_t: torch.Tensor, 
                               radii_t: torch.Tensor, group_ids_t: torch.Tensor,
                               repulsion_scale: float = 0.8, alignment_scale: float = 0.5, 
                               cohesion_scale: float = 0.8, fov_angle: float = 200.0, 
                               visual_range: float = 5.0, attention_weight: float = 0.7):
    """
    Computes interpersonal repulsion, alignment, and group cohesion social forces
    for N agents entirely on GPU using PyTorch batch operations.
    """
    N = len(pos_t)
    if N <= 1:
        zero_forces = torch.zeros((N, 2), device=pos_t.device, dtype=torch.float32)
        return zero_forces, zero_forces

    # 0. GPU Spatial Hash Grid Bucket Partitioning (O(N) neighbor filtering)
    cell_size = 3.0  # meters
    cols = (pos_t[:, 0] / cell_size).long()
    rows = (pos_t[:, 1] / cell_size).long()
    grid_mask = (torch.abs(cols.unsqueeze(0) - cols.unsqueeze(1)) <= 1) & \
                (torch.abs(rows.unsqueeze(0) - rows.unsqueeze(1)) <= 1)

    # 1. Pairwise displacement (N, N, 2)
    # diff_pos[i, j] = pos_i - pos_j (points from j to i, away from j)
    diff_pos = pos_t.unsqueeze(1) - pos_t.unsqueeze(0)
    dist = torch.norm(diff_pos, dim=-1) # (N, N)

    # 2. Angle / FOV check (heading dot vector from i to j)
    half_fov = fov_angle / 2.0
    rel_dir_away = diff_pos / (dist.unsqueeze(-1) + 1e-5) # points away from j towards i
    dir_to_neighbor = -rel_dir_away # points from i to j
    dot_val = torch.sum(heading_t.unsqueeze(1) * dir_to_neighbor, dim=-1) # (N, N)
    dot_val = torch.clamp(dot_val, -1.0, 1.0)
    angle_deg = torch.rad2deg(torch.acos(dot_val))

    # Mask valid neighbors (Spatial Grid + Range + FOV)
    valid_mask = grid_mask & (dist > 1e-4) & (dist <= visual_range) & (angle_deg <= half_fov)

    # 3. Interpersonal Repulsion (push agent i away from j)
    overlap = (radii_t.unsqueeze(0) + radii_t.unsqueeze(1)) - dist
    rep_mag = repulsion_scale * torch.exp(overlap / 0.3) * attention_weight
    rep_mag = torch.where(valid_mask, rep_mag, torch.zeros_like(rep_mag))
    f_rep = rel_dir_away * rep_mag.unsqueeze(-1)
    f_rep_sum = torch.sum(f_rep, dim=1) # (N, 2)

    # 4. Velocity Alignment
    diff_vel = vel_t.unsqueeze(0) - vel_t.unsqueeze(1) # vel_j - vel_i
    f_align = alignment_scale * diff_vel * (attention_weight / (dist.unsqueeze(-1) + 1e-5))
    f_align = torch.where(valid_mask.unsqueeze(-1), f_align, torch.zeros_like(f_align))
    f_align_sum = torch.sum(f_align, dim=1) # (N, 2)

    f_ind_t = f_rep_sum + f_align_sum # (N, 2)

    # 5. Group Cohesion (pull agent i towards group center of mass)
    same_group = (group_ids_t.unsqueeze(0) == group_ids_t.unsqueeze(1)) & (group_ids_t.unsqueeze(0) > 0)
    dot_group = torch.sum(heading_t.unsqueeze(1) * heading_t.unsqueeze(0), dim=-1)
    angle_group = torch.rad2deg(torch.acos(torch.clamp(dot_group, -1.0, 1.0)))
    cohesion_mask = same_group & (angle_group < 30.0) & (dist > 1e-4)
    
    group_diff = torch.where(cohesion_mask.unsqueeze(-1), -diff_pos, torch.zeros_like(diff_pos))
    group_counts = torch.sum(cohesion_mask.float(), dim=1, keepdim=True)
    
    has_group_neighbors = (group_counts > 0.5)
    f_group_t = torch.where(has_group_neighbors, (torch.sum(group_diff, dim=1) / (group_counts + 1e-5)) * cohesion_scale, torch.zeros_like(f_ind_t))

    return f_ind_t, f_group_t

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
        self.repulsion_scale = 0.8
        self.alignment_scale = 0.5
        self.cohesion_scale = 0.8
        
        # Group ID (default 0 means no group; group members have group_id > 0)
        self.group_id = 0

    def update_history(self):
        """Pushes the current position into the historical trajectory FIFO buffer."""
        self.history.append(self.pos.copy())
        if len(self.history) > self.history_len:
            self.history.pop(0)

    def compute_social_forces(self, neighbors, neighbor_indices=None):
        """
        Computes social forces acting on the EnvSocial-Diff agent.
        - Individual: visual-attention-weighted interpersonal repulsion and alignment.
        - Group: Group CoM attraction force conditioned on alignment.
        """
        f_ind = np.zeros(2, dtype=np.float32)
        f_group = np.zeros(2, dtype=np.float32)
        
        num_neighbors_in_fov = 0
        group_neighbors_aligned = 0
        
        if neighbor_indices is not None:
            if isinstance(neighbor_indices, np.ndarray):
                indices = neighbor_indices.tolist()
            else:
                indices = neighbor_indices
            neighbor_subset = [neighbors[idx] for idx in indices if neighbors[idx].id != self.id]
        else:
            neighbor_subset = neighbors
            
        my_pos_x, my_pos_y = self.pos[0], self.pos[1]
        my_heading_x, my_heading_y = self.heading[0], self.heading[1]
        my_vel_x, my_vel_y = self.vel[0], self.vel[1]
        half_fov = self.fov_angle / 2.0
        
        for other in neighbor_subset:
            other_pos = other.pos
            diff_x = other_pos[0] - my_pos_x
            diff_y = other_pos[1] - my_pos_y
            dist = math.sqrt(diff_x**2 + diff_y**2)
            if dist > self.visual_range or dist < 1e-4:
                continue
                
            # Angle check
            rel_dir_x = diff_x / dist
            rel_dir_y = diff_y / dist
            dot_val = my_heading_x * rel_dir_x + my_heading_y * rel_dir_y
            dot_val = max(-1.0, min(1.0, dot_val))
            angle = math.degrees(math.acos(dot_val))
            
            if angle > half_fov:
                continue
                
            att_w = self.attention_weight
            
            # --- Individual Level Forces ---
            # Interpersonal Repulsion (Social Force style)
            overlap = (self.radius + other.radius) - dist
            rep_mag = self.repulsion_scale * math.exp(overlap / 0.3) * att_w
            
            f_rep_x = -(diff_x / dist) * rep_mag
            f_rep_y = -(diff_y / dist) * rep_mag
            
            # Velocity Alignment
            f_align_x = self.alignment_scale * (other.vel[0] - my_vel_x) * att_w / dist
            f_align_y = self.alignment_scale * (other.vel[1] - my_vel_y) * att_w / dist
            
            f_ind[0] += f_rep_x + f_align_x
            f_ind[1] += f_rep_y + f_align_y
            num_neighbors_in_fov += 1
            
            # --- Group Level Forces (Cohesion) ---
            if self.group_id > 0 and self.group_id == other.group_id:
                other_heading = other.heading
                dot_val_group = my_heading_x * other_heading[0] + my_heading_y * other_heading[1]
                dot_val_group = max(-1.0, min(1.0, dot_val_group))
                angle_group = math.degrees(math.acos(dot_val_group))
                if angle_group < 30.0:
                    f_group[0] += (other_pos[0] - my_pos_x)
                    f_group[1] += (other_pos[1] - my_pos_y)
                    group_neighbors_aligned += 1
                    
        if group_neighbors_aligned > 0:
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
