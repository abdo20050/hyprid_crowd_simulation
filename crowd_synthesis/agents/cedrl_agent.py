import numpy as np
from typing import List
from .base_agent import BaseAgent
from crowd_synthesis.env.spatial_context import SpatialContext

class CEDRLAgent(BaseAgent):
    """
    Tier 2 Agent (Autonomous Strategic Anomaly / Robotic Visual Navigator)
    that learns complex maneuvering using reinforcement learning policies.
    """
    def __init__(self, agent_id: int, pos: np.ndarray, goal: np.ndarray, w_comp: float = 0.0):
        super(CEDRLAgent, self).__init__(agent_id, pos, goal, BaseAgent.STATE_NORMAL)
        
        # Behavior Complexity token w_comp in [0.0, 1.0]
        # 0.0 = direct goal seeking, 1.0 = high complexity maneuvering
        self.w_comp = float(w_comp)
        
        # Store previous velocity and position for reward computation
        self.prev_pos = self.pos.copy()
        self.prev_vel = self.vel.copy()
        self.prev_dist_to_goal = np.linalg.norm(self.goal - self.pos)

        # Body collision radius threshold
        self.collision_threshold = 0.2 # meters

    def compute_observation(self, spatial_ctx: SpatialContext, all_agents: List['BaseAgent'], kdtree=None) -> np.ndarray:
        """
        Constructs the structured 130-dimensional observation state vector s_t:
        - Kinematics (5 dim)
        - Environmental local grid via 8 rays (16 dim)
        - Dynamic filler occupancy 6x6 grid (108 dim)
        - w_comp token (1 dim)
        """
        # 1. Kinematics
        to_goal = self.goal - self.pos
        dist_to_goal = np.linalg.norm(to_goal)
        
        goal_dir = np.zeros(2, dtype=np.float32)
        if dist_to_goal > 1e-4:
            goal_dir = to_goal / dist_to_goal
            
        # Velocity in local coordinate frame (x = heading, y = perpendicular)
        heading_perp = np.array([-self.heading[1], self.heading[0]], dtype=np.float32)
        v_local_x = np.dot(self.vel, self.heading)
        v_local_y = np.dot(self.vel, heading_perp)
        
        # Heading error angle theta_err
        dot_val = np.clip(np.dot(self.heading, goal_dir), -1.0, 1.0)
        theta_err = np.arccos(dot_val)
        sin_err = np.sin(theta_err)
        cos_err = dot_val
        
        # Normalized distance to goal (using a smooth sigmoid/tanh projection)
        norm_dist = np.tanh(dist_to_goal / 15.0)
        
        kinematics = np.array([v_local_x, v_local_y, sin_err, cos_err, norm_dist], dtype=np.float32)
        
        # 2. Environmental Grid (8 radial rays covering 5m range)
        env_features = []
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        for angle in angles:
            # Ray direction in world space
            ray_angle = np.arctan2(self.heading[1], self.heading[0]) + angle
            ray_dir = np.array([np.cos(ray_angle), np.sin(ray_angle)], dtype=np.float32)
            
            # Query grid at 1.0m, 2.5m, 5.0m along ray
            ray_dist = 5.0
            ray_light = 1.0
            for r in [1.0, 2.5, 5.0]:
                check_pos = self.pos + ray_dir * r
                # Boundary check
                if check_pos[0] < 0 or check_pos[0] >= spatial_ctx.width or \
                   check_pos[1] < 0 or check_pos[1] >= spatial_ctx.height:
                    ray_dist = min(ray_dist, r)
                    ray_light = 0.0
                    break
                    
                # Obstacle check
                if spatial_ctx.get_obstacle_distance(check_pos) < 0.1:
                    ray_dist = min(ray_dist, r)
                    break
                
                # Fetch lighting value
                row, col = spatial_ctx.world_to_grid(check_pos)
                ray_light = spatial_ctx.lighting_grid[row, col, 2]
                
            env_features.append(ray_dist / 5.0) # normalized distance
            env_features.append(ray_light)
            
        env_features = np.array(env_features, dtype=np.float32)
        
        # 3. Dynamic Filler Density (6x6 local grid mapping EnvSocial-Diff Tier 1 agents)
        # Width: 10m x 10m box centered around the agent (each cell = 1.67m x 1.67m)
        grid_dim = 6
        cell_size = 10.0 / grid_dim
        filler_grid = np.zeros((grid_dim, grid_dim, 3), dtype=np.float32) # (presence, v_avg_x, v_avg_y)
        
        # Heading and perpendicular vectors define the local grid alignment axes
        local_x_axis = self.heading
        local_y_axis = heading_perp
        
        if kdtree is not None:
            indices = kdtree.query_ball_point(self.pos, 7.5) # local grid width is 10m, so max distance from center is 5 * sqrt(2) ~ 7.07m
            agent_subset = [all_agents[idx] for idx in indices if all_agents[idx].id != self.id]
        else:
            agent_subset = all_agents
            
        for other in agent_subset:
            if other.id == self.id:
                continue
                
            # Relative offset
            rel_pos = other.pos - self.pos
            # Project to local axes
            proj_x = np.dot(rel_pos, local_x_axis)
            proj_y = np.dot(rel_pos, local_y_axis)
            
            # Map coordinates from [-5m, 5m] to [0, 6] index
            if -5.0 <= proj_x < 5.0 and -5.0 <= proj_y < 5.0:
                bin_x = int((proj_x + 5.0) / cell_size)
                bin_y = int((proj_y + 5.0) / cell_size)
                bin_x = np.clip(bin_x, 0, grid_dim - 1)
                bin_y = np.clip(bin_y, 0, grid_dim - 1)
                
                # Update cell details (presence and velocity vector)
                if filler_grid[bin_y, bin_x, 0] == 0.0:
                    filler_grid[bin_y, bin_x, 0] = 1.0
                    filler_grid[bin_y, bin_x, 1:] = other.vel
                else:
                    # Rolling average of velocity vectors
                    filler_grid[bin_y, bin_x, 1:] = 0.5 * (filler_grid[bin_y, bin_x, 1:] + other.vel)

        filler_flat = filler_grid.flatten() # 6 * 6 * 3 = 108 values
        
        # 4. Concatenate state components (5 + 16 + 108 + 1 = 130 dimensions)
        obs = np.concatenate([
            kinematics,
            env_features,
            filler_flat,
            [self.w_comp]
        ]).astype(np.float32)
        
        return obs

    def compute_step_reward(self, spatial_ctx: SpatialContext, all_agents: List['BaseAgent'], dt: float) -> float:
        """
        Computes reward formulation R_total:
        R_total = R_progress + R_imitation(w_comp) + R_smooth + R_collision
        """
        # 1. R_progress: forward distance progression towards destination
        current_dist = np.linalg.norm(self.goal - self.pos)
        progress = (self.prev_dist_to_goal - current_dist)
        r_progress = progress * 1.5 / dt
        
        # 2. R_imitation: aligns policy style with w_comp
        # If w_comp -> 0.0: penalizes deviations from direct goal seeking path
        # If w_comp -> 1.0: rewards complex maneuvering, wandering, and dynamic behavior
        speed = np.linalg.norm(self.vel)
        if self.w_comp < 0.5:
            # direct path seeking (imitate direct path, target target_speed)
            to_goal_dir = (self.goal - self.pos) / (current_dist + 1e-5)
            alignment = np.dot(self.vel, to_goal_dir)
            # penalize deviation from speed and alignment
            r_imitation = -0.5 * (self.target_speed - alignment)**2
        else:
            # complex maneuvering (reward lateral deviations, steering adjustments)
            lateral_speed = np.abs(np.dot(self.vel, np.array([-self.heading[1], self.heading[0]])))
            r_imitation = lateral_speed * self.w_comp * 0.5
            
        # 3. R_smooth: smooth movements penalizing high acceleration changes
        accel = (self.vel - self.prev_vel) / dt
        r_smooth = -0.01 * np.sum(accel**2)
        
        # 4. R_collision: heavy penalty for physical overlaps
        r_collision = 0.0
        # Obstacle collision check
        if spatial_ctx.get_obstacle_distance(self.pos) < self.collision_threshold:
            r_collision = -10.0
        else:
            # Other agent collision check
            for other in all_agents:
                if other.id == self.id:
                    continue
                dist = np.linalg.norm(self.pos - other.pos)
                if dist < self.collision_threshold:
                    r_collision = -10.0
                    break
                    
        total_reward = r_progress + r_imitation + r_smooth + r_collision
        
        # Update history indicators
        self.prev_pos = self.pos.copy()
        self.prev_vel = self.vel.copy()
        self.prev_dist_to_goal = current_dist
        
        return float(total_reward)

    def apply_policy_action(self, action: np.ndarray, dt: float):
        """
        Translates RL policy output (shape (2,)) into agent preferred velocity.
        action output maps to: [target_speed_fraction, target_steering_angle]
        """
        # Map actions to physical variables
        # action[0] controls target speed ratio (-1.0 to 1.0 mapped to 0.0 to max_speed)
        speed_fraction = (action[0] + 1.0) / 2.0 # [0.0, 1.0]
        target_speed = speed_fraction * self.target_speed
        
        # action[1] controls angular steering correction [-pi/3, pi/3]
        steering_angle = action[1] * (np.pi / 3.0)
        
        # Rotate current heading to compute target direction
        cos_s, sin_s = np.cos(steering_angle), np.sin(steering_angle)
        rot_matrix = np.array([[cos_s, -sin_s], [sin_s, cos_s]], dtype=np.float32)
        target_dir = np.dot(rot_matrix, self.heading)
        
        # Compute target preferred velocity
        pref_vel = target_dir * target_speed
        
        self.pref_velocity = pref_vel # stored for simulator query
        return pref_vel
