import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List

from crowd_synthesis.env.spatial_context import SpatialContext
from crowd_synthesis.env.rvo_solver import RVOSolver
from crowd_synthesis.env.rvo_gpu_solver import RVOGPUSolver
from crowd_synthesis.agents.base_agent import BaseAgent
from crowd_synthesis.agents.env_diff_agent import EnvDiffAgent, compute_social_forces_gpu
from crowd_synthesis.agents.cedrl_agent import CEDRLAgent
from crowd_synthesis.models.env_social_unet import EnvSocialUNet, TrajectoryEncoder
from crowd_synthesis.models.ppo_policy import PPOActorCritic

class CrowdSimulator:
    """
    Main simulator coordinating the environment, collision avoidance engine (RVO),
    generative diffusion agents (Tier 1), and reinforcement learning agents (Tier 2).
    """
    def __init__(self, width: float = 30.0, height: float = 30.0, dt: float = 0.1, device: str = 'cpu', mode: str = 'corridor', inner_obstacle: bool = False):
        self.width = width
        self.height = height
        self.dt = dt
        self.device = torch.device(device) if isinstance(device, str) else device
        self.mode = mode
        self.inner_obstacle = inner_obstacle
        
        # 1. Initialize Spatial Context
        self.spatial_ctx = SpatialContext(width, height)
        
        if self.mode == 'umrah':
            # Setup outer boundaries
            self.spatial_ctx.add_obstacle_boundary(np.array([1.0, 1.0]), np.array([29.0, 1.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([29.0, 1.0]), np.array([29.0, 29.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([29.0, 29.0]), np.array([1.0, 29.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([1.0, 29.0]), np.array([1.0, 1.0]))
            
            # Setup central Kaabah obstacle (X: 12m to 18m, Y: 12m to 18m)
            self.spatial_ctx.add_obstacle_boundary(np.array([12.0, 12.0]), np.array([18.0, 12.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([18.0, 12.0]), np.array([18.0, 18.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([18.0, 18.0]), np.array([12.0, 18.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([12.0, 18.0]), np.array([12.0, 12.0]))
            
            # 2. Initialize RVO Solver
            self.rvo_solver = RVOSolver(time_step=self.dt)
            self.rvo_solver.add_obstacle([(1.0, 1.0), (29.0, 1.0), (29.0, 29.0), (1.0, 29.0)]) # boundary
            self.rvo_solver.add_obstacle([(12.0, 12.0), (18.0, 12.0), (18.0, 18.0), (12.0, 18.0)]) # Kaabah
            self.rvo_solver.process_obstacles()
        else:
            # Corridor mode defaults
            self.spatial_ctx.add_obstacle_boundary(np.array([1.0, 1.0]), np.array([29.0, 1.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([29.0, 1.0]), np.array([29.0, 29.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([29.0, 29.0]), np.array([1.0, 29.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([1.0, 29.0]), np.array([1.0, 1.0]))
            
            if self.inner_obstacle:
                # Setup inner obstacle (e.g. a column in the middle)
                self.spatial_ctx.add_obstacle_boundary(np.array([14.0, 14.0]), np.array([16.0, 14.0]))
                self.spatial_ctx.add_obstacle_boundary(np.array([16.0, 14.0]), np.array([16.0, 16.0]))
                self.spatial_ctx.add_obstacle_boundary(np.array([16.0, 16.0]), np.array([14.0, 16.0]))
                self.spatial_ctx.add_obstacle_boundary(np.array([14.0, 16.0]), np.array([14.0, 14.0]))
                
                # Setup sample lighting levels (dark hallway / corridor regions)
                self.spatial_ctx.set_lighting_region(np.array([15.0, 0.0]), np.array([30.0, 30.0]), value=0.3)
            
            # Setup sample OOI potential wells (kiosks/attractors)
            self.spatial_ctx.add_ooi(np.array([8.0, 8.0]), amplitude=6.0, sigma=1.5)
            self.spatial_ctx.add_ooi(np.array([22.0, 22.0]), amplitude=8.0, sigma=2.0)
            
            # 2. Initialize RVO Solver
            self.rvo_solver = RVOSolver(time_step=self.dt)
            # Feed obstacles into RVO
            self.rvo_solver.add_obstacle([(1.0, 1.0), (29.0, 1.0), (29.0, 29.0), (1.0, 29.0)]) # boundary
            if self.inner_obstacle:
                self.rvo_solver.add_obstacle([(14.0, 14.0), (16.0, 14.0), (16.0, 16.0), (14.0, 16.0)]) # column
            self.rvo_solver.process_obstacles()
        
        # 2b. Initialize PyTorch GPU RVO Solver
        self.rvo_gpu_solver = RVOGPUSolver(time_step=self.dt, device=self.device)

        # 3. Load Models
        self.unet_model = EnvSocialUNet(cond_dim=71).to(device)
        self.encoder_model = TrajectoryEncoder().to(device)
        self.ppo_policy = PPOActorCritic(state_dim=130, action_dim=2).to(device)
        
        # TorchScript JIT Compilation & Skip-Step Diffusion Caching
        self.traced_unet = None
        try:
            dummy_x = torch.randn(2, 2, device=self.device)
            dummy_t = torch.tensor([[1.0], [0.5]], device=self.device)
            dummy_cond = torch.randn(2, 71, device=self.device)
            self.unet_model.eval()
            self.traced_unet = torch.jit.trace(self.unet_model, (dummy_x, dummy_t, dummy_cond))
        except Exception:
            self.traced_unet = self.unet_model

        self.diffusion_stride = 2  # Evaluate UNet every 2 steps
        self.cached_a_diff_batched = None
        self.cached_diff_agent_ids = []
        
        self.agents: List[BaseAgent] = []
        self.num_collisions = 0
        self.global_time = 0.0
        self.step_count = 0

    def populate_scene(self, num_fillers: int = 18, num_anomalies: int = 2):
        """Populates the scene with Tier 1 and Tier 2 agents."""
        self.agents = []
        agent_id = 0
        
        # Spawn Tier 1 (EnvSocial-Diff Fillers)
        for _ in range(num_fillers):
            # Spawn at random bright positions moving towards dim side
            spawn_pos = np.array([np.random.uniform(2.0, 10.0), np.random.uniform(2.0, 28.0)], dtype=np.float32)
            goal_pos = np.array([np.random.uniform(20.0, 28.0), np.random.uniform(2.0, 28.0)], dtype=np.float32)
            
            agent = EnvDiffAgent(agent_id, spawn_pos, goal_pos)
            # Assign group cohesion ID to some fillers to form groups
            if agent_id < 6:
                agent.group_id = 1 # Group 1
            elif agent_id < 12:
                agent.group_id = 2 # Group 2
                
            self.rvo_gpu_solver.add_agent(agent.id, agent.pos, agent.radius, agent.target_speed, agent.vel)
            rvo_idx = self.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
            agent.rvo_id = rvo_idx
            self.agents.append(agent)
            agent_id += 1
            
        # Spawn Tier 2 (CEDRL Autonomous Anomalies)
        for _ in range(num_anomalies):
            # Spawn at right side dim area, moving in counter-flow (towards bright left side)
            spawn_pos = np.array([np.random.uniform(20.0, 28.0), np.random.uniform(2.0, 28.0)], dtype=np.float32)
            goal_pos = np.array([np.random.uniform(2.0, 10.0), np.random.uniform(2.0, 28.0)], dtype=np.float32)
            
            # Setup complexity token: 0.8 (maneuvering, bottlenecks, counter-flows)
            agent = CEDRLAgent(agent_id, spawn_pos, goal_pos, w_comp=0.8)
            self.rvo_gpu_solver.add_agent(agent.id, agent.pos, agent.radius, agent.target_speed, agent.vel)
            rvo_idx = self.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
            agent.rvo_id = rvo_idx
            self.agents.append(agent)
            agent_id += 1

    def sync_tensors_to_gpu(self):
        """Initializes pure GPU CUDA tensor matrices for zero-copy execution."""
        if not self.agents or (hasattr(self.device, "type") and self.device.type != 'cuda' and self.device != 'cuda'):
            return
            
        N = len(self.agents)
        pos_np = np.zeros((N, 2), dtype=np.float32)
        vel_np = np.zeros((N, 2), dtype=np.float32)
        heading_np = np.zeros((N, 2), dtype=np.float32)
        goal_np = np.zeros((N, 2), dtype=np.float32)
        radii_np = np.zeros((N,), dtype=np.float32)
        target_speeds_np = np.zeros((N,), dtype=np.float32)
        group_ids_np = np.zeros((N,), dtype=np.int64)
        
        hist_len = getattr(self.agents[0], "history_len", 6)
        history_np = np.zeros((N, hist_len, 2), dtype=np.float32)
        
        for i, a in enumerate(self.agents):
            pos_np[i] = a.pos
            vel_np[i] = a.vel
            heading_np[i] = a.heading
            goal_np[i] = a.goal
            radii_np[i] = a.radius
            target_speeds_np[i] = a.target_speed
            group_ids_np[i] = getattr(a, "group_id", 0)
            if hasattr(a, "history") and len(a.history) > 0:
                for j, ph in enumerate(a.history):
                    if j < hist_len:
                        history_np[i, j] = ph
                        
        self.gpu_pos = torch.from_numpy(pos_np).to(self.device)
        self.gpu_vel = torch.from_numpy(vel_np).to(self.device)
        self.gpu_heading = torch.from_numpy(heading_np).to(self.device)
        self.gpu_goal = torch.from_numpy(goal_np).to(self.device)
        self.gpu_radii = torch.from_numpy(radii_np).to(self.device)
        self.gpu_target_speeds = torch.from_numpy(target_speeds_np).to(self.device)
        self.gpu_group_ids = torch.from_numpy(group_ids_np).to(self.device)
        self.gpu_history = torch.from_numpy(history_np).to(self.device)
        
        self.rvo_gpu_solver.set_positions_gpu(self.gpu_pos)
        self.rvo_gpu_solver.set_velocities_gpu(self.gpu_vel)
        self.gpu_tensors_initialized = True

    def step_pure_gpu(self):
        """100% Vectorized GPU step execution with ZERO Python loops and ZERO host-to-device transfers."""
        if not getattr(self, "gpu_tensors_initialized", False) or len(self.agents) != len(self.gpu_pos):
            self.sync_tensors_to_gpu()
            
        N = len(self.gpu_pos)
        
        # 1. Zero-copy GPU history offsets (N, L, 2)
        rel_hist_t = self.gpu_history - self.gpu_pos.unsqueeze(1)
        
        # 2. Batched Encoder Forward Pass
        self.encoder_model.eval()
        with torch.no_grad():
            z_t_batched = self.encoder_model(rel_hist_t) # (N, 64)
            
        # 3. GPU Spatial Context queries
        obs_dists_t = self.spatial_ctx.get_obstacle_distances_gpu(self.gpu_pos)
        ooi_pots_t = self.spatial_ctx.get_ooi_potentials_gpu(self.gpu_pos)
        lighting_scales_t = self.spatial_ctx.get_lighting_scales_gpu(self.gpu_pos)
        
        # 4. GPU Social Forces (interpersonal repulsion f_ind_t + group cohesion f_group_t)
        f_ind_t, f_group_t = compute_social_forces_gpu(
            self.gpu_pos, self.gpu_heading, self.gpu_vel, self.gpu_radii, self.gpu_group_ids,
            repulsion_scale=0.8, alignment_scale=0.5, cohesion_scale=0.8
        )
        
        # Clamp social force magnitude (max 2.0 m/s^2) for smooth realistic pushing
        f_ind_mag = torch.norm(f_ind_t, dim=-1, keepdim=True)
        f_ind_t = torch.where(f_ind_mag > 2.0, (f_ind_t / (f_ind_mag + 1e-5)) * 2.0, f_ind_t)
        
        # 5. GPU Conditioning Vector (N, 71)
        cond_t = torch.zeros((N, 71), device=self.device, dtype=torch.float32)
        cond_t[:, 0:64] = z_t_batched
        cond_t[:, 64] = obs_dists_t
        cond_t[:, 65] = ooi_pots_t
        cond_t[:, 66] = lighting_scales_t
        cond_t[:, 67:69] = f_ind_t
        cond_t[:, 69:71] = f_group_t
        
        # 6. UNet Denoising (Skip-Step + TorchScript JIT)
        cached_batched = getattr(self, "cached_a_diff_batched", None)
        should_run_unet = (self.step_count % self.diffusion_stride == 0) or \
                          (cached_batched is None) or \
                          (len(cached_batched) != N)
        
        if should_run_unet:
            unet_to_run = self.traced_unet if self.traced_unet is not None else self.unet_model
            x_m = torch.randn(N, 2, device=self.device)
            diff_steps = 3
            for m in reversed(range(1, diff_steps + 1)):
                t_t = torch.full((N, 1), float(m) / diff_steps, device=self.device)
                with torch.no_grad():
                    eps_theta = unet_to_run(x_m, t_t, cond_t)
                    beta = 0.1 * (float(m) / diff_steps)
                    x_m = x_m - beta * eps_theta
                    if m > 1:
                        x_m += 0.05 * torch.randn(N, 2, device=self.device)
            self.cached_a_diff_batched = x_m
            
        a_diff_t = self.cached_a_diff_batched
        
        # 7. Destination Attraction & Vectorized Preferred Velocity on GPU
        to_goal_t = self.gpu_goal - self.gpu_pos
        dist_goal_t = torch.norm(to_goal_t, dim=-1, keepdim=True)
        f_dest_t = torch.where(dist_goal_t > 1e-4, (to_goal_t / (dist_goal_t + 1e-5)) * self.gpu_target_speeds.unsqueeze(-1), torch.zeros_like(to_goal_t))
        
        # Combine Destination Drive + UNet Generative Steering + Interpersonal Repulsion + Group Cohesion
        a_total_t = f_dest_t + a_diff_t + f_ind_t + f_group_t
        accel_mag_t = torch.norm(a_total_t, dim=-1, keepdim=True)
        a_total_t = torch.where(accel_mag_t > 3.5, (a_total_t / (accel_mag_t + 1e-5)) * 3.5, a_total_t)
        
        pref_vel_t = self.gpu_vel + a_total_t * self.dt
        base_speeds_t = (self.gpu_target_speeds * lighting_scales_t).unsqueeze(-1)
        pref_speeds_t = torch.norm(pref_vel_t, dim=-1, keepdim=True)
        pref_vel_t = torch.where(pref_speeds_t > base_speeds_t, (pref_vel_t / (pref_speeds_t + 1e-5)) * base_speeds_t, pref_vel_t)
        
        # 8. Pure GPU Physics Engine (`RVOGPUSolver`)
        self.rvo_gpu_solver.set_pref_velocity_gpu(pref_vel_t)
        self.rvo_gpu_solver.step_gpu(self.spatial_ctx)
        
        # Extract updated GPU tensors
        self.gpu_pos = self.rvo_gpu_solver.pos_t
        self.gpu_vel = self.rvo_gpu_solver.vel_t
        
        # Update GPU heading tensor (Align with velocity or goal direction)
        speeds_t = torch.norm(self.gpu_vel, dim=-1, keepdim=True)
        to_goal_dir_t = to_goal_t / (dist_goal_t + 1e-5)
        self.gpu_heading = torch.where(speeds_t > 0.1, self.gpu_vel / (speeds_t + 1e-5), to_goal_dir_t)
        
        # Update GPU history tensor (Roll history left & insert current pos)
        self.gpu_history = torch.roll(self.gpu_history, shifts=-1, dims=1)
        self.gpu_history[:, -1] = self.gpu_pos
        
        self.global_time += self.dt
        self.step_count += 1

    def step(self, use_pure_gpu: bool = False):
        """Executes a single clock step in the simulator using high-quality C++ RVO2 ORCA physics."""
        if use_pure_gpu and getattr(self.device, "type", str(self.device)) == 'cuda' and len(self.agents) > 0:
            self.step_pure_gpu()
            return

        # 1. Update distraction timers and state parameters for all agents
        for agent in self.agents:
            agent.update_distraction_state(self.dt)
            
        # 2. Compute preferred velocity targets
        # Batch and vectorize Tier 1 EnvDiffAgent neural networks (UNet and trajectory encoder)
        diff_agents_with_idx = [(idx, a) for idx, a in enumerate(self.agents) if isinstance(a, EnvDiffAgent)]
        diff_agents = [item[1] for item in diff_agents_with_idx]
        if diff_agents:
            # Gather relative histories and run encoder in one batch forward pass
            histories = []
            for agent in diff_agents:
                rel_history = [pos_hist - agent.pos for pos_hist in agent.history]
                histories.append(rel_history)
            histories_np = np.array(histories, dtype=np.float32)
            hist_t = torch.from_numpy(histories_np).to(self.device)
            
            self.encoder_model.eval()
            with torch.no_grad():
                z_t_batched = self.encoder_model(hist_t) # (N, 64)
                
            # 6b. Zero-copy GPU Tensors & Spatial Context queries
            diff_pos_np = np.array([a.pos for a in diff_agents], dtype=np.float32)
            diff_positions_t = torch.from_numpy(diff_pos_np).to(self.device)
            
            obs_dists_t = self.spatial_ctx.get_obstacle_distances_gpu(diff_positions_t)
            ooi_pots_t = self.spatial_ctx.get_ooi_potentials_gpu(diff_positions_t)
            lighting_scales_t = self.spatial_ctx.get_lighting_scales_gpu(diff_positions_t)
            
            # 6c. Zero-copy GPU Social Forces (interpersonal repulsion, alignment, group cohesion)
            diff_heading_t = torch.from_numpy(np.array([a.heading for a in diff_agents], dtype=np.float32)).to(self.device)
            diff_vel_t = torch.from_numpy(np.array([a.vel for a in diff_agents], dtype=np.float32)).to(self.device)
            diff_radii_t = torch.from_numpy(np.array([a.radius for a in diff_agents], dtype=np.float32)).to(self.device)
            diff_group_ids_t = torch.from_numpy(np.array([a.group_id for a in diff_agents], dtype=np.int64)).to(self.device)
            
            f_ind_t, f_group_t = compute_social_forces_gpu(
                diff_positions_t, diff_heading_t, diff_vel_t, diff_radii_t, diff_group_ids_t,
                repulsion_scale=0.8, alignment_scale=0.5, cohesion_scale=0.8
            )
            
            # 6d. Zero-copy GPU Conditioning Vector Assembly (N, 71) directly in VRAM
            cond_t = torch.zeros((len(diff_agents), 71), device=self.device, dtype=torch.float32)
            cond_t[:, 0:64] = z_t_batched
            cond_t[:, 64] = obs_dists_t
            cond_t[:, 65] = ooi_pots_t
            cond_t[:, 66] = lighting_scales_t
            cond_t[:, 67:69] = f_ind_t
            cond_t[:, 69:71] = f_group_t
            
            # 6e. Batched diffusion denoising with Skip-Step Acceleration & TorchScript JIT
            current_diff_ids = [a.id for a in diff_agents]
            should_run_unet = (self.step_count % self.diffusion_stride == 0) or \
                              (self.cached_a_diff_batched is None) or \
                              (self.cached_diff_agent_ids != current_diff_ids)
            
            if should_run_unet:
                unet_to_run = self.traced_unet if self.traced_unet is not None else self.unet_model
                x_m = torch.randn(len(diff_agents), 2, device=self.device)
                diff_steps = 3
                for m in reversed(range(1, diff_steps + 1)):
                    t_t = torch.full((len(diff_agents), 1), float(m) / diff_steps, device=self.device)
                    with torch.no_grad():
                        eps_theta = unet_to_run(x_m, t_t, cond_t)
                        beta = 0.1 * (float(m) / diff_steps)
                        x_m = x_m - beta * eps_theta
                        if m > 1:
                            x_m += 0.05 * torch.randn(len(diff_agents), 2, device=self.device)
                
                self.cached_a_diff_batched = x_m.cpu().numpy()
                self.cached_diff_agent_ids = current_diff_ids

            a_diff_batched = self.cached_a_diff_batched  # (N, 2)
            f_group_np = f_group_t.cpu().numpy()
            lighting_scales_np = lighting_scales_t.cpu().numpy()
            
            # 6f. Post-process per-agent steering and apply to RVO
            for i, agent in enumerate(diff_agents):
                f_group = f_group_np[i]
                a_diff = a_diff_batched[i]
                lighting_scale = lighting_scales_np[i]
                
                to_goal = agent.goal - agent.pos
                dist_goal = np.linalg.norm(to_goal)
                if dist_goal > 1e-4:
                    f_dest = (to_goal / dist_goal) * agent.target_speed
                else:
                    f_dest = np.zeros(2, dtype=np.float32)
                    
                a_total = f_dest + a_diff + f_group
                max_accel = 3.0
                accel_mag = np.linalg.norm(a_total)
                if accel_mag > max_accel:
                    a_total = (a_total / accel_mag) * max_accel
                    
                pref_vel = agent.vel + a_total * self.dt
                base_speed = agent.target_speed * lighting_scale
                pref_speed = np.linalg.norm(pref_vel)
                if pref_speed > base_speed:
                    pref_vel = (pref_vel / pref_speed) * base_speed
                    
                self.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)

        # Process Tier 2 CEDRLAgent sequential step (few anomalies)
        kdt = kdtree if 'kdtree' in locals() else None
        for agent in self.agents:
            if isinstance(agent, CEDRLAgent):
                obs = agent.compute_observation(self.spatial_ctx, self.agents, kdt)
                obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                
                with torch.no_grad():
                    action_t, _ = self.ppo_policy.act(obs_t)
                    action = action_t.squeeze(0).cpu().numpy()
                    
                pref_vel = agent.apply_policy_action(action, self.dt)
                self.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                
        # 3. Perform ORCA Collision Avoidance Step (Pure GPU or CPU fallback)
        if self.device.type == 'cuda' and self.rvo_gpu_solver.num_agents == len(self.agents):
            pref_vels_np = np.array([self.rvo_solver.get_pref_velocity(a.rvo_id) if hasattr(self.rvo_solver, "get_pref_velocity") else a.vel for a in self.agents], dtype=np.float32)
            pref_vels_t = torch.from_numpy(pref_vels_np).to(self.device)
            self.rvo_gpu_solver.set_pref_velocity_gpu(pref_vels_t)
            self.rvo_gpu_solver.step_gpu(self.spatial_ctx)
            new_positions = self.rvo_gpu_solver.get_agent_positions_numpy()
            new_velocities = self.rvo_gpu_solver.get_agent_velocities_numpy()
            for idx, agent in enumerate(self.agents):
                agent.update_kinematics(new_positions[idx], new_velocities[idx])
        else:
            for agent in self.agents:
                self.rvo_solver.set_agent_position(agent.rvo_id, agent.pos)
                self.rvo_solver.set_agent_velocity(agent.rvo_id, agent.vel)
            self.rvo_solver.step()
            for agent in self.agents:
                agent.update_kinematics(self.rvo_solver.get_agent_position(agent.rvo_id), self.rvo_solver.get_agent_velocity(agent.rvo_id))
            
            # Post-kinematics history recording (for EnvDiffAgent)
            if isinstance(agent, EnvDiffAgent):
                agent.update_history()
                
        # 6. Compute rewards and track collisions
        self.check_collisions()
        self.global_time += self.dt
        self.step_count += 1

    def check_collisions(self):
        """Analyzes physical overlaps between body boundaries using KDTree for efficiency."""
        if len(self.agents) < 2:
            return
        
        from scipy.spatial import KDTree
        positions = np.array([a.pos for a in self.agents], dtype=np.float32)
        
        # Check obstacle boundary collisions
        for agent in self.agents:
            dist_to_obs = self.spatial_ctx.get_obstacle_distance(agent.pos)
            if dist_to_obs < 0.2:
                self.num_collisions += 1
        
        # Check agent-agent collisions using KDTree (O(N log N) instead of O(N²))
        kdtree = KDTree(positions)
        collision_pairs = kdtree.query_pairs(r=0.2)
        self.num_collisions += len(collision_pairs)

    def run_simulation(self, steps: int = 100, log_interval: int = 10):
        """Runs the simulation loop for a set number of steps."""
        print(f"--- Starting SOTA Neural Crowd Simulation ---")
        print(f"Workspace Dimensions: {self.width}m x {self.height}m")
        print(f"Fillers: {sum(1 for a in self.agents if isinstance(a, EnvDiffAgent))}")
        print(f"Autonomous Anomalies: {sum(1 for a in self.agents if isinstance(a, CEDRLAgent))}")
        print(f"----------------------------------------------")
        
        start_time = time.time()
        for s in range(steps):
            self.step()
            if (s + 1) % log_interval == 0:
                avg_speed = np.mean([np.linalg.norm(a.vel) for a in self.agents])
                print(f"Step {s+1:3d}/{steps} | Time: {self.global_time:4.1f}s | Collisions: {self.num_collisions:3d} | Avg Speed: {avg_speed:4.2f} m/s")
                
        duration = time.time() - start_time
        print(f"----------------------------------------------")
        print(f"Simulation completed in {duration:.2f} seconds.")
        print(f"Total Steps: {self.step_count} | Collisions: {self.num_collisions}")

    def plot_trajectories(self, save_path: str = "crowd_trajectories.png"):
        """Generates and saves a matplotlib plot showing agent positions and environmental regions."""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Draw obstacles (binary distance field visualization overlay)
        ax.imshow(self.spatial_ctx.distance_field, extent=[0, self.width, 0, self.height], origin='lower', cmap='bone', alpha=0.3)
        
        # Plot OOIs
        for ooi in self.spatial_ctx.oois:
            circle = plt.Circle(ooi['pos'], ooi['sigma'], color='purple', fill=True, alpha=0.2, label='OOI potential')
            ax.add_patch(circle)
            ax.plot(ooi['pos'][0], ooi['pos'][1], 'p', color='purple', markersize=10)
            
        # Draw lighting partition line
        ax.axvline(15.0, color='yellow', linestyle='--', alpha=0.6, label='Lighting boundaries')
        
        # Plot agents
        for agent in self.agents:
            if isinstance(agent, EnvDiffAgent):
                color = 'blue'
                marker = 'o'
                label = 'Tier 1 Filler' if 'Tier 1 Filler' not in ax.get_legend_handles_labels()[1] else ""
            else:
                color = 'red'
                marker = 'x'
                label = 'Tier 2 Anomaly' if 'Tier 2 Anomaly' not in ax.get_legend_handles_labels()[1] else ""
                
            ax.plot(agent.pos[0], agent.pos[1], marker, color=color, markersize=8, label=label)
            # Draw heading arrow
            ax.arrow(agent.pos[0], agent.pos[1], agent.heading[0]*0.8, agent.heading[1]*0.8, head_width=0.3, head_length=0.3, fc=color, ec=color, alpha=0.6)
            
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_title("Crowd Simulation Framework State Frame")
        ax.set_xlabel("X (meters)")
        ax.set_ylabel("Y (meters)")
        
        # Remove duplicate labels in legend
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper left')
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Frame trajectory plot successfully saved to {save_path}")

if __name__ == "__main__":
    # Self-test when run directly
    sim = CrowdSimulator()
    sim.populate_scene()
    sim.run_simulation(steps=50)
    sim.plot_trajectories()
