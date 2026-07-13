import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List

from crowd_synthesis.env.spatial_context import SpatialContext
from crowd_synthesis.env.rvo_solver import RVOSolver
from crowd_synthesis.agents.base_agent import BaseAgent
from crowd_synthesis.agents.env_diff_agent import EnvDiffAgent
from crowd_synthesis.agents.cedrl_agent import CEDRLAgent
from crowd_synthesis.models.env_social_unet import EnvSocialUNet, TrajectoryEncoder
from crowd_synthesis.models.ppo_policy import PPOActorCritic

class CrowdSimulator:
    """
    Main simulator coordinating the environment, collision avoidance engine (RVO),
    generative diffusion agents (Tier 1), and reinforcement learning agents (Tier 2).
    """
    def __init__(self, width: float = 30.0, height: float = 30.0, dt: float = 0.1, device: str = 'cpu', mode: str = 'corridor'):
        self.width = width
        self.height = height
        self.dt = dt
        self.device = device
        self.mode = mode
        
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
            
            # Setup inner obstacle (e.g. a column in the middle)
            self.spatial_ctx.add_obstacle_boundary(np.array([14.0, 14.0]), np.array([16.0, 14.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([16.0, 14.0]), np.array([16.0, 16.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([16.0, 16.0]), np.array([14.0, 16.0]))
            self.spatial_ctx.add_obstacle_boundary(np.array([14.0, 16.0]), np.array([14.0, 14.0]))
            
            # Setup sample OOI potential wells (kiosks/attractors)
            self.spatial_ctx.add_ooi(np.array([8.0, 8.0]), amplitude=6.0, sigma=1.5)
            self.spatial_ctx.add_ooi(np.array([22.0, 22.0]), amplitude=8.0, sigma=2.0)
            
            # Setup sample lighting levels (dark hallway / corridor regions)
            # Left half is bright (1.0), right half is dim (0.3 value -> phi scales speed to 58%)
            self.spatial_ctx.set_lighting_region(np.array([15.0, 0.0]), np.array([30.0, 30.0]), value=0.3)
            
            # 2. Initialize RVO Solver
            self.rvo_solver = RVOSolver(time_step=self.dt)
            # Feed obstacles into RVO
            self.rvo_solver.add_obstacle([(1.0, 1.0), (29.0, 1.0), (29.0, 29.0), (1.0, 29.0)]) # boundary
            self.rvo_solver.add_obstacle([(14.0, 14.0), (16.0, 14.0), (16.0, 16.0), (14.0, 16.0)]) # column
            self.rvo_solver.process_obstacles()
        
        # 3. Load Models
        self.unet_model = EnvSocialUNet(cond_dim=71).to(device)
        self.encoder_model = TrajectoryEncoder().to(device)
        self.ppo_policy = PPOActorCritic(state_dim=130, action_dim=2).to(device)
        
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
            rvo_idx = self.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
            agent.rvo_id = rvo_idx
            self.agents.append(agent)
            agent_id += 1

    def step(self):
        """Executes a single clock step in the simulator."""
        # 1. Update distraction timers and state parameters for all agents
        for agent in self.agents:
            agent.update_distraction_state(self.dt)
            
        # 2. Compute preferred velocity targets
        for agent in self.agents:
            if isinstance(agent, EnvDiffAgent):
                # Tier 1 diffusion denoising step
                pref_vel = agent.compute_preferred_velocity(
                    self.spatial_ctx, 
                    self.agents, 
                    self.unet_model, 
                    self.encoder_model, 
                    self.dt, 
                    self.device
                )
                self.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                
            elif isinstance(agent, CEDRLAgent):
                # Tier 2 autonomous PPO policy step
                obs = agent.compute_observation(self.spatial_ctx, self.agents)
                obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                
                # Run Actor policy
                with torch.no_grad():
                    action_t, _ = self.ppo_policy.act(obs_t)
                    action = action_t.squeeze(0).cpu().numpy()
                    
                # Apply action to steer preferred velocity
                pref_vel = agent.apply_policy_action(action, self.dt)
                self.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                
        # 3. Synchronize current agent positions and velocities to RVO
        for agent in self.agents:
            self.rvo_solver.set_agent_position(agent.rvo_id, agent.pos)
            self.rvo_solver.set_agent_velocity(agent.rvo_id, agent.vel)
            
        # 4. Perform ORCA collision avoidance computation step
        self.rvo_solver.step()
        
        # 5. Extract updated states from RVO and synchronize back to agents
        for agent in self.agents:
            new_pos = self.rvo_solver.get_agent_position(agent.rvo_id)
            new_vel = self.rvo_solver.get_agent_velocity(agent.rvo_id)
            agent.update_kinematics(new_pos, new_vel)
            
            # Post-kinematics history recording (for EnvDiffAgent)
            if isinstance(agent, EnvDiffAgent):
                agent.update_history()
                
        # 6. Compute rewards and track collisions
        self.check_collisions()
        self.global_time += self.dt
        self.step_count += 1

    def check_collisions(self):
        """Analyzes physical overlaps between body boundaries."""
        n = len(self.agents)
        for i in range(n):
            # Check obstacle boundary collisions
            dist_to_obs = self.spatial_ctx.get_obstacle_distance(self.agents[i].pos)
            if dist_to_obs < 0.2:
                self.num_collisions += 1
                continue
                
            for j in range(i + 1, n):
                dist = np.linalg.norm(self.agents[i].pos - self.agents[j].pos)
                if dist < 0.2:
                    self.num_collisions += 1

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
