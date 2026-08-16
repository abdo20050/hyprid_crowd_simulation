import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import shutil

from crowd_synthesis.simulator import CrowdSimulator
from crowd_synthesis.env.spatial_context import SpatialContext
from crowd_synthesis.agents.env_diff_agent import EnvDiffAgent
from crowd_synthesis.agents.cedrl_agent import CEDRLAgent

def generate_continuous_flow_gif():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Running Continuous Path A -> B dense crowd simulation on: {device}")
    
    width, height = 30.0, 30.0
    dt = 0.1
    sim = CrowdSimulator(width=width, height=height, dt=dt, device=device, mode='corridor')
    sim.agents = [] # Clear defaults
    sim.spatial_ctx = SpatialContext(width, height) # Open corridor space
    
    point_A = np.array([3.0, 15.0], dtype=np.float32)
    point_B = np.array([27.0, 15.0], dtype=np.float32)
    
    cols = 20
    rows = 20
    num_main_flow = cols * rows # 400 main flow agents
    num_counter_flow = 40
    total_agents = num_main_flow + num_counter_flow
    
    print(f"Populating {total_agents} agents with continuous path recycling...")
    agent_id = 0
    group_id = 1
    
    # 1. Main Flow Agents (Point A -> Point B)
    for r in range(rows):
        for c in range(cols):
            spawn_pos = np.array([2.0 + c * 0.65, 8.5 + r * 0.65], dtype=np.float32)
            goal_pos = np.array([29.5, 8.5 + r * 0.65], dtype=np.float32)
            agent = EnvDiffAgent(agent_id, spawn_pos, goal_pos)
            if c % 4 == 0:
                group_id += 1
            agent.group_id = group_id
            
            sim.rvo_gpu_solver.add_agent(agent.id, agent.pos, agent.radius, agent.target_speed, agent.vel)
            rvo_idx = sim.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
            agent.rvo_id = rvo_idx
            sim.agents.append(agent)
            agent_id += 1

    # 2. Counter-Flow Anomaly Agents (Point B -> Point A)
    c_cols = 8
    c_rows = 5
    for r in range(c_rows):
        for c in range(c_cols):
            spawn_pos = np.array([22.0 + c * 0.7, 13.0 + r * 0.8], dtype=np.float32)
            goal_pos = np.array([0.5, 13.0 + r * 0.8], dtype=np.float32)
            agent = CEDRLAgent(agent_id, spawn_pos, goal_pos, w_comp=0.8)
            agent.target_speed = 1.5
            
            sim.rvo_gpu_solver.add_agent(agent.id, agent.pos, agent.radius, agent.target_speed, agent.vel)
            rvo_idx = sim.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
            agent.rvo_id = rvo_idx
            sim.agents.append(agent)
            agent_id += 1

    sim.sync_tensors_to_gpu()

    frame_dir = "temp_continuous_frames"
    os.makedirs(frame_dir, exist_ok=True)
    frames = []
    
    num_steps = 80 # 8 seconds of simulation
    print(f"Simulating {num_steps} steps of continuous crowd flow on GPU...")
    
    fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
    
    for s in range(num_steps):
        sim.step()
        
        # Continuous Recycler: Wrap main flow agents reaching exit (X >= 28.5) back to entrance (X = 1.5)
        if hasattr(sim, "gpu_pos") and sim.gpu_pos is not None:
            main_exit_mask = (sim.gpu_pos[:num_main_flow, 0] >= 28.5)
            if torch.any(main_exit_mask):
                sim.gpu_pos[:num_main_flow][main_exit_mask, 0] = 1.5 + torch.rand(torch.sum(main_exit_mask).item(), device=sim.device) * 1.0
                sim.gpu_history[:num_main_flow][main_exit_mask] = sim.gpu_pos[:num_main_flow][main_exit_mask].unsqueeze(1)

            counter_exit_mask = (sim.gpu_pos[num_main_flow:, 0] <= 1.5)
            if torch.any(counter_exit_mask):
                sim.gpu_pos[num_main_flow:][counter_exit_mask, 0] = 27.5 - torch.rand(torch.sum(counter_exit_mask).item(), device=sim.device) * 1.0
                sim.gpu_history[num_main_flow:][counter_exit_mask] = sim.gpu_pos[num_main_flow:][counter_exit_mask].unsqueeze(1)

            pos_data = sim.gpu_pos.cpu().numpy()
            vel_data = sim.gpu_vel.cpu().numpy()
        else:
            pos_data = np.array([a.pos for a in sim.agents], dtype=np.float32)
            vel_data = np.array([a.vel for a in sim.agents], dtype=np.float32)
            
        ax.clear()
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_facecolor('#0b132b') # Deep midnight theme
        
        # Outer Boundary Lines
        ax.plot([0, width], [2, 2], color='#3a86ff', linewidth=2, linestyle=':')
        ax.plot([0, width], [28, 28], color='#3a86ff', linewidth=2, linestyle=':')
        
        # Point A and Point B Markers
        ax.scatter([point_A[0]], [point_A[1]], c='#4cc9f0', s=350, marker='o', edgecolors='white', linewidth=2.5, zorder=5)
        ax.text(point_A[0], point_A[1]-1.8, "Point A\n(Origin)", color='#4cc9f0', fontsize=11, fontweight='bold', ha='center')
        
        ax.scatter([point_B[0]], [point_B[1]], c='#4895ef', s=350, marker='*', edgecolors='white', linewidth=2.5, zorder=5)
        ax.text(point_B[0], point_B[1]-1.8, "Point B\n(Goal)", color='#4895ef', fontsize=11, fontweight='bold', ha='center')

        # Slice position data per category
        main_pos = pos_data[:num_main_flow]
        counter_pos = pos_data[num_main_flow:]

        # Draw Main Flow Agents (Point A -> Point B)
        ax.scatter(main_pos[:, 0], main_pos[:, 1], c='#4cc9f0', s=24, alpha=0.85, label='Continuous Main Stream A->B (400 agents)')
        
        # Draw Injected Counter-Flow Anomaly Agents
        ax.scatter(counter_pos[:, 0], counter_pos[:, 1], c='#f72585', s=32, alpha=0.95, marker='^', label='Injected: Counter-Flow B->A (40 agents)')

        # Velocity Quiver Vectors (Sample 1 in 4 agents for clean visibility)
        ax.quiver(pos_data[::4, 0], pos_data[::4, 1], vel_data[::4, 0], vel_data[::4, 1], color='#ffffff', alpha=0.6, scale=25)
        
        ax.set_title(f"Continuous Path Crowd A -> B Flow (Infinite Highway Recycler, N={total_agents} Agents)\nStep: {s+1}/{num_steps} | Sim Time: {(s+1)*0.1:.1f}s | Device: {device.upper()}", 
                     color='white', fontsize=12, pad=12)
        ax.legend(loc='upper right', facecolor='#1c2541', edgecolor='#4895ef', labelcolor='white', fontsize=9)
        ax.axis('off')
        
        frame_path = os.path.join(frame_dir, f"frame_{s:03d}.png")
        fig.savefig(frame_path, bbox_inches='tight', facecolor='#0b132b')
        
        img = Image.open(frame_path)
        frames.append(img.copy())

    plt.close(fig)
    
    # Save GIF
    gif_filename = "continuous_flow_simulation.gif"
    frames[0].save(
        gif_filename,
        save_all=True,
        append_images=frames[1:],
        duration=100, # 10 FPS animation
        loop=0
    )
    print(f"Saved simulation GIF to {gif_filename}")
    
    # Copy to artifacts directory
    artifact_dir = "/home/abdulna/.gemini/antigravity-ide/brain/f3bd319f-8422-4bd0-b358-5846275f90d0"
    os.makedirs(artifact_dir, exist_ok=True)
    artifact_gif = os.path.join(artifact_dir, "continuous_flow_simulation.gif")
    shutil.copy(gif_filename, artifact_gif)
    print(f"Copied GIF to artifact directory: {artifact_gif}")
    
    # Clean up temp frames
    shutil.rmtree(frame_dir)
    print("Done!")

if __name__ == '__main__':
    generate_continuous_flow_gif()
