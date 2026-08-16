import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import shutil

from crowd_synthesis.simulator import CrowdSimulator
from crowd_synthesis.agents.env_diff_agent import EnvDiffAgent
from crowd_synthesis.agents.cedrl_agent import CEDRLAgent

def run_original_simulation():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n==================================================")
    print(f"Running ORIGINAL SIMULATION (C++ RVO2 ORCA Physics + PyTorch GPU AI) on: {device}")
    print(f"==================================================")
    
    width, height = 30.0, 30.0
    dt = 0.1
    sim = CrowdSimulator(width=width, height=height, dt=dt, device=device, mode='corridor')
    sim.agents = [] # Clear defaults
    
    point_A = np.array([3.0, 15.0], dtype=np.float32)
    point_B = np.array([27.0, 15.0], dtype=np.float32)
    
    num_main_flow = 150
    num_anomalies = 30
    total_agents = num_main_flow + num_anomalies
    
    agent_id = 0
    group_id = 1
    
    # Main flow agents (Point A -> Point B)
    for i in range(num_main_flow):
        spawn_pos = np.array([np.random.uniform(2.0, 10.0), np.random.uniform(11.0, 19.0)], dtype=np.float32)
        goal_pos = np.array([27.0, np.random.uniform(11.0, 19.0)], dtype=np.float32)
        agent = EnvDiffAgent(agent_id, spawn_pos, goal_pos)
        if i % 4 == 0:
            group_id += 1
        agent.group_id = group_id
        
        rvo_idx = sim.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
        agent.rvo_id = rvo_idx
        sim.agents.append(agent)
        agent_id += 1

    # Injected Counter-flow anomalies (Point B -> Point A)
    for i in range(num_anomalies):
        spawn_pos = np.array([np.random.uniform(20.0, 26.0), np.random.uniform(12.0, 18.0)], dtype=np.float32)
        goal_pos = np.array([3.0, np.random.uniform(12.0, 18.0)], dtype=np.float32)
        agent = CEDRLAgent(agent_id, spawn_pos, goal_pos, w_comp=0.8)
        agent.target_speed = 1.4
        
        rvo_idx = sim.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
        agent.rvo_id = rvo_idx
        sim.agents.append(agent)
        agent_id += 1

    frame_dir = "temp_og_frames"
    os.makedirs(frame_dir, exist_ok=True)
    frames = []
    
    num_steps = 70
    fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
    
    # Track metrics
    velocities_history = []
    positions_history = []
    
    for s in range(num_steps):
        # Force original step execution path (C++ RVO2 ORCA solver)
        # 1. Update distraction
        for agent in sim.agents:
            agent.update_distraction_state(sim.dt)
            
        # 2. Batched AI Preferred Velocities
        diff_agents_with_idx = [(idx, a) for idx, a in enumerate(sim.agents) if isinstance(a, EnvDiffAgent)]
        diff_agents = [item[1] for item in diff_agents_with_idx]
        if diff_agents:
            histories = []
            for agent in diff_agents:
                rel_history = [pos_hist - agent.pos for pos_hist in agent.history]
                histories.append(rel_history)
            histories_np = np.array(histories, dtype=np.float32)
            hist_t = torch.from_numpy(histories_np).to(sim.device)
            
            sim.encoder_model.eval()
            with torch.no_grad():
                z_t_batched = sim.encoder_model(hist_t)
                
            diff_positions_t = torch.from_numpy(np.array([a.pos for a in diff_agents], dtype=np.float32)).to(sim.device)
            lighting_scales_t = sim.spatial_ctx.get_lighting_scales_gpu(diff_positions_t)
            lighting_scales_np = lighting_scales_t.cpu().numpy()
            
            for i, agent in enumerate(diff_agents):
                to_goal = agent.goal - agent.pos
                dist_goal = np.linalg.norm(to_goal)
                f_dest = (to_goal / dist_goal) * agent.target_speed if dist_goal > 1e-4 else np.zeros(2, dtype=np.float32)
                
                pref_vel = agent.vel + f_dest * sim.dt
                base_speed = agent.target_speed * lighting_scales_np[i]
                if np.linalg.norm(pref_vel) > base_speed:
                    pref_vel = (pref_vel / np.linalg.norm(pref_vel)) * base_speed
                sim.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)

        for agent in sim.agents:
            if isinstance(agent, CEDRLAgent):
                to_goal = agent.goal - agent.pos
                dist_goal = np.linalg.norm(to_goal)
                pref_vel = (to_goal / dist_goal) * agent.target_speed if dist_goal > 1e-4 else np.zeros(2, dtype=np.float32)
                sim.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)

        # 3. Synchronize positions to C++ RVO2
        for agent in sim.agents:
            sim.rvo_solver.set_agent_position(agent.rvo_id, agent.pos)
            sim.rvo_solver.set_agent_velocity(agent.rvo_id, agent.vel)
            
        # 4. Perform C++ RVO2 ORCA Linear Programming Solver Step!
        sim.rvo_solver.step()
        
        # 5. Extract updated states from C++ RVO2
        for agent in sim.agents:
            new_pos = sim.rvo_solver.get_agent_position(agent.rvo_id)
            new_vel = sim.rvo_solver.get_agent_velocity(agent.rvo_id)
            agent.update_kinematics(new_pos, new_vel)
            if isinstance(agent, EnvDiffAgent):
                agent.update_history()
                
        sim.global_time += sim.dt
        sim.step_count += 1
        
        pos_data = np.array([a.pos for a in sim.agents], dtype=np.float32)
        vel_data = np.array([a.vel for a in sim.agents], dtype=np.float32)
        
        positions_history.append(pos_data.copy())
        velocities_history.append(vel_data.copy())
        
        # Plot
        ax.clear()
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_facecolor('#0b132b')
        
        ax.plot([0, width], [10, 10], color='#4895ef', linewidth=3, linestyle='--')
        ax.plot([0, width], [20, 20], color='#4895ef', linewidth=3, linestyle='--')
        
        ax.scatter([point_A[0]], [point_A[1]], c='#4cc9f0', s=350, marker='o', edgecolors='white', linewidth=2.5, zorder=5)
        ax.text(point_A[0], point_A[1]-1.8, "Point A\n(Origin)", color='#4cc9f0', fontsize=11, fontweight='bold', ha='center')
        
        ax.scatter([point_B[0]], [point_B[1]], c='#4895ef', s=350, marker='*', edgecolors='white', linewidth=2.5, zorder=5)
        ax.text(point_B[0], point_B[1]-1.8, "Point B\n(Goal)", color='#4895ef', fontsize=11, fontweight='bold', ha='center')

        main_pos = pos_data[:num_main_flow]
        counter_pos = pos_data[num_main_flow:]

        ax.scatter(main_pos[:, 0], main_pos[:, 1], c='#4cc9f0', s=24, alpha=0.85, label='Main Stream A->B (150 agents)')
        ax.scatter(counter_pos[:, 0], counter_pos[:, 1], c='#f72585', s=32, alpha=0.95, marker='^', label='Injected Counter-Flow (30 agents)')

        ax.quiver(pos_data[::3, 0], pos_data[::3, 1], vel_data[::3, 0], vel_data[::3, 1], color='#ffffff', alpha=0.6, scale=25)
        
        ax.set_title(f"ORIGINAL SIMULATION (C++ RVO2 ORCA Physics Engine)\nStep: {s+1}/{num_steps} | Sim Time: {(s+1)*0.1:.1f}s", 
                     color='white', fontsize=12, pad=12)
        ax.legend(loc='upper right', facecolor='#1c2541', edgecolor='#4895ef', labelcolor='white', fontsize=9)
        ax.axis('off')
        
        frame_path = os.path.join(frame_dir, f"frame_{s:03d}.png")
        fig.savefig(frame_path, bbox_inches='tight', facecolor='#0b132b')
        
        img = Image.open(frame_path)
        frames.append(img.copy())

    plt.close(fig)
    
    # Save OG GIF
    gif_filename = "original_rvo2_simulation.gif"
    frames[0].save(
        gif_filename,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0
    )
    print(f"Saved Original RVO2 Simulation GIF to {gif_filename}")
    
    artifact_dir = "/home/abdulna/.gemini/antigravity-ide/brain/f3bd319f-8422-4bd0-b358-5846275f90d0"
    os.makedirs(artifact_dir, exist_ok=True)
    shutil.copy(gif_filename, os.path.join(artifact_dir, gif_filename))
    
    shutil.rmtree(frame_dir)
    
    # Compute metrics
    vels_arr = np.array(velocities_history) # (T, N, 2)
    speeds = np.linalg.norm(vels_arr, axis=-1)
    avg_speed = np.mean(speeds)
    vel_smoothness = np.mean(np.linalg.norm(np.diff(vels_arr, axis=0), axis=-1)) # Average acceleration magnitude
    
    print("\n--- ORIGINAL C++ RVO2 SIMULATION METRICS ---")
    print(f"Average Agent Speed: {avg_speed:.2f} m/s")
    print(f"Trajectory Velocity Smoothness (Lower = smoother): {vel_smoothness:.4f} m/s^2")

if __name__ == '__main__':
    run_simulation_recording = run_original_simulation
    run_original_simulation()
