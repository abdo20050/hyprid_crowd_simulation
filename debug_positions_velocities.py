import torch
import numpy as np
from crowd_synthesis.simulator import CrowdSimulator
from crowd_synthesis.agents.env_diff_agent import EnvDiffAgent

def debug_sim():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Debugging simulator on device: {device}")
    
    sim = CrowdSimulator(width=30.0, height=30.0, dt=0.1, device=device, mode='corridor')
    sim.agents = []
    
    # Spawn 100 agents in a clean non-overlapping grid (Spacing = 0.8m)
    cols = 10
    rows = 10
    agent_id = 0
    for r in range(rows):
        for c in range(cols):
            spawn_pos = np.array([3.0 + c * 0.8, 11.0 + r * 0.8], dtype=np.float32)
            goal_pos = np.array([27.0, 11.0 + r * 0.8], dtype=np.float32)
            agent = EnvDiffAgent(agent_id, spawn_pos, goal_pos)
            sim.rvo_gpu_solver.add_agent(agent.id, agent.pos, agent.radius, agent.target_speed, agent.vel)
            rvo_idx = sim.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
            agent.rvo_id = rvo_idx
            sim.agents.append(agent)
            agent_id += 1
            
    sim.sync_tensors_to_gpu()
    
    print("\n--- Simulation Step Progression ---")
    for s in range(10):
        sim.step()
        pos_np = sim.gpu_pos.cpu().numpy()
        vel_np = sim.gpu_vel.cpu().numpy()
        
        # Calculate angle of velocity vectors relative to goal (+X axis)
        angles_deg = np.rad2deg(np.arctan2(vel_np[:, 1], vel_np[:, 0]))
        forward_moving_pct = np.mean(np.abs(angles_deg) < 45.0) * 100
        
        print(f"Step {s+1:02d} | Avg X Pos: {np.mean(pos_np[:, 0]):.2f}m | Avg X Vel: {np.mean(vel_np[:, 0]):.2f}m/s | Forward-Moving Agents: {forward_moving_pct:.1f}%")

if __name__ == '__main__':
    debug_sim()
