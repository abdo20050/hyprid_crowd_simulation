import time
import numpy as np
import torch
torch.backends.cudnn.enabled = False # CRITICAL for IBEX CUDA Compatibility
from scipy.spatial import KDTree
from crowd_synthesis.simulator import CrowdSimulator
from crowd_synthesis.agents.cedrl_agent import CEDRLAgent
from crowd_synthesis.agents.env_diff_agent import EnvDiffAgent

def profile_run(num_agents=2000, steps=5):
    print(f"Initializing CrowdSimulator on device...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    t0 = time.time()
    sim = CrowdSimulator(width=30.0, height=30.0, dt=0.1, device=device, mode='corridor')
    print(f"Simulator initialized in {time.time() - t0:.3f}s")
    
    sim.populate_scene(num_fillers=num_agents, num_anomalies=5)
    print(f"Scene populated with {len(sim.agents)} agents.")
    
    # Run 1 warm-up step
    print("Running warm-up step...")
    sim.step()
    print("Warm-up complete. Starting profiled steps...")
    
    times = {
        "kdtree_build": [],
        "social_forces_loop": [],
        "cond_tensor_creation": [],
        "unet_denoising": [],
        "rvo_pref_vel": [],
        "rvo_step": [],
        "cedrl_ppo": [],
        "position_update": [],
        "total_step": []
    }
    
    for step_idx in range(steps):
        t_step_start = time.time()
        
        # 1. Update state parameters
        for agent in sim.agents:
            agent.state_timer -= sim.dt
            if agent.state_timer <= 0:
                agent.state_timer = 0.0
                agent.state = 0
                
        # 2. Separate agents
        diff_agents_with_idx = [(idx, a) for idx, a in enumerate(sim.agents) if not isinstance(a, CEDRLAgent)]
        diff_agents = [item[1] for item in diff_agents_with_idx]
        
        # Profile KDTree build
        t_start = time.time()
        all_positions = np.array([a.pos for a in sim.agents], dtype=np.float32)
        kdtree = KDTree(all_positions)
        _, neighbor_indices_batched = kdtree.query(all_positions, k=min(16, len(sim.agents)))
        times["kdtree_build"].append(time.time() - t_start)
        
        # Profile social forces loop
        t_start = time.time()
        cond_list = []
        social_forces = []
        
        # Batched spatial context queries
        diff_agent_positions = np.array([a.pos for a in diff_agents], dtype=np.float32)
        obs_dists = sim.spatial_ctx.get_obstacle_distances_batched(diff_agent_positions)
        ooi_pots = sim.spatial_ctx.get_ooi_potentials_batched(diff_agent_positions)
        lighting_scales = sim.spatial_ctx.get_lighting_scales_batched(diff_agent_positions)
        
        # Get random noise (or latent variables) batch
        z_t_batched = torch.randn(len(diff_agents), 64, device=sim.device)
        
        for i, (agent_idx, agent) in enumerate(diff_agents_with_idx):
            obs_dist = obs_dists[i]
            ooi_pot = ooi_pots[i]
            lighting_scale = lighting_scales[i]
            f_ind, f_group = agent.compute_social_forces(sim.agents, neighbor_indices_batched[agent_idx])
            social_forces.append((f_ind, f_group))
            
            cond = np.zeros(71, dtype=np.float32)
            cond[0:64] = z_t_batched[i].cpu().numpy()
            cond[64] = obs_dist
            cond[65] = ooi_pot
            cond[66] = lighting_scale
            cond[67:69] = f_ind
            cond[69:71] = f_group
            cond_list.append(cond)
            
        times["social_forces_loop"].append(time.time() - t_start)
        
        # Profile condition tensor creation
        t_start = time.time()
        cond_np = np.array(cond_list, dtype=np.float32)
        cond_t = torch.from_numpy(cond_np).to(sim.device)
        times["cond_tensor_creation"].append(time.time() - t_start)
        
        # Profile UNet denoising
        t_start = time.time()
        sim.unet_model.eval()
        x_m = torch.randn(len(diff_agents), 2, device=sim.device)
        denoise_steps = 5
        for m in reversed(range(1, denoise_steps + 1)):
            t_t = torch.tensor([[float(m) / denoise_steps]] * len(diff_agents), device=sim.device)
            with torch.no_grad():
                eps_theta = sim.unet_model(x_m, t_t, cond_t)
                beta = 0.1 * (float(m) / denoise_steps)
                x_m = x_m - beta * eps_theta
                if m > 1:
                    x_m += 0.05 * torch.randn(len(diff_agents), 2, device=sim.device)
        
        a_diff_batched = x_m.cpu().numpy()
        times["unet_denoising"].append(time.time() - t_start)
        
        # Profile RVO pref velocity setup
        t_start = time.time()
        for i, agent in enumerate(diff_agents):
            f_ind, f_group = social_forces[i]
            a_diff = a_diff_batched[i]
            
            to_goal = agent.goal - agent.pos
            dist_goal = np.linalg.norm(to_goal)
            if dist_goal > 1e-4:
                f_dest = (to_goal / dist_goal) * agent.target_speed
            else:
                f_dest = np.zeros(2, dtype=np.float32)
                
            w_diff = 0.4
            w_social = 0.6
            a_total = w_diff * a_diff + w_social * (f_dest + f_ind + f_group)
            
            max_accel = 2.0
            accel_mag = np.linalg.norm(a_total)
            if accel_mag > max_accel:
                a_total = (a_total / accel_mag) * max_accel
                
            pref_vel = agent.vel + a_total * sim.dt
            lighting_scale = lighting_scales[i]
            base_speed = agent.target_speed * lighting_scale
            pref_speed = np.linalg.norm(pref_vel)
            if pref_speed > base_speed:
                pref_vel = (pref_vel / pref_speed) * base_speed
                
            sim.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
        times["rvo_pref_vel"].append(time.time() - t_start)
        
        # Profile RVO step
        t_start = time.time()
        sim.rvo_solver.step()
        times["rvo_step"].append(time.time() - t_start)
        
        # Profile CEDRL PPO step
        t_start = time.time()
        kdt = kdtree
        for agent in sim.agents:
            if isinstance(agent, CEDRLAgent):
                obs = agent.compute_observation(sim.spatial_ctx, sim.agents, kdt)
                obs_t = torch.tensor(obs, dtype=torch.float32, device=sim.device).unsqueeze(0)
                
                with torch.no_grad():
                    action_t, _ = sim.ppo_policy.act(obs_t)
                    action = action_t.squeeze(0).cpu().numpy()
                    
                pref_vel = action * agent.target_speed
                sim.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
        times["cedrl_ppo"].append(time.time() - t_start)
        
        # Profile position updates
        t_start = time.time()
        for agent in sim.agents:
            new_pos = sim.rvo_solver.get_agent_position(agent.rvo_id)
            new_vel = sim.rvo_solver.get_agent_velocity(agent.rvo_id)
            agent.update_kinematics(new_pos, new_vel)
            if isinstance(agent, EnvDiffAgent):
                agent.update_history()
        times["position_update"].append(time.time() - t_start)
        
        times["total_step"].append(time.time() - t_step_start)
        
        print(f"Step {step_idx} complete: {times['total_step'][-1]*1000:.1f}ms")
        
    print("\n--- PROFILING RESULTS ---")
    for key, val_list in times.items():
        avg_val = np.mean(val_list) * 1000
        print(f"{key:<25}: {avg_val:>7.2f} ms")

if __name__ == '__main__':
    profile_run()
