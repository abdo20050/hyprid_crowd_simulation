import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import shutil
import random

from crowd_synthesis.simulator import CrowdSimulator
from crowd_synthesis.env.spatial_context import SpatialContext
from crowd_synthesis.agents.base_agent import BaseAgent
from crowd_synthesis.agents.env_diff_agent import EnvDiffAgent
from crowd_synthesis.agents.cedrl_agent import CEDRLAgent

def run_simulation_recording():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    width, height = 30.0, 30.0
    dt = 0.1
    sim = CrowdSimulator(width=width, height=height, dt=dt, device=device)
    
    # Clear any default agents from simulator constructor
    sim.agents = []
    
    # Corridor wall boundaries
    sim.spatial_ctx.add_obstacle_boundary(np.array([1.0, 20.0]), np.array([29.0, 20.0]))
    sim.rvo_solver.add_obstacle([(1.0, 20.0), (29.0, 20.0)])
    sim.spatial_ctx.add_obstacle_boundary(np.array([1.0, 10.0]), np.array([29.0, 10.0]))
    sim.rvo_solver.add_obstacle([(1.0, 10.0), (29.0, 10.0)])
    sim.rvo_solver.process_obstacles()
    
    emitter_a = np.array([3.0, 15.0], dtype=np.float32)
    goal_b = np.array([27.0, 15.0], dtype=np.float32)
    
    # Temporary frame directory
    frame_dir = "temp_frames"
    os.makedirs(frame_dir, exist_ok=True)
    
    total_steps = 150
    spawn_interval = 4 # spawn every 0.4 seconds
    max_agents = 25
    agents_spawned = 0
    next_agent_id = 0
    
    # Group parameters
    grouping_ratio = 0.3
    group_size = 3
    cohesion_strength = 0.8
    current_group_id = 1
    group_spawn_counter = 0
    
    STATE_NAMES = {
        0: "Moving Normal",
        1: "Slowing Down",
        2: "Going Opposite",
        3: "Stopped Suddenly",
        4: "Aggressive Charge"
    }
    
    # abnormal_states: agent_id -> (current_state, state_timer)
    abnormal_states = {}
    
    # agent_reactions: agent_id -> "normal" | "panicked" | "annoyed" | "fighting" | "talking"
    agent_reactions = {}
    
    # active_interactions: agent_id -> {"type": "fighting" | "talking", "partner_id": int, "timer": float}
    active_interactions = {}
    
    frames = []
    
    print("Recording simulation with crowd group cohesion and interactive social interactions...")
    
    for step in range(total_steps):
        # Emitter logic at Point A
        if agents_spawned < max_agents and step % spawn_interval == 0:
            spawn_y = 15.0 + np.random.uniform(-1.5, 1.5)
            spawn_pos = np.array([3.0, spawn_y], dtype=np.float32)
            
            is_abnormal = (agents_spawned % 5 == 4)
            
            if is_abnormal:
                agent = CEDRLAgent(next_agent_id, spawn_pos, goal_b, w_comp=1.0)
                agent.target_speed = 1.2
                abnormal_states[next_agent_id] = (0, 0.0)
                agent_reactions[next_agent_id] = "normal"
            else:
                agent = EnvDiffAgent(next_agent_id, spawn_pos, goal_b)
                agent.target_speed = 1.6
                agent.cohesion_scale = cohesion_strength
                
                # Group spawning
                if group_spawn_counter > 0:
                    agent.group_id = current_group_id
                    group_spawn_counter -= 1
                    if group_spawn_counter == 0:
                        current_group_id += 1
                else:
                    if random.random() < grouping_ratio:
                        agent.group_id = current_group_id
                        group_spawn_counter = group_size - 1
                        if group_spawn_counter == 0:
                            current_group_id += 1
                            
                agent_reactions[next_agent_id] = "normal"
                
            rvo_idx = sim.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
            agent.rvo_id = rvo_idx
            
            sim.agents.append(agent)
            agents_spawned += 1
            next_agent_id += 1
            
        # 1. Update active interactions timers
        expired_ids = set()
        for agent_id, inter in list(active_interactions.items()):
            inter["timer"] -= dt
            if inter["timer"] <= 0:
                expired_ids.add(agent_id)
                
        # Remove expired interactions
        for agent_id in expired_ids:
            inter = active_interactions.pop(agent_id, None)
            if inter:
                partner_id = inter["partner_id"]
                active_interactions.pop(partner_id, None)
                for a in sim.agents:
                    if a.id in [agent_id, partner_id] and isinstance(a, CEDRLAgent):
                        abnormal_states[a.id] = (0, 0.0) # Reset to moving normal
                        
        # 2. Update abnormal agent behavior state transitions
        for agent in sim.agents:
            agent.update_distraction_state(dt)
            if isinstance(agent, CEDRLAgent):
                if agent.id not in abnormal_states:
                    abnormal_states[agent.id] = (0, 0.0)
                    
                if agent.id in active_interactions:
                    continue
                    
                curr_state, elapsed = abnormal_states[agent.id]
                elapsed += dt
                if elapsed >= 3.0:
                    elapsed = 0.0
                    curr_state = np.random.choice([0, 1, 2, 3, 4])
                abnormal_states[agent.id] = (curr_state, elapsed)
                
        # 3. Check for new interactions (Fighting & Talking)
        # Fighting Check
        for agent in sim.agents:
            if agent.id in active_interactions:
                continue
            if isinstance(agent, CEDRLAgent) and abnormal_states.get(agent.id, (0, 0.0))[0] == 4:
                # Find any other agent within 0.8m
                for other in sim.agents:
                    if other.id == agent.id or other.id in active_interactions:
                        continue
                    dist = np.linalg.norm(agent.pos - other.pos)
                    if dist < 0.8:
                        active_interactions[agent.id] = {"type": "fighting", "partner_id": other.id, "timer": 3.0}
                        active_interactions[other.id] = {"type": "fighting", "partner_id": agent.id, "timer": 3.0}
                        break
                        
        # Talking Check
        for i, agent in enumerate(sim.agents):
            if agent.id in active_interactions:
                continue
                
            is_panicked = False
            for other in sim.agents:
                if isinstance(other, CEDRLAgent) and abnormal_states.get(other.id, (0, 0.0))[0] == 4:
                    if np.linalg.norm(agent.pos - other.pos) < 3.5:
                        is_panicked = True
                        break
            for fid, inter in active_interactions.items():
                if inter["type"] == "fighting":
                    f_agent = next((a for a in sim.agents if a.id == fid), None)
                    if f_agent and np.linalg.norm(agent.pos - f_agent.pos) < 3.5:
                        is_panicked = True
                        break
            if is_panicked:
                continue
                
            if isinstance(agent, CEDRLAgent) and abnormal_states.get(agent.id, (0, 0.0))[0] == 4:
                continue
                
            for other in sim.agents[i+1:]:
                if other.id in active_interactions:
                    continue
                    
                other_panicked = False
                for o2 in sim.agents:
                    if isinstance(o2, CEDRLAgent) and abnormal_states.get(o2.id, (0, 0.0))[0] == 4:
                        if np.linalg.norm(other.pos - o2.pos) < 3.5:
                            other_panicked = True
                            break
                for fid, inter in active_interactions.items():
                    if inter["type"] == "fighting":
                        f_agent = next((a for a in sim.agents if a.id == fid), None)
                        if f_agent and np.linalg.norm(other.pos - f_agent.pos) < 3.5:
                            other_panicked = True
                            break
                if other_panicked:
                    continue
                    
                if isinstance(other, CEDRLAgent) and abnormal_states.get(other.id, (0, 0.0))[0] == 4:
                    continue
                    
                dist = np.linalg.norm(agent.pos - other.pos)
                if dist < 1.2:
                    if random.random() < 0.015:
                        active_interactions[agent.id] = {"type": "talking", "partner_id": other.id, "timer": 4.0}
                        active_interactions[other.id] = {"type": "talking", "partner_id": agent.id, "timer": 4.0}
                        break
                        
        # 4. Analyze psychological impact on normal crowd
        for agent in sim.agents:
            if agent.id in active_interactions:
                agent_reactions[agent.id] = active_interactions[agent.id]["type"]
            elif isinstance(agent, EnvDiffAgent):
                reaction = "normal"
                # Check for panic (near aggressive agent < 3.5m or fight < 3.5m)
                is_panicked = False
                for other in sim.agents:
                    if isinstance(other, CEDRLAgent) and abnormal_states.get(other.id, (0, 0.0))[0] == 4:
                        if np.linalg.norm(other.pos - agent.pos) < 3.5:
                            is_panicked = True
                            break
                for fid, inter in active_interactions.items():
                    if inter["type"] == "fighting":
                        f_agent = next((a for a in sim.agents if a.id == fid), None)
                        if f_agent and np.linalg.norm(agent.pos - f_agent.pos) < 3.5:
                            is_panicked = True
                            break
                            
                if is_panicked:
                    reaction = "panicked"
                else:
                    for other in sim.agents:
                        if isinstance(other, CEDRLAgent):
                            dist = np.linalg.norm(other.pos - agent.pos)
                            if dist < 2.5:
                                other_state, _ = abnormal_states.get(other.id, (0, 0.0))
                                if other_state in [1, 2, 3]:
                                    to_other = other.pos - agent.pos
                                    if np.dot(agent.heading, to_other) > 0: # other in front
                                        reaction = "annoyed"
                                        break
                agent_reactions[agent.id] = reaction
            else:
                agent_reactions[agent.id] = "normal"
                
        # 5. Compute preferred velocity targets incorporating overrides
        for agent in sim.agents:
            reaction = agent_reactions.get(agent.id, "normal")
            
            if reaction == "fighting":
                pref_vel = np.random.uniform(-0.4, 0.4, size=2).astype(np.float32)
                sim.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
            elif reaction == "talking":
                pref_vel = np.array([0.0, 0.0], dtype=np.float32)
                sim.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
            elif isinstance(agent, EnvDiffAgent):
                pref_vel = agent.compute_preferred_velocity(
                    sim.spatial_ctx, 
                    sim.agents, 
                    sim.unet_model, 
                    sim.encoder_model, 
                    dt, 
                    sim.device
                )
                
                if reaction == "panicked":
                    closest_danger_pos = None
                    min_dist = float('inf')
                    for other in sim.agents:
                        if isinstance(other, CEDRLAgent) and abnormal_states.get(other.id, (0, 0.0))[0] == 4:
                            d = np.linalg.norm(other.pos - agent.pos)
                            if d < min_dist:
                                min_dist = d
                                closest_danger_pos = other.pos
                        elif agent_reactions.get(other.id) == "fighting":
                            d = np.linalg.norm(other.pos - agent.pos)
                            if d < min_dist:
                                min_dist = d
                                closest_danger_pos = other.pos
                                
                    if closest_danger_pos is not None:
                        flee_dir = agent.pos - closest_danger_pos
                        flee_dir_norm = flee_dir / (np.linalg.norm(flee_dir) + 1e-5)
                        pref_vel = flee_dir_norm * 2.2
                elif reaction == "annoyed":
                    perp_dir = np.array([-agent.heading[1], agent.heading[0]], dtype=np.float32)
                    steer_side = 1.0 if agent.pos[1] < 15.0 else -1.0
                    pref_vel = (agent.heading * 0.8) + (perp_dir * steer_side * 1.0)
                    pref_vel = (pref_vel / np.linalg.norm(pref_vel)) * 1.1
                    
                sim.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
            elif isinstance(agent, CEDRLAgent):
                curr_state, _ = abnormal_states[agent.id]
                to_goal = goal_b - agent.pos
                dist_goal = np.linalg.norm(to_goal)
                goal_dir = to_goal / dist_goal if dist_goal > 1e-4 else np.array([1.0, 0.0])
                
                if curr_state == 0:
                    pref_vel = goal_dir * 1.2
                elif curr_state == 1:
                    pref_vel = goal_dir * 0.3
                elif curr_state == 2:
                    pref_vel = -goal_dir * 1.0
                elif curr_state == 3:
                    pref_vel = np.array([0.0, 0.0], dtype=np.float32)
                elif curr_state == 4:
                    closest_normal = None
                    min_dist = float('inf')
                    for other in sim.agents:
                        if isinstance(other, EnvDiffAgent):
                            dist = np.linalg.norm(other.pos - agent.pos)
                            if dist < min_dist and dist < 6.0:
                                min_dist = dist
                                closest_normal = other
                    if closest_normal is not None:
                        charge_dir = closest_normal.pos - agent.pos
                        charge_dir_norm = charge_dir / (np.linalg.norm(charge_dir) + 1e-5)
                        pref_vel = charge_dir_norm * 2.2
                    else:
                        pref_vel = goal_dir * 2.2
                        
                agent.apply_policy_action(np.array([0.0, 0.0]), dt)
                sim.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                
        # 6. Sync positions to RVO solver
        for agent in sim.agents:
            sim.rvo_solver.set_agent_position(agent.rvo_id, agent.pos)
            sim.rvo_solver.set_agent_velocity(agent.rvo_id, agent.vel)
            
        # 7. RVO collision avoidance step
        sim.rvo_solver.step()
        
        # 8. Extract updated states back and apply talking heading overrides
        for agent in sim.agents:
            new_pos = sim.rvo_solver.get_agent_position(agent.rvo_id)
            new_vel = sim.rvo_solver.get_agent_velocity(agent.rvo_id)
            agent.update_kinematics(new_pos, new_vel)
            if isinstance(agent, EnvDiffAgent):
                agent.update_history()
                
        # Override headings for talking agents to face each other
        for agent_id, inter in active_interactions.items():
            if inter["type"] == "talking":
                partner_id = inter["partner_id"]
                agent_a = next((a for a in sim.agents if a.id == agent_id), None)
                agent_b = next((a for a in sim.agents if a.id == partner_id), None)
                if agent_a and agent_b:
                    to_partner = agent_b.pos - agent_a.pos
                    dist = np.linalg.norm(to_partner)
                    if dist > 1e-4:
                        agent_a.heading = to_partner / dist
                        
        sim.check_collisions()
        sim.global_time += dt
        sim.step_count += 1
        
        # Count psychological states for live statistics on plot
        counts = {"normal": 0, "panicked": 0, "annoyed": 0, "fighting": 0, "talking": 0}
        for agent in sim.agents:
            react_state = agent_reactions.get(agent.id, "normal")
            if react_state in counts:
                counts[react_state] += 1
                
        # Render frame
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.axhline(20.0, color='black', linewidth=3, label='Wall boundaries')
        ax.axhline(10.0, color='black', linewidth=3)
        
        ax.plot(emitter_a[0], emitter_a[1], 'go', markersize=12, label='Emitter A')
        ax.plot(goal_b[0], goal_b[1], 'ro', markersize=12, label='Goal B')
        
        # Draw talking partner lines
        for agent in sim.agents:
            if agent_reactions.get(agent.id) == "talking":
                partner = next((a for a in sim.agents if a.id != agent.id and agent_reactions.get(a.id) == "talking" and np.linalg.norm(a.pos - agent.pos) < 1.4), None)
                if partner and agent.id < partner.id:
                    ax.plot([agent.pos[0], partner.pos[0]], [agent.pos[1], partner.pos[1]], color='purple', linestyle=':', linewidth=2, alpha=0.6)
                    
        # Draw walking group lines
        for agent in sim.agents:
            if isinstance(agent, EnvDiffAgent) and agent.group_id > 0:
                for other in sim.agents:
                    if other.id > agent.id and isinstance(other, EnvDiffAgent) and other.group_id == agent.group_id:
                        dist = np.linalg.norm(other.pos - agent.pos)
                        if dist < 4.0:
                            ax.plot([agent.pos[0], other.pos[0]], [agent.pos[1], other.pos[1]], color='blue', linestyle='--', linewidth=1, alpha=0.3)
        
        for agent in sim.agents:
            react_state = agent_reactions.get(agent.id, "normal")
            
            if react_state == "normal":
                if isinstance(agent, EnvDiffAgent):
                    color = 'blue'
                    label = 'Normal (Tier 1)' if 'Normal (Tier 1)' not in ax.get_legend_handles_labels()[1] else ""
                    marker = 'o'
                else:
                    color = 'red'
                    label = 'Abnormal Agent (Tier 2)' if 'Abnormal Agent (Tier 2)' not in ax.get_legend_handles_labels()[1] else ""
                    marker = '^'
            elif react_state == "panicked":
                color = 'orange'
                label = 'Panicked (Fleeing)' if 'Panicked (Fleeing)' not in ax.get_legend_handles_labels()[1] else ""
                marker = 'o'
            elif react_state == "annoyed":
                color = 'magenta'
                label = 'Annoyed (Bypassing)' if 'Annoyed (Bypassing)' not in ax.get_legend_handles_labels()[1] else ""
                marker = 'o'
            elif react_state == "talking":
                color = 'purple'
                label = 'Talking (Interacting)' if 'Talking (Interacting)' not in ax.get_legend_handles_labels()[1] else ""
                marker = 'o'
            elif react_state == "fighting":
                color = 'red'
                label = 'Fighting (Interacting)' if 'Fighting (Interacting)' not in ax.get_legend_handles_labels()[1] else ""
                marker = '*'
                
            ax.plot(agent.pos[0], agent.pos[1], marker, color=color, markersize=10 if react_state == "fighting" else 8, label=label)
            
            # Draw heading arrow
            if react_state != "talking" and np.linalg.norm(agent.vel) > 0.05:
                ax.arrow(agent.pos[0], agent.pos[1], agent.heading[0]*0.6, agent.heading[1]*0.6, 
                         head_width=0.25, head_length=0.25, fc=color, ec=color, alpha=0.6)
            elif react_state == "talking":
                # Draw heading arrow matching interaction target orientation
                ax.arrow(agent.pos[0], agent.pos[1], agent.heading[0]*0.5, agent.heading[1]*0.5, 
                         head_width=0.22, head_length=0.22, fc='purple', ec='purple', alpha=0.7)
                
        # Draw live analytical metrics
        stats_text = (f"Crowd Reaction Metrics:\n"
                      f"- Normal: {counts['normal']}\n"
                      f"- Annoyed: {counts['annoyed']}\n"
                      f"- Panicked: {counts['panicked']}\n"
                      f"- Talking: {counts['talking']}\n"
                      f"- Fighting: {counts['fighting']}")
        ax.text(1.5, 18.0, stats_text, fontsize=9, bbox=dict(facecolor='white', alpha=0.85, boxstyle='round,pad=0.5'))
        
        ax.set_xlim(0, width)
        ax.set_ylim(8, 22)
        ax.set_aspect('equal')
        ax.set_title(f"Crowd Corridor Simulation | Step {step:3d} (t={step*dt:.1f}s)")
        ax.set_xlabel("X (meters)")
        ax.set_ylabel("Y (meters)")
        
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper right')
        
        frame_path = os.path.join(frame_dir, f"frame_{step:03d}.png")
        plt.savefig(frame_path, dpi=100)
        plt.close()
        
        frames.append(Image.open(frame_path))
        
        if step % 20 == 0:
            print(f"Rendered frame {step}/{total_steps}")
            
    # Compile frames to animated GIF in artifacts folder
    artifacts_dir = "/home/abdulna/.gemini/antigravity-ide/brain/ef3e42c8-a0ba-40ec-969d-74172f5e70ca"
    os.makedirs(artifacts_dir, exist_ok=True)
    gif_path = os.path.join(artifacts_dir, "crowd_simulation.gif")
    
    print(f"Compiling frames into animated GIF: {gif_path}...")
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0
    )
    
    shutil.rmtree(frame_dir)
    print("Simulation recording successfully completed!")

if __name__ == "__main__":
    run_simulation_recording()
