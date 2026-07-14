import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import random
import torch
import threading

from crowd_synthesis.simulator import CrowdSimulator
from crowd_synthesis.env.spatial_context import SpatialContext
from crowd_synthesis.agents.base_agent import BaseAgent
from crowd_synthesis.agents.env_diff_agent import EnvDiffAgent
from crowd_synthesis.agents.cedrl_agent import CEDRLAgent

app = FastAPI(title="Crowd Simulation API Server")

# Enable CORS for frontend cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all origins for development simplicity
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Simulation instance and thread safety lock
simulator: Optional[CrowdSimulator] = None
sim_lock = threading.Lock()

sim_config = {
    "emitter_active": True,
    "spawn_interval": 4,
    "max_agents": 35,
    "disturber_ratio": 0.2, # 20% abnormal agents
    "agents_spawned": 0,
    "next_agent_id": 0,
    "grouping_ratio": 0.3,
    "group_size": 3,
    "cohesion_strength": 0.8,
    "current_group_id": 1,
    "group_spawn_counter": 0,
    "anomaly_weights": [0.17, 0.17, 0.16, 0.17, 0.17, 0.16],
    "anomaly_grouping_ratio": 0.0,
    "anomaly_group_size": 2,
    "anomaly_current_group_id": 100,
    "anomaly_group_spawn_counter": 0,
}

# Abnormal state mapper
STATE_NAMES = {
    0: "Moving Normal",
    1: "Slowing Down",
    2: "Going Opposite",
    3: "Stopped Suddenly",
    4: "Aggressive Charge",
    5: "Social Talking"
}

# Abnormal agent dynamic states (agent_id -> (state_index, elapsed_time))
abnormal_states = {}
# Unified agent psychological states (agent_id -> "normal" | "panicked" | "annoyed" | "fighting" | "talking")
agent_reactions = {}
# Active social interactions (agent_id -> {"type": "fighting" | "talking", "partner_id": int, "timer": float})
active_interactions = {}
# Agent cooldowns to prevent talking loops (agent_id -> cooldown_remaining_seconds)
agent_cooldowns = {}

# Input Pydantic models
class InitConfig(BaseModel):
    width: float = 30.0
    height: float = 30.0
    mode: str = "corridor"  # "corridor" or "umrah"
    emitter_active: bool = True
    spawn_interval: int = 4
    max_agents: int = 35
    disturber_ratio: float = 0.2
    num_initial_fillers: int = 5
    num_initial_anomalies: int = 1
    grouping_ratio: float = 0.3
    group_size: int = 3
    cohesion_strength: float = 0.8
    anomaly_grouping_ratio: float = 0.0
    anomaly_group_size: int = 2
    weight_moving_normal: float = 0.2
    weight_slowing_down: float = 0.2
    weight_going_opposite: float = 0.2
    weight_stopped_suddenly: float = 0.2
    weight_aggressive_charge: float = 0.2
    weight_social_talking: float = 0.2

class RegionConfig(BaseModel):
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    weight_moving_normal: float = 0.2
    weight_slowing_down: float = 0.2
    weight_going_opposite: float = 0.2
    weight_stopped_suddenly: float = 0.2
    weight_aggressive_charge: float = 0.2
    weight_social_talking: float = 0.2

class StepRequest(BaseModel):
    regions: List[RegionConfig] = []
    zone_grid: Optional[List[List[int]]] = None

class InjectAgentRequest(BaseModel):
    x: float
    y: float
    goal_x: float = 27.0
    goal_y: float = 15.0
    state_idx: int = 3 # default Stopped Suddenly
    w_comp: float = 1.0

# Global sim mode & brushed grid zones (30x30 matrix)
sim_mode = "corridor"
zone_grid = [[0] * 30 for _ in range(30)]

# Entry gates around the perimeter in Umrah mode
UMRAH_GATES = [
    np.array([15.0, 2.0], dtype=np.float32),   # Bab al-Salam (North)
    np.array([28.0, 15.0], dtype=np.float32),  # Bab al-Fath (East)
    np.array([15.0, 28.0], dtype=np.float32),  # Bab Abdulaziz (South)
    np.array([2.0, 15.0], dtype=np.float32)    # Bab al-Umrah (West)
]

def set_tawaf_goal(agent, target_radius):
    """Dynamically updates the agent's goal ahead on its Tawaf circle."""
    r = agent.pos - np.array([15.0, 15.0])
    d = np.linalg.norm(r)
    if d < 1e-3:
        r = np.array([0.1, 0.0])
        d = 0.1
    dir_radial = r / d
    # Rotate by ~25 degrees (0.43 radians) counter-clockwise in screen coordinates
    # (Kaabah on left shoulder, moving North -> West -> South -> East)
    cos_theta = np.cos(0.43)
    sin_theta = np.sin(0.43)
    rot_dir = np.array([
        dir_radial[0] * cos_theta + dir_radial[1] * sin_theta,
        -dir_radial[0] * sin_theta + dir_radial[1] * cos_theta
    ])
    agent.goal = np.array([15.0, 15.0]) + target_radius * rot_dir

@app.post("/initialize")
def initialize_sim(config: InitConfig):
    global simulator, sim_config, abnormal_states, agent_reactions, active_interactions, agent_cooldowns, sim_mode, zone_grid
    
    with sim_lock:
        # 1. Reset state registries and update mode
        sim_mode = config.mode
        abnormal_states.clear()
        agent_reactions.clear()
        active_interactions.clear()
        agent_cooldowns.clear()
        
        # 2. Update config
        sim_config["emitter_active"] = config.emitter_active
        sim_config["spawn_interval"] = config.spawn_interval
        sim_config["max_agents"] = config.max_agents
        sim_config["disturber_ratio"] = config.disturber_ratio
        sim_config["grouping_ratio"] = config.grouping_ratio
        sim_config["group_size"] = config.group_size
        sim_config["cohesion_strength"] = config.cohesion_strength
        sim_config["anomaly_grouping_ratio"] = config.anomaly_grouping_ratio
        sim_config["anomaly_group_size"] = config.anomaly_group_size
        sim_config["anomaly_current_group_id"] = 100
        sim_config["anomaly_group_spawn_counter"] = 0
        sim_config["agents_spawned"] = 0
        sim_config["next_agent_id"] = 0
        sim_config["current_group_id"] = 1
        sim_config["group_spawn_counter"] = 0
        
        # Normalize and store anomaly type weights
        weights = [
            config.weight_moving_normal,
            config.weight_slowing_down,
            config.weight_going_opposite,
            config.weight_stopped_suddenly,
            config.weight_aggressive_charge,
            config.weight_social_talking
        ]
        w_sum = sum(weights)
        if w_sum > 0:
            sim_config["anomaly_weights"] = [w / w_sum for w in weights]
        else:
            sim_config["anomaly_weights"] = [1/6] * 6
        
        # 3. Instantiate simulator in selected mode
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        simulator = CrowdSimulator(width=config.width, height=config.height, dt=0.1, device=device, mode=sim_mode)
        
        # Reset zone grid
        zone_grid = [[0] * 30 for _ in range(30)]
        
        # Clear any default spawned agents
        simulator.agents = []
        next_id = 0
        
        if sim_mode == "umrah":
            # Spawn initial fillers for Umrah (Tawaf circulation) from the 4 gates
            for i in range(config.num_initial_fillers):
                gate_pos = random.choice(UMRAH_GATES)
                spawn_pos = gate_pos + np.random.normal(0, 0.4, size=2).astype(np.float32)
                spawn_pos = np.clip(spawn_pos, 1.5, 28.5)
                
                target_radius = random.uniform(4.5, 13.0)
                
                agent = EnvDiffAgent(next_id, spawn_pos, spawn_pos)
                agent.cohesion_scale = config.cohesion_strength
                agent.target_radius = target_radius
                set_tawaf_goal(agent, target_radius)
                
                rvo_idx = simulator.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
                agent.rvo_id = rvo_idx
                simulator.agents.append(agent)
                
                agent_reactions[next_id] = "normal"
                next_id += 1
                sim_config["agents_spawned"] += 1
                
            sim_config["current_group_id"] = 1
            
            # Spawn initial anomalies for Umrah (Tawaf circulation) from the 4 gates
            for i in range(config.num_initial_anomalies):
                gate_pos = random.choice(UMRAH_GATES)
                spawn_pos = gate_pos + np.random.normal(0, 0.4, size=2).astype(np.float32)
                spawn_pos = np.clip(spawn_pos, 1.5, 28.5)
                
                target_radius = random.uniform(4.5, 13.0)
                
                agent = CEDRLAgent(next_id, spawn_pos, spawn_pos, w_comp=1.0)
                agent.target_radius = target_radius
                set_tawaf_goal(agent, target_radius)
                
                rvo_idx = simulator.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
                agent.rvo_id = rvo_idx
                simulator.agents.append(agent)
                
                # Start in a state selected based on parameterized anomaly weights
                initial_state = int(np.random.choice([0, 1, 2, 3, 4, 5], p=sim_config["anomaly_weights"]))
                abnormal_states[next_id] = (initial_state, 0.0)
                agent_reactions[next_id] = "normal"
                
                next_id += 1
                sim_config["agents_spawned"] += 1
                
            sim_config["anomaly_current_group_id"] = 100
        else:
            # Set corridor boundaries (full enclosure to prevent escaping)
            # Top solid block (Y: 20m to 30m)
            simulator.spatial_ctx.add_obstacle_boundary(np.array([0.0, 20.0]), np.array([30.0, 20.0]))
            simulator.rvo_solver.add_obstacle([(0.0, 20.0), (30.0, 20.0), (30.0, 30.0), (0.0, 30.0)])
            
            # Bottom solid block (Y: 0m to 10m)
            simulator.spatial_ctx.add_obstacle_boundary(np.array([0.0, 10.0]), np.array([30.0, 10.0]))
            simulator.rvo_solver.add_obstacle([(0.0, 0.0), (30.0, 0.0), (30.0, 10.0), (0.0, 10.0)])
            
            # Left end boundary block (X: 0m to 1.2m)
            simulator.spatial_ctx.add_obstacle_boundary(np.array([1.2, 10.0]), np.array([1.2, 20.0]))
            simulator.rvo_solver.add_obstacle([(0.0, 10.0), (1.2, 10.0), (1.2, 20.0), (0.0, 20.0)])
            
            simulator.rvo_solver.process_obstacles()
            
            # Spawn initial fillers with grouping assignments
            num_grouped = int(config.num_initial_fillers * config.grouping_ratio)
            group_id_counter = 1
            grouped_count = 0
            
            for i in range(config.num_initial_fillers):
                spawn_pos = np.array([np.random.uniform(4.0, 12.0), np.random.uniform(11.0, 19.0)], dtype=np.float32)
                goal_pos = np.array([27.0, np.random.uniform(11.0, 19.0)], dtype=np.float32)
                
                agent = EnvDiffAgent(next_id, spawn_pos, goal_pos)
                agent.cohesion_scale = config.cohesion_strength
                
                if i < num_grouped:
                    agent.group_id = group_id_counter
                    grouped_count += 1
                    if grouped_count >= config.group_size:
                        group_id_counter += 1
                        grouped_count = 0
                        
                rvo_idx = simulator.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
                agent.rvo_id = rvo_idx
                simulator.agents.append(agent)
                
                agent_reactions[next_id] = "normal"
                next_id += 1
                sim_config["agents_spawned"] += 1
                
            sim_config["current_group_id"] = group_id_counter + 1
            
            # Spawn initial anomalies with group assignments if enabled
            num_grouped_anom = int(config.num_initial_anomalies * config.anomaly_grouping_ratio)
            anom_group_id_counter = 100
            anom_grouped_count = 0
            
            for i in range(config.num_initial_anomalies):
                spawn_pos = np.array([np.random.uniform(15.0, 22.0), np.random.uniform(11.0, 19.0)], dtype=np.float32)
                goal_pos = np.array([3.0, 15.0], dtype=np.float32)
                
                agent = CEDRLAgent(next_id, spawn_pos, goal_pos, w_comp=1.0)
                
                if i < num_grouped_anom:
                    agent.group_id = anom_group_id_counter
                    anom_grouped_count += 1
                    if anom_grouped_count >= config.anomaly_group_size:
                        anom_group_id_counter += 1
                        anom_grouped_count = 0
                        
                rvo_idx = simulator.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
                agent.rvo_id = rvo_idx
                simulator.agents.append(agent)
                
                # Start in a state selected based on parameterized anomaly weights
                initial_state = int(np.random.choice([0, 1, 2, 3, 4, 5], p=sim_config["anomaly_weights"]))
                abnormal_states[next_id] = (initial_state, 0.0)
                agent_reactions[next_id] = "normal"
                
                next_id += 1
                sim_config["agents_spawned"] += 1
                
            sim_config["anomaly_current_group_id"] = anom_group_id_counter + 1
        sim_config["next_agent_id"] = next_id
        
        return {"status": "success", "message": "Simulation initialized", "num_agents": len(simulator.agents)}

@app.post("/step")
def step_sim(req: StepRequest = None):
    global simulator, sim_config, abnormal_states, agent_reactions, active_interactions, agent_cooldowns, sim_mode, zone_grid
    regions = req.regions if req is not None else []
    
    if req is not None and req.zone_grid is not None:
        zone_grid = req.zone_grid
    
    if simulator is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized. Call /initialize first.")
        
    with sim_lock:
        dt = simulator.dt
        
        # 1. Emitter logic
        if sim_config["emitter_active"] and len(simulator.agents) < sim_config["max_agents"]:
            if simulator.step_count % sim_config["spawn_interval"] == 0:
                is_abnormal = (random.random() < sim_config["disturber_ratio"])
                next_id = sim_config["next_agent_id"]
                
                if sim_mode == "umrah":
                    # Spawn at one of the 4 gates
                    gate_pos = random.choice(UMRAH_GATES)
                    spawn_pos = gate_pos + np.random.normal(0, 0.4, size=2).astype(np.float32)
                    spawn_pos = np.clip(spawn_pos, 1.5, 28.5)
                    
                    target_radius = random.uniform(4.5, 13.0)
                    
                    if is_abnormal:
                        agent = CEDRLAgent(next_id, spawn_pos, spawn_pos, w_comp=1.0)
                        agent.target_speed = 1.2
                        initial_state = int(np.random.choice([0, 1, 2, 3, 4, 5], p=sim_config["anomaly_weights"]))
                        abnormal_states[next_id] = (initial_state, 0.0)
                        agent_reactions[next_id] = "normal"
                    else:
                        agent = EnvDiffAgent(next_id, spawn_pos, spawn_pos)
                        agent.target_speed = 1.6
                        agent.cohesion_scale = sim_config["cohesion_strength"]
                        agent_reactions[next_id] = "normal"
                        
                    agent.target_radius = target_radius
                    set_tawaf_goal(agent, target_radius)
                else:
                    # Corridor emitter logic
                    spawn_y = 15.0 + np.random.uniform(-1.5, 1.5)
                    spawn_pos = np.array([3.0, spawn_y], dtype=np.float32)
                    goal_b = np.array([27.0, 15.0], dtype=np.float32)
                    
                    if is_abnormal:
                        agent = CEDRLAgent(next_id, spawn_pos, goal_b, w_comp=1.0)
                        agent.target_speed = 1.2
                        initial_state = int(np.random.choice([0, 1, 2, 3, 4, 5], p=sim_config["anomaly_weights"]))
                        abnormal_states[next_id] = (initial_state, 0.0)
                        agent_reactions[next_id] = "normal"
                        
                        # Group spawning logic for anomalies
                        if sim_config["anomaly_group_spawn_counter"] > 0:
                            agent.group_id = sim_config["anomaly_current_group_id"]
                            sim_config["anomaly_group_spawn_counter"] -= 1
                            if sim_config["anomaly_group_spawn_counter"] == 0:
                                sim_config["anomaly_current_group_id"] += 1
                        else:
                            if random.random() < sim_config["anomaly_grouping_ratio"]:
                                agent.group_id = sim_config["anomaly_current_group_id"]
                                sim_config["anomaly_group_spawn_counter"] = sim_config["anomaly_group_size"] - 1
                                if sim_config["anomaly_group_spawn_counter"] == 0:
                                    sim_config["anomaly_current_group_id"] += 1
                    else:
                        agent = EnvDiffAgent(next_id, spawn_pos, goal_b)
                        agent.target_speed = 1.6
                        agent.cohesion_scale = sim_config["cohesion_strength"]
                        
                        # Group spawning logic: members spawned in succession to stay close
                        if sim_config["group_spawn_counter"] > 0:
                            agent.group_id = sim_config["current_group_id"]
                            sim_config["group_spawn_counter"] -= 1
                            if sim_config["group_spawn_counter"] == 0:
                                sim_config["current_group_id"] += 1
                        else:
                            if random.random() < sim_config["grouping_ratio"]:
                                agent.group_id = sim_config["current_group_id"]
                                sim_config["group_spawn_counter"] = sim_config["group_size"] - 1
                                if sim_config["group_spawn_counter"] == 0:
                                    sim_config["current_group_id"] += 1
                                    
                        agent_reactions[next_id] = "normal"
                        
                rvo_idx = simulator.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
                agent.rvo_id = rvo_idx
                simulator.agents.append(agent)
                
                sim_config["next_agent_id"] += 1
                sim_config["agents_spawned"] += 1
                
        # Update dynamic cohesion scale for existing agents in case it changes
        for agent in simulator.agents:
            if isinstance(agent, EnvDiffAgent):
                agent.cohesion_scale = sim_config["cohesion_strength"]
                
        # 2. Update active interactions timers
        expired_ids = set()
        for agent_id, inter in list(active_interactions.items()):
            inter["timer"] -= dt
            if inter["timer"] <= 0:
                expired_ids.add(agent_id)
                
        # Remove expired interactions and reset behavior states of involved agents
        for agent_id in expired_ids:
            inter = active_interactions.pop(agent_id, None)
            if inter:
                partner_id = inter["partner_id"]
                active_interactions.pop(partner_id, None)
                
                # Apply talking cooldown so they don't immediately start talking again
                if inter["type"] == "talking":
                    agent_cooldowns[agent_id] = 15.0 # 15 seconds cooldown
                    agent_cooldowns[partner_id] = 15.0
                
                # Reset behavior state for any Tier 2 agents involved
                for a in simulator.agents:
                    if a.id in [agent_id, partner_id] and isinstance(a, CEDRLAgent):
                        abnormal_states[a.id] = (0, 0.0) # Reset to moving normal
                        
        # Update active cooldown timers
        for a_id in list(agent_cooldowns.keys()):
            agent_cooldowns[a_id] -= dt
            if agent_cooldowns[a_id] <= 0:
                agent_cooldowns.pop(a_id, None)
                        
        # 3. Update abnormal agent behavior timers and state transitions
        for agent in simulator.agents:
            agent.update_distraction_state(dt)
            if isinstance(agent, CEDRLAgent):
                # Check brushed grid first
                col = int(agent.pos[0])
                row = int(agent.pos[1])
                is_in_brushed_abnormal = False
                if 0 <= col < 30 and 0 <= row < 30:
                    if zone_grid and zone_grid[row][col] == 1:
                        is_in_brushed_abnormal = True
                
                # Check if agent is inside any anomaly region (rectangle)
                in_region = None
                if not is_in_brushed_abnormal:
                    for r in regions:
                        if r.x_min <= agent.pos[0] <= r.x_max and r.y_min <= agent.pos[1] <= r.y_max:
                            in_region = r
                            break
                
                if is_in_brushed_abnormal:
                    if agent.id not in abnormal_states:
                        abnormal_states[agent.id] = (0, 0.0)
                    if agent.id in active_interactions:
                        continue
                    curr_state, elapsed = abnormal_states[agent.id]
                    elapsed += dt
                    if elapsed >= 3.0 or curr_state == 0:
                        elapsed = 0.0
                        p = sim_config["anomaly_weights"]
                        curr_state = int(np.random.choice([0, 1, 2, 3, 4, 5], p=p))
                        
                        # Special handling if state 5 (talking) is chosen
                        if curr_state == 5:
                            partner = None
                            for other in simulator.agents:
                                if other.id == agent.id or other.id in active_interactions:
                                    continue
                                o_col = int(other.pos[0])
                                o_row = int(other.pos[1])
                                if 0 <= o_col < 30 and 0 <= o_row < 30 and zone_grid and zone_grid[o_row][o_col] == 1:
                                    if np.linalg.norm(agent.pos - other.pos) < 1.5:
                                        partner = other
                                        break
                            if partner is not None:
                                talk_timer = random.uniform(2.5, 5.0)
                                active_interactions[agent.id] = {"type": "talking", "partner_id": partner.id, "timer": talk_timer}
                                active_interactions[partner.id] = {"type": "talking", "partner_id": agent.id, "timer": talk_timer}
                                abnormal_states[partner.id] = (5, 0.0)
                                agent_reactions[partner.id] = "talking"
                    abnormal_states[agent.id] = (curr_state, elapsed)
                elif in_region is not None:
                    if agent.id not in abnormal_states:
                        abnormal_states[agent.id] = (0, 0.0)
                    
                    # If currently fighting or talking, hold that state and don't change state automatically
                    if agent.id in active_interactions:
                        continue
                        
                    curr_state, elapsed = abnormal_states[agent.id]
                    elapsed += dt
                    # Transition if 3 seconds elapsed, OR if the agent was previously normal (0) but just entered a region
                    if elapsed >= 3.0 or curr_state == 0:
                        elapsed = 0.0
                        weights = [
                            in_region.weight_moving_normal,
                            in_region.weight_slowing_down,
                            in_region.weight_going_opposite,
                            in_region.weight_stopped_suddenly,
                            in_region.weight_aggressive_charge,
                            in_region.weight_social_talking
                        ]
                        w_sum = sum(weights)
                        if w_sum > 0:
                            p = [w / w_sum for w in weights]
                        else:
                            p = [1/6] * 6
                        curr_state = int(np.random.choice([0, 1, 2, 3, 4, 5], p=p))
                        
                        # Special handling if state 5 (talking) is chosen
                        if curr_state == 5:
                            # Try to find a talking partner inside the region who is within 1.5m
                            partner = None
                            for other in simulator.agents:
                                if other.id == agent.id or other.id in active_interactions:
                                    continue
                                if in_region.x_min <= other.pos[0] <= in_region.x_max and in_region.y_min <= other.pos[1] <= in_region.y_max:
                                    if np.linalg.norm(agent.pos - other.pos) < 1.5:
                                        partner = other
                                        break
                            if partner is not None:
                                talk_timer = random.uniform(2.5, 5.0)
                                active_interactions[agent.id] = {"type": "talking", "partner_id": partner.id, "timer": talk_timer}
                                active_interactions[partner.id] = {"type": "talking", "partner_id": agent.id, "timer": talk_timer}
                                # Force partner state to 5 (talking)
                                abnormal_states[partner.id] = (5, 0.0)
                                agent_reactions[partner.id] = "talking"
                    abnormal_states[agent.id] = (curr_state, elapsed)
                else:
                    # Outside all regions, force to state 0 (Moving Normal)
                    abnormal_states[agent.id] = (0, 0.0)
                
        # 4. Check for new interactions (Fighting & Talking)
        # 4a. Fighting check: Tier 2 (Aggressive, state 4) near any agent (< 0.8m)
        for agent in simulator.agents:
            if agent.id in active_interactions:
                continue
            if isinstance(agent, CEDRLAgent) and abnormal_states.get(agent.id, (0, 0.0))[0] == 4:
                # Find any other agent within 0.8m
                for other in simulator.agents:
                    if other.id == agent.id or other.id in active_interactions:
                        continue
                    dist = np.linalg.norm(agent.pos - other.pos)
                    if dist < 0.8:
                        active_interactions[agent.id] = {"type": "fighting", "partner_id": other.id, "timer": 3.0}
                        active_interactions[other.id] = {"type": "fighting", "partner_id": agent.id, "timer": 3.0}
                        break
                        
        # 4b. Talking check is now integrated as an anomaly state configuration.
                        
        # 5. Analyze and register psychological states for all agents
        for agent in simulator.agents:
            if agent.id in active_interactions:
                agent_reactions[agent.id] = active_interactions[agent.id]["type"]
            elif isinstance(agent, EnvDiffAgent):
                reaction = "normal"
                # Check for panic (near aggressive agent < 3.5m or fight < 3.5m)
                is_panicked = False
                for other in simulator.agents:
                    if isinstance(other, CEDRLAgent) and abnormal_states.get(other.id, (0, 0.0))[0] == 4:
                        if np.linalg.norm(other.pos - agent.pos) < 3.5:
                            is_panicked = True
                            break
                for fid, inter in active_interactions.items():
                    if inter["type"] == "fighting":
                        f_agent = next((a for a in simulator.agents if a.id == fid), None)
                        if f_agent and np.linalg.norm(agent.pos - f_agent.pos) < 3.5:
                            is_panicked = True
                            break
                
                if is_panicked:
                    reaction = "panicked"
                else:
                    # Check for annoyed (abnormal agent slows down / stops / opposite in front < 2.5m)
                    for other in simulator.agents:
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
                # Abnormal agents not interacting are in normal reaction state
                agent_reactions[agent.id] = "normal"
                
        # Update dynamic goals for Umrah/Tawaf
        if sim_mode == "umrah":
            for agent in simulator.agents:
                target_radius = getattr(agent, "target_radius", 8.0)
                set_tawaf_goal(agent, target_radius)

        # 6. Compute preferred velocities incorporating psychological states and interactions
        for agent in simulator.agents:
            reaction = agent_reactions.get(agent.id, "normal")
            
            if reaction == "fighting":
                # Scuffling scritch-scratch random jitter
                pref_vel = np.random.uniform(-0.4, 0.4, size=2).astype(np.float32)
                simulator.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                
            elif reaction == "talking":
                # Stand still
                pref_vel = np.array([0.0, 0.0], dtype=np.float32)
                simulator.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                
            elif isinstance(agent, EnvDiffAgent):
                # Standard diffusion preferred velocity
                pref_vel = agent.compute_preferred_velocity(
                    simulator.spatial_ctx, 
                    simulator.agents, 
                    simulator.unet_model, 
                    simulator.encoder_model, 
                    dt, 
                    simulator.device
                )
                
                if reaction == "panicked":
                    # Flee from closest aggressive agent or active fight
                    closest_danger_pos = None
                    min_dist = float('inf')
                    for other in simulator.agents:
                        # Check aggressive agents
                        if isinstance(other, CEDRLAgent) and abnormal_states.get(other.id, (0, 0.0))[0] == 4:
                            d = np.linalg.norm(other.pos - agent.pos)
                            if d < min_dist:
                                min_dist = d
                                closest_danger_pos = other.pos
                        # Check fighting agents
                        elif agent_reactions.get(other.id) == "fighting":
                            d = np.linalg.norm(other.pos - agent.pos)
                            if d < min_dist:
                                min_dist = d
                                closest_danger_pos = other.pos
                                
                    if closest_danger_pos is not None:
                        flee_dir = agent.pos - closest_danger_pos
                        flee_dir_norm = flee_dir / (np.linalg.norm(flee_dir) + 1e-5)
                        pref_vel = flee_dir_norm * 2.2 # run fast
                elif reaction == "annoyed":
                    perp_dir = np.array([-agent.heading[1], agent.heading[0]], dtype=np.float32)
                    steer_side = 1.0 if agent.pos[1] < 15.0 else -1.0
                    pref_vel = (agent.heading * 0.8) + (perp_dir * steer_side * 1.0)
                    pref_vel = (pref_vel / np.linalg.norm(pref_vel)) * 1.1 # slow avoid
                    
                # Apply speed factors from brushed grid
                col = int(agent.pos[0])
                row = int(agent.pos[1])
                if 0 <= col < 30 and 0 <= row < 30 and zone_grid:
                    cell_type = zone_grid[row][col]
                    if cell_type == 2:   # Wait
                        pref_vel = pref_vel * 0.1
                    elif cell_type == 3: # Slow
                        pref_vel = pref_vel * 0.5
                    elif cell_type == 4: # Fast
                        pref_vel = pref_vel * 1.5
                        
                simulator.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                
            elif isinstance(agent, CEDRLAgent):
                curr_state, _ = abnormal_states.get(agent.id, (0, 0.0))
                # Support dynamic agent goal in umrah mode
                goal_b = agent.goal if hasattr(agent, "goal") else np.array([27.0, 15.0], dtype=np.float32)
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
                    for other in simulator.agents:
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
                elif curr_state == 5:
                    pref_vel = np.array([0.0, 0.0], dtype=np.float32)
                        
                # Apply group cohesion pull if grouped
                if agent.group_id > 0:
                    f_group = np.array([0.0, 0.0], dtype=np.float32)
                    group_neighbors = 0
                    for other in simulator.agents:
                        if other.id != agent.id and other.group_id == agent.group_id:
                            dot_val = np.clip(np.dot(agent.heading, other.heading), -1.0, 1.0)
                            angle = np.degrees(np.arccos(dot_val))
                            if angle < 30.0:
                                f_group += (other.pos - agent.pos)
                                group_neighbors += 1
                    if group_neighbors > 0:
                        f_group = (f_group / group_neighbors) * sim_config["cohesion_strength"]
                        # Adjust preferred velocity to pull group members together
                        pref_vel = pref_vel + f_group * 0.6
                        
                agent.apply_policy_action(np.array([0.0, 0.0]), dt)
                
                # Apply speed factors from brushed grid
                col = int(agent.pos[0])
                row = int(agent.pos[1])
                if 0 <= col < 30 and 0 <= row < 30 and zone_grid:
                    cell_type = zone_grid[row][col]
                    if cell_type == 2:   # Wait
                        pref_vel = pref_vel * 0.1
                    elif cell_type == 3: # Slow
                        pref_vel = pref_vel * 0.5
                    elif cell_type == 4: # Fast
                        pref_vel = pref_vel * 1.5

                simulator.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                
        # 7. RVO physics updates
        for agent in simulator.agents:
            simulator.rvo_solver.set_agent_position(agent.rvo_id, agent.pos)
            simulator.rvo_solver.set_agent_velocity(agent.rvo_id, agent.vel)
            
        simulator.rvo_solver.step()
        
        # 8. Pull back coordinates and apply heading overrides
        agent_states = []
        for agent in simulator.agents:
            new_pos = simulator.rvo_solver.get_agent_position(agent.rvo_id)
            new_vel = simulator.rvo_solver.get_agent_velocity(agent.rvo_id)
            agent.update_kinematics(new_pos, new_vel)
            
        # 8b. Clean up agents that have reached the exit goal (disappear to save resources)
        if sim_mode != "umrah":
            exit_pos = np.array([27.0, 15.0], dtype=np.float32)
            remaining_agents = []
            for agent in simulator.agents:
                dist_exit = np.linalg.norm(agent.pos - exit_pos)
                has_reached = (agent.pos[0] >= 26.5) or (dist_exit < 1.5)
                
                if has_reached:
                    # Teleport RVO body far away and disable preferred velocity
                    simulator.rvo_solver.set_agent_position(agent.rvo_id, np.array([9999.0, 9999.0], dtype=np.float32))
                    simulator.rvo_solver.set_pref_velocity(agent.rvo_id, np.array([0.0, 0.0], dtype=np.float32))
                    
                    # Clear active interactions if this agent was in one
                    if agent.id in active_interactions:
                        inter = active_interactions.pop(agent.id)
                        partner_id = inter["partner_id"]
                        active_interactions.pop(partner_id, None)
                        agent_reactions[partner_id] = "normal"
                        agent_cooldowns[partner_id] = 8.0 # Put partner on talking cooldown
                        
                    # Clean up states
                    abnormal_states.pop(agent.id, None)
                    agent_reactions.pop(agent.id, None)
                    agent_cooldowns.pop(agent.id, None)
                else:
                    remaining_agents.append(agent)
                    
            simulator.agents = remaining_agents
            
        # Override headings for talking agents to face each other
        for agent_id, inter in active_interactions.items():
            if inter["type"] == "talking":
                partner_id = inter["partner_id"]
                agent_a = next((a for a in simulator.agents if a.id == agent_id), None)
                agent_b = next((a for a in simulator.agents if a.id == partner_id), None)
                if agent_a and agent_b:
                    to_partner = agent_b.pos - agent_a.pos
                    dist = np.linalg.norm(to_partner)
                    if dist > 1e-4:
                        agent_a.heading = to_partner / dist
                        
        for agent in simulator.agents:
            react_state = agent_reactions.get(agent.id, "normal")
            if isinstance(agent, EnvDiffAgent):
                agent.update_history()
                agent_states.append({
                    "id": agent.id,
                    "x": float(agent.pos[0]),
                    "y": float(agent.pos[1]),
                    "vx": float(agent.vel[0]),
                    "vy": float(agent.vel[1]),
                    "heading_x": float(agent.heading[0]),
                    "heading_y": float(agent.heading[1]),
                    "type": "filler",
                    "reaction": react_state,
                    "state": "Normal Walker",
                    "group_id": int(agent.group_id)
                })
            elif isinstance(agent, CEDRLAgent):
                curr_state, _ = abnormal_states.get(agent.id, (0, 0.0))
                agent_states.append({
                    "id": agent.id,
                    "x": float(agent.pos[0]),
                    "y": float(agent.pos[1]),
                    "vx": float(agent.vel[0]),
                    "vy": float(agent.vel[1]),
                    "heading_x": float(agent.heading[0]),
                    "heading_y": float(agent.heading[1]),
                    "type": "anomaly",
                    "reaction": react_state,
                    "state": STATE_NAMES[curr_state],
                    "group_id": int(agent.group_id)
                })
                
        simulator.check_collisions()
        simulator.global_time += dt
        simulator.step_count += 1
        
        # Calculate counts including new reaction states
        counts = {"normal": 0, "panicked": 0, "annoyed": 0, "fighting": 0, "talking": 0}
        for agent in simulator.agents:
            react_state = agent_reactions.get(agent.id, "normal")
            if react_state in counts:
                counts[react_state] += 1
                
        return {
            "step": simulator.step_count,
            "time": simulator.global_time,
            "collisions": simulator.num_collisions,
            "metrics": counts,
            "agents": agent_states
        }

@app.post("/inject_agent")
def inject_agent(req: InjectAgentRequest):
    global simulator, sim_config, abnormal_states, agent_reactions, sim_mode
    
    if simulator is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized.")
        
    with sim_lock:
        next_id = sim_config["next_agent_id"]
        pos = np.array([req.x, req.y], dtype=np.float32)
        
        if sim_mode == "umrah":
            # Determine target radius based on clicked coordinates
            r = pos - np.array([15.0, 15.0])
            target_radius = np.linalg.norm(r)
            # Clamp target radius to valid boundaries
            target_radius = np.clip(target_radius, 4.5, 13.0)
            
            # Position can be kept at where the user clicked, but target goal should circulate
            agent = CEDRLAgent(next_id, pos, pos, w_comp=req.w_comp)
            agent.target_radius = target_radius
            set_tawaf_goal(agent, target_radius)
        else:
            goal = np.array([req.goal_x, req.goal_y], dtype=np.float32)
            agent = CEDRLAgent(next_id, pos, goal, w_comp=req.w_comp)
            
        rvo_idx = simulator.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
        agent.rvo_id = rvo_idx
        
        simulator.agents.append(agent)
        abnormal_states[next_id] = (req.state_idx, 0.0) # Set to specified state
        agent_reactions[next_id] = "normal"
        
        sim_config["next_agent_id"] += 1
        sim_config["agents_spawned"] += 1
        
        return {"status": "success", "agent_id": next_id, "message": f"Injected abnormal agent in state '{STATE_NAMES[req.state_idx]}'"}

@app.get("/metrics")
def get_metrics():
    global simulator, abnormal_states, agent_reactions
    
    if simulator is None:
        return {"active": False}
        
    with sim_lock:
        counts = {"normal": 0, "panicked": 0, "annoyed": 0, "fighting": 0, "talking": 0}
        for agent in simulator.agents:
            react_state = agent_reactions.get(agent.id, "normal")
            if react_state in counts:
                counts[react_state] += 1
                
        return {
            "active": True,
            "step": simulator.step_count,
            "time": simulator.global_time,
            "collisions": simulator.num_collisions,
            "normal_count": counts["normal"],
            "panicked_count": counts["panicked"],
            "annoyed_count": counts["annoyed"],
            "fighting_count": counts["fighting"],
            "talking_count": counts["talking"],
            "total_agents": len(simulator.agents)
        }

if __name__ == "__main__":
    uvicorn.run("backend_server:app", host="127.0.0.1", port=8000, reload=False)
