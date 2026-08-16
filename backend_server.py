import time
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import random
import torch
torch.backends.cudnn.enabled = False
import os
# Configure PyTorch CPU thread count to utilize the allocated cores
num_cores = os.cpu_count() or 4
torch.set_num_threads(num_cores)
import threading
import requests
import psutil
import os

from crowd_synthesis.simulator import CrowdSimulator
from crowd_synthesis.env.rvo_solver import RVOSolver
from crowd_synthesis.env.rvo_gpu_solver import RVOGPUSolver
from crowd_synthesis.agents.base_agent import BaseAgent
from crowd_synthesis.agents.env_diff_agent import EnvDiffAgent, compute_social_forces_gpu
from crowd_synthesis.agents.cedrl_agent import CEDRLAgent
from ibex_manager import IbexManager
from crowd_exporter import CrowdDataBuffer
from scipy.spatial import KDTree
import math

ibex_manager = IbexManager()
crowd_data_buffer = CrowdDataBuffer()
export_config = {
    "auto_schedule": False,
    "start_step": 0,
    "end_step": 200
}
proxy_session = requests.Session()

def proxy_request(method: str, path: str, json_data: dict = None):
    url = f"http://127.0.0.1:8500{path}"
    try:
        if method == "POST":
            r = proxy_session.post(url, json=json_data, timeout=30)
        else:
            r = proxy_session.get(url, timeout=30)
        return r.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Proxy connection to IBEX failed: {str(e)}")

app = FastAPI(title="Crowd Simulation API Server")

# Enable CORS for frontend cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all origins for development simplicity
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root_info():
    global simulator
    with sim_lock:
        total_agents = len(simulator.agents) if simulator is not None else 0
        step_count = simulator.step_count if simulator is not None else 0
        global_time = round(simulator.global_time, 2) if simulator is not None else 0.0
        
    return {
        "status": "online",
        "service": "Hybrid Dual-Tier Crowd Simulation API Server",
        "version": "2.0-ibex",
        "mode": sim_mode if 'sim_mode' in globals() else "corridor",
        "simulator_initialized": simulator is not None,
        "active_agents": total_agents,
        "step_count": step_count,
        "global_time": global_time,
        "documentation": "/docs",
        "endpoints": {
            "initialize": "POST /initialize",
            "step": "POST /step",
            "metrics": "GET /metrics",
            "resources": "GET /resources",
            "websocket": "WS /ws",
            "ibex_status": "GET /ibex/status"
        }
    }

# Global Simulation instance and thread safety lock
simulator: Optional[CrowdSimulator] = None
sim_lock = threading.Lock()

sim_config = {
    "emitter_active": True,
    "spawn_interval": 4,
    "spawn_number": 1,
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
# Stores position of blocking abnormal agent causing annoyed reaction (agent_id -> blocking_pos_2d)
annoyed_targets = {}
# Stores locked detour side preference (+1.0 = left, -1.0 = right) during annoyed reaction
annoyed_sides = {}

# Input Pydantic models
class InitConfig(BaseModel):
    width: float = 30.0
    height: float = 30.0
    mode: str = "corridor"  # "corridor" or "umrah"
    emitter_active: bool = True
    spawn_interval: int = 4
    spawn_number: int = 1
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
    steps_count: Optional[int] = 1

class InjectAgentRequest(BaseModel):
    x: float
    y: float
    goal_x: float = 27.0
    goal_y: float = 15.0
    state_idx: int = 3 # default Stopped Suddenly
    w_comp: float = 1.0

# Server-side event log buffer & lock
server_logs = []
logs_lock = threading.Lock()

def log_event(message: str, level: str = "INFO"):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{timestamp}] [{level}] {message}"
    print(entry, flush=True)
    with logs_lock:
        server_logs.append(entry)
        if len(server_logs) > 500:
            server_logs.pop(0)

def sync_rvo_solvers(sim: CrowdSimulator):
    """
    Rebuilds CPU RVO solver and GPU RVO solver from active sim.agents.
    Ensures 100% 1-to-1 indexing and perfect synchronization between Python agents,
    CPU RVO2 solver, and GPU CUDA physics solver.
    """
    if sim is None:
        return

    # 1. Create fresh CPU RVO Solver
    new_rvo_solver = RVOSolver(time_step=sim.dt)
    
    # Add obstacles depending on scenario mode
    if sim.mode == 'umrah':
        new_rvo_solver.add_obstacle([(1.0, 1.0), (29.0, 1.0), (29.0, 29.0), (1.0, 29.0)]) # boundary
        new_rvo_solver.add_obstacle([(12.0, 12.0), (18.0, 12.0), (18.0, 18.0), (12.0, 18.0)]) # Kaabah
    else:
        new_rvo_solver.add_obstacle([(0.0, 20.0), (30.0, 20.0), (30.0, 30.0), (0.0, 30.0)]) # Top block
        new_rvo_solver.add_obstacle([(0.0, 0.0), (30.0, 0.0), (30.0, 10.0), (0.0, 10.0)]) # Bottom block
        new_rvo_solver.add_obstacle([(0.0, 10.0), (1.2, 10.0), (1.2, 20.0), (0.0, 20.0)]) # Left end
        if getattr(sim, "inner_obstacle", False):
            new_rvo_solver.add_obstacle([(14.0, 14.0), (16.0, 14.0), (16.0, 16.0), (14.0, 16.0)])
            
    new_rvo_solver.process_obstacles()
    
    # 2. Reset GPU RVO Solver
    sim.rvo_gpu_solver.reset()
    
    # 3. Add all active agents to both solvers in exact matching order
    for idx, agent in enumerate(sim.agents):
        rvo_id = new_rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
        agent.rvo_id = rvo_id
        sim.rvo_gpu_solver.add_agent(agent.id, agent.pos, agent.radius, agent.target_speed, agent.vel)
        
    sim.rvo_solver = new_rvo_solver
    sim.gpu_tensors_initialized = False # Force GPU state tensor re-synchronization

@app.get("/logs")
def get_logs(limit: int = 200):
    with logs_lock:
        recent = server_logs[-limit:] if limit > 0 else server_logs
        return {"status": "success", "count": len(recent), "logs": recent}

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
    
    if ibex_manager.status == "running":
        return proxy_request("POST", "/initialize", config.dict())
        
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
        sim_config["spawn_number"] = config.spawn_number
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
                agent.spawn_step = simulator.step_count
                agent.spawn_time = simulator.global_time
                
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
                spawn_pos = np.array([np.random.uniform(4.0, 12.0), np.random.uniform(11.0, 19.0)], dtype=np.float32)
                goal_pos = np.array([27.0, np.random.uniform(11.0, 19.0)], dtype=np.float32)
                
                agent = CEDRLAgent(next_id, spawn_pos, goal_pos, w_comp=1.0)
                agent.spawn_step = simulator.step_count
                agent.spawn_time = simulator.global_time
                
                if i < num_grouped_anom:
                    agent.group_id = anom_group_id_counter
                    anom_grouped_count += 1
                    if anom_grouped_count >= config.anomaly_group_size:
                        anom_group_id_counter += 1
                        anom_grouped_count = 0
                        
                rvo_idx = simulator.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
                agent.rvo_id = rvo_idx
                simulator.agents.append(agent)
                
                # Default initial anomalies to Moving Normal (state 0) moving in the same direction
                initial_state = 0
                abnormal_states[next_id] = (initial_state, 0.0)
                agent_reactions[next_id] = "normal"
                
                next_id += 1
                sim_config["agents_spawned"] += 1
                
        sim_config["next_agent_id"] = next_id
        sync_rvo_solvers(simulator)
        crowd_data_buffer.clear()
        
        log_event(f"Simulation initialized | Mode: {sim_mode.upper()} | Grid: {config.width}mx{config.height}m | Accelerator: {device.upper()}", "INIT")
        log_event(f"Initial population: {len(simulator.agents)} total agents ({config.num_initial_fillers} fillers, {config.num_initial_anomalies} anomalies)", "SPAWN")

        return {
            "status": "success",
            "mode": sim_mode,
            "width": config.width,
            "height": config.height,
            "agents_spawned": len(simulator.agents)
        }

@app.post("/step")
def step_sim(req: StepRequest = None):
    global simulator, sim_config, abnormal_states, agent_reactions, active_interactions, agent_cooldowns, sim_mode, zone_grid
    
    if ibex_manager.status == "running":
        return proxy_request("POST", "/step", req.dict() if req else None)
        
    regions = req.regions if req is not None else []
    
    if req is not None and req.zone_grid is not None:
        zone_grid = req.zone_grid
    
    if simulator is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized. Call /initialize first.")
        
    steps_count = req.steps_count if (req is not None and req.steps_count is not None) else 1

    with sim_lock:
        for _ in range(steps_count):
            dt = simulator.dt
        
            # 1. Emitter logic
            if sim_config["emitter_active"] and simulator.step_count % sim_config["spawn_interval"] == 0:
                spawn_num = sim_config.get("spawn_number", 1)
                for _ in range(spawn_num):
                    if len(simulator.agents) >= sim_config["max_agents"]:
                        break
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
                    
                    agent.spawn_step = simulator.step_count
                    agent.spawn_time = simulator.global_time
                    simulator.agents.append(agent)
            
                    sim_config["next_agent_id"] += 1
                    sim_config["agents_spawned"] += 1
                
                sync_rvo_solvers(simulator)
                log_event(f"Emitter E_A: Spawned {spawn_num} agent(s). Total crowd: {len(simulator.agents)} / {sim_config['max_agents']}", "SPAWN")
                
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
                        if elapsed >= 3.0 or elapsed <= dt:
                            elapsed = 0.001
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
                        # Transition if 3 seconds elapsed, OR if agent just entered the region for the first time
                        if elapsed >= 3.0 or elapsed <= dt:
                            elapsed = 0.001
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
                        annoyed_targets.pop(agent.id, None)
                        annoyed_sides.pop(agent.id, None)
                    else:
                        # Check for annoyed (abnormal agent slows down / stops / opposite in front < 2.5m)
                        blocking_pos = None
                        for other in simulator.agents:
                            if isinstance(other, CEDRLAgent):
                                dist = np.linalg.norm(other.pos - agent.pos)
                                if dist < 2.5:
                                    other_state, _ = abnormal_states.get(other.id, (0, 0.0))
                                    if other_state in [1, 2, 3]:
                                        to_other = other.pos - agent.pos
                                        if np.dot(agent.heading, to_other) > 0: # other in front
                                            reaction = "annoyed"
                                            blocking_pos = other.pos.copy()
                                            break
                        if blocking_pos is not None:
                            annoyed_targets[agent.id] = blocking_pos
                            if agent.id not in annoyed_sides:
                                dy = agent.pos[1] - blocking_pos[1]
                                side = 1.0 if dy >= 0 else -1.0
                                if abs(dy) < 0.05:
                                    side = 1.0 if (agent.id % 2 == 0) else -1.0
                                annoyed_sides[agent.id] = side
                        else:
                            annoyed_targets.pop(agent.id, None)
                            annoyed_sides.pop(agent.id, None)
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
            # --- Strategy 1+2+3: Batched neural inference + KDTree + reduced diffusion steps ---
            
            # Build KDTree once for all neighbor queries this step
            all_positions = np.array([a.pos for a in simulator.agents], dtype=np.float32)
            kdtree = KDTree(all_positions) if len(simulator.agents) > 1 else None
            
            # Separate agents by type and reaction state
            diff_agents_with_idx = []  # (global_idx, agent) for EnvDiffAgents needing diffusion
            diff_agents_override = {}  # global_idx -> reaction for post-processing overrides
            
            for global_idx, agent in enumerate(simulator.agents):
                reaction = agent_reactions.get(agent.id, "normal")
                
                if reaction == "fighting":
                    pref_vel = np.random.uniform(-0.4, 0.4, size=2).astype(np.float32)
                    simulator.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                elif reaction == "talking":
                    pref_vel = np.array([0.0, 0.0], dtype=np.float32)
                    simulator.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                elif isinstance(agent, EnvDiffAgent):
                    diff_agents_with_idx.append((global_idx, agent))
                    diff_agents_override[global_idx] = reaction
                elif isinstance(agent, CEDRLAgent):
                    # CEDRLAgent velocity is cheap (no neural net), handle inline
                    curr_state, _ = abnormal_states.get(agent.id, (0, 0.0))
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
                        # Use KDTree to find nearby agents instead of scanning all
                        if kdtree is not None:
                            nearby_indices = kdtree.query_ball_point(agent.pos, 6.0)
                            for ni in nearby_indices:
                                other = simulator.agents[ni]
                                if isinstance(other, EnvDiffAgent):
                                    dist = np.linalg.norm(other.pos - agent.pos)
                                    if dist < min_dist and dist > 1e-4:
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
                    else:
                        pref_vel = goal_dir * 1.2
                        
                    # Apply group cohesion pull if grouped
                    if agent.group_id > 0 and kdtree is not None:
                        f_group = np.array([0.0, 0.0], dtype=np.float32)
                        group_neighbors = 0
                        nearby_indices = kdtree.query_ball_point(agent.pos, 5.0)
                        for ni in nearby_indices:
                            other = simulator.agents[ni]
                            if other.id != agent.id and other.group_id == agent.group_id:
                                dot_val = np.clip(np.dot(agent.heading, other.heading), -1.0, 1.0)
                                angle = np.degrees(np.arccos(dot_val))
                                if angle < 30.0:
                                    f_group += (other.pos - agent.pos)
                                    group_neighbors += 1
                        if group_neighbors > 0:
                            f_group = (f_group / group_neighbors) * sim_config["cohesion_strength"]
                            pref_vel = pref_vel + f_group * 0.6
                        
                    agent.apply_policy_action(np.array([0.0, 0.0]), dt)
                
                    # Apply speed factors from brushed grid
                    col = int(agent.pos[0])
                    row = int(agent.pos[1])
                    if 0 <= col < 30 and 0 <= row < 30 and zone_grid:
                        cell_type = zone_grid[row][col]
                        if cell_type == 2:
                            pref_vel = pref_vel * 0.1
                        elif cell_type == 3:
                            pref_vel = pref_vel * 0.5
                        elif cell_type == 4:
                            pref_vel = pref_vel * 1.5

                    simulator.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
            
            # --- Batched EnvDiffAgent neural inference ---
            if diff_agents_with_idx:
                n_diff = len(diff_agents_with_idx)
                diff_agents = [item[1] for item in diff_agents_with_idx]
                diff_global_indices = [item[0] for item in diff_agents_with_idx]
                
                # 6a. Batch trajectory histories → single LSTM encoder call
                histories = np.zeros((n_diff, diff_agents[0].history_len, 2), dtype=np.float32)
                for i, agent in enumerate(diff_agents):
                    for j, pos_hist in enumerate(agent.history):
                        histories[i, j] = pos_hist - agent.pos
                
                hist_t = torch.from_numpy(histories).to(simulator.device)
                simulator.encoder_model.eval()
                with torch.no_grad():
                    z_t_batched = simulator.encoder_model(hist_t)  # (N, 64)
                
                # 6b. Zero-copy GPU Tensors & Spatial Context queries
                diff_pos_np = np.array([a.pos for a in diff_agents], dtype=np.float32)
                diff_positions_t = torch.from_numpy(diff_pos_np).to(simulator.device)
                
                obs_dists_t = simulator.spatial_ctx.get_obstacle_distances_gpu(diff_positions_t)
                ooi_pots_t = simulator.spatial_ctx.get_ooi_potentials_gpu(diff_positions_t)
                lighting_scales_t = simulator.spatial_ctx.get_lighting_scales_gpu(diff_positions_t)
                
                # 6c. Zero-copy GPU Social Forces (interpersonal repulsion, alignment, group cohesion)
                diff_heading_t = torch.from_numpy(np.array([a.heading for a in diff_agents], dtype=np.float32)).to(simulator.device)
                diff_vel_t = torch.from_numpy(np.array([a.vel for a in diff_agents], dtype=np.float32)).to(simulator.device)
                diff_radii_t = torch.from_numpy(np.array([a.radius for a in diff_agents], dtype=np.float32)).to(simulator.device)
                diff_group_ids_t = torch.from_numpy(np.array([a.group_id for a in diff_agents], dtype=np.int64)).to(simulator.device)
                
                f_ind_t, f_group_t = compute_social_forces_gpu(
                    diff_positions_t, diff_heading_t, diff_vel_t, diff_radii_t, diff_group_ids_t,
                    repulsion_scale=0.8, alignment_scale=0.5, cohesion_scale=sim_config["cohesion_strength"]
                )
                
                # 6d. Zero-copy GPU Conditioning Vector Assembly (N, 71) directly in VRAM
                cond_t = torch.zeros((n_diff, 71), device=simulator.device, dtype=torch.float32)
                cond_t[:, 0:64] = z_t_batched
                cond_t[:, 64] = obs_dists_t
                cond_t[:, 65] = ooi_pots_t
                cond_t[:, 66] = lighting_scales_t
                cond_t[:, 67:69] = f_ind_t
                cond_t[:, 69:71] = f_group_t
                
                # 6e. Batched diffusion denoising with Skip-Step Acceleration & TorchScript JIT
                current_diff_ids = [a.id for a in diff_agents]
                diffusion_stride = getattr(simulator, "diffusion_stride", 2)
                cached_a_diff = getattr(simulator, "cached_a_diff_batched", None)
                cached_ids = getattr(simulator, "cached_diff_agent_ids", [])
                
                should_run_unet = (simulator.step_count % diffusion_stride == 0) or \
                                  (cached_a_diff is None) or \
                                  (cached_ids != current_diff_ids)
                
                if should_run_unet:
                    unet_to_run = getattr(simulator, "traced_unet", None)
                    if unet_to_run is None:
                        unet_to_run = simulator.unet_model
                    
                    x_m = torch.randn(n_diff, 2, device=simulator.device)
                    diff_steps = 3
                    for m in reversed(range(1, diff_steps + 1)):
                        t_t = torch.full((n_diff, 1), float(m) / diff_steps, device=simulator.device)
                        with torch.no_grad():
                            eps_theta = unet_to_run(x_m, t_t, cond_t)
                            beta = 0.1 * (float(m) / diff_steps)
                            x_m = x_m - beta * eps_theta
                            if m > 1:
                                x_m += 0.05 * torch.randn(n_diff, 2, device=simulator.device)
                    
                    simulator.cached_a_diff_batched = x_m.cpu().numpy()
                    simulator.cached_diff_agent_ids = current_diff_ids
                
                a_diff_batched = simulator.cached_a_diff_batched  # (N, 2)
                f_group_np = f_group_t.cpu().numpy()
                lighting_scales_np = lighting_scales_t.cpu().numpy()
                
                # 6f. Post-process per-agent steering and apply overrides
                for i, (global_idx, agent) in enumerate(diff_agents_with_idx):
                    reaction = diff_agents_override[global_idx]
                    f_group = f_group_np[i]
                    a_diff = a_diff_batched[i]
                    lighting_scale = lighting_scales_np[i]
                    
                    # Destination attraction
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
                    
                    pref_vel = agent.vel + a_total * dt
                    base_speed = agent.target_speed * lighting_scale
                    pref_speed = np.linalg.norm(pref_vel)
                    if pref_speed > base_speed:
                        pref_vel = (pref_vel / pref_speed) * base_speed
                    
                    # Apply reaction overrides (panicked / annoyed)
                    if reaction == "panicked":
                        closest_danger_pos = None
                        min_dist = float('inf')
                        if kdtree is not None:
                            nearby = kdtree.query_ball_point(agent.pos, 5.0)
                            for ni in nearby:
                                other = simulator.agents[ni]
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
                        blocking_pos = annoyed_targets.get(agent.id)
                        side = annoyed_sides.get(agent.id, 1.0)
                        walk_speed = getattr(agent, "target_speed", 1.6)
                        if blocking_pos is not None:
                            to_block = blocking_pos - agent.pos
                            dist_block = np.linalg.norm(to_block)
                            if dist_block > 1e-4:
                                forward_dir = agent.goal - agent.pos
                                forward_dir = forward_dir / (np.linalg.norm(forward_dir) + 1e-5)
                                
                                perp_vec = np.array([-forward_dir[1], forward_dir[0]], dtype=np.float32)
                                
                                # Gentle, tight weaving detour (85% forward, 35% subtle lateral nudge at normal speed)
                                detour_vec = forward_dir * 0.85 + (perp_vec * side) * 0.35
                                pref_vel = (detour_vec / (np.linalg.norm(detour_vec) + 1e-5)) * walk_speed
                            else:
                                pref_vel = agent.heading * walk_speed
                        else:
                            pref_vel = agent.heading * walk_speed
                    
                    # Apply speed factors from brushed grid
                    col = int(agent.pos[0])
                    row = int(agent.pos[1])
                    if 0 <= col < 30 and 0 <= row < 30 and zone_grid:
                        cell_type = zone_grid[row][col]
                        if cell_type == 2:
                            pref_vel = pref_vel * 0.1
                        elif cell_type == 3:
                            pref_vel = pref_vel * 0.5
                        elif cell_type == 4:
                            pref_vel = pref_vel * 1.5
                    
                    simulator.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)
                
            # 7. Physics updates (Phase 2 Pure GPU Physics Engine)
            if simulator.device.type == 'cuda' and simulator.rvo_gpu_solver.num_agents == len(simulator.agents):
                # Build preferred velocity tensor directly on GPU
                pref_vels_np = np.array([simulator.rvo_solver.get_pref_velocity(a.rvo_id) if hasattr(simulator.rvo_solver, "get_pref_velocity") else a.vel for a in simulator.agents], dtype=np.float32)
                pref_vels_t = torch.from_numpy(pref_vels_np).to(simulator.device)
                simulator.rvo_gpu_solver.set_pref_velocity_gpu(pref_vels_t)
                simulator.rvo_gpu_solver.step_gpu(simulator.spatial_ctx)
                
                new_positions = simulator.rvo_gpu_solver.get_agent_positions_numpy()
                new_velocities = simulator.rvo_gpu_solver.get_agent_velocities_numpy()
                for idx, agent in enumerate(simulator.agents):
                    agent.update_kinematics(new_positions[idx], new_velocities[idx])
            else:
                for agent in simulator.agents:
                    simulator.rvo_solver.set_agent_position(agent.rvo_id, agent.pos)
                    simulator.rvo_solver.set_agent_velocity(agent.rvo_id, agent.vel)
                
                simulator.rvo_solver.step()
            
                for agent in simulator.agents:
                    new_pos = simulator.rvo_solver.get_agent_position(agent.rvo_id)
                    new_vel = simulator.rvo_solver.get_agent_velocity(agent.rvo_id)
                    agent.update_kinematics(new_pos, new_vel)

            # 8a. Hard Scenario Boundary Clamping (Prevents boundary escapes)
            if sim_mode != "umrah":
                for agent in simulator.agents:
                    agent.pos[1] = np.clip(agent.pos[1], 10.3, 19.7)
                    agent.pos[0] = np.clip(agent.pos[0], 0.3, 29.7)
            else:
                for agent in simulator.agents:
                    agent.pos[0] = np.clip(agent.pos[0], 1.3, 28.7)
                    agent.pos[1] = np.clip(agent.pos[1], 1.3, 28.7)
            
            # 8b. Clean up agents that have reached the exit goal (disappear to save resources)
            if sim_mode != "umrah":
                exit_pos = np.array([27.0, 15.0], dtype=np.float32)
                remaining_agents = []
                despawned_any = False
                for agent in simulator.agents:
                    dist_exit = np.linalg.norm(agent.pos - exit_pos)
                    has_reached = (agent.pos[0] >= 26.5) or (dist_exit < 1.5)
                
                    if has_reached:
                        despawned_any = True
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
                    
                if despawned_any:
                    simulator.agents = remaining_agents
                    sync_rvo_solvers(simulator)

            # Advance simulation clock per physics step (inside the batch loop)
            simulator.check_collisions()
            simulator.global_time += dt
            simulator.step_count += 1

            # Auto-schedule recording check (n to n+t)
            if export_config.get("auto_schedule", False):
                start_s = export_config.get("start_step", 0)
                end_s = export_config.get("end_step", 200)
                if simulator.step_count == start_s and not crowd_data_buffer.is_recording:
                    crowd_data_buffer.start_recording(current_step=simulator.step_count)
                    log_event(f"Auto-started 3D recording at step {simulator.step_count} (target range: {start_s} -> {end_s})", "EXPORT")

            crowd_data_buffer.record_step(
                step=simulator.step_count,
                sim_time=simulator.global_time,
                agents=simulator.agents,
                abnormal_states=abnormal_states,
                agent_reactions=agent_reactions
            )

            if export_config.get("auto_schedule", False):
                end_s = export_config.get("end_step", 200)
                if simulator.step_count >= end_s and crowd_data_buffer.is_recording:
                    crowd_data_buffer.stop_recording()
                    log_event(f"Auto-stopped 3D recording at step {simulator.step_count} | Recorded {crowd_data_buffer.get_status()['recorded_frames']} frames", "EXPORT")
            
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
                        
        agent_states = []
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
    
    if ibex_manager.status == "running":
        return proxy_request("POST", "/inject_agent", req.dict())
        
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
            
        simulator.agents.append(agent)
        sync_rvo_solvers(simulator)
        
        abnormal_states[next_id] = (req.state_idx, 0.0) # Set to specified state
        agent_reactions[next_id] = "normal"
        
        sim_config["next_agent_id"] += 1
        sim_config["agents_spawned"] += 1
        
        state_name = STATE_NAMES.get(req.state_idx, 'Normal')
        log_event(f"Injected agent #{next_id} at ({req.x:.1f}, {req.y:.1f}) in state '{state_name}'", "INJECT")
        return {"status": "success", "agent_id": next_id, "message": f"Injected abnormal agent in state '{state_name}'"}

@app.get("/metrics")
def get_metrics():
    global simulator, abnormal_states, agent_reactions
    
    if ibex_manager.status == "running":
        return proxy_request("GET", "/metrics")
        
    if simulator is None:
        return {"active": False, "logs": get_logs(100)["logs"]}
        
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
            "total_agents": len(simulator.agents),
            "logs": get_logs(100)["logs"]
        }

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Ultra-fast binary WebSocket streaming endpoint (<0.1ms serialization latency)."""
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive_text()
            with sim_lock:
                if simulator is not None:
                    # Execute single step
                    # (Uses step_sim internal logic)
                    all_positions = np.array([a.pos for a in simulator.agents], dtype=np.float32)
                    kdtree = KDTree(all_positions) if len(simulator.agents) > 1 else None
                    
                    diff_agents_with_idx = [(idx, a) for idx, a in enumerate(simulator.agents) if isinstance(a, EnvDiffAgent)]
                    if diff_agents_with_idx:
                        n_diff = len(diff_agents_with_idx)
                        diff_agents = [item[1] for item in diff_agents_with_idx]
                        
                        histories = np.zeros((n_diff, diff_agents[0].history_len, 2), dtype=np.float32)
                        for i, agent in enumerate(diff_agents):
                            for j, pos_hist in enumerate(agent.history):
                                histories[i, j] = pos_hist - agent.pos
                        
                        hist_t = torch.from_numpy(histories).to(simulator.device)
                        simulator.encoder_model.eval()
                        with torch.no_grad():
                            z_t_batched = simulator.encoder_model(hist_t)
                        
                        diff_positions_t = torch.from_numpy(np.array([a.pos for a in diff_agents], dtype=np.float32)).to(simulator.device)
                        obs_dists_t = simulator.spatial_ctx.get_obstacle_distances_gpu(diff_positions_t)
                        ooi_pots_t = simulator.spatial_ctx.get_ooi_potentials_gpu(diff_positions_t)
                        lighting_scales_t = simulator.spatial_ctx.get_lighting_scales_gpu(diff_positions_t)
                        
                        diff_heading_t = torch.from_numpy(np.array([a.heading for a in diff_agents], dtype=np.float32)).to(simulator.device)
                        diff_vel_t = torch.from_numpy(np.array([a.vel for a in diff_agents], dtype=np.float32)).to(simulator.device)
                        diff_radii_t = torch.from_numpy(np.array([a.radius for a in diff_agents], dtype=np.float32)).to(simulator.device)
                        diff_group_ids_t = torch.from_numpy(np.array([a.group_id for a in diff_agents], dtype=np.int64)).to(simulator.device)
                        
                        f_ind_t, f_group_t = compute_social_forces_gpu(
                            diff_positions_t, diff_heading_t, diff_vel_t, diff_radii_t, diff_group_ids_t,
                            repulsion_scale=0.8, alignment_scale=0.5, cohesion_scale=sim_config["cohesion_strength"]
                        )
                        
                        cond_t = torch.zeros((n_diff, 71), device=simulator.device, dtype=torch.float32)
                        cond_t[:, 0:64] = z_t_batched
                        cond_t[:, 64] = obs_dists_t
                        cond_t[:, 65] = ooi_pots_t
                        cond_t[:, 66] = lighting_scales_t
                        cond_t[:, 67:69] = f_ind_t
                        cond_t[:, 69:71] = f_group_t
                        
                        current_diff_ids = [a.id for a in diff_agents]
                        diffusion_stride = getattr(simulator, "diffusion_stride", 2)
                        cached_a_diff = getattr(simulator, "cached_a_diff_batched", None)
                        cached_ids = getattr(simulator, "cached_diff_agent_ids", [])
                        
                        should_run_unet = (simulator.step_count % diffusion_stride == 0) or \
                                          (cached_a_diff is None) or \
                                          (cached_ids != current_diff_ids)
                        
                        if should_run_unet:
                            unet_to_run = getattr(simulator, "traced_unet", None) or simulator.unet_model
                            x_m = torch.randn(n_diff, 2, device=simulator.device)
                            diff_steps = 3
                            for m in reversed(range(1, diff_steps + 1)):
                                t_t = torch.full((n_diff, 1), float(m) / diff_steps, device=simulator.device)
                                with torch.no_grad():
                                    eps_theta = unet_to_run(x_m, t_t, cond_t)
                                    beta = 0.1 * (float(m) / diff_steps)
                                    x_m = x_m - beta * eps_theta
                            
                            simulator.cached_a_diff_batched = x_m.cpu().numpy()
                            simulator.cached_diff_agent_ids = current_diff_ids
                        
                        a_diff_batched = simulator.cached_a_diff_batched
                        f_group_np = f_group_t.cpu().numpy()
                        lighting_scales_np = lighting_scales_t.cpu().numpy()
                        
                        for i, (global_idx, agent) in enumerate(diff_agents_with_idx):
                            f_group = f_group_np[i]
                            a_diff = a_diff_batched[i]
                            lighting_scale = lighting_scales_np[i]
                            
                            to_goal = agent.goal - agent.pos
                            dist_goal = np.linalg.norm(to_goal)
                            f_dest = (to_goal / dist_goal) * agent.target_speed if dist_goal > 1e-4 else np.zeros(2, dtype=np.float32)
                            a_total = f_dest + a_diff + f_group
                            accel_mag = np.linalg.norm(a_total)
                            if accel_mag > 3.0:
                                a_total = (a_total / accel_mag) * 3.0
                            pref_vel = agent.vel + a_total * 0.1
                            base_speed = agent.target_speed * lighting_scale
                            if np.linalg.norm(pref_vel) > base_speed:
                                pref_vel = (pref_vel / np.linalg.norm(pref_vel)) * base_speed
                            simulator.rvo_solver.set_pref_velocity(agent.rvo_id, pref_vel)

                    if simulator.device.type == 'cuda' and simulator.rvo_gpu_solver.num_agents == len(simulator.agents):
                        pref_vels_np = np.array([simulator.rvo_solver.get_pref_velocity(a.rvo_id) if hasattr(simulator.rvo_solver, "get_pref_velocity") else a.vel for a in simulator.agents], dtype=np.float32)
                        pref_vels_t = torch.from_numpy(pref_vels_np).to(simulator.device)
                        simulator.rvo_gpu_solver.set_pref_velocity_gpu(pref_vels_t)
                        simulator.rvo_gpu_solver.step_gpu(simulator.spatial_ctx)
                        new_positions = simulator.rvo_gpu_solver.get_agent_positions_numpy()
                        new_velocities = simulator.rvo_gpu_solver.get_agent_velocities_numpy()
                        for idx, agent in enumerate(simulator.agents):
                            agent.update_kinematics(new_positions[idx], new_velocities[idx])
                    else:
                        for agent in simulator.agents:
                            simulator.rvo_solver.set_agent_position(agent.rvo_id, agent.pos)
                            simulator.rvo_solver.set_agent_velocity(agent.rvo_id, agent.vel)
                        simulator.rvo_solver.step()
                        for agent in simulator.agents:
                            agent.update_kinematics(simulator.rvo_solver.get_agent_position(agent.rvo_id), simulator.rvo_solver.get_agent_velocity(agent.rvo_id))

                    simulator.global_time += 0.1
                    simulator.step_count += 1

                    # Binary Serialization: Header + Agents Array
                    header = [float(len(simulator.agents)), float(simulator.global_time), float(simulator.num_collisions), float(simulator.step_count)]
                    agent_data = []
                    for a in simulator.agents:
                        type_id = 1.0 if isinstance(a, EnvDiffAgent) else 2.0
                        agent_data.extend([float(a.id), float(a.pos[0]), float(a.pos[1]), float(a.vel[0]), float(a.vel[1]), float(a.heading[0]), float(a.heading[1]), type_id])
                    
                    binary_payload = np.concatenate([np.array(header, dtype=np.float32), np.array(agent_data, dtype=np.float32)]).tobytes()
                    await websocket.send_bytes(binary_payload)
                else:
                    await websocket.send_bytes(b'')
    except WebSocketDisconnect:
        pass

class IbexStartRequest(BaseModel):
    username: str
    password: str
    gpu: str = "rtx2080ti"
    mem_gb: int = 16
    cpus: int = 4

@app.post("/ibex/start")
def start_ibex(req: IbexStartRequest):
    ibex_manager.set_config(req.username, req.password, gpu_type=req.gpu, mem_gb=req.mem_gb, cpus=req.cpus)
    ibex_manager.start_ibex_backend()
    return {"status": "success", "message": "IBEX startup initiated"}

@app.post("/ibex/stop")
def stop_ibex():
    ibex_manager.cleanup()
    return {"status": "success", "message": "IBEX shutdown initiated"}

@app.get("/ibex/status")
def get_ibex_status():
    return {
        "status": ibex_manager.status,
        "job_id": ibex_manager.job_id,
        "node_name": ibex_manager.node_name,
        "gpu_type": ibex_manager.gpu_type,
        "logs": ibex_manager.logs
    }

@app.get("/resources")
def get_resources():
    if ibex_manager.status == "running":
        data = proxy_request("GET", "/resources")
        if isinstance(data, dict):
            data["source"] = "ibex"
        return data

    proc = psutil.Process(os.getpid())
    proc_mem = proc.memory_info()

    # System CPU & RAM
    cpu_percent = psutil.cpu_percent(interval=0.1)
    cpu_count = psutil.cpu_count()
    ram = psutil.virtual_memory()

    result = {
        "source": "local",
        "cpu": {
            "percent": cpu_percent,
            "cores": cpu_count,
        },
        "ram": {
            "used_gb": round(ram.used / (1024**3), 2),
            "total_gb": round(ram.total / (1024**3), 2),
            "percent": ram.percent,
        },
        "process": {
            "rss_mb": round(proc_mem.rss / (1024**2), 1),
            "vms_mb": round(proc_mem.vms / (1024**2), 1),
        },
        "gpu": None,
        "gpu_error": None
    }

    # GPU stats via torch
    try:
        if torch.cuda.is_available():
            gpu_idx = 0
            free_mem, total_mem = torch.cuda.mem_get_info(gpu_idx)
            gpu_mem_used = total_mem - free_mem
            gpu_name = torch.cuda.get_device_name(gpu_idx)
            result["gpu"] = {
                "name": gpu_name,
                "mem_used_mb": round(gpu_mem_used / (1024**2), 1),
                "mem_total_mb": round(total_mem / (1024**2), 1),
                "mem_percent": round(gpu_mem_used / total_mem * 100, 1) if total_mem > 0 else 0,
            }
        else:
            result["gpu_error"] = "torch.cuda.is_available() returned False"
    except Exception as e:
        result["gpu_error"] = f"Exception: {str(e)}"

    return result

@app.post("/stress_test")
def run_stress_test(num_agents: int = 1500, steps: int = 100):
    if ibex_manager.status == "running":
        import requests
        # Proxy to the remote node
        url = f"http://127.0.0.1:8500/stress_test?num_agents={num_agents}&steps={steps}"
        try:
            r = requests.post(url, timeout=180)
            return r.json()
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Proxy stress test failed: {str(e)}")

    import time
    # Run directly on the compute node
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sim = CrowdSimulator(width=30.0, height=30.0, dt=0.1, device=device, mode='corridor')
    sim.populate_scene(num_fillers=num_agents, num_anomalies=5)
    
    start_time = time.time()
    for _ in range(steps):
        sim.step()
    elapsed = time.time() - start_time
    
    steps_per_sec = steps / elapsed if elapsed > 0 else 0
    return {
        "status": "success",
        "device": device,
        "num_agents": len(sim.agents),
        "steps": steps,
        "elapsed_time_sec": round(elapsed, 3),
        "steps_per_second": round(steps_per_sec, 2),
        "avg_step_time_ms": round((elapsed / steps) * 1000, 2) if steps > 0 else 0
    }

# --- 3D Scene Crowd Data Export Endpoints ---

@app.get("/export/config")
def get_export_config():
    global export_config
    return {"status": "success", "config": export_config}

@app.post("/export/config")
def update_export_config(cfg: dict):
    global export_config
    if "auto_schedule" in cfg:
        export_config["auto_schedule"] = bool(cfg["auto_schedule"])
    if "start_step" in cfg:
        export_config["start_step"] = int(cfg["start_step"])
    if "end_step" in cfg:
        export_config["end_step"] = int(cfg["end_step"])
    log_event(f"Updated 3D export schedule: Auto={export_config['auto_schedule']}, Range={export_config['start_step']} -> {export_config['end_step']}", "EXPORT")
    return {"status": "success", "config": export_config}

@app.post("/export/start_recording")
def start_export_recording():
    global simulator, crowd_data_buffer
    with sim_lock:
        current_step = simulator.step_count if simulator is not None else 0
        crowd_data_buffer.start_recording(current_step=current_step)
        log_event("Started 3D crowd trajectory recording", "EXPORT")
        return {"status": "success", "message": "Recording started", "current_step": current_step}

@app.post("/export/stop_recording")
def stop_export_recording():
    global crowd_data_buffer
    crowd_data_buffer.stop_recording()
    status = crowd_data_buffer.get_status()
    log_event(f"Stopped 3D crowd trajectory recording | Recorded {status['recorded_frames']} frames", "EXPORT")
    return {"status": "success", "message": "Recording stopped", "buffer_status": status}

@app.get("/export/status")
def get_export_status():
    global crowd_data_buffer
    return {"status": "success", "buffer": crowd_data_buffer.get_status()}

@app.get("/export/3d_json")
def export_3d_json():
    global crowd_data_buffer, sim_mode, simulator
    dt_val = simulator.dt if simulator is not None else 0.1
    json_str = crowd_data_buffer.to_3d_json_string(mode=sim_mode, dt=dt_val)
    return Response(
        content=json_str,
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="crowd_3d_keyframes.json"'}
    )

@app.get("/export/3d_csv")
def export_3d_csv():
    global crowd_data_buffer
    csv_str = crowd_data_buffer.to_3d_csv_string()
    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="crowd_3d_keyframes.csv"'}
    )

@app.get("/export/3d_bin")
def export_3d_bin():
    global crowd_data_buffer, sim_mode, simulator
    dt_val = simulator.dt if simulator is not None else 0.1
    bin_bytes = crowd_data_buffer.to_3d_binary_bytes(mode=sim_mode, dt=dt_val)
    return Response(
        content=bin_bytes,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="crowd_3d_keyframes.bin"'}
    )

@app.get("/export/3d_json_gz")
def export_3d_json_gz():
    global crowd_data_buffer, sim_mode, simulator
    dt_val = simulator.dt if simulator is not None else 0.1
    gz_bytes = crowd_data_buffer.to_3d_json_gz_bytes(mode=sim_mode, dt=dt_val)
    return Response(
        content=gz_bytes,
        media_type="application/gzip",
        headers={"Content-Disposition": 'attachment; filename="crowd_3d_keyframes.json.gz"'}
    )

@app.get("/export/3d_npz")
def export_3d_npz():
    global crowd_data_buffer
    npz_bytes = crowd_data_buffer.to_3d_npz_bytes()
    return Response(
        content=npz_bytes,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="crowd_3d_keyframes.npz"'}
    )

@app.get("/export/3d_parquet")
def export_3d_parquet():
    global crowd_data_buffer
    pq_bytes = crowd_data_buffer.to_3d_parquet_bytes()
    return Response(
        content=pq_bytes,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="crowd_3d_keyframes.parquet"'}
    )

@app.on_event("shutdown")
def shutdown_event():
    ibex_manager.cleanup()

if __name__ == "__main__":
    uvicorn.run("backend_server:app", host="0.0.0.0", port=8000, reload=False)
