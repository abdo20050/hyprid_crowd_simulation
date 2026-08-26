import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Dict, List, Optional
import numpy as np
import random
import torch
import threading
import itertools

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
    "walkable_x1": 1.0,
    "walkable_y1": 10.0,
    "walkable_x2": 29.0,
    "walkable_y2": 20.0,
    "walkable_polygons": [],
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

# Tier 1 distraction states (mirrors BaseAgent STATE_*)
DISTRACTION_NAMES = {
    0: "Normal Walker",
    1: "Talking",
    2: "Smartphone Distracted"
}

# Abnormal agent dynamic states (agent_id -> (state_index, elapsed_time))
abnormal_states = {}
# Unified agent psychological states (agent_id -> "normal" | "panicked" | "annoyed" | "fighting" | "talking")
agent_reactions = {}
# Active social interactions (agent_id -> {"type": "fighting" | "talking", "partner_id": int, "timer": float})
active_interactions = {}
# Agent cooldowns to prevent talking loops (agent_id -> cooldown_remaining_seconds)
agent_cooldowns = {}
# Brushed zone grid (30x30 matrix: 0=normal, 1=abnormal trigger, 2=wait, 3=slow, 4=fast)
zone_grid = [[0] * 30 for _ in range(30)]

# Input Pydantic models
class ObstacleConfig(BaseModel):
    type: str  # 'rect', 'circle', 'polygon'
    x1: Optional[float] = None
    y1: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    cx: Optional[float] = None
    cy: Optional[float] = None
    r: Optional[float] = None
    vertices: Optional[List[List[float]]] = None

class InitConfig(BaseModel):
    width: float = 30.0
    height: float = 30.0
    walkable_x1: float = 1.0
    walkable_y1: float = 10.0
    walkable_x2: float = 29.0
    walkable_y2: float = 20.0
    walkable_polygons: Optional[List[List[float]]] = None
    obstacles: Optional[List[ObstacleConfig]] = None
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

class InjectAgentRequest(BaseModel):
    x: float
    y: float
    goal_x: float = 27.0
    goal_y: float = 15.0
    state_idx: int = 3 # default Stopped Suddenly
    w_comp: float = 1.0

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

class AnomalyArea(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

class BatchRunRequest(BaseModel):
    base_config: InitConfig = InitConfig()
    parameter_ranges: Dict[str, List[Any]] = {}
    steps: int = 100
    runs_per_combo: int = 1
    anomaly_area: Optional[AnomalyArea] = None
    anomalies_per_run: int = 0
    anomaly_state_idx: int = 3
    anomaly_goal_x: float = 27.0
    anomaly_goal_y: float = 15.0
    anomaly_w_comp: float = 1.0
    seed: Optional[int] = None
    record_frames: bool = True
    frame_interval: int = 5

ALLOWED_BATCH_PARAMETERS = {
    "width", "height", "walkable_x1", "walkable_y1", "walkable_x2", "walkable_y2",
    "walkable_polygons", "emitter_active", "spawn_interval", "max_agents",
    "disturber_ratio", "num_initial_fillers", "num_initial_anomalies",
    "grouping_ratio", "group_size", "cohesion_strength",
    "anomaly_grouping_ratio", "anomaly_group_size",
    "weight_moving_normal", "weight_slowing_down", "weight_going_opposite",
    "weight_stopped_suddenly", "weight_aggressive_charge", "weight_social_talking"
}

def _metric_summary(step_data):
    metrics = step_data.get("metrics", {})
    return {
        "step": step_data.get("step", 0),
        "time": step_data.get("time", 0.0),
        "collisions": step_data.get("collisions", 0),
        "total_agents": step_data.get("total_agents", 0),
        "agents_spawned": step_data.get("agents_spawned", 0),
        "normal": metrics.get("normal", 0),
        "panicked": metrics.get("panicked", 0),
        "annoyed": metrics.get("annoyed", 0),
        "fighting": metrics.get("fighting", 0),
        "talking": metrics.get("talking", 0),
    }

def _sample_point_in_area(area: AnomalyArea):
    min_x, max_x = sorted([area.x1, area.x2])
    min_y, max_y = sorted([area.y1, area.y2])
    walkable = _walkable_bounds()
    min_x = max(walkable[0], min_x)
    min_y = max(walkable[1], min_y)
    max_x = min(walkable[2], max_x)
    max_y = min(walkable[3], max_y)
    if min_x >= max_x or min_y >= max_y:
        raise HTTPException(status_code=400, detail="Anomaly area must overlap the walkable area.")
    return float(np.random.uniform(min_x, max_x)), float(np.random.uniform(min_y, max_y))

def _walkable_bounds():
    min_x, max_x = sorted([float(sim_config["walkable_x1"]), float(sim_config["walkable_x2"])])
    min_y, max_y = sorted([float(sim_config["walkable_y1"]), float(sim_config["walkable_y2"])])
    return min_x, min_y, max_x, max_y

def _validate_walkable(config: InitConfig):
    min_x, max_x = sorted([config.walkable_x1, config.walkable_x2])
    min_y, max_y = sorted([config.walkable_y1, config.walkable_y2])
    if max_x - min_x < 4.0 or max_y - min_y < 2.0:
        raise HTTPException(status_code=400, detail="Walkable area must be at least 4m wide and 2m tall.")
    if min_x < 0 or min_y < 0 or max_x > config.width or max_y > config.height:
        raise HTTPException(status_code=400, detail="Walkable area must stay inside the world bounds.")
    if config.walkable_polygons:
        for poly in config.walkable_polygons:
            if len(poly) < 6 or len(poly) % 2 != 0:
                raise HTTPException(status_code=400, detail="Each polygon must have at least 3 vertices (6 values) and even length.")
            for i in range(0, len(poly), 2):
                vx, vy = poly[i], poly[i + 1]
                if vx < 0 or vy < 0 or vx > config.width or vy > config.height:
                    raise HTTPException(status_code=400, detail=f"Polygon vertex ({vx:.1f},{vy:.1f}) is outside the world bounds.")
    return min_x, min_y, max_x, max_y


def _polygon_edges(polygons):
    """Convert list of polygon vertex lists to edge segments for obstacle boundaries."""
    edges = []
    for poly in polygons:
        verts = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
        for i in range(len(verts)):
            edges.append((verts[i], verts[(i + 1) % len(verts)]))
    return edges


def _add_obstacle_to_sim(simulator, obs: ObstacleConfig):
    """Add a single obstacle to both SpatialContext and RVO solver.
    RVO obstacles must be line segments (2-vertex) for correct wall behavior.
    SpatialContext gets the filled polygon for distance field queries."""
    if obs.type == 'rect' and all(v is not None for v in (obs.x1, obs.y1, obs.x2, obs.y2)):
        x1, y1, x2, y2 = obs.x1, obs.y1, obs.x2, obs.y2
        verts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        simulator.spatial_ctx.add_obstacle_fill(verts)
        # Register each edge as a line-segment obstacle for RVO
        for i in range(len(verts)):
            a, b = verts[i], verts[(i + 1) % len(verts)]
            simulator.rvo_solver.add_obstacle([tuple(a), tuple(b)])
    elif obs.type == 'circle' and all(v is not None for v in (obs.cx, obs.cy, obs.r)):
        import math
        n = 20
        verts = [[obs.cx + obs.r * math.cos(2 * math.pi * i / n),
                   obs.cy + obs.r * math.sin(2 * math.pi * i / n)] for i in range(n)]
        simulator.spatial_ctx.add_obstacle_fill(verts)
        for i in range(len(verts)):
            a, b = verts[i], verts[(i + 1) % len(verts)]
            simulator.rvo_solver.add_obstacle([tuple(a), tuple(b)])
    elif obs.type == 'polygon' and obs.vertices and len(obs.vertices) >= 3:
        simulator.spatial_ctx.add_obstacle_fill(obs.vertices)
        for i in range(len(obs.vertices)):
            a, b = obs.vertices[i], obs.vertices[(i + 1) % len(obs.vertices)]
            simulator.rvo_solver.add_obstacle([tuple(a), tuple(b)])


def _safe_spawn_pos(spatial_ctx, x_range, y_range, margin=0.5, max_attempts=20):
    """Find a spawn position within (x_range, y_range) that is not inside any obstacle.
    Tries random rejection sampling; falls back to the best attempt after max_attempts."""
    best_pos = None
    best_dist = -1.0
    for _ in range(max_attempts):
        x = np.random.uniform(x_range[0], x_range[1])
        y = np.random.uniform(y_range[0], y_range[1])
        d = spatial_ctx.get_obstacle_distance(np.array([x, y], dtype=np.float32))
        if d > margin:
            return np.array([x, y], dtype=np.float32)
        if d > best_dist:
            best_dist = d
            best_pos = np.array([x, y], dtype=np.float32)
    return best_pos


def _snapshot_agents(agent_states):
    return [{
        "id": agent["id"],
        "x": agent["x"],
        "y": agent["y"],
        "vx": agent["vx"],
        "vy": agent["vy"],
        "heading_x": agent["heading_x"],
        "heading_y": agent["heading_y"],
        "type": agent["type"],
        "reaction": agent["reaction"],
        "state": agent["state"],
        "group_id": agent.get("group_id", 0),
        "distraction": agent.get("distraction", "Normal Walker"),
    } for agent in agent_states]

@app.post("/initialize")
def initialize_sim(config: InitConfig):
    global simulator, sim_config, abnormal_states, agent_reactions, active_interactions, agent_cooldowns, zone_grid
    
    with sim_lock:
        min_x, min_y, max_x, max_y = _validate_walkable(config)
        # 1. Reset state registries
        abnormal_states.clear()
        agent_reactions.clear()
        active_interactions.clear()
        agent_cooldowns.clear()
        zone_grid = [[0] * 30 for _ in range(30)]
        
        # 2. Update config
        sim_config["emitter_active"] = config.emitter_active
        sim_config["spawn_interval"] = config.spawn_interval
        sim_config["max_agents"] = config.max_agents
        sim_config["disturber_ratio"] = config.disturber_ratio
        sim_config["walkable_x1"] = min_x
        sim_config["walkable_y1"] = min_y
        sim_config["walkable_x2"] = max_x
        sim_config["walkable_y2"] = max_y
        sim_config["walkable_polygons"] = config.walkable_polygons or []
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
        
        # 3. Instantiate simulator
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        simulator = CrowdSimulator(width=config.width, height=config.height, dt=0.1, device=device)
        
        # Clear any default spawned agents
        simulator.agents = []
        
        # Set walkable-area boundaries — use polygons if provided, else rectangle.
        if config.walkable_polygons:
            edges = _polygon_edges(config.walkable_polygons)
            for start, end in edges:
                simulator.spatial_ctx.add_obstacle_boundary(np.array(start), np.array(end))
            # Register each edge as a line-segment for RVO (not a filled polygon)
            for start, end in edges:
                simulator.rvo_solver.add_obstacle([tuple(start), tuple(end)])
        else:
            boundary = [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]
            for start, end in zip(boundary, boundary[1:] + boundary[:1]):
                simulator.spatial_ctx.add_obstacle_boundary(np.array(start), np.array(end))
            # Register each edge as a line-segment for RVO
            for start, end in zip(boundary, boundary[1:] + boundary[:1]):
                simulator.rvo_solver.add_obstacle([start, end])

        # Add internal obstacles (pillars, walls, furniture) inside walkable area.
        if config.obstacles:
            for obs in config.obstacles:
                _add_obstacle_to_sim(simulator, obs)

        # Finalize RVO obstacle BVH after all obstacles are registered.
        simulator.rvo_solver.process_obstacles()
        # Rebuild distance field once after all spatial obstacles are added.
        simulator.spatial_ctx.rebuild_distance_field()
        
        next_id = 0
        
        # Spawn initial fillers with grouping assignments
        num_grouped = int(config.num_initial_fillers * config.grouping_ratio)
        group_id_counter = 1
        grouped_count = 0
        
        for i in range(config.num_initial_fillers):
            spawn_pos = _safe_spawn_pos(simulator.spatial_ctx, (min_x + 0.8, min(max_x - 0.8, min_x + 9.0)), (min_y + 0.8, max_y - 0.8))
            goal_pos = np.array([max_x - 1.2, np.random.uniform(min_y + 0.8, max_y - 0.8)], dtype=np.float32)
            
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
            spawn_pos = _safe_spawn_pos(simulator.spatial_ctx, ((min_x + max_x) / 2.0, max_x - 0.8), (min_y + 0.8, max_y - 0.8))
            goal_pos = np.array([min_x + 1.2, (min_y + max_y) / 2.0], dtype=np.float32)
            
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
    global simulator, sim_config, abnormal_states, agent_reactions, active_interactions, agent_cooldowns, zone_grid
    regions = req.regions if req is not None else []
    
    if req is not None and req.zone_grid is not None:
        zone_grid = req.zone_grid
    
    if simulator is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized. Call /initialize first.")
        
    with sim_lock:
        dt = simulator.dt
        
        # 1. Emitter logic at Point A (3.0, 15.0)
        if sim_config["emitter_active"] and len(simulator.agents) < sim_config["max_agents"]:
            if simulator.step_count % sim_config["spawn_interval"] == 0:
                min_x, min_y, max_x, max_y = _walkable_bounds()
                mid_y = (min_y + max_y) / 2.0
                spawn_pos = _safe_spawn_pos(simulator.spatial_ctx, (min_x + 0.8, min_x + 1.8), (min_y + 0.8, max_y - 0.8))
                goal_b = np.array([max_x - 1.2, mid_y], dtype=np.float32)
                
                # Determine type
                is_abnormal = (random.random() < sim_config["disturber_ratio"])
                next_id = sim_config["next_agent_id"]
                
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
                    agent_cooldowns[agent_id] = 15.0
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
                if agent.id not in abnormal_states:
                    abnormal_states[agent.id] = (0, 0.0)
                
                # If currently fighting or talking, hold that state and don't change state automatically
                if agent.id in active_interactions:
                    continue
                    
                curr_state, elapsed = abnormal_states[agent.id]
                elapsed += dt
                if elapsed >= 3.0:
                    elapsed = 0.0
                    curr_state = int(np.random.choice([0, 1, 2, 3, 4, 5], p=sim_config["anomaly_weights"]))
                abnormal_states[agent.id] = (curr_state, elapsed)
                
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
                        
        # 4b. Talking check is now integrated as an anomaly state configuration (state 5).
                        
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
                goal_b = agent.goal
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
                        
        # 8b. Clean up agents that have reached the exit goal (disappear to save resources)
        min_x, min_y, max_x, max_y = _walkable_bounds()
        exit_pos = np.array([max_x - 1.2, (min_y + max_y) / 2.0], dtype=np.float32)
        remaining_agents = []
        for agent in simulator.agents:
            dist_exit = np.linalg.norm(agent.pos - exit_pos)
            has_reached = (agent.pos[0] >= max_x - 1.5) or (dist_exit < 1.5)
            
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
                    agent_cooldowns[partner_id] = 8.0
                    
                # Clean up states
                abnormal_states.pop(agent.id, None)
                agent_reactions.pop(agent.id, None)
                agent_cooldowns.pop(agent.id, None)
            else:
                remaining_agents.append(agent)
                
        simulator.agents = remaining_agents
        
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
                    "distraction": DISTRACTION_NAMES.get(agent.state, "Normal Walker"),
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
            "total_agents": len(simulator.agents),
            "agents_spawned": sim_config["agents_spawned"],
            "agents": agent_states
        }

@app.post("/inject_agent")
def inject_agent(req: InjectAgentRequest):
    global simulator, sim_config, abnormal_states, agent_reactions
    
    if simulator is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized.")
        
    with sim_lock:
        next_id = sim_config["next_agent_id"]
        pos = np.array([req.x, req.y], dtype=np.float32)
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
            "total_agents": len(simulator.agents),
            "agents_spawned": sim_config["agents_spawned"]
        }

@app.post("/batch/run")
def run_batch(req: BatchRunRequest):
    if req.steps < 1 or req.steps > 5000:
        raise HTTPException(status_code=400, detail="steps must be between 1 and 5000.")
    if req.runs_per_combo < 1 or req.runs_per_combo > 50:
        raise HTTPException(status_code=400, detail="runs_per_combo must be between 1 and 50.")
    if req.anomalies_per_run < 0 or req.anomalies_per_run > 100:
        raise HTTPException(status_code=400, detail="anomalies_per_run must be between 0 and 100.")
    if req.frame_interval < 1 or req.frame_interval > 500:
        raise HTTPException(status_code=400, detail="frame_interval must be between 1 and 500.")
    if req.anomaly_state_idx not in STATE_NAMES:
        raise HTTPException(status_code=400, detail="Invalid anomaly_state_idx.")

    invalid_keys = [key for key in req.parameter_ranges.keys() if key not in ALLOWED_BATCH_PARAMETERS]
    if invalid_keys:
        raise HTTPException(status_code=400, detail=f"Unsupported batch parameter(s): {', '.join(invalid_keys)}")

    range_items = [(key, values) for key, values in req.parameter_ranges.items() if values]
    for key, values in range_items:
        if len(values) > 25:
            raise HTTPException(status_code=400, detail=f"Too many values for {key}; maximum is 25.")

    combinations = [dict(zip([key for key, _ in range_items], combo)) for combo in itertools.product(*[values for _, values in range_items])]
    if not combinations:
        combinations = [{}]
    total_runs = len(combinations) * req.runs_per_combo
    if total_runs > 250:
        raise HTTPException(status_code=400, detail="Batch is too large; maximum is 250 runs.")

    if req.seed is not None:
        random.seed(req.seed)
        np.random.seed(req.seed)
        torch.manual_seed(req.seed)

    base_config = req.base_config.dict()
    results = []
    run_index = 0

    for combo_index, overrides in enumerate(combinations):
        for replicate in range(req.runs_per_combo):
            run_index += 1
            config_data = {**base_config, **overrides}
            initialize_sim(InitConfig(**config_data))

            injected_points = []
            if req.anomaly_area and req.anomalies_per_run > 0:
                for _ in range(req.anomalies_per_run):
                    x, y = _sample_point_in_area(req.anomaly_area)
                    inject_agent(InjectAgentRequest(
                        x=x,
                        y=y,
                        goal_x=req.anomaly_goal_x,
                        goal_y=req.anomaly_goal_y,
                        state_idx=req.anomaly_state_idx,
                        w_comp=req.anomaly_w_comp,
                    ))
                    injected_points.append({"x": x, "y": y})

            final_step = None
            frames = []
            peak_panicked = 0
            peak_annoyed = 0
            peak_fighting = 0
            peak_talking = 0
            for _ in range(req.steps):
                final_step = step_sim()
                metrics = final_step.get("metrics", {})
                peak_panicked = max(peak_panicked, metrics.get("panicked", 0))
                peak_annoyed = max(peak_annoyed, metrics.get("annoyed", 0))
                peak_fighting = max(peak_fighting, metrics.get("fighting", 0))
                peak_talking = max(peak_talking, metrics.get("talking", 0))
                if req.record_frames and (final_step["step"] == 1 or final_step["step"] % req.frame_interval == 0 or final_step["step"] == req.steps):
                    frames.append({
                        "step": final_step["step"],
                        "time": final_step["time"],
                        "metrics": metrics,
                        "collisions": final_step["collisions"],
                        "agents": _snapshot_agents(final_step.get("agents", [])),
                    })

            summary = _metric_summary(final_step or {})
            summary.update({
                "peak_panicked": peak_panicked,
                "peak_annoyed": peak_annoyed,
                "peak_fighting": peak_fighting,
                "peak_talking": peak_talking,
            })

            results.append({
                "run_index": run_index,
                "combo_index": combo_index + 1,
                "replicate": replicate + 1,
                "config": config_data,
                "overrides": overrides,
                "injected_points": injected_points,
                "frames": frames,
                "summary": summary,
            })

    return {
        "status": "success",
        "total_runs": total_runs,
        "steps_per_run": req.steps,
        "runs_per_combo": req.runs_per_combo,
        "parameter_ranges": req.parameter_ranges,
        "anomaly_area": req.anomaly_area.dict() if req.anomaly_area else None,
        "record_frames": req.record_frames,
        "frame_interval": req.frame_interval,
        "results": results,
    }

if __name__ == "__main__":
    uvicorn.run("backend_server:app", host="127.0.0.1", port=8000, reload=False)
