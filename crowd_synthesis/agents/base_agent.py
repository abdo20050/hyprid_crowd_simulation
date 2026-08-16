import numpy as np
from typing import Tuple

class BaseAgent:
    """
    Base Agent representing a pedestrian with kinematics, visual attention/distraction
    attributes, and state transitions (Normal, Talking, Smartphone Distracted).
    """
    # States
    STATE_NORMAL = 0
    STATE_TALKING = 1
    STATE_SMARTPHONE = 2

    # State parameters
    STATE_PARAMS = {
        STATE_NORMAL: {
            'fov_angle': 120.0,       # degrees
            'visual_range': 15.0,     # meters
            'target_speed': 1.6,      # m/s
            'attention_weight': 1.0
        },
        STATE_TALKING: {
            'fov_angle': 60.0,
            'visual_range': 10.0,
            'target_speed': 1.2,
            'attention_weight': 0.5
        },
        STATE_SMARTPHONE: {
            'fov_angle': 30.0,
            'visual_range': 5.0,
            'target_speed': 0.8,
            'attention_weight': 0.15
        }
    }

    def __init__(self, agent_id: int, pos: np.ndarray, goal: np.ndarray, state: int = STATE_NORMAL):
        self.id = agent_id
        self.pos = np.array(pos, dtype=np.float32)
        self.goal = np.array(goal, dtype=np.float32)
        self.vel = np.array([0.0, 0.0], dtype=np.float32)
        self.heading = np.array([1.0, 0.0], dtype=np.float32) # Normalized direction vector
        
        self.radius = 0.3
        self.rvo_id = None
        self.group_id = 0
        self.spawn_step = 0
        self.spawn_time = 0.0
        
        # Distraction State variables
        self.state = state
        self.state_timer = 0.0
        self.next_state_duration = np.random.uniform(5.0, 15.0) # change state every 5-15s

        self.apply_state_params()

    def apply_state_params(self):
        """Applies the configuration for the current state."""
        params = self.STATE_PARAMS[self.state]
        self.fov_angle = params['fov_angle']
        self.visual_range = params['visual_range']
        self.target_speed = params['target_speed']
        self.attention_weight = params['attention_weight']

    def update_distraction_state(self, dt: float):
        """Ticks the state timer and randomly transitions between walker states."""
        self.state_timer += dt
        if self.state_timer >= self.next_state_duration:
            self.state_timer = 0.0
            self.next_state_duration = np.random.uniform(5.0, 15.0)
            # 70% Normal, 15% Talking, 15% Smartphone Distracted
            rand = np.random.rand()
            if rand < 0.70:
                self.state = self.STATE_NORMAL
            elif rand < 0.85:
                self.state = self.STATE_TALKING
            else:
                self.state = self.STATE_SMARTPHONE
            self.apply_state_params()

    def update_kinematics(self, new_pos: np.ndarray, new_vel: np.ndarray):
        """Updates position, velocity, and orientation/heading."""
        self.pos = np.array(new_pos, dtype=np.float32)
        self.vel = np.array(new_vel, dtype=np.float32)
        
        # Update heading to match velocity if moving, otherwise keep current heading
        speed = np.linalg.norm(self.vel)
        if speed > 0.01:
            self.heading = self.vel / speed

    def is_in_fov(self, neighbor_pos: np.ndarray) -> Tuple[bool, float]:
        """
        Determines whether the neighbor position is within this agent's Field of View.
        Returns:
            (is_in_fov, attention_weight)
            attention_weight is 0.0 if not in FoV, else the state's attention weight.
        """
        diff = neighbor_pos - self.pos
        dist = np.linalg.norm(diff)
        
        # Out of visual range
        if dist > self.visual_range or dist < 1e-4:
            return False, 0.0

        # Angle check
        rel_dir = diff / dist
        dot_val = np.clip(np.dot(self.heading, rel_dir), -1.0, 1.0)
        angle = np.degrees(np.arccos(dot_val))
        
        half_fov = self.fov_angle / 2.0
        if angle <= half_fov:
            return True, self.attention_weight
        
        return False, 0.0
