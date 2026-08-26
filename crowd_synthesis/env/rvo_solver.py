import numpy as np
import rvo2

class RVOSolver:
    """Thin wrapper around the compiled rvo2 PyRVOSimulator.

    Coordinates, velocities and positions are exchanged as numpy arrays
    (converted to tuples at the rvo2 boundary) and returned as np.float32.
    """

    def __init__(self, time_step=0.1, neighbor_dist=1.5, max_neighbors=10,
                 time_horizon=5.0, time_horizon_obst=5.0, radius=0.3, max_speed=2.0):
        self.sim = rvo2.PyRVOSimulator(time_step, neighbor_dist, max_neighbors,
                                       time_horizon, time_horizon_obst, radius, max_speed)

    def add_obstacle(self, vertices):
        return self.sim.addObstacle([(float(v[0]), float(v[1])) for v in vertices])

    def process_obstacles(self):
        self.sim.processObstacles()

    def add_agent(self, pos, radius, target_speed, vel):
        return self.sim.addAgent(
            (float(pos[0]), float(pos[1])),
            neighborDist=1.5, maxNeighbors=10,
            timeHorizon=5.0, timeHorizonObst=5.0,
            radius=float(radius), maxSpeed=float(target_speed),
            velocity=(float(vel[0]), float(vel[1])))

    def set_pref_velocity(self, rvo_id, pref_vel):
        self.sim.setAgentPrefVelocity(rvo_id, (float(pref_vel[0]), float(pref_vel[1])))

    def set_agent_position(self, rvo_id, pos):
        self.sim.setAgentPosition(rvo_id, (float(pos[0]), float(pos[1])))

    def set_agent_velocity(self, rvo_id, vel):
        self.sim.setAgentVelocity(rvo_id, (float(vel[0]), float(vel[1])))

    def step(self):
        self.sim.doStep()

    def get_agent_position(self, rvo_id):
        x, y = self.sim.getAgentPosition(rvo_id)
        return np.array([x, y], dtype=np.float32)

    def get_agent_velocity(self, rvo_id):
        x, y = self.sim.getAgentVelocity(rvo_id)
        return np.array([x, y], dtype=np.float32)

    def get_agent_pref_velocity(self, rvo_id):
        x, y = self.sim.getAgentPrefVelocity(rvo_id)
        return np.array([x, y], dtype=np.float32)
