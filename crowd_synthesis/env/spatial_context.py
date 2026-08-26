import numpy as np
from scipy import ndimage

class SpatialContext:
    """
    Spatial environment representation for the crowd simulator.

    Holds a discretized obstacle grid with a precomputed distance field,
    a list of object-of-interest (OOI) hotspots with gaussian potential wells,
    and a 3-channel lighting grid (channel 2 encodes the lighting value).
    """

    def __init__(self, width, height, cell_size=0.1):
        self.width = float(width)
        self.height = float(height)
        self.cell_size = float(cell_size)

        self.grid_w = int(self.width / self.cell_size)
        self.grid_h = int(self.height / self.cell_size)

        self.obstacle_grid = np.zeros((self.grid_h, self.grid_w), dtype=np.uint8)
        self.distance_field = np.full((self.grid_h, self.grid_w), np.inf, dtype=np.float32)
        self.oois = []
        self.lighting_grid = np.ones((self.grid_h, self.grid_w, 3), dtype=np.float32)

    def world_to_grid(self, pos):
        col = int(pos[0] / self.cell_size)
        row = int(pos[1] / self.cell_size)
        row = max(0, min(self.grid_h - 1, row))
        col = max(0, min(self.grid_w - 1, col))
        return row, col

    def add_obstacle_boundary(self, start, end):
        """Rasterizes a line segment obstacle from start to end (world coords)."""
        r0, c0 = self.world_to_grid(start)
        r1, c1 = self.world_to_grid(end)
        rows, cols = _bresenham(r0, c0, r1, c1)
        mask = (rows >= 0) & (rows < self.grid_h) & (cols >= 0) & (cols < self.grid_w)
        self.obstacle_grid[rows[mask], cols[mask]] = 1

    def add_obstacle_fill(self, vertices):
        """Fills the interior of a polygon obstacle (vertices in world coords)."""
        from PIL import Image, ImageDraw
        img = Image.new('L', (self.grid_w, self.grid_h), 0)
        draw = ImageDraw.Draw(img)
        grid_verts = [(int(v[0] / self.cell_size), int(v[1] / self.cell_size)) for v in vertices]
        draw.polygon(grid_verts, fill=1)
        mask = np.array(img, dtype=np.uint8)
        self.obstacle_grid[mask == 1] = 1

    def rebuild_distance_field(self):
        """Public wrapper to rebuild the distance field after obstacle changes."""
        self._rebuild_distance_field()

    def clear_obstacles(self):
        """Resets the obstacle grid and distance field to empty."""
        self.obstacle_grid[:] = 0
        self.distance_field[:] = np.inf

    def _rebuild_distance_field(self):
        free = (self.obstacle_grid == 0)
        self.distance_field = (ndimage.distance_transform_edt(free) * self.cell_size).astype(np.float32)

    def add_ooi(self, pos, amplitude, sigma):
        self.oois.append({'pos': np.array(pos, dtype=np.float32), 'amplitude': amplitude, 'sigma': sigma})

    def get_ooi_potential(self, pos):
        pos = np.asarray(pos, dtype=np.float32)
        potential = 0.0
        for ooi in self.oois:
            d = np.linalg.norm(pos - ooi['pos'])
            potential += ooi['amplitude'] * np.exp(-(d ** 2) / (2.0 * ooi['sigma'] ** 2))
        return float(potential)

    def get_obstacle_distance(self, pos):
        row, col = self.world_to_grid(pos)
        return float(self.distance_field[row, col])

    def set_lighting_region(self, start, end, value):
        """Sets the lighting value across the rectangle spanning start..end (world coords)."""
        value = max(0.0, min(1.0, value))
        r0, c0 = self.world_to_grid(start)
        r1, c1 = self.world_to_grid(end)
        self.lighting_grid[min(r0, r1):max(r0, r1) + 1,
                           min(c0, c1):max(c0, c1) + 1, 2] = value

    def get_lighting_scale(self, pos):
        """Returns the speed-scale factor (0.0-1.0) for the lighting at pos.

        Maps the raw lighting value to a walkable speed scale; e.g. a dimmed
        region at 0.3 scales agent speed to roughly 58%.
        """
        row, col = self.world_to_grid(pos)
        value = float(self.lighting_grid[row, col, 2])
        return 0.4 + 0.6 * value

def _bresenham(r0, c0, r1, c1):
    """Bresenham line algorithm returning (rows, cols) of cells on the segment."""
    rows = []
    cols = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dc - dr
    r, c = r0, c0
    while True:
        rows.append(r)
        cols.append(c)
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
    return np.array(rows), np.array(cols)
