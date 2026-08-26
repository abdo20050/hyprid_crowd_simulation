# Hybrid Dual-Tier Crowd Simulator — Full Feature & Interaction Reference

Audited from the `main` branch plus the reconstructed `crowd_synthesis/env/` package. This document catalogs every feature of the original hyprid software, its use cases, and every interaction the frontend supports — and flags which features are exposed in the current GUI.

---

## 1. System Overview

The simulator fuses four research frameworks into a dual-tier pedestrian simulation:

| Tier | Framework | Role | Share |
|------|-----------|------|-------|
| Tier 1 | EnvSocial-Diff (conditional diffusion) | Bulk crowd fillers | ~90% |
| Tier 2 | CEDRL (PPO) + HabiCrowd UPL++ | Strategic anomalies | ~10% |
| Physics | ORCA / Python-RVO2 | Unified 2D collision avoidance | all agents |
| Env model | SpatialContext | Obstacles, OOIs, lighting | global |

A **FastAPI backend** (`backend_server.py`) orchestrates the simulation and a **React/Vite GUI** (`crowd_simulation_gui/`) visualizes and controls it in real time.

---

## 2. Simulation Features

### 2.1 Environment (`crowd_synthesis/env/`)
- **Spatial grid** — discretized `width x height` (default 30m x 30m) with a precomputed distance field to obstacles (used by agents and collision checks).
- **Obstacles** — outer boundary walls plus an inner column obstacle (14–16, 14–16).
- **Corridor** — the live scene constrains agents between `Y=10m` and `Y=20m` (walls added by the backend on `/initialize`).
- **OOI potential wells** — two attractor kiosks:
  - OOI-1 at `(8,8)`, sigma 1.5m, amplitude 6.0
  - OOI-2 at `(22,22)`, sigma 2.0m, amplitude 8.0
- **Lighting** — right half of the scene (`x >= 15m`) is dimmed to value 0.3; the lighting scale `phi = 0.4 + 0.6 * value` caps walking speed to 58% in the dim zone.
- **Emitter A** at `(3, 15)` — spawn point for new agents.
- **Goal B** at `(27, 15)` — default destination for spawned agents.

### 2.2 Tier 1 — EnvSocial-Diff fillers (`env_diff_agent.py`)
- **LSTM trajectory encoding** — the last 8 positions are encoded into a 64-d latent `z_t`.
- **Conditional diffusion denoising** — a 5-step reverse denoising loop predicts corrective acceleration `a_diff` (EnvSocialUNet, 71-d conditioning).
- **Environmental conditioning** — obstacle distance, OOI potential, and lighting scale are fused into the 71-d condition vector.
- **Social forces** — visual-attention-weighted interpersonal repulsion + velocity alignment (SocialCrowd-style FoV).
- **Group cohesion** — same-group members within 30° heading alignment are attracted toward the group center of mass (weight = cohesion strength).
- **Destination attraction** — goal-seeking force applied outside the diffusion loop to preserve long-term intent.
- **Distraction states** (from `base_agent.py`) — agents randomly switch every 5–15s:
  - Normal: FoV 120°, range 15m, speed 1.6 m/s, attention 1.0
  - Talking: FoV 60°, range 10m, speed 1.2 m/s, attention 0.5
  - Smartphone Distracted: FoV 30°, range 5m, speed 0.8 m/s, attention 0.15
- **Lighting speed scaling** — max speed multiplied by the lighting scale.

### 2.3 Tier 2 — CEDRL anomalies (`cedrl_agent.py`)
- **130-dim observation** — 5 kinematics (local velocity x/y, heading-error sin/cos, normalized goal distance) + 16 environment features (8 radial rays @ 1.0/2.5/5.0m: distance + lighting) + 108 filler-occupancy grid (6x6x3 local occupancy + velocity) + 1 complexity token `w_comp`.
- **PPO actor-critic policy** — continuous actions `[speed fraction, steering angle]` (not used in current backend steering; state-machine steering is applied instead).
- **5 abnormal behavioral states** (backend `STATE_NAMES`):
  - 0 Moving Normal — walks to goal at 1.2 m/s
  - 1 Slowing Down — creeps at 0.3 m/s
  - 2 Going Opposite — walks against the crowd at 1.0 m/s
  - 3 Stopped Suddenly — stands still
  - 4 Aggressive Charge — chases the nearest filler within 6m at 2.2 m/s
- **State machine** — anomalies re-sample a random state every 3.0s (unless interacting).
- **Complexity token `w_comp`** — [0,1], direct goal-seeking vs. complex maneuvering.

### 2.4 Psychology & Social Dynamics (backend orchestration)
- **5 psychological reactions** — `normal`, `annoyed`, `panicked`, `fighting`, `talking`.
- **Panic** — fillers within 3.5m of an aggressive anomaly or active fight flee at 2.2 m/s.
- **Annoyed** — fillers with a slowing/stopping/opposite anomaly within 2.5m in front side-step to bypass at 1.1 m/s.
- **Fighting** — aggressive anomalies that get within 0.8m of any agent start a 3.0s scuffle (random jitter velocity; flashing render).
- **Talking** — any two non-panicked agents within 1.2m have a 1.5% chance per step to start a 4.0s conversation (stand still, face each other).
- **Collision tracking** — physical overlaps (obstacle < 0.2m or inter-agent < 0.2m) increment a collision counter.
- **Group spawning** — the emitter spawns successive agents with the same `group_id` (group size / grouping ratio from config).

---

## 3. Backend API Surface

### `POST /initialize`
| Field | Default | Range |
|-------|---------|-------|
| `width`, `height` | 30.0 | world dimensions |
| `emitter_active` | true | on/off |
| `spawn_interval` | 4 | steps between spawns |
| `max_agents` | 35 | crowd cap |
| `disturber_ratio` | 0.2 | fraction of anomalies |
| `num_initial_fillers` | 5 | initial Tier 1 count |
| `num_initial_anomalies` | 1 | initial Tier 2 count |
| `grouping_ratio` | 0.3 | fraction of fillers grouped |
| `group_size` | 3 | members per group |
| `cohesion_strength` | 0.8 | group CoM attraction weight |

Builds the corridor, spawns initial fillers (with grouping) + anomalies, returns `{status, message, num_agents}`.

### `POST /step`
Runs one physics/behavior step (emitter spawn, interaction detection, psychology analysis, velocity computation, RVO update). Returns:
- `step`, `time`, `collisions`
- `metrics`: counts of `normal/panicked/annoyed/fighting/talking`
- `total_agents`, `agents_spawned`
- `agents[]`: `id, x, y, vx, vy, heading_x, heading_y, type (filler|anomaly), reaction, state, distraction (fillers), group_id`

### `POST /inject_agent`
| Field | Default |
|-------|---------|
| `x`, `y` | required spawn position |
| `goal_x`, `goal_y` | 27, 15 (Goal B) |
| `state_idx` | 3 (Stopped Suddenly) |
| `w_comp` | 1.0 |

Adds a CEDRL anomaly at the position with the chosen behavior state and custom goal. Returns `{status, agent_id, message}`.

### `GET /metrics`
`{active, step, time, collisions, normal_count, panicked_count, annoyed_count, fighting_count, talking_count, total_agents, agents_spawned}`.

---

## 4. Original GUI Feature Set (`main` branch `App.jsx`)

### Configuration panel
- Spawn Interval (2–15), Max Crowd Size (10–60), Anomaly Ratio (0–50%)
- Initial Fillers (0–30), Initial Anomalies (0–10)
- Grouping Ratio (0–100%), Group Size (2–5), Cohesion Strength (0–2)
- Emitter E_A Active checkbox
- Reset & Initialize button
- **Execution Controls section** (Play/Pause + Single Step buttons)

### Canvas
- Corridor walls (Y=10/20), dim lighting zone (right half), OOI potential rings, Emitter A / Goal B markers with labels
- Agents colored by psychological reaction; anomaly state text labels; heading arrows; fighting flash/pulse rings
- Talking partner dashed connections; selected grouped agent → blue dashed group-member links
- Injection placement marker; cursor coordinate readout; legend (Normal/Annoyed/Panicked/Talking/Fighting/Anomaly)

### Analytics
- Stat cards: Clock Step, Elapsed Time, Collisions
- Live crowd-reaction segmented bar + counts
- Psychological Reaction Trend SVG line chart (last 80 steps)
- Injection widget (position + behavior-state selector)
- Agent detail table (role type, group connection, position, velocity, psychological state, current behavior)

### Interactions supported
- Configure & reset simulation
- Play / pause / single-step
- Click agent → inspect live details
- Click empty space → place anomaly injection (choose behavior state)
- Select grouped agent → highlight group members
- Hover canvas → live cursor coordinates

---

## 5. Current GUI (feature/pedflow-ui re-skin) — Parity + Gaps

### Already covered
- All 9 configuration controls (same as original; relocated Execution Controls into the top toolbar)
- Canvas: corridor, lighting, OOIs, emitter/goal, reactions coloring, talking links, group highlight, injection marker, cursor coords, heading arrows, anomaly state labels
- Analytics: stat cards, reaction bar + counts, trend chart, injection widget, agent details
- Light/dark background toggle (new), live-error banner with Retry

### Newly added in this session
- `Anomaly` legend entry
- Inject widget: custom **Goal X/Y** + **w_comp** slider (backend now steers toward the injected goal)
- Filler **distraction** state surfaced (details row + `TALK`/`PHONE` canvas labels)
- Stats: Active Agents, Spawned, Anomalies

### Gaps vs. original (still to do)
1. **Execution Controls inside the config panel** (original had Play/Pause + Single Step there; currently only in toolbar).
2. **World dimensions (width/height)** configurable — backend accepts them but corridor geometry and canvas are hardcoded; needs corridor scaling on both sides to be functional.

### Feature ideas not yet in any GUI (derived from simulation capabilities)
3. **Fighting connection lines** — the backend pairs fighters but the GUI shows no link (only talking links exist).
4. **Anomaly goal markers** — injected anomalies have custom goals; the GUI never draws them.
5. **Trajectory trails** — Tier 1 agents track an 8-step history; the GUI shows only current position.
6. **Distraction stats aggregation** — counts of Normal/Talking/Smartphone fillers.
7. **Collision locations** — the backend counts collisions but not where they occur; could render heat spots.
8. **Group rendering without selection** — faint lines for all active groups, not only the selected group.
9. **Simulation speed control** — the step cadence is fixed at 100ms; a speed slider would let users slow/fast-forward.
10. **Recording / export** — `generate_simulation_video.py` produces a GIF; a GUI "record" button could reuse it.
11. **OOI / lighting / obstacle configurability** — currently hardcoded in `CrowdSimulator.__init__`; could be exposed via `/initialize` and drawn dynamically.

---

## 6. Use Cases

1. **Crowd-flow observation** — watch Tier 1 diffusion crowds stream from Emitter A to Goal B while adapting to lighting, OOIs, and walls.
2. **Anomaly behavior study** — inject anomalies with specific behavioral states and watch crowd reactions (panic, annoyance, fights).
3. **Social-interaction analysis** — observe emergent talking/fighting interactions and the psychological-reaction trend over time.
4. **Group dynamics** — tune grouping ratio/size/cohesion and inspect group cohesion behavior live.
5. **Collision audit** — use the collision counter to compare avoidance quality under different crowding levels.
6. **Parameter sweeps** — re-initialize with different anomaly ratios / crowd sizes / emitter rates and compare trends.
7. **Lighting/obstacle sensitivity** — (future) change lighting or OOIs and observe speed/detour changes.
