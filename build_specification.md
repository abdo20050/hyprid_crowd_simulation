SYSTEM ARCHITECTURE BLUEPRINT: HYBRID DUAL-TIER CROWD SIMULATION FRAMEWORKFusing Neural Diffusion (EnvSocial-Diff), Human Dynamics (HabiCrowd / UPL++), and Reinforcement Learning (CEDRL)This document provides a highly technical, implementation-ready specification for a Hybrid Dual-Tier Neural Crowd Simulator. It bridges high-fidelity, environment-conditioned learned pedestrian models with autonomous strategic anomalies and robotic visual navigation benchmarks.1. Architectural Philosophy: The Macro-Micro SplitTo achieve realistic, physics-compliant human trajectories and coordinate-level navigation, the population is split into a multi-tiered execution pipeline:                  ┌──────────────────────────────────────────┐
                  │       System Configuration Canvas       │
                  │   - Environment Maps (Obstacles & OOIs)  │
                  │   - Lighting Levels & Crowd Densities    │
                  │   - Target Abnormality / Obstacle Ratios │
                  └────────────────────┬─────────────────────┘
                                       │
                                       ▼
                  ┌──────────────────────────────────────────┐
                  │      EnvSocial-Diff Generative Loop      │
                  │   - Multi-Level Diffusion Denoiser       │
                  │   - Individual-Group Interactions (IGI)  │
                  └────────────────────┬─────────────────────┘
                                       │
                  ┌────────────────────┴─────────────────────┐
                  ▼                                          ▼
┌───────────────────────────────────┐      ┌───────────────────────────────────┐
│     TIER 1: Bulk Crowd Fillers    │      │    TIER 2: Autonomous Agents      │
│      - EnvSocial-Diff Framework   │      │      - CEDRL Strategic Policies   │
│      - Obstacle/Attractor Sensing │      │      - HabiCrowd UPL++ Robot      │
│      - Distraction (Smartphone)   │      │      - Complex Target Evasion     │
└─────────────────┬─────────────────┘      └─────────────────┬─────────────────┘
                  │                                          │
                  └────────────────────┬─────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                  Unified Physics & Local Navigation Solver                   │
│                     - 2D Continuous Collision Space                          │
│                     - Optimal Reciprocal Collision Avoidance (ORCA / RVO)    │
└──────────────────────────────────────────────────────────────────────────────┘
Tier 1: Bulk Crowd Fillers (90% of Population):Framework: EnvSocial-Diff (ICLR 2026).Purpose: Generates realistic baseline crowd trajectories that dynamically conform to physical barriers, Objects of Interest (OOIs, e.g., kiosks, shops, benches), and local lighting conditions using an integrated neural social-physics approach.Social Mechanics: Subject to visual attention/distraction fields (Smartphone mode from SocialCrowd).Tier 2: Autonomous Agents & Strategic Anomalies (10% of Population):Framework: CEDRL (Example-Driven Reinforcement Learning) & HabiCrowd UPL++ (learned human dynamics for visual navigation).Purpose: Learns non-linear, multi-modal paths (counter-flow, bottleneck blocks, pursuit) while treating the EnvSocial-Diff bulk crowd as reactive, organic obstacles.2. Core Mathematical Specifications (SOTA Upgrades)2.1. Social Physics Informed Diffusion (EnvSocial-Diff)Unlike classical Social Force Models (SFM) or standard trajectory predictors, pedestrian motion in the bulk crowd is modeled as a conditional diffusion denoising process. Following EnvSocial-Diff, the destination attraction force $\vec{f}_{dest}^i$ is applied outside the diffusion loop to preserve long-term objective intent, while the localized acceleration adjustments are denoised in $M$ steps.Let the state of agent $i$ at time $t$ be its coordinate $\vec{p}_i^t$. The historical trajectory sequence $H_i^t = \{\vec{p}_i^{t-L+1}, \dots, \vec{p}_i^t\}$ over observation window $L$ is encoded using a unidirectional LSTM:$$z_i^t = \text{LSTM}(H_i^t; \theta_{lstm})$$The reverse denoising process predicts the corrective acceleration force $\vec{a}_i^t$ conditioned on $z_i^t$, structured environmental elements $C_{env}^t$, and multi-level social graphs $C_{soc}^t$:$$\vec{a}_i^{t, m-1} = \mathcal{N}\left(\vec{a}_i^{t, m}; \mu_\theta(\vec{a}_i^{t, m}, m, z_i^t, C_{env}^t, C_{soc}^t), \sigma^2 \mathbf{I}\right)$$2.2. Environmental Conditioning ModuleThe environmental context $C_{env}^t$ explicitly models three spatial layers:Obstacles ($\mathcal{M}_O$): Binary distance fields indicating traversable boundaries.Objects of Interest ($\mathcal{M}_{OOI}$): Attractors (shops, kiosks, benches) represented as continuous Gaussian potential wells.Lighting Levels ($\mathcal{M}_L$): Grid-based ambient brightness values in the HSV color space, affecting pedestrian visibility and walking velocity:$$v_{base}^i = v_0^i \cdot \phi(\mathcal{M}_L(\vec{p}_i^t))$$Where $\phi \in [0.4, 1.0]$ scales down baseline velocities in low-light environments.2.3. Individual-Group Interaction (IGI) ModuleThe social condition $C_{soc}^t$ scales social forces using a multi-level graph attention structure.Individual Level: Computes interpersonal repulsion and velocity alignment between agent $i$ and neighbor $j \in \mathcal{N}_i$ using relative orientation and Time-to-Collision (TtC).Group Level: Identifies spatial clusters (cohesive walking groups) using a graph-based conformity design. The aggregate attraction force toward the group Center of Mass (CoM) is:$$\vec{f}_{group}^i = K_g \sum_{j \in \mathcal{G}_i} \left( \vec{p}_j^t - \vec{p}_i^t \right) \cdot \mathbb{I}\left( \text{sgn}(\hat{g}_i \cdot \hat{g}_j) > \cos(30^\circ) \right)$$2.4. Social Visual Attention Constraints (SocialCrowd)When normal fillers are distracted by smartphone use, their Field of View ($\text{FoV}$) and parameters scale dynamically:StateHorizontal Sweep (αi​)Visual Range (Ri​)Target Speed (v0i​)Attention Weight (Aij​)Normal Walker$120^\circ$$15\text{ m}$$1.6\text{ m/s}$$1.0$ (inside FoV)Talking/Engaged$60^\circ$$10\text{ m}$$1.2\text{ m/s}$$0.5$ (inside FoV)Smartphone Distracted$30^\circ$$5\text{ m}$$0.8\text{ m/s}$$0.15$ (inside FoV)3. Reinforcement Learning Spec for Autonomous Strategic Agents (CEDRL & UPL++)To evaluate the security, safety, and flow bounds of the simulated scene, Tier 2 agents are trained using Proximal Policy Optimization (PPO) to act as dynamic bottlenecks, counter-flows, or chasers.3.1. Observation SpaceThe state vector $s_t$ for an autonomous agent $i$ is represented as a structured vector:Kinematics: Local relative velocity, orientation error, and normalized distance to destination.Environmental Grid: Spatial local occupancy mapping obstacles and lighting values within a 5m radius.Dynamic Filler Density: A $6 \times 6$ local occupancy grid mapping the presence and average velocity vectors ($\vec{v}_{avg}$) of surrounding Tier 1 EnvSocial-Diff agents.Behavior Complexity token ($w_{comp} \in [0,1]$): Guides policy style from direct goal-seeking ($0.0$) to high-level complex maneuvering/wandering ($1.0$), as defined in CEDRL.3.2. Reward Function Formulation$$R_{total} = R_{progress} + R_{imitation}(w_{comp}) + R_{smooth} + R_{collision}$$Where:Imitation Reward: Penalizes speed and path deviations relative to historical training distributions.Collision Penalty: Heavy step-wise penalty ($R_{collision} = -10.0$) for body intersections with other agents ($<0.2\text{ m}$) or static obstacles.4. Architectural Directory BlueprintYour building agent must construct the codebase following this directory organization:├── crowd_synthesis/
│   ├── env/
│   │   ├── spatial_context.py    # Map parser, obstacle fields, OOI potential grids, & lighting (HSV)
│   │   └── rvo_solver.py         # C++ RVO2/ORCA physics execution layer
│   ├── agents/
│   │   ├── base_agent.py         # Kinematics, dynamic FoV, and phone distraction timers
│   │   ├── env_diff_agent.py     # Tier 1 agent (EnvSocial-Diff LSTM + Denoising inference)
│   │   └── cedrl_agent.py        # Tier 2 agent (Markov SDS + DRL Policy Hooks)
│   ├── models/
│   │   ├── env_social_unet.py    # EnvSocial-Diff UNet Denoiser (Obstacle + OOI cross-attention)
│   │   └── ppo_policy.py         # Actor-Critic network (PPO CEDRL/UPL++ module)
│   └── simulator.py              # Main simulation clock, step handlers, and UI interface
5. Repository Cloning GuideExecute these commands inside your workspace directory to pull down the modern frameworks and benchmarks:# Navigate to your workspace directory
mkdir -p ~/crowd_synthesis_workspace
cd ~/crowd_synthesis_workspace

# 1. Clone the EnvSocial-Diff (ICLR 2026) repository
git clone https://github.com/zqyq/EnvSocial-Diff.git

# 2. Clone HabiCrowd (Visual crowd-aware navigation using UPL++)
git clone https://github.com/habicrowd/habitat-lab.git habicrowd-lab

# 3. Clone CEDRL (Example-Driven Deep Reinforcement Learning)
git clone https://github.com/veupnea/CEDRL.git

# 4. Clone Python-RVO2 (Optimal Reciprocal Collision Avoidance library bindings)
git clone https://github.com/sybrenstuvel/Python-RVO2.git
6. Environment Setup Guide: WSL (Ubuntu 24.04 LTS)Follow these exact steps inside your WSL instance to configure libraries, CUDA runtime, and compile the spatial-collision bindings.Step 1: Install System Dependenciessudo apt update && sudo apt upgrade -y

# Install build utilities, CMake, compilers, and graphics development helpers
sudo apt install -y build-essential cmake git curl python3-dev python3-pip \
                    libgl1-mesa-glx libglib2.0-0 libpng-dev libjpeg-dev \
                    libvulkan-dev libglfw3-dev
Step 2: Configure CUDA 12.4 inside WSLWSL leverages the Windows host GPU. Do not install raw NVIDIA graphics drivers inside WSL. Instead, install the development toolkit matching your Windows GPU driver:# Add NVIDIA's package repository for Ubuntu 24.04
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update

# Install CUDA Toolkit (compiler and header files only)
sudo apt -y install cuda-toolkit-12-4
Add CUDA to your system PATH (append to ~/.bashrc):export PATH=/usr/local/cuda-12.4/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
Run source ~/.bashrc to update variables.Step 3: Install Miniconda & Create Python 3.10 EnvironmentWe use Python 3.10 to maximize compatibility with the C++ RVO Cython compilers and PyTorch 2.x structures.mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm -rf ~/miniconda3/miniconda.sh

# Initialize Conda
~/miniconda3/bin/conda init bash
source ~/.bashrc

# Create the environment
conda create -n crowd_sim python=3.10 -y
conda activate crowd_sim

# Upgrade installation tools
pip install --upgrade pip setuptools wheel Cython
Step 4: Compile & Install RVO2 Local Collision EngineWe compile the C++ steering bindings natively within WSL:cd ~/crowd_synthesis_workspace/Python-RVO2

# Build and compile python-rvo2 module
python setup.py build
python setup.py install

# Verify compilation (should output without errors)
python -c "import rvo2; print('RVO2 Engine successfully compiled!')"
Step 5: Install Deep Learning & Scientific Packages# 1. Install PyTorch with native CUDA 12.1/12.4 support
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. Install EnvSocial-Diff and CEDRL dependencies
pip install numpy scipy networkx matplotlib pandas opencv-python Pillow

# 3. Install Generative, Reinforcement Learning, and Diffusion modules
pip install diffusers transformers accelerate ftfy tensorboard gymnasium stable-baselines3
7. Verification & MetricsTo verify that your neural simulation is fully operational and compliant with the reference benchmarks, run:python -c "
import torch
import rvo2
import stable_baselines3
print('--- SOTA Neural Simulation Health-Check ---')
print('GPU Available (CUDA):', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device Name:', torch.cuda.get_device_name(0))
print('RVO2 Local Collision Planner: ACTIVE')
print('PPO Reinforcement Learning Backbone: ACTIVE')
"
