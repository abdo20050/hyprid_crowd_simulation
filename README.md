# Hybrid Dual-Tier Crowd Simulation Framework

A state-of-the-art Hybrid Dual-Tier Neural Crowd Simulator. It bridges high-fidelity, environment-conditioned learned pedestrian models with autonomous strategic anomalies and robotic visual navigation benchmarks by fusing:
1. **[EnvSocial-Diff (ICLR 2026)](https://arxiv.org/abs/2603.23874)**: Neural social-physics diffusion for bulk crowd fillers.
2. **[CEDRL](https://veupnea.github.io/publication_pages/eg25-cedrl.html)**: Example-driven reinforcement learning for strategic/anomalous policies.
3. **[HabiCrowd (UPL++)](https://arxiv.org/abs/2306.11377)**: Learned human dynamics for visual navigation.
4. **Optimal Reciprocal Collision Avoidance (ORCA/RVO2)**: Unified 2D collision space solver.

---

> [!IMPORTANT]
> **System Compatibility Notice**
> This project is designed, compiled, and tested to run exclusively on **Linux** or **Windows Subsystem for Linux (WSL)**. It will not compile or run natively on Windows command prompt/PowerShell due to custom C++ RVO2 bindings that require native Linux compiler tooling and CUDA drivers.

---

## Quick Start (Automated Setup & Execution)

An automation script `setup_and_run.sh` is provided in the repository root to simplify installation and runtime execution on WSL/Linux.

### 1. Initialize and Set Up the Project
Run the setup command to install system packages, clone sub-repositories, compile RVO2 bindings, and configure the Conda environment:
```bash
./setup_and_run.sh --setup
```
*Note: This command uses `sudo apt` to install development headers (`cmake`, `libgl1`, etc.) and may prompt you for your Linux/WSL password.*

### 2. Verify Simulation Operation
Validate that the simulation is fully operational and the neural components can be initialized:
```bash
./setup_and_run.sh --verify
```
This executes 50 simulation steps and saves a plot of the trajectories as `crowd_trajectories.png`.

### 3. Run the Backend API Server
Start the FastAPI server (running on `http://127.0.0.1:8000`):
```bash
./setup_and_run.sh --run-backend
```

### 4. Run the Web GUI Frontend
Launch the React-Vite web visualization interface:
```bash
./setup_and_run.sh --run-frontend
```

---

## Running with Docker (Alternative Setup)

You can containerize and run the entire stack (both the React-Vite frontend and FastAPI backend) using Docker. This runs the systems inside isolated environments without needing compilation chains or Conda environment configurations on your host system.

### 1. Build the Images
Build both the frontend (Node/Nginx) and backend (Python 3.10 with RVO2 bindings) Docker images:
```bash
./setup_and_run.sh --docker-build
```

### 2. Launch the Application Stack
Run the containers in detached mode:
```bash
./setup_and_run.sh --docker-up
```
Once running, you can access the applications locally:
- **Web GUI (Frontend)**: [http://localhost:5173](http://localhost:5173)
- **FastAPI Server (Backend)**: [http://localhost:8000](http://localhost:8000)

To view backend or frontend logs, run: `docker compose logs -f`

### 3. Tear Down the Containers
Stop and remove active containers:
```bash
./setup_and_run.sh --docker-down
```

### GPU Acceleration in Docker (Optional)
By default, the containerized backend runs on CPU. If you have an NVIDIA GPU and want to run the neural models on CUDA inside Docker:
1. Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on your host system.
2. Edit `docker-compose.yml` to uncomment the `deploy` configuration block under the `backend` service.
3. Restart the containers using `./setup_and_run.sh --docker-up`.

---

## Repository Architecture

This main repository tracks the core orchestrator, simulation engine, backend server, and Web GUI. Cloned dependencies are decoupled and ignored via git rules to maintain a clean workspace:

```
.
├── crowd_synthesis/           # Core Python module
│   ├── env/
│   │   ├── spatial_context.py # Map parser, obstacle fields, OOI, and lighting (HSV)
│   │   └── rvo_solver.py      # C++ RVO2/ORCA physics execution layer
│   ├── agents/
│   │   ├── base_agent.py      # Kinematics, dynamic FoV, phone distraction timers
│   │   ├── env_diff_agent.py  # Tier 1 agent (EnvSocial-Diff LSTM + Denoising inference)
│   │   └── cedrl_agent.py     # Tier 2 agent (Markov SDS + DRL Policy Hooks)
│   ├── models/
│   │   ├── env_social_unet.py # EnvSocial-Diff UNet Denoiser
│   │   └── ppo_policy.py      # Actor-Critic network (PPO CEDRL/UPL++ module)
│   └── simulator.py           # Main simulation clock, step handlers, and UI interface
├── crowd_simulation_gui/      # React + Vite Web Visualization Panel
├── backend_server.py          # FastAPI Backend Server wrapper
├── verify_simulation.py       # Health check validation script
├── setup_and_run.sh           # Linux/WSL Automation script
└── build_specification.md     # Detailed mathematical and architectural specification
```

### Decoupled Sub-repositories (Ignored by Git)
The following repositories are cloned and compiled locally under the root directory during the setup phase but are not tracked in the main git commits:
- `/EnvSocial-Diff`
- `/habicrowd-lab`
- `/CEDRL`
- `/Python-RVO2`

---

## Manual Setup Guide (Alternative)

If you prefer to configure the environment step-by-step, follow these instructions inside your WSL or native Linux instance.

### Step 1: Install System Dependencies
Install compiler utilities, CMake, graphics development helper files, and system libraries:
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential cmake git curl python3-dev python3-pip \
                    libgl1-mesa-glx libglib2.0-0 libpng-dev libjpeg-dev \
                    libvulkan-dev libglfw3-dev
```

### Step 2: Configure CUDA 12.4
Ensure your WSL system matches your Windows GPU driver:
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt -y install cuda-toolkit-12-4
```
Append the path variable to `~/.bashrc`:
```bash
export PATH=/usr/local/cuda-12.4/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
```
Run `source ~/.bashrc`.

### Step 3: Configure Conda & Environment
```bash
conda create -n crowd_sim python=3.10 -y
conda activate crowd_sim
pip install --upgrade pip setuptools wheel Cython
```

### Step 4: Clone & Compile RVO2 Local Collision Engine
```bash
git clone https://github.com/sybrenstuvel/Python-RVO2.git
cd Python-RVO2
python setup.py build
python setup.py install
cd ..
```

### Step 5: Install Python Dependencies
```bash
# PyTorch CUDA package
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Scientific and Deep Learning Libraries
pip install numpy scipy networkx matplotlib pandas opencv-python Pillow
pip install diffusers transformers accelerate ftfy tensorboard uvicorn fastapi pydantic stable-baselines3 gymnasium
```

### Step 6: Configure and Launch GUI Frontend
Requires Node.js (v18+) and npm:
```bash
cd crowd_simulation_gui
npm install
npm run dev
```
