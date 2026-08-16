#!/bin/bash

# ==============================================================================
# Hybrid Crowd Simulation Framework - Setup & Run Automation Script
# Target Platforms: Linux or WSL (Windows Subsystem for Linux)
# ==============================================================================

# Exit immediately if a command exits with a non-zero status
set -e

# Configuration
CONDA_ENV_NAME="crowd_sim"
PYTHON_VERSION="3.10"
WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ANSI Color codes for prettier output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

# 1. Enforce Linux / WSL check
check_os() {
    log_info "Verifying host operating system..."
    OS_TYPE="$(uname -s)"
    if [ "$OS_TYPE" != "Linux" ]; then
        log_error "This script is designed to run exclusively on Linux or WSL (Windows Subsystem for Linux)."
        log_error "Detected OS: $OS_TYPE"
        exit 1
    fi

    # Check for WSL specifically
    if grep -qE "(Microsoft|microsoft)" /proc/version 2>/dev/null; then
        log_info "Host system identified as: Windows Subsystem for Linux (WSL)"
    else
        log_info "Host system identified as: Native Linux"
    fi
}

# 2. Check for Miniconda / Anaconda
check_conda() {
    if ! command -v conda &> /dev/null; then
        log_error "Conda could not be found."
        log_error "Please install Miniconda/Anaconda and initialize it (run 'conda init')."
        log_error "Refer to the README.md or build_specification.md for installation details."
        exit 1
    fi
}

# 3. Setup phase
setup_project() {
    log_step "Starting Project Setup..."

    # Install System Dependencies
    log_info "Checking/Installing system dependencies (may prompt for sudo password)..."
    sudo apt update
    sudo apt install -y build-essential cmake git curl python3-dev python3-pip \
                        libgl1 libglib2.0-0 libpng-dev libjpeg-dev \
                        libvulkan-dev libglfw3-dev

    # Clone External Repositories if not present
    log_info "Configuring sub-repositories..."
    
    # Create repos if they don't exist
    if [ ! -d "$WORKSPACE_DIR/EnvSocial-Diff" ]; then
        log_info "Cloning EnvSocial-Diff repository..."
        git clone https://github.com/zqyq/EnvSocial-Diff.git "$WORKSPACE_DIR/EnvSocial-Diff"
    else
        log_info "EnvSocial-Diff already exists, skipping clone."
    fi

    if [ ! -d "$WORKSPACE_DIR/habicrowd-lab" ]; then
        log_info "Cloning HabiCrowd-lab repository..."
        git clone https://github.com/habicrowd/habitat-lab.git "$WORKSPACE_DIR/habicrowd-lab"
    else
        log_info "habicrowd-lab already exists, skipping clone."
    fi

    if [ ! -d "$WORKSPACE_DIR/CEDRL" ]; then
        log_info "Cloning CEDRL repository..."
        git clone https://github.com/veupnea/CEDRL.git "$WORKSPACE_DIR/CEDRL"
    else
        log_info "CEDRL already exists, skipping clone."
    fi

    if [ ! -d "$WORKSPACE_DIR/Python-RVO2" ]; then
        log_info "Cloning Python-RVO2 repository..."
        git clone https://github.com/sybrenstuvel/Python-RVO2.git "$WORKSPACE_DIR/Python-RVO2"
    else
        log_info "Python-RVO2 already exists, skipping clone."
    fi

    # Conda Environment Setup
    check_conda
    if conda env list | grep -q "^$CONDA_ENV_NAME "; then
        log_info "Conda environment '$CONDA_ENV_NAME' already exists. Updating packages..."
    else
        log_info "Creating Conda environment '$CONDA_ENV_NAME' with Python $PYTHON_VERSION..."
        conda create -n "$CONDA_ENV_NAME" python="$PYTHON_VERSION" -y
    fi

    # Upgrade pip and build tools
    log_info "Upgrading pip, setuptools, wheel, and Cython..."
    conda run -n "$CONDA_ENV_NAME" pip install --upgrade pip setuptools wheel Cython

    # Compile Python-RVO2
    log_info "Compiling and installing Python-RVO2 bindings..."
    cd "$WORKSPACE_DIR/Python-RVO2"
    conda run -n "$CONDA_ENV_NAME" python setup.py build
    conda run -n "$CONDA_ENV_NAME" python setup.py install
    cd "$WORKSPACE_DIR"

    # Install Python Requirements
    log_info "Installing deep learning and scientific libraries..."
    # PyTorch with CUDA 12.1 support
    conda run -n "$CONDA_ENV_NAME" pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    # Core scientific requirements
    conda run -n "$CONDA_ENV_NAME" pip install numpy scipy networkx matplotlib pandas pyarrow opencv-python Pillow
    # Generative, Diffusion, and RL backbones
    conda run -n "$CONDA_ENV_NAME" pip install diffusers transformers accelerate ftfy tensorboard uvicorn fastapi pydantic stable-baselines3 gymnasium

    # Frontend GUI dependencies setup
    if command -v npm &> /dev/null; then
        log_info "Installing GUI frontend dependencies..."
        cd "$WORKSPACE_DIR/crowd_simulation_gui"
        npm install
        cd "$WORKSPACE_DIR"
    else
        log_warn "npm / Node.js not found in path. Frontend GUI dependencies were not installed."
        log_warn "To run the GUI, please install Node.js (v18+) and npm, then run: cd crowd_simulation_gui && npm install"
    fi

    log_step "Project setup completed successfully!"
}

# 4. Verify phase
verify_project() {
    log_step "Verifying Simulation Health Check..."
    check_conda
    conda run -n "$CONDA_ENV_NAME" python "$WORKSPACE_DIR/verify_simulation.py"
}

# 4b. Export 3D Data phase
export_3d_data() {
    log_step "Running 3D Scene Trajectory Data Exporter..."
    check_conda
    shift || true
    conda run --no-capture-output -n "$CONDA_ENV_NAME" python "$WORKSPACE_DIR/export_3d_simulation.py" "$@"
}

# 5. Run backend phase
run_backend() {
    log_step "Starting backend simulation server..."
    check_conda
    # Run uvicorn without capturing stdout buffering so we see logs in real-time
    conda run --no-capture-output -n "$CONDA_ENV_NAME" python "$WORKSPACE_DIR/backend_server.py"
}

# 6. Run frontend phase
run_frontend() {
    log_step "Starting frontend GUI..."
    if ! command -v npm &> /dev/null; then
        log_error "npm / Node.js is required to run the frontend GUI but was not found."
        log_error "Please install Node.js and npm first."
        exit 1
    fi
    cd "$WORKSPACE_DIR/crowd_simulation_gui"
    npm run dev
}

# 7. Docker Build phase
docker_build() {
    log_step "Building Docker images for frontend and backend..."
    if ! command -v docker &> /dev/null; then
        log_error "docker command not found. Please install Docker first."
        exit 1
    fi
    docker compose build
}

# 8. Docker Up phase
docker_up() {
    log_step "Starting frontend and backend in Docker containers..."
    if ! command -v docker &> /dev/null; then
        log_error "docker command not found. Please install Docker first."
        exit 1
    fi
    docker compose up -d
    log_info "Containers started successfully!"
    log_info "Frontend (GUI): http://localhost:5173"
    log_info "Backend (API):   http://localhost:8000"
    log_info "Use 'docker compose logs -f' to view runtime logs."
}

# 9. Docker Down phase
docker_down() {
    log_step "Stopping Docker containers..."
    if ! command -v docker &> /dev/null; then
        log_error "docker command not found. Please install Docker first."
        exit 1
    fi
    docker compose down
    log_info "Containers stopped."
}

# Print Script Usage Help
show_help() {
    echo "Usage: ./setup_and_run.sh [OPTION]"
    echo ""
    echo "Options:"
    echo "  --setup         Initialize environment, clone submodules, compile RVO2, install dependencies"
    echo "  --verify        Run the validation script and health-check"
    echo "  --export-3d     Run simulation & export 3D trajectory data (JSON & CSV)"
    echo "  --run-backend   Start the FastAPI simulation backend server"
    echo "  --run-frontend  Start the React-Vite web GUI locally"
    echo "  --docker-build  Build Docker images for both frontend and backend"
    echo "  --docker-up     Run the application stack in detached Docker containers"
    echo "  --docker-down   Stop and clean up running Docker containers"
    echo "  --help          Display this help text"
    echo ""
}

# Main routing logic
main() {
    check_os

    if [ $# -eq 0 ]; then
        show_help
        exit 0
    fi

    case "$1" in
        --setup)
            setup_project
            ;;
        --verify)
            verify_project
            ;;
        --export-3d)
            export_3d_data "$@"
            ;;
        --run-backend)
            run_backend
            ;;
        --run-frontend)
            run_frontend
            ;;
        --docker-build)
            docker_build
            ;;
        --docker-up)
            docker_up
            ;;
        --docker-down)
            docker_down
            ;;
        --help)
            show_help
            ;;
        *)
            log_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
}

main "$@"
