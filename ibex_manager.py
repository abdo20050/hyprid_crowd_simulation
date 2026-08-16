import os
import sys
import json
import time
import socket
import select
import threading

class IbexManager:
    def __init__(self):
        self.status = "idle"  # idle, connecting, syncing, queued, running, failed, disconnected
        self.ssh_client = None
        self.tunnel = None
        self.job_id = None
        self.node_name = None
        self.gpu_type = "rtx2080ti"
        self.mem_gb = 16
        self.cpus = 4
        self.logs = []
        self.lock = threading.Lock()
        
        # Load config
        self.config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ibex_config.json")
        self.username = None
        self.password = None
        self.host = "glogin.ibex.kaust.edu.sa"
        
        self.load_config()

    def log(self, message):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{timestamp}] {message}"
        print(formatted)
        with self.lock:
            self.logs.append(formatted)
            if len(self.logs) > 500:
                self.logs.pop(0)

    def load_config(self):
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r") as f:
                    config = json.load(f)
                    self.username = config.get("username")
                    self.password = config.get("password")
                    self.host = config.get("host", "glogin.ibex.kaust.edu.sa")
                    self.gpu_type = config.get("default_gpu", "rtx2080ti")
                self.log("Configuration loaded successfully.")
            except Exception as e:
                self.log(f"Error loading ibex_config.json: {str(e)}")
        else:
            self.log("ibex_config.json not found. Place it in the root directory with credentials.")

    def set_config(self, username, password, host="glogin.ibex.kaust.edu.sa", gpu_type="rtx2080ti", mem_gb=16, cpus=4):
        self.username = username
        self.password = password
        self.host = host
        self.gpu_type = gpu_type
        self.mem_gb = mem_gb
        self.cpus = cpus
        # Save to file
        try:
            with open(self.config_path, "w") as f:
                json.dump({
                    "username": username,
                    "password": password,
                    "host": host,
                    "default_gpu": gpu_type,
                    "mem_gb": mem_gb,
                    "cpus": cpus
                }, f, indent=2)
            self.log("Configuration updated and saved locally.")
        except Exception as e:
            self.log(f"Failed to save ibex_config.json: {str(e)}")

    def connect(self):
        if not self.username or not self.password:
            self.status = "failed"
            self.log("Cannot connect: credentials not set.")
            return False

        self.status = "connecting"
        self.log(f"Connecting to IBEX gateway {self.host} as {self.username}...")
        try:
            import paramiko
            self.ssh_client = paramiko.SSHClient()
            self.ssh_client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            self.ssh_client.connect(
                hostname=self.host,
                username=self.username,
                password=self.password,
                timeout=15
            )
            self.log("Successfully connected to IBEX login node.")
            return True
        except Exception as e:
            self.status = "failed"
            self.log(f"SSH Connection failed: {str(e)}")
            self.ssh_client = None
            return False

    def sync_code(self):
        if not self.ssh_client:
            self.log("Sync failed: SSH not connected.")
            return False

        self.status = "syncing"
        self.log("Synchronizing local codebase to remote IBEX storage...")
        try:
            sftp = self.ssh_client.open_sftp()
            remote_dir = f"/home/{self.username}/ibex_crowd_sim"
            
            # Create remote directory if not exists
            try:
                sftp.stat(remote_dir)
            except IOError:
                self.log(f"Creating remote folder {remote_dir}...")
                sftp.mkdir(remote_dir)
                
            local_root = os.path.dirname(os.path.abspath(__file__))
            
            # Directories to sync
            dirs_to_sync = ["crowd_synthesis"]
            files_to_sync = ["backend_server.py", "setup_and_run.sh", "verify_simulation.py", "ibex_manager.py"]
            
            # Upload individual files
            for fname in files_to_sync:
                local_path = os.path.join(local_root, fname)
                remote_path = f"{remote_dir}/{fname}"
                if os.path.exists(local_path):
                    self.log(f"Uploading {fname}...")
                    sftp.put(local_path, remote_path)
                    
            # Upload directories recursively
            for dname in dirs_to_sync:
                local_dir = os.path.join(local_root, dname)
                remote_dpath = f"{remote_dir}/{dname}"
                
                try:
                    sftp.stat(remote_dpath)
                except IOError:
                    sftp.mkdir(remote_dpath)
                    
                for root, dirs, files in os.walk(local_dir):
                    # Compute relative path from local_dir
                    rel_dir = os.path.relpath(root, local_dir)
                    if rel_dir == ".":
                        current_remote_dir = remote_dpath
                    else:
                        current_remote_dir = f"{remote_dpath}/{rel_dir.replace(os.sep, '/')}"
                        try:
                            sftp.stat(current_remote_dir)
                        except IOError:
                            sftp.mkdir(current_remote_dir)
                            
                    for fname in files:
                        if fname.endswith(('.py', '.pyc', '.so')) and "__pycache__" not in root:
                            l_file = os.path.join(root, fname)
                            r_file = f"{current_remote_dir}/{fname}"
                            sftp.put(l_file, r_file)
                            
            sftp.close()
            self.log("Code base synchronization complete.")
            return True
        except Exception as e:
            self.status = "failed"
            self.log(f"Code sync failed: {str(e)}")
            return False

    def check_remote_setup(self):
        self.log("Verifying remote environment and RVO2 bindings on IBEX...")
        # Check if conda crowd_sim has rvo2 installed
        cmd = "source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source /home/abdulna/miniconda3/etc/profile.d/conda.sh 2>/dev/null; conda activate crowd_sim && python -c 'import rvo2' 2>/dev/null && echo 'OK' || echo 'SETUP_NEEDED'"
        stdin, stdout, stderr = self.ssh_client.exec_command(cmd)
        res = stdout.read().decode('utf-8').strip()
        
        if "OK" in res:
            self.log("Remote crowd_sim environment and RVO2 bindings verified successfully.")
            return True
        else:
            self.log("Remote environment setup or RVO2 bindings are missing. Submitting an environment builder job...")
            return self.run_remote_setup_job()

    def run_remote_setup_job(self):
        remote_dir = f"/home/{self.username}/ibex_crowd_sim"
        
        # Build SLURM setup script
        slurm_content = f"""#!/bin/bash
#SBATCH --job-name=crowd_sim_setup
#SBATCH --output={remote_dir}/setup_%j.log
#SBATCH --error={remote_dir}/setup_%j.err
#SBATCH --time=00:35:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

module load cmake
module load gcc

# Initialize conda
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source /home/abdulna/miniconda3/etc/profile.d/conda.sh 2>/dev/null

conda env list | grep -q "^crowd_sim " || conda create -n crowd_sim python=3.10 -y
conda activate crowd_sim

pip install --upgrade pip setuptools wheel Cython

# Clone Python RVO2 submodule if missing
[ -d {remote_dir}/Python-RVO2 ] || git clone https://github.com/sybrenstuvel/Python-RVO2.git {remote_dir}/Python-RVO2

# Compile Python RVO2 bindings
cd {remote_dir}/Python-RVO2
python setup.py build
python setup.py install
cd {remote_dir}

# Install packages with locked versions to prevent conflict overrides
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy networkx matplotlib pandas opencv-python Pillow
pip install diffusers transformers accelerate ftfy tensorboard uvicorn fastapi pydantic stable-baselines3 gymnasium \"torch==2.5.1\" \"torchvision==0.20.1\" \"torchaudio==2.5.1\"
"""
        sftp = self.ssh_client.open_sftp()
        setup_script_path = f"{remote_dir}/ibex_setup.slurm"
        with sftp.file(setup_script_path, "w") as f:
            f.write(slurm_content)
        sftp.close()
        
        # Submit SLURM setup job
        stdin, stdout, stderr = self.ssh_client.exec_command(f"sbatch {setup_script_path}")
        submit_res = stdout.read().decode('utf-8').strip()
        self.log(f"Setup SLURM submission: {submit_res}")
        
        if "Submitted batch job" not in submit_res:
            self.log(f"Failed to submit remote setup job: {submit_res}")
            return False
            
        setup_job_id = submit_res.split()[-1]
        self.log(f"Waiting for environment compilation job {setup_job_id} to finish (this might take 2-4 minutes)...")
        
        # Wait loop for setup completion with active log streaming
        last_line_count = 0
        while True:
            if not self.ssh_client:
                self.log("Setup aborted: SSH connection closed.")
                return False
                
            # Query queue status
            stdin, stdout, stderr = self.ssh_client.exec_command(f"squeue -j {setup_job_id} -h")
            q_res = stdout.read().decode('utf-8').strip()
            
            # Fetch setup logs output incrementally
            log_cmd = f"tail -n +{last_line_count + 1} {remote_dir}/setup_{setup_job_id}.log 2>/dev/null"
            l_stdin, l_stdout, l_stderr = self.ssh_client.exec_command(log_cmd)
            new_lines = l_stdout.read().decode('utf-8').splitlines()
            for line in new_lines:
                line_str = line.strip()
                if line_str:
                    # Clean up carriage returns (pip/conda progress bars)
                    if '\r' in line:
                        line_str = line_str.split('\r')[-1].strip()
                    if line_str:
                        self.log(f"[IBEX Setup] {line_str}")
                    last_line_count += 1
            
            if not q_res:
                break  # Job is done!
            time.sleep(10)
            
        if not self.ssh_client:
            self.log("Setup verification aborted: SSH connection closed.")
            return False
            
        self.log("Remote setup job finished. Verifying environment again...")
        stdin, stdout, stderr = self.ssh_client.exec_command(f"source ~/miniconda3/etc/profile.d/conda.sh || source /home/abdulna/miniconda3/etc/profile.d/conda.sh; conda activate crowd_sim && python -c 'import rvo2' && echo 'OK'")
        res = stdout.read().decode('utf-8').strip()
        if "OK" in res:
            self.log("Remote setup completed and verified.")
            return True
        else:
            self.log("Setup completed but RVO2 bindings are still failing. Check remote setup log on IBEX.")
            return False


    def submit_backend_job(self):
        if not self.ssh_client:
            return False
            
        self.status = "queued"
        remote_dir = f"/home/{self.username}/ibex_crowd_sim"
        self.log(f"Preparing SLURM script for crowd simulator backend (GPU constraint: {self.gpu_type})...")
        constraint_line = f"#SBATCH --constraint={self.gpu_type}" if self.gpu_type != "auto" else ""
        
        slurm_content = f"""#!/bin/bash
#SBATCH --job-name=crowd_sim_backend
#SBATCH --output={remote_dir}/backend_%j.log
#SBATCH --error={remote_dir}/backend_%j.err
#SBATCH --gpus=1
{constraint_line}
#SBATCH --cpus-per-task={self.cpus}
#SBATCH --mem={self.mem_gb}G
#SBATCH --time=03:00:00

# Load environment
module load cuda/12.1
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source /home/abdulna/miniconda3/etc/profile.d/conda.sh 2>/dev/null
conda activate crowd_sim

# Navigate to code dir and start backend
cd {remote_dir}
python backend_server.py
"""
        try:
            sftp = self.ssh_client.open_sftp()
            job_script_path = f"{remote_dir}/ibex_backend.slurm"
            with sftp.file(job_script_path, "w") as f:
                f.write(slurm_content)
            sftp.close()
            
            # Submit job
            stdin, stdout, stderr = self.ssh_client.exec_command(f"sbatch {job_script_path}")
            submit_res = stdout.read().decode('utf-8').strip()
            self.log(f"SLURM Job submission: {submit_res}")
            
            if "Submitted batch job" not in submit_res:
                self.status = "failed"
                self.log(f"Failed to submit SLURM job: {submit_res}")
                return False
                
            self.job_id = submit_res.split()[-1]
            self.log(f"SLURM Job ID is {self.job_id}. Monitoring job status...")
            return True
        except Exception as e:
            self.status = "failed"
            self.log(f"Failed to submit backend job: {str(e)}")
            return False

    def monitor_job(self):
        if not self.job_id:
            return False
            
        self.log("Waiting for SLURM allocation to transition to RUNNING...")
        max_attempts = 60
        attempts = 0
        
        while attempts < max_attempts and self.status == "queued":
            try:
                # Poll job info
                cmd = f"squeue -j {self.job_id} -o '%T %N' -h"
                stdin, stdout, stderr = self.ssh_client.exec_command(cmd)
                output = stdout.read().decode('utf-8').strip()
                
                if not output:
                    # Job finished or was cancelled
                    self.status = "failed"
                    self.log("SLURM job disappeared from queue.")
                    return False
                    
                parts = output.split()
                state = parts[0]
                node = parts[1] if len(parts) > 1 else None
                
                self.log(f"Job status: {state} | Allocated node: {node}")
                
                if state == "RUNNING" and node and node != "(null)" and not node.startswith("N/A"):
                    self.node_name = node
                    self.status = "running"
                    self.log(f"Simulation is running on compute node: {self.node_name}")
                    return True
                elif state in ["CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL"]:
                    self.status = "failed"
                    self.log(f"SLURM job failed with status: {state}")
                    return False
                    
            except Exception as e:
                self.log(f"Error querying job queue: {str(e)}")
                
            attempts += 1
            time.sleep(4)
            
        if self.status == "queued":
            self.status = "failed"
            self.log("Timeout waiting for SLURM job to start running.")
            self.cancel_job()
            return False

    def start_tunnel(self):
        if not self.node_name:
            return False
            
        self.log(f"Establishing secure port forwarding: localhost:8500 -> {self.node_name}:8000 via IBEX gateway...")
        try:
            transport = self.ssh_client.get_transport()
            self.tunnel = ForwardServer(8500, self.node_name, 8000, transport)
            self.tunnel.start()
            
            # Wait for backend server to start responding on port 8500
            self.log("Verifying remote FastAPI service responsiveness...")
            success = False
            for _ in range(15):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(2)
                try:
                    s.connect(('127.0.0.1', 8500))
                    s.close()
                    success = True
                    break
                except Exception:
                    time.sleep(2)
            
            if success:
                self.status = "running"
                self.log("Tunnel connected! Remote backend is fully responsive at http://localhost:8500")
                return True
            else:
                self.status = "failed"
                self.log("FastAPI backend failed to respond on forwarded port.")
                self.stop_tunnel()
                self.cancel_job()
                return False
                
        except Exception as e:
            self.status = "failed"
            self.log(f"Failed to start port tunnel: {str(e)}")
            self.cancel_job()
            return False

    def start_ibex_backend(self):
        def _run():
            try:
                if not self.connect():
                    return
                if not self.sync_code():
                    return
                if not self.check_remote_setup():
                    return
                if not self.submit_backend_job():
                    return
                if not self.monitor_job():
                    return
                if not self.start_tunnel():
                    return
            except Exception as e:
                self.status = "failed"
                self.log(f"Exception during IBEX startup: {str(e)}")
                self.cleanup()
                
        threading.Thread(target=_run).start()

    def cancel_job(self):
        if self.ssh_client and self.job_id:
            self.log(f"Cancelling SLURM job {self.job_id} on IBEX...")
            self.ssh_client.exec_command(f"scancel {self.job_id}")
            self.job_id = None

    def stop_tunnel(self):
        if self.tunnel:
            self.log("Stopping SSH port forwarding tunnel...")
            self.tunnel.stop()
            self.tunnel = None

    def cleanup(self):
        self.status = "disconnected"
        self.stop_tunnel()
        self.cancel_job()
        if self.ssh_client:
            self.log("Closing SSH gateway connection...")
            self.ssh_client.close()
            self.ssh_client = None
        self.log("IBEX backend cleanup finished.")

class ForwardServer(threading.Thread):
    def __init__(self, local_port, remote_host, remote_port, transport):
        super().__init__()
        self.local_port = local_port
        self.remote_host = remote_host
        self.remote_port = remote_port
        self.transport = transport
        self.running = True
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(('127.0.0.1', local_port))
        self.server.listen(5)
        self.daemon = True

    def run(self):
        self.server.settimeout(1.0)
        while self.running:
            try:
                client_sock, client_addr = self.server.accept()
            except socket.timeout:
                continue
            except Exception:
                break
            
            try:
                chan = self.transport.open_channel(
                    'direct-tcpip',
                    (self.remote_host, self.remote_port),
                    client_addr
                )
            except Exception:
                client_sock.close()
                continue
            
            if chan is None:
                client_sock.close()
                continue
                
            t = threading.Thread(target=self.forward_data, args=(client_sock, chan))
            t.daemon = True
            t.start()

    def forward_data(self, client_sock, chan):
        chan.settimeout(1.0)
        client_sock.settimeout(1.0)
        while self.running:
            try:
                r, w, x = select.select([client_sock, chan], [], [], 1.0)
            except Exception:
                break
            if client_sock in r:
                try:
                    data = client_sock.recv(4096)
                    if not data:
                        break
                    chan.sendall(data)
                except Exception:
                    break
            if chan in r:
                try:
                    data = chan.recv(4096)
                    if not data:
                        break
                    client_sock.sendall(data)
                except Exception:
                    break
        client_sock.close()
        chan.close()

    def stop(self):
        self.running = False
        self.server.close()
