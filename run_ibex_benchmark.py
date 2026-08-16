#!/usr/bin/env python3
"""
Submit benchmark to IBEX, wait for completion, and fetch results.
"""
import json
import os
import sys
import time

def main():
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ibex_config.json")
    with open(config_path) as f:
        config = json.load(f)
    
    username = config["username"]
    password = config["password"]
    host = config.get("host", "glogin.ibex.kaust.edu.sa")
    
    try:
        import paramiko
    except ImportError:
        print("Installing paramiko...")
        os.system(f"{sys.executable} -m pip install paramiko")
        import paramiko
    
    remote_dir = f"/home/{username}/ibex_crowd_sim"
    local_root = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Connect
    print(f"Connecting to {host}...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(hostname=host, username=username, password=password, timeout=15)
    print("Connected!")
    
    # 2. Sync benchmark script and code
    print("Syncing code to IBEX...")
    sftp = ssh.open_sftp()
    
    try:
        sftp.stat(remote_dir)
    except IOError:
        sftp.mkdir(remote_dir)
    
    # Upload key files
    files_to_sync = ["benchmark.py", "ibex_benchmark.slurm", "backend_server.py", "ibex_manager.py"]
    for fname in files_to_sync:
        local_path = os.path.join(local_root, fname)
        if os.path.exists(local_path):
            print(f"  Uploading {fname}...")
            sftp.put(local_path, f"{remote_dir}/{fname}")
    
    # Upload crowd_synthesis directory recursively
    cs_dir = os.path.join(local_root, "crowd_synthesis")
    remote_cs = f"{remote_dir}/crowd_synthesis"
    try:
        sftp.stat(remote_cs)
    except IOError:
        sftp.mkdir(remote_cs)
    
    for root, dirs, files in os.walk(cs_dir):
        rel = os.path.relpath(root, cs_dir)
        if "__pycache__" in rel:
            continue
        remote_subdir = f"{remote_cs}/{rel.replace(os.sep, '/')}" if rel != "." else remote_cs
        try:
            sftp.stat(remote_subdir)
        except IOError:
            sftp.mkdir(remote_subdir)
        for fname in files:
            if fname.endswith(('.py', '.so')):
                sftp.put(os.path.join(root, fname), f"{remote_subdir}/{fname}")
    
    sftp.close()
    print("Code sync complete!")
    
    # 3. Submit SLURM job
    print("Submitting benchmark job to IBEX...")
    stdin, stdout, stderr = ssh.exec_command(f"sbatch {remote_dir}/ibex_benchmark.slurm")
    submit_res = stdout.read().decode('utf-8').strip()
    print(f"  {submit_res}")
    
    if "Submitted batch job" not in submit_res:
        print(f"FAILED: {submit_res}")
        print(f"STDERR: {stderr.read().decode('utf-8')}")
        ssh.close()
        return
    
    job_id = submit_res.split()[-1]
    print(f"Job ID: {job_id}")
    
    # 4. Wait for completion
    print("Waiting for job to complete...")
    while True:
        stdin, stdout, stderr = ssh.exec_command(f"squeue -j {job_id} -h")
        q_res = stdout.read().decode('utf-8').strip()
        
        if not q_res:
            print("Job finished!")
            break
        
        parts = q_res.split()
        state = parts[4] if len(parts) > 4 else parts[0]
        print(f"  Status: {state}", end="\r")
        time.sleep(5)
    
    # 5. Fetch results
    print("\nFetching results...")
    
    # Print job log
    stdin, stdout, stderr = ssh.exec_command(f"cat {remote_dir}/benchmark_{job_id}.log")
    log_content = stdout.read().decode('utf-8')
    print("\n--- IBEX Job Output ---")
    print(log_content)
    print("--- End ---\n")
    
    # Fetch benchmark_results.json
    sftp = ssh.open_sftp()
    remote_results = f"{remote_dir}/benchmark_results.json"
    local_results = os.path.join(local_root, "benchmark_results_ibex.json")
    try:
        sftp.get(remote_results, local_results)
        print(f"Results saved to {local_results}")
        
        with open(local_results) as f:
            results = json.load(f)
        print(f"\nHardware: {results['hardware']}")
        print(f"Device: {results['device']}")
        for b in results['benchmarks']:
            print(f"  {b['agents']} agents: {b['avg_ms']}ms avg, {b['fps']} FPS")
    except Exception as e:
        print(f"Could not fetch results file: {e}")
        # Print error log
        stdin, stdout, stderr = ssh.exec_command(f"cat {remote_dir}/benchmark_{job_id}.err")
        err_content = stdout.read().decode('utf-8')
        if err_content.strip():
            print("\n--- Error Log ---")
            print(err_content)
    
    sftp.close()
    ssh.close()

if __name__ == "__main__":
    main()
