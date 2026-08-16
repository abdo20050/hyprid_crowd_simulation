import os
import sys
import time
import argparse
import json
import torch

# Ensure project root is in sys.path
WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, WORKSPACE_DIR)

from crowd_exporter import CrowdDataBuffer
from crowd_synthesis.simulator import CrowdSimulator

def run_3d_export_simulation(
    mode: str = "corridor",
    fillers: int = 15,
    anomalies: int = 3,
    steps: int = 200,
    start_step: int = 0,
    output_dir: str = WORKSPACE_DIR
):
    """
    Executes a headless simulation run and exports 3D-ready trajectory keyframes (JSON & CSV).
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[3D EXPORT] Initializing simulation | Mode: {mode.upper()} | Agents: {fillers + anomalies} ({fillers} fillers, {anomalies} anomalies) | Device: {device.upper()}")
    
    sim = CrowdSimulator(width=30.0, height=30.0, dt=0.1, device=device, mode=mode)
    sim.populate_scene(num_fillers=fillers, num_anomalies=anomalies)
    
    buffer = CrowdDataBuffer()
    end_step = start_step + steps
    
    print(f"[3D EXPORT] Configured recording range: Step {start_step} → Step {end_step} ({steps} steps window)")
    
    start_time = time.time()
    
    for step_idx in range(1, end_step + 1):
        # Auto start recording at start_step
        if sim.step_count == start_step and not buffer.is_recording:
            buffer.start_recording(current_step=sim.step_count)
            print(f"[3D EXPORT] Started recording at step {sim.step_count}...")
            
        sim.step()
        
        # Record step data if recording is active
        if buffer.is_recording:
            # Build basic mock abnormal_states & reactions map for standalone CLI run
            ab_states = {a.id: (0, 0.0) for a in sim.agents}
            agent_reactions = {a.id: "normal" for a in sim.agents}
            buffer.record_step(
                step=sim.step_count,
                sim_time=sim.global_time,
                agents=sim.agents,
                abnormal_states=ab_states,
                agent_reactions=agent_reactions
            )
            
        # Auto stop recording at end_step
        if sim.step_count >= end_step and buffer.is_recording:
            buffer.stop_recording()
            print(f"[3D EXPORT] Stopped recording at step {sim.step_count}.")
            break

    elapsed = time.time() - start_time
    stats = buffer.get_status()
    
    # Save outputs
    json_path = os.path.join(output_dir, "crowd_3d_keyframes.json")
    csv_path = os.path.join(output_dir, "crowd_3d_keyframes.csv")
    bin_path = os.path.join(output_dir, "crowd_3d_keyframes.bin")
    gz_path = os.path.join(output_dir, "crowd_3d_keyframes.json.gz")
    pq_path = os.path.join(output_dir, "crowd_3d_keyframes.parquet")
    
    json_str = buffer.to_3d_json_string(mode=mode, dt=sim.dt)
    with open(json_path, "w") as f:
        f.write(json_str)
        
    csv_str = buffer.to_3d_csv_string()
    with open(csv_path, "w") as f:
        f.write(csv_str)
        
    bin_bytes = buffer.to_3d_binary_bytes(mode=mode, dt=sim.dt)
    with open(bin_path, "wb") as f:
        f.write(bin_bytes)

    gz_bytes = buffer.to_3d_json_gz_bytes(mode=mode, dt=sim.dt)
    with open(gz_path, "wb") as f:
        f.write(gz_bytes)

    pq_bytes = buffer.to_3d_parquet_bytes()
    with open(pq_path, "wb") as f:
        f.write(pq_bytes)
        
    print("\n" + "=" * 65)
    print(" 3D CROWD SIMULATION DATA EXPORT COMPLETED ")
    print("=" * 65)
    print(f" Execution Time : {elapsed:.2f}s ({steps / elapsed:.1f} FPS)")
    print(f" Recorded Frames: {stats['recorded_frames']} frames")
    print(f" Recorded Agents: {stats['recorded_agents']} agents")
    print(f" 📦 3D Parquet   : {pq_path} ({len(pq_bytes)/1024:.1f} KB - {len(json_str)/len(pq_bytes):.1f}x smaller)")
    print(f" ⚡ 3D Binary    : {bin_path} ({len(bin_bytes)/1024:.1f} KB - {len(json_str)/len(bin_bytes):.1f}x smaller)")
    print(f" 📦 GZipped JSON : {gz_path} ({len(gz_bytes)/1024:.1f} KB - {len(json_str)/len(gz_bytes):.1f}x smaller)")
    print(f" 🎬 3D JSON      : {json_path} ({len(json_str)/1024:.1f} KB)")
    print(f" 📊 3D CSV       : {csv_path} ({len(csv_str)/1024:.1f} KB)")
    print("=" * 65 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Crowd Simulation Trajectories for 3D Scenes")
    parser.add_argument("--mode", type=str, default="corridor", choices=["corridor", "umrah"], help="Simulation environment mode")
    parser.add_argument("--fillers", type=int, default=15, help="Number of EnvSocial-Diff filler agents")
    parser.add_argument("--anomalies", type=int, default=3, help="Number of CEDRL anomaly agents")
    parser.add_argument("--steps", type=int, default=200, help="Number of steps/frames to record")
    parser.add_argument("--start-step", type=int, default=0, help="Start recording step n")
    parser.add_argument("--output-dir", type=str, default=WORKSPACE_DIR, help="Directory to save exported files")
    
    args = parser.parse_args()
    run_3d_export_simulation(
        mode=args.mode,
        fillers=args.fillers,
        anomalies=args.anomalies,
        steps=args.steps,
        start_step=args.start_step,
        output_dir=args.output_dir
    )
