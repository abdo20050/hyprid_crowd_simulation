#!/usr/bin/env python3
"""
Benchmark script for the crowd simulation backend.
Measures step time at varying agent counts.
Can run locally or on IBEX GPU nodes.
"""
import sys
import os
import time
import json
import numpy as np
import torch
torch.backends.cudnn.enabled = False

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from crowd_synthesis.simulator import CrowdSimulator
from crowd_synthesis.agents.env_diff_agent import EnvDiffAgent
from crowd_synthesis.agents.cedrl_agent import CEDRLAgent

def get_device_info():
    """Detect hardware and return device string + info."""
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return device, f"{gpu_name} ({gpu_mem:.1f} GB)"
    else:
        device = "cpu"
        import platform
        cpu_info = platform.processor() or "Unknown CPU"
        return device, f"CPU: {cpu_info}"

def run_benchmark(agent_counts=[40, 100, 200, 400, 1000, 2500, 5000], warmup_steps=5, bench_steps=10):
    """Run benchmark at different agent counts and return results."""
    device, hw_info = get_device_info()
    print(f"Hardware: {hw_info}")
    print(f"PyTorch device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
    print("-" * 60)
    
    results = {
        "hardware": hw_info,
        "device": device,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "benchmarks": []
    }
    
    for target_agents in agent_counts:
        num_fillers = int(target_agents * 0.85)
        num_anomalies = target_agents - num_fillers
        
        # Create fresh simulator
        sim = CrowdSimulator(width=30.0, height=30.0, dt=0.1, device=device, mode='corridor')
        
        # Manually populate to get exact agent count
        agent_id = 0
        group_id = 1
        for i in range(num_fillers):
            spawn_pos = np.array([np.random.uniform(2.0, 25.0), np.random.uniform(11.0, 19.0)], dtype=np.float32)
            goal_pos = np.array([27.0, np.random.uniform(11.0, 19.0)], dtype=np.float32)
            agent = EnvDiffAgent(agent_id, spawn_pos, goal_pos)
            if i % 3 == 0:
                agent.group_id = group_id
            elif i % 3 == 1:
                agent.group_id = group_id
            else:
                group_id += 1
            sim.rvo_gpu_solver.add_agent(agent.id, agent.pos, agent.radius, agent.target_speed, agent.vel)
            rvo_idx = sim.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
            agent.rvo_id = rvo_idx
            sim.agents.append(agent)
            agent_id += 1
        
        for i in range(num_anomalies):
            spawn_pos = np.array([np.random.uniform(15.0, 25.0), np.random.uniform(11.0, 19.0)], dtype=np.float32)
            goal_pos = np.array([3.0, 15.0], dtype=np.float32)
            agent = CEDRLAgent(agent_id, spawn_pos, goal_pos, w_comp=0.8)
            sim.rvo_gpu_solver.add_agent(agent.id, agent.pos, agent.radius, agent.target_speed, agent.vel)
            rvo_idx = sim.rvo_solver.add_agent(agent.pos, agent.radius, agent.target_speed, agent.vel)
            agent.rvo_id = rvo_idx
            sim.agents.append(agent)
            agent_id += 1
        
        actual_count = len(sim.agents)
        print(f"\nBenchmarking {actual_count} agents...")
        
        # Warmup
        for _ in range(warmup_steps):
            sim.step()
        
        # Detailed profiling breakdown for target_agents
        if device == "cuda":
            torch.cuda.synchronize()
        
        # Profile single step breakdown
        t0 = time.perf_counter()
        sim.step()
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        
        print(f"  [Breakdown for {target_agents} agents] total step time: {(t1-t0)*1000:.2f} ms")
        
        # Benchmark loop
        times = []
        for _ in range(bench_steps):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            sim.step()
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            times.append(elapsed * 1000)  # ms
        
        avg_ms = np.mean(times)
        min_ms = np.min(times)
        max_ms = np.max(times)
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0
        
        print(f"  Avg: {avg_ms:.1f}ms | Min: {min_ms:.1f}ms | Max: {max_ms:.1f}ms | FPS: {fps:.1f}")
        
        results["benchmarks"].append({
            "agents": actual_count,
            "avg_ms": round(avg_ms, 1),
            "min_ms": round(min_ms, 1),
            "max_ms": round(max_ms, 1),
            "fps": round(fps, 1)
        })
        
        # Clean up GPU memory
        del sim
        if device == "cuda":
            torch.cuda.empty_cache()
    
    return results

if __name__ == "__main__":
    print("=" * 60)
    print("Crowd Simulation Performance Benchmark")
    print("=" * 60)
    
    results = run_benchmark(
        agent_counts=[40, 100, 200, 400, 1000, 2500, 5000],
        warmup_steps=5,
        bench_steps=10
    )
    
    # Save results
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'=' * 60}")
    print(f"Results saved to {output_path}")
    print(f"{'=' * 60}")
