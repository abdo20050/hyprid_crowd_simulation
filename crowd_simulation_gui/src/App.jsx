import React, { useState, useEffect, useRef } from 'react';
import './App.css';

const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || 'http://localhost:8000';

function App() {
  // Sim Configuration States
  const [width, setWidth] = useState(30.0);
  const [height, setHeight] = useState(30.0);
  const [simMode, setSimMode] = useState('corridor'); // 'corridor' or 'umrah'
  const [activeBrush, setActiveBrush] = useState(null); // 'abnormal' | 'waiting' | 'slow' | 'fast' | 'eraser' | null
  const [brushSize, setBrushSize] = useState(1.5); // meters
  const [isPainting, setIsPainting] = useState(false);
  const [zoneGrid, setZoneGrid] = useState(() => Array(30).fill(null).map(() => Array(30).fill(0)));
  const [emitterActive, setEmitterActive] = useState(true);
  const [spawnInterval, setSpawnInterval] = useState(4);
  const [spawnNumber, setSpawnNumber] = useState(1);
  const [stepsCount, setStepsCount] = useState(1);
  const [maxAgents, setMaxAgents] = useState(35);
  const [disturberRatio, setDisturberRatio] = useState(0.2);
  const [numInitialFillers, setNumInitialFillers] = useState(8);
  const [numInitialAnomalies, setNumInitialAnomalies] = useState(2);
  
  // Walking Group parameters
  const [groupingRatio, setGroupingRatio] = useState(0.3);
  const [groupSize, setGroupSize] = useState(3);
  const [cohesionStrength, setCohesionStrength] = useState(0.8);

  // Smart Agent Grouping parameters
  const [anomalyGroupingRatio, setAnomalyGroupingRatio] = useState(0.0);
  const [anomalyGroupSize, setAnomalyGroupSize] = useState(2);

  // Anomaly State Distribution Ratios
  const [weightNormal, setWeightNormal] = useState(0.2);
  const [weightSlowing, setWeightSlowing] = useState(0.2);
  const [weightOpposite, setWeightOpposite] = useState(0.2);
  const [weightStopped, setWeightStopped] = useState(0.2);
  const [weightCharge, setWeightCharge] = useState(0.2);
  const [weightTalking, setWeightTalking] = useState(0.2);

  // Anomaly Regions State
  const [isDrawingRegion, setIsDrawingRegion] = useState(false);
  const [dragStart, setDragStart] = useState(null); // { x, y }
  const [currentDragPos, setCurrentDragPos] = useState(null); // { x, y }
  const [anomalyRegions, setAnomalyRegions] = useState([]); // array of regions
  const [selectedRegionId, setSelectedRegionId] = useState(null);

  // Live simulation states
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentStep, setCurrentStep] = useState(0);
  const [simTime, setSimTime] = useState(0.0);
  const [collisions, setCollisions] = useState(0);
  const [metrics, setMetrics] = useState({ normal: 0, panicked: 0, annoyed: 0, fighting: 0, talking: 0 });
  const [agents, setAgents] = useState([]);
  
  // Historical metrics for charting (array of {step, panicked, annoyed, normal, fighting, talking})
  const [history, setHistory] = useState([]);

  // UI state variables
  const [cursorPos, setCursorPos] = useState({ x: 0, y: 0 });
  const [injectionCoords, setInjectionCoords] = useState(null);
  const [injectState, setInjectState] = useState(3); // Stopped Suddenly by default
  const [selectedAgent, setSelectedAgent] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);

  // IBEX Cluster States
  const [ibexEnabled, setIbexEnabled] = useState(false);
  const [ibexUsername, setIbexUsername] = useState('abdulna');
  const [ibexPassword, setIbexPassword] = useState('Bea@KAUST2520');
  const [ibexGpu, setIbexGpu] = useState('auto');
  const [ibexMem, setIbexMem] = useState(16);
  const [ibexCpus, setIbexCpus] = useState(4);
  const [ibexStatus, setIbexStatus] = useState('idle');
  const [ibexJobId, setIbexJobId] = useState(null);
  const [ibexNodeName, setIbexNodeName] = useState(null);
  const [ibexLogs, setIbexLogs] = useState([]);
  const [showLogs, setShowLogs] = useState(false);

  // 3D Scene Exporter states
  const [exportAutoSchedule, setExportAutoSchedule] = useState(false);
  const [exportStartStep, setExportStartStep] = useState(0);
  const [exportDuration, setExportDuration] = useState(200);
  const [exportBufferStats, setExportBufferStats] = useState({ is_recording: false, recorded_frames: 0, recorded_agents: 0 });
  const [selectedExportFormat, setSelectedExportFormat] = useState('parquet');

  const fetchExportStatus = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/export/status`);
      if (res.ok) {
        const data = await res.json();
        if (data.buffer) setExportBufferStats(data.buffer);
      }
    } catch (err) {}
  };

  const fetchExportConfig = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/export/config`);
      if (res.ok) {
        const data = await res.json();
        if (data.config) {
          setExportAutoSchedule(data.config.auto_schedule);
          setExportStartStep(data.config.start_step);
          setExportDuration(data.config.duration);
        }
      }
    } catch (err) {}
  };

  const handleUpdateExportConfig = async (auto, start, dur) => {
    try {
      await fetch(`${BACKEND_URL}/export/config`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ auto_schedule: auto, start_step: start, duration: dur })
      });
      setExportAutoSchedule(auto);
      setExportStartStep(start);
      setExportDuration(dur);
    } catch (err) {}
  };

  const handleToggleAutoSchedule = (checked) => {
    handleUpdateExportConfig(checked, exportStartStep, exportDuration);
  };

  const handleUpdateExportRange = (s, d) => {
    handleUpdateExportConfig(exportAutoSchedule, s, d);
  };

  const handleStartRecording = async () => {
    try {
      await fetch(`${BACKEND_URL}/export/start_recording`, { method: 'POST' });
      fetchExportStatus();
    } catch (err) {}
  };

  const handleStopRecording = async () => {
    try {
      await fetch(`${BACKEND_URL}/export/stop_recording`, { method: 'POST' });
      fetchExportStatus();
    } catch (err) {}
  };

  const handleDownloadSelectedFormat = () => {
    const formatEndpoints = {
      parquet: '/export/3d_parquet',
      npz: '/export/3d_npz',
      bin: '/export/3d_bin',
      json_gz: '/export/3d_json_gz',
      json: '/export/3d_json',
      csv: '/export/3d_csv',
    };
    const endpoint = formatEndpoints[selectedExportFormat] || '/export/3d_parquet';
    window.open(`${BACKEND_URL}${endpoint}`, '_blank');
  };

  useEffect(() => {
    fetchExportStatus();
    const timer = setInterval(fetchExportStatus, 2000);
    return () => clearInterval(timer);
  }, []);

  // Server Live Logs state & auto-scroll ref
  const [serverLogs, setServerLogs] = useState([]);
  const [showServerLogs, setShowServerLogs] = useState(true);
  const logConsoleRef = useRef(null);

  // Auto-scroll log console to bottom when new logs arrive
  useEffect(() => {
    if (logConsoleRef.current && showServerLogs) {
      logConsoleRef.current.scrollTop = logConsoleRef.current.scrollHeight;
    }
  }, [serverLogs, showServerLogs]);

  // Poll backend server logs every 1.5 seconds
  useEffect(() => {
    let timer;
    const fetchLogs = async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/logs?limit=150`);
        if (res.ok) {
          const data = await res.json();
          if (data.logs && Array.isArray(data.logs)) {
            setServerLogs(data.logs);
          }
        }
      } catch (err) {
        // silently ignore
      }
    };
    fetchLogs();
    timer = setInterval(fetchLogs, 1500);
    return () => clearInterval(timer);
  }, []);

  // Resource monitoring state
  const [resourceData, setResourceData] = useState(null);
  const [showResources, setShowResources] = useState(true);

  // Poll resource usage every 3 seconds
  useEffect(() => {
    const fetchResources = async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/resources`);
        if (res.ok) {
          const data = await res.json();
          setResourceData(data);
        }
      } catch (e) {
        // silently ignore - backend may not be running
      }
    };
    fetchResources();
    const timer = setInterval(fetchResources, 3000);
    return () => clearInterval(timer);
  }, []);

  // Poll IBEX status
  useEffect(() => {
    let timer;
    const fetchStatus = async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/ibex/status`);
        if (res.ok) {
          const data = await res.json();
          setIbexStatus(data.status);
          setIbexJobId(data.job_id);
          setIbexNodeName(data.node_name);
          setIbexLogs(data.logs || []);
          if (data.status === 'running') {
            setIbexEnabled(true);
          }
        }
      } catch (err) {
        console.error('Error fetching IBEX status:', err);
      }
    };

    timer = setInterval(fetchStatus, 3000);
    fetchStatus(); // initial fetch

    return () => clearInterval(timer);
  }, []);

  const startIbex = async () => {
    try {
      setIbexStatus('connecting');
      const res = await fetch(`${BACKEND_URL}/ibex/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          username: ibexUsername,
          password: ibexPassword,
          gpu: ibexGpu,
          mem_gb: ibexMem,
          cpus: ibexCpus
        })
      });
      if (!res.ok) {
        throw new Error('Failed to start IBEX backend');
      }
    } catch (err) {
      setIbexStatus('failed');
      setErrorMessage(err.message);
    }
  };

  const stopIbex = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/ibex/stop`, {
        method: 'POST'
      });
      if (res.ok) {
        setIbexEnabled(false);
        setIbexStatus('idle');
        setIbexJobId(null);
        setIbexNodeName(null);
      }
    } catch (err) {
      setErrorMessage(err.message);
    }
  };

  const canvasRef = useRef(null);
  const intervalRef = useRef(null);

  // Initialize simulation
  const initializeSim = async () => {
    try {
      setErrorMessage(null);
      const res = await fetch(`${BACKEND_URL}/initialize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          width,
          height,
          mode: simMode,
          emitter_active: emitterActive,
          spawn_interval: spawnInterval,
          spawn_number: spawnNumber,
          max_agents: maxAgents,
          disturber_ratio: disturberRatio,
          num_initial_fillers: numInitialFillers,
          num_initial_anomalies: numInitialAnomalies,
          grouping_ratio: groupingRatio,
          group_size: groupSize,
          cohesion_strength: cohesionStrength,
          anomaly_grouping_ratio: anomalyGroupingRatio,
          anomaly_group_size: anomalyGroupSize,
          weight_moving_normal: weightNormal,
          weight_slowing_down: weightSlowing,
          weight_going_opposite: weightOpposite,
          weight_stopped_suddenly: weightStopped,
          weight_aggressive_charge: weightCharge,
          weight_social_talking: weightTalking
        })
      });
      if (!res.ok) throw new Error("Failed to initialize backend simulation.");
      const data = await res.json();
      setHistory([]);
      setSelectedAgent(null);
      setInjectionCoords(null);
      await fetchStep();
    } catch (err) {
      setErrorMessage(err.message);
      setIsPlaying(false);
    }
  };

  // Step simulation
  const stepSim = async () => {
    try {
      // Auto-batch steps for IBEX HPC mode to maximize throughput over network tunnel
      const effectiveSteps = (ibexStatus === 'running' && stepsCount === 1) ? 3 : stepsCount;
      const res = await fetch(`${BACKEND_URL}/step`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          regions: anomalyRegions.map(r => ({
            x_min: r.x_min,
            y_min: r.y_min,
            x_max: r.x_max,
            y_max: r.y_max,
            weight_moving_normal: r.weight_moving_normal,
            weight_slowing_down: r.weight_slowing_down,
            weight_going_opposite: r.weight_going_opposite,
            weight_stopped_suddenly: r.weight_stopped_suddenly,
            weight_aggressive_charge: r.weight_aggressive_charge,
            weight_social_talking: r.weight_social_talking
          })),
          zone_grid: zoneGrid,
          steps_count: effectiveSteps
        })
      });
      if (!res.ok) throw new Error("Step request failed.");
      const data = await res.json();
      
      setCurrentStep(data.step || 0);
      setSimTime(data.time || 0);
      setCollisions(data.collisions || 0);
      setMetrics(data.metrics || { normal: 0, panicked: 0, annoyed: 0, fighting: 0, talking: 0 });
      setAgents(data.agents || []);

      // Append to chart history (keep last 80 steps)
      setHistory(prev => {
        const next = [...prev, {
          step: data.step || 0,
          panicked: data.metrics?.panicked || 0,
          annoyed: data.metrics?.annoyed || 0,
          normal: data.metrics?.normal || 0,
          fighting: data.metrics?.fighting || 0,
          talking: data.metrics?.talking || 0
        }];
        if (next.length > 80) next.shift();
        return next;
      });

      // Update selected agent details if currently active
      if (selectedAgent) {
        const updated = data.agents.find(a => a.id === selectedAgent.id);
        if (updated) setSelectedAgent(updated);
      }
    } catch (err) {
      setErrorMessage(err.message);
      setIsPlaying(false);
    }
  };

  // Inject agent
  const injectAnomaly = async () => {
    if (!injectionCoords) return;
    try {
      const res = await fetch(`${BACKEND_URL}/inject_agent`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          x: injectionCoords.x,
          y: injectionCoords.y,
          state_idx: injectState
        })
      });
      if (!res.ok) throw new Error("Injection failed.");
      setInjectionCoords(null);
      // Immediately step to sync position
      await stepSim();
    } catch (err) {
      setErrorMessage(err.message);
    }
  };

  const fetchStep = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/metrics`);
      const data = await res.json();
      if (data.active) {
        setCurrentStep(data.step);
        setSimTime(data.time);
        setCollisions(data.collisions);
        setMetrics({
          normal: data.normal_count,
          panicked: data.panicked_count,
          annoyed: data.annoyed_count,
          fighting: data.fighting_count,
          talking: data.talking_count
        });
      }
    } catch (err) {
      console.warn("Could not fetch initial stats.");
    }
  };

  // Initialize on mount and mode changes
  useEffect(() => {
    initializeSim();
    return () => clearInterval(intervalRef.current);
  }, [simMode]);

  // Simulator play/pause loop using recursive setTimeout to prevent request stacking
  useEffect(() => {
    let active = true;
    let timeoutId = null;

    const loop = async () => {
      if (!active) return;
      try {
        await stepSim();
      } catch (e) {
        console.warn('Step failed in play loop:', e);
      }
      if (active) {
        // Trigger next frame immediately upon response completion
        timeoutId = setTimeout(loop, 0);
      }
    };

    if (isPlaying) {
      loop();
    }

    return () => {
      active = false;
      if (timeoutId) clearTimeout(timeoutId);
    };
  }, [isPlaying, ibexStatus]);

  // Render canvas graphics
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    
    // Clear canvas
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const scale = canvas.width / width; // pixels per meter

    // 1. Render Scenario Environment (Corridor vs Umrah)
    if (simMode === 'umrah') {
      // Outer boundary wall (X: 1m to 29m, Y: 1m to 29m)
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 4;
      ctx.strokeRect(1 * scale, 1 * scale, 28 * scale, 28 * scale);

      // Subtle marble floor grid lines to create scale and premium look
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.03)';
      ctx.lineWidth = 1;
      for (let i = 1; i < 29; i += 2) {
        ctx.beginPath();
        ctx.moveTo(i * scale, 1 * scale);
        ctx.lineTo(i * scale, 29 * scale);
        ctx.moveTo(1 * scale, i * scale);
        ctx.lineTo(29 * scale, i * scale);
        ctx.stroke();
      }

      // Draw the 4 entry gates (Bab al-Salam, Bab al-Fath, Bab Abdulaziz, Bab al-Umrah)
      const gates = [
        { name: "Bab al-Salam", x: 15, y: 2, color: 'rgba(34, 197, 94, 0.9)', labelYOffset: -0.8 },
        { name: "Bab al-Fath", x: 28, y: 15, color: 'rgba(34, 197, 94, 0.9)', labelYOffset: 0.3 },
        { name: "Bab Abdulaziz", x: 15, y: 28, color: 'rgba(34, 197, 94, 0.9)', labelYOffset: 1.5 },
        { name: "Bab al-Umrah", x: 2, y: 15, color: 'rgba(34, 197, 94, 0.9)', labelYOffset: 0.3 }
      ];

      gates.forEach(g => {
        // Draw emitter circle (Greenish, acting as a gate)
        ctx.fillStyle = 'rgba(34, 197, 94, 0.12)';
        ctx.beginPath();
        ctx.arc(g.x * scale, g.y * scale, 1.2 * scale, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = g.color;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Label gate name
        ctx.fillStyle = '#22c55e';
        ctx.font = 'bold 9px Outfit';
        ctx.textAlign = 'center';
        ctx.fillText(g.name, g.x * scale, (g.y + g.labelYOffset) * scale);
      });
      ctx.textAlign = 'left'; // Reset

      // Draw Brushed Grid Zones (under Kaabah and agents)
      for (let r = 0; r < 30; r++) {
        for (let c = 0; c < 30; c++) {
          const val = zoneGrid[r][c];
          if (val > 0) {
            const rx = c * (canvas.width / 30);
            const ry = r * (canvas.height / 30);
            const rw = canvas.width / 30;
            const rh = canvas.height / 30;

            if (val === 1) {
              ctx.fillStyle = 'rgba(239, 68, 68, 0.25)'; // Abnormal Trigger (Red)
            } else if (val === 2) {
              ctx.fillStyle = 'rgba(168, 85, 247, 0.25)'; // Wait (Purple)
            } else if (val === 3) {
              ctx.fillStyle = 'rgba(59, 130, 246, 0.25)'; // Slow (Blue)
            } else if (val === 4) {
              ctx.fillStyle = 'rgba(34, 197, 94, 0.25)'; // Fast (Green)
            }
            ctx.fillRect(rx, ry, rw, rh);
          }
        }
      }

      // Draw the central Kaabah (X: 12m to 18m, Y: 12m to 18m)
      ctx.fillStyle = '#0a0a0d'; // Jet Black Kiswah granite look
      ctx.fillRect(12 * scale, 12 * scale, 6 * scale, 6 * scale);

      // Gold calligraphy band (Kiswah belt) at Y = 13.0m
      ctx.fillStyle = 'rgba(234, 179, 8, 0.95)'; // Gold
      ctx.fillRect(12 * scale, 12.8 * scale, 6 * scale, 0.25 * scale);
      
      // Fine details on gold stripe
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 0.5;
      ctx.strokeRect(12 * scale, 12.8 * scale, 6 * scale, 0.25 * scale);

      // Golden door (Bab al-Kaabah) on the Eastern side (placed on the right wall X: 17.5 to 18, Y: 14 to 15.6)
      ctx.fillStyle = 'rgba(218, 165, 32, 0.95)'; // Gold
      ctx.fillRect(17.6 * scale, 13.8 * scale, 0.4 * scale, 1.8 * scale);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1;
      ctx.strokeRect(17.6 * scale, 13.8 * scale, 0.4 * scale, 1.8 * scale);
      
      // Black Stone (Hajar al-Aswad) in the south-east corner (X: 17.8, Y: 17.8)
      ctx.fillStyle = '#111';
      ctx.beginPath();
      ctx.arc(18 * scale, 18 * scale, 0.25 * scale, 0, 2 * Math.PI);
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.7)';
      ctx.lineWidth = 1.5;
      ctx.stroke();

    } else {
      // 1. Draw corridor boundaries (corridor is between Y=10m and Y=20m)
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(0, 10 * scale);
      ctx.lineTo(canvas.width, 10 * scale);
      ctx.moveTo(0, 20 * scale);
      ctx.lineTo(canvas.width, 20 * scale);
      ctx.stroke();

      // Fill walls outside corridor with dark striping
      ctx.fillStyle = '#0b0f19';
      ctx.fillRect(0, 0, canvas.width, 10 * scale);
      ctx.fillRect(0, 20 * scale, canvas.width, canvas.height - 20 * scale);

      // Draw Brushed Grid Zones (Corridor Mode)
      for (let r = 0; r < 30; r++) {
        for (let c = 0; c < 30; c++) {
          const val = zoneGrid[r][c];
          if (val > 0) {
            const rx = c * (canvas.width / 30);
            const ry = r * (canvas.height / 30);
            const rw = canvas.width / 30;
            const rh = canvas.height / 30;

            if (val === 1) {
              ctx.fillStyle = 'rgba(239, 68, 68, 0.25)'; // Abnormal Trigger (Red)
            } else if (val === 2) {
              ctx.fillStyle = 'rgba(168, 85, 247, 0.25)'; // Wait (Purple)
            } else if (val === 3) {
              ctx.fillStyle = 'rgba(59, 130, 246, 0.25)'; // Slow (Blue)
            } else if (val === 4) {
              ctx.fillStyle = 'rgba(34, 197, 94, 0.25)'; // Fast (Green)
            }
            ctx.fillRect(rx, ry, rw, rh);
          }
        }
      }

      // 2. Draw lighting zone overlay (dim area on right half)
      ctx.fillStyle = 'rgba(0, 0, 0, 0.4)';
      ctx.fillRect(15 * scale, 10 * scale, 15 * scale, 10 * scale);
      ctx.strokeStyle = 'rgba(234, 179, 8, 0.4)';
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(15 * scale, 10 * scale);
      ctx.lineTo(15 * scale, 20 * scale);
      ctx.stroke();
      ctx.setLineDash([]);

      // 3. Draw OOI Potential Wells
      // OOI 1
      drawOOI(ctx, 8.0, 8.0, 1.5, scale);
      // OOI 2
      drawOOI(ctx, 22.0, 22.0, 2.0, scale);

      // 4. Draw Emitter and Goal zones
      // Emitter A (Green)
      ctx.fillStyle = 'rgba(34, 197, 94, 0.15)';
      ctx.beginPath();
      ctx.arc(3 * scale, 15 * scale, 1.5 * scale, 0, 2 * Math.PI);
      ctx.fill();
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 2;
      ctx.stroke();
      
      // Goal B (Red)
      ctx.fillStyle = 'rgba(239, 68, 68, 0.15)';
      ctx.beginPath();
      ctx.arc(27 * scale, 15 * scale, 1.5 * scale, 0, 2 * Math.PI);
      ctx.fill();
      ctx.strokeStyle = '#ef4444';
      ctx.stroke();

      // Label emitter and goals
      ctx.fillStyle = '#22c55e';
      ctx.font = 'bold 11px Outfit';
      ctx.fillText("Emitter A", 2.2 * scale, 13 * scale);
      ctx.fillStyle = '#ef4444';
      ctx.fillText("Goal B", 26.2 * scale, 13 * scale);
    }

    // 5. Highlight group relationships if a grouped agent is selected
    if (selectedAgent && selectedAgent.group_id > 0) {
      const groupMembers = agents.filter(a => a.group_id === selectedAgent.group_id);
      if (groupMembers.length > 1) {
        ctx.strokeStyle = 'rgba(59, 130, 246, 0.4)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        for (let i = 0; i < groupMembers.length; i++) {
          for (let j = i + 1; j < groupMembers.length; j++) {
            const dist = Math.hypot(groupMembers[i].x - groupMembers[j].x, groupMembers[i].y - groupMembers[j].y);
            if (dist < 6.0) { // Only connect if within group visual proximity
              ctx.moveTo(groupMembers[i].x * scale, groupMembers[i].y * scale);
              ctx.lineTo(groupMembers[j].x * scale, groupMembers[j].y * scale);
            }
          }
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // 6. Draw agent connection lines for active conversation partners
    if (agents.length < 500) {
      agents.forEach(agent => {
        if (agent.reaction === 'talking') {
          // Find talking partner: nearest talking agent within 1.4 meters
          const partner = agents.find(a => 
            a.reaction === 'talking' && 
            a.id !== agent.id && 
            Math.hypot(a.x - agent.x, a.y - agent.y) < 1.4
          );
          if (partner && agent.id < partner.id) {
            ctx.strokeStyle = 'rgba(168, 85, 247, 0.4)';
            ctx.lineWidth = 2;
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            ctx.moveTo(agent.x * scale, agent.y * scale);
            ctx.lineTo(partner.x * scale, partner.y * scale);
            ctx.stroke();
            ctx.setLineDash([]);
          }
        }
      });
    }

    // 7. Draw Agents
    agents.forEach(agent => {
      const cx = agent.x * scale;
      const cy = agent.y * scale;
      const radius = 0.3 * scale;

      // Select color based on agent state/role/reaction
      let agentColor = '#3b82f6'; // default normal blue
      
      if (agent.reaction === 'fighting') {
        // Flashing scuffle colors (red/orange)
        agentColor = Math.floor(Date.now() / 150) % 2 === 0 ? '#ef4444' : '#f97316';
      } else if (agent.reaction === 'talking') {
        agentColor = '#a855f7'; // soft purple
      } else if (agent.reaction === 'panicked') {
        agentColor = '#f59e0b'; // panicked orange
      } else if (agent.reaction === 'annoyed') {
        agentColor = '#ec4899'; // annoyed magenta
      } else if (agent.type === 'anomaly') {
        agentColor = '#ef4444'; // abnormal red
      }

      // Draw fighting impact ring
      if (agent.reaction === 'fighting') {
        ctx.strokeStyle = 'rgba(239, 68, 68, 0.5)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        const pulseRadius = radius * (1.1 + 0.3 * Math.sin(Date.now() / 80));
        ctx.arc(cx, cy, pulseRadius, 0, 2 * Math.PI);
        ctx.stroke();
      }

      // Draw agent body
      ctx.fillStyle = agentColor;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
      ctx.fill();
      
      // Draw highlight ring if selected
      if (selectedAgent && selectedAgent.id === agent.id) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(cx, cy, radius + 3, 0, 2 * Math.PI);
        ctx.stroke();
      }

      // Draw heading direction vector line
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + agent.heading_x * (radius * 1.5), cy + agent.heading_y * (radius * 1.5));
      ctx.stroke();

      // For abnormal agents, print current dynamic state label
      if (agent.type === 'anomaly' && agent.reaction !== 'fighting' && agent.reaction !== 'talking') {
        ctx.fillStyle = '#ef4444';
        ctx.font = '9px Outfit';
        ctx.fillText(agent.state, cx - 25, cy - 8);
      }
    });

    // 9. Draw Anomaly Regions
    anomalyRegions.forEach(region => {
      const rx = region.x_min * scale;
      const ry = region.y_min * scale;
      const rw = (region.x_max - region.x_min) * scale;
      const rh = (region.y_max - region.y_min) * scale;

      const isSelected = selectedRegionId === region.id;

      // Transparent soft red fill
      ctx.fillStyle = isSelected ? 'rgba(239, 68, 68, 0.12)' : 'rgba(239, 68, 68, 0.05)';
      ctx.fillRect(rx, ry, rw, rh);

      // Dashed border line
      ctx.strokeStyle = isSelected ? '#ef4444' : 'rgba(239, 68, 68, 0.5)';
      ctx.lineWidth = isSelected ? 3 : 1.5;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.setLineDash([]);

      // Label in the top-left corner
      ctx.fillStyle = '#ef4444';
      ctx.font = 'bold 9px Outfit';
      ctx.fillText(`Anomaly Zone${isSelected ? ' (Selected)' : ''}`, rx + 5, ry + 12);
    });

    // 10. Draw active drag box if drawing is in progress
    if (dragStart && currentDragPos) {
      const rx = Math.min(dragStart.x, currentDragPos.x) * scale;
      const ry = Math.min(dragStart.y, currentDragPos.y) * scale;
      const rw = Math.abs(currentDragPos.x - dragStart.x) * scale;
      const rh = Math.abs(currentDragPos.y - dragStart.y) * scale;

      ctx.fillStyle = 'rgba(239, 68, 68, 0.15)';
      ctx.fillRect(rx, ry, rw, rh);

      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 4]);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.setLineDash([]);
    }

    // 11. Draw active brush size preview
    if (activeBrush && cursorPos) {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.6)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.arc(cursorPos.x * scale, cursorPos.y * scale, brushSize * scale, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.setLineDash([]);
    }

  }, [agents, width, height, injectionCoords, selectedAgent, anomalyRegions, selectedRegionId, dragStart, currentDragPos, simMode, activeBrush, brushSize, zoneGrid, cursorPos]);

  const drawOOI = (ctx, x, y, radius, scale) => {
    ctx.strokeStyle = 'rgba(168, 85, 247, 0.3)';
    ctx.lineWidth = 2;
    for (let r = 0.5; r <= radius; r += 0.5) {
      ctx.beginPath();
      ctx.arc(x * scale, y * scale, r * scale, 0, 2 * Math.PI);
      ctx.stroke();
    }
    ctx.fillStyle = 'rgba(168, 85, 247, 0.8)';
    ctx.beginPath();
    ctx.arc(x * scale, y * scale, 4, 0, 2 * Math.PI);
    ctx.fill();
  };

  // Canvas interactive clicks
  const handleCanvasClick = (e) => {
    if (activeBrush) return; // Ignore click events when activeBrush is selected
    if (isDrawingRegion) return; // Ignore normal click events when drawing a region
    
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const clickX = ((e.clientX - rect.left) / rect.width) * width;
    const clickY = ((e.clientY - rect.top) / rect.height) * height;

    // Check if click selects a region (click is inside x_min..x_max and y_min..y_max)
    const clickedRegion = anomalyRegions.find(r => 
      r.x_min <= clickX && clickX <= r.x_max && r.y_min <= clickY && clickY <= r.y_max
    );

    if (clickedRegion) {
      setSelectedRegionId(clickedRegion.id);
      setSelectedAgent(null);
      setInjectionCoords(null);
      return;
    }

    // Otherwise, check if click selects an existing agent
    const clickedAgent = agents.find(a => {
      const dist = Math.sqrt((a.x - clickX) ** 2 + (a.y - clickY) ** 2);
      return dist <= 0.6; // click tolerance
    });

    if (clickedAgent) {
      setSelectedAgent(clickedAgent);
      setSelectedRegionId(null);
      setInjectionCoords(null);
    } else {
      // Otherwise prepare coordinate to inject disturber
      setInjectionCoords({ x: clickX, y: clickY });
      setSelectedAgent(null);
      setSelectedRegionId(null);
    }
  };

  const applyBrush = (clientX, clientY) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ((clientX - rect.left) / rect.width) * width;
    const my = ((clientY - rect.top) / rect.height) * height;

    const brushValue = 
      activeBrush === 'abnormal' ? 1 :
      activeBrush === 'waiting' ? 2 :
      activeBrush === 'slow' ? 3 :
      activeBrush === 'fast' ? 4 : 0; // eraser

    setZoneGrid(prevGrid => {
      const nextGrid = prevGrid.map(row => [...row]);
      for (let r = 0; r < 30; r++) {
        for (let c = 0; c < 30; c++) {
          const cx = (c + 0.5) * (width / 30);
          const cy = (r + 0.5) * (height / 30);
          const dist = Math.hypot(cx - mx, cy - my);
          if (dist <= brushSize) {
            nextGrid[r][c] = brushValue;
          }
        }
      }
      return nextGrid;
    });
  };

  const handleCanvasMouseDown = (e) => {
    if (activeBrush) {
      setIsPainting(true);
      applyBrush(e.clientX, e.clientY);
      return;
    }
    if (!isDrawingRegion) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const clickX = ((e.clientX - rect.left) / rect.width) * width;
    const clickY = ((e.clientY - rect.top) / rect.height) * height;

    setDragStart({ x: clickX, y: clickY });
    setCurrentDragPos({ x: clickX, y: clickY });
  };

  const handleCanvasMouseMove = (e) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * width;
    const y = ((e.clientY - rect.top) / rect.height) * height;
    setCursorPos({ x: parseFloat(x.toFixed(1)), y: parseFloat(y.toFixed(1)) });

    if (activeBrush && isPainting) {
      applyBrush(e.clientX, e.clientY);
      return;
    }
    if (isDrawingRegion && dragStart) {
      setCurrentDragPos({ x, y });
    }
  };

  const handleCanvasMouseUp = (e) => {
    if (activeBrush) {
      setIsPainting(false);
      return;
    }
    if (!isDrawingRegion || !dragStart || !currentDragPos) return;

    const x_min = Math.min(dragStart.x, currentDragPos.x);
    const x_max = Math.max(dragStart.x, currentDragPos.x);
    const y_min = Math.min(dragStart.y, currentDragPos.y);
    const y_max = Math.max(dragStart.y, currentDragPos.y);

    // If box size is reasonable (e.g. at least 0.5 meters)
    if (x_max - x_min > 0.5 && y_max - y_min > 0.5) {
      const newRegion = {
        id: Date.now(),
        x_min: parseFloat(x_min.toFixed(2)),
        y_min: parseFloat(y_min.toFixed(2)),
        x_max: parseFloat(x_max.toFixed(2)),
        y_max: parseFloat(y_max.toFixed(2)),
        weight_moving_normal: 0.0, // Default to 0.0 inside anomaly region so anomalies are highly shown!
        weight_slowing_down: 0.2,
        weight_going_opposite: 0.2,
        weight_stopped_suddenly: 0.2,
        weight_aggressive_charge: 0.2,
        weight_social_talking: 0.2
      };

      setAnomalyRegions(prev => [...prev, newRegion]);
      setSelectedRegionId(newRegion.id);
      setSelectedAgent(null);
      setInjectionCoords(null);
      setIsDrawingRegion(false); // Turn off drawing mode
    }

    setDragStart(null);
    setCurrentDragPos(null);
  };

  // SVG Line Chart coordinates computation
  const getSvgChartPoints = (key) => {
    if (!history || history.length === 0) return '';
    const chartW = 350;
    const chartH = 150;
    const maxVal = Math.max(...history.map(h => Math.max(h?.panicked || 0, h?.annoyed || 0, h?.normal || 0, h?.fighting || 0, h?.talking || 0, 10)), 15);
    
    return history.map((h, i) => {
      const val = h?.[key] || 0;
      const x = (i / (history.length - 1)) * chartW;
      const y = chartH - (val / (maxVal || 15)) * chartH;
      return `${x},${y}`;
    }).join(' ');
  };

  return (
    <div className="container">
      {/* Header */}
      <header className="app-header">
        <div className="logo-section">
          <span className="live-pill">LIVE</span>
          <h1>Hybrid Neural Crowd Simulator</h1>
        </div>
        <p className="subtitle">Visualizing EnvSocial-Diff Generative Crowds vs. Parameterized CEDRL Strategic Anomalies & Interactions</p>
      </header>

      {/* Dashboard Toolbar (Top controls) */}
      <div className="dashboard-toolbar">
        <div className="toolbar-section">
          <h3>Simulation Status</h3>
          <div className="status-metrics">
            <span className="metric-tag">Step: <strong>{currentStep}</strong></span>
            <span className="metric-tag">Time: <strong>{(typeof simTime === 'number' ? simTime : 0).toFixed(1)}s</strong></span>
            <span className="metric-tag">Collisions: <strong>{collisions}</strong></span>
          </div>
        </div>

        <div className="toolbar-section controls">
          <button className="btn-primary" onClick={initializeSim}>🔄 Reset & Initialize</button>
          <button className={`btn-control ${isPlaying ? 'active' : ''}`} onClick={() => setIsPlaying(prev => !prev)}>
            {isPlaying ? '⏸️ Pause' : '▶️ Play Sim'}
          </button>
          <button className="btn-control btn-secondary" onClick={stepSim} disabled={isPlaying}>
            {stepsCount > 1 ? `⏭️ Step (${stepsCount}x)` : '⏭️ Single Step'}
          </button>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginLeft: '5px' }}>
            <label style={{ fontSize: '0.85rem', color: 'rgba(255, 255, 255, 0.7)', margin: 0 }}>Batch Steps:</label>
            <input 
              type="number" 
              min="1" 
              max="100" 
              value={stepsCount} 
              onChange={e => {
                const val = Number(e.target.value);
                setStepsCount(isNaN(val) || val < 1 ? 1 : val);
              }} 
              style={{ width: '60px', padding: '6px 8px', borderRadius: '4px', border: '1px solid var(--border-color)', background: 'rgba(255,255,255,0.05)', color: 'white', textAlign: 'center' }} 
            />
          </div>
        </div>

        <div className="toolbar-section options">
          {/* Rectangular Region Draw Tool */}
          <button 
            className={`btn-tool ${isDrawingRegion ? 'active' : ''}`} 
            onClick={() => {
              setIsDrawingRegion(!isDrawingRegion);
              setActiveBrush(null);
            }}
          >
            📐 Draw Anomaly Box
          </button>

          {/* Brush Painting Tools */}
          <button 
            className={`btn-tool brush-abnormal ${activeBrush === 'abnormal' ? 'active' : ''}`}
            onClick={() => {
              setActiveBrush(activeBrush === 'abnormal' ? null : 'abnormal');
              setIsDrawingRegion(false);
            }}
          >
            🎨 Anomaly Brush
          </button>

          <button 
            className={`btn-tool brush-waiting ${activeBrush === 'waiting' ? 'active' : ''}`}
            onClick={() => {
              setActiveBrush(activeBrush === 'waiting' ? null : 'waiting');
              setIsDrawingRegion(false);
            }}
          >
            ⏳ Wait Brush
          </button>

          <button 
            className={`btn-tool brush-slow ${activeBrush === 'slow' ? 'active' : ''}`}
            onClick={() => {
              setActiveBrush(activeBrush === 'slow' ? null : 'slow');
              setIsDrawingRegion(false);
            }}
          >
            🐢 Slow Brush
          </button>

          <button 
            className={`btn-tool brush-fast ${activeBrush === 'fast' ? 'active' : ''}`}
            onClick={() => {
              setActiveBrush(activeBrush === 'fast' ? null : 'fast');
              setIsDrawingRegion(false);
            }}
          >
            ⚡ Fast Brush
          </button>

          <button 
            className={`btn-tool brush-eraser ${activeBrush === 'eraser' ? 'active' : ''}`}
            onClick={() => {
              setActiveBrush(activeBrush === 'eraser' ? null : 'eraser');
              setIsDrawingRegion(false);
            }}
          >
            🧹 Eraser
          </button>

          {/* Brush Size Slider */}
          {activeBrush && (
            <div className="brush-size-slider">
              <label>Radius: <span>{brushSize}m</span></label>
              <input 
                type="range" 
                min="0.5" 
                max="4.0" 
                step="0.5" 
                value={brushSize} 
                onChange={e => setBrushSize(Number(e.target.value))} 
              />
            </div>
          )}

          {/* Clear Actions */}
          {(anomalyRegions.length > 0 || zoneGrid.some(row => row.some(c => c > 0))) && (
            <button 
              className="btn-tool btn-danger" 
              onClick={() => { 
                setAnomalyRegions([]); 
                setSelectedRegionId(null); 
                setZoneGrid(Array(30).fill(null).map(() => Array(30).fill(0)));
              }}
            >
              🗑️ Clear All Zones
            </button>
          )}
        </div>
      </div>

      {errorMessage && (
        <div className="error-banner">
          <span>⚠️ Connection Error: {errorMessage}. Ensure FastAPI backend server is running on localhost:8000</span>
          <button className="btn-secondary btn-sm" onClick={initializeSim}>Retry Connection</button>
        </div>
      )}

      {/* Workspace Grid */}
      <main className="dashboard-grid">
        {/* Left Side: Setup & Settings Panel */}
        <section className="glass-panel settings-panel">
          {/* Backend Server Live Event Logs Panel */}
          <div className="ibex-panel" style={{ marginBottom: '15px' }}>
            <h3 style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', margin: '0 0 10px 0' }}>
              <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: '#38bdf8', boxShadow: '0 0 8px #38bdf8' }}></span>
                📜 Backend Server Event Logs
              </span>
              <span style={{ fontSize: '11px', color: '#94a3b8', fontWeight: 'normal' }}>
                {serverLogs.length} logs
              </span>
            </h3>

            <div style={{ display: 'flex', gap: '6px', marginBottom: '8px' }}>
              <button 
                className="btn-tool btn-secondary" 
                style={{ padding: '2px 8px', fontSize: '10px' }}
                onClick={() => setServerLogs([])}
              >
                🧹 Clear
              </button>
              <button 
                className="btn-tool btn-secondary" 
                style={{ padding: '2px 8px', fontSize: '10px' }}
                onClick={() => setShowServerLogs(!showServerLogs)}
              >
                {showServerLogs ? '🙈 Hide Console' : '👁️ Show Console'}
              </button>
            </div>

            {showServerLogs && (
              <div 
                ref={logConsoleRef}
                style={{
                  padding: '8px 10px',
                  background: '#030712',
                  border: '1px solid #1e293b',
                  borderRadius: '6px',
                  fontFamily: 'Consolas, Monaco, "Andale Mono", monospace',
                  fontSize: '10px',
                  maxHeight: '160px',
                  overflowY: 'auto',
                  textAlign: 'left',
                  color: '#e2e8f0',
                  whiteSpace: 'pre-wrap',
                  lineHeight: '1.45'
                }}
              >
                {serverLogs.length === 0 ? (
                  <div style={{ color: '#475569', fontStyle: 'italic' }}>Listening for backend simulation logs...</div>
                ) : (
                  serverLogs.map((log, index) => {
                    let color = '#cbd5e1';
                    if (log.includes('[INIT]')) color = '#38bdf8';      // cyan
                    else if (log.includes('[SPAWN]')) color = '#4ade80'; // green
                    else if (log.includes('[ANOMALY]')) color = '#fb923c'; // orange
                    else if (log.includes('[INJECT]')) color = '#f43f5e';  // red/pink
                    else if (log.includes('[STEP]')) color = '#c084fc';    // purple
                    else if (log.includes('[ERROR]')) color = '#ef4444';   // bright red

                    return (
                      <div key={index} style={{ color: color, marginBottom: '2px', wordBreak: 'break-word' }}>
                        {log}
                      </div>
                    );
                  })
                )}
              </div>
            )}
          </div>

          {/* IBEX HPC Acceleration Card */}
          <div className="ibex-panel">
            <h3 style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', margin: '0 0 10px 0' }}>
              <span>🚀 IBEX Cluster Backend</span>
              <span className={`status-badge ${ibexStatus}`}>
                {ibexStatus}
              </span>
            </h3>
            
            <div className="form-group" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <input 
                type="checkbox" 
                id="ibex-enable"
                checked={ibexEnabled} 
                onChange={e => {
                  const checked = e.target.checked;
                  setIbexEnabled(checked);
                  if (!checked) {
                    stopIbex();
                  }
                }} 
              />
              <label htmlFor="ibex-enable" style={{ margin: 0, cursor: 'pointer' }}>Enable IBEX Acceleration</label>
            </div>

            {ibexEnabled && (
              <div className="ibex-details">
                <div className="form-group">
                  <label>Username</label>
                  <input 
                    type="text" 
                    value={ibexUsername} 
                    onChange={e => setIbexUsername(e.target.value)} 
                    disabled={ibexStatus === 'running' || ibexStatus === 'connecting' || ibexStatus === 'syncing' || ibexStatus === 'queued'}
                  />
                </div>
                <div className="form-group">
                  <label>Password</label>
                  <input 
                    type="password" 
                    value={ibexPassword} 
                    onChange={e => setIbexPassword(e.target.value)} 
                    disabled={ibexStatus === 'running' || ibexStatus === 'connecting' || ibexStatus === 'syncing' || ibexStatus === 'queued'}
                  />
                </div>
                <div className="form-group select">
                  <label>GPU Target</label>
                  <select 
                    value={ibexGpu} 
                    onChange={e => setIbexGpu(e.target.value)} 
                    disabled={ibexStatus === 'running' || ibexStatus === 'connecting' || ibexStatus === 'syncing' || ibexStatus === 'queued'}
                  >
                    <option value="auto">⚡ Auto-Select (Fastest Queue)</option>
                    <option value="rtx2080ti">RTX 2080 Ti</option>
                    <option value="gtx1080ti">GTX 1080 Ti</option>
                    <option value="v100">Tesla V100</option>
                    <option value="a100">A100 Tensor Core</option>
                  </select>
                </div>

                <div className="form-row">
                  <div className="form-group inline">
                    <label>Memory (GB)</label>
                    <input 
                      type="number" 
                      min="8" 
                      max="256" 
                      value={ibexMem} 
                      onChange={e => {
                        const val = Number(e.target.value);
                        setIbexMem(isNaN(val) || val < 8 ? 16 : val);
                      }} 
                      disabled={ibexStatus === 'running' || ibexStatus === 'connecting' || ibexStatus === 'syncing' || ibexStatus === 'queued'}
                    />
                  </div>
                  <div className="form-group inline">
                    <label>CPU Cores</label>
                    <input 
                      type="number" 
                      min="1" 
                      max="64" 
                      value={ibexCpus} 
                      onChange={e => {
                        const val = Number(e.target.value);
                        setIbexCpus(isNaN(val) || val < 1 ? 4 : val);
                      }} 
                      disabled={ibexStatus === 'running' || ibexStatus === 'connecting' || ibexStatus === 'syncing' || ibexStatus === 'queued'}
                    />
                  </div>
                </div>
                
                <div className="ibex-actions" style={{ display: 'flex', gap: '10px', marginTop: '10px' }}>
                  {ibexStatus === 'idle' || ibexStatus === 'failed' || ibexStatus === 'disconnected' ? (
                    <button className="btn-tool btn-primary" onClick={startIbex} style={{ flex: 1 }}>
                      ⚡ Connect & Launch
                    </button>
                  ) : (
                    <button className="btn-tool btn-danger" onClick={stopIbex} style={{ flex: 1 }}>
                      🛑 Stop Backend
                    </button>
                  )}
                  <button 
                    className="btn-tool btn-secondary" 
                    onClick={(e) => {
                      e.preventDefault();
                      setShowLogs(!showLogs);
                    }}
                  >
                    {showLogs ? 'Hide Logs' : 'Show Logs'}
                  </button>
                </div>

                {ibexJobId && (
                  <div className="ibex-info-block" style={{ marginTop: '10px', fontSize: '11px', color: '#9ca3af' }}>
                    <div><strong>Job ID:</strong> {ibexJobId}</div>
                    {ibexNodeName && <div><strong>Node:</strong> {ibexNodeName}</div>}
                  </div>
                )}

                {showLogs && ibexLogs && ibexLogs.length > 0 && (
                  <div className="ibex-log-console" style={{
                    marginTop: '10px',
                    padding: '8px',
                    background: '#1e293b',
                    border: '1px solid #334155',
                    borderRadius: '4px',
                    fontFamily: 'monospace',
                    fontSize: '10px',
                    maxHeight: '120px',
                    overflowY: 'auto',
                    textAlign: 'left',
                    color: '#34d399',
                    whiteSpace: 'pre-wrap'
                  }}>
                    {ibexLogs.map((log, index) => (
                      <div key={index}>{log}</div>
                    ))}
                  </div>
                )}
              </div>
            )}
            <hr className="divider" style={{ margin: '15px 0' }} />
          </div>

          <h3>Simulation Setup</h3>
          
          <div className="form-group select">
            <label>Simulation Scenario</label>
            <select value={simMode} onChange={e => {
              setSimMode(e.target.value);
              setIsPlaying(false);
              setAnomalyRegions([]);
              setSelectedRegionId(null);
              setSelectedAgent(null);
              setInjectionCoords(null);
              setZoneGrid(Array(30).fill(null).map(() => Array(30).fill(0)));
            }}>
              <option value="corridor">Corridor Scenario</option>
              <option value="umrah">Umrah (Kaabah) Scenario</option>
            </select>
          </div>
          
          <div className="form-row">
            <div className="form-group inline">
              <label>Spawn Interval (s)</label>
              <input 
                type="number" 
                min="2" 
                max="15" 
                value={spawnInterval} 
                onChange={e => {
                  const val = Number(e.target.value);
                  setSpawnInterval(isNaN(val) || val < 2 ? 2 : val > 15 ? 15 : val);
                }} 
              />
            </div>
            <div className="form-group inline">
              <label>Spawn Number</label>
              <input 
                type="number" 
                min="1" 
                max="1000" 
                value={spawnNumber} 
                onChange={e => {
                  const val = Number(e.target.value);
                  setSpawnNumber(isNaN(val) || val < 1 ? 1 : val > 1000 ? 1000 : val);
                }} 
              />
            </div>
          </div>

          <div className="form-group">
            <label>Max Crowd Size</label>
            <input 
              type="number" 
              min="10" 
              max="10000" 
              value={maxAgents} 
              onChange={e => {
                const val = Number(e.target.value);
                setMaxAgents(isNaN(val) || val < 10 ? 10 : val > 10000 ? 10000 : val);
              }} 
            />
          </div>

          <div className="form-group">
            <label>Anomaly Ratio (%)</label>
            <input 
              type="number" 
              min="0" 
              max="100" 
              value={Math.round(disturberRatio * 100)} 
              onChange={e => {
                const val = Number(e.target.value);
                setDisturberRatio(isNaN(val) || val < 0 ? 0 : val > 100 ? 1.0 : val / 100);
              }} 
            />
          </div>

          <div className="form-row">
            <div className="form-group inline">
              <label>Initial Fillers</label>
              <input type="number" min="0" max="10000" value={numInitialFillers} onChange={e => setNumInitialFillers(Number(e.target.value))} />
            </div>
            <div className="form-group inline">
              <label>Initial Anomalies</label>
              <input type="number" min="0" max="5000" value={numInitialAnomalies} onChange={e => setNumInitialAnomalies(Number(e.target.value))} />
            </div>
          </div>

          <hr className="divider" />
          <h3>Group Setup</h3>

          <div className="form-group">
            <label>Grouping Ratio (%)</label>
            <input 
              type="number" 
              min="0" 
              max="100" 
              value={Math.round(groupingRatio * 100)} 
              onChange={e => {
                const val = Number(e.target.value);
                setGroupingRatio(isNaN(val) || val < 0 ? 0 : val > 100 ? 1 : val / 100);
              }} 
            />
          </div>

          <div className="form-group">
            <label>Group Size</label>
            <input 
              type="number" 
              min="2" 
              max="100" 
              value={groupSize} 
              onChange={e => {
                const val = Number(e.target.value);
                setGroupSize(isNaN(val) || val < 2 ? 2 : val > 100 ? 100 : val);
              }} 
            />
          </div>

          <div className="form-group">
            <label>Cohesion Strength</label>
            <input 
              type="number" 
              min="0.0" 
              max="5.0" 
              step="0.1" 
              value={cohesionStrength} 
              onChange={e => {
                const val = Number(e.target.value);
                setCohesionStrength(isNaN(val) || val < 0.0 ? 0.0 : val > 5.0 ? 5.0 : val);
              }} 
            />
          </div>

          <hr className="divider" />
          <h3>Smart Agent Grouping</h3>

          <div className="form-group">
            <label>Anomaly Grouping Ratio (%)</label>
            <input 
              type="number" 
              min="0" 
              max="100" 
              value={Math.round(anomalyGroupingRatio * 100)} 
              onChange={e => {
                const val = Number(e.target.value);
                setAnomalyGroupingRatio(isNaN(val) || val < 0 ? 0 : val > 100 ? 1 : val / 100);
              }} 
            />
          </div>

          <div className="form-group">
            <label>Anomaly Group Size</label>
            <input 
              type="number" 
              min="2" 
              max="100" 
              value={anomalyGroupSize} 
              onChange={e => {
                const val = Number(e.target.value);
                setAnomalyGroupSize(isNaN(val) || val < 2 ? 2 : val > 100 ? 100 : val);
              }} 
            />
          </div>

          <div className="toggle-group">
            <label className="checkbox-label">
              <input type="checkbox" checked={emitterActive} onChange={e => setEmitterActive(e.target.checked)} />
              Emitter E_A Active
            </label>
          </div>

          <hr className="divider" />
          <h3>Anomaly Ratios</h3>

          <div className="form-group">
            <label>Normal Path Weight</label>
            <input 
              type="number" 
              min="0" 
              max="1" 
              step="0.1" 
              value={weightNormal} 
              onChange={e => {
                const val = Number(e.target.value);
                setWeightNormal(isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val);
              }} 
            />
          </div>

          <div className="form-group">
            <label>Slowing Down Weight</label>
            <input 
              type="number" 
              min="0" 
              max="1" 
              step="0.1" 
              value={weightSlowing} 
              onChange={e => {
                const val = Number(e.target.value);
                setWeightSlowing(isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val);
              }} 
            />
          </div>

          <div className="form-group">
            <label>Opposite Direction Weight</label>
            <input 
              type="number" 
              min="0" 
              max="1" 
              step="0.1" 
              value={weightOpposite} 
              onChange={e => {
                const val = Number(e.target.value);
                setWeightOpposite(isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val);
              }} 
            />
          </div>

          <div className="form-group">
            <label>Stopped Suddenly Weight</label>
            <input 
              type="number" 
              min="0" 
              max="1" 
              step="0.1" 
              value={weightStopped} 
              onChange={e => {
                const val = Number(e.target.value);
                setWeightStopped(isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val);
              }} 
            />
          </div>

          <div className="form-group">
            <label>Aggressive Charge Weight</label>
            <input 
              type="number" 
              min="0" 
              max="1" 
              step="0.1" 
              value={weightCharge} 
              onChange={e => {
                const val = Number(e.target.value);
                setWeightCharge(isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val);
              }} 
            />
          </div>

          <div className="form-group">
            <label>Social Talking Weight</label>
            <input 
              type="number" 
              min="0" 
              max="1" 
              step="0.1" 
              value={weightTalking} 
              onChange={e => {
                const val = Number(e.target.value);
                setWeightTalking(isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val);
              }} 
            />
          </div>

          {selectedRegionId !== null && (
            <>
              <hr className="divider" />
              <div className="selected-region-header">
                <h3>Configure Zone</h3>
                <button className="btn-danger btn-sm" onClick={() => {
                  setAnomalyRegions(prev => prev.filter(r => r.id !== selectedRegionId));
                  setSelectedRegionId(null);
                }}>Delete Zone</button>
              </div>
              
              {(() => {
                const region = anomalyRegions.find(r => r.id === selectedRegionId);
                if (!region) return null;
                return (
                  <div className="region-config-panel">
                    <div className="form-group">
                      <label>Normal Path Weight</label>
                      <input 
                        type="number" 
                        min="0" 
                        max="1" 
                        step="0.1" 
                        value={region.weight_moving_normal} 
                        onChange={e => {
                          const val = Number(e.target.value);
                          const safeVal = isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val;
                          setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_moving_normal: safeVal } : r));
                        }} 
                      />
                    </div>

                    <div className="form-group">
                      <label>Slowing Down Weight</label>
                      <input 
                        type="number" 
                        min="0" 
                        max="1" 
                        step="0.1" 
                        value={region.weight_slowing_down} 
                        onChange={e => {
                          const val = Number(e.target.value);
                          const safeVal = isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val;
                          setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_slowing_down: safeVal } : r));
                        }} 
                      />
                    </div>

                    <div className="form-group">
                      <label>Opposite Direction Weight</label>
                      <input 
                        type="number" 
                        min="0" 
                        max="1" 
                        step="0.1" 
                        value={region.weight_going_opposite} 
                        onChange={e => {
                          const val = Number(e.target.value);
                          const safeVal = isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val;
                          setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_going_opposite: safeVal } : r));
                        }} 
                      />
                    </div>

                    <div className="form-group">
                      <label>Stopped Suddenly Weight</label>
                      <input 
                        type="number" 
                        min="0" 
                        max="1" 
                        step="0.1" 
                        value={region.weight_stopped_suddenly} 
                        onChange={e => {
                          const val = Number(e.target.value);
                          const safeVal = isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val;
                          setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_stopped_suddenly: safeVal } : r));
                        }} 
                      />
                    </div>

                    <div className="form-group">
                      <label>Aggressive Charge Weight</label>
                      <input 
                        type="number" 
                        min="0" 
                        max="1" 
                        step="0.1" 
                        value={region.weight_aggressive_charge} 
                        onChange={e => {
                          const val = Number(e.target.value);
                          const safeVal = isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val;
                          setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_aggressive_charge: safeVal } : r));
                        }} 
                      />
                    </div>

                    <div className="form-group">
                      <label>Social Talking Weight</label>
                      <input 
                        type="number" 
                        min="0" 
                        max="1" 
                        step="0.1" 
                        value={region.weight_social_talking} 
                        onChange={e => {
                          const val = Number(e.target.value);
                          const safeVal = isNaN(val) || val < 0 ? 0 : val > 1 ? 1 : val;
                          setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_social_talking: safeVal } : r));
                        }} 
                      />
                    </div>
                  </div>
                );
              })()}
            </>
          )}
        </section>

        {/* Middle Side: Simulation Viewer Canvas */}
        <section className="canvas-container">
          {/* Top 3D Exporter Bar above Canvas */}
          <div className="canvas-export-bar">
            <div className="export-bar-title">
              <span className="export-icon">🎬</span>
              <span className="export-label">3D Scene Exporter</span>
            </div>

            <div className="export-bar-controls">
              <label className="checkbox-label export-range-check">
                <input 
                  type="checkbox" 
                  checked={exportAutoSchedule} 
                  onChange={e => handleToggleAutoSchedule(e.target.checked)} 
                />
                <span>Range (n → n+t)</span>
              </label>

              {exportAutoSchedule && (
                <div className="export-range-inputs">
                  <span className="range-label">n:</span>
                  <input 
                    type="number" 
                    className="range-input"
                    min="0" 
                    value={exportStartStep} 
                    onChange={e => handleUpdateExportRange(Number(e.target.value), exportDuration)} 
                    title="Start Step (n)"
                  />
                  <span className="range-label">+t:</span>
                  <input 
                    type="number" 
                    className="range-input"
                    min="10" 
                    value={exportDuration} 
                    onChange={e => handleUpdateExportRange(exportStartStep, Number(e.target.value))} 
                    title="Duration Window (t steps)"
                  />
                </div>
              )}

              <div className="export-status-pill">
                {exportBufferStats.is_recording ? 
                  <span className="badge-active">🔴 Recording ({exportBufferStats.recorded_frames}f)</span> : 
                  <span className="badge-idle">⏸️ Idle ({exportBufferStats.recorded_frames}f)</span>
                }
              </div>

              <div className="export-bar-actions">
                {!exportBufferStats.is_recording ? (
                  <button className="btn-primary btn-sm" onClick={handleStartRecording} title="Start Trajectory Recording">🔴 Record</button>
                ) : (
                  <button className="btn-warning btn-sm" onClick={handleStopRecording} title="Stop Trajectory Recording">⏹️ Stop</button>
                )}

                <div className="export-dropdown-wrapper">
                  <select 
                    className="export-format-select"
                    value={selectedExportFormat}
                    onChange={e => setSelectedExportFormat(e.target.value)}
                    title="Select 3D Export Format"
                  >
                    <option value="parquet">📦 Apache Parquet (.parquet)</option>
                    <option value="npz">⚡ Compressed NumPy (.npz)</option>
                    <option value="bin">⚡ Packed Binary (.bin)</option>
                    <option value="json_gz">📦 Compressed JSON (.json.gz)</option>
                    <option value="json">🎬 3D Keyframes (.json)</option>
                    <option value="csv">📊 3D Point Cloud (.csv)</option>
                  </select>
                  <button 
                    className="btn-success btn-sm export-download-btn" 
                    onClick={handleDownloadSelectedFormat} 
                    title="Download 3D Trajectory Data in Selected Format"
                  >
                    📥 Export Data
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div className="canvas-header">
            <span className="coordinate-indicator">Cursor: X: {cursorPos.x}m, Y: {cursorPos.y}m</span>
            <div className="legend-items">
              <span className="legend-dot normal"></span> Normal
              <span className="legend-dot annoyed"></span> Annoyed
              <span className="legend-dot panicked"></span> Panicked
              <span className="legend-dot talking"></span> Talking
              <span className="legend-dot fighting"></span> Fighting
              <span className="legend-dot anomaly"></span> Anomaly
            </div>
          </div>
          
          <div className="canvas-wrapper">
            <canvas 
              ref={canvasRef} 
              width={600} 
              height={600} 
              onMouseDown={handleCanvasMouseDown}
              onMouseMove={handleCanvasMouseMove}
              onMouseUp={handleCanvasMouseUp}
              onMouseLeave={() => setIsPainting(false)}
              onClick={handleCanvasClick}
              style={{ cursor: activeBrush ? 'crosshair' : isDrawingRegion ? 'crosshair' : 'default' }}
            />
          </div>
          <p className="canvas-tip">💡 Click inside corridor walls to select agents or inject disturbers. Shift-click groups to highlight cohesive group members.</p>
        </section>

        {/* Right Side: Analytics & Details Panel */}
        <section className="glass-panel analytics-panel">
          <div className="stats-dashboard">
            <div className="stat-card">
              <span className="stat-label">Clock Step</span>
              <span className="stat-value">{currentStep}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Elapsed Time</span>
              <span className="stat-value">{(typeof simTime === 'number' ? simTime : 0).toFixed(1)}s</span>
            </div>
            <div className="stat-card alert">
              <span className="stat-label">Collisions</span>
              <span className="stat-value">{collisions}</span>
            </div>
          </div>

          <div className="live-counts-dashboard">
            <h4>Live Crowd Reaction Analysis</h4>
            <div className="count-bar-wrapper">
              <div className="count-bar normal" style={{ width: `${(metrics.normal / Math.max(agents.length, 1)) * 100}%` }}></div>
              <div className="count-bar annoyed" style={{ width: `${(metrics.annoyed / Math.max(agents.length, 1)) * 100}%` }}></div>
              <div className="count-bar panicked" style={{ width: `${(metrics.panicked / Math.max(agents.length, 1)) * 100}%` }}></div>
              <div className="count-bar talking" style={{ width: `${(metrics.talking / Math.max(agents.length, 1)) * 100}%` }}></div>
              <div className="count-bar fighting" style={{ width: `${(metrics.fighting / Math.max(agents.length, 1)) * 100}%` }}></div>
            </div>
            <div className="count-labels">
              <span className="text-normal">Normal: {metrics.normal}</span>
              <span className="text-annoyed">Annoyed: {metrics.annoyed}</span>
              <span className="text-panicked">Panicked: {metrics.panicked}</span>
              <span className="text-talking">Talking: {metrics.talking}</span>
              <span className="text-fighting">Fighting: {metrics.fighting}</span>
            </div>
          </div>

          {/* svg chart */}
          <div className="chart-box">
            <h4>Psychological Reaction Trend</h4>
            <div className="svg-chart-container">
              <svg width="100%" height="150" viewBox="0 0 350 150" preserveAspectRatio="none">
                {/* Horizontal reference grid lines */}
                <line x1="0" y1="37" x2="350" y2="37" stroke="rgba(255,255,255,0.05)" />
                <line x1="0" y1="75" x2="350" y2="75" stroke="rgba(255,255,255,0.05)" />
                <line x1="0" y1="112" x2="350" y2="112" stroke="rgba(255,255,255,0.05)" />
                
                {/* Chart paths */}
                {history.length > 1 && (
                  <>
                    <polyline fill="none" stroke="hsl(190, 90%, 50%)" strokeWidth="2.5" points={getSvgChartPoints('normal')} />
                    <polyline fill="none" stroke="hsl(310, 85%, 60%)" strokeWidth="2.5" points={getSvgChartPoints('annoyed')} />
                    <polyline fill="none" stroke="hsl(30, 90%, 55%)" strokeWidth="2.5" points={getSvgChartPoints('panicked')} />
                    <polyline fill="none" stroke="hsl(265, 80%, 60%)" strokeWidth="2.5" points={getSvgChartPoints('talking')} />
                    <polyline fill="none" stroke="hsl(0, 85%, 55%)" strokeWidth="2.5" points={getSvgChartPoints('fighting')} />
                  </>
                )}
              </svg>
            </div>
          </div>

          {/* Resource Monitor */}
          <div className="chart-box" style={{ marginTop: '12px' }}>
            <h4 
              onClick={() => setShowResources(!showResources)}
              style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'space-between', margin: 0 }}
            >
              <span>📊 Resource Monitor</span>
              <span style={{ fontSize: '11px', color: '#64748b' }}>{showResources ? '▼' : '▶'}</span>
            </h4>
            {showResources && resourceData && resourceData.cpu && (
              <div style={{ marginTop: '10px' }}>
                <div style={{ fontSize: '10px', color: '#64748b', marginBottom: '8px', textTransform: 'uppercase', letterSpacing: '0.5px' }}>
                  {resourceData.source === 'local' ? '🖥️ Local Machine' : `🚀 IBEX Node (${ibexNodeName || 'remote'})`}
                </div>

                {/* CPU */}
                {resourceData.cpu && (
                  <div style={{ marginBottom: '8px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', marginBottom: '3px' }}>
                      <span style={{ color: '#94a3b8' }}>CPU ({resourceData.cpu.cores || 0} cores)</span>
                      <span style={{ color: (resourceData.cpu.percent || 0) > 80 ? '#f87171' : '#34d399' }}>{resourceData.cpu.percent || 0}%</span>
                    </div>
                    <div style={{ height: '6px', background: '#1e293b', borderRadius: '3px', overflow: 'hidden' }}>
                      <div style={{
                        height: '100%',
                        width: `${Math.min(resourceData.cpu.percent || 0, 100)}%`,
                        background: (resourceData.cpu.percent || 0) > 80 ? 'linear-gradient(90deg, #f87171, #ef4444)' : 'linear-gradient(90deg, #34d399, #10b981)',
                        borderRadius: '3px',
                        transition: 'width 0.5s ease'
                      }} />
                    </div>
                  </div>
                )}

                {/* RAM */}
                {resourceData.ram && (
                  <div style={{ marginBottom: '8px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', marginBottom: '3px' }}>
                      <span style={{ color: '#94a3b8' }}>RAM</span>
                      <span style={{ color: (resourceData.ram.percent || 0) > 80 ? '#f87171' : '#60a5fa' }}>
                        {resourceData.ram.used_gb || 0} / {resourceData.ram.total_gb || 0} GB ({resourceData.ram.percent || 0}%)
                      </span>
                    </div>
                    <div style={{ height: '6px', background: '#1e293b', borderRadius: '3px', overflow: 'hidden' }}>
                      <div style={{
                        height: '100%',
                        width: `${Math.min(resourceData.ram.percent || 0, 100)}%`,
                        background: (resourceData.ram.percent || 0) > 80 ? 'linear-gradient(90deg, #f87171, #ef4444)' : 'linear-gradient(90deg, #60a5fa, #3b82f6)',
                        borderRadius: '3px',
                        transition: 'width 0.5s ease'
                      }} />
                    </div>
                  </div>
                )}

                {/* GPU */}
                {resourceData.gpu ? (
                  <div style={{ marginBottom: '8px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', marginBottom: '3px' }}>
                      <span style={{ color: '#94a3b8' }}>GPU ({resourceData.gpu.name || 'Unknown'})</span>
                      <span style={{ color: (resourceData.gpu.mem_percent || 0) > 80 ? '#f87171' : '#a78bfa' }}>
                        {resourceData.gpu.mem_used_mb || 0} / {resourceData.gpu.mem_total_mb || 0} MB ({resourceData.gpu.mem_percent || 0}%)
                      </span>
                    </div>
                    <div style={{ height: '6px', background: '#1e293b', borderRadius: '3px', overflow: 'hidden' }}>
                      <div style={{
                        height: '100%',
                        width: `${Math.min(resourceData.gpu.mem_percent || 0, 100)}%`,
                        background: (resourceData.gpu.mem_percent || 0) > 80 ? 'linear-gradient(90deg, #f87171, #ef4444)' : 'linear-gradient(90deg, #a78bfa, #8b5cf6)',
                        borderRadius: '3px',
                        transition: 'width 0.5s ease'
                      }} />
                    </div>
                  </div>
                ) : (
                  <div style={{ fontSize: '11px', color: '#475569', marginBottom: '8px' }}>
                    🚫 No GPU detected
                  </div>
                )}

                {/* Process Memory */}
                {resourceData.process && (
                  <div style={{ 
                    padding: '5px 8px',
                    background: '#0f172a', 
                    borderRadius: '4px', 
                    fontSize: '10px',
                    color: '#94a3b8',
                    display: 'flex',
                    justifyContent: 'space-between'
                  }}>
                    <span>Process RSS: <strong style={{ color: '#e2e8f0' }}>{resourceData.process.rss_mb || 0} MB</strong></span>
                    <span>VMS: <strong style={{ color: '#e2e8f0' }}>{resourceData.process.vms_mb || 0} MB</strong></span>
                  </div>
                )}
              </div>
            )}
            {showResources && !resourceData && (
              <div style={{ marginTop: '8px', fontSize: '11px', color: '#475569' }}>
                ⏳ Waiting for backend connection...
              </div>
            )}
          </div>

          {/* Interactive Agent details or Inject Option */}
          <div className="details-section">
            {injectionCoords ? (
              <div className="injection-widget">
                <div className="widget-header">
                  <h4>Inject Abnormal Agent</h4>
                  <button className="btn-close" onClick={() => setInjectionCoords(null)}>✕</button>
                </div>
                <p className="coords-text">Position: X: {(injectionCoords?.x || 0).toFixed(1)}m, Y: {(injectionCoords?.y || 0).toFixed(1)}m</p>
                <div className="form-group select">
                  <label>Initial Behavioral State</label>
                  <select value={injectState} onChange={e => setInjectState(Number(e.target.value))}>
                    <option value={0}>Moving Normal</option>
                    <option value={1}>Slowing Down</option>
                    <option value={2}>Going Opposite</option>
                    <option value={3}>Stopped Suddenly</option>
                    <option value={4}>Aggressive Charge</option>
                  </select>
                </div>
                <button className="btn-primary btn-sm w-full" onClick={injectAnomaly}>Inject Now</button>
              </div>
            ) : selectedAgent ? (
              <div className="agent-details-widget">
                <div className="widget-header">
                  <h4>Agent Details (ID: {selectedAgent.id})</h4>
                  <button className="btn-close" onClick={() => setSelectedAgent(null)}>✕</button>
                </div>
                <table className="details-table">
                  <tbody>
                    <tr>
                      <td>Role Type</td>
                      <td className={selectedAgent?.type === 'anomaly' ? 'text-danger font-bold' : 'text-normal font-bold'}>
                        {selectedAgent?.type === 'anomaly' ? 'CEDRL Anomaly (Tier 2)' : 'EnvSocial-Diff (Tier 1)'}
                      </td>
                    </tr>
                    {selectedAgent?.group_id > 0 && (
                      <tr>
                        <td>Group Connection</td>
                        <td className="text-normal font-bold">Group #{selectedAgent?.group_id}</td>
                      </tr>
                    )}
                    <tr>
                      <td>Position</td>
                      <td>X: {(selectedAgent?.x || 0).toFixed(1)}m, Y: {(selectedAgent?.y || 0).toFixed(1)}m</td>
                    </tr>
                    <tr>
                      <td>Velocity</td>
                      <td>Vx: {(selectedAgent?.vx || 0).toFixed(2)}m/s, Vy: {(selectedAgent?.vy || 0).toFixed(2)}m/s</td>
                    </tr>
                    <tr>
                      <td>Psychological state</td>
                      <td className={
                        selectedAgent?.reaction === 'panicked' ? 'text-panicked font-bold' : 
                        selectedAgent?.reaction === 'annoyed' ? 'text-annoyed font-bold' : 
                        selectedAgent?.reaction === 'talking' ? 'text-talking font-bold' :
                        selectedAgent?.reaction === 'fighting' ? 'text-fighting font-bold' : 'text-normal'
                      }>
                        {(selectedAgent?.reaction || 'normal').toUpperCase()}
                      </td>
                    </tr>
                    {selectedAgent?.type === 'anomaly' && (
                      <tr>
                        <td>Current Behavior</td>
                        <td className="text-danger font-bold">{selectedAgent?.state}</td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="empty-details">
                <p>Click on an agent to inspect details, or click empty space to place an anomaly.</p>
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
