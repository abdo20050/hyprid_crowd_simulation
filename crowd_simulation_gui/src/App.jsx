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
          zone_grid: zoneGrid
        })
      });
      if (!res.ok) throw new Error("Step request failed.");
      const data = await res.json();
      
      setCurrentStep(data.step);
      setSimTime(data.time);
      setCollisions(data.collisions);
      setMetrics(data.metrics);
      setAgents(data.agents);

      // Append to chart history (keep last 80 steps)
      setHistory(prev => {
        const next = [...prev, {
          step: data.step,
          panicked: data.metrics.panicked,
          annoyed: data.metrics.annoyed,
          normal: data.metrics.normal,
          fighting: data.metrics.fighting,
          talking: data.metrics.talking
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
      await stepSim();
      if (active) {
        timeoutId = setTimeout(loop, 100); // Step every 100ms after previous step resolves
      }
    };

    if (isPlaying) {
      loop();
    }

    return () => {
      active = false;
      if (timeoutId) clearTimeout(timeoutId);
    };
  }, [isPlaying]);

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
    if (history.length === 0) return '';
    const chartW = 350;
    const chartH = 150;
    const maxVal = Math.max(...history.map(h => Math.max(h.panicked, h.annoyed, h.normal, h.fighting || 0, h.talking || 0, 10)), 15);
    
    return history.map((h, i) => {
      const x = (i / (history.length - 1)) * chartW;
      const y = chartH - (h[key] / maxVal) * chartH;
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
            <span className="metric-tag">Time: <strong>{simTime.toFixed(1)}s</strong></span>
            <span className="metric-tag">Collisions: <strong>{collisions}</strong></span>
          </div>
        </div>

        <div className="toolbar-section controls">
          <button className="btn-primary" onClick={initializeSim}>🔄 Reset & Initialize</button>
          <button className={`btn-control ${isPlaying ? 'active' : ''}`} onClick={() => setIsPlaying(prev => !prev)}>
            {isPlaying ? '⏸️ Pause' : '▶️ Play Sim'}
          </button>
          <button className="btn-control btn-secondary" onClick={stepSim} disabled={isPlaying}>
            ⏭️ Single Step
          </button>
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
          
          <div className="form-group">
            <label>Spawn Interval (Steps): <span>{spawnInterval}</span></label>
            <input type="range" min="2" max="15" value={spawnInterval} onChange={e => setSpawnInterval(Number(e.target.value))} />
          </div>

          <div className="form-group">
            <label>Max Crowd Size: <span>{maxAgents}</span></label>
            <input type="range" min="10" max="60" value={maxAgents} onChange={e => setMaxAgents(Number(e.target.value))} />
          </div>

          <div className="form-group">
            <label>Anomaly Ratio: <span>{Math.round(disturberRatio * 100)}%</span></label>
            <input type="range" min="0.0" max="0.5" step="0.05" value={disturberRatio} onChange={e => setDisturberRatio(Number(e.target.value))} />
          </div>

          <div className="form-row">
            <div className="form-group inline">
              <label>Initial Fillers</label>
              <input type="number" min="0" max="30" value={numInitialFillers} onChange={e => setNumInitialFillers(Number(e.target.value))} />
            </div>
            <div className="form-group inline">
              <label>Initial Anomalies</label>
              <input type="number" min="0" max="10" value={numInitialAnomalies} onChange={e => setNumInitialAnomalies(Number(e.target.value))} />
            </div>
          </div>

          <hr className="divider" />
          <h3>Group Setup</h3>

          <div className="form-group">
            <label>Grouping Ratio: <span>{Math.round(groupingRatio * 100)}%</span></label>
            <input type="range" min="0.0" max="1.0" step="0.1" value={groupingRatio} onChange={e => setGroupingRatio(Number(e.target.value))} />
          </div>

          <div className="form-group">
            <label>Group Size: <span>{groupSize}</span></label>
            <input type="range" min="2" max="5" value={groupSize} onChange={e => setGroupSize(Number(e.target.value))} />
          </div>

          <div className="form-group">
            <label>Cohesion Strength: <span>{cohesionStrength.toFixed(1)}</span></label>
            <input type="range" min="0.0" max="2.0" step="0.2" value={cohesionStrength} onChange={e => setCohesionStrength(Number(e.target.value))} />
          </div>

          <hr className="divider" />
          <h3>Smart Agent Grouping</h3>

          <div className="form-group">
            <label>Anomaly Grouping Ratio: <span>{Math.round(anomalyGroupingRatio * 100)}%</span></label>
            <input type="range" min="0.0" max="1.0" step="0.1" value={anomalyGroupingRatio} onChange={e => setAnomalyGroupingRatio(Number(e.target.value))} />
          </div>

          <div className="form-group">
            <label>Anomaly Group Size: <span>{anomalyGroupSize}</span></label>
            <input type="range" min="2" max="5" value={anomalyGroupSize} onChange={e => setAnomalyGroupSize(Number(e.target.value))} />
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
            <label>Normal Path Weight: <span>{weightNormal}</span></label>
            <input type="range" min="0" max="1" step="0.1" value={weightNormal} onChange={e => setWeightNormal(Number(e.target.value))} />
          </div>

          <div className="form-group">
            <label>Slowing Down Weight: <span>{weightSlowing}</span></label>
            <input type="range" min="0" max="1" step="0.1" value={weightSlowing} onChange={e => setWeightSlowing(Number(e.target.value))} />
          </div>

          <div className="form-group">
            <label>Opposite Direction Weight: <span>{weightOpposite}</span></label>
            <input type="range" min="0" max="1" step="0.1" value={weightOpposite} onChange={e => setWeightOpposite(Number(e.target.value))} />
          </div>

          <div className="form-group">
            <label>Stopped Suddenly Weight: <span>{weightStopped}</span></label>
            <input type="range" min="0" max="1" step="0.1" value={weightStopped} onChange={e => setWeightStopped(Number(e.target.value))} />
          </div>

          <div className="form-group">
            <label>Aggressive Charge Weight: <span>{weightCharge}</span></label>
            <input type="range" min="0" max="1" step="0.1" value={weightCharge} onChange={e => setWeightCharge(Number(e.target.value))} />
          </div>

          <div className="form-group">
            <label>Social Talking Weight: <span>{weightTalking}</span></label>
            <input type="range" min="0" max="1" step="0.1" value={weightTalking} onChange={e => setWeightTalking(Number(e.target.value))} />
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
                      <label>Normal Path Weight: <span>{region.weight_moving_normal}</span></label>
                      <input type="range" min="0" max="1" step="0.1" value={region.weight_moving_normal} onChange={e => {
                        const val = Number(e.target.value);
                        setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_moving_normal: val } : r));
                      }} />
                    </div>

                    <div className="form-group">
                      <label>Slowing Down Weight: <span>{region.weight_slowing_down}</span></label>
                      <input type="range" min="0" max="1" step="0.1" value={region.weight_slowing_down} onChange={e => {
                        const val = Number(e.target.value);
                        setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_slowing_down: val } : r));
                      }} />
                    </div>

                    <div className="form-group">
                      <label>Opposite Direction Weight: <span>{region.weight_going_opposite}</span></label>
                      <input type="range" min="0" max="1" step="0.1" value={region.weight_going_opposite} onChange={e => {
                        const val = Number(e.target.value);
                        setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_going_opposite: val } : r));
                      }} />
                    </div>

                    <div className="form-group">
                      <label>Stopped Suddenly Weight: <span>{region.weight_stopped_suddenly}</span></label>
                      <input type="range" min="0" max="1" step="0.1" value={region.weight_stopped_suddenly} onChange={e => {
                        const val = Number(e.target.value);
                        setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_stopped_suddenly: val } : r));
                      }} />
                    </div>

                    <div className="form-group">
                      <label>Aggressive Charge Weight: <span>{region.weight_aggressive_charge}</span></label>
                      <input type="range" min="0" max="1" step="0.1" value={region.weight_aggressive_charge} onChange={e => {
                        const val = Number(e.target.value);
                        setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_aggressive_charge: val } : r));
                      }} />
                    </div>

                    <div className="form-group">
                      <label>Social Talking Weight: <span>{region.weight_social_talking}</span></label>
                      <input type="range" min="0" max="1" step="0.1" value={region.weight_social_talking} onChange={e => {
                        const val = Number(e.target.value);
                        setAnomalyRegions(prev => prev.map(r => r.id === selectedRegionId ? { ...r, weight_social_talking: val } : r));
                      }} />
                    </div>
                  </div>
                );
              })()}
            </>
          )}
        </section>

        {/* Middle Side: Simulation Viewer Canvas */}
        <section className="canvas-container">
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
              <span className="stat-value">{simTime.toFixed(1)}s</span>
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

          {/* Interactive Agent details or Inject Option */}
          <div className="details-section">
            {injectionCoords ? (
              <div className="injection-widget">
                <div className="widget-header">
                  <h4>Inject Abnormal Agent</h4>
                  <button className="btn-close" onClick={() => setInjectionCoords(null)}>✕</button>
                </div>
                <p className="coords-text">Position: X: {injectionCoords.x.toFixed(1)}m, Y: {injectionCoords.y.toFixed(1)}m</p>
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
                      <td className={selectedAgent.type === 'anomaly' ? 'text-danger font-bold' : 'text-normal font-bold'}>
                        {selectedAgent.type === 'anomaly' ? 'CEDRL Anomaly (Tier 2)' : 'EnvSocial-Diff (Tier 1)'}
                      </td>
                    </tr>
                    {selectedAgent.group_id > 0 && (
                      <tr>
                        <td>Group Connection</td>
                        <td className="text-normal font-bold">Group #{selectedAgent.group_id}</td>
                      </tr>
                    )}
                    <tr>
                      <td>Position</td>
                      <td>X: {selectedAgent.x.toFixed(1)}m, Y: {selectedAgent.y.toFixed(1)}m</td>
                    </tr>
                    <tr>
                      <td>Velocity</td>
                      <td>Vx: {selectedAgent.vx.toFixed(2)}m/s, Vy: {selectedAgent.vy.toFixed(2)}m/s</td>
                    </tr>
                    <tr>
                      <td>Psychological state</td>
                      <td className={
                        selectedAgent.reaction === 'panicked' ? 'text-panicked font-bold' : 
                        selectedAgent.reaction === 'annoyed' ? 'text-annoyed font-bold' : 
                        selectedAgent.reaction === 'talking' ? 'text-talking font-bold' :
                        selectedAgent.reaction === 'fighting' ? 'text-fighting font-bold' : 'text-normal'
                      }>
                        {selectedAgent.reaction.toUpperCase()}
                      </td>
                    </tr>
                    {selectedAgent.type === 'anomaly' && (
                      <tr>
                        <td>Current Behavior</td>
                        <td className="text-danger font-bold">{selectedAgent.state}</td>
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
