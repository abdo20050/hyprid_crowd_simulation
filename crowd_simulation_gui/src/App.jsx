import { useState, useEffect, useRef, useCallback } from 'react';
import {
  Alert,
  AppBar,
  Box,
  Button,
  IconButton,
  ThemeProvider,
  Toolbar,
  Tooltip,
  Typography,
} from '@mui/material';
import {
  Brightness4,
  Brightness7,
  CropSquare,
  Hexagon,
  NearMe,
  Pause,
  PlayArrow,
  SkipNext,
  Backspace,
  PanoramaFishEye,
  Square,
} from '@mui/icons-material';
import CssBaseline from '@mui/material/CssBaseline';
import theme, { PEDFLOW } from './theme';
import SimulationCanvas from './components/SimulationCanvas';
import PropertiesPanel from './components/PropertiesPanel';

const BACKEND_URL = 'http://localhost:8000';

const LEGEND = [
  { label: 'Normal', color: PEDFLOW.cyan },
  { label: 'Annoyed', color: PEDFLOW.magenta },
  { label: 'Panicked', color: PEDFLOW.yellow },
  { label: 'Talking', color: PEDFLOW.purple },
  { label: 'Fighting', color: PEDFLOW.red },
  { label: 'Anomaly', color: PEDFLOW.red },
];

function App() {
  const [emitterActive, setEmitterActive] = useState(true);
  const [spawnInterval, setSpawnInterval] = useState(4);
  const [maxAgents, setMaxAgents] = useState(35);
  const [disturberRatio, setDisturberRatio] = useState(0.2);
  const [numInitialFillers, setNumInitialFillers] = useState(8);
  const [numInitialAnomalies, setNumInitialAnomalies] = useState(2);
  const [groupingRatio, setGroupingRatio] = useState(0.3);
  const [groupSize, setGroupSize] = useState(3);
  const [cohesionStrength, setCohesionStrength] = useState(0.8);
  const [anomalyGroupingRatio, setAnomalyGroupingRatio] = useState(0.0);
  const [anomalyGroupSize, setAnomalyGroupSize] = useState(2);
  const [weightMovingNormal, setWeightMovingNormal] = useState(0.2);
  const [weightSlowingDown, setWeightSlowingDown] = useState(0.2);
  const [weightGoingOpposite, setWeightGoingOpposite] = useState(0.2);
  const [weightStoppedSuddenly, setWeightStoppedSuddenly] = useState(0.2);
  const [weightAggressiveCharge, setWeightAggressiveCharge] = useState(0.2);
  const [weightSocialTalking, setWeightSocialTalking] = useState(0.2);

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentStep, setCurrentStep] = useState(0);
  const [simTime, setSimTime] = useState(0.0);
  const [collisions, setCollisions] = useState(0);
  const [metrics, setMetrics] = useState({ normal: 0, panicked: 0, annoyed: 0, fighting: 0, talking: 0 });
  const [agents, setAgents] = useState([]);
  const [agentsSpawned, setAgentsSpawned] = useState(0);
  const [history, setHistory] = useState([]);

  const [cursorPos, setCursorPos] = useState({ x: 0, y: 0 });
  const [injectionCoords, setInjectionCoords] = useState(null);
  const [selectedAgent, setSelectedAgent] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);
  const [isLightBg, setIsLightBg] = useState(false);
  const [drawingTool, setDrawingTool] = useState('select');

  const [walkableArea, setWalkableArea] = useState({ x1: 1, y1: 10, x2: 29, y2: 20 });
  const [walkablePolygons, setWalkablePolygons] = useState([]);
  const [obstacles, setObstacles] = useState([]);
  const [obstaclesModified, setObstaclesModified] = useState(false);
  const [emitterPos, setEmitterPos] = useState({ x: 3, y: 15 });
  const [goalPos, setGoalPos] = useState({ x: 27, y: 15 });
  const [anomalyArea, setAnomalyArea] = useState({ x1: 15, y1: 11, x2: 22, y2: 19 });

  const [activeTab, setActiveTab] = useState(0);
  const [isBatchRunning, setIsBatchRunning] = useState(false);
  const [batchResults, setBatchResults] = useState(null);
  const [replayRunIndex, setReplayRunIndex] = useState(null);
  const [replayFrameIndex, setReplayFrameIndex] = useState(0);
  const [isReplayPlaying, setIsReplayPlaying] = useState(false);

  const intervalRef = useRef(null);
  const replayIntervalRef = useRef(null);

  const baseConfig = {
    width: 30,
    height: 30,
    walkable_x1: walkableArea.x1,
    walkable_y1: walkableArea.y1,
    walkable_x2: walkableArea.x2,
    walkable_y2: walkableArea.y2,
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
    weight_moving_normal: weightMovingNormal,
    weight_slowing_down: weightSlowingDown,
    weight_going_opposite: weightGoingOpposite,
    weight_stopped_suddenly: weightStoppedSuddenly,
    weight_aggressive_charge: weightAggressiveCharge,
    weight_social_talking: weightSocialTalking,
  };

  const applyBaseConfig = (config) => {
    if (!config) return;
    if (config.walkable_x1 !== undefined) {
      setWalkableArea({ x1: +config.walkable_x1, y1: +config.walkable_y1, x2: +config.walkable_x2, y2: +config.walkable_y2 });
    }
    if (config.emitter_active !== undefined) setEmitterActive(Boolean(config.emitter_active));
    if (config.spawn_interval !== undefined) setSpawnInterval(Number(config.spawn_interval));
    if (config.max_agents !== undefined) setMaxAgents(Number(config.max_agents));
    if (config.disturber_ratio !== undefined) setDisturberRatio(Number(config.disturber_ratio));
    if (config.num_initial_fillers !== undefined) setNumInitialFillers(Number(config.num_initial_fillers));
    if (config.num_initial_anomalies !== undefined) setNumInitialAnomalies(Number(config.num_initial_anomalies));
    if (config.grouping_ratio !== undefined) setGroupingRatio(Number(config.grouping_ratio));
    if (config.group_size !== undefined) setGroupSize(Number(config.group_size));
    if (config.cohesion_strength !== undefined) setCohesionStrength(Number(config.cohesion_strength));
  };

  const stepSim = useCallback(async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/step`, { method: 'POST' });
      if (!res.ok) throw new Error('Step request failed.');
      const data = await res.json();
      setCurrentStep(data.step);
      setSimTime(data.time);
      setCollisions(data.collisions);
      setMetrics(data.metrics);
      setAgents(data.agents);
      setAgentsSpawned(data.agents_spawned);
      setHistory((prev) => {
        const next = [...prev, { step: data.step, ...data.metrics }];
        if (next.length > 80) next.shift();
        return next;
      });
      if (selectedAgent) {
        const updated = data.agents.find((a) => a.id === selectedAgent.id);
        if (updated) setSelectedAgent(updated);
      }
    } catch (err) {
      setErrorMessage(err.message);
      setIsPlaying(false);
    }
  }, [selectedAgent]);

  const initializeSim = useCallback(async () => {
    try {
      setErrorMessage(null);
      const res = await fetch(`${BACKEND_URL}/initialize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          width: 30,
          height: 30,
          walkable_x1: walkableArea.x1,
          walkable_y1: walkableArea.y1,
          walkable_x2: walkableArea.x2,
          walkable_y2: walkableArea.y2,
          walkable_polygons: walkablePolygons.map((p) => p.vertices.flat()),
          obstacles: obstacles.map((o) => {
            if (o.type === 'rect') return { type: 'rect', x1: o.x1, y1: o.y1, x2: o.x2, y2: o.y2 };
            if (o.type === 'circle') return { type: 'circle', cx: o.cx, cy: o.cy, r: o.r };
            if (o.type === 'polygon') return { type: 'polygon', vertices: o.vertices };
            return o;
          }),
          emitter_active: emitterActive,
          spawn_interval: spawnInterval,
          max_agents: maxAgents,
          disturber_ratio: disturberRatio,
          num_initial_fillers: numInitialFillers,
          num_initial_anomalies: numInitialAnomalies,
          grouping_ratio: groupingRatio,
          group_size: groupSize,
          cohesion_strength: cohesionStrength,
        }),
      });
      if (!res.ok) throw new Error('Failed to initialize backend simulation.');
      await res.json();
      setHistory([]);
      setSelectedAgent(null);
      setInjectionCoords(null);
      setObstaclesModified(false);
      await stepSim();
    } catch (err) {
      setErrorMessage(err.message);
      setIsPlaying(false);
    }
  }, [walkableArea, walkablePolygons, obstacles, emitterActive, spawnInterval, maxAgents, disturberRatio, numInitialFillers, numInitialAnomalies, groupingRatio, groupSize, cohesionStrength, stepSim]);

  const injectAnomaly = useCallback(async (stateIdx, goal) => {
    if (!injectionCoords) return;
    try {
      const res = await fetch(`${BACKEND_URL}/inject_agent`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          x: injectionCoords.x, y: injectionCoords.y,
          goal_x: goal.x, goal_y: goal.y,
          w_comp: goal.wComp, state_idx: stateIdx,
        }),
      });
      if (!res.ok) throw new Error('Injection failed.');
      setInjectionCoords(null);
    } catch (err) {
      setErrorMessage(err.message);
    }
  }, [injectionCoords]);

  const runBatch = useCallback(async (spec) => {
    try {
      setIsPlaying(false);
      setIsBatchRunning(true);
      setErrorMessage(null);
      const res = await fetch(`${BACKEND_URL}/batch/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(spec),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Batch run failed.');
      setBatchResults(data);
      setReplayRunIndex(data.results?.[0]?.run_index || null);
      setReplayFrameIndex(0);
      setActiveTab(2);
      await stepSim();
    } catch (err) {
      setErrorMessage(err.message);
    } finally {
      setIsBatchRunning(false);
    }
  }, [stepSim]);



  useEffect(() => {
    initializeSim();
    return () => clearInterval(intervalRef.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (isPlaying) {
      intervalRef.current = setInterval(stepSim, 100);
    } else {
      clearInterval(intervalRef.current);
    }
    return () => clearInterval(intervalRef.current);
  }, [isPlaying, stepSim]);

  useEffect(() => {
    clearInterval(replayIntervalRef.current);
    if (!isReplayPlaying || !batchResults || replayRunIndex === null) return undefined;
    const run = batchResults.results.find((item) => item.run_index === replayRunIndex);
    const frameCount = run?.frames?.length || 0;
    if (frameCount < 2) return undefined;
    replayIntervalRef.current = setInterval(() => {
      setReplayFrameIndex((prev) => (prev + 1) % frameCount);
    }, 160);
    return () => clearInterval(replayIntervalRef.current);
  }, [isReplayPlaying, batchResults, replayRunIndex]);

  const replayRun = batchResults?.results?.find((item) => item.run_index === replayRunIndex);
  const replayFrame = replayRun?.frames?.[replayFrameIndex] || null;
  const displayedAgents = replayFrame ? replayFrame.agents : agents;

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <Box sx={{ display: 'flex', height: '100vh', overflow: 'hidden', flexDirection: 'column', bgcolor: PEDFLOW.bg }}>
        {/* Top Bar */}
        <AppBar position="static" elevation={0} sx={{ background: PEDFLOW.panel, borderBottom: `1px solid ${PEDFLOW.border}`, height: 40, minHeight: 40 }}>
          <Toolbar variant="dense" sx={{ minHeight: 40, px: 1.5, gap: 1 }}>
            <Typography variant="h6" noWrap sx={{ fontWeight: 700, color: PEDFLOW.text, fontSize: '13px' }}>
              Crowd Simulator
            </Typography>
            <Box sx={{ width: 1, height: 20, bgcolor: PEDFLOW.border }} />
            <Tooltip title={isPlaying ? 'Pause' : 'Play'}>
              <IconButton size="small" onClick={() => setIsPlaying(!isPlaying)} sx={{ color: isPlaying ? PEDFLOW.text : PEDFLOW.green }}>
                {isPlaying ? <Pause fontSize="small" /> : <PlayArrow fontSize="small" />}
              </IconButton>
            </Tooltip>
            <Tooltip title="Single Step">
              <IconButton size="small" onClick={stepSim} disabled={isPlaying} sx={{ color: PEDFLOW.text }}>
                <SkipNext fontSize="small" />
              </IconButton>
            </Tooltip>
            <Box sx={{ flex: 1 }} />
            <Typography variant="caption" sx={{ color: PEDFLOW.textMuted, fontFamily: 'monospace', fontSize: '11px' }}>
              Step {currentStep} | {simTime.toFixed(1)}s | {agents.length} agents | {collisions} collisions
            </Typography>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, ml: 1 }}>
              {LEGEND.map((item) => (
                <Box key={item.label} sx={{ display: 'flex', alignItems: 'center', gap: 0.4 }}>
                  <Box sx={{ width: 6, height: 6, borderRadius: '50%', backgroundColor: item.color }} />
                  <Typography variant="caption" sx={{ color: PEDFLOW.textMuted, fontSize: '10px' }}>{item.label}</Typography>
                </Box>
              ))}
            </Box>
            <Tooltip title={isLightBg ? 'Dark mode' : 'Light mode'}>
              <IconButton size="small" onClick={() => setIsLightBg(!isLightBg)} sx={{ color: PEDFLOW.text }}>
                {isLightBg ? <Brightness4 fontSize="small" /> : <Brightness7 fontSize="small" />}
              </IconButton>
            </Tooltip>
          </Toolbar>
        </AppBar>

        {errorMessage && (
          <Box sx={{ px: 2, pt: 1 }}>
            <Alert severity="error" variant="filled" onClose={() => setErrorMessage(null)} action={<Button color="inherit" size="small" onClick={initializeSim}>Retry</Button>}>
              {errorMessage}
            </Alert>
          </Box>
        )}

        {obstaclesModified && (
          <Box sx={{ px: 2, pt: 1 }}>
            <Alert severity="warning" variant="filled" action={<Button color="inherit" size="small" onClick={initializeSim}>Apply Now</Button>}>
              Obstacles changed — click Initialize to apply before running
            </Alert>
          </Box>
        )}

        {/* Main Area: Toolbar | Canvas | Properties */}
        <Box sx={{ display: 'flex', flex: 1, minHeight: 0 }}>
          {/* Left Toolbar */}
          <Box sx={{ width: 44, flexShrink: 0, bgcolor: PEDFLOW.panel, borderRight: `1px solid ${PEDFLOW.border}`, display: 'flex', flexDirection: 'column', alignItems: 'center', py: 1, gap: 0.5 }}>
            {[
              { id: 'select', icon: <NearMe fontSize="small" />, tip: 'Select / Inspect (V)', group: 'walk' },
              { id: 'rect', icon: <CropSquare fontSize="small" />, tip: 'Draw Walkable Rect (R)', group: 'walk' },
              { id: 'polygon', icon: <Hexagon fontSize="small" />, tip: 'Draw Walkable Polygon (P)', group: 'walk' },
              { id: 'eraser', icon: <Backspace fontSize="small" />, tip: 'Eraser — remove polygon (E)', group: 'walk' },
              null, // divider
              { id: 'obs_rect', icon: <Square fontSize="small" />, tip: 'Obstacle Rectangle (Shift+R)', group: 'obs' },
              { id: 'obs_circle', icon: <PanoramaFishEye fontSize="small" />, tip: 'Obstacle Circle (Shift+C)', group: 'obs' },
              { id: 'obs_polygon', icon: <Hexagon fontSize="small" />, tip: 'Obstacle Polygon (Shift+P)', group: 'obs' },
            ].map((tool, i) => tool === null ? (
              <Box key={`div-${i}`} sx={{ width: 20, height: 1, bgcolor: PEDFLOW.border, my: 0.5 }} />
            ) : (
              <Tooltip key={tool.id} title={tool.tip} placement="right">
                <IconButton
                  size="small"
                  onClick={() => setDrawingTool(tool.id)}
                  sx={{
                    width: 32, height: 32,
                    color: drawingTool === tool.id ? (tool.group === 'obs' ? PEDFLOW.red : PEDFLOW.green) : PEDFLOW.textMuted,
                    bgcolor: drawingTool === tool.id ? (tool.group === 'obs' ? 'rgba(239,68,68,0.12)' : 'rgba(34,197,94,0.12)') : 'transparent',
                    '&:hover': { bgcolor: drawingTool === tool.id ? (tool.group === 'obs' ? 'rgba(239,68,68,0.2)' : 'rgba(34,197,94,0.2)') : 'rgba(255,255,255,0.06)' },
                  }}
                >
                  {tool.icon}
                </IconButton>
              </Tooltip>
            ))}
          </Box>

          {/* Canvas */}
          <SimulationCanvas
            agents={displayedAgents}
            walkableArea={walkableArea}
            walkablePolygons={walkablePolygons}
            obstacles={obstacles}
            emitterPos={emitterPos}
            goalPos={goalPos}
            anomalyArea={anomalyArea}
            injectionCoords={injectionCoords}
            selectedAgent={selectedAgent}
            drawingTool={drawingTool}
            isLightBg={isLightBg}
            cursorPos={cursorPos}
            onCursorMove={(x, y) => setCursorPos({ x, y })}
            onAgentClick={(agent) => { setSelectedAgent(agent); setInjectionCoords(null); }}
            onEmptyClick={(x, y) => { setInjectionCoords({ x, y }); setSelectedAgent(null); }}
            onWalkableChange={setWalkableArea}
            onPolygonsChange={setWalkablePolygons}
            onObstaclesChange={(v) => { setObstaclesModified(true); setObstacles(v); }}
            onEmitterChange={setEmitterPos}
            onGoalChange={setGoalPos}
          />

          {/* Right Properties Panel */}
          <PropertiesPanel
            activeTab={activeTab}
            setActiveTab={setActiveTab}
            baseConfig={baseConfig}
            applyBaseConfig={applyBaseConfig}
            onInitialize={initializeSim}
            emitterActive={emitterActive}
            setEmitterActive={setEmitterActive}
            spawnInterval={spawnInterval}
            setSpawnInterval={setSpawnInterval}
            maxAgents={maxAgents}
            setMaxAgents={setMaxAgents}
            disturberRatio={disturberRatio}
            setDisturberRatio={setDisturberRatio}
            numInitialFillers={numInitialFillers}
            setNumInitialFillers={setNumInitialFillers}
            numInitialAnomalies={numInitialAnomalies}
            setNumInitialAnomalies={setNumInitialAnomalies}
            groupingRatio={groupingRatio}
            setGroupingRatio={setGroupingRatio}
            groupSize={groupSize}
            setGroupSize={setGroupSize}
            cohesionStrength={cohesionStrength}
            setCohesionStrength={setCohesionStrength}
            anomalyGroupingRatio={anomalyGroupingRatio}
            setAnomalyGroupingRatio={setAnomalyGroupingRatio}
            anomalyGroupSize={anomalyGroupSize}
            setAnomalyGroupSize={setAnomalyGroupSize}
            weightMovingNormal={weightMovingNormal}
            setWeightMovingNormal={setWeightMovingNormal}
            weightSlowingDown={weightSlowingDown}
            setWeightSlowingDown={setWeightSlowingDown}
            weightGoingOpposite={weightGoingOpposite}
            setWeightGoingOpposite={setWeightGoingOpposite}
            weightStoppedSuddenly={weightStoppedSuddenly}
            setWeightStoppedSuddenly={setWeightStoppedSuddenly}
            weightAggressiveCharge={weightAggressiveCharge}
            setWeightAggressiveCharge={setWeightAggressiveCharge}
            weightSocialTalking={weightSocialTalking}
            setWeightSocialTalking={setWeightSocialTalking}
            walkableArea={walkableArea}
            setWalkableArea={setWalkableArea}
            walkablePolygons={walkablePolygons}
            setWalkablePolygons={setWalkablePolygons}
            obstacles={obstacles}
            setObstacles={(v) => { setObstaclesModified(true); setObstacles(v); }}
            anomalyArea={anomalyArea}
            setAnomalyArea={setAnomalyArea}
            drawingTool={drawingTool}
            setDrawingTool={setDrawingTool}
            cursorPos={cursorPos}
            currentStep={currentStep}
            simTime={simTime}
            collisions={collisions}
            metrics={metrics}
            agents={agents}
            agentsSpawned={agentsSpawned}
            history={history}
            selectedAgent={selectedAgent}
            injectionCoords={injectionCoords}
            onInject={injectAnomaly}
            onDismissInjection={() => setInjectionCoords(null)}
            onCloseSelectedAgent={() => setSelectedAgent(null)}
            onRunBatch={runBatch}
            isBatchRunning={isBatchRunning}
            batchResults={batchResults}
            replayRunIndex={replayRunIndex}
            setReplayRunIndex={setReplayRunIndex}
            replayFrameIndex={replayFrameIndex}
            setReplayFrameIndex={setReplayFrameIndex}
            isReplayPlaying={isReplayPlaying}
            setIsReplayPlaying={setIsReplayPlaying}
            onLoadResults={(data) => { setBatchResults(data); setReplayRunIndex(data.results?.[0]?.run_index || null); setReplayFrameIndex(0); }}
          />
        </Box>
      </Box>
    </ThemeProvider>
  );
}

export default App;
