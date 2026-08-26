/* eslint-disable react/prop-types */
import React from 'react';
import {
  Box,
  Button,
  Checkbox,
  Divider,
  IconButton,
  MenuItem,
  Select,
  Slider,
  Tab,
  Tabs,
  TextField,
  Typography,
} from '@mui/material';
import {
  Close,
  Download,
  FolderOpen,
  Pause,
  PlayArrow,
  Refresh,
  Save,
  SkipNext,
  Upload,
} from '@mui/icons-material';
import PropTypes from 'prop-types';
import { PEDFLOW } from '../theme';

const SWEEP_PARAMS = [
  { key: 'disturber_ratio', label: 'Anomaly Ratio', defaultValues: '0.1, 0.2, 0.3' },
  { key: 'max_agents', label: 'Max Agents', defaultValues: '' },
  { key: 'spawn_interval', label: 'Spawn Interval', defaultValues: '' },
  { key: 'cohesion_strength', label: 'Cohesion', defaultValues: '' },
  { key: 'num_initial_anomalies', label: 'Initial Anomalies', defaultValues: '' },
];

const REACTION_META = {
  normal: { label: 'Normal', color: PEDFLOW.cyan },
  annoyed: { label: 'Annoyed', color: PEDFLOW.magenta },
  panicked: { label: 'Panicked', color: PEDFLOW.yellow },
  talking: { label: 'Talking', color: PEDFLOW.purple },
  fighting: { label: 'Fighting', color: PEDFLOW.red },
};

const STATES = [
  { value: 0, label: 'Moving Normal' },
  { value: 1, label: 'Slowing Down' },
  { value: 2, label: 'Going Opposite' },
  { value: 3, label: 'Stopped Suddenly' },
  { value: 4, label: 'Aggressive Charge' },
  { value: 5, label: 'Social Talking' },
];

const parseValues = (v) => v.split(',').map((s) => s.trim()).filter(Boolean).map((s) => { const n = Number(s); return Number.isNaN(n) ? s : n; });
const rangeVals = ({ min, max, step: inc }) => {
  const s = Number(min), e = Number(max), d = Number(inc);
  if (!Number.isFinite(s) || !Number.isFinite(e) || !Number.isFinite(d) || d <= 0) return [];
  const out = [];
  for (let v = s; v <= e + d / 1000; v += d) { out.push(+v.toFixed(6)); if (out.length > 50) break; }
  return out;
};
const dlJson = (name, data) => {
  const b = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const u = URL.createObjectURL(b);
  const a = document.createElement('a');
  a.href = u; a.download = name; a.click();
  URL.revokeObjectURL(u);
};

const Section = ({ title, children }) => (
  <Box sx={{ mb: 2 }}>
    <Typography variant="caption" sx={{ display: 'block', fontWeight: 700, color: PEDFLOW.textMuted, textTransform: 'uppercase', letterSpacing: '0.8px', fontSize: '10px', mb: 1 }}>
      {title}
    </Typography>
    {children}
  </Box>
);

Section.propTypes = { title: PropTypes.string.isRequired, children: PropTypes.node };

const SliderRow = ({ label, value, display, min, max, step, onChange }) => (
  <Box sx={{ mb: 1.5 }}>
    <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.3 }}>
      <Typography variant="caption" color="text.secondary">{label}</Typography>
      <Typography variant="caption" sx={{ fontWeight: 600 }}>{display ?? value}</Typography>
    </Box>
    <Slider size="small" min={min} max={max} step={step} value={value} onChange={(_, v) => onChange(Number(v))} sx={{ color: PEDFLOW.text, py: 0 }} />
  </Box>
);

SliderRow.propTypes = { label: PropTypes.string, value: PropTypes.number, display: PropTypes.any, min: PropTypes.number, max: PropTypes.number, step: PropTypes.number, onChange: PropTypes.func };

const Field = ({ label, value, onChange, min, max, step }) => (
  <TextField size="small" label={label} type="number" value={value} onChange={(e) => onChange(Number(e.target.value))} inputProps={{ min, max, step }} fullWidth />
);

Field.propTypes = { label: PropTypes.string, value: PropTypes.number, onChange: PropTypes.func, min: PropTypes.number, max: PropTypes.number, step: PropTypes.number };

// ─── SETUP TAB ───────────────────────────────────────────────────────────
const SetupTab = ({
  emitterActive, setEmitterActive, spawnInterval, setSpawnInterval, maxAgents, setMaxAgents,
  disturberRatio, setDisturberRatio, numInitialFillers, setNumInitialFillers,
  numInitialAnomalies, setNumInitialAnomalies, groupingRatio, setGroupingRatio,
  groupSize, setGroupSize, cohesionStrength, setCohesionStrength,
  anomalyGroupingRatio, setAnomalyGroupingRatio, anomalyGroupSize, setAnomalyGroupSize,
  weightMovingNormal, setWeightMovingNormal, weightSlowingDown, setWeightSlowingDown,
  weightGoingOpposite, setWeightGoingOpposite, weightStoppedSuddenly, setWeightStoppedSuddenly,
  weightAggressiveCharge, setWeightAggressiveCharge, weightSocialTalking, setWeightSocialTalking,
  walkableArea, setWalkableArea, walkablePolygons, setWalkablePolygons, obstacles, setObstacles, onInitialize,
  currentStep, simTime, collisions, metrics, agents, agentsSpawned,
  selectedAgent, injectionCoords, onInject, onDismissInjection, onCloseSelectedAgent, history,
}) => (
  <Box sx={{ p: 2 }}>
    <Section title="Walkable Area">
      <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 1 }}>
        {['x1', 'y1', 'x2', 'y2'].map((k) => (
          <TextField key={k} size="small" label={k.toUpperCase()} type="number"
            value={Number(walkableArea[k]).toFixed(1)}
            onChange={(e) => setWalkableArea({ ...walkableArea, [k]: Number(e.target.value) })}
            inputProps={{ step: 0.5, min: 0, max: 30 }}
          />
        ))}
      </Box>
      <Typography variant="caption" color="text.secondary" sx={{ mt: 0.5, display: 'block' }}>
        Drag corners on canvas to resize, or type coordinates above.
      </Typography>
      {walkablePolygons && walkablePolygons.length > 0 && (
        <Box sx={{ mt: 1, display: 'flex', alignItems: 'center', gap: 1 }}>
          <Typography variant="caption" sx={{ color: PEDFLOW.green, fontWeight: 600 }}>
            {walkablePolygons.length} polygon{walkablePolygons.length > 1 ? 's' : ''} drawn
          </Typography>
          <Button size="extra-small" variant="outlined" sx={{ textTransform: 'none', fontSize: '10px', py: 0, borderColor: PEDFLOW.border, color: PEDFLOW.textMuted }}
            onClick={() => setWalkablePolygons([])}>
            Clear All
          </Button>
        </Box>
      )}
    </Section>

    <Section title="Obstacles">
      {(!obstacles || obstacles.length === 0) ? (
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
          Use obstacle tools (left toolbar) to draw pillars, walls, or furniture inside the walkable area.
        </Typography>
      ) : (
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: 0.5 }}>
          {obstacles.map((obs, idx) => (
            <Box key={idx} sx={{ display: 'flex', alignItems: 'center', gap: 1, py: 0.3 }}>
              <Box sx={{ width: 8, height: 8, borderRadius: '2px', bgcolor: PEDFLOW.red, opacity: 0.6 }} />
              <Typography variant="caption" sx={{ flex: 1, color: PEDFLOW.text }}>
                {obs.type === 'rect' ? `Rect (${Math.abs(obs.x2 - obs.x1).toFixed(1)}×${Math.abs(obs.y2 - obs.y1).toFixed(1)}m)` :
                 obs.type === 'circle' ? `Circle (r=${obs.r.toFixed(1)}m)` :
                 `Polygon (${obs.vertices?.length || 0} pts)`}
              </Typography>
              <IconButton size="extra-small" sx={{ color: PEDFLOW.textMuted, p: 0 }}
                onClick={() => setObstacles(obstacles.filter((_, i) => i !== idx))}>
                <Close sx={{ fontSize: 12 }} />
              </IconButton>
            </Box>
          ))}
          <Button size="extra-small" variant="outlined" sx={{ textTransform: 'none', fontSize: '10px', py: 0, mt: 0.5, borderColor: PEDFLOW.border, color: PEDFLOW.textMuted }}
            onClick={() => setObstacles([])}>
            Clear All
          </Button>
        </Box>
      )}
    </Section>

    <Section title="Simulation">
      <SliderRow label="Spawn Interval" value={spawnInterval} min={2} max={15} onChange={setSpawnInterval} />
      <SliderRow label="Max Crowd Size" value={maxAgents} min={10} max={60} onChange={setMaxAgents} />
      <SliderRow label="Anomaly Ratio" value={disturberRatio} display={`${Math.round(disturberRatio * 100)}%`} min={0} max={0.5} step={0.05} onChange={setDisturberRatio} />
      <Box sx={{ display: 'flex', gap: 1, mb: 1.5 }}>
        <Field label="Fillers" value={numInitialFillers} onChange={setNumInitialFillers} min={0} max={30} />
        <Field label="Anomalies" value={numInitialAnomalies} onChange={setNumInitialAnomalies} min={0} max={10} />
      </Box>
      <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 1.5 }}>
        <Typography variant="caption" color="text.secondary">Emitter Active</Typography>
        <Checkbox size="small" checked={emitterActive} onChange={(e) => setEmitterActive(e.target.checked)} sx={{ p: 0.5 }} />
      </Box>
    </Section>

    <Section title="Grouping">
      <SliderRow label="Grouping Ratio" value={groupingRatio} display={`${Math.round(groupingRatio * 100)}%`} min={0} max={1} step={0.1} onChange={setGroupingRatio} />
      <SliderRow label="Group Size" value={groupSize} min={2} max={5} onChange={setGroupSize} />
      <SliderRow label="Cohesion" value={cohesionStrength} display={cohesionStrength.toFixed(1)} min={0} max={2} step={0.2} onChange={setCohesionStrength} />
    </Section>

    <Section title="Anomaly Grouping">
      <SliderRow label="Anomaly Grouping" value={anomalyGroupingRatio} display={`${Math.round(anomalyGroupingRatio * 100)}%`} min={0} max={1} step={0.1} onChange={setAnomalyGroupingRatio} />
      <SliderRow label="Anomaly Group Size" value={anomalyGroupSize} min={2} max={5} onChange={setAnomalyGroupSize} />
    </Section>

    <Section title="Anomaly State Weights">
      {[
        { label: 'Normal', value: weightMovingNormal, set: setWeightMovingNormal },
        { label: 'Slowing', value: weightSlowingDown, set: setWeightSlowingDown },
        { label: 'Opposite', value: weightGoingOpposite, set: setWeightGoingOpposite },
        { label: 'Stopped', value: weightStoppedSuddenly, set: setWeightStoppedSuddenly },
        { label: 'Charge', value: weightAggressiveCharge, set: setWeightAggressiveCharge },
        { label: 'Talking', value: weightSocialTalking, set: setWeightSocialTalking },
      ].map((w) => (
        <SliderRow key={w.label} label={w.label} value={w.value} display={w.value.toFixed(2)} min={0} max={1} step={0.05} onChange={w.set} />
      ))}
    </Section>

    <Button variant="contained" fullWidth startIcon={<Refresh />} onClick={onInitialize}
      sx={{ backgroundColor: PEDFLOW.green, color: '#fff', textTransform: 'none', mb: 2, fontWeight: 600 }}>
      Reset &amp; Initialize
    </Button>

    <Divider sx={{ my: 1.5 }} />

    <Section title="Live Metrics">
      <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 1, mb: 1.5 }}>
        {[
          { label: 'Step', val: currentStep },
          { label: 'Time', val: `${simTime.toFixed(1)}s` },
          { label: 'Collisions', val: collisions, alert: collisions > 0 },
        ].map(({ label, val, alert }) => (
          <Box key={label} sx={{ p: 1, borderRadius: 1, border: `1px solid ${alert ? 'rgba(239,68,68,0.4)' : PEDFLOW.border}`, bgcolor: alert ? 'rgba(239,68,68,0.06)' : PEDFLOW.bg, textAlign: 'center' }}>
            <Typography variant="caption" sx={{ display: 'block', color: PEDFLOW.textMuted, fontSize: '9px' }}>{label}</Typography>
            <Typography variant="subtitle2" sx={{ fontWeight: 700, color: alert ? '#ef4444' : PEDFLOW.text }}>{val}</Typography>
          </Box>
        ))}
      </Box>
      <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
        {[
          { label: 'Active', val: agents.length },
          { label: 'Spawned', val: agentsSpawned },
          { label: 'Anomalies', val: agents.filter((a) => a.type === 'anomaly').length },
        ].map(({ label, val }) => (
          <Box key={label} sx={{ flex: 1, p: 1, borderRadius: 1, border: `1px solid ${PEDFLOW.border}`, bgcolor: PEDFLOW.bg, textAlign: 'center' }}>
            <Typography variant="caption" sx={{ display: 'block', color: PEDFLOW.textMuted, fontSize: '9px' }}>{label}</Typography>
            <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>{val}</Typography>
          </Box>
        ))}
      </Box>
      <Box sx={{ display: 'flex', height: 6, borderRadius: 3, overflow: 'hidden', mb: 1 }}>
        {Object.entries(REACTION_META).map(([k, m]) => (
          <Box key={k} sx={{ width: `${(metrics[k] / Math.max(agents.length, 1)) * 100}%`, bgcolor: m.color, transition: 'width 0.2s' }} />
        ))}
      </Box>
      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1, mb: 1.5 }}>
        {Object.entries(REACTION_META).map(([k, m]) => (
          <Typography key={k} variant="caption" sx={{ color: m.color, fontSize: '10px', fontWeight: 600 }}>{m.label}: {metrics[k]}</Typography>
        ))}
      </Box>
      {history.length > 1 && (
        <svg width="100%" height="60" viewBox="0 0 300 60" preserveAspectRatio="none" style={{ display: 'block', mb: 1.5 }}>
          {Object.entries(REACTION_META).map(([k, m]) => {
            const max = Math.max(...history.map((h) => h[k] || 0), 10);
            return <polyline key={k} fill="none" stroke={m.color} strokeWidth="1.5" points={history.map((h, i) => `${(i / (history.length - 1)) * 300},${60 - (h[k] / max) * 60}`).join(' ')} />;
          })}
        </svg>
      )}
    </Section>

    {/* Injection or Agent details */}
    {injectionCoords ? (
      <InjectWidget injectionCoords={injectionCoords} onInject={onInject} onDismiss={onDismissInjection} />
    ) : selectedAgent ? (
      <AgentWidget agent={selectedAgent} onClose={onCloseSelectedAgent} />
    ) : (
      <Box sx={{ p: 1.5, border: `1px dashed ${PEDFLOW.border}`, borderRadius: 1, textAlign: 'center' }}>
        <Typography variant="caption" color="text.secondary">Click agent to inspect, or click empty space to inject anomaly.</Typography>
      </Box>
    )}
  </Box>
);

// ─── INJECT WIDGET ───────────────────────────────────────────────────────
const InjectWidget = ({ injectionCoords, onInject, onDismiss }) => {
  const [state, setState] = React.useState(3);
  const [gx, setGx] = React.useState(27);
  const [gy, setGy] = React.useState(15);
  const [wc, setWc] = React.useState(1.0);
  return (
    <Box sx={{ p: 1.5, border: `1px solid ${PEDFLOW.border}`, borderRadius: 1, bgcolor: PEDFLOW.bg }}>
      <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
        <Typography variant="caption" sx={{ fontWeight: 700 }}>Inject Anomaly</Typography>
        <IconButton size="small" onClick={onDismiss}><Close fontSize="small" /></IconButton>
      </Box>
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 1 }}>
        ({injectionCoords.x.toFixed(1)}, {injectionCoords.y.toFixed(1)})
      </Typography>
      <Select size="small" fullWidth value={state} onChange={(e) => setState(Number(e.target.value))} sx={{ mb: 1 }}>
        {STATES.map((s) => <MenuItem key={s.value} value={s.value}>{s.label}</MenuItem>)}
      </Select>
      <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
        <TextField size="small" label="Goal X" type="number" value={gx} onChange={(e) => setGx(Number(e.target.value))} inputProps={{ step: 0.5 }} fullWidth />
        <TextField size="small" label="Goal Y" type="number" value={gy} onChange={(e) => setGy(Number(e.target.value))} inputProps={{ step: 0.5 }} fullWidth />
      </Box>
      <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.5 }}>
        <Typography variant="caption" color="text.secondary">w_comp</Typography>
        <Typography variant="caption" sx={{ fontWeight: 600 }}>{wc.toFixed(1)}</Typography>
      </Box>
      <Slider size="small" min={0} max={1} step={0.1} value={wc} onChange={(_, v) => setWc(v)} sx={{ color: PEDFLOW.red, py: 0, mb: 1 }} />
      <Button variant="contained" fullWidth startIcon={<PlayArrow />}
        onClick={() => onInject(state, { x: gx, y: gy, wComp: wc })}
        sx={{ backgroundColor: PEDFLOW.red, color: '#fff', textTransform: 'none', fontWeight: 600 }}>
        Inject
      </Button>
    </Box>
  );
};

InjectWidget.propTypes = { injectionCoords: PropTypes.object, onInject: PropTypes.func, onDismiss: PropTypes.func };

// ─── AGENT WIDGET ────────────────────────────────────────────────────────
const AgentWidget = ({ agent, onClose }) => (
  <Box sx={{ p: 1.5, border: `1px solid ${PEDFLOW.border}`, borderRadius: 1, bgcolor: PEDFLOW.bg }}>
    <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
      <Typography variant="caption" sx={{ fontWeight: 700 }}>Agent #{agent.id}</Typography>
      <IconButton size="small" onClick={onClose}><Close fontSize="small" /></IconButton>
    </Box>
    {[
      { l: 'Role', v: agent.type === 'anomaly' ? 'CEDRL Anomaly' : 'EnvSocial-Diff', c: agent.type === 'anomaly' ? PEDFLOW.red : PEDFLOW.text },
      { l: 'Position', v: `(${agent.x.toFixed(1)}, ${agent.y.toFixed(1)})` },
      { l: 'Velocity', v: `(${agent.vx.toFixed(2)}, ${agent.vy.toFixed(2)})` },
      { l: 'Reaction', v: (agent.reaction || '').toUpperCase(), c: REACTION_META[agent.reaction]?.color },
      agent.type === 'filler' && agent.distraction ? { l: 'Distraction', v: agent.distraction, c: agent.distraction !== 'Normal Walker' ? PEDFLOW.yellow : PEDFLOW.text } : null,
      agent.type === 'anomaly' ? { l: 'Behavior', v: agent.state, c: PEDFLOW.red } : null,
      agent.group_id > 0 ? { l: 'Group', v: `#${agent.group_id}` } : null,
    ].filter(Boolean).map(({ l, v, c }) => (
      <Box key={l} sx={{ display: 'flex', justifyContent: 'space-between', py: 0.4, borderBottom: `1px solid ${PEDFLOW.border}` }}>
        <Typography variant="caption" color="text.secondary">{l}</Typography>
        <Typography variant="caption" sx={{ fontWeight: 600, color: c || PEDFLOW.text }}>{v}</Typography>
      </Box>
    ))}
  </Box>
);

AgentWidget.propTypes = { agent: PropTypes.object, onClose: PropTypes.func };

// ─── BATCH TAB ───────────────────────────────────────────────────────────
const BatchTab = ({
  baseConfig, anomalyArea, setAnomalyArea, onRunBatch, isBatchRunning,
  onLoadResults, applyBaseConfig,
}) => {
  const [sweeps, setSweeps] = React.useState(
    Object.fromEntries(SWEEP_PARAMS.map((f) => [f.key, { enabled: f.key === 'disturber_ratio', mode: 'values', values: f.defaultValues, min: '', max: '', step: '' }]))
  );
  const [steps, setSteps] = React.useState(120);
  const [runs, setRuns] = React.useState(2);
  const [anomalies, setAnomalies] = React.useState(3);
  const [aState, setAState] = React.useState(3);
  const [seed, setSeed] = React.useState('');
  const [recFrames, setRecFrames] = React.useState(true);
  const [frameInt, setFrameInt] = React.useState(5);
  const specRef = React.useRef(null);
  const resultsRef = React.useRef(null);

  const update = (k, p) => setSweeps((prev) => ({ ...prev, [k]: { ...prev[k], ...p } }));

  const buildSpec = () => {
    const pr = {};
    SWEEP_PARAMS.forEach((f) => {
      const s = sweeps[f.key];
      if (!s.enabled) return;
      const vals = s.mode === 'range' ? rangeVals(s) : parseValues(s.values || '');
      if (vals.length) pr[f.key] = vals;
    });
    return {
      base_config: baseConfig, parameter_ranges: pr, steps, runs_per_combo: runs,
      anomaly_area: anomalyArea, anomalies_per_run: anomalies, anomaly_state_idx: aState,
      anomaly_goal_x: baseConfig.walkable_x2 - 1.2,
      anomaly_goal_y: (baseConfig.walkable_y1 + baseConfig.walkable_y2) / 2,
      anomaly_w_comp: 1, seed: seed === '' ? null : Number(seed),
      record_frames: recFrames, frame_interval: frameInt,
    };
  };

  const importSpec = async (e) => {
    const f = e.target.files?.[0]; if (!f) return;
    const s = JSON.parse(await f.text());
    setSteps(Number(s.steps || 120));
    setRuns(Number(s.runs_per_combo || 1));
    setAnomalies(Number(s.anomalies_per_run || 0));
    setAState(Number(s.anomaly_state_idx || 3));
    setRecFrames(s.record_frames !== false);
    setFrameInt(Number(s.frame_interval || 5));
    setSeed(s.seed === null || s.seed === undefined ? '' : String(s.seed));
    if (s.anomaly_area) setAnomalyArea(s.anomaly_area);
    const next = { ...sweeps };
    Object.entries(s.parameter_ranges || {}).forEach(([k, v]) => { if (next[k]) next[k] = { ...next[k], enabled: true, mode: 'values', values: v.join(', ') }; });
    setSweeps(next);
    applyBaseConfig(s.base_config);
    e.target.value = '';
  };

  const nCombos = Object.values(buildSpec().parameter_ranges).reduce((t, v) => t * Math.max(v.length, 1), 1);

  return (
    <Box sx={{ p: 2 }}>
      <Section title="Sweep Parameters">
        {SWEEP_PARAMS.map((f) => {
          const s = sweeps[f.key];
          return (
            <Box key={f.key} sx={{ mb: 1 }}>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5, mb: s.enabled ? 0.5 : 0 }}>
                <Checkbox size="small" checked={s.enabled} onChange={(e) => update(f.key, { enabled: e.target.checked })} sx={{ p: 0.25 }} />
                <Typography variant="caption" sx={{ flex: 1, fontWeight: 600 }}>{f.label}</Typography>
                {s.enabled && (
                  <Select size="small" value={s.mode} onChange={(e) => update(f.key, { mode: e.target.value })} sx={{ minWidth: 72, fontSize: '11px' }}>
                    <MenuItem value="values">List</MenuItem>
                    <MenuItem value="range">Range</MenuItem>
                  </Select>
                )}
              </Box>
              {s.enabled && s.mode === 'values' && (
                <TextField size="small" placeholder="0.1, 0.2, 0.3" value={s.values} onChange={(e) => update(f.key, { values: e.target.value })} fullWidth />
              )}
              {s.enabled && s.mode === 'range' && (
                <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 0.5 }}>
                  <TextField size="small" label="Min" type="number" value={s.min} onChange={(e) => update(f.key, { min: e.target.value })} />
                  <TextField size="small" label="Max" type="number" value={s.max} onChange={(e) => update(f.key, { max: e.target.value })} />
                  <TextField size="small" label="Step" type="number" value={s.step} onChange={(e) => update(f.key, { step: e.target.value })} />
                </Box>
              )}
            </Box>
          );
        })}
      </Section>

      <Section title="Run Config">
        <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 1, mb: 1 }}>
          <TextField size="small" label="Steps" type="number" value={steps} onChange={(e) => setSteps(Number(e.target.value))} />
          <TextField size="small" label="Replicates" type="number" value={runs} onChange={(e) => setRuns(Number(e.target.value))} />
          <TextField size="small" label="Anomalies" type="number" value={anomalies} onChange={(e) => setAnomalies(Number(e.target.value))} />
          <TextField size="small" label="State" type="number" value={aState} onChange={(e) => setAState(Number(e.target.value))} />
        </Box>
        <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 1, mb: 1 }}>
          <TextField size="small" label="Seed" type="number" value={seed} onChange={(e) => setSeed(e.target.value)} />
          <TextField size="small" label="Frame interval" type="number" value={frameInt} onChange={(e) => setFrameInt(Number(e.target.value))} disabled={!recFrames} />
        </Box>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 1 }}>
          <Typography variant="caption" color="text.secondary">Record frames</Typography>
          <Checkbox size="small" checked={recFrames} onChange={(e) => setRecFrames(e.target.checked)} sx={{ p: 0.5 }} />
        </Box>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 1 }}>
          Estimated runs: {nCombos * runs}
        </Typography>
      </Section>

      <Button variant="contained" fullWidth startIcon={<PlayArrow />} disabled={isBatchRunning} onClick={() => onRunBatch(buildSpec())}
        sx={{ backgroundColor: PEDFLOW.green, color: '#fff', textTransform: 'none', mb: 1.5, fontWeight: 600 }}>
        {isBatchRunning ? 'Running...' : 'Run Batch'}
      </Button>

      <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
        <Button size="small" variant="outlined" startIcon={<Upload />} onClick={() => specRef.current?.click()} sx={{ flex: 1, textTransform: 'none' }}>Import Spec</Button>
        <Button size="small" variant="outlined" startIcon={<Download />} onClick={() => dlJson('batch_spec.json', buildSpec())} sx={{ flex: 1, textTransform: 'none' }}>Export Spec</Button>
        <input ref={specRef} type="file" accept="application/json" hidden onChange={importSpec} />
      </Box>
      <Box sx={{ display: 'flex', gap: 1 }}>
        <Button size="small" variant="outlined" startIcon={<FolderOpen />} onClick={() => resultsRef.current?.click()} sx={{ flex: 1, textTransform: 'none' }}>Load Results</Button>
        <Button size="small" variant="outlined" startIcon={<Save />} onClick={() => dlJson('batch_results.json', null)} sx={{ flex: 1, textTransform: 'none' }}>Save Results</Button>
        <input ref={resultsRef} type="file" accept="application/json" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) f.text().then((t) => onLoadResults(JSON.parse(t))); e.target.value = ''; }} />
      </Box>
    </Box>
  );
};

BatchTab.propTypes = {
  baseConfig: PropTypes.object, anomalyArea: PropTypes.object, setAnomalyArea: PropTypes.func,
  walkableArea: PropTypes.object, onRunBatch: PropTypes.func, isBatchRunning: PropTypes.bool,
  onLoadResults: PropTypes.func, applyBaseConfig: PropTypes.func,
};

// ─── REPLAY TAB ──────────────────────────────────────────────────────────
const ReplayTab = ({
  batchResults, replayRunIndex, setReplayRunIndex,
  replayFrameIndex, setReplayFrameIndex,
  isReplayPlaying, setIsReplayPlaying,
}) => {
  const runs = batchResults?.results || [];
  const run = runs.find((r) => r.run_index === replayRunIndex);
  const frames = run?.frames || [];

  if (!batchResults) {
    return (
      <Box sx={{ p: 2, textAlign: 'center' }}>
        <Typography variant="caption" color="text.secondary">Run a batch experiment first, then replay results here.</Typography>
      </Box>
    );
  }

  return (
    <Box sx={{ p: 2 }}>
      <Section title="Run Selection">
        <Select size="small" fullWidth value={replayRunIndex || ''} onChange={(e) => { setReplayRunIndex(Number(e.target.value)); setReplayFrameIndex(0); setIsReplayPlaying(false); }}>
          {runs.map((r) => (
            <MenuItem key={r.run_index} value={r.run_index}>
              #{r.run_index} — collisions={r.summary.collisions} peakPanic={r.summary.peak_panicked} agents={r.summary.total_agents}
            </MenuItem>
          ))}
        </Select>
      </Section>

      <Section title="Playback">
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1 }}>
          <IconButton size="small" disabled={!frames.length} onClick={() => setIsReplayPlaying(!isReplayPlaying)}
            sx={{ bgcolor: PEDFLOW.green, color: '#fff', '&:hover': { bgcolor: PEDFLOW.greenHover } }}>
            {isReplayPlaying ? <Pause fontSize="small" /> : <PlayArrow fontSize="small" />}
          </IconButton>
          <IconButton size="small" disabled={!frames.length} onClick={() => { setIsReplayPlaying(false); setReplayFrameIndex(0); }}
            sx={{ color: PEDFLOW.textMuted }}>
            <SkipNext fontSize="small" />
          </IconButton>
          <Slider size="small" min={0} max={Math.max(frames.length - 1, 0)}
            value={Math.min(replayFrameIndex, Math.max(frames.length - 1, 0))}
            onChange={(_, v) => setReplayFrameIndex(Number(v))} disabled={!frames.length} sx={{ flex: 1 }} />
        </Box>
        <Typography variant="caption" color="text.secondary">
          {frames.length ? `Frame ${replayFrameIndex + 1}/${frames.length} — step ${frames[replayFrameIndex]?.step}` : 'No frames recorded'}
        </Typography>
      </Section>

      {run && (
        <Section title="Run Summary">
          {[
            { l: 'Collisions', v: run.summary.collisions },
            { l: 'Total Agents', v: run.summary.total_agents },
            { l: 'Peak Panicked', v: run.summary.peak_panicked },
            { l: 'Peak Annoyed', v: run.summary.peak_annoyed },
            { l: 'Peak Fighting', v: run.summary.peak_fighting },
            { l: 'Peak Talking', v: run.summary.peak_talking },
          ].map(({ l, v }) => (
            <Box key={l} sx={{ display: 'flex', justifyContent: 'space-between', py: 0.4, borderBottom: `1px solid ${PEDFLOW.border}` }}>
              <Typography variant="caption" color="text.secondary">{l}</Typography>
              <Typography variant="caption" sx={{ fontWeight: 600 }}>{v}</Typography>
            </Box>
          ))}
        </Section>
      )}
    </Box>
  );
};

ReplayTab.propTypes = {
  batchResults: PropTypes.object, replayRunIndex: PropTypes.number, setReplayRunIndex: PropTypes.func,
  replayFrameIndex: PropTypes.number, setReplayFrameIndex: PropTypes.func,
  isReplayPlaying: PropTypes.bool, setIsReplayPlaying: PropTypes.func,
};

// ─── PROPERTIES PANEL ────────────────────────────────────────────────────
const PropertiesPanel = (props) => {
  const { activeTab, setActiveTab } = props;
  return (
    <Box sx={{ width: 320, flexShrink: 0, height: '100%', display: 'flex', flexDirection: 'column', bgcolor: PEDFLOW.panel, borderLeft: `1px solid ${PEDFLOW.border}` }}>
      <Tabs value={activeTab} onChange={(_, v) => setActiveTab(v)} variant="fullWidth" sx={{ borderBottom: `1px solid ${PEDFLOW.border}`, minHeight: 36 }}>
        <Tab label="Setup" sx={{ minHeight: 36, textTransform: 'none', fontSize: '12px', fontWeight: 600 }} />
        <Tab label="Batch" sx={{ minHeight: 36, textTransform: 'none', fontSize: '12px', fontWeight: 600 }} />
        <Tab label="Replay" sx={{ minHeight: 36, textTransform: 'none', fontSize: '12px', fontWeight: 600 }} />
      </Tabs>
      <Box sx={{ flex: 1, overflowY: 'auto' }}>
        {activeTab === 0 && <SetupTab {...props} />}
        {activeTab === 1 && <BatchTab {...props} />}
        {activeTab === 2 && <ReplayTab {...props} />}
      </Box>
    </Box>
  );
};

export default PropertiesPanel;

PropertiesPanel.propTypes = {
  activeTab: PropTypes.number.isRequired,
  setActiveTab: PropTypes.func.isRequired,
};
