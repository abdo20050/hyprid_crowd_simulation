import { useEffect, useRef, useCallback } from 'react';
import { Box } from '@mui/material';
import PropTypes from 'prop-types';
import { PEDFLOW } from '../theme';

const WORLD = { w: 30, h: 30 };
const GRID = 5;
const HANDLE_R = 6;
const CLOSE_HIT_R = 1.0;

const PALETTES = {
  dark: { bg: '#0f172a', wall: '#0b0f19', boundary: '#334155', grid: 'rgba(255,255,255,0.04)' },
  light: { bg: '#f8fafc', wall: '#e2e8f0', boundary: '#94a3b8', grid: 'rgba(0,0,0,0.06)' },
};

function snap(v) { return Math.round(v * 2) / 2; }
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function rectFromArea(area) {
  const x = Math.min(area.x1, area.x2);
  const y = Math.min(area.y1, area.y2);
  const w = Math.abs(area.x2 - area.x1);
  const h = Math.abs(area.y2 - area.y1);
  return { x, y, w, h };
}

function hitHandle(mx, my, hx, hy, scale) {
  const dx = mx * scale - hx;
  const dy = my * scale - hy;
  return Math.sqrt(dx * dx + dy * dy) <= HANDLE_R + 4;
}

function pointInPolygon(px, py, vertices) {
  let inside = false;
  for (let i = 0, j = vertices.length - 1; i < vertices.length; j = i++) {
    const [xi, yi] = vertices[i];
    const [xj, yj] = vertices[j];
    if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function drawPolygonPath(ctx, vertices, S) {
  if (vertices.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(vertices[0][0] * S, vertices[0][1] * S);
  for (let i = 1; i < vertices.length; i++) {
    ctx.lineTo(vertices[i][0] * S, vertices[i][1] * S);
  }
  ctx.closePath();
}

function SimulationCanvas({
  agents,
  walkableArea,
  walkablePolygons,
  obstacles,
  emitterPos,
  goalPos,
  anomalyArea,
  injectionCoords,
  selectedAgent,
  drawingTool,
  isLightBg,
  cursorPos,
  onCursorMove,
  onAgentClick,
  onEmptyClick,
  onWalkableChange,
  onPolygonsChange,
  onObstaclesChange,
  onEmitterChange,
  onGoalChange,
}) {
  const canvasRef = useRef(null);
  const dragRef = useRef(null);
  const drawingPolyRef = useRef(null);
  const drawingObsRef = useRef(null);

  const getWorld = useCallback((e) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    return {
      x: clamp(snap((e.clientX - rect.left) / rect.width * WORLD.w), 0, WORLD.w),
      y: clamp(snap((e.clientY - rect.top) / rect.height * WORLD.h), 0, WORLD.h),
      sx: (e.clientX - rect.left) / rect.width * canvas.width,
      sy: (e.clientY - rect.top) / rect.height * canvas.height,
    };
  }, []);

  // ── RENDER ────────────────────────────────────────────────────────────
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    const S = W / WORLD.w;
    const pal = isLightBg ? PALETTES.light : PALETTES.dark;

    // Background
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);

    // Grid
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= WORLD.w; i += GRID) {
      ctx.beginPath(); ctx.moveTo(i * S, 0); ctx.lineTo(i * S, H); ctx.stroke();
    }
    for (let i = 0; i <= WORLD.h; i += GRID) {
      ctx.beginPath(); ctx.moveTo(0, i * S); ctx.lineTo(W, i * S); ctx.stroke();
    }

    // World border
    ctx.strokeStyle = pal.boundary;
    ctx.lineWidth = 2;
    ctx.strokeRect(0, 0, W, H);

    // Walkable area — fill outside as wall, inside as clear
    const wa = rectFromArea(walkableArea);
    ctx.fillStyle = pal.wall;
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(wa.x * S, wa.y * S, wa.w * S, wa.h * S);
    ctx.strokeStyle = isLightBg ? '#64748b' : '#475569';
    ctx.lineWidth = 2;
    ctx.setLineDash([]);
    ctx.strokeRect(wa.x * S, wa.y * S, wa.w * S, wa.h * S);

    // Walkable polygon regions — 'add' clears (green tint), 'erase' fills back (wall)
    if (walkablePolygons && walkablePolygons.length > 0) {
      walkablePolygons.forEach((poly) => {
        if (poly.vertices.length < 3) return;
        drawPolygonPath(ctx, poly.vertices, S);
        if (poly.mode === 'add') {
          ctx.fillStyle = 'rgba(34,197,94,0.08)';
          ctx.fill();
          ctx.strokeStyle = PEDFLOW.green;
          ctx.lineWidth = 1.5;
          ctx.setLineDash([]);
          ctx.stroke();
        } else {
          ctx.fillStyle = pal.wall;
          ctx.fill();
          ctx.strokeStyle = isLightBg ? '#94a3b8' : '#475569';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([]);
          ctx.stroke();
        }
      });
    }

    // Obstacles — rendered inside walkable area
    if (obstacles && obstacles.length > 0) {
      obstacles.forEach((obs) => {
        ctx.fillStyle = 'rgba(239,68,68,0.25)';
        ctx.strokeStyle = PEDFLOW.red;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        if (obs.type === 'rect') {
          const rx = Math.min(obs.x1, obs.x2) * S;
          const ry = Math.min(obs.y1, obs.y2) * S;
          const rw = Math.abs(obs.x2 - obs.x1) * S;
          const rh = Math.abs(obs.y2 - obs.y1) * S;
          ctx.fillRect(rx, ry, rw, rh);
          ctx.strokeRect(rx, ry, rw, rh);
        } else if (obs.type === 'circle') {
          ctx.beginPath();
          ctx.arc(obs.cx * S, obs.cy * S, obs.r * S, 0, 2 * Math.PI);
          ctx.fill();
          ctx.stroke();
        } else if (obs.type === 'polygon' && obs.vertices && obs.vertices.length >= 3) {
          drawPolygonPath(ctx, obs.vertices, S);
          ctx.fill();
          ctx.stroke();
        }
        ctx.setLineDash([]);
      });
    }

    // Obstacle in-progress preview
    const dobs = drawingObsRef.current;
    if (dobs) {
      ctx.globalAlpha = 0.6;
      ctx.fillStyle = 'rgba(239,68,68,0.2)';
      ctx.strokeStyle = PEDFLOW.red;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      if (dobs.type === 'rect' && dobs.x1 !== undefined) {
        const rx = Math.min(dobs.x1, dobs.x2) * S;
        const ry = Math.min(dobs.y1, dobs.y2) * S;
        const rw = Math.abs(dobs.x2 - dobs.x1) * S;
        const rh = Math.abs(dobs.y2 - dobs.y1) * S;
        ctx.fillRect(rx, ry, rw, rh);
        ctx.strokeRect(rx, ry, rw, rh);
      } else if (dobs.type === 'circle' && dobs.r > 0) {
        ctx.beginPath();
        ctx.arc(dobs.cx * S, dobs.cy * S, dobs.r * S, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      } else if (dobs.type === 'polygon' && dobs.vertices && dobs.vertices.length > 0) {
        drawPolygonPath(ctx, dobs.vertices, S);
        ctx.fill();
        ctx.stroke();
        dobs.vertices.forEach(([vx, vy], idx) => {
          ctx.fillStyle = idx === 0 ? '#fbbf24' : PEDFLOW.red;
          ctx.beginPath();
          ctx.arc(vx * S, vy * S, idx === 0 ? 7 : 4, 0, 2 * Math.PI);
          ctx.fill();
          ctx.strokeStyle = '#fff';
          ctx.lineWidth = 1;
          ctx.stroke();
        });
        if (dobs.vertices.length >= 3) {
          const [fx, fy] = dobs.vertices[0];
          ctx.fillStyle = '#fbbf24';
          ctx.font = '11px sans-serif';
          ctx.textAlign = 'center';
          ctx.fillText('Click first vertex or right-click to close', fx * S, fy * S - 14);
        }
      }
      ctx.globalAlpha = 1.0;
      ctx.setLineDash([]);
    }

    // Walkable corner handles
    if (drawingTool === 'select') {
      const corners = [
        { hx: wa.x * S, hy: wa.y * S },
        { hx: (wa.x + wa.w) * S, hy: wa.y * S },
        { hx: (wa.x + wa.w) * S, hy: (wa.y + wa.h) * S },
        { hx: wa.x * S, hy: (wa.y + wa.h) * S },
      ];
      corners.forEach(({ hx, hy }) => {
        ctx.fillStyle = PEDFLOW.green;
        ctx.beginPath();
        ctx.arc(hx, hy, 5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      });

      // Walkable dimension labels
      ctx.fillStyle = PEDFLOW.textMuted;
      ctx.font = '10px Inter';
      ctx.fillText(`${wa.w.toFixed(1)}m`, (wa.x + wa.w / 2) * S - 12, wa.y * S - 6);
      ctx.save();
      ctx.translate(wa.x * S - 8, (wa.y + wa.h / 2) * S + 12);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(`${wa.h.toFixed(1)}m`, 0, 0);
      ctx.restore();
    }

    // Polygon in-progress preview
    const dp = drawingPolyRef.current;
    if (dp && dp.vertices.length > 0) {
      ctx.globalAlpha = 0.6;
      drawPolygonPath(ctx, dp.vertices, S);
      ctx.fillStyle = dp.mode === 'add' ? 'rgba(34,197,94,0.15)' : 'rgba(239,68,68,0.15)';
      ctx.fill();
      ctx.strokeStyle = dp.mode === 'add' ? PEDFLOW.green : PEDFLOW.red;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
      // Vertex dots
      dp.vertices.forEach(([vx, vy], idx) => {
        ctx.fillStyle = idx === 0 ? '#fbbf24' : (dp.mode === 'add' ? PEDFLOW.green : PEDFLOW.red);
        ctx.beginPath();
        ctx.arc(vx * S, vy * S, 4, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1;
        ctx.stroke();
      });
      ctx.globalAlpha = 1.0;
    }

    // Eraser hover highlight
    if (drawingTool === 'eraser' && cursorPos && walkablePolygons) {
      const hitIdx = walkablePolygons.findIndex((p) =>
        p.vertices.length >= 3 && pointInPolygon(cursorPos.x, cursorPos.y, p.vertices)
      );
      if (hitIdx >= 0) {
        const hp = walkablePolygons[hitIdx];
        drawPolygonPath(ctx, hp.vertices, S);
        ctx.fillStyle = 'rgba(239,68,68,0.25)';
        ctx.fill();
        ctx.strokeStyle = PEDFLOW.red;
        ctx.lineWidth = 2;
        ctx.setLineDash([]);
        ctx.stroke();
      }
    }

    // Lighting overlay — right half of walkable
    const lightX = Math.max(15, wa.x);
    if (lightX < wa.x + wa.w) {
      ctx.fillStyle = isLightBg ? 'rgba(0,0,0,0.10)' : 'rgba(0,0,0,0.35)';
      ctx.fillRect(lightX * S, wa.y * S, (wa.x + wa.w - lightX) * S, wa.h * S);
      ctx.strokeStyle = 'rgba(234,179,8,0.35)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(lightX * S, wa.y * S);
      ctx.lineTo(lightX * S, (wa.y + wa.h) * S);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Anomaly area overlay
    if (anomalyArea) {
      const ar = rectFromArea(anomalyArea);
      ctx.fillStyle = drawingTool === 'select' ? 'rgba(239,68,68,0.10)' : 'rgba(239,68,68,0.18)';
      ctx.strokeStyle = 'rgba(239,68,68,0.6)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.fillRect(ar.x * S, ar.y * S, ar.w * S, ar.h * S);
      ctx.strokeRect(ar.x * S, ar.y * S, ar.w * S, ar.h * S);
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(239,68,68,0.7)';
      ctx.font = '9px Inter';
      ctx.fillText('anomaly zone', ar.x * S + 4, ar.y * S - 4);
    }

    // Emitter
    ctx.fillStyle = 'rgba(34,197,94,0.18)';
    ctx.beginPath();
    ctx.arc(emitterPos.x * S, emitterPos.y * S, 1.2 * S, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = PEDFLOW.green;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = PEDFLOW.green;
    ctx.font = 'bold 10px Inter';
    ctx.fillText('Emitter', (emitterPos.x - 1.0) * S, (emitterPos.y - 1.6) * S);

    // Goal
    ctx.fillStyle = 'rgba(239,68,68,0.18)';
    ctx.beginPath();
    ctx.arc(goalPos.x * S, goalPos.y * S, 1.2 * S, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = PEDFLOW.red;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = PEDFLOW.red;
    ctx.fillText('Goal', (goalPos.x - 0.7) * S, (goalPos.y - 1.6) * S);

    // Injection marker
    if (injectionCoords) {
      ctx.fillStyle = 'rgba(239,68,68,0.35)';
      ctx.beginPath();
      ctx.arc(injectionCoords.x * S, injectionCoords.y * S, 0.35 * S, 0, 2 * Math.PI);
      ctx.fill();
      ctx.strokeStyle = PEDFLOW.red;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // Group links
    if (selectedAgent && selectedAgent.group_id > 0) {
      const group = agents.filter((a) => a.group_id === selectedAgent.group_id && a.id !== selectedAgent.id);
      ctx.strokeStyle = 'rgba(59,130,246,0.35)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      group.forEach((m) => {
        const d = Math.hypot(m.x - selectedAgent.x, m.y - selectedAgent.y);
        if (d < 6) {
          ctx.moveTo(selectedAgent.x * S, selectedAgent.y * S);
          ctx.lineTo(m.x * S, m.y * S);
        }
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Talking links
    agents.forEach((a) => {
      if (a.reaction !== 'talking') return;
      const p = agents.find((b) => b.reaction === 'talking' && b.id !== a.id && Math.hypot(b.x - a.x, b.y - a.y) < 1.4);
      if (p && a.id < p.id) {
        ctx.strokeStyle = 'rgba(168,85,247,0.35)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(a.x * S, a.y * S);
        ctx.lineTo(p.x * S, p.y * S);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    });

    // Agents
    agents.forEach((a) => {
      const cx = a.x * S;
      const cy = a.y * S;
      const r = 0.3 * S;
      let col = PEDFLOW.cyan;
      if (a.reaction === 'fighting') col = Math.floor(Date.now() / 150) % 2 === 0 ? '#ef4444' : '#f97316';
      else if (a.reaction === 'talking') col = PEDFLOW.purple;
      else if (a.reaction === 'panicked') col = PEDFLOW.yellow;
      else if (a.reaction === 'annoyed') col = PEDFLOW.magenta;
      else if (a.type === 'anomaly') col = PEDFLOW.red;

      if (a.reaction === 'fighting') {
        ctx.strokeStyle = 'rgba(239,68,68,0.5)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, r * (1.1 + 0.3 * Math.sin(Date.now() / 80)), 0, 2 * Math.PI);
        ctx.stroke();
      }

      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, 2 * Math.PI);
      ctx.fill();

      if (selectedAgent && selectedAgent.id === a.id) {
        ctx.strokeStyle = isLightBg ? '#000' : '#fff';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(cx, cy, r + 3, 0, 2 * Math.PI);
        ctx.stroke();
      }

      // Heading arrow
      ctx.strokeStyle = isLightBg ? '#000' : '#fff';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + a.heading_x * r * 1.5, cy + a.heading_y * r * 1.5);
      ctx.stroke();

      // Labels
      if (a.type === 'anomaly' && a.reaction !== 'fighting' && a.reaction !== 'talking') {
        ctx.fillStyle = PEDFLOW.red;
        ctx.font = '8px Inter';
        ctx.fillText(a.state, cx - 22, cy - 8);
      }
      if (a.type === 'filler' && a.distraction && a.distraction !== 'Normal Walker') {
        ctx.fillStyle = PEDFLOW.yellow;
        ctx.font = '7px Inter';
        ctx.fillText(a.distraction === 'Smartphone Distracted' ? 'PHONE' : 'TALK', cx - 10, cy + r + 10);
      }
    });

    // Cursor crosshair
    if (cursorPos) {
      ctx.strokeStyle = isLightBg ? 'rgba(0,0,0,0.25)' : 'rgba(255,255,255,0.15)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cursorPos.x * S, 0);
      ctx.lineTo(cursorPos.x * S, H);
      ctx.moveTo(0, cursorPos.y * S);
      ctx.lineTo(W, cursorPos.y * S);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = PEDFLOW.textMuted;
      ctx.font = '10px monospace';
      ctx.fillText(`${cursorPos.x.toFixed(1)}, ${cursorPos.y.toFixed(1)}`, cursorPos.x * S + 8, cursorPos.y * S - 6);
    }
  }, [agents, walkableArea, walkablePolygons, obstacles, emitterPos, goalPos, anomalyArea, injectionCoords, selectedAgent, drawingTool, isLightBg, cursorPos]);

  // ── MOUSE DOWN ────────────────────────────────────────────────────────
  const handleMouseDown = useCallback((e) => {
    const p = getWorld(e);
    if (!p) return;
    const S = canvasRef.current.width / WORLD.w;
    const wa = rectFromArea(walkableArea);

    // ── SELECT tool ──
    if (drawingTool === 'select') {
      const corners = [
        { key: 'tl', x: wa.x, y: wa.y },
        { key: 'tr', x: wa.x + wa.w, y: wa.y },
        { key: 'br', x: wa.x + wa.w, y: wa.y + wa.h },
        { key: 'bl', x: wa.x, y: wa.y + wa.h },
      ];
      for (const c of corners) {
        if (hitHandle(p.x, p.y, c.x * S, c.y * S, S)) {
          dragRef.current = { type: 'walkable', handle: c.key, startX: p.x, startY: p.y, origArea: { ...walkableArea } };
          return;
        }
      }
      if (hitHandle(p.x, p.y, emitterPos.x * S, emitterPos.y * S, S)) {
        dragRef.current = { type: 'emitter' };
        return;
      }
      if (hitHandle(p.x, p.y, goalPos.x * S, goalPos.y * S, S)) {
        dragRef.current = { type: 'goal' };
        return;
      }
      const clicked = agents.find((a) => Math.hypot(a.x - p.x, a.y - p.y) <= 0.6);
      if (clicked) {
        onAgentClick(clicked);
        return;
      }
      onEmptyClick(p.x, p.y);
      return;
    }

    // ── RECT tool ──
    if (drawingTool === 'rect') {
      dragRef.current = { type: 'newrect', startX: p.x, startY: p.y };
      return;
    }

    // ── POLYGON tool ──
    if (drawingTool === 'polygon') {
      if (!drawingPolyRef.current) {
        drawingPolyRef.current = { mode: 'add', vertices: [[p.x, p.y]] };
      } else {
        const dp = drawingPolyRef.current;
        const first = dp.vertices[0];
        const distToFirst = Math.hypot(p.x - first[0], p.y - first[1]);
        if (dp.vertices.length >= 3 && distToFirst < CLOSE_HIT_R * 2) {
          onPolygonsChange([...(walkablePolygons || []), { vertices: [...dp.vertices], mode: dp.mode }]);
          drawingPolyRef.current = null;
        } else {
          dp.vertices.push([p.x, p.y]);
        }
      }
      return;
    }

    // ── ERASER tool ──
    if (drawingTool === 'eraser' && walkablePolygons) {
      const hitIdx = walkablePolygons.findIndex((poly) =>
        poly.vertices.length >= 3 && pointInPolygon(p.x, p.y, poly.vertices)
      );
      if (hitIdx >= 0) {
        onPolygonsChange(walkablePolygons.filter((_, i) => i !== hitIdx));
      }
      return;
    }

    // ── OBS_RECT tool ──
    if (drawingTool === 'obs_rect') {
      dragRef.current = { type: 'newobsrect', startX: p.x, startY: p.y };
      return;
    }

    // ── OBS_CIRCLE tool ──
    if (drawingTool === 'obs_circle') {
      dragRef.current = { type: 'newobscircle', startX: p.x, startY: p.y };
      drawingObsRef.current = { type: 'circle', cx: p.x, cy: p.y, r: 0 };
      return;
    }

    // ── OBS_POLYGON tool ──
    if (drawingTool === 'obs_polygon') {
      if (!drawingObsRef.current) {
        drawingObsRef.current = { type: 'polygon', vertices: [[p.x, p.y]] };
      } else {
        const dp = drawingObsRef.current;
        const first = dp.vertices[0];
        const distToFirst = Math.hypot(p.x - first[0], p.y - first[1]);
        if (dp.vertices.length >= 3 && distToFirst < CLOSE_HIT_R * 2) {
          onObstaclesChange([...(obstacles || []), { type: 'polygon', vertices: [...dp.vertices] }]);
          drawingObsRef.current = null;
        } else {
          dp.vertices.push([p.x, p.y]);
        }
      }
      return;
    }
  }, [drawingTool, walkableArea, walkablePolygons, obstacles, emitterPos, goalPos, agents, getWorld, onAgentClick, onEmptyClick, onPolygonsChange, onObstaclesChange]);

  // ── MOUSE MOVE ────────────────────────────────────────────────────────
  const handleMouseMove = useCallback((e) => {
    const p = getWorld(e);
    if (!p) return;
    onCursorMove(p.x, p.y);

    // ── Dragging ──
    if (dragRef.current) {
      const d = dragRef.current;

      if (d.type === 'walkable') {
        const o = d.origArea;
        let { x1, y1, x2, y2 } = o;
        if (d.handle === 'tl') { x1 = p.x; y1 = p.y; }
        else if (d.handle === 'tr') { x2 = p.x; y1 = p.y; }
        else if (d.handle === 'br') { x2 = p.x; y2 = p.y; }
        else if (d.handle === 'bl') { x1 = p.x; y2 = p.y; }
        if (Math.abs(x2 - x1) >= 3 && Math.abs(y2 - y1) >= 2) {
          onWalkableChange({ x1: clamp(x1, 0, WORLD.w), y1: clamp(y1, 0, WORLD.h), x2: clamp(x2, 0, WORLD.w), y2: clamp(y2, 0, WORLD.h) });
        }
      } else if (d.type === 'emitter') {
        onEmitterChange({ x: clamp(p.x, 0.5, WORLD.w - 0.5), y: clamp(p.y, 0.5, WORLD.h - 0.5) });
      } else if (d.type === 'goal') {
        onGoalChange({ x: clamp(p.x, 0.5, WORLD.w - 0.5), y: clamp(p.y, 0.5, WORLD.h - 0.5) });
      } else if (d.type === 'newobsrect') {
        drawingObsRef.current = { type: 'rect', x1: d.startX, y1: d.startY, x2: p.x, y2: p.y };
      } else if (d.type === 'newobscircle') {
        const r = Math.hypot(p.x - d.startX, p.y - d.startY);
        drawingObsRef.current = { type: 'circle', cx: d.startX, cy: d.startY, r };
      }
    }

    // ── Polygon in-progress: update preview ──
    if (drawingPolyRef.current && drawingTool === 'polygon') {
      // Force re-render by triggering cursor move (the useEffect watches cursorPos)
    }
  }, [getWorld, onCursorMove, onWalkableChange, onEmitterChange, onGoalChange, drawingTool]);

  // ── MOUSE UP ──────────────────────────────────────────────────────────
  const handleMouseUp = useCallback((e) => {
    const p = getWorld(e);
    const d = dragRef.current;
    dragRef.current = null;

    // ── RECT tool: finalize rectangle on mouse-up ──
    if (d && d.type === 'newrect' && p) {
      const x1 = clamp(Math.min(d.startX, p.x), 0, WORLD.w);
      const y1 = clamp(Math.min(d.startY, p.y), 0, WORLD.h);
      const x2 = clamp(Math.max(d.startX, p.x), 0, WORLD.w);
      const y2 = clamp(Math.max(d.startY, p.y), 0, WORLD.h);
      if (Math.abs(x2 - x1) >= 3 && Math.abs(y2 - y1) >= 2) {
        onWalkableChange({ x1, y1, x2, y2 });
      }
    }

    // ── OBS_RECT tool: finalize obstacle rectangle on mouse-up ──
    if (d && d.type === 'newobsrect' && p) {
      const x1 = clamp(Math.min(d.startX, p.x), 0, WORLD.w);
      const y1 = clamp(Math.min(d.startY, p.y), 0, WORLD.h);
      const x2 = clamp(Math.max(d.startX, p.x), 0, WORLD.w);
      const y2 = clamp(Math.max(d.startY, p.y), 0, WORLD.h);
      if (Math.abs(x2 - x1) >= 0.5 && Math.abs(y2 - y1) >= 0.5) {
        onObstaclesChange([...(obstacles || []), { type: 'rect', x1, y1, x2, y2 }]);
      }
      drawingObsRef.current = null;
    }

    // ── OBS_CIRCLE tool: finalize obstacle circle on mouse-up ──
    if (d && d.type === 'newobscircle' && p) {
      const r = Math.hypot(p.x - d.startX, p.y - d.startY);
      if (r >= 0.3) {
        onObstaclesChange([...(obstacles || []), { type: 'circle', cx: d.startX, cy: d.startY, r }]);
      }
      drawingObsRef.current = null;
    }
  }, [getWorld, onWalkableChange, obstacles, onObstaclesChange]);

  const handleDoubleClick = useCallback(() => {
    // Double-click to finish walkable polygon (if >= 3 vertices)
    if (drawingTool === 'polygon' && drawingPolyRef.current && drawingPolyRef.current.vertices.length >= 3) {
      const dp = drawingPolyRef.current;
      onPolygonsChange([...(walkablePolygons || []), { vertices: [...dp.vertices], mode: dp.mode }]);
      drawingPolyRef.current = null;
    }
    // Double-click to finish obstacle polygon (if >= 3 vertices)
    if (drawingTool === 'obs_polygon' && drawingObsRef.current && drawingObsRef.current.vertices && drawingObsRef.current.vertices.length >= 3) {
      const dp = drawingObsRef.current;
      onObstaclesChange([...(obstacles || []), { type: 'polygon', vertices: [...dp.vertices] }]);
      drawingObsRef.current = null;
    }
  }, [drawingTool, walkablePolygons, obstacles, onPolygonsChange, onObstaclesChange]);

  const handleContextMenu = useCallback((e) => {
    e.preventDefault();
    if (drawingTool === 'polygon' && drawingPolyRef.current && drawingPolyRef.current.vertices.length >= 3) {
      const dp = drawingPolyRef.current;
      onPolygonsChange([...(walkablePolygons || []), { vertices: [...dp.vertices], mode: dp.mode }]);
      drawingPolyRef.current = null;
    }
    if (drawingTool === 'obs_polygon' && drawingObsRef.current && drawingObsRef.current.vertices && drawingObsRef.current.vertices.length >= 3) {
      const dp = drawingObsRef.current;
      onObstaclesChange([...(obstacles || []), { type: 'polygon', vertices: [...dp.vertices] }]);
      drawingObsRef.current = null;
    }
  }, [drawingTool, walkablePolygons, obstacles, onPolygonsChange, onObstaclesChange]);

  // ── KEYBOARD ──────────────────────────────────────────────────────────
  useEffect(() => {
    const handleKey = (e) => {
      if (e.key === 'Escape') {
        drawingPolyRef.current = null;
        drawingObsRef.current = null;
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, []);

  const cursor = drawingTool === 'select' ? 'default' : (drawingTool === 'eraser' ? 'pointer' : 'crosshair');

  return (
    <Box sx={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', bgcolor: PEDFLOW.bg, p: 2, overflow: 'hidden' }}>
      <canvas
        ref={canvasRef}
        width={600}
        height={600}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        onDoubleClick={handleDoubleClick}
        onContextMenu={handleContextMenu}
        style={{ display: 'block', cursor, borderRadius: 4, border: `1px solid ${PEDFLOW.border}` }}
      />
    </Box>
  );
}

export default SimulationCanvas;

SimulationCanvas.propTypes = {
  agents: PropTypes.array,
  walkableArea: PropTypes.object.isRequired,
  walkablePolygons: PropTypes.array,
  obstacles: PropTypes.array,
  emitterPos: PropTypes.object.isRequired,
  goalPos: PropTypes.object.isRequired,
  anomalyArea: PropTypes.object,
  injectionCoords: PropTypes.object,
  selectedAgent: PropTypes.object,
  drawingTool: PropTypes.string.isRequired,
  isLightBg: PropTypes.bool.isRequired,
  cursorPos: PropTypes.object.isRequired,
  onCursorMove: PropTypes.func.isRequired,
  onAgentClick: PropTypes.func.isRequired,
  onEmptyClick: PropTypes.func.isRequired,
  onWalkableChange: PropTypes.func.isRequired,
  onPolygonsChange: PropTypes.func.isRequired,
  onObstaclesChange: PropTypes.func.isRequired,
  onEmitterChange: PropTypes.func.isRequired,
  onGoalChange: PropTypes.func.isRequired,
};
