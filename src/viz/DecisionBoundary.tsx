import React, { useEffect, useRef } from 'react';
import type { DatasetSample, NetworkEngine } from '../engine/types';
import { MLPNetwork } from '../engine/mlp/MLPNetwork';
import { clamp, lerp } from './tween';

export interface DecisionBoundaryProps {
  engine: NetworkEngine | null;
  samples: DatasetSample[];
  epoch: number;
  engineRevision: number;
  activeSampleIndex?: number;
  theme: 'dark' | 'light';
}

const GRID_RES = 42;

export const DecisionBoundary: React.FC<DecisionBoundaryProps> = ({
  engine,
  samples,
  epoch,
  engineRevision,
  activeSampleIndex,
  theme,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !(engine instanceof MLPNetwork)) return;
    if (engine.config.layerSizes[0] !== 2) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;

    if (!offscreenRef.current) {
      offscreenRef.current = document.createElement('canvas');
      offscreenRef.current.width = GRID_RES;
      offscreenRef.current.height = GRID_RES;
    }
    const off = offscreenRef.current;
    const octx = off.getContext('2d');
    if (!octx) return;

    const grid = engine.predict2DGrid(-1.15, 1.15, -1.15, 1.15, GRID_RES);
    const img = octx.createImageData(GRID_RES, GRID_RES);
    const data = img.data;

    for (let i = 0; i < grid.length; i++) {
      const p = clamp(grid[i], 0, 1);
      // Orange (class 0) <-> neutral <-> Blue (class 1)
      let r: number, g: number, b: number;
      if (p < 0.5) {
        const t = p * 2;
        const mid = theme === 'dark' ? [30, 41, 59] : [241, 245, 249];
        r = lerp(249, mid[0], t);
        g = lerp(115, mid[1], t);
        b = lerp(22, mid[2], t);
      } else {
        const t = (p - 0.5) * 2;
        const mid = theme === 'dark' ? [30, 41, 59] : [241, 245, 249];
        r = lerp(mid[0], 59, t);
        g = lerp(mid[1], 130, t);
        b = lerp(mid[2], 246, t);
      }
      data[i * 4] = Math.round(r);
      data[i * 4 + 1] = Math.round(g);
      data[i * 4 + 2] = Math.round(b);
      data[i * 4 + 3] = 225;
    }

    octx.putImageData(img, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, 0, 0, W, H);

    // Subtle crosshair axes
    ctx.strokeStyle = theme === 'dark' ? 'rgba(255,255,255,0.16)' : 'rgba(15,23,42,0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(W * 0.5, 0);
    ctx.lineTo(W * 0.5, H);
    ctx.moveTo(0, H * 0.5);
    ctx.lineTo(W, H * 0.5);
    ctx.stroke();

    // Draw dataset points
    samples.forEach((s, idx) => {
      if (!s.inputs || s.inputs.length < 2) return;
      const px = ((s.inputs[0] + 1.15) / 2.3) * W;
      const py = ((1.15 - s.inputs[1]) / 2.3) * H;
      const label = s.label ?? (s.target?.[0] ?? 0);
      const isHighlighted = idx === activeSampleIndex;

      if (isHighlighted) {
        ctx.beginPath();
        ctx.arc(px, py, 9, 0, Math.PI * 2);
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = label >= 0.5 ? '#2563eb' : '#ea580c';
      ctx.fill();
      ctx.strokeStyle = theme === 'dark' ? '#0f172a' : '#ffffff';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    });
  }, [engine, samples, epoch, engineRevision, activeSampleIndex, theme]);

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-300">
          Decision Boundary
        </span>
        <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
          Epoch {epoch}
        </span>
      </div>
      <div className="flex justify-center">
        <canvas
          ref={canvasRef}
          width={260}
          height={260}
          className="w-full max-w-[260px] aspect-square rounded-lg border border-slate-200 dark:border-slate-700"
        />
      </div>
      <div className="flex items-center justify-between mt-2 text-[11px] text-slate-500 dark:text-slate-400">
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-2.5 h-2.5 rounded-full bg-orange-500" />
          Class 0
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-2.5 h-2.5 rounded-full bg-blue-500" />
          Class 1
        </span>
      </div>
    </div>
  );
};
