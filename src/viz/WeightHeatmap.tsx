import React, { useEffect, useRef, useState } from 'react';
import type { LayerSnapshot } from '../engine/types';
import { weightColor } from './tween';

export interface WeightHeatmapProps {
  snapshots: LayerSnapshot[];
  epoch: number;
  theme: 'dark' | 'light';
}

export const WeightHeatmap: React.FC<WeightHeatmapProps> = ({ snapshots, epoch, theme }) => {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const safeIdx = Math.min(selectedIdx, Math.max(0, snapshots.length - 1));
  const snap = snapshots[safeIdx];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !snap) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const rows = snap.weights.length;
    const cols = rows > 0 ? snap.weights[0].length : 0;
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    if (rows === 0 || cols === 0) return;

    const cw = W / cols;
    const ch = H / rows;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        ctx.fillStyle = weightColor(snap.weights[r][c] / 1.2, 1);
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      }
    }

    // Subtle cell borders for small matrices
    if (rows <= 12 && cols <= 12) {
      ctx.strokeStyle = theme === 'dark' ? 'rgba(15,23,42,0.45)' : 'rgba(255,255,255,0.6)';
      ctx.lineWidth = 1;
      for (let r = 0; r <= rows; r++) {
        ctx.beginPath();
        ctx.moveTo(0, r * ch);
        ctx.lineTo(W, r * ch);
        ctx.stroke();
      }
      for (let c = 0; c <= cols; c++) {
        ctx.beginPath();
        ctx.moveTo(c * cw, 0);
        ctx.lineTo(c * cw, H);
        ctx.stroke();
      }
    }
  }, [snap, epoch, theme]);

  let minW = 0;
  let maxW = 0;
  let meanAbs = 0;
  if (snap && snap.weights.length > 0) {
    minW = Infinity;
    maxW = -Infinity;
    let sumAbs = 0;
    let cnt = 0;
    for (const row of snap.weights) {
      for (const v of row) {
        if (v < minW) minW = v;
        if (v > maxW) maxW = v;
        sumAbs += Math.abs(v);
        cnt++;
      }
    }
    meanAbs = cnt > 0 ? sumAbs / cnt : 0;
  }

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap gap-1.5">
        {snapshots.map((s, idx) => (
          <button
            key={s.layerId}
            onClick={() => setSelectedIdx(idx)}
            className={`px-2 py-1 rounded text-[11px] font-mono border transition ${
              idx === safeIdx
                ? 'bg-blue-600 text-white border-blue-600'
                : 'border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-blue-400'
            }`}
          >
            {s.layerId}
          </button>
        ))}
      </div>
      {snap && (
        <>
          <canvas
            ref={canvasRef}
            width={240}
            height={140}
            className="w-full h-[140px] rounded-lg border border-slate-200 dark:border-slate-700"
          />
          <div className="grid grid-cols-3 gap-2 text-[11px] font-mono text-slate-500 dark:text-slate-400">
            <div>min: {minW.toFixed(2)}</div>
            <div>max: {maxW.toFixed(2)}</div>
            <div>|μ|: {meanAbs.toFixed(2)}</div>
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400">
            Shape: {snap.outSize} × {snap.inSize} ({snap.activation})
          </div>
        </>
      )}
    </div>
  );
};
