import React, { useEffect, useRef } from 'react';
import type { ExtraPanelProps } from '../registry';
import { RNNNetwork } from '../../engine/rnn/RNNNetwork';
import { argmax } from '../../engine/core/matrix';

const SYMBOLS = ['A', 'B', 'C', 'D'];

export const RnnPreviewPanel: React.FC<ExtraPanelProps> = ({
  engine,
  samples,
  datasetId,
  epoch,
  engineRevision,
  theme,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (datasetId !== 'sine' || !canvasRef.current || !(engine instanceof RNNNetwork)) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = theme === 'dark' ? '#0b1120' : '#f8fafc';
    ctx.fillRect(0, 0, W, H);

    // zero line
    ctx.strokeStyle = theme === 'dark' ? 'rgba(148,163,184,0.2)' : 'rgba(15,23,42,0.12)';
    ctx.beginPath();
    ctx.moveTo(0, H * 0.5);
    ctx.lineTo(W, H * 0.5);
    ctx.stroke();

    const show = samples.slice(0, Math.min(samples.length, 60));
    const mapY = (v: number) => H * 0.5 - v * (H * 0.42);
    const mapX = (i: number) => 12 + (i / Math.max(1, show.length - 1)) * (W - 24);

    // True sine target
    ctx.strokeStyle = '#3b82f6';
    ctx.lineWidth = 2;
    ctx.beginPath();
    show.forEach((s, i) => {
      const y = mapY(s.seqTargets?.[0]?.[0] ?? 0);
      if (i === 0) ctx.moveTo(mapX(i), y);
      else ctx.lineTo(mapX(i), y);
    });
    ctx.stroke();

    // RNN predicted curve
    ctx.strokeStyle = '#f97316';
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    show.forEach((s, i) => {
      const preds = engine.predict(s);
      const last = preds[preds.length - 1]?.[0] ?? 0;
      const y = mapY(last);
      if (i === 0) ctx.moveTo(mapX(i), y);
      else ctx.lineTo(mapX(i), y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }, [engine, samples, datasetId, epoch, engineRevision, theme]);

  if (datasetId === 'sine') {
    return (
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-300">
            Sine Wave Next-Step Prediction
          </span>
          <div className="flex items-center gap-3 text-[11px]">
            <span className="text-blue-500 font-medium">● True</span>
            <span className="text-orange-500 font-medium">┄ RNN Pred</span>
          </div>
        </div>
        <canvas
          ref={canvasRef}
          width={520}
          height={120}
          className="w-full h-[120px] rounded-lg border border-slate-200 dark:border-slate-700"
        />
      </div>
    );
  }

  // Delayed recall accuracy strip
  const previewSamples = samples.slice(0, 8);
  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3">
      <div className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-300 mb-2">
        Delayed Symbol Recall Check (t=0 → t=T−1)
      </div>
      <div className="grid grid-cols-4 sm:grid-cols-8 gap-2">
        {previewSamples.map((s, idx) => {
          const trueSym = s.label ?? 0;
          let predSym = 0;
          if (engine instanceof RNNNetwork) {
            const out = engine.predict(s);
            predSym = argmax(out[out.length - 1] ?? [1]);
          }
          const ok = predSym === trueSym;
          return (
            <div
              key={idx}
              className={`rounded-lg border p-2 text-center font-mono text-xs ${
                ok
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                  : 'border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300'
              }`}
            >
              <div className="text-[10px] opacity-75">want {SYMBOLS[trueSym]}</div>
              <div className="text-sm font-bold">{SYMBOLS[predSym]}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
