import React, { useEffect, useRef, useState } from 'react';
import type { DatasetSample, NetworkEngine } from '../../engine/types';
import { MLPNetwork } from '../../engine/mlp/MLPNetwork';
import { getRepresentativeMnistSample, normalizeDrawnGrid } from '../../datasets/mnistSubset';
import { argmax } from '../../engine/core/matrix';

export interface DigitCanvasProps {
  engine: NetworkEngine | null;
  epoch: number;
  engineRevision: number;
  onTraceSample: (sample: DatasetSample) => void;
  onQuickTrainEpochs: (count: number) => void;
}

const GRID = 28;
const DISPLAY = 224;

export const DigitCanvas: React.FC<DigitCanvasProps> = ({
  engine,
  epoch,
  engineRevision,
  onTraceSample,
  onQuickTrainEpochs,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const gridRef = useRef<Float32Array>(new Float32Array(GRID * GRID));
  const drawingRef = useRef(false);
  const [probs, setProbs] = useState<number[]>(new Array(10).fill(0.1));
  const [hasStroke, setHasStroke] = useState(false);

  const renderGrid = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#020617';
    ctx.fillRect(0, 0, DISPLAY, DISPLAY);
    const cell = DISPLAY / GRID;
    const g = gridRef.current;
    for (let r = 0; r < GRID; r++) {
      for (let c = 0; c < GRID; c++) {
        const v = g[r * GRID + c];
        if (v > 0.02) {
          const lum = Math.round(Math.min(1, v) * 255);
          ctx.fillStyle = `rgb(${lum},${lum},${lum})`;
          ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }
    }
  };

  const evaluate = () => {
    if (!(engine instanceof MLPNetwork) || engine.config.layerSizes[0] !== 784) return;
    const normalized = normalizeDrawnGrid(gridRef.current);
    const sum = normalized.reduce((a, b) => a + b, 0);
    if (sum < 0.2) {
      setProbs(new Array(10).fill(0.1));
      return;
    }
    const out = engine.predict({ inputs: Array.from(normalized) });
    if (out.length === 10) setProbs(out);
  };

  useEffect(() => {
    renderGrid();
    evaluate();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [epoch, engineRevision, engine]);

  const paintAt = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const gx = ((clientX - rect.left) / rect.width) * GRID;
    const gy = ((clientY - rect.top) / rect.height) * GRID;

    const g = gridRef.current;
    for (let r = Math.max(0, Math.floor(gy - 2)); r <= Math.min(GRID - 1, Math.ceil(gy + 2)); r++) {
      for (let c = Math.max(0, Math.floor(gx - 2)); c <= Math.min(GRID - 1, Math.ceil(gx + 2)); c++) {
        const d = Math.hypot(c - gx, r - gy);
        if (d < 1.9) {
          const val = Math.max(0, 1 - d / 1.9);
          const idx = r * GRID + c;
          g[idx] = Math.min(1, g[idx] + val * 0.85);
        }
      }
    }
    setHasStroke(true);
    renderGrid();
    evaluate();
  };

  const loadSampleDigit = (digit: number) => {
    const sample = getRepresentativeMnistSample(digit);
    if (sample.inputs && sample.inputs.length === 784) {
      gridRef.current = Float32Array.from(sample.inputs);
      setHasStroke(true);
      renderGrid();
      evaluate();
    }
  };

  const clear = () => {
    gridRef.current = new Float32Array(GRID * GRID);
    setHasStroke(false);
    renderGrid();
    setProbs(new Array(10).fill(0.1));
  };

  const traceCurrent = () => {
    const normalized = normalizeDrawnGrid(gridRef.current);
    const pred = argmax(probs);
    const target = new Array<number>(10).fill(0);
    target[pred] = 1;
    onTraceSample({ inputs: Array.from(normalized), target, label: pred });
  };

  const bestDigit = argmax(probs);
  const bestConf = (probs[bestDigit] ?? 0) * 100;

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3 space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-300">
          Draw a Digit (0–9)
        </span>
        <span className="text-xs font-mono font-bold text-blue-600 dark:text-blue-400">
          Pred: {hasStroke ? `${bestDigit} (${bestConf.toFixed(0)}%)` : '—'}
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-start">
        <div className="space-y-2">
          <canvas
            ref={canvasRef}
            width={DISPLAY}
            height={DISPLAY}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              drawingRef.current = true;
              paintAt(e.clientX, e.clientY);
            }}
            onPointerMove={(e) => {
              if (!drawingRef.current) return;
              paintAt(e.clientX, e.clientY);
            }}
            onPointerUp={() => {
              drawingRef.current = false;
            }}
            onPointerCancel={() => {
              drawingRef.current = false;
            }}
            className="w-full max-w-[210px] aspect-square rounded-lg border-2 border-slate-300 dark:border-slate-700 cursor-crosshair touch-none mx-auto block"
          />
          <div className="flex flex-wrap gap-1 justify-center">
            {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => loadSampleDigit(d)}
                className="w-6 h-6 rounded text-[11px] font-mono font-semibold border border-slate-300 dark:border-slate-700 hover:border-blue-500 text-slate-700 dark:text-slate-200"
                title={`Load sample ${d}`}
              >
                {d}
              </button>
            ))}
          </div>
          <div className="flex gap-1.5 justify-center">
            <button
              type="button"
              onClick={clear}
              className="px-2.5 py-1 rounded text-xs font-medium border border-slate-300 dark:border-slate-700 hover:border-rose-400"
            >
              Clear
            </button>
            <button
              type="button"
              onClick={traceCurrent}
              disabled={!hasStroke}
              className="px-2.5 py-1 rounded text-xs font-semibold bg-blue-600 text-white disabled:opacity-40 hover:bg-blue-500"
            >
              Trace Digit
            </button>
            <button
              type="button"
              onClick={() => onQuickTrainEpochs(5)}
              className="px-2.5 py-1 rounded text-xs font-medium bg-emerald-600 text-white hover:bg-emerald-500"
            >
              +5 Epochs
            </button>
          </div>
        </div>

        {/* 10-class softmax probability bars */}
        <div className="space-y-1">
          {probs.map((p, digit) => (
            <div key={digit} className="flex items-center gap-2 text-xs font-mono">
              <span className={`w-3 font-bold ${digit === bestDigit && hasStroke ? 'text-blue-500' : 'text-slate-500'}`}>
                {digit}
              </span>
              <div className="flex-1 h-3 rounded bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <div
                  className={`h-full transition-all duration-150 ${
                    digit === bestDigit && hasStroke ? 'bg-blue-500' : 'bg-slate-400 dark:bg-slate-600'
                  }`}
                  style={{ width: `${Math.max(1, p * 100)}%` }}
                />
              </div>
              <span className="w-10 text-right text-[11px] text-slate-600 dark:text-slate-300">
                {(p * 100).toFixed(0)}%
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
