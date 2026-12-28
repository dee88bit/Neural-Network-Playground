import React from 'react';
import type { StepTrace } from '../engine/types';
import { KatexMath } from './KatexMath';
import { fmtNum } from '../viz/tween';

export interface NarrationPayload {
  title: string;
  sentence: string;
  latex: string;
  metrics?: { label: string; value: string }[];
}

export interface StepExplainerProps {
  trace: StepTrace | null;
  neuronIndex: number;
  timeScale: 'neuron' | 'pass' | 'epoch';
  narration?: NarrationPayload | null;
}

export const StepExplainer: React.FC<StepExplainerProps> = ({
  trace,
  neuronIndex,
  timeScale,
  narration,
}) => {
  if (!trace || !narration) {
    return (
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 text-sm text-slate-500 dark:text-slate-400">
        Click <strong>Step →</strong> or <strong>Play</strong> to inspect every forward sum, activation, and gradient in lockstep with the math.
      </div>
    );
  }

  const phaseStyle =
    trace.direction === 'backward'
      ? 'bg-rose-500/15 text-rose-600 dark:text-rose-400 border-rose-500/30'
      : trace.direction === 'update'
      ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30'
      : 'bg-sky-500/15 text-sky-600 dark:text-sky-400 border-sky-500/30';

  const phaseLabel =
    trace.direction === 'backward'
      ? 'Backpropagation'
      : trace.direction === 'update'
      ? 'Weight Update'
      : 'Forward Pass';

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className={`px-2 py-0.5 rounded-full text-[11px] font-semibold border ${phaseStyle}`}>
            {phaseLabel}
          </span>
          <span className="text-xs font-mono font-semibold text-slate-700 dark:text-slate-200">
            {narration.title}
          </span>
        </div>
        {timeScale === 'neuron' && (
          <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
            Focus index: #{neuronIndex}
          </span>
        )}
      </div>

      <p className="text-sm text-slate-700 dark:text-slate-200 leading-relaxed">
        {narration.sentence}
      </p>

      <div className="rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 px-3 py-2 overflow-x-auto">
        <KatexMath math={narration.latex} />
      </div>

      {narration.metrics && narration.metrics.length > 0 ? (
        <div className="flex flex-wrap gap-2 pt-0.5">
          {narration.metrics.map((m, idx) => (
            <span
              key={idx}
              className="px-2 py-1 rounded-md bg-slate-100 dark:bg-slate-800 text-[11px] font-mono text-slate-700 dark:text-slate-200"
            >
              <span className="text-slate-500 dark:text-slate-400">{m.label}: </span>
              <strong>{m.value}</strong>
            </span>
          ))}
        </div>
      ) : (
        <div className="flex flex-wrap gap-2 pt-0.5 text-[11px] font-mono text-slate-500 dark:text-slate-400">
          {trace.lossValue !== undefined && <span>Loss: {fmtNum(trace.lossValue, 4)}</span>}
          {trace.gradNorm !== undefined && <span>‖grad‖₂: {fmtNum(trace.gradNorm, 4)}</span>}
        </div>
      )}
    </div>
  );
};
