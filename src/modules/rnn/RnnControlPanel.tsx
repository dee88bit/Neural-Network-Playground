import React from 'react';
import type { ControlPanelProps } from '../registry';
import { Slider } from '../../components/Slider';

export const RnnControlPanel: React.FC<ControlPanelProps> = ({
  config,
  datasetId,
  datasets,
  onConfigChange,
  onDatasetChange,
}) => {
  return (
    <div className="space-y-4">
      <div>
        <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">
          Sequence Task
        </label>
        <div className="grid grid-cols-1 gap-1.5">
          {datasets.map((ds) => {
            const active = ds.id === datasetId;
            return (
              <button
                key={ds.id}
                type="button"
                onClick={() => onDatasetChange(ds.id)}
                className={`text-left px-3 py-2 rounded-lg border text-xs transition ${
                  active
                    ? 'border-orange-500 bg-orange-500/10 text-orange-700 dark:text-orange-300 font-semibold'
                    : 'border-slate-200 dark:border-slate-700 hover:border-orange-400 text-slate-700 dark:text-slate-300'
                }`}
              >
                <div>{ds.label}</div>
                <div className="text-[11px] font-normal text-slate-500 dark:text-slate-400">
                  {ds.description}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      <Slider
        label="Sequence Length (T)"
        value={config.seqLen}
        min={4}
        max={12}
        step={1}
        onChange={(v) => onConfigChange({ seqLen: v })}
      />

      <Slider
        label="Hidden State Size (H)"
        value={config.hiddenSize}
        min={3}
        max={12}
        step={1}
        onChange={(v) => onConfigChange({ hiddenSize: v })}
      />

      <Slider
        label="Learning Rate (η)"
        value={config.learningRate}
        min={0.01}
        max={0.3}
        step={0.01}
        displayValue={Number(config.learningRate).toFixed(2)}
        onChange={(v) => onConfigChange({ learningRate: v })}
      />

      <Slider
        label="Batch Size"
        value={config.batchSize}
        min={1}
        max={24}
        step={1}
        onChange={(v) => onConfigChange({ batchSize: v })}
      />

      <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-2.5 text-[11px] text-rose-700 dark:text-rose-300 leading-relaxed">
        <strong>Try this:</strong> Set Sequence Length to <strong>10–12</strong>, click <strong>Step →</strong> through the backward pass, and watch the rose gradient bar collapse near <span className="font-mono">t=0</span>!
      </div>
    </div>
  );
};
