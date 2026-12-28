import React from 'react';
import type { ControlPanelProps } from '../registry';
import { Slider } from '../../components/Slider';

export const LstmControlPanel: React.FC<ControlPanelProps> = ({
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
                    ? 'border-teal-500 bg-teal-500/10 text-teal-700 dark:text-teal-300 font-semibold'
                    : 'border-slate-200 dark:border-slate-700 hover:border-teal-400 text-slate-700 dark:text-slate-300'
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
        max={10}
        step={1}
        onChange={(v) => onConfigChange({ seqLen: v })}
      />

      <Slider
        label="Hidden / Cell Size (H)"
        value={config.hiddenSize}
        min={4}
        max={14}
        step={1}
        onChange={(v) => onConfigChange({ hiddenSize: v })}
      />

      <Slider
        label="Learning Rate (η)"
        value={config.learningRate}
        min={0.05}
        max={0.6}
        step={0.05}
        displayValue={Number(config.learningRate).toFixed(2)}
        onChange={(v) => onConfigChange({ learningRate: v })}
      />

      <Slider
        label="Batch Size"
        value={config.batchSize}
        min={1}
        max={16}
        step={1}
        onChange={(v) => onConfigChange({ batchSize: v })}
      />

      <label className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 cursor-pointer text-xs">
        <span className="font-medium text-slate-700 dark:text-slate-200">
          Overlay Vanilla RNN Baseline
        </span>
        <input
          type="checkbox"
          checked={config.compareBaseline !== false}
          onChange={(e) => onConfigChange({ compareBaseline: e.target.checked })}
          className="accent-teal-500 w-4 h-4"
        />
      </label>
    </div>
  );
};
