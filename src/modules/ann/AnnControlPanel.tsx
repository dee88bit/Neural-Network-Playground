import React from 'react';
import type { ControlPanelProps } from '../registry';
import { Slider } from '../../components/Slider';

export const AnnControlPanel: React.FC<ControlPanelProps> = ({
  config,
  datasetId,
  datasets,
  onConfigChange,
  onDatasetChange,
}) => {
  const isMnist = datasetId === 'mnist';

  return (
    <div className="space-y-4">
      <div>
        <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">
          Dataset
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
                    ? 'border-blue-500 bg-blue-500/10 text-blue-700 dark:text-blue-300 font-semibold'
                    : 'border-slate-200 dark:border-slate-700 hover:border-blue-400 text-slate-700 dark:text-slate-300'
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

      {!isMnist ? (
        <>
          <Slider
            label="Hidden Layers"
            value={config.hiddenLayers}
            min={1}
            max={4}
            step={1}
            onChange={(v) => onConfigChange({ hiddenLayers: v })}
          />
          <Slider
            label="Neurons / Hidden Layer"
            value={config.neuronsPerLayer}
            min={2}
            max={8}
            step={1}
            onChange={(v) => onConfigChange({ neuronsPerLayer: v })}
          />
        </>
      ) : (
        <div className="rounded-lg border border-blue-500/30 bg-blue-500/10 p-2.5 text-xs text-blue-700 dark:text-blue-300">
          Fixed MNIST architecture: <span className="font-mono font-bold">784-128-64-32-10</span> with softmax cross-entropy.
        </div>
      )}

      <div>
        <div className="text-xs font-medium text-slate-700 dark:text-slate-200 mb-1.5">
          Activation Function
        </div>
        <div className="grid grid-cols-3 gap-1.5">
          {(['tanh', 'relu', 'sigmoid'] as const).map((act) => (
            <button
              key={act}
              type="button"
              onClick={() => onConfigChange({ activation: act })}
              className={`py-1.5 rounded-md text-xs font-mono font-semibold border transition ${
                config.activation === act
                  ? 'bg-blue-600 text-white border-blue-600'
                  : 'border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-blue-400'
              }`}
            >
              {act}
            </button>
          ))}
        </div>
      </div>

      <Slider
        label="Learning Rate (η)"
        value={config.learningRate}
        min={0.01}
        max={0.5}
        step={0.01}
        displayValue={Number(config.learningRate).toFixed(2)}
        onChange={(v) => onConfigChange({ learningRate: v })}
      />

      <Slider
        label="Batch Size"
        value={config.batchSize}
        min={1}
        max={32}
        step={1}
        onChange={(v) => onConfigChange({ batchSize: v })}
      />
    </div>
  );
};
