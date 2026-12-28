import React from 'react';
import { Tabs } from './Tabs';
import { Slider } from './Slider';

export interface PlayControlsProps {
  isPlaying: boolean;
  timeScale: 'neuron' | 'pass' | 'epoch';
  speed: number;
  epoch: number;
  parameterCount?: number;
  onTogglePlay: () => void;
  onStep: () => void;
  onReset: () => void;
  onReplayLast: () => void;
  onTimeScaleChange: (scale: 'neuron' | 'pass' | 'epoch') => void;
  onSpeedChange: (speed: number) => void;
  hasTrace: boolean;
}

export const PlayControls: React.FC<PlayControlsProps> = ({
  isPlaying,
  timeScale,
  speed,
  epoch,
  parameterCount,
  onTogglePlay,
  onStep,
  onReset,
  onReplayLast,
  onTimeScaleChange,
  onSpeedChange,
  hasTrace,
}) => {
  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3 flex flex-wrap items-center justify-between gap-3">
      {/* Transport buttons */}
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={onTogglePlay}
          className={`px-4 py-2 rounded-lg text-sm font-semibold text-white transition shadow-sm min-w-[96px] ${
            isPlaying
              ? 'bg-amber-600 hover:bg-amber-500'
              : 'bg-blue-600 hover:bg-blue-500'
          }`}
          title="Shortcut: Space"
        >
          {isPlaying ? 'Pause' : 'Play'}
        </button>

        <button
          type="button"
          onClick={onStep}
          className="px-3.5 py-2 rounded-lg text-sm font-semibold border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:border-blue-400 text-slate-800 dark:text-slate-100 transition"
          title="Shortcut: Arrow Right"
        >
          Step →
        </button>

        <button
          type="button"
          onClick={onReplayLast}
          disabled={!hasTrace}
          className="px-3 py-2 rounded-lg text-xs sm:text-sm font-medium border border-slate-300 dark:border-slate-700 hover:border-sky-400 text-slate-700 dark:text-slate-200 disabled:opacity-40 transition"
          title="Replay most recent sample in slow-motion Pass mode"
        >
          Replay Sample
        </button>

        <button
          type="button"
          onClick={onReset}
          className="px-3 py-2 rounded-lg text-xs sm:text-sm font-medium border border-slate-300 dark:border-slate-700 hover:border-rose-400 text-slate-600 dark:text-slate-300 transition"
        >
          Reset
        </button>
      </div>

      {/* Time-scale selector */}
      <Tabs
        tabs={[
          { id: 'neuron', label: 'Neuron / Step' },
          { id: 'pass', label: 'Full Pass' },
          { id: 'epoch', label: 'Epoch Training' },
        ]}
        activeId={timeScale}
        onChange={(id) => onTimeScaleChange(id as 'neuron' | 'pass' | 'epoch')}
      />

      {/* Speed & epoch counter */}
      <div className="flex items-center gap-4">
        <div className="w-28 sm:w-32">
          <Slider
            label="Speed"
            value={speed}
            min={0.25}
            max={4}
            step={0.25}
            displayValue={`${speed.toFixed(2).replace(/\.00$/, '')}×`}
            onChange={onSpeedChange}
          />
        </div>
        <div className="text-right min-w-[76px]">
          <div className="text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
            Epoch
          </div>
          <div className="text-lg font-mono font-bold text-slate-900 dark:text-white leading-tight">
            {epoch}
          </div>
          {parameterCount !== undefined && (
            <div className="text-[10px] font-mono text-slate-400">
              {parameterCount.toLocaleString()} params
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
