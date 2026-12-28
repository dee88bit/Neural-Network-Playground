import React, { useEffect, useMemo, useRef, useState } from 'react';
import { MLPNetwork } from '../engine/mlp/MLPNetwork';
import { RNNNetwork } from '../engine/rnn/RNNNetwork';
import { LSTMNetwork } from '../engine/lstm/LSTMNetwork';
import { generateCompareSequenceTask } from '../datasets/sineWave';
import { LossChart, type ChartSeries } from '../viz/LossChart';
import { Slider } from '../components/Slider';
import { useSimulationStore } from '../store/simulationStore';
import type { DatasetSample } from '../engine/types';

interface CompareMetrics {
  epoch: number;
  annLoss: number[];
  rnnLoss: number[];
  lstmLoss: number[];
  annAcc: number;
  rnnAcc: number;
  lstmAcc: number;
  annParams: number;
  rnnParams: number;
  lstmParams: number;
  rnnGradRatio: number; // ||grad_t0|| / ||grad_tT||
  lstmGradRatio: number;
}

const EMPTY_METRICS: CompareMetrics = {
  epoch: 0,
  annLoss: [],
  rnnLoss: [],
  lstmLoss: [],
  annAcc: 0,
  rnnAcc: 0,
  lstmAcc: 0,
  annParams: 0,
  rnnParams: 0,
  lstmParams: 0,
  rnnGradRatio: 0,
  lstmGradRatio: 0,
};

export const ComparePage: React.FC = () => {
  const theme = useSimulationStore((s) => s.theme);
  const [task, setTask] = useState<'sine' | 'copy'>('copy');
  const [seqLen, setSeqLen] = useState(8);
  const [hiddenSize, setHiddenSize] = useState(8);
  const [learningRate, setLearningRate] = useState(0.15);
  const [speed, setSpeed] = useState(1.5);
  const [isPlaying, setIsPlaying] = useState(false);
  const [metrics, setMetrics] = useState<CompareMetrics>(EMPTY_METRICS);

  const modelsRef = useRef<{
    ann: MLPNetwork;
    rnn: RNNNetwork;
    lstm: LSTMNetwork;
    samples: DatasetSample[];
  } | null>(null);

  const rebuild = () => {
    setIsPlaying(false);
    const data = generateCompareSequenceTask(task, seqLen, 100);
    const ann = new MLPNetwork({
      layerSizes: [data.flatInputSize, hiddenSize, data.outputSize],
      hiddenActivation: 'tanh',
      outputActivation: data.loss === 'cross-entropy' ? 'softmax' : 'linear',
      loss: data.loss,
      momentum: 0.45,
      seed: 101,
    });
    const rnn = new RNNNetwork({
      inputSize: data.inputSize,
      hiddenSize,
      outputSize: data.outputSize,
      outputActivation: data.loss === 'cross-entropy' ? 'softmax' : 'linear',
      loss: data.loss,
      mode: 'many-to-one',
      recurrentScale: 0.65,
      seed: 202,
    });
    const lstm = new LSTMNetwork({
      inputSize: data.inputSize,
      hiddenSize,
      outputSize: data.outputSize,
      outputActivation: data.loss === 'cross-entropy' ? 'softmax' : 'linear',
      loss: data.loss,
      mode: 'many-to-one',
      seed: 303,
    });
    modelsRef.current = { ann, rnn, lstm, samples: data.samples };
    setMetrics({
      ...EMPTY_METRICS,
      annParams: ann.getArchitectureSummary().parameterCount,
      rnnParams: rnn.getArchitectureSummary().parameterCount,
      lstmParams: lstm.getArchitectureSummary().parameterCount,
    });
  };

  useEffect(() => {
    rebuild();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [task, seqLen, hiddenSize]);

  const stepOneEpoch = () => {
    const m = modelsRef.current;
    if (!m) return;
    const lr = learningRate;
    const bs = 8;
    const aSum = m.ann.trainEpoch(m.samples, bs, lr);
    const rSum = m.rnn.trainEpoch(m.samples, bs, lr);
    const lSum = m.lstm.trainEpoch(m.samples, bs, lr);

    const rFirst = rSum.sampleTrace.backwardSteps.find((s) => s.timestep === seqLen - 1)?.gradNorm ?? 1;
    const rEarly = rSum.sampleTrace.backwardSteps.find((s) => s.timestep === 0)?.gradNorm ?? 0;
    const lFirst = lSum.sampleTrace.backwardSteps.find((s) => s.timestep === seqLen - 1)?.cellGradNorm ?? 1;
    const lEarly = lSum.sampleTrace.backwardSteps.find((s) => s.timestep === 0)?.cellGradNorm ?? 0;

    setMetrics((prev) => ({
      ...prev,
      epoch: aSum.epoch,
      annLoss: [...prev.annLoss, aSum.avgLoss],
      rnnLoss: [...prev.rnnLoss, rSum.avgLoss],
      lstmLoss: [...prev.lstmLoss, lSum.avgLoss],
      annAcc: aSum.accuracy * 100,
      rnnAcc: rSum.accuracy * 100,
      lstmAcc: lSum.accuracy * 100,
      rnnGradRatio: rFirst > 1e-8 ? Math.min(1, rEarly / rFirst) : 0,
      lstmGradRatio: lFirst > 1e-8 ? Math.min(1, lEarly / lFirst) : 0,
    }));
  };

  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(stepOneEpoch, Math.max(50, Math.round(280 / speed)));
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isPlaying, speed, learningRate, seqLen]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        setIsPlaying((p) => !p);
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        stepOneEpoch();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [learningRate, seqLen]);

  const series: ChartSeries[] = useMemo(
    () => [
      { label: 'ANN / MLP Loss (flattened)', data: metrics.annLoss, color: '#3b82f6' },
      { label: 'Vanilla RNN Loss', data: metrics.rnnLoss, color: '#f97316' },
      { label: 'LSTM Loss', data: metrics.lstmLoss, color: '#10b981' },
    ],
    [metrics.annLoss, metrics.rnnLoss, metrics.lstmLoss]
  );

  const cards = [
    {
      name: 'ANN / MLP',
      color: 'text-blue-500',
      border: 'border-blue-500/40',
      loss: metrics.annLoss[metrics.annLoss.length - 1],
      acc: metrics.annAcc,
      params: metrics.annParams,
      note:
        task === 'copy'
          ? 'Sees the entire flattened sequence at once with direct weights to t=0 — zero recurrence, no vanishing gradient across time.'
          : 'Treats every past sample as an independent input feature with its own weight.',
      gradLabel: 'Direct path to t=0 (100%)',
      gradPct: 100,
      barColor: 'bg-blue-500',
    },
    {
      name: 'Vanilla RNN',
      color: 'text-orange-500',
      border: 'border-orange-500/40',
      loss: metrics.rnnLoss[metrics.rnnLoss.length - 1],
      acc: metrics.rnnAcc,
      params: metrics.rnnParams,
      note:
        task === 'copy'
          ? 'Must carry the t=0 symbol through repeated tanh squashing. Gradients shrink exponentially before reaching t=0.'
          : 'Learns smooth local transitions well, sharing weights across all timesteps.',
      gradLabel: `BPTT signal surviving at t=0`,
      gradPct: Math.max(1, metrics.rnnGradRatio * 100),
      barColor: 'bg-orange-500',
    },
    {
      name: 'LSTM',
      color: 'text-emerald-500',
      border: 'border-emerald-500/40',
      loss: metrics.lstmLoss[metrics.lstmLoss.length - 1],
      acc: metrics.lstmAcc,
      params: metrics.lstmParams,
      note:
        task === 'copy'
          ? 'Its additive cell-state conveyor belt lets both memory and gradients travel from t=0 to t=T−1 cleanly.'
          : 'Matches RNN smoothly while using 4× more parameters to gate memory flow.',
      gradLabel: `Cell-state gradient surviving at t=0`,
      gradPct: Math.max(1, metrics.lstmGradRatio * 100),
      barColor: 'bg-emerald-500',
    },
  ];

  return (
    <main className="max-w-7xl mx-auto px-4 py-6 space-y-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 dark:text-white">
            Compare: ANN vs RNN vs LSTM
          </h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Train all three hand-derived engines simultaneously on the exact same task and hyperparameters.
          </p>
        </div>
        <div className="text-sm font-mono font-bold text-slate-700 dark:text-slate-200">
          Epoch: {metrics.epoch}
        </div>
      </div>

      {/* Controls */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
        <div className="lg:col-span-4 flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setTask('copy')}
            className={`px-3 py-2 rounded-lg text-xs font-semibold border transition ${
              task === 'copy'
                ? 'bg-emerald-600 text-white border-emerald-600'
                : 'border-slate-300 dark:border-slate-700 hover:border-emerald-400'
            }`}
          >
            Delayed Sequence Recall
          </button>
          <button
            type="button"
            onClick={() => setTask('sine')}
            className={`px-3 py-2 rounded-lg text-xs font-semibold border transition ${
              task === 'sine'
                ? 'bg-blue-600 text-white border-blue-600'
                : 'border-slate-300 dark:border-slate-700 hover:border-blue-400'
            }`}
          >
            Sine Wave Next-Step
          </button>
        </div>

        <div className="lg:col-span-5 grid grid-cols-2 sm:grid-cols-4 gap-3">
          <Slider label="Seq Len (T)" value={seqLen} min={4} max={12} step={1} onChange={setSeqLen} />
          <Slider label="Hidden (H)" value={hiddenSize} min={4} max={12} step={1} onChange={setHiddenSize} />
          <Slider
            label="LR (η)"
            value={learningRate}
            min={0.02}
            max={0.4}
            step={0.02}
            displayValue={learningRate.toFixed(2)}
            onChange={setLearningRate}
          />
          <Slider
            label="Speed"
            value={speed}
            min={0.5}
            max={4}
            step={0.5}
            displayValue={`${speed.toFixed(1)}×`}
            onChange={setSpeed}
          />
        </div>

        <div className="lg:col-span-3 flex flex-wrap items-center justify-end gap-2">
          <button
            type="button"
            onClick={() => setIsPlaying((p) => !p)}
            className={`px-4 py-2 rounded-lg text-sm font-semibold text-white transition ${
              isPlaying ? 'bg-amber-600 hover:bg-amber-500' : 'bg-blue-600 hover:bg-blue-500'
            }`}
          >
            {isPlaying ? 'Pause' : 'Play'}
          </button>
          <button
            type="button"
            onClick={stepOneEpoch}
            className="px-3 py-2 rounded-lg text-sm font-semibold border border-slate-300 dark:border-slate-700 hover:border-blue-400"
          >
            Step →
          </button>
          <button
            type="button"
            onClick={rebuild}
            className="px-3 py-2 rounded-lg text-sm font-medium border border-slate-300 dark:border-slate-700 hover:border-rose-400"
          >
            Reset
          </button>
        </div>
      </div>

      {/* Synchronized Loss Chart */}
      <LossChart
        title={`Synchronized Loss Comparison — ${task === 'copy' ? 'Delayed Sequence Recall (Cross-Entropy)' : 'Sine Wave Next-Step (MSE)'}`}
        series={series}
        height={290}
        theme={theme}
      />

      {/* Side-by-side comparison cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {cards.map((c) => (
          <div
            key={c.name}
            className={`rounded-xl border ${c.border} bg-white dark:bg-slate-900 p-4 space-y-3`}
          >
            <div className="flex items-baseline justify-between">
              <h2 className={`text-lg font-bold ${c.color}`}>{c.name}</h2>
              <span className="text-[11px] font-mono text-slate-400">
                {c.params.toLocaleString()} params
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3 bg-slate-50 dark:bg-slate-950 rounded-lg p-3 font-mono">
              <div>
                <div className="text-[10px] uppercase text-slate-400">Loss</div>
                <div className="text-lg font-bold text-slate-900 dark:text-white">
                  {c.loss !== undefined ? c.loss.toFixed(3) : '—'}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase text-slate-400">
                  {task === 'copy' ? 'Recall Acc' : 'Within ±0.15'}
                </div>
                <div className="text-lg font-bold text-slate-900 dark:text-white">
                  {metrics.epoch > 0 ? `${c.acc.toFixed(1)}%` : '—'}
                </div>
              </div>
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
                <span>{c.gradLabel}</span>
                <span className="font-mono font-semibold">{c.gradPct.toFixed(1)}%</span>
              </div>
              <div className="h-2.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <div
                  className={`h-full transition-all duration-200 ${c.barColor}`}
                  style={{ width: `${Math.min(100, c.gradPct)}%` }}
                />
              </div>
            </div>

            <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-300">{c.note}</p>
          </div>
        ))}
      </div>
    </main>
  );
};
