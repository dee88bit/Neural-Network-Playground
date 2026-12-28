import { create } from 'zustand';
import type { DatasetSample, NetworkEngine, SampleTrace } from '../engine/types';
import { getModuleById } from '../modules/registry';

export interface NarrationLogEntry {
  id: number;
  epoch: number;
  text: string;
}

export type TimeScale = 'neuron' | 'pass' | 'epoch';

interface SimulationState {
  theme: 'dark' | 'light';
  moduleId: string;
  config: Record<string, any>;
  datasetId: string;
  samples: DatasetSample[];
  engine: NetworkEngine | null;
  baselineEngine: NetworkEngine | null;
  baselineLabel: string | null;
  timeScale: TimeScale;
  isPlaying: boolean;
  speed: number;
  epoch: number;
  engineRevision: number;
  lossHistory: number[];
  accuracyHistory: number[];
  baselineLossHistory: number[];
  activeSampleTrace: SampleTrace | null;
  activeSampleIndex: number;
  currentStepIndex: number;
  currentNeuronIndex: number;
  narrationLog: NarrationLogEntry[];
  nextLogId: number;

  toggleTheme: () => void;
  initModule: (moduleId: string) => Promise<void>;
  updateConfig: (patch: Record<string, any>) => Promise<void>;
  setDataset: (datasetId: string) => Promise<void>;
  setTimeScale: (scale: TimeScale) => void;
  setPlaying: (playing: boolean) => void;
  togglePlay: () => void;
  setSpeed: (speed: number) => void;
  runOneEpoch: () => void;
  runMultipleEpochs: (count: number) => void;
  stepOnce: () => void;
  replayLastSample: () => void;
  inspectCustomSample: (sample: DatasetSample) => Promise<void>;
  reset: () => Promise<void>;
}

function getInitialTheme(): 'dark' | 'light' {
  if (typeof window === 'undefined') return 'dark';
  try {
    const saved = window.localStorage.getItem('nn-playground-theme');
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // ignore storage errors
  }
  return 'dark';
}

function applyThemeToDom(theme: 'dark' | 'light') {
  if (typeof document === 'undefined') return;
  document.documentElement.classList.toggle('dark', theme === 'dark');
  try {
    window.localStorage.setItem('nn-playground-theme', theme);
  } catch {
    // ignore
  }
}

export const useSimulationStore = create<SimulationState>((set, get) => ({
  theme: getInitialTheme(),
  moduleId: '',
  config: {},
  datasetId: '',
  samples: [],
  engine: null,
  baselineEngine: null,
  baselineLabel: null,
  timeScale: 'epoch',
  isPlaying: false,
  speed: 1,
  epoch: 0,
  engineRevision: 0,
  lossHistory: [],
  accuracyHistory: [],
  baselineLossHistory: [],
  activeSampleTrace: null,
  activeSampleIndex: 0,
  currentStepIndex: 0,
  currentNeuronIndex: 0,
  narrationLog: [],
  nextLogId: 1,

  toggleTheme: () => {
    const next = get().theme === 'dark' ? 'light' : 'dark';
    applyThemeToDom(next);
    set({ theme: next });
  },

  initModule: async (moduleId: string) => {
    const mod = getModuleById(moduleId);
    if (!mod) return;

    const config = { ...mod.defaultConfig };
    const ds = mod.datasets[0];
    const samples = ds.generate(config);
    const engine = mod.engineFactory(config, ds.id);
    const baseline = mod.baselineFactory ? mod.baselineFactory(config, ds.id) : null;
    const sampleTrace = samples.length > 0 ? await engine.collectSampleTrace(samples[0]) : null;

    set((state) => ({
      moduleId,
      config,
      datasetId: ds.id,
      samples,
      engine,
      baselineEngine: baseline?.engine ?? null,
      baselineLabel: baseline?.label ?? null,
      timeScale: 'epoch',
      isPlaying: false,
      epoch: 0,
      engineRevision: state.engineRevision + 1,
      lossHistory: [],
      accuracyHistory: [],
      baselineLossHistory: [],
      activeSampleTrace: sampleTrace,
      activeSampleIndex: 0,
      currentStepIndex: 0,
      currentNeuronIndex: 0,
      narrationLog: [
        {
          id: state.nextLogId,
          epoch: 0,
          text: `Initialized ${mod.shortTitle} on "${ds.label}" (${samples.length} samples). Press Play to train or Step to animate one calculation.`,
        },
      ],
      nextLogId: state.nextLogId + 1,
    }));
  },

  updateConfig: async (patch: Record<string, any>) => {
    const state = get();
    const mod = getModuleById(state.moduleId);
    if (!mod) return;

    const nextConfig = { ...state.config, ...patch };
    const ds = mod.datasets.find((d) => d.id === state.datasetId) ?? mod.datasets[0];
    const samples = ds.generate(nextConfig);
    const engine = mod.engineFactory(nextConfig, ds.id);
    const baseline = mod.baselineFactory ? mod.baselineFactory(nextConfig, ds.id) : null;
    const sampleTrace = samples.length > 0 ? await engine.collectSampleTrace(samples[0]) : null;

    set((s) => ({
      config: nextConfig,
      samples,
      engine,
      baselineEngine: baseline?.engine ?? null,
      baselineLabel: baseline?.label ?? null,
      isPlaying: false,
      epoch: 0,
      engineRevision: s.engineRevision + 1,
      lossHistory: [],
      accuracyHistory: [],
      baselineLossHistory: [],
      activeSampleTrace: sampleTrace,
      activeSampleIndex: 0,
      currentStepIndex: 0,
      currentNeuronIndex: 0,
      narrationLog: [
        {
          id: s.nextLogId,
          epoch: 0,
          text: `Configuration updated — network rebuilt and training reset.`,
        },
        ...s.narrationLog.slice(0, 99),
      ],
      nextLogId: s.nextLogId + 1,
    }));
  },

  setDataset: async (datasetId: string) => {
    const state = get();
    const mod = getModuleById(state.moduleId);
    if (!mod) return;
    const ds = mod.datasets.find((d) => d.id === datasetId);
    if (!ds) return;

    const samples = ds.generate(state.config);
    const engine = mod.engineFactory(state.config, datasetId);
    const baseline = mod.baselineFactory ? mod.baselineFactory(state.config, datasetId) : null;
    const sampleTrace = samples.length > 0 ? await engine.collectSampleTrace(samples[0]) : null;

    set((s) => ({
      datasetId,
      samples,
      engine,
      baselineEngine: baseline?.engine ?? null,
      baselineLabel: baseline?.label ?? null,
      isPlaying: false,
      epoch: 0,
      engineRevision: s.engineRevision + 1,
      lossHistory: [],
      accuracyHistory: [],
      baselineLossHistory: [],
      activeSampleTrace: sampleTrace,
      activeSampleIndex: 0,
      currentStepIndex: 0,
      currentNeuronIndex: 0,
      narrationLog: [
        {
          id: s.nextLogId,
          epoch: 0,
          text: `Switched dataset to "${ds.label}" — network reset.`,
        },
        ...s.narrationLog.slice(0, 99),
      ],
      nextLogId: s.nextLogId + 1,
    }));
  },

  setTimeScale: (scale: TimeScale) => {
    set({
      timeScale: scale,
      isPlaying: false,
      currentStepIndex: 0,
      currentNeuronIndex: 0,
    });
  },

  setPlaying: (playing: boolean) => set({ isPlaying: playing }),
  togglePlay: () => set((s) => ({ isPlaying: !s.isPlaying })),
  setSpeed: (speed: number) => set({ speed }),

  runOneEpoch: () => {
    const s = get();
    if (!s.engine || s.samples.length === 0) return;

    const lr = Number(s.config.learningRate ?? 0.1);
    const batchSize = Number(s.config.batchSize ?? 8);
    const prevLoss = s.lossHistory.length > 0 ? s.lossHistory[s.lossHistory.length - 1] : null;
    const summary = s.engine.trainEpoch(s.samples, batchSize, lr);

    let baselineLoss: number | null = null;
    if (s.baselineEngine && s.config.compareBaseline !== false) {
      const bSum = s.baselineEngine.trainEpoch(s.samples, batchSize, lr);
      baselineLoss = bSum.avgLoss;
    }

    const logText =
      prevLoss !== null
        ? `Epoch ${summary.epoch}: loss ${prevLoss.toFixed(3)} → ${summary.avgLoss.toFixed(3)} (acc ${(summary.accuracy * 100).toFixed(1)}%)`
        : `Epoch ${summary.epoch}: loss ${summary.avgLoss.toFixed(3)} (acc ${(summary.accuracy * 100).toFixed(1)}%)`;

    const nextLog: NarrationLogEntry[] = [
      { id: s.nextLogId, epoch: summary.epoch, text: logText },
      ...s.narrationLog.slice(0, 99),
    ];

    set({
      epoch: summary.epoch,
      engineRevision: s.engineRevision + 1,
      lossHistory: [...s.lossHistory, summary.avgLoss],
      accuracyHistory: [...s.accuracyHistory, summary.accuracy * 100],
      baselineLossHistory:
        baselineLoss !== null
          ? [...s.baselineLossHistory, baselineLoss]
          : s.baselineLossHistory,
      activeSampleTrace: summary.sampleTrace,
      narrationLog: nextLog,
      nextLogId: s.nextLogId + 1,
    });
  },

  runMultipleEpochs: (count: number) => {
    for (let i = 0; i < count; i++) {
      get().runOneEpoch();
    }
  },

  stepOnce: () => {
    const s = get();
    if (s.timeScale === 'epoch') {
      s.runOneEpoch();
      return;
    }

    const trace = s.activeSampleTrace;
    if (!trace || trace.allSteps.length === 0) return;

    if (s.timeScale === 'pass') {
      const nextStep = (s.currentStepIndex + 1) % trace.allSteps.length;
      set({ currentStepIndex: nextStep, currentNeuronIndex: 0 });
      return;
    }

    // Neuron / step mode: iterate neurons within current layer step, then advance to next step
    const curStep = trace.allSteps[s.currentStepIndex];
    const maxVisible =
      s.engine?.kind === 'mlp' && curStep?.direction !== 'update'
        ? Math.min(curStep.activations.length || 1, 10)
        : 1;

    if (s.currentNeuronIndex + 1 < maxVisible) {
      set({ currentNeuronIndex: s.currentNeuronIndex + 1 });
    } else {
      const nextStep = (s.currentStepIndex + 1) % trace.allSteps.length;
      set({ currentStepIndex: nextStep, currentNeuronIndex: 0 });
    }
  },

  replayLastSample: () => {
    const s = get();
    if (!s.activeSampleTrace) return;
    set({
      timeScale: 'pass',
      currentStepIndex: 0,
      currentNeuronIndex: 0,
      isPlaying: true,
    });
  },

  inspectCustomSample: async (sample: DatasetSample) => {
    const s = get();
    if (!s.engine) return;
    const trace = await s.engine.collectSampleTrace(sample);
    set({
      activeSampleTrace: trace,
      timeScale: 'pass',
      currentStepIndex: 0,
      currentNeuronIndex: 0,
      isPlaying: true,
    });
  },

  reset: async () => {
    const s = get();
    if (!s.engine) return;
    s.engine.reset();
    if (s.baselineEngine) s.baselineEngine.reset();
    const sampleTrace =
      s.samples.length > 0 ? await s.engine.collectSampleTrace(s.samples[0]) : null;
    set((prev) => ({
      isPlaying: false,
      epoch: 0,
      engineRevision: prev.engineRevision + 1,
      lossHistory: [],
      accuracyHistory: [],
      baselineLossHistory: [],
      activeSampleTrace: sampleTrace,
      currentStepIndex: 0,
      currentNeuronIndex: 0,
      narrationLog: [
        {
          id: prev.nextLogId,
          epoch: 0,
          text: 'Network weights reset to initial state.',
        },
      ],
      nextLogId: prev.nextLogId + 1,
    }));
  },
}));
