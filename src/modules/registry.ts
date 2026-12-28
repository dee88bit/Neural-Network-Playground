import type React from 'react';
import type {
  ArchitectureSummary,
  DatasetSample,
  LayerSnapshot,
  NetworkEngine,
  SampleTrace,
  StepTrace,
} from '../engine/types';
import type { NarrationPayload } from '../components/StepExplainer';

export interface DatasetDescriptor {
  id: string;
  label: string;
  description: string;
  generate: (config: Record<string, any>) => DatasetSample[];
}

export interface VisualizerProps {
  architecture: ArchitectureSummary;
  snapshots: LayerSnapshot[];
  sampleTrace: SampleTrace | null;
  currentStepIndex: number;
  currentNeuronIndex: number;
  timeScale: 'neuron' | 'pass' | 'epoch';
  isPlaying: boolean;
  speed: number;
  epoch: number;
  theme: 'dark' | 'light';
  datasetId: string;
  config: Record<string, any>;
}

export interface ControlPanelProps {
  config: Record<string, any>;
  datasetId: string;
  datasets: DatasetDescriptor[];
  onConfigChange: (patch: Record<string, any>) => void;
  onDatasetChange: (datasetId: string) => void;
}

export interface ExtraPanelProps {
  engine: NetworkEngine | null;
  samples: DatasetSample[];
  datasetId: string;
  epoch: number;
  engineRevision: number;
  activeSampleIndex: number;
  sampleTrace: SampleTrace | null;
  theme: 'dark' | 'light';
  config: Record<string, any>;
  onInspectSample: (sample: DatasetSample) => void;
  onQuickTrainEpochs: (count: number) => void;
}

/**
 * Self-registering room contract.
 * Adding a new architecture (e.g. CNN, Transformer) requires only one folder + one entry in MODULES.
 */
export interface ModuleDescriptor {
  id: string;
  title: string;
  shortTitle: string;
  subtitle: string;
  blurb: string;
  accentColor: string;
  concept: {
    title: string;
    summary: string;
    points: string[];
    formula: string;
  };
  defaultConfig: Record<string, any>;
  datasets: DatasetDescriptor[];
  engineFactory: (config: Record<string, any>, datasetId: string) => NetworkEngine;
  /** Optional baseline engine trained in parallel for loss-curve comparison (e.g. RNN in LSTM room) */
  baselineFactory?: (
    config: Record<string, any>,
    datasetId: string
  ) => { label: string; engine: NetworkEngine } | null;
  narrationSteps: (
    trace: StepTrace,
    neuronIndex: number,
    timeScale: 'neuron' | 'pass' | 'epoch',
    config: Record<string, any>
  ) => NarrationPayload;
  showAccuracyAxis?: boolean;
  ControlPanel: React.FC<ControlPanelProps>;
  Visualizer: React.FC<VisualizerProps>;
  ExtraPanel?: React.FC<ExtraPanelProps>;
}

// Placeholder — populated after room modules are imported below
let REGISTERED_MODULES: ModuleDescriptor[] = [];

export function registerModules(mods: ModuleDescriptor[]): void {
  REGISTERED_MODULES = mods;
}

export function getModules(): ModuleDescriptor[] {
  return REGISTERED_MODULES;
}

export function getModuleById(id: string): ModuleDescriptor | undefined {
  return REGISTERED_MODULES.find((m) => m.id === id);
}
