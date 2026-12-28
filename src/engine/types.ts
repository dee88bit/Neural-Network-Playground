export type ActivationName = 'sigmoid' | 'tanh' | 'relu' | 'linear' | 'softmax';
export type LossName = 'mse' | 'bce' | 'cross-entropy';

/**
 * Shared trace contract emitted by every layer/cell type (MLP, RNN, LSTM, future CNN/Transformer).
 * Visualizers consume StepTrace objects without special-casing any network architecture.
 */
export interface StepTrace {
  layerId: string;
  inputs: number[];
  weights: number[][];
  preActivations: number[];
  activations: number[];
  gradients?: number[];
  gateValues?: Record<string, number[]>; // LSTM: forget/input/output/candidate/cellState/hiddenState
  direction?: 'forward' | 'backward' | 'update';
  layerIndex?: number;
  timestep?: number;
  activationName?: ActivationName;
  biases?: number[];
  weightGradients?: number[][];
  biasGradients?: number[];
  inputGradients?: number[];
  gradNorm?: number;
  cellGradNorm?: number;
  lossValue?: number;
  target?: number[];
  outputValues?: number[];
  tokenInput?: string;
  tokenTarget?: string;
  tokenPredicted?: string;
  /** Optional raw parameter update delta magnitude for update flash */
  updateDeltaNorm?: number;
}

export interface SampleTrace {
  input: number[] | number[][];
  target: number[] | number[][];
  output: number[] | number[][];
  loss: number;
  forwardSteps: StepTrace[];
  backwardSteps: StepTrace[];
  updateStep: StepTrace;
  allSteps: StepTrace[];
}

export interface EpochSummary {
  epoch: number;
  avgLoss: number;
  accuracy: number;
  sampleTrace: SampleTrace;
}

export interface LayerSnapshot {
  layerId: string;
  inSize: number;
  outSize: number;
  weights: number[][];
  biases: number[];
  activation: ActivationName;
}

export interface DatasetSample {
  inputs?: number[];
  target?: number[];
  seqInputs?: number[][];
  seqTargets?: number[][];
  label?: number;
  tokens?: string[];
  targetTokens?: string[];
}

export interface ArchitectureSummary {
  layerSizes: number[];
  sequenceLength?: number;
  hiddenSize?: number;
  inputSize?: number;
  outputSize?: number;
  parameterCount: number;
}

export interface NetworkEngine {
  readonly kind: 'mlp' | 'rnn' | 'lstm';
  forwardTrace(sample: DatasetSample): AsyncGenerator<StepTrace, number[] | number[][], void>;
  backwardTrace(sample: DatasetSample): AsyncGenerator<StepTrace, void, void>;
  collectSampleTrace(sample: DatasetSample): Promise<SampleTrace>;
  trainEpoch(dataset: DatasetSample[], batchSize: number, learningRate: number): EpochSummary;
  predict(sample: DatasetSample): number[] | number[][];
  getSnapshots(): LayerSnapshot[];
  getArchitectureSummary(): ArchitectureSummary;
  reset(seed?: number): void;
}
