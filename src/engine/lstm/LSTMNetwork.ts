import type {
  ActivationName,
  ArchitectureSummary,
  DatasetSample,
  EpochSummary,
  LayerSnapshot,
  LossName,
  NetworkEngine,
  SampleTrace,
  StepTrace,
} from '../types';
import { argmax, createRng, matrixToPreview2D, shuffleIndices, toNumberArray } from '../core/matrix';
import { LSTMCell } from './LSTMCell';
import type { SequenceMode } from '../rnn/RNNCell';

export interface LSTMConfig {
  inputSize: number;
  hiddenSize: number;
  outputSize: number;
  outputActivation?: ActivationName;
  loss: LossName;
  mode: SequenceMode;
  seed?: number;
}

export class LSTMNetwork implements NetworkEngine {
  public readonly kind = 'lstm' as const;
  public readonly config: LSTMConfig;
  public cell!: LSTMCell;

  private epoch = 0;
  private seed: number;
  private rng: () => number;
  private lastSeqLength = 8;

  constructor(config: LSTMConfig) {
    this.config = { ...config };
    this.seed = config.seed ?? 3030;
    this.rng = createRng(this.seed);
    this.buildCell();
  }

  private buildCell(): void {
    const outAct =
      this.config.outputActivation ??
      (this.config.loss === 'cross-entropy' ? 'softmax' : 'linear');
    this.cell = new LSTMCell(
      this.config.inputSize,
      this.config.hiddenSize,
      this.config.outputSize,
      outAct,
      this.config.loss,
      this.config.mode,
      this.rng
    );
  }

  reset(seed?: number): void {
    if (seed !== undefined) this.seed = seed;
    this.rng = createRng(this.seed);
    this.epoch = 0;
    this.buildCell();
  }

  private extractSeq(sample: DatasetSample): { xs: Float32Array[]; ys: Float32Array[] } {
    const rawX = sample.seqInputs ?? (sample.inputs ? [sample.inputs] : []);
    const rawY = sample.seqTargets ?? (sample.target ? [sample.target] : []);
    this.lastSeqLength = Math.max(1, rawX.length);
    return {
      xs: rawX.map((v) => Float32Array.from(v)),
      ys: rawY.map((v) => Float32Array.from(v)),
    };
  }

  predict(sample: DatasetSample): number[][] {
    const { xs } = this.extractSeq(sample);
    const caches = this.cell.forwardSequence(xs);
    return caches.map((c) => toNumberArray(c.y));
  }

  computeSampleGradients(
    seqInputs: Float32Array[],
    seqTargets: Float32Array[]
  ): { loss: number; dxList: Float32Array[] } {
    this.cell.zeroGrad();
    const caches = this.cell.forwardSequence(seqInputs);
    const { loss, steps } = this.cell.backwardSequence(caches, seqTargets, true);
    const dxList = new Array<Float32Array>(seqInputs.length);
    for (const st of steps) dxList[st.t] = st.dx;
    return { loss, dxList };
  }

  private makeGateValues(cache: ReturnType<LSTMCell['forwardSequence']>[number]) {
    return {
      forget: toNumberArray(cache.f),
      input: toNumberArray(cache.i),
      output: toNumberArray(cache.o),
      candidate: toNumberArray(cache.g),
      cellState: toNumberArray(cache.c),
      hiddenState: toNumberArray(cache.h),
    };
  }

  async *forwardTrace(sample: DatasetSample): AsyncGenerator<StepTrace, number[][], void> {
    const { xs, ys } = this.extractSeq(sample);
    const caches = this.cell.forwardSequence(xs);
    const wfPreview = matrixToPreview2D(this.cell.Wf, 12, 12);

    for (let t = 0; t < caches.length; t++) {
      const c = caches[t];
      const targetVec =
        this.config.mode === 'many-to-many'
          ? ys[t]
          : t === caches.length - 1
          ? ys[ys.length - 1]
          : undefined;
      yield {
        layerId: `t-${t}`,
        layerIndex: t,
        timestep: t,
        direction: 'forward',
        activationName: 'tanh',
        inputs: toNumberArray(c.x),
        weights: wfPreview,
        preActivations: toNumberArray(c.zg),
        activations: toNumberArray(c.h),
        outputValues: toNumberArray(c.y),
        target: targetVec ? toNumberArray(targetVec) : undefined,
        tokenInput: sample.tokens?.[t],
        tokenTarget: sample.targetTokens?.[t],
        gateValues: this.makeGateValues(c),
      };
    }

    return caches.map((c) => toNumberArray(c.y));
  }

  async *backwardTrace(sample: DatasetSample): AsyncGenerator<StepTrace, void, void> {
    const { xs, ys } = this.extractSeq(sample);
    const caches = this.cell.forwardSequence(xs);
    const { loss, steps } = this.cell.backwardSequence(caches, ys, false);
    const wfPreview = matrixToPreview2D(this.cell.Wf, 12, 12);

    for (const st of steps) {
      const c = caches[st.t];
      yield {
        layerId: `t-${st.t}`,
        layerIndex: st.t,
        timestep: st.t,
        direction: 'backward',
        activationName: 'tanh',
        inputs: toNumberArray(c.x),
        weights: wfPreview,
        preActivations: toNumberArray(c.zg),
        activations: toNumberArray(c.h),
        gradients: toNumberArray(st.dc),
        inputGradients: toNumberArray(st.dx),
        gradNorm: st.gradNorm,
        cellGradNorm: st.cellGradNorm,
        outputValues: toNumberArray(c.y),
        lossValue: loss,
        tokenInput: sample.tokens?.[st.t],
        tokenTarget: sample.targetTokens?.[st.t],
        gateValues: this.makeGateValues(c),
      };
    }
  }

  private collectSampleTraceSync(sample: DatasetSample, deltaNorm: number): SampleTrace {
    const { xs, ys } = this.extractSeq(sample);
    const caches = this.cell.forwardSequence(xs);
    const { loss, steps } = this.cell.backwardSequence(caches, ys, false);
    const wfPreview = matrixToPreview2D(this.cell.Wf, 12, 12);

    const forwardSteps: StepTrace[] = caches.map((c, t) => {
      const targetVec =
        this.config.mode === 'many-to-many'
          ? ys[t]
          : t === caches.length - 1
          ? ys[ys.length - 1]
          : undefined;
      return {
        layerId: `t-${t}`,
        layerIndex: t,
        timestep: t,
        direction: 'forward',
        activationName: 'tanh',
        inputs: toNumberArray(c.x),
        weights: wfPreview,
        preActivations: toNumberArray(c.zg),
        activations: toNumberArray(c.h),
        outputValues: toNumberArray(c.y),
        target: targetVec ? toNumberArray(targetVec) : undefined,
        tokenInput: sample.tokens?.[t],
        tokenTarget: sample.targetTokens?.[t],
        gateValues: this.makeGateValues(c),
      };
    });

    const backwardSteps: StepTrace[] = steps.map((st) => {
      const c = caches[st.t];
      return {
        layerId: `t-${st.t}`,
        layerIndex: st.t,
        timestep: st.t,
        direction: 'backward',
        activationName: 'tanh',
        inputs: toNumberArray(c.x),
        weights: wfPreview,
        preActivations: toNumberArray(c.zg),
        activations: toNumberArray(c.h),
        gradients: toNumberArray(st.dc),
        inputGradients: toNumberArray(st.dx),
        gradNorm: st.gradNorm,
        cellGradNorm: st.cellGradNorm,
        outputValues: toNumberArray(c.y),
        lossValue: loss,
        tokenInput: sample.tokens?.[st.t],
        tokenTarget: sample.targetTokens?.[st.t],
        gateValues: this.makeGateValues(c),
      };
    });

    const lastC = caches[caches.length - 1];
    const updateStep: StepTrace = {
      layerId: 'update',
      direction: 'update',
      layerIndex: caches.length,
      inputs: toNumberArray(lastC.x),
      weights: wfPreview,
      preActivations: [],
      activations: toNumberArray(lastC.h),
      outputValues: toNumberArray(lastC.y),
      lossValue: loss,
      updateDeltaNorm: deltaNorm,
      gateValues: this.makeGateValues(lastC),
    };

    return {
      input: xs.map(toNumberArray),
      target: ys.map(toNumberArray),
      output: caches.map((c) => toNumberArray(c.y)),
      loss,
      forwardSteps,
      backwardSteps,
      updateStep,
      allSteps: [...forwardSteps, ...backwardSteps, updateStep],
    };
  }

  async collectSampleTrace(sample: DatasetSample): Promise<SampleTrace> {
    return this.collectSampleTraceSync(sample, 0);
  }

  trainEpoch(dataset: DatasetSample[], batchSize: number, learningRate: number): EpochSummary {
    const n = dataset.length;
    const bs = Math.max(1, Math.min(batchSize, n));
    const order = shuffleIndices(n, this.rng);

    this.cell.zeroGrad();
    let totalLoss = 0;
    let correct = 0;
    let totalCount = 0;
    let accum = 0;
    let lastDeltaNorm = 0;

    for (let idx = 0; idx < n; idx++) {
      const sample = dataset[order[idx]];
      const { xs, ys } = this.extractSeq(sample);
      const caches = this.cell.forwardSequence(xs);
      const { loss } = this.cell.backwardSequence(caches, ys, true);
      totalLoss += loss;

      if (this.config.mode === 'many-to-many') {
        for (let t = 0; t < caches.length; t++) {
          if (this.config.loss === 'cross-entropy') {
            if (argmax(caches[t].y) === argmax(ys[t])) correct++;
          } else {
            if (Math.abs(caches[t].y[0] - ys[t][0]) < 0.15) correct++;
          }
          totalCount++;
        }
      } else {
        const lastY = caches[caches.length - 1].y;
        const target = ys[ys.length - 1];
        if (this.config.loss === 'cross-entropy') {
          if (argmax(lastY) === argmax(target)) correct++;
        } else {
          if (Math.abs(lastY[0] - target[0]) < 0.15) correct++;
        }
        totalCount++;
      }

      accum++;
      if (accum >= bs || idx === n - 1) {
        lastDeltaNorm = this.cell.step(learningRate, accum, 5.0);
        accum = 0;
      }
    }

    this.epoch++;
    const repSample = dataset[order[n - 1]];
    return {
      epoch: this.epoch,
      avgLoss: totalLoss / Math.max(1, n),
      accuracy: correct / Math.max(1, totalCount),
      sampleTrace: this.collectSampleTraceSync(repSample, lastDeltaNorm),
    };
  }

  getSnapshots(): LayerSnapshot[] {
    return [
      {
        layerId: 'W_f (Forget Gate)',
        inSize: this.cell.concatSize,
        outSize: this.config.hiddenSize,
        weights: matrixToPreview2D(this.cell.Wf, 16, 16),
        biases: toNumberArray(this.cell.bf),
        activation: 'sigmoid',
      },
      {
        layerId: 'W_i (Input Gate)',
        inSize: this.cell.concatSize,
        outSize: this.config.hiddenSize,
        weights: matrixToPreview2D(this.cell.Wi, 16, 16),
        biases: toNumberArray(this.cell.bi),
        activation: 'sigmoid',
      },
      {
        layerId: 'W_g (Candidate)',
        inSize: this.cell.concatSize,
        outSize: this.config.hiddenSize,
        weights: matrixToPreview2D(this.cell.Wg, 16, 16),
        biases: toNumberArray(this.cell.bg),
        activation: 'tanh',
      },
      {
        layerId: 'W_o (Output Gate)',
        inSize: this.cell.concatSize,
        outSize: this.config.hiddenSize,
        weights: matrixToPreview2D(this.cell.Wo, 16, 16),
        biases: toNumberArray(this.cell.bo),
        activation: 'sigmoid',
      },
    ];
  }

  getArchitectureSummary(): ArchitectureSummary {
    return {
      layerSizes: [this.config.inputSize, this.config.hiddenSize, this.config.outputSize],
      sequenceLength: this.lastSeqLength,
      hiddenSize: this.config.hiddenSize,
      inputSize: this.config.inputSize,
      outputSize: this.config.outputSize,
      parameterCount: this.cell.getParameterCount(),
    };
  }
}
