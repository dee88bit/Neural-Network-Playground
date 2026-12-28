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
import { fusedOutputLossAndGrad } from '../core/activations';
import { DenseLayer } from './DenseLayer';

export interface MLPConfig {
  layerSizes: number[];
  hiddenActivation: ActivationName;
  outputActivation?: ActivationName;
  loss: LossName;
  momentum?: number;
  seed?: number;
}

export class MLPNetwork implements NetworkEngine {
  public readonly kind = 'mlp' as const;
  public readonly config: MLPConfig;
  public layers: DenseLayer[] = [];

  private epoch = 0;
  private rng: () => number;
  private seed: number;

  constructor(config: MLPConfig) {
    if (config.layerSizes.length < 2) {
      throw new Error('MLP requires at least 2 layer sizes (input and output)');
    }
    this.config = { ...config };
    this.seed = config.seed ?? 1337;
    this.rng = createRng(this.seed);
    this.buildLayers();
  }

  private buildLayers(): void {
    this.layers = [];
    const sizes = this.config.layerSizes;
    const outputAct =
      this.config.outputActivation ??
      (this.config.loss === 'cross-entropy'
        ? 'softmax'
        : this.config.loss === 'bce'
        ? 'sigmoid'
        : 'linear');

    for (let i = 0; i < sizes.length - 1; i++) {
      const isOutput = i === sizes.length - 2;
      const act = isOutput ? outputAct : this.config.hiddenActivation;
      const layerId = isOutput ? `output` : `hidden-${i + 1}`;
      this.layers.push(new DenseLayer(layerId, sizes[i], sizes[i + 1], act, this.rng));
    }
  }

  reset(seed?: number): void {
    if (seed !== undefined) this.seed = seed;
    this.rng = createRng(this.seed);
    this.epoch = 0;
    this.buildLayers();
  }

  private extractIO(sample: DatasetSample): { x: Float32Array; y: Float32Array } {
    const rawX = sample.inputs ?? (sample.seqInputs ? sample.seqInputs.flat() : []);
    const rawY =
      sample.target ?? (sample.seqTargets ? sample.seqTargets[sample.seqTargets.length - 1] : []);
    return {
      x: rawX instanceof Float32Array ? rawX : Float32Array.from(rawX),
      y: rawY instanceof Float32Array ? rawY : Float32Array.from(rawY),
    };
  }

  forwardFast(x: Float32Array): Float32Array {
    let cur = x;
    for (let i = 0; i < this.layers.length; i++) {
      cur = this.layers[i].forwardFast(cur);
    }
    return cur;
  }

  predict(sample: DatasetSample): number[] {
    const { x } = this.extractIO(sample);
    return toNumberArray(this.forwardFast(x));
  }

  /** Computes exact gradients on a single sample without mutating weights. Used by gradient checks. */
  computeSampleGradients(x: Float32Array, target: Float32Array): { loss: number; dLdx: Float32Array } {
    for (const layer of this.layers) layer.zeroGrad();
    const out = this.forwardFast(x);
    const outLayer = this.layers[this.layers.length - 1];
    const { loss, grad, isPreActivation } = fusedOutputLossAndGrad(
      out,
      target,
      outLayer.activation,
      this.config.loss
    );
    let dLda = grad;
    for (let i = this.layers.length - 1; i >= 0; i--) {
      dLda = this.layers[i].backwardFast(dLda, i === this.layers.length - 1 && isPreActivation);
    }
    return { loss, dLdx: dLda };
  }

  async *forwardTrace(sample: DatasetSample): AsyncGenerator<StepTrace, number[], void> {
    const { x, y } = this.extractIO(sample);
    let cur: Float32Array = x;
    let finalOut: Float32Array = x;
    for (let i = 0; i < this.layers.length; i++) {
      const trace = this.layers[i].forwardWithTrace(cur, i);
      if (i === this.layers.length - 1) {
        trace.target = toNumberArray(y);
        trace.outputValues = trace.activations;
      }
      yield trace;
      cur = this.layers[i].lastA;
      finalOut = cur;
    }
    return toNumberArray(finalOut);
  }

  async *backwardTrace(sample: DatasetSample): AsyncGenerator<StepTrace, void, void> {
    const { x, y } = this.extractIO(sample);
    const out = this.forwardFast(x);
    const outLayer = this.layers[this.layers.length - 1];
    const { loss, grad, isPreActivation } = fusedOutputLossAndGrad(
      out,
      y,
      outLayer.activation,
      this.config.loss
    );

    let curGrad = grad;
    for (let i = this.layers.length - 1; i >= 0; i--) {
      const usePre = i === this.layers.length - 1 && isPreActivation;
      const { dLdx, trace } = this.layers[i].backwardWithTrace(curGrad, i, usePre);
      if (i === this.layers.length - 1) {
        trace.lossValue = loss;
        trace.target = toNumberArray(y);
        trace.outputValues = toNumberArray(out);
      }
      yield trace;
      curGrad = dLdx;
    }
  }

  async collectSampleTrace(sample: DatasetSample): Promise<SampleTrace> {
    const { x, y } = this.extractIO(sample);
    const forwardSteps: StepTrace[] = [];
    let cur = x;
    for (let i = 0; i < this.layers.length; i++) {
      const tr = this.layers[i].forwardWithTrace(cur, i);
      if (i === this.layers.length - 1) {
        tr.target = toNumberArray(y);
        tr.outputValues = tr.activations;
      }
      forwardSteps.push(tr);
      cur = this.layers[i].lastA;
    }

    const outLayer = this.layers[this.layers.length - 1];
    const { loss, grad, isPreActivation } = fusedOutputLossAndGrad(
      cur,
      y,
      outLayer.activation,
      this.config.loss
    );

    const backwardSteps: StepTrace[] = [];
    let curGrad = grad;
    for (let i = this.layers.length - 1; i >= 0; i--) {
      const usePre = i === this.layers.length - 1 && isPreActivation;
      const { dLdx, trace } = this.layers[i].backwardWithTrace(curGrad, i, usePre);
      if (i === this.layers.length - 1) {
        trace.lossValue = loss;
        trace.target = toNumberArray(y);
        trace.outputValues = toNumberArray(cur);
      }
      backwardSteps.push(trace);
      curGrad = dLdx;
    }

    const updateStep: StepTrace = {
      layerId: 'update',
      direction: 'update',
      layerIndex: this.layers.length,
      inputs: toNumberArray(x),
      weights: matrixToPreview2D(this.layers[0].weights, 12, 12),
      preActivations: [],
      activations: toNumberArray(cur),
      target: toNumberArray(y),
      lossValue: loss,
      updateDeltaNorm: backwardSteps.reduce((acc, s) => acc + (s.gradNorm ?? 0), 0),
    };

    return {
      input: toNumberArray(x),
      target: toNumberArray(y),
      output: toNumberArray(cur),
      loss,
      forwardSteps,
      backwardSteps,
      updateStep,
      allSteps: [...forwardSteps, ...backwardSteps, updateStep],
    };
  }

  private collectSampleTraceSync(sample: DatasetSample, deltaNorm: number): SampleTrace {
    const { x, y } = this.extractIO(sample);
    const forwardSteps: StepTrace[] = [];
    let cur = x;
    for (let i = 0; i < this.layers.length; i++) {
      const tr = this.layers[i].forwardWithTrace(cur, i);
      if (i === this.layers.length - 1) {
        tr.target = toNumberArray(y);
        tr.outputValues = tr.activations;
      }
      forwardSteps.push(tr);
      cur = this.layers[i].lastA;
    }

    const outLayer = this.layers[this.layers.length - 1];
    const { loss, grad, isPreActivation } = fusedOutputLossAndGrad(
      cur,
      y,
      outLayer.activation,
      this.config.loss
    );

    const backwardSteps: StepTrace[] = [];
    let curGrad = grad;
    for (let i = this.layers.length - 1; i >= 0; i--) {
      const usePre = i === this.layers.length - 1 && isPreActivation;
      const { dLdx, trace } = this.layers[i].backwardWithTrace(curGrad, i, usePre);
      if (i === this.layers.length - 1) {
        trace.lossValue = loss;
        trace.target = toNumberArray(y);
        trace.outputValues = toNumberArray(cur);
      }
      backwardSteps.push(trace);
      curGrad = dLdx;
    }

    const updateStep: StepTrace = {
      layerId: 'update',
      direction: 'update',
      layerIndex: this.layers.length,
      inputs: toNumberArray(x),
      weights: matrixToPreview2D(this.layers[0].weights, 12, 12),
      preActivations: [],
      activations: toNumberArray(cur),
      target: toNumberArray(y),
      lossValue: loss,
      updateDeltaNorm: deltaNorm,
    };

    return {
      input: toNumberArray(x),
      target: toNumberArray(y),
      output: toNumberArray(cur),
      loss,
      forwardSteps,
      backwardSteps,
      updateStep,
      allSteps: [...forwardSteps, ...backwardSteps, updateStep],
    };
  }

  trainEpoch(dataset: DatasetSample[], batchSize: number, learningRate: number): EpochSummary {
    const n = dataset.length;
    const bs = Math.max(1, Math.min(batchSize, n));
    const momentum = this.config.momentum ?? 0.4;
    const order = shuffleIndices(n, this.rng);

    for (const layer of this.layers) layer.zeroGrad();

    let totalLoss = 0;
    let correct = 0;
    let accumCount = 0;
    let lastDeltaNorm = 0;
    const outLayer = this.layers[this.layers.length - 1];

    for (let idx = 0; idx < n; idx++) {
      const sample = dataset[order[idx]];
      const { x, y } = this.extractIO(sample);
      const out = this.forwardFast(x);
      const { loss, grad, isPreActivation } = fusedOutputLossAndGrad(
        out,
        y,
        outLayer.activation,
        this.config.loss
      );
      totalLoss += loss;

      if (this.config.loss === 'cross-entropy' || y.length > 1) {
        if (argmax(out) === argmax(y)) correct++;
      } else if (this.config.loss === 'bce') {
        const predClass = out[0] >= 0.5 ? 1 : 0;
        const trueClass = y[0] >= 0.5 ? 1 : 0;
        if (predClass === trueClass) correct++;
      } else {
        // regression pseudo-accuracy (within 0.15 tolerance)
        if (Math.abs(out[0] - y[0]) < 0.15) correct++;
      }

      let curGrad = grad;
      for (let l = this.layers.length - 1; l >= 0; l--) {
        curGrad = this.layers[l].backwardFast(
          curGrad,
          l === this.layers.length - 1 && isPreActivation
        );
      }

      accumCount++;
      if (accumCount >= bs || idx === n - 1) {
        let stepNorm = 0;
        for (const layer of this.layers) {
          stepNorm += layer.step(learningRate, accumCount, momentum);
        }
        lastDeltaNorm = stepNorm;
        accumCount = 0;
      }
    }

    this.epoch++;
    const repSample = dataset[order[n - 1]];
    const sampleTrace = this.collectSampleTraceSync(repSample, lastDeltaNorm);

    return {
      epoch: this.epoch,
      avgLoss: totalLoss / Math.max(1, n),
      accuracy: correct / Math.max(1, n),
      sampleTrace,
    };
  }

  /** Fast 2D decision-boundary evaluation over a grid for visualization. */
  predict2DGrid(xMin: number, xMax: number, yMin: number, yMax: number, res: number): Float32Array {
    const grid = new Float32Array(res * res);
    const pt = new Float32Array(2);
    for (let row = 0; row < res; row++) {
      // top of canvas = yMax
      const y = yMax - (row / Math.max(1, res - 1)) * (yMax - yMin);
      for (let col = 0; col < res; col++) {
        const x = xMin + (col / Math.max(1, res - 1)) * (xMax - xMin);
        pt[0] = x;
        pt[1] = y;
        const out = this.forwardFast(pt);
        grid[row * res + col] = out.length > 1 ? out[1] : out[0];
      }
    }
    return grid;
  }

  getSnapshots(): LayerSnapshot[] {
    return this.layers.map((layer) => ({
      layerId: layer.layerId,
      inSize: layer.inSize,
      outSize: layer.outSize,
      weights: matrixToPreview2D(layer.weights, 16, 16),
      biases: toNumberArray(layer.biases),
      activation: layer.activation,
    }));
  }

  getArchitectureSummary(): ArchitectureSummary {
    return {
      layerSizes: [...this.config.layerSizes],
      inputSize: this.config.layerSizes[0],
      outputSize: this.config.layerSizes[this.config.layerSizes.length - 1],
      parameterCount: this.layers.reduce((sum, l) => sum + l.getParameterCount(), 0),
    };
  }
}
