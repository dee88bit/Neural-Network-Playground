import type { ActivationName, StepTrace } from '../types';
import {
  Matrix,
  matTVecMul,
  matVecMul,
  matrixToPreview2D,
  outerAddInPlace,
  outerProduct2D,
  toNumberArray,
  l2Norm,
} from '../core/matrix';
import { activationBackward, applyActivation } from '../core/activations';

/**
 * Hand-derived Dense (fully connected) layer:
 *   Forward:  z = W x + b,   a = act(z)
 *   Backward: dz = dL/da * act'(z)  (or fused dL/dz)
 *             dW += dz x^T,  db += dz,  dx = W^T dz
 */
export class DenseLayer {
  public readonly layerId: string;
  public readonly inSize: number;
  public readonly outSize: number;
  public readonly activation: ActivationName;

  public weights: Matrix;
  public biases: Float32Array;
  public gradW: Matrix;
  public gradB: Float32Array;
  public velW: Matrix;
  public velB: Float32Array;

  // Cached per-sample forward state for backward pass
  public lastInput: Float32Array;
  public lastZ: Float32Array;
  public lastA: Float32Array;

  // Reusable scratch buffers
  private readonly bufZ: Float32Array;
  private readonly bufA: Float32Array;
  private readonly bufDz: Float32Array;
  private readonly bufDx: Float32Array;

  constructor(
    layerId: string,
    inSize: number,
    outSize: number,
    activation: ActivationName,
    rng: () => number
  ) {
    this.layerId = layerId;
    this.inSize = inSize;
    this.outSize = outSize;
    this.activation = activation;

    this.weights =
      activation === 'relu'
        ? Matrix.randomHe(outSize, inSize, rng)
        : Matrix.randomXavier(outSize, inSize, rng);
    this.biases = new Float32Array(outSize);
    this.gradW = Matrix.zeros(outSize, inSize);
    this.gradB = new Float32Array(outSize);
    this.velW = Matrix.zeros(outSize, inSize);
    this.velB = new Float32Array(outSize);

    this.lastInput = new Float32Array(inSize);
    this.lastZ = new Float32Array(outSize);
    this.lastA = new Float32Array(outSize);

    this.bufZ = new Float32Array(outSize);
    this.bufA = new Float32Array(outSize);
    this.bufDz = new Float32Array(outSize);
    this.bufDx = new Float32Array(inSize);
  }

  forwardFast(x: Float32Array): Float32Array {
    this.lastInput.set(x);
    matVecMul(this.weights, x, this.biases, this.bufZ);
    applyActivation(this.bufZ, this.activation, this.bufA);
    this.lastZ.set(this.bufZ);
    this.lastA.set(this.bufA);
    return this.lastA;
  }

  forwardWithTrace(x: Float32Array, layerIndex: number): StepTrace {
    const a = this.forwardFast(x);
    return {
      layerId: this.layerId,
      layerIndex,
      direction: 'forward',
      activationName: this.activation,
      inputs: toNumberArray(x),
      weights: matrixToPreview2D(this.weights, 12, 12),
      biases: toNumberArray(this.biases),
      preActivations: toNumberArray(this.lastZ),
      activations: toNumberArray(a),
    };
  }

  backwardFast(grad: Float32Array, isPreActivationGrad = false): Float32Array {
    const dz = isPreActivationGrad
      ? grad
      : activationBackward(this.lastZ, this.lastA, grad, this.activation, this.bufDz);
    outerAddInPlace(this.gradW, dz, this.lastInput);
    for (let i = 0; i < this.outSize; i++) {
      this.gradB[i] += dz[i];
    }
    return matTVecMul(this.weights, dz, this.bufDx);
  }

  backwardWithTrace(
    grad: Float32Array,
    layerIndex: number,
    isPreActivationGrad = false
  ): { dLdx: Float32Array; trace: StepTrace } {
    const dz = isPreActivationGrad
      ? new Float32Array(grad)
      : activationBackward(this.lastZ, this.lastA, grad, this.activation, new Float32Array(this.outSize));
    const dLdx = matTVecMul(this.weights, dz, new Float32Array(this.inSize));
    const weightGrads =
      this.outSize <= 12 && this.inSize <= 12 ? outerProduct2D(dz, this.lastInput) : undefined;

    return {
      dLdx,
      trace: {
        layerId: this.layerId,
        layerIndex,
        direction: 'backward',
        activationName: this.activation,
        inputs: toNumberArray(this.lastInput),
        weights: matrixToPreview2D(this.weights, 12, 12),
        biases: toNumberArray(this.biases),
        preActivations: toNumberArray(this.lastZ),
        activations: toNumberArray(this.lastA),
        gradients: toNumberArray(dz),
        biasGradients: toNumberArray(dz),
        weightGradients: weightGrads,
        inputGradients: toNumberArray(dLdx),
        gradNorm: l2Norm(dz),
      },
    };
  }

  zeroGrad(): void {
    this.gradW.zero();
    this.gradB.fill(0);
  }

  step(learningRate: number, batchSize: number, momentum = 0): number {
    const invBatch = 1 / Math.max(1, batchSize);
    const w = this.weights.data;
    const gw = this.gradW.data;
    const vw = this.velW.data;
    let deltaSqSum = 0;

    for (let i = 0; i < w.length; i++) {
      const g = gw[i] * invBatch;
      if (momentum > 0) {
        vw[i] = momentum * vw[i] - learningRate * g;
        w[i] += vw[i];
        deltaSqSum += vw[i] * vw[i];
      } else {
        const d = learningRate * g;
        w[i] -= d;
        deltaSqSum += d * d;
      }
    }

    const b = this.biases;
    const gb = this.gradB;
    const vb = this.velB;
    for (let i = 0; i < b.length; i++) {
      const g = gb[i] * invBatch;
      if (momentum > 0) {
        vb[i] = momentum * vb[i] - learningRate * g;
        b[i] += vb[i];
        deltaSqSum += vb[i] * vb[i];
      } else {
        const d = learningRate * g;
        b[i] -= d;
        deltaSqSum += d * d;
      }
    }

    this.zeroGrad();
    return Math.sqrt(deltaSqSum);
  }

  getParameterCount(): number {
    return this.weights.rows * this.weights.cols + this.biases.length;
  }
}
