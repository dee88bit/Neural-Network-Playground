import type { ActivationName, LossName } from '../types';
import {
  Matrix,
  clipMatrixInPlace,
  clipVectorInPlace,
  l2Norm,
  matTVecMul,
  matVecMul,
  outerAddInPlace,
  vecAddInPlace,
} from '../core/matrix';
import { applyActivation, fusedOutputLossAndGrad } from '../core/activations';

export type SequenceMode = 'many-to-one' | 'many-to-many';

export interface RNNStepCache {
  x: Float32Array;
  hPrev: Float32Array;
  z: Float32Array;
  h: Float32Array;
  o: Float32Array;
  y: Float32Array;
}

export interface RNNBackwardTimestepResult {
  t: number;
  dh: Float32Array;
  dz: Float32Array;
  dx: Float32Array;
  dLdo: Float32Array;
  gradNorm: number;
  preActGradNorm: number;
}

/**
 * Hand-derived Vanilla RNN Cell unrolled over time:
 *   z_t = Wxh * x_t + Whh * h_{t-1} + bh
 *   h_t = tanh(z_t)
 *   o_t = Why * h_t + by
 *   y_t = outAct(o_t)
 */
export class RNNCell {
  public readonly inputSize: number;
  public readonly hiddenSize: number;
  public readonly outputSize: number;
  public readonly outputActivation: ActivationName;
  public readonly lossName: LossName;
  public readonly mode: SequenceMode;

  public Wxh: Matrix;
  public Whh: Matrix;
  public bh: Float32Array;
  public Why: Matrix;
  public by: Float32Array;

  public dWxh: Matrix;
  public dWhh: Matrix;
  public dbh: Float32Array;
  public dWhy: Matrix;
  public dby: Float32Array;

  constructor(
    inputSize: number,
    hiddenSize: number,
    outputSize: number,
    outputActivation: ActivationName,
    lossName: LossName,
    mode: SequenceMode,
    rng: () => number,
    recurrentScale = 0.65
  ) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.outputSize = outputSize;
    this.outputActivation = outputActivation;
    this.lossName = lossName;
    this.mode = mode;

    this.Wxh = Matrix.randomXavier(hiddenSize, inputSize, rng, 1.0);
    // Scaled recurrence (default 0.65) clearly demonstrates classic vanishing gradients over time.
    this.Whh = Matrix.randomXavier(hiddenSize, hiddenSize, rng, recurrentScale);
    this.bh = new Float32Array(hiddenSize);
    this.Why = Matrix.randomXavier(outputSize, hiddenSize, rng, 1.0);
    this.by = new Float32Array(outputSize);

    this.dWxh = Matrix.zeros(hiddenSize, inputSize);
    this.dWhh = Matrix.zeros(hiddenSize, hiddenSize);
    this.dbh = new Float32Array(hiddenSize);
    this.dWhy = Matrix.zeros(outputSize, hiddenSize);
    this.dby = new Float32Array(outputSize);
  }

  zeroGrad(): void {
    this.dWxh.zero();
    this.dWhh.zero();
    this.dbh.fill(0);
    this.dWhy.zero();
    this.dby.fill(0);
  }

  forwardSequence(seqInputs: Float32Array[]): RNNStepCache[] {
    const T = seqInputs.length;
    const caches: RNNStepCache[] = new Array(T);
    let hPrev = new Float32Array(this.hiddenSize);

    for (let t = 0; t < T; t++) {
      const x = seqInputs[t];
      const wx = matVecMul(this.Wxh, x, this.bh);
      const wh = matVecMul(this.Whh, hPrev);
      const z = new Float32Array(this.hiddenSize);
      const h = new Float32Array(this.hiddenSize);
      for (let i = 0; i < this.hiddenSize; i++) {
        z[i] = wx[i] + wh[i];
        h[i] = Math.tanh(z[i]);
      }
      const o = matVecMul(this.Why, h, this.by);
      const y = applyActivation(o, this.outputActivation);
      caches[t] = { x, hPrev, z, h, o, y };
      hPrev = h;
    }

    return caches;
  }

  backwardSequence(
    caches: RNNStepCache[],
    seqTargets: Float32Array[],
    accumulate = true
  ): { loss: number; steps: RNNBackwardTimestepResult[] } {
    const T = caches.length;
    const steps: RNNBackwardTimestepResult[] = [];
    let dhNext = new Float32Array(this.hiddenSize);
    let totalLoss = 0;
    const lossScale = this.mode === 'many-to-many' ? 1 / T : 1;

    for (let t = T - 1; t >= 0; t--) {
      const cache = caches[t];
      const dLdo = new Float32Array(this.outputSize);

      const hasLossHere = this.mode === 'many-to-many' || t === T - 1;
      if (hasLossHere) {
        const target =
          this.mode === 'many-to-many' ? seqTargets[t] : seqTargets[seqTargets.length - 1];
        const { loss, grad, isPreActivation } = fusedOutputLossAndGrad(
          cache.y,
          target,
          this.outputActivation,
          this.lossName
        );
        totalLoss += loss * lossScale;

        if (isPreActivation) {
          for (let i = 0; i < this.outputSize; i++) dLdo[i] = grad[i] * lossScale;
        } else {
          // linear or explicit activation derivative for output
          for (let i = 0; i < this.outputSize; i++) {
            let deriv = 1;
            if (this.outputActivation === 'sigmoid') deriv = cache.y[i] * (1 - cache.y[i]);
            else if (this.outputActivation === 'tanh') deriv = 1 - cache.y[i] * cache.y[i];
            else if (this.outputActivation === 'relu') deriv = cache.o[i] > 0 ? 1 : 0;
            dLdo[i] = grad[i] * deriv * lossScale;
          }
        }
      }

      // dh_t = Why^T * dL/do_t + dh_next
      const dhFromOut = matTVecMul(this.Why, dLdo);
      const dh = new Float32Array(this.hiddenSize);
      for (let i = 0; i < this.hiddenSize; i++) {
        dh[i] = dhFromOut[i] + dhNext[i];
      }

      // dz_t = dh_t * (1 - h_t^2)
      const dz = new Float32Array(this.hiddenSize);
      for (let i = 0; i < this.hiddenSize; i++) {
        dz[i] = dh[i] * (1 - cache.h[i] * cache.h[i]);
      }

      const dx = matTVecMul(this.Wxh, dz);

      if (accumulate) {
        if (hasLossHere) {
          outerAddInPlace(this.dWhy, dLdo, cache.h);
          vecAddInPlace(this.dby, dLdo);
        }
        outerAddInPlace(this.dWxh, dz, cache.x);
        outerAddInPlace(this.dWhh, dz, cache.hPrev);
        vecAddInPlace(this.dbh, dz);
      }

      steps.push({
        t,
        dh,
        dz,
        dx,
        dLdo,
        gradNorm: l2Norm(dh),
        preActGradNorm: l2Norm(dz),
      });

      // Backprop gradient to previous hidden state h_{t-1}
      dhNext = new Float32Array(matTVecMul(this.Whh, dz));
    }

    return { loss: totalLoss, steps };
  }

  step(learningRate: number, batchSize: number, clipNorm = 5.0): number {
    const invB = 1 / Math.max(1, batchSize);
    const scaleAll = (m: Matrix) => {
      for (let i = 0; i < m.data.length; i++) m.data[i] *= invB;
    };
    const scaleVec = (v: Float32Array) => {
      for (let i = 0; i < v.length; i++) v[i] *= invB;
    };

    scaleAll(this.dWxh);
    scaleAll(this.dWhh);
    scaleVec(this.dbh);
    scaleAll(this.dWhy);
    scaleVec(this.dby);

    if (clipNorm > 0) {
      clipMatrixInPlace(this.dWxh, clipNorm);
      clipMatrixInPlace(this.dWhh, clipNorm);
      clipVectorInPlace(this.dbh, clipNorm);
      clipMatrixInPlace(this.dWhy, clipNorm);
      clipVectorInPlace(this.dby, clipNorm);
    }

    let deltaSq = 0;
    const applyM = (w: Matrix, g: Matrix) => {
      for (let i = 0; i < w.data.length; i++) {
        const d = learningRate * g.data[i];
        w.data[i] -= d;
        deltaSq += d * d;
      }
    };
    const applyV = (b: Float32Array, g: Float32Array) => {
      for (let i = 0; i < b.length; i++) {
        const d = learningRate * g[i];
        b[i] -= d;
        deltaSq += d * d;
      }
    };

    applyM(this.Wxh, this.dWxh);
    applyM(this.Whh, this.dWhh);
    applyV(this.bh, this.dbh);
    applyM(this.Why, this.dWhy);
    applyV(this.by, this.dby);

    this.zeroGrad();
    return Math.sqrt(deltaSq);
  }

  getParameterCount(): number {
    return (
      this.Wxh.rows * this.Wxh.cols +
      this.Whh.rows * this.Whh.cols +
      this.bh.length +
      this.Why.rows * this.Why.cols +
      this.by.length
    );
  }
}
