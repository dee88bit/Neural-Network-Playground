import type { ActivationName, LossName } from '../types';
import {
  Matrix,
  clipMatrixInPlace,
  clipVectorInPlace,
  concatVec,
  l2Norm,
  matTVecMul,
  matVecMul,
  outerAddInPlace,
  vecAddInPlace,
} from '../core/matrix';
import { applyActivation, fusedOutputLossAndGrad, sigmoidScalar } from '../core/activations';
import type { SequenceMode } from '../rnn/RNNCell';

export interface LSTMStepCache {
  x: Float32Array;
  hPrev: Float32Array;
  cPrev: Float32Array;
  u: Float32Array; // [hPrev, x]
  zf: Float32Array;
  zi: Float32Array;
  zg: Float32Array;
  zo: Float32Array;
  f: Float32Array;
  i: Float32Array;
  g: Float32Array; // candidate c_tilde
  o: Float32Array;
  c: Float32Array;
  tanhC: Float32Array;
  h: Float32Array;
  v: Float32Array;
  y: Float32Array;
}

export interface LSTMBackwardTimestepResult {
  t: number;
  dh: Float32Array;
  dc: Float32Array;
  dzf: Float32Array;
  dzi: Float32Array;
  dzg: Float32Array;
  dzo: Float32Array;
  dx: Float32Array;
  gradNorm: number;
  cellGradNorm: number;
}

/**
 * Hand-derived LSTM Cell unrolled over time:
 *   u_t = [h_{t-1}; x_t]
 *   f_t = sigmoid(Wf u_t + bf)
 *   i_t = sigmoid(Wi u_t + bi)
 *   g_t = tanh(Wg u_t + bg)          (candidate c̃_t)
 *   o_t = sigmoid(Wo u_t + bo)
 *   c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
 *   h_t = o_t ⊙ tanh(c_t)
 *   v_t = Why h_t + by,   y_t = outAct(v_t)
 */
export class LSTMCell {
  public readonly inputSize: number;
  public readonly hiddenSize: number;
  public readonly outputSize: number;
  public readonly concatSize: number;
  public readonly outputActivation: ActivationName;
  public readonly lossName: LossName;
  public readonly mode: SequenceMode;

  public Wf: Matrix;
  public bf: Float32Array;
  public Wi: Matrix;
  public bi: Float32Array;
  public Wg: Matrix;
  public bg: Float32Array;
  public Wo: Matrix;
  public bo: Float32Array;
  public Why: Matrix;
  public by: Float32Array;

  public dWf: Matrix;
  public dbf: Float32Array;
  public dWi: Matrix;
  public dbi: Float32Array;
  public dWg: Matrix;
  public dbg: Float32Array;
  public dWo: Matrix;
  public dbo: Float32Array;
  public dWhy: Matrix;
  public dby: Float32Array;

  constructor(
    inputSize: number,
    hiddenSize: number,
    outputSize: number,
    outputActivation: ActivationName,
    lossName: LossName,
    mode: SequenceMode,
    rng: () => number
  ) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.outputSize = outputSize;
    this.concatSize = hiddenSize + inputSize;
    this.outputActivation = outputActivation;
    this.lossName = lossName;
    this.mode = mode;

    this.Wf = Matrix.randomXavier(hiddenSize, this.concatSize, rng);
    this.bf = new Float32Array(hiddenSize).fill(1.0); // standard +1 forget bias keeps conveyor belt open
    this.Wi = Matrix.randomXavier(hiddenSize, this.concatSize, rng);
    this.bi = new Float32Array(hiddenSize);
    this.Wg = Matrix.randomXavier(hiddenSize, this.concatSize, rng);
    this.bg = new Float32Array(hiddenSize);
    this.Wo = Matrix.randomXavier(hiddenSize, this.concatSize, rng);
    this.bo = new Float32Array(hiddenSize);
    this.Why = Matrix.randomXavier(outputSize, hiddenSize, rng);
    this.by = new Float32Array(outputSize);

    this.dWf = Matrix.zeros(hiddenSize, this.concatSize);
    this.dbf = new Float32Array(hiddenSize);
    this.dWi = Matrix.zeros(hiddenSize, this.concatSize);
    this.dbi = new Float32Array(hiddenSize);
    this.dWg = Matrix.zeros(hiddenSize, this.concatSize);
    this.dbg = new Float32Array(hiddenSize);
    this.dWo = Matrix.zeros(hiddenSize, this.concatSize);
    this.dbo = new Float32Array(hiddenSize);
    this.dWhy = Matrix.zeros(outputSize, hiddenSize);
    this.dby = new Float32Array(outputSize);
  }

  zeroGrad(): void {
    this.dWf.zero();
    this.dbf.fill(0);
    this.dWi.zero();
    this.dbi.fill(0);
    this.dWg.zero();
    this.dbg.fill(0);
    this.dWo.zero();
    this.dbo.fill(0);
    this.dWhy.zero();
    this.dby.fill(0);
  }

  forwardSequence(seqInputs: Float32Array[]): LSTMStepCache[] {
    const T = seqInputs.length;
    const H = this.hiddenSize;
    const caches: LSTMStepCache[] = new Array(T);
    let hPrev = new Float32Array(H);
    let cPrev = new Float32Array(H);

    for (let t = 0; t < T; t++) {
      const x = seqInputs[t];
      const u = concatVec(hPrev, x);

      const zf = matVecMul(this.Wf, u, this.bf);
      const zi = matVecMul(this.Wi, u, this.bi);
      const zg = matVecMul(this.Wg, u, this.bg);
      const zo = matVecMul(this.Wo, u, this.bo);

      const f = new Float32Array(H);
      const i = new Float32Array(H);
      const g = new Float32Array(H);
      const o = new Float32Array(H);
      const c = new Float32Array(H);
      const tanhC = new Float32Array(H);
      const h = new Float32Array(H);

      for (let k = 0; k < H; k++) {
        f[k] = sigmoidScalar(zf[k]);
        i[k] = sigmoidScalar(zi[k]);
        g[k] = Math.tanh(zg[k]);
        o[k] = sigmoidScalar(zo[k]);
        c[k] = f[k] * cPrev[k] + i[k] * g[k];
        tanhC[k] = Math.tanh(c[k]);
        h[k] = o[k] * tanhC[k];
      }

      const v = matVecMul(this.Why, h, this.by);
      const y = applyActivation(v, this.outputActivation);

      caches[t] = { x, hPrev, cPrev, u, zf, zi, zg, zo, f, i, g, o, c, tanhC, h, v, y };
      hPrev = h;
      cPrev = c;
    }

    return caches;
  }

  backwardSequence(
    caches: LSTMStepCache[],
    seqTargets: Float32Array[],
    accumulate = true
  ): { loss: number; steps: LSTMBackwardTimestepResult[] } {
    const T = caches.length;
    const H = this.hiddenSize;
    const steps: LSTMBackwardTimestepResult[] = [];
    let dhNext = new Float32Array(H);
    let dcNext = new Float32Array(H);
    let totalLoss = 0;
    const lossScale = this.mode === 'many-to-many' ? 1 / T : 1;

    for (let t = T - 1; t >= 0; t--) {
      const cache = caches[t];
      const dv = new Float32Array(this.outputSize);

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
          for (let k = 0; k < this.outputSize; k++) dv[k] = grad[k] * lossScale;
        } else {
          for (let k = 0; k < this.outputSize; k++) {
            let deriv = 1;
            if (this.outputActivation === 'sigmoid') deriv = cache.y[k] * (1 - cache.y[k]);
            else if (this.outputActivation === 'tanh') deriv = 1 - cache.y[k] * cache.y[k];
            else if (this.outputActivation === 'relu') deriv = cache.v[k] > 0 ? 1 : 0;
            dv[k] = grad[k] * deriv * lossScale;
          }
        }
      }

      // dh_t = Why^T * dv_t + dh_next
      const dhOut = matTVecMul(this.Why, dv);
      const dh = new Float32Array(H);
      for (let k = 0; k < H; k++) {
        dh[k] = dhOut[k] + dhNext[k];
      }

      const dc = new Float32Array(H);
      const dzf = new Float32Array(H);
      const dzi = new Float32Array(H);
      const dzg = new Float32Array(H);
      const dzo = new Float32Array(H);

      for (let k = 0; k < H; k++) {
        const tc = cache.tanhC[k];
        const dO = dh[k] * tc;
        dc[k] = dh[k] * cache.o[k] * (1 - tc * tc) + dcNext[k];

        const dF = dc[k] * cache.cPrev[k];
        const dI = dc[k] * cache.g[k];
        const dG = dc[k] * cache.i[k];

        dzf[k] = dF * cache.f[k] * (1 - cache.f[k]);
        dzi[k] = dI * cache.i[k] * (1 - cache.i[k]);
        dzg[k] = dG * (1 - cache.g[k] * cache.g[k]);
        dzo[k] = dO * cache.o[k] * (1 - cache.o[k]);
      }

      if (accumulate) {
        if (hasLossHere) {
          outerAddInPlace(this.dWhy, dv, cache.h);
          vecAddInPlace(this.dby, dv);
        }
        outerAddInPlace(this.dWf, dzf, cache.u);
        vecAddInPlace(this.dbf, dzf);
        outerAddInPlace(this.dWi, dzi, cache.u);
        vecAddInPlace(this.dbi, dzi);
        outerAddInPlace(this.dWg, dzg, cache.u);
        vecAddInPlace(this.dbg, dzg);
        outerAddInPlace(this.dWo, dzo, cache.u);
        vecAddInPlace(this.dbo, dzo);
      }

      // du = Wf^T dzf + Wi^T dzi + Wg^T dzg + Wo^T dzo
      const duf = matTVecMul(this.Wf, dzf);
      const dui = matTVecMul(this.Wi, dzi);
      const dug = matTVecMul(this.Wg, dzg);
      const duo = matTVecMul(this.Wo, dzo);

      const newDhNext = new Float32Array(H);
      for (let k = 0; k < H; k++) {
        newDhNext[k] = duf[k] + dui[k] + dug[k] + duo[k];
      }
      const dx = new Float32Array(this.inputSize);
      for (let k = 0; k < this.inputSize; k++) {
        const idx = H + k;
        dx[k] = duf[idx] + dui[idx] + dug[idx] + duo[idx];
      }

      const newDcNext = new Float32Array(H);
      for (let k = 0; k < H; k++) {
        newDcNext[k] = dc[k] * cache.f[k];
      }

      steps.push({
        t,
        dh,
        dc,
        dzf,
        dzi,
        dzg,
        dzo,
        dx,
        gradNorm: l2Norm(dh),
        cellGradNorm: l2Norm(dc),
      });

      dhNext = newDhNext;
      dcNext = newDcNext;
    }

    return { loss: totalLoss, steps };
  }

  step(learningRate: number, batchSize: number, clipNorm = 5.0): number {
    const invB = 1 / Math.max(1, batchSize);
    const scaleM = (m: Matrix) => {
      for (let i = 0; i < m.data.length; i++) m.data[i] *= invB;
    };
    const scaleV = (v: Float32Array) => {
      for (let i = 0; i < v.length; i++) v[i] *= invB;
    };

    const mats: [Matrix, Matrix][] = [
      [this.Wf, this.dWf],
      [this.Wi, this.dWi],
      [this.Wg, this.dWg],
      [this.Wo, this.dWo],
      [this.Why, this.dWhy],
    ];
    const vecs: [Float32Array, Float32Array][] = [
      [this.bf, this.dbf],
      [this.bi, this.dbi],
      [this.bg, this.dbg],
      [this.bo, this.dbo],
      [this.by, this.dby],
    ];

    let deltaSq = 0;
    for (const [w, g] of mats) {
      scaleM(g);
      if (clipNorm > 0) clipMatrixInPlace(g, clipNorm);
      for (let i = 0; i < w.data.length; i++) {
        const d = learningRate * g.data[i];
        w.data[i] -= d;
        deltaSq += d * d;
      }
    }
    for (const [b, g] of vecs) {
      scaleV(g);
      if (clipNorm > 0) clipVectorInPlace(g, clipNorm);
      for (let i = 0; i < b.length; i++) {
        const d = learningRate * g[i];
        b[i] -= d;
        deltaSq += d * d;
      }
    }

    this.zeroGrad();
    return Math.sqrt(deltaSq);
  }

  getParameterCount(): number {
    return (
      4 * (this.Wf.rows * this.Wf.cols + this.bf.length) +
      this.Why.rows * this.Why.cols +
      this.by.length
    );
  }
}
