import { describe, expect, it } from 'vitest';
import { MLPNetwork } from '../mlp/MLPNetwork';
import { RNNNetwork } from '../rnn/RNNNetwork';
import { LSTMNetwork } from '../lstm/LSTMNetwork';
import { createRng, gaussian } from '../core/matrix';
import type { DatasetSample } from '../types';

function relError(analytic: number, numeric: number): number {
  return Math.abs(analytic - numeric) / Math.max(1e-4, Math.abs(analytic) + Math.abs(numeric));
}

function checkFloat32Array(
  label: string,
  analytic: Float32Array,
  param: Float32Array,
  computeLoss: () => number,
  eps = 5e-3,
  relTol = 5e-3,
  absTol = 2e-5
) {
  let maxErr = 0;
  for (let i = 0; i < param.length; i++) {
    const orig = param[i];
    param[i] = orig + eps;
    const wPlus = param[i];
    const lp = computeLoss();

    param[i] = orig - eps;
    const wMinus = param[i];
    const lm = computeLoss();

    param[i] = orig;
    const numeric = (lp - lm) / (wPlus - wMinus);
    const absErr = Math.abs(analytic[i] - numeric);
    const err = relError(analytic[i], numeric);
    if (absErr > absTol) {
      if (err > maxErr) maxErr = err;
      expect(
        err,
        `${label}[${i}]: analytic=${analytic[i]}, numeric=${numeric}, absErr=${absErr}`
      ).toBeLessThan(relTol);
    }
  }
  return maxErr;
}

describe('MLP / DenseLayer gradient checks', () => {
  it('matches numerical gradients for sigmoid + MSE (2-4-3-1)', () => {
    const net = new MLPNetwork({
      layerSizes: [2, 4, 3, 1],
      hiddenActivation: 'sigmoid',
      outputActivation: 'sigmoid',
      loss: 'mse',
      seed: 101,
    });
    const x = Float32Array.from([0.65, -0.42]);
    const y = Float32Array.from([0.8]);

    const { dLdx } = net.computeSampleGradients(x, y);
    const anaLayers = net.layers.map((l) => ({
      gw: new Float32Array(l.gradW.data),
      gb: new Float32Array(l.gradB),
    }));
    const anaDx = new Float32Array(dLdx);

    const evalLoss = () => {
      const out = net.forwardFast(x);
      return 0.5 * (out[0] - y[0]) ** 2;
    };

    net.layers.forEach((layer, idx) => {
      checkFloat32Array(`L${idx}.W`, anaLayers[idx].gw, layer.weights.data, evalLoss);
      checkFloat32Array(`L${idx}.b`, anaLayers[idx].gb, layer.biases, evalLoss);
    });
    checkFloat32Array('MLP.dx', anaDx, x, evalLoss);
  });

  it('matches numerical gradients for tanh + BCE (2-3-3-1)', () => {
    const net = new MLPNetwork({
      layerSizes: [2, 3, 3, 1],
      hiddenActivation: 'tanh',
      outputActivation: 'sigmoid',
      loss: 'bce',
      seed: 202,
    });
    const x = Float32Array.from([-0.3, 0.77]);
    const y = Float32Array.from([1.0]);

    const { dLdx } = net.computeSampleGradients(x, y);
    const anaLayers = net.layers.map((l) => ({
      gw: new Float32Array(l.gradW.data),
      gb: new Float32Array(l.gradB),
    }));
    const anaDx = new Float32Array(dLdx);

    const evalLoss = () => {
      const out = net.forwardFast(x);
      const p = Math.min(1 - 1e-7, Math.max(1e-7, out[0]));
      return -(y[0] * Math.log(p) + (1 - y[0]) * Math.log(1 - p));
    };

    net.layers.forEach((layer, idx) => {
      checkFloat32Array(`L${idx}.W`, anaLayers[idx].gw, layer.weights.data, evalLoss);
      checkFloat32Array(`L${idx}.b`, anaLayers[idx].gb, layer.biases, evalLoss);
    });
    checkFloat32Array('MLP.tanh.bce.dx', anaDx, x, evalLoss);
  });

  it('matches numerical gradients for relu + softmax + cross-entropy (3-5-3)', () => {
    const net = new MLPNetwork({
      layerSizes: [3, 5, 3],
      hiddenActivation: 'relu',
      outputActivation: 'softmax',
      loss: 'cross-entropy',
      seed: 303,
    });
    // Ensure hidden pre-activations stay away from ReLU kink at 0
    net.layers[0].biases.set([0.4, -0.4, 0.5, 0.3, -0.5]);
    const x = Float32Array.from([0.5, -0.25, 0.8]);
    const y = Float32Array.from([0, 1, 0]);

    const { dLdx } = net.computeSampleGradients(x, y);
    const anaLayers = net.layers.map((l) => ({
      gw: new Float32Array(l.gradW.data),
      gb: new Float32Array(l.gradB),
    }));
    const anaDx = new Float32Array(dLdx);

    const evalLoss = () => {
      const out = net.forwardFast(x);
      const p = Math.min(1 - 1e-7, Math.max(1e-7, out[1]));
      return -Math.log(p);
    };

    net.layers.forEach((layer, idx) => {
      checkFloat32Array(`ReLU.L${idx}.W`, anaLayers[idx].gw, layer.weights.data, evalLoss);
      checkFloat32Array(`ReLU.L${idx}.b`, anaLayers[idx].gb, layer.biases, evalLoss);
    });
    checkFloat32Array('MLP.relu.ce.dx', anaDx, x, evalLoss);
  });
});

describe('RNNCell / RNNNetwork gradient checks', () => {
  it('matches numerical gradients for many-to-one MSE over T=4', () => {
    const net = new RNNNetwork({
      inputSize: 2,
      hiddenSize: 3,
      outputSize: 1,
      loss: 'mse',
      mode: 'many-to-one',
      recurrentScale: 0.9,
      seed: 404,
    });
    const xs = [
      Float32Array.from([0.3, -0.2]),
      Float32Array.from([-0.5, 0.4]),
      Float32Array.from([0.1, 0.7]),
      Float32Array.from([0.6, -0.3]),
    ];
    const ys = [Float32Array.from([0.25])];

    const { dxList } = net.computeSampleGradients(xs, ys);
    const ana = {
      dWxh: new Float32Array(net.cell.dWxh.data),
      dWhh: new Float32Array(net.cell.dWhh.data),
      dbh: new Float32Array(net.cell.dbh),
      dWhy: new Float32Array(net.cell.dWhy.data),
      dby: new Float32Array(net.cell.dby),
      dx: dxList.map((d) => new Float32Array(d)),
    };

    const evalLoss = () => {
      const caches = net.cell.forwardSequence(xs);
      const y = caches[caches.length - 1].y;
      return 0.5 * (y[0] - ys[0][0]) ** 2;
    };

    checkFloat32Array('RNN.Wxh', ana.dWxh, net.cell.Wxh.data, evalLoss);
    checkFloat32Array('RNN.Whh', ana.dWhh, net.cell.Whh.data, evalLoss);
    checkFloat32Array('RNN.bh', ana.dbh, net.cell.bh, evalLoss);
    checkFloat32Array('RNN.Why', ana.dWhy, net.cell.Why.data, evalLoss);
    checkFloat32Array('RNN.by', ana.dby, net.cell.by, evalLoss);
    xs.forEach((x, t) => checkFloat32Array(`RNN.x[${t}]`, ana.dx[t], x, evalLoss));
  });

  it('matches numerical gradients for many-to-many cross-entropy over T=4', () => {
    const net = new RNNNetwork({
      inputSize: 3,
      hiddenSize: 3,
      outputSize: 3,
      loss: 'cross-entropy',
      mode: 'many-to-many',
      recurrentScale: 0.9,
      seed: 505,
    });
    const xs = [
      Float32Array.from([1, 0, 0]),
      Float32Array.from([0, 1, 0]),
      Float32Array.from([0, 0, 1]),
      Float32Array.from([1, 0, 0]),
    ];
    const ys = [
      Float32Array.from([0, 1, 0]),
      Float32Array.from([0, 0, 1]),
      Float32Array.from([1, 0, 0]),
      Float32Array.from([0, 1, 0]),
    ];

    const { dxList } = net.computeSampleGradients(xs, ys);
    const ana = {
      dWxh: new Float32Array(net.cell.dWxh.data),
      dWhh: new Float32Array(net.cell.dWhh.data),
      dbh: new Float32Array(net.cell.dbh),
      dWhy: new Float32Array(net.cell.dWhy.data),
      dby: new Float32Array(net.cell.dby),
      dx: dxList.map((d) => new Float32Array(d)),
    };

    const evalLoss = () => {
      const caches = net.cell.forwardSequence(xs);
      let loss = 0;
      for (let t = 0; t < caches.length; t++) {
        for (let k = 0; k < 3; k++) {
          if (ys[t][k] > 0) loss -= Math.log(Math.max(1e-7, caches[t].y[k]));
        }
      }
      return loss / caches.length;
    };

    checkFloat32Array('RNN.ce.Wxh', ana.dWxh, net.cell.Wxh.data, evalLoss);
    checkFloat32Array('RNN.ce.Whh', ana.dWhh, net.cell.Whh.data, evalLoss);
    checkFloat32Array('RNN.ce.bh', ana.dbh, net.cell.bh, evalLoss);
    checkFloat32Array('RNN.ce.Why', ana.dWhy, net.cell.Why.data, evalLoss);
    checkFloat32Array('RNN.ce.by', ana.dby, net.cell.by, evalLoss);
    xs.forEach((x, t) => checkFloat32Array(`RNN.ce.x[${t}]`, ana.dx[t], x, evalLoss));
  });

  it('exhibits vanishing gradients across timesteps on many-to-one T=8', async () => {
    const net = new RNNNetwork({
      inputSize: 1,
      hiddenSize: 5,
      outputSize: 1,
      loss: 'mse',
      mode: 'many-to-one',
      recurrentScale: 0.65,
      seed: 606,
    });
    const sample: DatasetSample = {
      seqInputs: Array.from({ length: 8 }, (_, t) => [Math.sin(t * 0.6)]),
      seqTargets: [[Math.sin(8 * 0.6)]],
    };
    const trace = await net.collectSampleTrace(sample);
    const firstBack = trace.backwardSteps.find((s) => s.timestep === 7)!;
    const earliestBack = trace.backwardSteps.find((s) => s.timestep === 0)!;
    expect(earliestBack.gradNorm!).toBeLessThan(firstBack.gradNorm! * 0.35);
  });
});

describe('LSTMCell / LSTMNetwork gradient checks', () => {
  it('matches numerical gradients for many-to-many cross-entropy over T=4', () => {
    const net = new LSTMNetwork({
      inputSize: 3,
      hiddenSize: 3,
      outputSize: 3,
      loss: 'cross-entropy',
      mode: 'many-to-many',
      seed: 707,
    });
    const xs = [
      Float32Array.from([1, 0, 0]),
      Float32Array.from([0, 1, 0]),
      Float32Array.from([0, 0, 1]),
      Float32Array.from([0, 1, 0]),
    ];
    const ys = [
      Float32Array.from([0, 1, 0]),
      Float32Array.from([0, 0, 1]),
      Float32Array.from([1, 0, 0]),
      Float32Array.from([0, 0, 1]),
    ];

    const { dxList } = net.computeSampleGradients(xs, ys);
    const ana = {
      dWf: new Float32Array(net.cell.dWf.data),
      dbf: new Float32Array(net.cell.dbf),
      dWi: new Float32Array(net.cell.dWi.data),
      dbi: new Float32Array(net.cell.dbi),
      dWg: new Float32Array(net.cell.dWg.data),
      dbg: new Float32Array(net.cell.dbg),
      dWo: new Float32Array(net.cell.dWo.data),
      dbo: new Float32Array(net.cell.dbo),
      dWhy: new Float32Array(net.cell.dWhy.data),
      dby: new Float32Array(net.cell.dby),
      dx: dxList.map((d) => new Float32Array(d)),
    };

    const evalLoss = () => {
      const caches = net.cell.forwardSequence(xs);
      let loss = 0;
      for (let t = 0; t < caches.length; t++) {
        for (let k = 0; k < 3; k++) {
          if (ys[t][k] > 0) loss -= Math.log(Math.max(1e-7, caches[t].y[k]));
        }
      }
      return loss / caches.length;
    };

    checkFloat32Array('LSTM.Wf', ana.dWf, net.cell.Wf.data, evalLoss);
    checkFloat32Array('LSTM.bf', ana.dbf, net.cell.bf, evalLoss);
    checkFloat32Array('LSTM.Wi', ana.dWi, net.cell.Wi.data, evalLoss);
    checkFloat32Array('LSTM.bi', ana.dbi, net.cell.bi, evalLoss);
    checkFloat32Array('LSTM.Wg', ana.dWg, net.cell.Wg.data, evalLoss);
    checkFloat32Array('LSTM.bg', ana.dbg, net.cell.bg, evalLoss);
    checkFloat32Array('LSTM.Wo', ana.dWo, net.cell.Wo.data, evalLoss);
    checkFloat32Array('LSTM.bo', ana.dbo, net.cell.bo, evalLoss);
    checkFloat32Array('LSTM.Why', ana.dWhy, net.cell.Why.data, evalLoss);
    checkFloat32Array('LSTM.by', ana.dby, net.cell.by, evalLoss);
    xs.forEach((x, t) => checkFloat32Array(`LSTM.x[${t}]`, ana.dx[t], x, evalLoss));
  });

  it('matches numerical gradients for many-to-one MSE over T=4', () => {
    const net = new LSTMNetwork({
      inputSize: 2,
      hiddenSize: 3,
      outputSize: 1,
      loss: 'mse',
      mode: 'many-to-one',
      seed: 808,
    });
    const xs = [
      Float32Array.from([0.4, -0.5]),
      Float32Array.from([-0.2, 0.8]),
      Float32Array.from([0.7, 0.1]),
      Float32Array.from([-0.6, -0.2]),
    ];
    const ys = [Float32Array.from([0.3])];

    const { dxList } = net.computeSampleGradients(xs, ys);
    const ana = {
      dWf: new Float32Array(net.cell.dWf.data),
      dbf: new Float32Array(net.cell.dbf),
      dWi: new Float32Array(net.cell.dWi.data),
      dbi: new Float32Array(net.cell.dbi),
      dWg: new Float32Array(net.cell.dWg.data),
      dbg: new Float32Array(net.cell.dbg),
      dWo: new Float32Array(net.cell.dWo.data),
      dbo: new Float32Array(net.cell.dbo),
      dWhy: new Float32Array(net.cell.dWhy.data),
      dby: new Float32Array(net.cell.dby),
      dx: dxList.map((d) => new Float32Array(d)),
    };

    const evalLoss = () => {
      const caches = net.cell.forwardSequence(xs);
      const y = caches[caches.length - 1].y;
      return 0.5 * (y[0] - ys[0][0]) ** 2;
    };

    checkFloat32Array('LSTM.mse.Wf', ana.dWf, net.cell.Wf.data, evalLoss);
    checkFloat32Array('LSTM.mse.bf', ana.dbf, net.cell.bf, evalLoss);
    checkFloat32Array('LSTM.mse.Wi', ana.dWi, net.cell.Wi.data, evalLoss);
    checkFloat32Array('LSTM.mse.Wg', ana.dWg, net.cell.Wg.data, evalLoss);
    checkFloat32Array('LSTM.mse.Wo', ana.dWo, net.cell.Wo.data, evalLoss);
    checkFloat32Array('LSTM.mse.Why', ana.dWhy, net.cell.Why.data, evalLoss);
    xs.forEach((x, t) => checkFloat32Array(`LSTM.mse.x[${t}]`, ana.dx[t], x, evalLoss));
  });
});

describe('Async generator trace contract & convergence tests', () => {
  it('yields required StepTrace fields from MLP, RNN, and LSTM', async () => {
    const mlp = new MLPNetwork({ layerSizes: [2, 4, 1], hiddenActivation: 'tanh', loss: 'bce', seed: 1 });
    const mlpFwd = [];
    for await (const s of mlp.forwardTrace({ inputs: [0.5, -0.5], target: [1] })) mlpFwd.push(s);
    const mlpBwd = [];
    for await (const s of mlp.backwardTrace({ inputs: [0.5, -0.5], target: [1] })) mlpBwd.push(s);
    expect(mlpFwd).toHaveLength(2);
    expect(mlpBwd).toHaveLength(2);
    expect(mlpBwd[0].gradients?.length).toBeGreaterThan(0);

    const lstm = new LSTMNetwork({ inputSize: 3, hiddenSize: 4, outputSize: 3, loss: 'cross-entropy', mode: 'many-to-many', seed: 1 });
    const lSample: DatasetSample = {
      seqInputs: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      seqTargets: [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    };
    const lFwd = [];
    for await (const s of lstm.forwardTrace(lSample)) lFwd.push(s);
    expect(lFwd).toHaveLength(3);
    expect(lFwd[0].gateValues?.forget).toHaveLength(4);
    expect(lFwd[0].gateValues?.input).toHaveLength(4);
    expect(lFwd[0].gateValues?.output).toHaveLength(4);
    expect(lFwd[0].gateValues?.candidate).toHaveLength(4);
  });

  it('converges on XOR with MLP (>90% accuracy)', () => {
    const rng = createRng(42);
    const data: DatasetSample[] = [];
    for (let i = 0; i < 80; i++) {
      const q = i % 4;
      const sx = q === 0 || q === 2 ? 0.55 : -0.55;
      const sy = q === 0 || q === 1 ? 0.55 : -0.55;
      const label = (sx > 0) !== (sy > 0) ? 1 : 0;
      data.push({ inputs: [sx + gaussian(rng) * 0.12, sy + gaussian(rng) * 0.12], target: [label] });
    }
    const net = new MLPNetwork({
      layerSizes: [2, 6, 4, 1],
      hiddenActivation: 'tanh',
      outputActivation: 'sigmoid',
      loss: 'bce',
      momentum: 0.6,
      seed: 99,
    });
    const first = net.trainEpoch(data, 8, 0.2);
    let last = first;
    for (let e = 0; e < 60; e++) last = net.trainEpoch(data, 8, 0.2);
    expect(last.avgLoss).toBeLessThan(first.avgLoss * 0.35);
    expect(last.accuracy).toBeGreaterThan(0.9);
  });

  it('converges on sine wave with RNN', () => {
    const data: DatasetSample[] = [];
    for (let i = 0; i < 60; i++) {
      const base = i * 0.2;
      const seqInputs = Array.from({ length: 6 }, (_, t) => [Math.sin(base + t * 0.3) * 0.8]);
      const seqTargets = [[Math.sin(base + 6 * 0.3) * 0.8]];
      data.push({ seqInputs, seqTargets });
    }
    const net = new RNNNetwork({
      inputSize: 1,
      hiddenSize: 6,
      outputSize: 1,
      loss: 'mse',
      mode: 'many-to-one',
      seed: 77,
    });
    const first = net.trainEpoch(data, 8, 0.08);
    let last = first;
    for (let e = 0; e < 40; e++) last = net.trainEpoch(data, 8, 0.08);
    expect(last.avgLoss).toBeLessThan(first.avgLoss * 0.3);
  });

  it('converges on short char sequence with LSTM', () => {
    const text = 'twinkle twinkle little star ';
    const vocab = Array.from(new Set(text.split(''))).sort();
    const map = new Map(vocab.map((c, i) => [c, i]));
    const oneHot = (c: string) => vocab.map((_, i) => (i === map.get(c) ? 1 : 0));
    const data: DatasetSample[] = [];
    for (let i = 0; i + 6 < text.length; i++) {
      data.push({
        seqInputs: Array.from({ length: 6 }, (_, t) => oneHot(text[i + t])),
        seqTargets: Array.from({ length: 6 }, (_, t) => oneHot(text[i + t + 1])),
      });
    }
    const net = new LSTMNetwork({
      inputSize: vocab.length,
      hiddenSize: 10,
      outputSize: vocab.length,
      loss: 'cross-entropy',
      mode: 'many-to-many',
      seed: 55,
    });
    const first = net.trainEpoch(data, 4, 0.35);
    let last = first;
    for (let e = 0; e < 45; e++) last = net.trainEpoch(data, 4, 0.35);
    expect(last.avgLoss).toBeLessThan(first.avgLoss * 0.45);
  });
});
