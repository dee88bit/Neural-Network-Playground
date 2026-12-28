import type { DatasetSample } from '../engine/types';
import { createRng } from '../engine/core/matrix';

/**
 * Generates sliding-window sine wave sequences predicting the next value (many-to-one MSE).
 */
export function generateSineWave(seqLen = 8, numSamples = 120): DatasetSample[] {
  const samples: DatasetSample[] = [];
  const step = 0.32;
  for (let i = 0; i < numSamples; i++) {
    const base = i * 0.14;
    const seqInputs: number[][] = [];
    const tokens: string[] = [];
    for (let t = 0; t < seqLen; t++) {
      const val = Math.sin(base + t * step) * 0.82;
      seqInputs.push([val]);
      tokens.push(val.toFixed(2));
    }
    const nextVal = Math.sin(base + seqLen * step) * 0.82;
    samples.push({
      inputs: seqInputs.flat(),
      target: [nextVal],
      seqInputs,
      seqTargets: [[nextVal]],
      tokens,
      targetTokens: [nextVal.toFixed(2)],
    });
  }
  return samples;
}

const SYMBOLS = ['A', 'B', 'C', 'D'];
const FILLER_TOKEN = '·';

/**
 * Delayed symbol recall (copy) task:
 * At t=0, a symbol in {A,B,C,D} is shown (one-hot). For t=1..T-2, filler/noise is shown.
 * At t=T-1, the network must recall the original t=0 symbol!
 * Classic benchmark contrasting vanishing gradients in RNN vs cell-state memory in LSTM.
 */
export function generateSequenceCopy(
  seqLen = 8,
  numSamples = 120,
  seed = 314
): DatasetSample[] {
  const rng = createRng(seed);
  const vocabSize = 5; // 0..3 = A..D, 4 = filler
  const samples: DatasetSample[] = [];
  for (let i = 0; i < numSamples; i++) {
    const sym = i % 4;
    const seqInputs: number[][] = [];
    const tokens: string[] = [];
    for (let t = 0; t < seqLen; t++) {
      const vec = new Array<number>(vocabSize).fill(0);
      if (t === 0) {
        vec[sym] = 1;
        tokens.push(SYMBOLS[sym]);
      } else {
        vec[4] = 1;
        // add tiny jitter so hidden states don't trivially freeze on exact zeros
        if (rng() > 0.7) vec[4] = 0.96;
        tokens.push(t === seqLen - 1 ? '?' : FILLER_TOKEN);
      }
      seqInputs.push(vec);
    }
    const target = [0, 0, 0, 0];
    target[sym] = 1;
    samples.push({
      inputs: seqInputs.flat(),
      target,
      seqInputs,
      seqTargets: [target],
      label: sym,
      tokens,
      targetTokens: [SYMBOLS[sym]],
    });
  }
  return samples;
}

/**
 * Returns a paired dataset suitable for running ANN (flattened), RNN (sequence),
 * and LSTM (sequence) side by side on the exact same task.
 */
export function generateCompareSequenceTask(
  task: 'sine' | 'copy',
  seqLen = 8,
  numSamples = 120
): {
  samples: DatasetSample[];
  inputSize: number;
  flatInputSize: number;
  outputSize: number;
  loss: 'mse' | 'cross-entropy';
} {
  if (task === 'sine') {
    const samples = generateSineWave(seqLen, numSamples);
    return {
      samples,
      inputSize: 1,
      flatInputSize: seqLen,
      outputSize: 1,
      loss: 'mse',
    };
  }
  const samples = generateSequenceCopy(seqLen, numSamples, 314);
  return {
    samples,
    inputSize: 5,
    flatInputSize: seqLen * 5,
    outputSize: 4,
    loss: 'cross-entropy',
  };
}
