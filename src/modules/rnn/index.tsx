import React from 'react';
import type { ModuleDescriptor } from '../registry';
import { RNNNetwork } from '../../engine/rnn/RNNNetwork';
import { generateSequenceCopy, generateSineWave } from '../../datasets/sineWave';
import { NetworkCanvas } from '../../viz/NetworkCanvas';
import { fmtNum } from '../../viz/tween';
import { RnnControlPanel } from './RnnControlPanel';
import { RnnPreviewPanel } from './RnnPreviewPanel';

export const rnnModule: ModuleDescriptor = {
  id: 'rnn',
  title: 'Recurrent Neural Network (RNN)',
  shortTitle: 'RNN',
  subtitle: 'Unroll a single cell through time and watch gradients vanish during BPTT.',
  blurb:
    'An RNN reuses the exact same weights at every timestep t, passing a hidden memory vector hₜ₋₁ forward to hₜ. During backpropagation-through-time (BPTT), multiplying by Wₕₕᵀ and tanh′ over and over shrinks the gradient exponentially.',
  accentColor: 'orange',
  showAccuracyAxis: true,
  concept: {
    title: 'Recurrent Neural Network & Vanishing Gradients',
    summary:
      'Unlike an MLP that processes one fixed snapshot, an RNN loops over a sequence one token at a time while keeping a running summary vector hₜ.',
    points: [
      'Unrolling through time exposes T copies of the same cell sharing Wₓₕ, Wₕₕ, and Wₕᵧ.',
      'In many-to-one tasks, the error starts at t = T−1 and travels backward step by step.',
      'Repeatedly multiplying by Wₕₕᵀ · (1 − hₜ²) causes ‖∂L/∂hₜ‖₂ to shrink sharply at early timesteps.',
    ],
    formula: 'h_t = \\tanh\\!\\left(W_{xh} x_t + W_{hh} h_{t-1} + b_h\\right), \\quad \\frac{\\partial L}{\\partial h_{t-1}} = W_{hh}^T \\!\\left(\\frac{\\partial L}{\\partial h_t} \\odot (1 - h_t^2)\\right)',
  },
  defaultConfig: {
    seqLen: 8,
    hiddenSize: 6,
    learningRate: 0.08,
    batchSize: 8,
  },
  datasets: [
    {
      id: 'sine',
      label: 'Sine Wave Next-Step',
      description: 'Predict sin(t+1) from the last T values (MSE)',
      generate: (cfg) => generateSineWave(Number(cfg.seqLen ?? 8), 110),
    },
    {
      id: 'copy',
      label: 'Delayed Sequence Recall',
      description: 'Remember symbol at t=0 across filler tokens (hard for RNN!)',
      generate: (cfg) => generateSequenceCopy(Number(cfg.seqLen ?? 8), 100, 314),
    },
  ],
  engineFactory: (config, datasetId) => {
    const isCopy = datasetId === 'copy';
    return new RNNNetwork({
      inputSize: isCopy ? 5 : 1,
      hiddenSize: Number(config.hiddenSize ?? 6),
      outputSize: isCopy ? 4 : 1,
      outputActivation: isCopy ? 'softmax' : 'linear',
      loss: isCopy ? 'cross-entropy' : 'mse',
      mode: 'many-to-one',
      recurrentScale: 0.65,
      seed: 2025,
    });
  },
  narrationSteps: (trace) => {
    if (trace.direction === 'update') {
      return {
        title: 'Shared Weight Update',
        sentence:
          'BPTT summed gradients from every timestep into the single shared matrices Wₓₕ, Wₕₕ, and Wₕᵧ. Now they update once.',
        latex: 'W_{hh} \\leftarrow W_{hh} - \\eta \\sum_{t=0}^{T-1} \\frac{\\partial L_t}{\\partial W_{hh}}',
        metrics: [
          { label: 'Loss', value: fmtNum(trace.lossValue, 4) },
          { label: '‖ΔW‖₂', value: fmtNum(trace.updateDeltaNorm, 4) },
        ],
      };
    }

    const t = trace.timestep ?? 0;
    const hMean =
      trace.activations.length > 0
        ? trace.activations.reduce((a, b) => a + b, 0) / trace.activations.length
        : 0;

    if (trace.direction === 'forward') {
      return {
        title: `Timestep t = ${t} (forward)`,
        sentence: `Cell t=${t} combines input ${trace.tokenInput ?? fmtNum(trace.inputs[0], 2)} with the previous memory h${t - 1 < 0 ? '₋₁' : t - 1} and applies tanh().`,
        latex: `h_{${t}} = \\tanh\\!\\left(W_{xh} x_{${t}} + W_{hh} h_{${t - 1}} + b_h\\right) \\quad (\\bar{h}_{${t}} = ${fmtNum(hMean, 2)})`,
        metrics: [
          { label: 'Input', value: trace.tokenInput ?? fmtNum(trace.inputs[0], 2) },
          { label: `mean(h${t})`, value: fmtNum(hMean, 3) },
          ...(trace.outputValues?.[0] !== undefined
            ? [{ label: `ŷ${t}`, value: fmtNum(trace.outputValues[0], 3) }]
            : []),
        ],
      };
    }

    return {
      title: `BPTT at t = ${t} (backward)`,
      sentence:
        t === 0
          ? 'By the time the gradient arrives back at t=0, repeated tanh′ and Wₕₕᵀ multiplications have sharply weakened the learning signal.'
          : `Passing ∂L/∂h back from t=${t} to t=${t - 1} multiplies it by Wₕₕᵀ and (1 − hₜ²), shrinking the rose bar.`,
      latex: `\\frac{\\partial L}{\\partial h_{${t - 1}}} = W_{hh}^T \\!\\left(\\frac{\\partial L}{\\partial h_{${t}}} \\odot (1 - h_{${t}}^2)\\right), \\quad \\left\\|\\frac{\\partial L}{\\partial h_{${t}}}\\right\\|_2 = ${fmtNum(trace.gradNorm, 4)}`,
      metrics: [
        { label: `‖∂L/∂h${t}‖₂`, value: fmtNum(trace.gradNorm, 5) },
        { label: 'Loss', value: fmtNum(trace.lossValue, 4) },
      ],
    };
  },
  ControlPanel: RnnControlPanel,
  Visualizer: (props) => (
    <NetworkCanvas
      mode="rnn"
      architecture={props.architecture}
      snapshots={props.snapshots}
      sampleTrace={props.sampleTrace}
      currentStepIndex={props.currentStepIndex}
      currentNeuronIndex={props.currentNeuronIndex}
      timeScale={props.timeScale}
      isPlaying={props.isPlaying}
      speed={props.speed}
      epoch={props.epoch}
      theme={props.theme}
    />
  ),
  ExtraPanel: RnnPreviewPanel,
};
