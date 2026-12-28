import React from 'react';
import type { ModuleDescriptor } from '../registry';
import { LSTMNetwork } from '../../engine/lstm/LSTMNetwork';
import { RNNNetwork } from '../../engine/rnn/RNNNetwork';
import { buildCharCorpus } from '../../datasets/charCorpus';
import { generateSequenceCopy } from '../../datasets/sineWave';
import { GateAnimation } from '../../viz/GateAnimation';
import { fmtNum } from '../../viz/tween';
import { LstmControlPanel } from './LstmControlPanel';
import { LstmCharPanel } from './LstmCharPanel';

function mean(arr?: number[]): number {
  if (!arr || arr.length === 0) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

export const lstmModule: ModuleDescriptor = {
  id: 'lstm',
  title: 'LSTM (Long Short-Term Memory)',
  shortTitle: 'LSTM',
  subtitle: 'Watch four gate valves control a conveyor-belt cell state that preserves long-term memory.',
  blurb:
    'Instead of overwriting hidden state with tanh at every step, an LSTM maintains an additive cell state highway cₜ. Forget (f), input (i), candidate (c̃), and output (o) valves open near 1 or shut near 0 so gradients survive much farther back in time.',
  accentColor: 'teal',
  showAccuracyAxis: true,
  concept: {
    title: 'LSTM Cell State & Four Gates',
    summary:
      'An LSTM solves the RNN’s vanishing-gradient problem by adding a straight-line "conveyor belt" cₜ whose flow is controlled by learned sigmoid valves.',
    points: [
      'Forget gate fₜ (cyan valve): decides what fraction of old memory cₜ₋₁ to keep.',
      'Input gate iₜ (green valve) × candidate c̃ₜ (amber): writes new information onto the belt.',
      'Output gate oₜ (violet valve): decides how much of tanh(cₜ) is exposed as hₜ.',
    ],
    formula: 'c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde{c}_t, \\qquad h_t = o_t \\odot \\tanh(c_t)',
  },
  defaultConfig: {
    seqLen: 8,
    hiddenSize: 8,
    learningRate: 0.35,
    batchSize: 6,
    compareBaseline: true,
  },
  datasets: [
    {
      id: 'rhyme',
      label: 'Twinkle Twinkle (Char Prediction)',
      description: 'Many-to-many next-character prediction on a nursery rhyme',
      generate: (cfg) => buildCharCorpus(Number(cfg.seqLen ?? 8)).samples,
    },
    {
      id: 'copy',
      label: 'Delayed Sequence Recall',
      description: 'Remember symbol at t=0 across filler tokens (vs RNN)',
      generate: (cfg) => generateSequenceCopy(Number(cfg.seqLen ?? 8), 100, 314),
    },
  ],
  engineFactory: (config, datasetId) => {
    const isCopy = datasetId === 'copy';
    const vocabLen = isCopy ? 5 : buildCharCorpus(Number(config.seqLen ?? 8)).vocab.length;
    const outLen = isCopy ? 4 : vocabLen;
    return new LSTMNetwork({
      inputSize: vocabLen,
      hiddenSize: Number(config.hiddenSize ?? 8),
      outputSize: outLen,
      outputActivation: 'softmax',
      loss: 'cross-entropy',
      mode: isCopy ? 'many-to-one' : 'many-to-many',
      seed: 3030,
    });
  },
  baselineFactory: (config, datasetId) => {
    if (config.compareBaseline === false) return null;
    const isCopy = datasetId === 'copy';
    const vocabLen = isCopy ? 5 : buildCharCorpus(Number(config.seqLen ?? 8)).vocab.length;
    const outLen = isCopy ? 4 : vocabLen;
    return {
      label: 'Vanilla RNN Baseline Loss',
      engine: new RNNNetwork({
        inputSize: vocabLen,
        hiddenSize: Number(config.hiddenSize ?? 8),
        outputSize: outLen,
        outputActivation: 'softmax',
        loss: 'cross-entropy',
        mode: isCopy ? 'many-to-one' : 'many-to-many',
        recurrentScale: 0.65,
        seed: 3030,
      }),
    };
  },
  narrationSteps: (trace) => {
    if (trace.direction === 'update') {
      return {
        title: 'Gate Weight Update',
        sentence:
          'All four gate matrices (Wf, Wi, Wg, Wo) and the output layer Why step downhill using their accumulated BPTT gradients.',
        latex: 'W_{\\{f,i,g,o\\}} \\leftarrow W_{\\{f,i,g,o\\}} - \\eta \\nabla W',
        metrics: [
          { label: 'Loss', value: fmtNum(trace.lossValue, 4) },
          { label: '‖ΔW‖₂', value: fmtNum(trace.updateDeltaNorm, 4) },
        ],
      };
    }

    const t = trace.timestep ?? 0;
    const gv = trace.gateValues ?? {};
    const f = mean(gv.forget);
    const i = mean(gv.input);
    const g = mean(gv.candidate);
    const o = mean(gv.output);
    const c = mean(gv.cellState);

    if (trace.direction === 'forward') {
      return {
        title: `LSTM Cell t = ${t} (char '${trace.tokenInput ?? ''}')`,
        sentence: `Forget valve is ${(f * 100).toFixed(0)}% open (keeping cₜ₋₁), input valve is ${(i * 100).toFixed(0)}% open (writing candidate ${fmtNum(g, 2)}), and output valve exposes ${(o * 100).toFixed(0)}% of tanh(cₜ).`,
        latex: `c_{${t}} = \\underbrace{${fmtNum(f, 2)}}_{f_t} c_{${t - 1}} + \\underbrace{${fmtNum(i, 2)}}_{i_t} \\cdot \\underbrace{(${fmtNum(g, 2)})}_{\\tilde{c}_t} \\approx ${fmtNum(c, 2)}, \\quad h_{${t}} = ${fmtNum(o, 2)}\\tanh(c_{${t}})`,
        metrics: [
          { label: 'fₜ', value: fmtNum(f, 2) },
          { label: 'iₜ', value: fmtNum(i, 2) },
          { label: 'c̃ₜ', value: fmtNum(g, 2) },
          { label: 'oₜ', value: fmtNum(o, 2) },
          { label: 'cₜ', value: fmtNum(c, 2) },
        ],
      };
    }

    return {
      title: `Cell-State BPTT at t = ${t}`,
      sentence:
        'Gradients travel uninterrupted along the teal cell-state conveyor belt multiplied only by the forget gate fₜ — avoiding the rapid collapse seen in vanilla RNNs.',
      latex: `\\frac{\\partial L}{\\partial c_{${t - 1}}} = \\frac{\\partial L}{\\partial c_{${t}}} \\odot f_{${t}}, \\quad \\left\\|\\frac{\\partial L}{\\partial c_{${t}}}\\right\\|_2 = ${fmtNum(trace.cellGradNorm, 4)}`,
      metrics: [
        { label: `‖∂L/∂c${t}‖₂`, value: fmtNum(trace.cellGradNorm, 4) },
        { label: `‖∂L/∂h${t}‖₂`, value: fmtNum(trace.gradNorm, 4) },
        { label: 'mean(fₜ)', value: fmtNum(f, 2) },
      ],
    };
  },
  ControlPanel: LstmControlPanel,
  Visualizer: (props) => (
    <GateAnimation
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
  ExtraPanel: LstmCharPanel,
};
