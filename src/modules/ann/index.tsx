import React from 'react';
import type { ModuleDescriptor } from '../registry';
import { MLPNetwork } from '../../engine/mlp/MLPNetwork';
import { generateSpiral, generateTwoMoons, generateXOR } from '../../datasets/xorMoons';
import { getMnistSubset } from '../../datasets/mnistSubset';
import { getActivationDerivLatex, getActivationLatex } from '../../engine/core/activations';
import { NetworkCanvas } from '../../viz/NetworkCanvas';
import { DecisionBoundary } from '../../viz/DecisionBoundary';
import { fmtNum } from '../../viz/tween';
import { AnnControlPanel } from './AnnControlPanel';
import { DigitCanvas } from './DigitCanvas';

function buildLayerSizes(config: Record<string, any>, datasetId: string): number[] {
  if (datasetId === 'mnist') return [784, 128, 64, 32, 10];
  const hiddenCount = Math.max(1, Math.min(4, Number(config.hiddenLayers ?? 2)));
  const width = Math.max(2, Math.min(8, Number(config.neuronsPerLayer ?? 4)));
  return [2, ...Array(hiddenCount).fill(width), 1];
}

export const annModule: ModuleDescriptor = {
  id: 'ann',
  title: 'ANN / Multilayer Perceptron',
  shortTitle: 'ANN / MLP',
  subtitle: 'Watch dense layers warp 2D space or classify handwritten digits.',
  blurb:
    'Every neuron multiplies incoming values by weights, adds a bias, and passes the sum through an activation curve. In backprop, the error flows right-to-left using the chain rule so each weight knows which direction to nudge.',
  accentColor: 'blue',
  showAccuracyAxis: true,
  concept: {
    title: 'Feedforward Neural Network (MLP)',
    summary:
      'A multilayer perceptron stacks fully connected layers of simple math units. Stacking nonlinear activations lets the network bend straight lines into XOR quadrants, moons, spirals, or digit detectors.',
    points: [
      'Forward pass (left → right): compute weighted sum z = Wx + b, then squash with tanh, ReLU, or sigmoid.',
      'Backward pass (right → left): multiply the output error by each layer’s activation derivative to compute ∂L/∂W.',
      'Training step: nudge every weight slightly downhill: W ← W − η · ∂L/∂W.',
    ],
    formula: 'z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \\quad a^{(l)} = \\phi\\!\\left(z^{(l)}\\right)',
  },
  defaultConfig: {
    hiddenLayers: 2,
    neuronsPerLayer: 4,
    activation: 'tanh',
    learningRate: 0.12,
    batchSize: 8,
  },
  datasets: [
    {
      id: 'xor',
      label: 'XOR Quadrants',
      description: 'Classic non-linearly separable 2D puzzle',
      generate: () => generateXOR(160, 0.14, 42),
    },
    {
      id: 'moons',
      label: 'Two Moons',
      description: 'Two interlocking curved half-circles',
      generate: () => generateTwoMoons(160, 0.09, 123),
    },
    {
      id: 'spiral',
      label: 'Double Spiral',
      description: 'Challenging intertwined arms (try 3–4 layers)',
      generate: () => generateSpiral(180, 0.045, 777),
    },
    {
      id: 'mnist',
      label: 'MNIST Digits (784→10)',
      description: 'Bundled 28×28 digit subset + draw-a-digit canvas',
      generate: () => getMnistSubset(),
    },
  ],
  engineFactory: (config, datasetId) => {
    const isMnist = datasetId === 'mnist';
    return new MLPNetwork({
      layerSizes: buildLayerSizes(config, datasetId),
      hiddenActivation: isMnist ? 'relu' : config.activation ?? 'tanh',
      outputActivation: isMnist ? 'softmax' : 'sigmoid',
      loss: isMnist ? 'cross-entropy' : 'bce',
      momentum: isMnist ? 0.5 : 0.55,
      seed: 1337,
    });
  },
  narrationSteps: (trace, neuronIndex, timeScale) => {
    const act = trace.activationName ?? 'tanh';
    const safeIdx = Math.min(neuronIndex, Math.max(0, (trace.activations?.length ?? 1) - 1));

    if (trace.direction === 'update') {
      return {
        title: 'Parameter Update Step',
        sentence:
          'Every weight and bias takes a small step opposite its gradient to reduce the loss on future samples.',
        latex: 'w_{ji} \\leftarrow w_{ji} - \\eta \\frac{\\partial L}{\\partial w_{ji}}, \\quad b_j \\leftarrow b_j - \\eta \\frac{\\partial L}{\\partial b_j}',
        metrics: [
          { label: 'Loss', value: fmtNum(trace.lossValue, 4) },
          { label: '‖ΔW‖₂', value: fmtNum(trace.updateDeltaNorm, 4) },
        ],
      };
    }

    if (trace.direction === 'forward') {
      const z = trace.preActivations?.[safeIdx];
      const a = trace.activations?.[safeIdx];
      const b = trace.biases?.[safeIdx];
      return {
        title: `${trace.layerId} (forward)`,
        sentence:
          timeScale === 'neuron'
            ? `Neuron #${safeIdx} sums each input times its weight plus bias (${fmtNum(b, 2)}), then applies ${act}().`
            : `Layer "${trace.layerId}" computes z = Wx + b and applies ${act}(z) across all ${trace.activations.length} neurons simultaneously.`,
        latex: `z_{${safeIdx}} = \\sum_i w_{${safeIdx}i} x_i + b_{${safeIdx}} = ${fmtNum(z, 2)} \\;\\Rightarrow\\; a_{${safeIdx}} = ${act}(z_{${safeIdx}}) = ${fmtNum(a, 2)} \\quad \\big(${getActivationLatex(act)}\\big)`,
        metrics: [
          { label: `z[${safeIdx}]`, value: fmtNum(z, 3) },
          { label: `a[${safeIdx}]`, value: fmtNum(a, 3) },
          { label: `b[${safeIdx}]`, value: fmtNum(b, 3) },
        ],
      };
    }

    // backward
    const d = trace.gradients?.[safeIdx];
    return {
      title: `${trace.layerId} (backprop)`,
      sentence:
        timeScale === 'neuron'
          ? `Neuron #${safeIdx} receives its share of the loss error and multiplies by ${act}'(z) to get its local gradient δ.`
          : `Error flows backward through "${trace.layerId}", computing ∂L/∂z, ∂L/∂W = δxᵀ, and passing ∂L/∂x to the previous layer.`,
      latex: `\\delta_{${safeIdx}} = \\frac{\\partial L}{\\partial z_{${safeIdx}}} = ${fmtNum(d, 4)}, \\quad \\frac{\\partial L}{\\partial w_{${safeIdx}i}} = \\delta_{${safeIdx}} x_i \\quad \\big(${getActivationDerivLatex(act)}\\big)`,
      metrics: [
        { label: `δ[${safeIdx}]`, value: fmtNum(d, 4) },
        { label: '‖δ‖₂', value: fmtNum(trace.gradNorm, 4) },
        ...(trace.lossValue !== undefined
          ? [{ label: 'Loss', value: fmtNum(trace.lossValue, 4) }]
          : []),
      ],
    };
  },
  ControlPanel: AnnControlPanel,
  Visualizer: (props) => (
    <NetworkCanvas
      mode="mlp"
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
      inputImage={
        props.datasetId === 'mnist' && Array.isArray(props.sampleTrace?.input)
          ? (props.sampleTrace.input as number[])
          : undefined
      }
    />
  ),
  ExtraPanel: (props) =>
    props.datasetId === 'mnist' ? (
      <DigitCanvas
        engine={props.engine}
        epoch={props.epoch}
        engineRevision={props.engineRevision}
        onTraceSample={props.onInspectSample}
        onQuickTrainEpochs={props.onQuickTrainEpochs}
      />
    ) : (
      <DecisionBoundary
        engine={props.engine}
        samples={props.samples}
        epoch={props.epoch}
        engineRevision={props.engineRevision}
        activeSampleIndex={props.activeSampleIndex}
        theme={props.theme}
      />
    ),
};
