import type { ActivationName, LossName } from '../types';

const EPS = 1e-7;

export function sigmoidScalar(z: number): number {
  const clamped = z < -30 ? -30 : z > 30 ? 30 : z;
  return 1 / (1 + Math.exp(-clamped));
}

export function tanhScalar(z: number): number {
  return Math.tanh(z);
}

export function reluScalar(z: number): number {
  return z > 0 ? z : 0;
}

export function applyActivation(
  z: Float32Array,
  name: ActivationName,
  out?: Float32Array
): Float32Array {
  const n = z.length;
  const a = out ?? new Float32Array(n);

  if (name === 'softmax') {
    let maxZ = z[0];
    for (let i = 1; i < n; i++) {
      if (z[i] > maxZ) maxZ = z[i];
    }
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const e = Math.exp(z[i] - maxZ);
      a[i] = e;
      sum += e;
    }
    const invSum = sum > 0 ? 1 / sum : 1 / n;
    for (let i = 0; i < n; i++) {
      a[i] *= invSum;
    }
    return a;
  }

  for (let i = 0; i < n; i++) {
    const zi = z[i];
    switch (name) {
      case 'sigmoid':
        a[i] = sigmoidScalar(zi);
        break;
      case 'tanh':
        a[i] = Math.tanh(zi);
        break;
      case 'relu':
        a[i] = zi > 0 ? zi : 0;
        break;
      case 'linear':
      default:
        a[i] = zi;
        break;
    }
  }
  return a;
}

/**
 * Full Jacobian-vector product for softmax:
 * dL/dz_i = a_i * (dL/da_i - sum_j a_j * dL/da_j)
 */
export function softmaxBackward(
  a: Float32Array,
  dLda: Float32Array,
  out?: Float32Array
): Float32Array {
  const n = a.length;
  const dz = out ?? new Float32Array(n);
  let dot = 0;
  for (let j = 0; j < n; j++) {
    dot += a[j] * dLda[j];
  }
  for (let i = 0; i < n; i++) {
    dz[i] = a[i] * (dLda[i] - dot);
  }
  return dz;
}

/**
 * Computes dL/dz from dL/da using the exact hand-derived activation derivative.
 */
export function activationBackward(
  z: Float32Array,
  a: Float32Array,
  dLda: Float32Array,
  name: ActivationName,
  out?: Float32Array
): Float32Array {
  if (name === 'softmax') {
    return softmaxBackward(a, dLda, out);
  }
  const n = z.length;
  const dz = out ?? new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let deriv = 1;
    switch (name) {
      case 'sigmoid':
        deriv = a[i] * (1 - a[i]);
        break;
      case 'tanh':
        deriv = 1 - a[i] * a[i];
        break;
      case 'relu':
        deriv = z[i] > 0 ? 1 : 0;
        break;
      case 'linear':
      default:
        deriv = 1;
        break;
    }
    dz[i] = dLda[i] * deriv;
  }
  return dz;
}

/**
 * Computes scalar loss and dL/d(pred) with respect to the network's output activation.
 */
export function lossAndGrad(
  pred: Float32Array,
  target: Float32Array,
  lossName: LossName
): { loss: number; dLdy: Float32Array } {
  const n = pred.length;
  const dLdy = new Float32Array(n);
  let loss = 0;

  if (lossName === 'mse') {
    for (let i = 0; i < n; i++) {
      const diff = pred[i] - target[i];
      loss += 0.5 * diff * diff;
      dLdy[i] = diff / n;
    }
    loss /= n;
  } else if (lossName === 'bce') {
    for (let i = 0; i < n; i++) {
      const p = Math.min(1 - EPS, Math.max(EPS, pred[i]));
      const y = target[i];
      loss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
      dLdy[i] = (-(y / p) + (1 - y) / (1 - p)) / n;
    }
    loss /= n;
  } else {
    // cross-entropy
    for (let i = 0; i < n; i++) {
      const p = Math.min(1 - EPS, Math.max(EPS, pred[i]));
      const y = target[i];
      loss += -y * Math.log(p);
      dLdy[i] = y !== 0 ? -y / p : 0;
    }
  }

  return { loss, dLdy };
}

/**
 * Computes scalar loss and fused pre-activation gradient dL/dz when paired
 * with standard output activations (softmax+cross-entropy or sigmoid+bce).
 * Mathematically identical to chain rule through the output derivative, with better numerical stability.
 */
export function fusedOutputLossAndGrad(
  pred: Float32Array,
  target: Float32Array,
  outputActivation: ActivationName,
  lossName: LossName
): { loss: number; grad: Float32Array; isPreActivation: boolean } {
  const n = pred.length;
  if (outputActivation === 'softmax' && lossName === 'cross-entropy') {
    let loss = 0;
    const dz = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = Math.min(1 - EPS, Math.max(EPS, pred[i]));
      loss += -target[i] * Math.log(p);
      dz[i] = pred[i] - target[i];
    }
    return { loss, grad: dz, isPreActivation: true };
  }
  if (outputActivation === 'sigmoid' && lossName === 'bce') {
    let loss = 0;
    const dz = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = Math.min(1 - EPS, Math.max(EPS, pred[i]));
      const y = target[i];
      loss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
      dz[i] = (pred[i] - y) / n;
    }
    return { loss: loss / n, grad: dz, isPreActivation: true };
  }
  const { loss, dLdy } = lossAndGrad(pred, target, lossName);
  return { loss, grad: dLdy, isPreActivation: false };
}

export function getActivationLatex(name: ActivationName): string {
  switch (name) {
    case 'sigmoid':
      return '\\sigma(z) = \\frac{1}{1 + e^{-z}}';
    case 'tanh':
      return '\\tanh(z) = \\frac{e^z - e^{-z}}{e^z + e^{-z}}';
    case 'relu':
      return '\\mathrm{ReLU}(z) = \\max(0, z)';
    case 'softmax':
      return '\\mathrm{softmax}(z)_j = \\frac{e^{z_j}}{\\sum_k e^{z_k}}';
    case 'linear':
    default:
      return 'f(z) = z';
  }
}

export function getActivationDerivLatex(name: ActivationName): string {
  switch (name) {
    case 'sigmoid':
      return '\\sigma\'(z) = a(1-a)';
    case 'tanh':
      return '\\tanh\'(z) = 1 - a^2';
    case 'relu':
      return '\\mathrm{ReLU}\'(z) = \\mathbf{1}_{z>0}';
    case 'softmax':
      return '\\frac{\\partial L}{\\partial z} = \\hat{y} - y';
    case 'linear':
    default:
      return 'f\'(z) = 1';
  }
}
