# Neural Network Playground

[![Open Live Demo](https://img.shields.io/badge/Open-Live%20Demo-blue?style=for-the-badge)](https://<username>.github.io/nn-playground/)

An interactive, **100% client-side** educational web app that teaches students and professors how neural networks actually compute and learn — animating every weighted sum, activation, gate valve, and backpropagated gradient beside its live KaTeX formula.

- **Zero backend, zero runtime network calls** — all datasets, fonts (KaTeX), and math run locally offline.
- **No TensorFlow.js or autodiff libraries** — every layer (`DenseLayer`, `RNNCell`, `LSTMCell`) is hand-derived in plain TypeScript backed by `Float32Array` matrices, and verified against numerical gradients with Vitest.

## Modules

1. **ANN / MLP Playground** (`#/module/ann`)
   - 2D classification datasets (**XOR**, **Two Moons**, **Double Spiral**) with live decision-boundary heatmaps.
   - Bundled **MNIST-style 28×28 digit subset** (`784-128-64-32-10` softmax cross-entropy) with an interactive **Draw a Digit** canvas.
   - Live architecture controls (1–4 hidden layers, 2–8 neurons/layer, `tanh`/`relu`/`sigmoid`, learning rate, batch size).
2. **RNN Playground** (`#/module/rnn`)
   - Unrolled horizontally across timesteps for **Sine Wave Next-Step** prediction and **Delayed Sequence Recall**.
   - Live **BPTT vanishing-gradient magnitude bar** (`‖∂L/∂hₜ‖₂`) per timestep showing gradients shrinking backward through time.
3. **LSTM Playground** (`#/module/lstm`)
   - Character-level next-token prediction on a bundled public-domain nursery rhyme (*Twinkle Twinkle Little Star*).
   - Animated **cell-state conveyor belt (`cₜ`)** and **four gate valves** (forget `fₜ`, input `iₜ`, candidate `c̃ₜ`, output `oₜ`), plus a live **Vanilla RNN Baseline Loss** overlay.
4. **Compare Page** (`#/compare`)
   - Trains **ANN vs RNN vs LSTM** simultaneously on the exact same sequence task with synchronized loss curves and surviving-gradient gauges.

## Three Nested Time Scales

- **Neuron / Step mode** — step through a single sample neuron-by-neuron with synchronized narration + KaTeX math.
- **Full Pass mode** — watch forward pulses travel left-to-right, backward gradient pulses travel right-to-left, and green flashes mark weight updates.
- **Epoch Training mode** — train many samples per second while loss curves, decision boundaries, and weight heatmaps update live. Use **Replay Sample** anytime to drop back into slow-motion Pass mode.

Keyboard shortcuts: `Space` (Play/Pause), `Arrow Right` (Step).

## Adding a New Room (Plugin Registry)

Every module registers itself in `src/modules/index.ts` via the `ModuleDescriptor` contract in `src/modules/registry.ts`. To add a CNN or Transformer room later, create one folder under `src/modules/` and add one entry to `registerModules([...])` — nothing else changes.

## Local Development

```bash
npm install
npm test        # runs Vitest gradient checks & convergence tests
npm run dev     # start local Vite dev server
npm run build   # type-check and build static dist/ for GitHub Pages
```

## GitHub Pages Deployment

`vite.config.ts` sets `base: '/nn-playground/'` and uses HashRouter (`#/...`). Pushing to `main` triggers `.github/workflows/deploy.yml`, which runs `npm test`, builds `dist/`, and publishes to GitHub Pages.
