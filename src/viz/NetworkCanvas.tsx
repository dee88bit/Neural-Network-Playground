import React, { useEffect, useRef } from 'react';
import type { ArchitectureSummary, LayerSnapshot, SampleTrace, StepTrace } from '../engine/types';
import { clamp, easeInOutCubic, fmtNum, getPalette, lerp, weightColor } from './tween';

export interface NetworkCanvasProps {
  mode: 'mlp' | 'rnn';
  architecture: ArchitectureSummary;
  snapshots: LayerSnapshot[];
  sampleTrace: SampleTrace | null;
  currentStepIndex: number;
  currentNeuronIndex: number;
  timeScale: 'neuron' | 'pass' | 'epoch';
  isPlaying: boolean;
  speed: number;
  epoch: number;
  theme: 'dark' | 'light';
  /** Optional 28x28 miniature image rendered next to MLP input layer in MNIST mode */
  inputImage?: number[];
  /** Optional callback invoked when user clicks a neuron in MLP mode */
  onSelectStep?: (stepIndex: number, neuronIndex: number) => void;
}

interface NodePos {
  x: number;
  y: number;
  realIndex: number;
  isEllipsis?: boolean;
}

const MAX_DRAWN_NEURONS = 10;

function sampleIndicesForLayer(size: number): { indices: number[]; truncated: boolean } {
  if (size <= MAX_DRAWN_NEURONS) {
    return { indices: Array.from({ length: size }, (_, i) => i), truncated: false };
  }
  return {
    indices: [0, 1, 2, 3, -1, size - 4, size - 3, size - 2, size - 1],
    truncated: true,
  };
}

export const NetworkCanvas: React.FC<NetworkCanvasProps> = ({
  mode,
  architecture,
  snapshots,
  sampleTrace,
  currentStepIndex,
  currentNeuronIndex,
  timeScale,
  isPlaying,
  speed,
  epoch,
  theme,
  inputImage,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  // Keep volatile props in a ref so the rAF loop never restarts on every state tick
  const stateRef = useRef({
    mode,
    architecture,
    snapshots,
    sampleTrace,
    currentStepIndex,
    currentNeuronIndex,
    timeScale,
    isPlaying,
    speed,
    epoch,
    theme,
    inputImage,
  });
  stateRef.current = {
    mode,
    architecture,
    snapshots,
    sampleTrace,
    currentStepIndex,
    currentNeuronIndex,
    timeScale,
    isPlaying,
    speed,
    epoch,
    theme,
    inputImage,
  };

  // Track step transition time for smooth tweening
  const animRef = useRef({
    lastStepKey: '',
    stepStartTime: performance.now(),
    updateFlashStart: -9999,
    lastEpoch: epoch,
  });

  useEffect(() => {
    const stepKey = `${currentStepIndex}-${currentNeuronIndex}-${timeScale}`;
    if (animRef.current.lastStepKey !== stepKey) {
      animRef.current.lastStepKey = stepKey;
      animRef.current.stepStartTime = performance.now();
      const step = sampleTrace?.allSteps[currentStepIndex];
      if (step?.direction === 'update') {
        animRef.current.updateFlashStart = performance.now();
      }
    }
  }, [currentStepIndex, currentNeuronIndex, timeScale, sampleTrace]);

  useEffect(() => {
    if (epoch !== animRef.current.lastEpoch) {
      animRef.current.lastEpoch = epoch;
      animRef.current.updateFlashStart = performance.now();
    }
  }, [epoch]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let width = container.clientWidth || 640;
    let height = container.clientHeight || 360;

    const resize = () => {
      const rect = container.getBoundingClientRect();
      width = Math.max(260, rect.width);
      height = Math.max(260, rect.height);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      const ctx = canvas.getContext('2d');
      if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    let rafId = 0;

    const drawMLP = (ctx: CanvasRenderingContext2D, now: number) => {
      const st = stateRef.current;
      const pal = getPalette(st.theme);
      const sizes = st.architecture.layerSizes;
      const numLayers = sizes.length;
      const padX = st.inputImage ? 92 : 62;
      const padTop = 50;
      const padBottom = 46;
      const usableW = Math.max(120, width - padX * 2);
      const usableH = Math.max(120, height - padTop - padBottom);

      const step = st.sampleTrace?.allSteps[st.currentStepIndex] ?? null;
      const stepDuration = Math.max(320, 900 / st.speed);
      const rawT = clamp((now - animRef.current.stepStartTime) / stepDuration, 0, 1);
      const pulseT = st.timeScale === 'epoch' ? ((now * 0.0022 * st.speed) % 1) : easeInOutCubic(rawT);
      const flashAlpha = clamp(1 - (now - animRef.current.updateFlashStart) / 480, 0, 1);

      // Compute node positions
      const layersPos: NodePos[][] = sizes.map((size, lIdx) => {
        const x = padX + (numLayers > 1 ? (lIdx / (numLayers - 1)) * usableW : usableW / 2);
        const { indices } = sampleIndicesForLayer(size);
        const count = indices.length;
        const maxGap = Math.min(54, usableH / Math.max(1, count));
        const totalH = (count - 1) * maxGap;
        const startY = padTop + (usableH - totalH) * 0.5;
        return indices.map((realIdx, k) => ({
          x,
          y: startY + k * maxGap,
          realIndex: realIdx,
          isEllipsis: realIdx === -1,
        }));
      });

      // Layer labels & sizes
      ctx.textAlign = 'center';
      ctx.font = '600 12px system-ui, -apple-system, sans-serif';
      for (let l = 0; l < numLayers; l++) {
        const lx = layersPos[l][0].x;
        const label =
          l === 0 ? 'Input' : l === numLayers - 1 ? 'Output' : `Hidden ${l}`;
        ctx.fillStyle = pal.text;
        ctx.fillText(label, lx, 22);
        ctx.font = '500 11px ui-monospace, monospace';
        ctx.fillStyle = pal.muted;
        ctx.fillText(`(${sizes[l]})`, lx, 36);
        ctx.font = '600 12px system-ui, -apple-system, sans-serif';
      }

      // Optional 28x28 digit preview beside input layer
      if (st.inputImage && st.inputImage.length === 784) {
        const boxSize = 56;
        const bx = 14;
        const by = padTop + (usableH - boxSize) * 0.5;
        ctx.fillStyle = '#020617';
        ctx.fillRect(bx - 2, by - 2, boxSize + 4, boxSize + 4);
        ctx.strokeStyle = pal.border;
        ctx.lineWidth = 1;
        ctx.strokeRect(bx - 2, by - 2, boxSize + 4, boxSize + 4);
        const cell = boxSize / 28;
        for (let r = 0; r < 28; r++) {
          for (let c = 0; c < 28; c++) {
            const v = clamp(st.inputImage[r * 28 + c], 0, 1);
            if (v > 0.04) {
              const g = Math.round(v * 255);
              ctx.fillStyle = `rgb(${g},${g},${g})`;
              ctx.fillRect(bx + c * cell, by + r * cell, Math.ceil(cell), Math.ceil(cell));
            }
          }
        }
        ctx.fillStyle = pal.muted;
        ctx.font = '10px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.fillText('28×28', bx + boxSize * 0.5, by + boxSize + 14);
      }

      // Determine active edge layer index
      // Forward/backward StepTrace layerIndex refers to transition between layerIndex -> layerIndex+1
      const activeLayerIdx = step?.layerIndex ?? -1;
      const isForwardStep = step?.direction === 'forward';
      const isBackwardStep = step?.direction === 'backward';
      const isUpdateStep = step?.direction === 'update';

      // Draw edges
      for (let l = 0; l < numLayers - 1; l++) {
        const srcNodes = layersPos[l];
        const dstNodes = layersPos[l + 1];
        const snap = st.snapshots[l];
        const wMat = snap?.weights;
        const isActiveEdgeLayer =
          st.timeScale !== 'epoch' && (isForwardStep || isBackwardStep) && activeLayerIdx === l;

        // Compute shimmer intensity for epoch mode
        const epochWave =
          st.timeScale === 'epoch' && st.isPlaying
            ? Math.sin(((now * 0.006 * st.speed) - l * 1.1)) * 0.5 + 0.5
            : 0;

        for (let j = 0; j < dstNodes.length; j++) {
          const dst = dstNodes[j];
          if (dst.isEllipsis) continue;
          const isTargetNeuron =
            st.timeScale !== 'neuron' ||
            !isActiveEdgeLayer ||
            dst.realIndex === st.currentNeuronIndex ||
            (st.currentNeuronIndex >= sizes[l + 1] && j === 0);

          for (let i = 0; i < srcNodes.length; i++) {
            const src = srcNodes[i];
            if (src.isEllipsis) continue;

            // Sample weight value (works even for truncated matrices)
            let wVal = 0;
            if (wMat && wMat.length > 0 && wMat[0].length > 0) {
              const wr = Math.min(wMat.length - 1, Math.floor((j / Math.max(1, dstNodes.length)) * wMat.length));
              const wc = Math.min(wMat[0].length - 1, Math.floor((i / Math.max(1, srcNodes.length)) * wMat[0].length));
              wVal = wMat[wr][wc];
            }

            const mag = clamp(Math.abs(wVal) / 1.4, 0.08, 1);
            let alpha = isActiveEdgeLayer ? (isTargetNeuron ? 0.85 : 0.14) : 0.38;
            if (st.timeScale === 'epoch' && st.isPlaying) {
              alpha = 0.25 + epochWave * 0.35;
            }
            if (isUpdateStep && flashAlpha > 0.05) {
              alpha = 0.5 + flashAlpha * 0.45;
            }

            let stroke = weightColor(wVal, alpha);
            let lineWidth = 0.7 + mag * 2.5;

            if (isUpdateStep || (flashAlpha > 0.12 && st.timeScale === 'pass')) {
              const mix = isUpdateStep ? 0.75 : flashAlpha * 0.55;
              stroke = mix > 0.35 ? pal.updateFlash : stroke;
              lineWidth += mix * 1.1;
            }

            if (isActiveEdgeLayer && isTargetNeuron) {
              const gradVal =
                step?.weightGradients &&
                dst.realIndex < step.weightGradients.length &&
                src.realIndex < step.weightGradients[dst.realIndex].length
                  ? Math.abs(step.weightGradients[dst.realIndex][src.realIndex])
                  : step?.gradients && dst.realIndex < step.gradients.length
                  ? Math.abs(step.gradients[dst.realIndex])
                  : 0.2;

              if (isBackwardStep) {
                lineWidth = 1.2 + clamp(gradVal * 4.5, 0.2, 4.2);
                stroke = pal.bwdPulse;
              } else {
                lineWidth = 1.2 + mag * 2.8;
              }
            }

            ctx.beginPath();
            ctx.moveTo(src.x, src.y);
            ctx.lineTo(dst.x, dst.y);
            ctx.strokeStyle = stroke;
            ctx.lineWidth = lineWidth;
            ctx.stroke();

            // Traveling light pulse dots along active edges
            if (isActiveEdgeLayer && isTargetNeuron) {
              const inputAct =
                step?.inputs && src.realIndex < step.inputs.length
                  ? Math.abs(step.inputs[src.realIndex])
                  : 0.5;
              const strength = isForwardStep
                ? clamp(Math.abs(wVal * inputAct) * 1.5, 0.25, 1)
                : clamp(
                    (step?.gradients?.[dst.realIndex] ? Math.abs(step.gradients[dst.realIndex]) : 0.4) * 3,
                    0.3,
                    1
                  );
              const t = isForwardStep ? pulseT : 1 - pulseT;
              const px = lerp(src.x, dst.x, t);
              const py = lerp(src.y, dst.y, t);

              ctx.beginPath();
              ctx.arc(px, py, 2.5 + strength * 3.2, 0, Math.PI * 2);
              ctx.fillStyle = isForwardStep ? pal.fwdPulse : pal.bwdPulse;
              ctx.fill();
            } else if (st.timeScale === 'epoch' && st.isPlaying && (i + j + l) % 3 === 0) {
              const t = ((now * 0.0018 * st.speed + l * 0.22 + i * 0.09) % 1);
              const px = lerp(src.x, dst.x, t);
              const py = lerp(src.y, dst.y, t);
              ctx.beginPath();
              ctx.arc(px, py, 2.0, 0, Math.PI * 2);
              ctx.fillStyle = pal.fwdPulse;
              ctx.globalAlpha = 0.5;
              ctx.fill();
              ctx.globalAlpha = 1;
            }
          }
        }
      }

      // Draw nodes
      const nodeR = Math.min(18, Math.max(12, usableH / (MAX_DRAWN_NEURONS * 2.5)));
      const fwdSteps = st.sampleTrace?.forwardSteps ?? [];

      for (let l = 0; l < numLayers; l++) {
        const nodes = layersPos[l];
        for (const node of nodes) {
          if (node.isEllipsis) {
            ctx.fillStyle = pal.muted;
            ctx.font = '700 16px system-ui, sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText('⋮', node.x, node.y);
            ctx.textBaseline = 'alphabetic';
            continue;
          }

          // Determine neuron activation value for display
          let actVal: number | undefined;
          if (l === 0) {
            const inp = st.sampleTrace?.input;
            if (Array.isArray(inp) && typeof inp[node.realIndex] === 'number') {
              actVal = inp[node.realIndex] as number;
            }
          } else {
            const fs = fwdSteps[l - 1];
            if (fs && node.realIndex < fs.activations.length) {
              actVal = fs.activations[node.realIndex];
            }
          }

          const isHighlighted =
            st.timeScale !== 'epoch' &&
            step &&
            (isForwardStep || isBackwardStep) &&
            l === activeLayerIdx + 1 &&
            (st.timeScale === 'pass' || node.realIndex === st.currentNeuronIndex);

          // Glow ring on active neuron
          if (isHighlighted) {
            ctx.beginPath();
            ctx.arc(node.x, node.y, nodeR + 5, 0, Math.PI * 2);
            ctx.strokeStyle = isForwardStep ? pal.fwdPulse : pal.bwdPulse;
            ctx.lineWidth = 2.6;
            ctx.stroke();
          } else if (isUpdateStep && flashAlpha > 0.1) {
            ctx.beginPath();
            ctx.arc(node.x, node.y, nodeR + 4, 0, Math.PI * 2);
            ctx.strokeStyle = pal.updateFlash;
            ctx.lineWidth = 2.2;
            ctx.stroke();
          }

          // Node fill maps activation value
          const normAct = actVal !== undefined ? clamp(actVal, -1, 1) : 0;
          ctx.beginPath();
          ctx.arc(node.x, node.y, nodeR, 0, Math.PI * 2);
          ctx.fillStyle = actVal !== undefined ? weightColor(normAct, 0.92) : pal.surface;
          ctx.fill();
          ctx.strokeStyle = isHighlighted
            ? isForwardStep
              ? pal.fwdPulse
              : pal.bwdPulse
            : pal.border;
          ctx.lineWidth = isHighlighted ? 2.4 : 1.5;
          ctx.stroke();

          // Numeric activation inside neuron (if radius allows)
          if (actVal !== undefined && nodeR >= 12) {
            ctx.fillStyle = Math.abs(normAct) > 0.45 ? '#ffffff' : pal.text;
            ctx.font = `600 ${nodeR >= 15 ? 10 : 9}px ui-monospace, monospace`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(actVal.toFixed(1), node.x, node.y + 0.5);
            ctx.textBaseline = 'alphabetic';
          }

          // Side label for active single neuron in neuron mode
          if (isHighlighted && st.timeScale === 'neuron' && step) {
            const zVal = step.preActivations?.[node.realIndex];
            const gVal = step.gradients?.[node.realIndex];
            const text =
              isForwardStep
                ? `z=${fmtNum(zVal, 2)} a=${fmtNum(actVal, 2)}`
                : `δ=${fmtNum(gVal, 3)}`;
            ctx.font = '600 10px ui-monospace, monospace';
            const tw = ctx.measureText(text).width + 10;
            const lx = node.x + (l === numLayers - 1 ? -tw - nodeR - 6 : nodeR + 6);
            const ly = node.y - 9;
            ctx.fillStyle = pal.surface;
            ctx.strokeStyle = isForwardStep ? pal.fwdPulse : pal.bwdPulse;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.roundRect(lx, ly, tw, 18, 4);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = pal.text;
            ctx.textAlign = 'left';
            ctx.textBaseline = 'middle';
            ctx.fillText(text, lx + 5, node.y);
            ctx.textBaseline = 'alphabetic';
          }
        }
      }

      // Bottom legend bar
      ctx.font = '11px system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'left';
      const ly = height - 12;
      const items = [
        { color: pal.posWeight, label: '+ weight / act' },
        { color: pal.negWeight, label: '− weight / act' },
        { color: pal.fwdPulse, label: 'Forward pulse' },
        { color: pal.bwdPulse, label: 'Backprop gradient' },
        { color: pal.updateFlash, label: 'Weight update' },
      ];
      let lx = 16;
      for (const item of items) {
        if (lx > width - 110) break;
        ctx.fillStyle = item.color;
        ctx.beginPath();
        ctx.arc(lx + 4, ly - 3.5, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = pal.muted;
        ctx.fillText(item.label, lx + 12, ly);
        lx += ctx.measureText(item.label).width + 28;
      }
    };

    const drawRNN = (ctx: CanvasRenderingContext2D, now: number) => {
      const st = stateRef.current;
      const pal = getPalette(st.theme);
      const fwdSteps = st.sampleTrace?.forwardSteps ?? [];
      const bwdSteps = st.sampleTrace?.backwardSteps ?? [];
      const T = Math.max(1, fwdSteps.length || st.architecture.sequenceLength || 8);

      const step = st.sampleTrace?.allSteps[st.currentStepIndex] ?? null;
      const stepDuration = Math.max(300, 850 / st.speed);
      const pulseT = easeInOutCubic(clamp((now - animRef.current.stepStartTime) / stepDuration, 0, 1));
      const flashAlpha = clamp(1 - (now - animRef.current.updateFlashStart) / 480, 0, 1);

      const padX = 36;
      const usableW = Math.max(200, width - padX * 2);
      const slotW = usableW / T;
      const boxW = clamp(slotW * 0.66, 36, 78);
      const boxH = clamp(height * 0.24, 52, 78);
      const centerY = height * 0.42;

      // Title
      ctx.textAlign = 'left';
      ctx.font = '600 12px system-ui, -apple-system, sans-serif';
      ctx.fillStyle = pal.text;
      ctx.fillText(`Unrolled RNN Cell across ${T} timesteps (shared weights Wₓₕ, Wₕₕ, Wₕᵧ)`, 16, 22);

      // Compute gradient norms per timestep for vanishing-gradient bar chart
      const gradByT = new Array<number>(T).fill(0);
      let maxGrad = 1e-6;
      for (const bs of bwdSteps) {
        if (bs.timestep !== undefined && bs.timestep < T) {
          gradByT[bs.timestep] = bs.gradNorm ?? 0;
          if ((bs.gradNorm ?? 0) > maxGrad) maxGrad = bs.gradNorm ?? 0;
        }
      }

      const gradChartTop = centerY + boxH * 0.5 + 54;
      const gradChartH = Math.max(48, height - gradChartTop - 32);

      // Section label for vanishing gradient bars
      ctx.font = '600 11px system-ui, -apple-system, sans-serif';
      ctx.fillStyle = pal.bwdPulse;
      ctx.textAlign = 'left';
      ctx.fillText('BPTT Gradient Magnitude  ‖∂L / ∂hₜ‖₂  (watch it shrink moving left → vanishing gradient)', 16, gradChartTop - 10);

      for (let t = 0; t < T; t++) {
        const cx = padX + slotW * (t + 0.5);
        const bx = cx - boxW * 0.5;
        const by = centerY - boxH * 0.5;

        const fs: StepTrace | undefined = fwdSteps[t];
        const isActiveFwd = step?.direction === 'forward' && step.timestep === t;
        const isActiveBwd = step?.direction === 'backward' && step.timestep === t;
        const isUpdate = step?.direction === 'update';

        // Hidden state mean magnitude for coloring
        const hArr = fs?.activations ?? [];
        const hMean =
          hArr.length > 0 ? hArr.reduce((acc, v) => acc + v, 0) / hArr.length : 0;

        // Recurrent arrow from t-1 to t
        if (t > 0) {
          const prevRight = padX + slotW * (t - 0.5) + boxW * 0.5;
          ctx.beginPath();
          ctx.moveTo(prevRight, centerY);
          ctx.lineTo(bx, centerY);
          const arrowColor =
            isActiveBwd ? pal.bwdPulse : isActiveFwd ? pal.fwdPulse : pal.border;
          ctx.strokeStyle = arrowColor;
          ctx.lineWidth = isActiveFwd || isActiveBwd ? 3 : 2;
          ctx.stroke();

          // Arrowhead
          ctx.beginPath();
          ctx.moveTo(bx - 6, centerY - 4);
          ctx.lineTo(bx, centerY);
          ctx.lineTo(bx - 6, centerY + 4);
          ctx.fillStyle = arrowColor;
          ctx.fill();

          // Animated pulse dot along recurrent arrow
          if (isActiveFwd || (st.timeScale === 'epoch' && st.isPlaying)) {
            const p =
              st.timeScale === 'epoch'
                ? ((now * 0.0024 * st.speed + t * 0.14) % 1)
                : pulseT;
            const px = lerp(prevRight, bx, p);
            ctx.beginPath();
            ctx.arc(px, centerY, 4, 0, Math.PI * 2);
            ctx.fillStyle = pal.fwdPulse;
            ctx.fill();
          } else if (isActiveBwd) {
            const px = lerp(bx, prevRight, pulseT);
            ctx.beginPath();
            ctx.arc(px, centerY, 4.5, 0, Math.PI * 2);
            ctx.fillStyle = pal.bwdPulse;
            ctx.fill();
          }
        }

        // Input arrow from below
        const inBottom = by + boxH + 22;
        ctx.beginPath();
        ctx.moveTo(cx, inBottom);
        ctx.lineTo(cx, by + boxH);
        ctx.strokeStyle = isActiveFwd ? pal.fwdPulse : pal.muted;
        ctx.lineWidth = isActiveFwd ? 2.2 : 1.3;
        ctx.stroke();

        // Input token label
        const tokIn = fs?.tokenInput ?? (fs?.inputs?.[0] !== undefined ? fs.inputs[0].toFixed(2) : `x${t}`);
        ctx.font = '600 10px ui-monospace, monospace';
        ctx.fillStyle = pal.text;
        ctx.textAlign = 'center';
        ctx.fillText(tokIn, cx, inBottom + 12);

        // Output arrow above (for final timestep or if target exists)
        if (fs?.target || t === T - 1) {
          const outTop = by - 24;
          ctx.beginPath();
          ctx.moveTo(cx, by);
          ctx.lineTo(cx, outTop);
          ctx.strokeStyle = isActiveFwd || isActiveBwd ? pal.updateFlash : pal.muted;
          ctx.lineWidth = 2;
          ctx.stroke();
          const outVal = fs?.outputValues?.[0];
          const outLabel =
            fs?.target && fs.target.length > 1
              ? `ŷ`
              : outVal !== undefined
              ? `ŷ=${outVal.toFixed(2)}`
              : `ŷ`;
          ctx.fillStyle = pal.updateFlash;
          ctx.font = '600 10px ui-monospace, monospace';
          ctx.fillText(outLabel, cx, outTop - 5);
        }

        // Cell card
        ctx.beginPath();
        ctx.roundRect(bx, by, boxW, boxH, 10);
        ctx.fillStyle = pal.surface;
        ctx.fill();
        ctx.strokeStyle = isActiveBwd
          ? pal.bwdPulse
          : isActiveFwd
          ? pal.fwdPulse
          : isUpdate && flashAlpha > 0.1
          ? pal.updateFlash
          : pal.border;
        ctx.lineWidth = isActiveFwd || isActiveBwd ? 2.8 : 1.6;
        ctx.stroke();

        // Hidden-state swatch bar inside cell
        const barPad = 6;
        const innerW = boxW - barPad * 2;
        if (hArr.length > 0) {
          const sw = innerW / hArr.length;
          for (let k = 0; k < hArr.length; k++) {
            ctx.fillStyle = weightColor(hArr[k], 0.9);
            ctx.fillRect(bx + barPad + k * sw, by + boxH - 18, Math.max(1, sw - 1), 11);
          }
        }

        ctx.textAlign = 'center';
        ctx.font = '700 12px ui-monospace, monospace';
        ctx.fillStyle = pal.text;
        ctx.fillText(`h${t}`, cx, by + 20);
        ctx.font = '500 10px ui-monospace, monospace';
        ctx.fillStyle = pal.muted;
        ctx.fillText(`μ=${hMean.toFixed(2)}`, cx, by + 35);

        // Vanishing gradient magnitude bar
        const gNorm = gradByT[t];
        const frac = clamp(gNorm / maxGrad, 0, 1);
        const barW = clamp(boxW * 0.62, 18, 44);
        const barX = cx - barW * 0.5;
        const barH = Math.max(2, frac * gradChartH);
        const barY = gradChartTop + gradChartH - barH;

        // Track background
        ctx.fillStyle = pal.gridLine;
        ctx.fillRect(barX, gradChartTop, barW, gradChartH);

        // Filled gradient bar
        ctx.fillStyle = isActiveBwd ? '#fb7185' : pal.bwdPulse;
        ctx.globalAlpha = 0.25 + frac * 0.75;
        ctx.fillRect(barX, barY, barW, barH);
        ctx.globalAlpha = 1;

        if (isActiveBwd) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(barX, barY, barW, barH);
        }

        // Value readout above bar
        ctx.font = '600 9px ui-monospace, monospace';
        ctx.fillStyle = pal.text;
        ctx.textAlign = 'center';
        ctx.fillText(gNorm < 0.001 && gNorm > 0 ? gNorm.toExponential(0) : gNorm.toFixed(2), cx, Math.max(gradChartTop + 8, barY - 3));

        // Timestep axis label
        ctx.fillStyle = pal.muted;
        ctx.fillText(`t=${t}`, cx, gradChartTop + gradChartH + 14);
      }
    };

    const render = (now: number) => {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const pal = getPalette(stateRef.current.theme);
        ctx.fillStyle = pal.bg;
        ctx.fillRect(0, 0, width, height);

        // subtle architectural dot grid
        ctx.fillStyle = pal.gridLine;
        const gap = 24;
        for (let y = gap; y < height; y += gap) {
          for (let x = gap; x < width; x += gap) {
            ctx.fillRect(x, y, 1.5, 1.5);
          }
        }

        if (stateRef.current.mode === 'rnn') {
          drawRNN(ctx, now);
        } else {
          drawMLP(ctx, now);
        }
      }
      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  return (
    <div ref={containerRef} className="relative w-full h-[360px] sm:h-[400px] rounded-xl overflow-hidden border border-slate-200 dark:border-slate-800">
      <canvas ref={canvasRef} className="block w-full h-full" />
    </div>
  );
};
