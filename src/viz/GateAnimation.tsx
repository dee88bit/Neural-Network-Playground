import React, { useEffect, useRef } from 'react';
import type { ArchitectureSummary, LayerSnapshot, SampleTrace } from '../engine/types';
import { clamp, getPalette, lerp, weightColor } from './tween';

export interface GateAnimationProps {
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
}

function mean(arr?: number[]): number {
  if (!arr || arr.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

/**
 * Hand-written HiDPI Canvas renderer for LSTM unrolled through time:
 * - Top horizontal Cell-State Conveyor Belt (c_t) carrying memory cleanly across timesteps
 * - Four animated gate valves (Forget f, Input i, Candidate c̃, Output o) opening/closing per step
 * - Bottom gradient highway bar comparing ||∂L/∂c_t||₂ vs ||∂L/∂h_t||₂
 */
export const GateAnimation: React.FC<GateAnimationProps> = ({
  architecture,
  sampleTrace,
  currentStepIndex,
  timeScale,
  isPlaying,
  speed,
  theme,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const stateRef = useRef({
    architecture,
    sampleTrace,
    currentStepIndex,
    timeScale,
    isPlaying,
    speed,
    theme,
  });
  stateRef.current = {
    architecture,
    sampleTrace,
    currentStepIndex,
    timeScale,
    isPlaying,
    speed,
    theme,
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let width = container.clientWidth || 640;
    let height = container.clientHeight || 400;

    const resize = () => {
      const rect = container.getBoundingClientRect();
      width = Math.max(280, rect.width);
      height = Math.max(300, rect.height);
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

    const drawValve = (
      ctx: CanvasRenderingContext2D,
      cx: number,
      cy: number,
      r: number,
      openness: number, // 0..1
      label: string,
      color: string,
      pal: ReturnType<typeof getPalette>
    ) => {
      const op = clamp(openness, 0, 1);

      // Outer housing ring
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fillStyle = pal.bg;
      ctx.fill();
      ctx.strokeStyle = op > 0.45 ? color : pal.border;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Inner aperture glow proportional to gate openness
      if (op > 0.08) {
        ctx.beginPath();
        ctx.arc(cx, cy, (r - 2) * (0.25 + op * 0.72), 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.2 + op * 0.72;
        ctx.fill();
        ctx.globalAlpha = 1;
      }

      // Mechanical gate shutter bar (rotates horizontally when closed, vertically when open)
      const angle = lerp(0, Math.PI * 0.5, op);
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(angle);
      ctx.strokeStyle = op > 0.5 ? '#ffffff' : pal.muted;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(-r + 3, 0);
      ctx.lineTo(r - 3, 0);
      ctx.stroke();
      ctx.restore();

      // Label below valve
      ctx.font = '700 9px ui-monospace, monospace';
      ctx.fillStyle = pal.text;
      ctx.textAlign = 'center';
      ctx.fillText(label, cx, cy + r + 10);
    };

    const render = (now: number) => {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const st = stateRef.current;
        const pal = getPalette(st.theme);
        ctx.fillStyle = pal.bg;
        ctx.fillRect(0, 0, width, height);

        // Background dot grid
        ctx.fillStyle = pal.gridLine;
        for (let y = 24; y < height; y += 24) {
          for (let x = 24; x < width; x += 24) {
            ctx.fillRect(x, y, 1.5, 1.5);
          }
        }

        const fwdSteps = st.sampleTrace?.forwardSteps ?? [];
        const bwdSteps = st.sampleTrace?.backwardSteps ?? [];
        const T = Math.max(1, fwdSteps.length || st.architecture.sequenceLength || 8);
        const step = st.sampleTrace?.allSteps[st.currentStepIndex] ?? null;

        const padX = 32;
        const usableW = Math.max(220, width - padX * 2);
        const slotW = usableW / T;
        const boxW = clamp(slotW * 0.78, 48, 92);
        const boxH = 104;
        const beltY = 66;
        const cellTop = beltY + 34;
        const cellBot = cellTop + boxH;
        const hRailY = cellBot + 24;

        // Title
        ctx.textAlign = 'left';
        ctx.font = '600 12px system-ui, -apple-system, sans-serif';
        ctx.fillStyle = pal.text;
        ctx.fillText('LSTM Unrolled Timeline — Cell-State Conveyor Belt & Four Gate Valves', 16, 22);

        // Horizontal Cell-State Conveyor Belt
        const beltStart = padX - 8;
        const beltEnd = width - padX + 8;
        ctx.fillStyle = st.theme === 'dark' ? 'rgba(20, 184, 166, 0.14)' : 'rgba(13, 148, 136, 0.12)';
        ctx.beginPath();
        ctx.roundRect(beltStart, beltY - 12, beltEnd - beltStart, 24, 12);
        ctx.fill();
        ctx.strokeStyle = pal.cellBelt;
        ctx.lineWidth = 2;
        ctx.stroke();

        // Animated conveyor ticks moving left-to-right (or right-to-left during backprop)
        const beltDir = step?.direction === 'backward' ? -1 : 1;
        const speedFactor = st.isPlaying || st.timeScale === 'epoch' ? 1 : 0.35;
        const offset = ((now * 0.045 * st.speed * speedFactor * beltDir) % 24 + 24) % 24;
        ctx.strokeStyle = step?.direction === 'backward' ? pal.bwdPulse : pal.cellBelt;
        ctx.lineWidth = 1.6;
        ctx.globalAlpha = 0.55;
        for (let x = beltStart + offset; x < beltEnd - 4; x += 24) {
          ctx.beginPath();
          ctx.moveTo(x - 4 * beltDir, beltY - 6);
          ctx.lineTo(x + 2 * beltDir, beltY);
          ctx.lineTo(x - 4 * beltDir, beltY + 6);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;

        ctx.font = '700 10px ui-monospace, monospace';
        ctx.fillStyle = pal.cellBelt;
        ctx.textAlign = 'left';
        ctx.fillText('CELL STATE CONVEYOR  cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ c̃ₜ', 16, beltY - 18);

        // Compute cell gradient norms for bottom highway comparison
        const cGradByT = new Array<number>(T).fill(0);
        const hGradByT = new Array<number>(T).fill(0);
        let maxG = 1e-6;
        for (const bs of bwdSteps) {
          if (bs.timestep !== undefined && bs.timestep < T) {
            cGradByT[bs.timestep] = bs.cellGradNorm ?? bs.gradNorm ?? 0;
            hGradByT[bs.timestep] = bs.gradNorm ?? 0;
            maxG = Math.max(maxG, cGradByT[bs.timestep], hGradByT[bs.timestep]);
          }
        }

        const gradTop = hRailY + 50;
        const gradH = Math.max(42, height - gradTop - 28);
        ctx.font = '600 11px system-ui, -apple-system, sans-serif';
        ctx.fillStyle = pal.cellBelt;
        ctx.textAlign = 'left';
        ctx.fillText('Gradient Highway  ‖∂L/∂cₜ‖₂ (teal) vs Hidden  ‖∂L/∂hₜ‖₂ (rose)', 16, gradTop - 8);

        for (let t = 0; t < T; t++) {
          const cx = padX + slotW * (t + 0.5);
          const bx = cx - boxW * 0.5;
          const fs = fwdSteps[t];
          const gv = fs?.gateValues;

          const fOpen = mean(gv?.forget);
          const iOpen = mean(gv?.input);
          const gVal = mean(gv?.candidate); // -1..1
          const oOpen = mean(gv?.output);
          const cMean = mean(gv?.cellState);

          const isActiveFwd = step?.direction === 'forward' && step.timestep === t;
          const isActiveBwd = step?.direction === 'backward' && step.timestep === t;

          // Vertical connectors to cell-state belt
          ctx.beginPath();
          ctx.moveTo(cx - boxW * 0.22, cellTop);
          ctx.lineTo(cx - boxW * 0.22, beltY + 12);
          ctx.moveTo(cx + boxW * 0.22, cellTop);
          ctx.lineTo(cx + boxW * 0.22, beltY + 12);
          ctx.strokeStyle = isActiveFwd ? pal.gateOpen : pal.border;
          ctx.lineWidth = isActiveFwd ? 2 : 1.3;
          ctx.stroke();

          // Belt operator badges: × (forget) and + (add candidate)
          ctx.beginPath();
          ctx.arc(cx - boxW * 0.22, beltY, 8, 0, Math.PI * 2);
          ctx.fillStyle = pal.surface;
          ctx.fill();
          ctx.strokeStyle = fOpen > 0.5 ? '#22d3ee' : pal.border;
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.fillStyle = pal.text;
          ctx.font = '700 10px ui-monospace, monospace';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText('×', cx - boxW * 0.22, beltY + 0.5);

          ctx.beginPath();
          ctx.arc(cx + boxW * 0.22, beltY, 8, 0, Math.PI * 2);
          ctx.fillStyle = pal.surface;
          ctx.fill();
          ctx.strokeStyle = iOpen > 0.45 ? '#34d399' : pal.border;
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.fillStyle = pal.text;
          ctx.fillText('+', cx + boxW * 0.22, beltY + 0.5);
          ctx.textBaseline = 'alphabetic';

          // Cell-state magnitude chip above belt
          ctx.font = '600 9px ui-monospace, monospace';
          ctx.fillStyle = weightColor(cMean, 1);
          ctx.textAlign = 'center';
          ctx.fillText(`c=${cMean.toFixed(2)}`, cx, beltY + 23);

          // Main LSTM cell card
          ctx.beginPath();
          ctx.roundRect(bx, cellTop, boxW, boxH, 10);
          ctx.fillStyle = pal.surface;
          ctx.fill();
          ctx.strokeStyle = isActiveBwd
            ? pal.bwdPulse
            : isActiveFwd
            ? pal.fwdPulse
            : pal.border;
          ctx.lineWidth = isActiveFwd || isActiveBwd ? 2.6 : 1.4;
          ctx.stroke();

          // 4 animated gate valves arranged 2x2 inside cell card
          const r = clamp(boxW * 0.14, 7.5, 11.5);
          const gx1 = cx - boxW * 0.23;
          const gx2 = cx + boxW * 0.23;
          const gy1 = cellTop + 26;
          const gy2 = cellTop + 68;

          drawValve(ctx, gx1, gy1, r, fOpen, `f:${fOpen.toFixed(1)}`, '#22d3ee', pal);
          drawValve(ctx, gx2, gy1, r, iOpen, `i:${iOpen.toFixed(1)}`, '#34d399', pal);
          drawValve(ctx, gx1, gy2, r, Math.abs(gVal), `c̃:${gVal.toFixed(1)}`, '#f59e0b', pal);
          drawValve(ctx, gx2, gy2, r, oOpen, `o:${oOpen.toFixed(1)}`, '#a78bfa', pal);

          // Lower hidden state rail connector
          ctx.beginPath();
          ctx.moveTo(cx, cellBot);
          ctx.lineTo(cx, hRailY);
          ctx.strokeStyle = pal.muted;
          ctx.lineWidth = 1.4;
          ctx.stroke();

          if (t > 0) {
            const prevCx = padX + slotW * (t - 0.5);
            ctx.beginPath();
            ctx.moveTo(prevCx, hRailY);
            ctx.lineTo(cx, hRailY);
            ctx.strokeStyle = pal.border;
            ctx.lineWidth = 1.5;
            ctx.stroke();
          }

          // Input / target character token badge
          const tokIn = fs?.tokenInput ?? `x${t}`;
          const tokTarget = fs?.tokenTarget;
          ctx.fillStyle = pal.text;
          ctx.font = '700 12px ui-monospace, monospace';
          ctx.textAlign = 'center';
          ctx.fillText(`'${tokIn}'`, cx, hRailY + 15);
          if (tokTarget) {
            ctx.fillStyle = pal.muted;
            ctx.font = '500 10px ui-monospace, monospace';
            ctx.fillText(`→ '${tokTarget}'`, cx, hRailY + 28);
          }

          // Gradient highway comparison bars
          const cg = cGradByT[t];
          const hg = hGradByT[t];
          const cFrac = clamp(cg / maxG, 0, 1);
          const hFrac = clamp(hg / maxG, 0, 1);
          const bw = clamp(boxW * 0.24, 8, 16);

          ctx.fillStyle = pal.gridLine;
          ctx.fillRect(cx - bw - 1, gradTop, bw, gradH);
          ctx.fillRect(cx + 1, gradTop, bw, gradH);

          const ch = Math.max(2, cFrac * gradH);
          ctx.fillStyle = pal.cellBelt;
          ctx.fillRect(cx - bw - 1, gradTop + gradH - ch, bw, ch);

          const hh = Math.max(2, hFrac * gradH);
          ctx.fillStyle = pal.bwdPulse;
          ctx.fillRect(cx + 1, gradTop + gradH - hh, bw, hh);

          ctx.fillStyle = pal.muted;
          ctx.font = '600 9px ui-monospace, monospace';
          ctx.fillText(`t=${t}`, cx, gradTop + gradH + 13);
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
    <div ref={containerRef} className="relative w-full h-[380px] sm:h-[420px] rounded-xl overflow-hidden border border-slate-200 dark:border-slate-800">
      <canvas ref={canvasRef} className="block w-full h-full" />
    </div>
  );
};
