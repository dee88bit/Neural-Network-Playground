import React from 'react';
import type { ExtraPanelProps } from '../registry';
import { buildCharCorpus, formatCharToken, RHYME_TEXT } from '../../datasets/charCorpus';
import { LSTMNetwork } from '../../engine/lstm/LSTMNetwork';
import { argmax } from '../../engine/core/matrix';

const SYMBOLS = ['A', 'B', 'C', 'D'];

export const LstmCharPanel: React.FC<ExtraPanelProps> = ({
  engine,
  datasetId,
  sampleTrace,
  samples,
  config,
}) => {
  if (datasetId === 'copy') {
    const preview = samples.slice(0, 8);
    return (
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-300 mb-2">
          Delayed Symbol Recall (Cell State Preserves t=0)
        </div>
        <div className="grid grid-cols-4 sm:grid-cols-8 gap-2">
          {preview.map((s, idx) => {
            const want = s.label ?? 0;
            let got = 0;
            if (engine instanceof LSTMNetwork) {
              const out = engine.predict(s);
              got = argmax(out[out.length - 1] ?? [1]);
            }
            const ok = got === want;
            return (
              <div
                key={idx}
                className={`rounded-lg border p-2 text-center font-mono text-xs ${
                  ok
                    ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                    : 'border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300'
                }`}
              >
                <div className="text-[10px] opacity-75">want {SYMBOLS[want]}</div>
                <div className="text-sm font-bold">{SYMBOLS[got]}</div>
              </div>
            );
          })}
        </div>
      </div>
    );
  }

  const corpus = buildCharCorpus(Number(config.seqLen ?? 8));
  const lastOut =
    sampleTrace && Array.isArray(sampleTrace.output) && Array.isArray(sampleTrace.output[0])
      ? (sampleTrace.output[sampleTrace.output.length - 1] as number[])
      : [];

  const topChars = lastOut
    .map((p, idx) => ({ ch: formatCharToken(corpus.idxToChar[idx] ?? '?'), p }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 5);

  const lastFwd = sampleTrace?.forwardSteps[sampleTrace.forwardSteps.length - 1];
  const promptStr = sampleTrace?.forwardSteps.map((s) => s.tokenInput ?? '').join('') ?? '';
  const targetCh = lastFwd?.tokenTarget ?? '';

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-300">
          Next-Character Probabilities
        </span>
        <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
          Context: <strong className="text-teal-500">"{promptStr}"</strong> → target{' '}
          <strong className="text-emerald-500">'{targetCh}'</strong>
        </span>
      </div>

      {topChars.length > 0 ? (
        <div className="space-y-1.5">
          {topChars.map((item, i) => (
            <div key={i} className="flex items-center gap-2 text-xs font-mono">
              <span className="w-7 text-center py-0.5 rounded bg-slate-100 dark:bg-slate-800 font-bold">
                '{item.ch}'
              </span>
              <div className="flex-1 h-3 rounded bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <div
                  className={`h-full transition-all duration-150 ${
                    item.ch === targetCh ? 'bg-emerald-500' : 'bg-teal-500'
                  }`}
                  style={{ width: `${Math.max(1, item.p * 100)}%` }}
                />
              </div>
              <span className="w-11 text-right text-[11px]">{(item.p * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
      ) : (
        <div className="text-xs text-slate-500">Press Play or Step to inspect predictions.</div>
      )}

      <div className="text-[10px] font-mono text-slate-400 truncate">
        Corpus: "{RHYME_TEXT.trim()}"
      </div>
    </div>
  );
};
