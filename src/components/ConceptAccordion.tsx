import React, { useState } from 'react';
import { KatexMath } from './KatexMath';

export interface ConceptAccordionProps {
  title: string;
  summary: string;
  points: string[];
  formula: string;
}

export const ConceptAccordion: React.FC<ConceptAccordionProps> = ({
  title,
  summary,
  points,
  formula,
}) => {
  const [open, setOpen] = useState(false);

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center justify-between px-4 py-2.5 text-left hover:bg-slate-50 dark:hover:bg-slate-800/50 transition"
        aria-expanded={open}
      >
        <div className="flex items-center gap-2.5">
          <span className="inline-flex items-center justify-center w-6 h-6 rounded-md bg-blue-500/15 text-blue-600 dark:text-blue-400 text-xs font-bold">
            ?
          </span>
          <span className="text-sm font-semibold text-slate-800 dark:text-slate-100">
            60-Second Concept: {title}
          </span>
        </div>
        <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
          {open ? 'Hide ▲' : 'Expand ▼'}
        </span>
      </button>

      {open && (
        <div className="px-4 pb-4 pt-2 border-t border-slate-200 dark:border-slate-800 grid grid-cols-1 lg:grid-cols-3 gap-4 items-center">
          <div className="lg:col-span-2 space-y-2 text-sm text-slate-700 dark:text-slate-300">
            <p>{summary}</p>
            <ul className="list-disc pl-5 space-y-1 text-xs sm:text-sm text-slate-600 dark:text-slate-400">
              {points.map((pt, i) => (
                <li key={i}>{pt}</li>
              ))}
            </ul>
          </div>
          <div className="rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 p-3 text-center overflow-x-auto">
            <div className="text-[10px] uppercase tracking-wider font-semibold text-slate-400 mb-1">
              Core Equation
            </div>
            <KatexMath math={formula} display />
          </div>
        </div>
      )}
    </div>
  );
};
