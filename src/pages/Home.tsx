import React from 'react';
import { Link } from 'react-router-dom';
import { getModules } from '../modules/registry';
import { KatexMath } from '../components/KatexMath';

export const Home: React.FC = () => {
  const modules = getModules();

  return (
    <main className="max-w-6xl mx-auto px-4 py-10 space-y-10">
      <section className="text-center space-y-4 max-w-3xl mx-auto">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-500/10 border border-blue-500/30 text-blue-600 dark:text-blue-400 text-xs font-semibold">
          100% Client-Side • Zero Backend • Hand-Derived Backpropagation
        </div>
        <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight text-slate-900 dark:text-white">
          See every weight, pulse, and gradient inside a neural network.
        </h1>
        <p className="text-base sm:text-lg text-slate-600 dark:text-slate-300 leading-relaxed">
          Most demos hide the math behind a black box. Here, every matrix multiply, activation,
          gate valve, and chain-rule gradient is computed in plain TypeScript and animated live
          beside its KaTeX equation.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <Link
            to="/module/ann"
            className="px-6 py-3 rounded-xl bg-blue-600 hover:bg-blue-500 text-white font-semibold shadow-lg shadow-blue-600/20 transition"
          >
            Open ANN Playground →
          </Link>
          <Link
            to="/compare"
            className="px-6 py-3 rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-emerald-500 font-semibold text-slate-800 dark:text-slate-100 transition"
          >
            Compare ANN vs RNN vs LSTM
          </Link>
        </div>
      </section>

      <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {modules.map((mod) => (
          <Link
            key={mod.id}
            to={`/module/${mod.id}`}
            className="group rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 flex flex-col justify-between gap-4 hover:border-blue-500 hover:shadow-xl transition"
          >
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-mono font-bold uppercase tracking-wider text-blue-600 dark:text-blue-400">
                  {mod.shortTitle}
                </span>
                <span className="text-xs text-slate-400 group-hover:text-blue-500 transition">
                  Enter room →
                </span>
              </div>
              <h2 className="text-xl font-bold text-slate-900 dark:text-white">{mod.title}</h2>
              <p className="text-sm text-slate-600 dark:text-slate-300">{mod.subtitle}</p>
            </div>
            <div className="rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 px-3 py-2 overflow-x-auto text-center">
              <KatexMath math={mod.concept.formula} className="text-xs" />
            </div>
          </Link>
        ))}
      </section>

      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 grid grid-cols-1 md:grid-cols-3 gap-6">
        <div>
          <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-1">
            1. Neuron / Step Mode
          </h3>
          <p className="text-sm text-slate-600 dark:text-slate-400">
            Freeze time on one sample. Advance neuron-by-neuron across forward and backward passes with synchronized KaTeX equations.
          </p>
        </div>
        <div>
          <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-1">
            2. Full Pass Animation
          </h3>
          <p className="text-sm text-slate-600 dark:text-slate-400">
            Watch cyan forward pulses race left-to-right, rose gradients travel right-to-left, and emerald flashes mark each weight update.
          </p>
        </div>
        <div>
          <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-1">
            3. Live Epoch Training
          </h3>
          <p className="text-sm text-slate-600 dark:text-slate-400">
            Run many samples per second while live loss curves, decision boundaries, and weight heatmaps evolve in real time.
          </p>
        </div>
      </section>
    </main>
  );
};
