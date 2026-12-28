import React from 'react';
import { Link, useLocation } from 'react-router-dom';

export interface NavbarProps {
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
}

const NAV_ITEMS = [
  { to: '/', label: 'Home' },
  { to: '/module/ann', label: 'ANN / MLP' },
  { to: '/module/rnn', label: 'RNN' },
  { to: '/module/lstm', label: 'LSTM' },
  { to: '/compare', label: 'Compare' },
];

export const Navbar: React.FC<NavbarProps> = ({ theme, onToggleTheme }) => {
  const { pathname } = useLocation();

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 dark:border-slate-800 bg-white/90 dark:bg-slate-950/90 backdrop-blur">
      <div className="max-w-[1600px] mx-auto px-4 h-14 flex items-center justify-between gap-4">
        <Link to="/" className="flex items-center gap-2.5 shrink-0">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-500 via-sky-500 to-emerald-500 flex items-center justify-center text-white font-mono font-bold text-sm shadow">
            ∇f
          </div>
          <div className="leading-tight">
            <div className="text-sm font-bold text-slate-900 dark:text-white">
              Neural Network Playground
            </div>
            <div className="text-[10px] text-slate-500 dark:text-slate-400 hidden sm:block">
              Zero-dependency hand-derived math
            </div>
          </div>
        </Link>

        <nav className="flex items-center gap-1 overflow-x-auto">
          {NAV_ITEMS.map((item) => {
            const active =
              item.to === '/'
                ? pathname === '/'
                : pathname.startsWith(item.to);
            return (
              <Link
                key={item.to}
                to={item.to}
                className={`px-3 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition whitespace-nowrap ${
                  active
                    ? 'bg-blue-600 text-white shadow-sm'
                    : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        <div className="flex items-center gap-2 shrink-0">
          <div className="hidden lg:flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400 mr-1">
            <kbd className="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 font-mono text-[10px]">
              Space
            </kbd>
            <span>Play</span>
            <kbd className="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 font-mono text-[10px] ml-1">
              →
            </kbd>
            <span>Step</span>
          </div>
          <button
            type="button"
            onClick={onToggleTheme}
            className="px-2.5 py-1.5 rounded-lg text-xs font-semibold border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 hover:border-blue-400 text-slate-700 dark:text-slate-200 transition"
            aria-label="Toggle light/dark theme"
          >
            {theme === 'dark' ? 'Light' : 'Dark'}
          </button>
        </div>
      </div>
    </header>
  );
};
