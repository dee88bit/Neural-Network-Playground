import React from 'react';
import { HashRouter, Route, Routes } from 'react-router-dom';
import './modules'; // registers ANN, RNN, LSTM rooms
import { Navbar } from './components/Navbar';
import { Home } from './pages/Home';
import { ModulePage } from './pages/ModulePage';
import { ComparePage } from './pages/ComparePage';
import { useSimulationStore } from './store/simulationStore';

export default function App() {
  const theme = useSimulationStore((s) => s.theme);
  const toggleTheme = useSimulationStore((s) => s.toggleTheme);

  return (
    <HashRouter>
      <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
        <Navbar theme={theme} onToggleTheme={toggleTheme} />
        <div className="flex-1">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/module/:moduleId" element={<ModulePage />} />
            <Route path="/compare" element={<ComparePage />} />
          </Routes>
        </div>
        <footer className="border-t border-slate-200 dark:border-slate-800 py-3 px-4 text-center text-[11px] text-slate-500 dark:text-slate-400">
          Neural Network Playground — pure TypeScript Float32Array engine • zero runtime network calls • zero external tensor libraries
        </footer>
      </div>
    </HashRouter>
  );
}
