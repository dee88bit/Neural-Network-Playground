import React, { useEffect, useMemo, useState } from 'react';
import { useParams, Link } from 'react-router-dom';
import { getModuleById } from '../modules/registry';
import { useSimulationStore } from '../store/simulationStore';
import { ConceptAccordion } from '../components/ConceptAccordion';
import { PlayControls } from '../components/PlayControls';
import { StepExplainer } from '../components/StepExplainer';
import { Tabs } from '../components/Tabs';
import { LossChart, type ChartSeries } from '../viz/LossChart';
import { WeightHeatmap } from '../viz/WeightHeatmap';

export const ModulePage: React.FC = () => {
  const { moduleId } = useParams<{ moduleId: string }>();
  const mod = moduleId ? getModuleById(moduleId) : undefined;
  const [rightTab, setRightTab] = useState<'log' | 'weights'>('log');

  const store = useSimulationStore();

  // Initialize module on route change
  useEffect(() => {
    if (moduleId && mod) {
      void store.initModule(moduleId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [moduleId]);

  // Playback loop (handles Pass/Neuron step timing and Epoch training rate)
  useEffect(() => {
    if (!store.isPlaying) return;
    const intervalMs =
      store.timeScale === 'epoch'
        ? Math.max(40, Math.round(280 / store.speed))
        : Math.max(220, Math.round(920 / store.speed));

    const timer = window.setInterval(() => {
      const s = useSimulationStore.getState();
      if (!s.isPlaying) return;
      if (s.timeScale === 'epoch') {
        s.runOneEpoch();
      } else {
        s.stepOnce();
      }
    }, intervalMs);

    return () => window.clearInterval(timer);
  }, [store.isPlaying, store.timeScale, store.speed]);

  // Keyboard shortcuts: Space = play/pause, ArrowRight = step
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        useSimulationStore.getState().togglePlay();
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        useSimulationStore.getState().stepOnce();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const architecture = useMemo(
    () =>
      store.engine?.getArchitectureSummary() ?? {
        layerSizes: [2, 4, 4, 1],
        parameterCount: 0,
      },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [store.engine, store.engineRevision]
  );

  const snapshots = useMemo(
    () => store.engine?.getSnapshots() ?? [],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [store.engine, store.engineRevision]
  );

  const currentTrace =
    store.activeSampleTrace?.allSteps[store.currentStepIndex] ?? null;

  const narration = useMemo(() => {
    if (!mod || !currentTrace) return null;
    return mod.narrationSteps(
      currentTrace,
      store.currentNeuronIndex,
      store.timeScale,
      store.config
    );
  }, [mod, currentTrace, store.currentNeuronIndex, store.timeScale, store.config]);

  const chartSeries: ChartSeries[] = useMemo(() => {
    const list: ChartSeries[] = [
      {
        label: `${mod?.shortTitle ?? 'Model'} Loss`,
        data: store.lossHistory,
        color: '#3b82f6',
        yAxisID: 'y',
        fill: true,
      },
    ];
    if (store.baselineLabel && store.baselineLossHistory.length > 0) {
      list.push({
        label: store.baselineLabel,
        data: store.baselineLossHistory,
        color: '#f97316',
        dashed: true,
        yAxisID: 'y',
      });
    }
    if (mod?.showAccuracyAxis) {
      list.push({
        label: 'Accuracy (%)',
        data: store.accuracyHistory,
        color: '#10b981',
        yAxisID: 'y1',
      });
    }
    return list;
  }, [
    mod?.shortTitle,
    mod?.showAccuracyAxis,
    store.lossHistory,
    store.accuracyHistory,
    store.baselineLabel,
    store.baselineLossHistory,
  ]);

  if (!mod) {
    return (
      <div className="max-w-xl mx-auto p-10 text-center space-y-4">
        <h1 className="text-2xl font-bold">Module not found</h1>
        <Link to="/" className="text-blue-500 hover:underline">
          ← Return home
        </Link>
      </div>
    );
  }

  const { ControlPanel, Visualizer, ExtraPanel } = mod;

  return (
    <main className="max-w-[1600px] mx-auto px-4 py-4 space-y-4">
      {/* Header + Concept Accordion */}
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold text-slate-900 dark:text-white">
            {mod.title}
          </h1>
          <p className="text-xs sm:text-sm text-slate-500 dark:text-slate-400">
            {mod.subtitle}
          </p>
        </div>
        <div className="text-xs font-mono text-slate-500 dark:text-slate-400">
          Architecture:{' '}
          <strong className="text-slate-800 dark:text-slate-100">
            {architecture.layerSizes.join(' → ')}
          </strong>
        </div>
      </div>

      <ConceptAccordion {...mod.concept} />

      <PlayControls
        isPlaying={store.isPlaying}
        timeScale={store.timeScale}
        speed={store.speed}
        epoch={store.epoch}
        parameterCount={architecture.parameterCount}
        hasTrace={Boolean(store.activeSampleTrace)}
        onTogglePlay={store.togglePlay}
        onStep={store.stepOnce}
        onReset={() => void store.reset()}
        onReplayLast={store.replayLastSample}
        onTimeScaleChange={store.setTimeScale}
        onSpeedChange={store.setSpeed}
      />

      {/* Three-pane module layout */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        {/* Left Pane: Controls + blurb */}
        <aside className="xl:col-span-3 space-y-4">
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-4">
            <ControlPanel
              config={store.config}
              datasetId={store.datasetId}
              datasets={mod.datasets}
              onConfigChange={(patch) => void store.updateConfig(patch)}
              onDatasetChange={(id) => void store.setDataset(id)}
            />
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900/60 p-4 space-y-1.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-blue-600 dark:text-blue-400">
              What you’re about to see
            </div>
            <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              {mod.blurb}
            </p>
          </div>
        </aside>

        {/* Center Pane: Animated Canvas + StepExplainer + ExtraPanel */}
        <section className="xl:col-span-6 space-y-4">
          <Visualizer
            architecture={architecture}
            snapshots={snapshots}
            sampleTrace={store.activeSampleTrace}
            currentStepIndex={store.currentStepIndex}
            currentNeuronIndex={store.currentNeuronIndex}
            timeScale={store.timeScale}
            isPlaying={store.isPlaying}
            speed={store.speed}
            epoch={store.epoch}
            theme={store.theme}
            datasetId={store.datasetId}
            config={store.config}
          />

          <StepExplainer
            trace={currentTrace}
            neuronIndex={store.currentNeuronIndex}
            timeScale={store.timeScale}
            narration={narration}
          />

          {ExtraPanel && (
            <ExtraPanel
              engine={store.engine}
              samples={store.samples}
              datasetId={store.datasetId}
              epoch={store.epoch}
              engineRevision={store.engineRevision}
              activeSampleIndex={store.activeSampleIndex}
              sampleTrace={store.activeSampleTrace}
              theme={store.theme}
              config={store.config}
              onInspectSample={(sample) => void store.inspectCustomSample(sample)}
              onQuickTrainEpochs={(count) => store.runMultipleEpochs(count)}
            />
          )}
        </section>

        {/* Right Pane: LossChart + Narration Log / Weight Heatmap */}
        <aside className="xl:col-span-3 space-y-4">
          <LossChart
            title={
              store.baselineLabel
                ? `Loss (${mod.shortTitle} vs RNN)`
                : 'Training Loss & Accuracy'
            }
            series={chartSeries}
            showAccuracyAxis={mod.showAccuracyAxis}
            height={220}
            theme={store.theme}
          />

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3 space-y-3">
            <Tabs
              tabs={[
                { id: 'log', label: 'Narration Log' },
                { id: 'weights', label: 'Weight Heatmap' },
              ]}
              activeId={rightTab}
              onChange={(id) => setRightTab(id as 'log' | 'weights')}
            />

            {rightTab === 'log' ? (
              <div className="max-h-[260px] overflow-y-auto space-y-1.5 pr-1">
                {store.narrationLog.map((entry) => (
                  <div
                    key={entry.id}
                    className="text-xs font-mono px-2.5 py-1.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200/70 dark:border-slate-800 text-slate-700 dark:text-slate-300"
                  >
                    <span className="text-blue-500 font-semibold mr-1.5">
                      [E{entry.epoch}]
                    </span>
                    {entry.text}
                  </div>
                ))}
              </div>
            ) : (
              <WeightHeatmap
                snapshots={snapshots}
                epoch={store.epoch}
                theme={store.theme}
              />
            )}
          </div>
        </aside>
      </div>
    </main>
  );
};
