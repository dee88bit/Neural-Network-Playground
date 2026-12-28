import React, { useEffect, useRef } from 'react';
import {
  Chart,
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Tooltip,
  Legend,
  Filler,
} from 'chart.js';

Chart.register(
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Tooltip,
  Legend,
  Filler
);

export interface ChartSeries {
  label: string;
  data: number[];
  color: string;
  dashed?: boolean;
  yAxisID?: 'y' | 'y1';
  fill?: boolean;
}

export interface LossChartProps {
  title?: string;
  series: ChartSeries[];
  showAccuracyAxis?: boolean;
  height?: number;
  theme: 'dark' | 'light';
}

export const LossChart: React.FC<LossChartProps> = ({
  title = 'Training Loss & Accuracy',
  series,
  showAccuracyAxis = false,
  height = 220,
  theme,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const chartRef = useRef<Chart | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const textColor = theme === 'dark' ? '#cbd5e1' : '#334155';
    const gridColor = theme === 'dark' ? 'rgba(148,163,184,0.14)' : 'rgba(15,23,42,0.08)';

    const maxLen = Math.max(1, ...series.map((s) => s.data.length));
    const labels = Array.from({ length: maxLen }, (_, i) => `${i + 1}`);

    const chart = new Chart(canvas, {
      type: 'line',
      data: {
        labels,
        datasets: series.map((s) => ({
          label: s.label,
          data: s.data,
          borderColor: s.color,
          backgroundColor: s.fill ? `${s.color}22` : 'transparent',
          borderWidth: 2,
          borderDash: s.dashed ? [5, 4] : undefined,
          pointRadius: s.data.length > 35 ? 0 : 2,
          tension: 0.25,
          yAxisID: s.yAxisID ?? 'y',
          fill: s.fill ?? false,
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: {
          mode: 'index',
          intersect: false,
        },
        plugins: {
          legend: {
            display: true,
            labels: {
              color: textColor,
              boxWidth: 12,
              boxHeight: 2,
              font: { size: 11 },
            },
          },
          tooltip: {
            enabled: true,
          },
        },
        scales: {
          x: {
            ticks: {
              color: textColor,
              maxTicksLimit: 8,
              font: { size: 10 },
            },
            grid: { color: gridColor },
          },
          y: {
            position: 'left',
            beginAtZero: true,
            ticks: { color: textColor, font: { size: 10 } },
            grid: { color: gridColor },
          },
          ...(showAccuracyAxis
            ? {
                y1: {
                  position: 'right' as const,
                  min: 0,
                  max: 100,
                  ticks: {
                    color: '#10b981',
                    font: { size: 10 },
                    callback: (v: string | number) => `${v}%`,
                  },
                  grid: { drawOnChartArea: false },
                },
              }
            : {}),
        },
      },
    });

    chartRef.current = chart;
    return () => {
      chart.destroy();
      chartRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [theme, showAccuracyAxis]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    const maxLen = Math.max(1, ...series.map((s) => s.data.length));
    chart.data.labels = Array.from({ length: maxLen }, (_, i) => `${i + 1}`);
    chart.data.datasets = series.map((s) => ({
      label: s.label,
      data: s.data,
      borderColor: s.color,
      backgroundColor: s.fill ? `${s.color}22` : 'transparent',
      borderWidth: 2,
      borderDash: s.dashed ? [5, 4] : undefined,
      pointRadius: s.data.length > 35 ? 0 : 2,
      tension: 0.25,
      yAxisID: s.yAxisID ?? 'y',
      fill: s.fill ?? false,
    }));
    chart.update('none');
  }, [series]);

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3">
      <div className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-300 mb-2">
        {title}
      </div>
      <div style={{ height }} className="relative w-full">
        <canvas ref={canvasRef} />
      </div>
    </div>
  );
};
