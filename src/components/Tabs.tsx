import React from 'react';

export interface TabItem {
  id: string;
  label: string;
}

export interface TabsProps {
  tabs: TabItem[];
  activeId: string;
  onChange: (id: string) => void;
  size?: 'sm' | 'md';
}

export const Tabs: React.FC<TabsProps> = ({ tabs, activeId, onChange, size = 'sm' }) => {
  const pad = size === 'sm' ? 'px-2.5 py-1 text-xs' : 'px-3.5 py-2 text-xs sm:text-sm';
  return (
    <div
      role="tablist"
      className="inline-flex rounded-lg bg-slate-100 dark:bg-slate-800/90 p-1 gap-1 border border-slate-200 dark:border-slate-700"
    >
      {tabs.map((tab) => {
        const active = tab.id === activeId;
        return (
          <button
            key={tab.id}
            role="tab"
            aria-selected={active}
            onClick={() => onChange(tab.id)}
            className={`${pad} rounded-md font-medium transition whitespace-nowrap ${
              active
                ? 'bg-white dark:bg-slate-950 text-blue-600 dark:text-blue-400 shadow-sm'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
            }`}
          >
            {tab.label}
          </button>
        );
      })}
    </div>
  );
};
