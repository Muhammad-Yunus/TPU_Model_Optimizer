import React from 'react';
import {
  Workflow,
  GitCompare,
  Table2,
  Activity,
  Code2,
  HelpCircle,
  SlidersHorizontal,
} from 'lucide-react';
import type { WorkspaceTabId } from '../types/optimizer';

interface ActivityRailProps {
  activeTab: WorkspaceTabId;
  onSelectTab: (tab: WorkspaceTabId) => void;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  onOpenDocs: () => void;
}

const RAIL_ITEMS: Array<{
  id: WorkspaceTabId;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'flow', label: 'The Flow Canvas', icon: Workflow },
  { id: 'inspector', label: 'Model Structure Inspector', icon: GitCompare },
  { id: 'matrix', label: 'Mixed-Precision Matrix', icon: Table2 },
  { id: 'runner', label: 'Hardware Runner (Live SG200X)', icon: Activity },
  { id: 'export', label: 'Code Export & SDK Bundle', icon: Code2 },
];

export const ActivityRail: React.FC<ActivityRailProps> = ({
  activeTab,
  onSelectTab,
  sidebarOpen,
  onToggleSidebar,
  onOpenDocs,
}) => {
  return (
    <aside className="w-11 bg-[#0E1116] border-r border-[#262A34] flex flex-col items-center justify-between py-2.5 shrink-0 select-none">
      <div className="flex flex-col items-center gap-1.5 w-full px-1.5">
        {RAIL_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              title={item.label}
              aria-label={item.label}
              className={`w-8 h-8 rounded-md flex items-center justify-center transition-colors cursor-pointer ${
                isActive
                  ? 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/40'
                  : 'text-[#8B949E] hover:text-[#E6EDF3] hover:bg-[#171B22]'
              }`}
            >
              <Icon className="w-4 h-4" />
            </button>
          );
        })}
      </div>

      <div className="flex flex-col items-center gap-1.5 w-full px-1.5">
        <button
          type="button"
          onClick={onToggleSidebar}
          title={sidebarOpen ? 'Collapse Hardware Panel' : 'Expand Hardware Panel'}
          aria-label="Toggle Hardware Panel"
          className={`w-8 h-8 rounded-md flex items-center justify-center transition-colors cursor-pointer ${
            sidebarOpen
              ? 'text-cyan-400 bg-cyan-500/10'
              : 'text-[#8B949E] hover:text-[#E6EDF3] hover:bg-[#171B22]'
          }`}
        >
          <SlidersHorizontal className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={onOpenDocs}
          title="TPU-MLIR & Sophon SG200X Quick Reference"
          aria-label="Open Quick Reference"
          className="w-8 h-8 rounded-md flex items-center justify-center text-[#8B949E] hover:text-[#E6EDF3] hover:bg-[#171B22] transition-colors cursor-pointer"
        >
          <HelpCircle className="w-4 h-4" />
        </button>
      </div>
    </aside>
  );
};
