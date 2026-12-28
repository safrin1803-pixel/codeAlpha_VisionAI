import React from 'react';
import {
  LayoutDashboard,
  Camera,
  Film,
  Crosshair,
  Hash,
  Cpu,
  Award,
  BarChart3,
  History,
  Settings,
  Eye,
} from 'lucide-react';

export const NAV_ITEMS = [
  { id: 'overview', label: 'Overview Dashboard', icon: LayoutDashboard },
  { id: 'live', label: 'Live Object Detection', icon: Camera },
  { id: 'video', label: 'Video Upload & Analysis', icon: Film },
  { id: 'tracking', label: 'Object Tracking', icon: Crosshair },
  { id: 'counting', label: 'Object Counting', icon: Hash },
  { id: 'training', label: 'Custom Model Training', icon: Cpu },
  { id: 'evaluation', label: 'Model Evaluation', icon: Award },
  { id: 'analytics', label: 'Detection Analytics', icon: BarChart3 },
  { id: 'history', label: 'Detection History', icon: History },
  { id: 'settings', label: 'Settings', icon: Settings },
];

export default function Sidebar({ activePage, onSelect, modelInfo, webcamStatus }) {
  return (
    <aside className="w-64 shrink-0 bg-slate-900/90 border-r border-slate-800 flex flex-col h-screen sticky top-0">
      <div className="p-5 border-b border-slate-800 flex items-center gap-3">
        <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
          <Eye className="w-5 h-5 text-white" />
        </div>
        <div>
          <h1 className="text-sm font-bold tracking-tight text-white">VisionAI Studio</h1>
          <p className="text-[11px] text-slate-400">YOLO11 + ByteTrack</p>
        </div>
      </div>

      <nav className="flex-1 overflow-y-auto p-3 space-y-1">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onSelect(item.id)}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all cursor-pointer ${
                active
                  ? 'bg-cyan-500/15 text-cyan-400 border border-cyan-500/30 shadow-sm'
                  : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60 border border-transparent'
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="p-4 border-t border-slate-800 space-y-2.5 text-xs">
        <div className="flex items-center justify-between">
          <span className="text-slate-400">Active Model</span>
          <span
            className={`px-2 py-0.5 rounded-full font-mono text-[11px] ${
              modelInfo?.is_custom_model
                ? 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30'
                : 'bg-blue-500/15 text-blue-400 border border-blue-500/30'
            }`}
          >
            {modelInfo?.is_custom_model ? 'best.pt (Custom)' : 'yolo11n.pt'}
          </span>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-slate-400">Compute</span>
          <span className="text-slate-200 font-mono uppercase">{modelInfo?.device || 'cpu'}</span>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-slate-400">Live Stream</span>
          <span className="flex items-center gap-1.5">
            <span
              className={`w-2 h-2 rounded-full ${
                webcamStatus === 'running'
                  ? 'bg-emerald-400 animate-pulse'
                  : webcamStatus === 'paused'
                  ? 'bg-amber-400'
                  : 'bg-slate-600'
              }`}
            />
            <span className="text-slate-300 capitalize">{webcamStatus || 'stopped'}</span>
          </span>
        </div>
      </div>
    </aside>
  );
}
