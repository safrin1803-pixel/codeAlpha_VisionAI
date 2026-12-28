import React, { useEffect, useState } from 'react';
import { Hash, Save, Users, Car } from 'lucide-react';
import MetricCard from '../components/MetricCard';
import { ClassDistributionChart } from '../charts/Charts';
import { api } from '../services/api';

export default function ObjectCounting({ notify }) {
  const [overview, setOverview] = useState(null);
  const [line, setLine] = useState({ x1: 0.0, y1: 0.55, x2: 1.0, y2: 0.55, enabled: true });

  useEffect(() => {
    api.getOverview().then(setOverview).catch(() => {});
    api.getSettings().then((res) => {
      if (res.settings?.counting_line) setLine(res.settings.counting_line);
    }).catch(() => {});
  }, []);

  const saveLine = async () => {
    try {
      await api.updateSettings({ counting_line: line });
      notify('Virtual counting line configuration saved');
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  const counts = overview?.counts || {};
  const chartData = [
    { name: 'Person', count: counts.person_count || 0 },
    { name: 'Car', count: counts.car_count || 0 },
    { name: 'Motorcycle', count: counts.motorcycle_count || 0 },
    { name: 'Bus', count: counts.bus_count || 0 },
    { name: 'Truck', count: counts.truck_count || 0 },
    { name: 'Bicycle', count: counts.bicycle_count || 0 },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">Intelligent Object Counting</h2>
        <p className="text-sm text-slate-400">
          Unique ID-deduplicated pedestrian & vehicle counts with configurable virtual line crossing
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard title="Total Unique Objects" value={counts.total_objects || 0} icon={Hash} accent="cyan" />
        <MetricCard title="Pedestrians (Person)" value={counts.person_count || 0} icon={Users} accent="emerald" />
        <MetricCard title="Total Vehicles" value={counts.vehicle_count || 0} icon={Car} accent="blue" />
        <MetricCard title="Line Crossings" value={counts.line_crossings || 0} icon={Hash} accent="amber" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">Virtual Counting Line Configuration</h3>
            <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={line.enabled}
                onChange={(e) => setLine({ ...line, enabled: e.target.checked })}
                className="accent-cyan-500"
              />
              Enabled
            </label>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            {[
              { key: 'x1', label: 'Start X (0.0 - 1.0)' },
              { key: 'y1', label: 'Start Y (0.0 - 1.0)' },
              { key: 'x2', label: 'End X (0.0 - 1.0)' },
              { key: 'y2', label: 'End Y (0.0 - 1.0)' },
            ].map((f) => (
              <div key={f.key}>
                <label className="text-slate-400 block mb-1">{f.label}</label>
                <input
                  type="number"
                  step="0.05"
                  min="0"
                  max="1"
                  value={line[f.key]}
                  onChange={(e) => setLine({ ...line, [f.key]: parseFloat(e.target.value || '0') })}
                  className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-white font-mono"
                />
              </div>
            ))}
          </div>

          {/* Interactive SVG preview of counting line */}
          <div className="bg-slate-950 border border-slate-800 rounded-lg p-2">
            <svg viewBox="0 0 400 220" className="w-full h-44">
              <rect x="0" y="0" width="400" height="220" fill="#020617" />
              <line x1="0" y1="110" x2="400" y2="110" stroke="#1e293b" strokeDasharray="4 4" />
              <line x1="200" y1="0" x2="200" y2="220" stroke="#1e293b" strokeDasharray="4 4" />
              {line.enabled && (
                <line
                  x1={line.x1 * 400}
                  y1={line.y1 * 220}
                  x2={line.x2 * 400}
                  y2={line.y2 * 220}
                  stroke="#facc15"
                  strokeWidth="3"
                />
              )}
            </svg>
          </div>

          <button
            onClick={saveLine}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-sm font-medium cursor-pointer"
          >
            <Save className="w-4 h-4" /> Save Counting Line
          </button>
        </div>

        <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Category Breakdown</h3>
          <ClassDistributionChart data={chartData} />
        </div>
      </div>
    </div>
  );
}
