import React, { useEffect, useState } from 'react';
import { BarChart3, RefreshCw } from 'lucide-react';
import { ClassDistributionChart, SessionPerformanceChart } from '../charts/Charts';
import { api } from '../services/api';

export default function DetectionAnalytics({ notify }) {
  const [analytics, setAnalytics] = useState(null);

  const load = async () => {
    try {
      const res = await api.getAnalytics();
      setAnalytics(res);
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  useEffect(() => {
    load();
  }, []);

  const classData = (analytics?.class_distribution || []).map((c) => ({
    name: c.class_name,
    count: c.total_detections,
  }));

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-white">Detection Analytics</h2>
          <p className="text-sm text-slate-400">
            Aggregated SQLite telemetry across all detection sessions, confidence scores, and tracks
          </p>
        </div>
        <button
          onClick={load}
          className="flex items-center gap-2 px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-sm text-slate-200 border border-slate-700 cursor-pointer"
        >
          <RefreshCw className="w-4 h-4" /> Refresh
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-cyan-400" /> Total Detections by Class
          </h3>
          <ClassDistributionChart data={classData} />
        </div>

        <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Session FPS vs Inference Time</h3>
          <SessionPerformanceChart sessions={analytics?.session_performance || []} />
        </div>
      </div>

      <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Class-wise Confidence & Tracking Summary</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="text-xs text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-4">Class</th>
                <th className="py-2 pr-4">Frame Detections</th>
                <th className="py-2 pr-4">Avg Confidence</th>
                <th className="py-2 pr-4">Unique Tracks</th>
                <th className="py-2">Line Crossings</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {(analytics?.class_distribution || []).map((c) => {
                const tr = (analytics?.tracks_summary || []).find((t) => t.class_name === c.class_name);
                return (
                  <tr key={c.class_name}>
                    <td className="py-2.5 pr-4 font-medium text-white">{c.class_name}</td>
                    <td className="py-2.5 pr-4 font-mono">{c.total_detections}</td>
                    <td className="py-2.5 pr-4 font-mono text-emerald-400">
                      {(c.avg_confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-cyan-400">{tr?.unique_tracks || 0}</td>
                    <td className="py-2.5 font-mono text-amber-400">{tr?.line_crossings || 0}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
